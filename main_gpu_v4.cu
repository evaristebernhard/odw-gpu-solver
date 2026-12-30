// 二维 CUDA 求解器入口，组织结构网格上的反应流计算。
// 从命令行读取网格、来流、物理模型、时间步和输出参数。
// 各守恒量分量分开连续存储，RK2 对流后按配置推进黏性和扩散项。
// 筛选高温单元后处理振动弛豫及化学反应，刚性单元另行补步。
// 设备端累计时间，主机按批次读取统计量、探针和可视化快照。
#include "chem_step_v4.cuh"
#include "flux_hllc_fast.cuh"
#include "diffusion_fick.cuh"
#include "curvilinear_grid.cuh"
#include "fick_transport_2d.cuh"
#include "overset_2d.cuh"
#include "turbulence_pysr_gpu.cuh"
#include "turb_tiled_fast.cuh"
#include "curvilinear_tiled_fast.cuh"
#include "k_omega_sst_gpu.cuh"
#include "snapshot_2d.hpp"
#include "options_2d.hpp"
#include "reliability_2d.hpp"
#include <type_traits>

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace odw2d;

static inline void cuda_check(cudaError_t err, const char* expr, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error line ") + std::to_string(line) +
                                 " (" + expr + "): " + cudaGetErrorString(err));
    }
}
#define CK(x) cuda_check((x), #x, __LINE__)

ODW_MECH_STORAGE MechParams d_mp{};
ODW_MECH_STORAGE WuVtTableMeta d_vt_meta;
__constant__ double d_U_in[NVAR];

// One compact allocation for left[ny][NVAR] followed by top[nx][NVAR].
// 按设备时钟计算左侧及顶部入口状态。
__global__ void update_inlet(int count, const double* y, const double* time, InflowProfile profile,
                             InflowValues base, double Ly, bool neq, double theta, double* faces) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        inflow_conserved(d_mp, profile.sample(y[i], *time, Ly, base), neq, theta, faces + i * NVAR);
}

// 左侧指定来流，右侧取末列值，底部反射相对网格的法向速度。
template <bool Profile>
__device__ __forceinline__ void load_cell_f32(int i, int j, int nx, int ny, std::size_t n,
                                              const double* __restrict__ U_soa, float wy_mesh,
                                              float out[NVAR], const double* faces) {
    if (i < 0 || j >= ny) {
        const double* state = Profile ? faces + NVAR * inlet_index(i, j, nx, ny) : d_U_in;
#pragma unroll
        for (int k = 0; k < NVAR; ++k)
            out[k] = static_cast<float>(state[k]);
        return;
    }
    int ii = i < nx ? i : (nx - 1);
    if (j < 0) {
        int jm = -1 - j;
        std::size_t idx = static_cast<std::size_t>(jm) * nx + ii;
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) out[k] = static_cast<float>(U_soa[static_cast<std::size_t>(k) * n + idx]);
        if (wy_mesh == 0.0f) {
            out[IDX_RHOV] = -out[IDX_RHOV];
        } else {
            // 移动壁改变镜像动能，需同步修正总能量以保持内能不变。
            float rho = 0.0f;
            #pragma unroll
            for (int s = 0; s < NS; ++s) rho += (out[s] > 0.0f ? out[s] : 0.0f);
            float v_int = (rho > 1e-10f) ? (out[IDX_RHOV] / rho) : 0.0f;
            float v_gh  = 2.0f * wy_mesh - v_int;
            out[IDX_RHOV] = rho * v_gh;
            out[IDX_RHOE] += 0.5f * rho * (v_gh * v_gh - v_int * v_int);
        }
        return;
    }
    std::size_t idx = static_cast<std::size_t>(j) * nx + ii;
    #pragma unroll
    for (int k = 0; k < NVAR; ++k) out[k] = static_cast<float>(U_soa[static_cast<std::size_t>(k) * n + idx]);
}

constexpr int BX = TILE_SIZE;
constexpr int BY = TILE_SIZE;

// Single-pass fused shared-memory 2D convective + SSP-RK2 kernel (supports ALE wy_mesh & LTS d_dt_cell).
// 共享内存装入两层邻居，先后计算 x、y 面通量，再做 RK2 预测或校正。
template <int STAGE, bool Profile = false>
__global__ __launch_bounds__(BX* BY) void convective_rk2_fused_kernel(
    int nx, int ny, double inv_dx, bool is_neq, bool use_lts, float wy_mesh,
    const double* __restrict__ d_dt, const double* __restrict__ d_dt_cell, double* __restrict__ U,
    double* __restrict__ U1, const double* faces, bool top_outflow) {
    __shared__ float sU[NVAR][BY + 4][BX + 4];
    __shared__ float sF[NVAR][BY + 1][BX + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BX + tx;
    const int i0 = blockIdx.x * BX;
    const int j0 = blockIdx.y * BY;
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    const double* U_src = (STAGE == 1) ? U : U1;

    for (int idx20 = tid; idx20 < (BX + 4) * (BY + 4); idx20 += BX * BY) {
        int lx = idx20 % (BX + 4);
        int ly = idx20 / (BX + 4);
        float tmp[NVAR];
        const int gj = top_row(j0 - 2 + ly, ny, top_outflow);
        load_cell_f32<Profile>(i0 - 2 + lx, gj, nx, ny, n, U_src, wy_mesh, tmp, faces);
#pragma unroll
        for (int k = 0; k < NVAR; ++k) sU[k][ly][lx] = tmp[k];
    }
    __syncthreads();

    for (int f = tid; f < BY * (BX + 1); f += BX * BY) {
        int lx = f % (BX + 1);
        int ly = f / (BX + 1);
        float UL[NVAR], UR[NVAR], F[NVAR];
        float rL = 0.0f, rR = 0.0f;
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) {
            float um1 = sU[k][ly + 2][lx];
            float u0  = sU[k][ly + 2][lx + 1];
            float u1  = sU[k][ly + 2][lx + 2];
            float u2  = sU[k][ly + 2][lx + 3];
            UL[k] = u0 + 0.5f * venkat_limiter_f32(u0 - um1, u1 - u0);
            UR[k] = u1 - 0.5f * venkat_limiter_f32(u1 - u0, u2 - u1);
        }
        #pragma unroll
        for (int s = 0; s < NS; ++s) { rL += UL[s]; rR += UR[s]; }
        // 重构后密度或总能量不满足下限时，该侧退回单元中心状态。
        if (rL <= 1e-10f || UL[IDX_RHOE] <= 0.0f) {
            #pragma unroll
            for (int k = 0; k < NVAR; ++k) UL[k] = sU[k][ly + 2][lx + 1]; }
        if (rR <= 1e-10f || UR[IDX_RHOE] <= 0.0f) {
            #pragma unroll
            for (int k = 0; k < NVAR; ++k) UR[k] = sU[k][ly + 2][lx + 2]; }
        hllc_flux_2d_f32(d_mp, UL, UR, 1.0f, 0.0f, is_neq, F, 0.0f);
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) sF[k][ly][lx] = F[k];
    }
    __syncthreads();

    double dF[NVAR];
    #pragma unroll
    for (int k = 0; k < NVAR; ++k)
        dF[k] = static_cast<double>(sF[k][ty][tx + 1]) - static_cast<double>(sF[k][ty][tx]);
    __syncthreads();

    for (int f = tid; f < (BY + 1) * BX; f += BX * BY) {
        int lx = f % BX;
        int ly = f / BX;
        float UL[NVAR], UR[NVAR], F[NVAR];
        float rL = 0.0f, rR = 0.0f;
        // 底壁直接用镜像和内部状态求通量，避免跨壁插值。
        if (j0 == 0 && ly == 0) {
            #pragma unroll
            for (int k = 0; k < NVAR; ++k) {
                UL[k] = sU[k][ly + 1][lx + 2];
                UR[k] = sU[k][ly + 2][lx + 2];
            }
        } else {
            #pragma unroll
            for (int k = 0; k < NVAR; ++k) {
                float um1 = sU[k][ly][lx + 2];
                float u0  = sU[k][ly + 1][lx + 2];
                float u1  = sU[k][ly + 2][lx + 2];
                float u2  = sU[k][ly + 3][lx + 2];
                UL[k] = u0 + 0.5f * venkat_limiter_f32(u0 - um1, u1 - u0);
                UR[k] = u1 - 0.5f * venkat_limiter_f32(u1 - u0, u2 - u1);
            }
        }
        #pragma unroll
        for (int s = 0; s < NS; ++s) { rL += UL[s]; rR += UR[s]; }
        if (rL <= 1e-10f || UL[IDX_RHOE] <= 0.0f) {
            #pragma unroll
            for (int k = 0; k < NVAR; ++k) UL[k] = sU[k][ly + 1][lx + 2]; }
        if (rR <= 1e-10f || UR[IDX_RHOE] <= 0.0f) {
            #pragma unroll
            for (int k = 0; k < NVAR; ++k) UR[k] = sU[k][ly + 2][lx + 2]; }
        hllc_flux_2d_f32(d_mp, UL, UR, 0.0f, 1.0f, is_neq, F, wy_mesh);
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) sF[k][ly][lx] = F[k];
    }
    __syncthreads();

    int i = i0 + tx;
    int j = j0 + ty;
    if (i >= nx || j >= ny) return;

    const std::size_t idx = static_cast<std::size_t>(j) * nx + i;
    const double dt_loc = use_lts ? d_dt_cell[idx] : (*d_dt);
    const double dt_inv_dx = dt_loc * inv_dx;

    #pragma unroll
    for (int k = 0; k < NVAR; ++k) {
        dF[k] += static_cast<double>(sF[k][ty + 1][tx]) - static_cast<double>(sF[k][ty][tx]);
        std::size_t off = static_cast<std::size_t>(k) * n + idx;
        if constexpr (STAGE == 1) {
            U1[off] = U[off] - dt_inv_dx * dF[k];
        } else {
            U[off] = 0.5 * (U[off] + U1[off] - dt_inv_dx * dF[k]);
        }
    }
}

// The two kernels share the same primitive cache and face operator as OpenMP.
__global__ void diffusion_cache(std::size_t n, bool neq, const double* u, const double* hints, double* cache) {
    const std::size_t p = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p < n) fick::prepare(d_mp, neq, n, p, u, hints, cache);
}

__global__ void species_diffusion_kernel(fick::Grid grid, bool neq, double le, const double* cache,
                                          const double* dt, const double* local, double* u) {
    const std::size_t p = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p < grid.size()) fick::update(grid, d_mp, neq, le, cache, *dt, local, p, u);
}

// 每次处理源项前清空两级计数器，背景和前景依次复用。
__global__ void reset_counters_kernel(int* active_cnt, int* stiff_cnt) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *active_cnt = 0;
        *stiff_cnt = 0;
    }
}

// 只筛选计算区的高温单元，每个线程束合并申请活动列表的位置。
__global__ __launch_bounds__(256)
void build_active_list_kernel(
    std::size_t n, bool is_neq, bool independent_tv,
    const double* __restrict__ U,
    const int* __restrict__ iblank_opt,
    int* __restrict__ active_idx,
    int* __restrict__ active_count) {
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool is_hot = false;
    if (idx < n && (!iblank_opt || iblank_opt[idx] == 1)) {
        float rho = 0.0f, cv_tr_r = 0.0f, hf0_r = 0.0f;
        #pragma unroll
        for (int s = 0; s < NS; ++s) {
            float rs = static_cast<float>(U[static_cast<std::size_t>(s) * n + idx]);
            if (rs < 0.0f) rs = 0.0f;
            rho     += rs;
            cv_tr_r += rs * static_cast<float>(d_mp.sp[s].cv_tr);
            hf0_r   += rs * static_cast<float>(d_mp.sp[s].hf0);
        }
        float inv_rho = 1.0f / fmaxf(rho, 1e-12f);
        float ru = static_cast<float>(U[IDX_RHOU * n + idx]);
        float rv = static_cast<float>(U[IDX_RHOV * n + idx]);
        float ke_r = 0.5f * (ru * ru + rv * rv) * inv_rho;
        float ev_r = is_neq ? static_cast<float>(U[IDX_RHOEV * n + idx]) : 0.0f;
        float T_est = (static_cast<float>(U[IDX_RHOE * n + idx]) - ke_r - ev_r - hf0_r) / fmaxf(cv_tr_r, 1e-12f);
        // A cold translational state can still carry excess vibrational energy.
        is_hot = independent_tv || !ODW_USE_REDUCED_H2_SOLVER || T_est >= 430.0f;
    }

    unsigned mask = __ballot_sync(0xFFFFFFFFu, is_hot);
    if (mask == 0) return;
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(active_count, __popc(mask));
    base = __shfl_sync(0xFFFFFFFFu, base, leader);
    if (is_hot) active_idx[base + __popc(mask & ((1u << lane) - 1u))] = static_cast<int>(idx);
}

// 独立的 V-T 更新核按活动列表遍历，主循环也可在首个化学子步中完成弛豫。
__global__ __launch_bounds__(256)
void vt_active_gridstride_kernel(
    std::size_t n, double dt_scale, bool use_lts,
    const double* __restrict__ d_dt,
    const double* __restrict__ d_dt_cell,
    const int* __restrict__ d_active_cnt,
    const int* __restrict__ active_idx,
    const double* __restrict__ d_vt_table,
    double* __restrict__ U,
    double* __restrict__ Tv_hint) {
    int n_active = *d_active_cnt;
    double dt_g = (*d_dt) * dt_scale;
    int stride = gridDim.x * blockDim.x;
    for (int a = blockIdx.x * blockDim.x + threadIdx.x; a < n_active; a += stride) {
        std::size_t idx = static_cast<std::size_t>(active_idx[a]);
        double dt = use_lts ? (d_dt_cell[idx] * dt_scale) : dt_g;
        double Uc[NVAR];
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) Uc[k] = U[static_cast<std::size_t>(k) * n + idx];
        double tv = Tv_hint[idx];
        advance_vt_cell_v4(d_mp, d_vt_meta, d_vt_table, Uc, dt, tv);
        Tv_hint[idx] = tv;
        U[IDX_RHOEV * n + idx] = Uc[IDX_RHOEV];
    }
}


// 按湍流模型为活动单元计算 PaSR 混合时间，按原单元号存储。
__global__ __launch_bounds__(256)
void compute_pasr_taum_kernel(
    int nx, int ny, double inv_dx, bool is_neq,
    int turb_mode, GpuTurbConfig tcfg, PaSRConfig pcfg, TransportFrame frame,
    const int* __restrict__ d_active_cnt,
    const int* __restrict__ active_idx,
    const double* __restrict__ d_hmin_opt,
    const double* __restrict__ d_ywall_opt,
    const double* __restrict__ d_U,
    const double* __restrict__ d_k_opt,
    const double* __restrict__ d_w_opt,
    float* __restrict__ d_taum) {
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    const int n_active = *d_active_cnt;
    const int stride = gridDim.x * blockDim.x;
    for (int a_it = blockIdx.x * blockDim.x + threadIdx.x; a_it < n_active; a_it += stride) {
    const std::size_t idx = static_cast<std::size_t>(active_idx[a_it]);
    if (!pcfg.enabled || turb_mode <= 0) { d_taum[idx] = 0.0f; continue; }

    float rho = 0.0f, cv_r = 0.0f, hf0_r = 0.0f, R_r = 0.0f, species[NS];
    #pragma unroll 1
    for (int sp = 0; sp < NS; ++sp) {
        float rs = static_cast<float>(d_U[static_cast<std::size_t>(sp) * n + idx]);
        if (rs < 0.0f) rs = 0.0f;
        species[sp] = rs;
        R_r += rs * float(d_mp.sp[sp].R);
        rho   += rs;
        cv_r  += rs * static_cast<float>(d_mp.sp[sp].cv_tr);
        hf0_r += rs * static_cast<float>(d_mp.sp[sp].hf0);
    }
    if (rho < 1e-10f) rho = 1e-10f;
    const float inv_rho = 1.0f / rho;
    const float u = static_cast<float>(d_U[IDX_RHOU * n + idx]) * inv_rho;
    const float v = static_cast<float>(d_U[IDX_RHOV * n + idx]) * inv_rho;
    const float cv_tr = fmaxf(cv_r * inv_rho, 1.0f);
    const float hf0   = hf0_r * inv_rho;
    const float e_int = static_cast<float>(d_U[IDX_RHOE * n + idx]) * inv_rho - 0.5f * (u * u + v * v);
    const float ev = is_neq ? fmaxf(0.0f, static_cast<float>(d_U[IDX_RHOEV * n + idx]) * inv_rho) : 0.0f;
    float cv = cv_tr;
    const float T = is_neq ? fminf(fmaxf((e_int - ev - hf0) / cv_tr, 100.0f), 30000.0f)
                           : solve_T_eq_f32(&d_mp, species, inv_rho, cv_tr, hf0, e_int, 0.f, &cv);
    const float mu_lam = sutherland_mu_f32(T);

    if (turb_mode == 2 && d_k_opt && d_w_opt) {
        const float k = static_cast<float>(d_k_opt[idx]);
        const float w = static_cast<float>(d_w_opt[idx]);
        d_taum[idx] = pasr_tau_mix_sst_f32(k, w, mu_lam * inv_rho, pcfg.C_mix);
        continue;
    }

    // Algebraic turbulence (--turb 1) local strain & mu_t estimate for PaSR tau_m
    const int i = static_cast<int>(idx % nx);
    const int j = static_cast<int>(idx / nx);
    const int il = (i > 0) ? (i - 1) : 0;
    const int ir = (i + 1 < nx) ? (i + 1) : (nx - 1);
    const int jb = (j > 0) ? (j - 1) : 0;
    const int jt = (j + 1 < ny) ? (j + 1) : (ny - 1);
    auto vel_at = [&](int ci, int cj, float& uo, float& vo, float& ro) {
        std::size_t id = static_cast<std::size_t>(cj) * nx + ci;
        float r = 0.0f;
        for (int sp = 0; sp < NS; ++sp) {
            float rs = static_cast<float>(d_U[static_cast<std::size_t>(sp) * n + id]);
            if (rs > 0.0f) r += rs;
        }
        if (r < 1e-10f) r = 1e-10f;
        ro = r; uo = static_cast<float>(d_U[IDX_RHOU * n + id]) / r; vo = static_cast<float>(d_U[IDX_RHOV * n + id]) / r;
        frame.local(uo, vo);
    };
    float ul, vl, rl, ur, vr, rr, ub, vb, rb, ut, vt, rt;
    vel_at(il, j, ul, vl, rl); vel_at(ir, j, ur, vr, rr);
    vel_at(i, jb, ub, vb, rb); vel_at(i, jt, ut, vt, rt);
    const float h = d_hmin_opt ? fmaxf(static_cast<float>(d_hmin_opt[idx]), 1e-9f) : (1.0f / static_cast<float>(inv_dx));
    const float inv_2h = 0.5f / h;
    const float dudx = (ur - ul) * inv_2h, dvdx = (vr - vl) * inv_2h;
    const float dudy = (ut - ub) * inv_2h, dvdy = (vt - vb) * inv_2h;
    const float drdx = (rr - rl) * inv_2h, drdy = (rt - rb) * inv_2h;
    const float shear = dudy + dvdx;
    const float S_mag = sqrtf(fmaxf(2.0f * (dudx * dudx + dvdy * dvdy) + shear * shear, 0.0f));
    const float yw = d_ywall_opt ? static_cast<float>(d_ywall_opt[idx]) : frame.wall_distance(i,j,h);
    const float R = R_r * inv_rho;
    const float a = sqrtf((1.f+R/cv)*R*T);
    const float mu_t = compute_cell_mu_t_f32(rho, mu_lam, a, dudx, dudy, dvdx, dvdy, drdx, drdy, h, yw, tcfg);
    d_taum[idx] = pasr_tau_mix_alg_f32(rho, mu_lam, mu_t, S_mag, pcfg.C_mix);
    }
}

// 先推进一次化学子步，将尚有剩余时间的单元编号和余量一起入队。
template <bool DO_VT>
__global__ __launch_bounds__(128)
void chem_tier1_gridstride_kernel(
    std::size_t n, double dt_scale, bool is_neq, bool use_lts,
    const double* __restrict__ d_dt,
    const double* __restrict__ d_dt_cell,
    const int* __restrict__ d_active_cnt,
    const int* __restrict__ active_idx,
    const double* __restrict__ d_vt_table,
    double* __restrict__ U,
    double* __restrict__ Tv_hint,
    int* __restrict__ stiff_idx,
    double* __restrict__ stiff_trem,
    int* __restrict__ stiff_cnt,
    const float* __restrict__ d_taum_opt,
    float pasr_kmin, Failure2D* failure, const double* time, bool foreground) {
    int n_active = *d_active_cnt;
    double dt_g = (*d_dt) * dt_scale;
    int stride = gridDim.x * blockDim.x;
    for (int a = blockIdx.x * blockDim.x + threadIdx.x; a < n_active; a += stride) {
        // The last group can be a partial warp. Capture the participating
        // lanes before they diverge into different chemistry paths.
        const unsigned lanes = __activemask();
        std::size_t idx = static_cast<std::size_t>(active_idx[a]);
        double dt = use_lts ? (d_dt_cell[idx] * dt_scale) : dt_g;
        double Uc[NVAR];
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) Uc[k] = U[static_cast<std::size_t>(k) * n + idx];
        double tv = Tv_hint[idx];
        if constexpr (DO_VT) {
            advance_vt_cell_v4(d_mp, d_vt_meta, d_vt_table, Uc, dt, tv);
        }
        float tau_m = d_taum_opt ? d_taum_opt[idx] : 0.0f;
        double t_rem = advance_chem_single_substep(d_mp, Uc, dt, is_neq, false, tv, tau_m, pasr_kmin);
        // Failed lanes still participate in the warp ballot below.
        if (!(t_rem >= 0.)) chem_failure2d(failure, int(idx), time, foreground);
        Tv_hint[idx] = tv;
        #pragma unroll
        for (int s = 0; s < NS; ++s) U[static_cast<std::size_t>(s) * n + idx] = Uc[s];
        if (is_neq) U[IDX_RHOEV * n + idx] = Uc[IDX_RHOEV];

        bool need_more = (t_rem > 1e-18);
        unsigned mask = __ballot_sync(lanes, need_more);
        if (mask != 0) {
            int lane = threadIdx.x & 31;
            int leader = __ffs(mask) - 1;
            int base = 0;
            if (lane == leader) base = atomicAdd(stiff_cnt, __popc(mask));
            base = __shfl_sync(lanes, base, leader);
            if (need_more) {
                int pos = base + __popc(mask & ((1u << lane) - 1u));
                stiff_idx[pos] = static_cast<int>(idx);
                stiff_trem[pos] = t_rem;
            }
        }
    }
}

// 只对刚性列表补做子步，最后一次用完剩余时间。
__global__ __launch_bounds__(64, 1)
void chem_tier2_stiff_kernel(
    std::size_t n, bool is_neq,
    const int* __restrict__ d_stiff_cnt,
    const int* __restrict__ stiff_idx,
    const double* __restrict__ stiff_trem,
    double* __restrict__ U,
    double* __restrict__ Tv_hint,
    const float* __restrict__ d_taum_opt,
    float pasr_kmin, Failure2D* failure, const double* time, bool foreground) {
    int n_stiff = *d_stiff_cnt;
    int stride = gridDim.x * blockDim.x;
    for (int a = blockIdx.x * blockDim.x + threadIdx.x; a < n_stiff; a += stride) {
        std::size_t idx = static_cast<std::size_t>(stiff_idx[a]);
        double Uc[NVAR];
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) Uc[k] = U[static_cast<std::size_t>(k) * n + idx];
        double tv = Tv_hint[idx];
        double t_rem = stiff_trem[a];
        #pragma unroll 1
        for (int sub = 0; sub < 15 && t_rem > 1e-18; ++sub) {
            float tau_m = d_taum_opt ? d_taum_opt[idx] : 0.0f;
            t_rem = advance_chem_single_substep(d_mp, Uc, t_rem, is_neq, sub == 14, tv, tau_m, pasr_kmin);
        }
        if (!(t_rem >= 0.)) chem_failure2d(failure, int(idx), time, foreground);
        Tv_hint[idx] = tv;
        #pragma unroll
        for (int s = 0; s < NS; ++s) U[static_cast<std::size_t>(s) * n + idx] = Uc[s];
        if (is_neq) U[IDX_RHOEV * n + idx] = Uc[IDX_RHOEV];
    }
}

// The CFL reduction updates temperature hints. Pressure history is recorded
// separately on each accepted global step, after transport and chemistry.
// In NEQ mode, T/p/a are exact closed-form (ZERO exp() Newton iterations on Tv!).
// 同时求局部 CFL 步长、压力峰值和块内温度极值，供后续归约。
__global__ __launch_bounds__(256)
void cfl_kernel(
    std::size_t n, bool is_neq, bool use_diff, double le_override,
    double cfl, double dt_max, double dx_uniform, double wy_mesh, float speed_bound,
    const double* __restrict__ d_hmin_opt, const fick::Metric* __restrict__ diffusion,
    const double* __restrict__ U,
    double* __restrict__ Tv_hint,
    double* __restrict__ d_dt_cell,
    double* __restrict__ block_min_dt,
    double* __restrict__ block_max_T,
    double* __restrict__ block_max_dT) {
    __shared__ float s_dt[256], s_T[256], s_dT[256];
    int tid = threadIdx.x;
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + tid;

    float my_dt = 1e30f, my_T = 0.0f, my_dT = 0.0f;
    if (idx < n) {
        float rho = 0.0f, R_r = 0.0f, cv_r = 0.0f, hf0_r = 0.0f;
        float rs_loc[NS];
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            float rs = static_cast<float>(U[static_cast<std::size_t>(s) * n + idx]);
            if (rs < 0.0f) rs = 0.0f;
            rs_loc[s] = rs;
            rho   += rs;
            R_r   += rs * static_cast<float>(d_mp.sp[s].R);
            cv_r  += rs * static_cast<float>(d_mp.sp[s].cv_tr);
            hf0_r += rs * static_cast<float>(d_mp.sp[s].hf0);
        }
        if (rho < 1e-10f) rho = 1e-10f;
        const float inv_rho = 1.0f / rho;
        const float u = static_cast<float>(U[IDX_RHOU * n + idx]) * inv_rho;
        const float v = static_cast<float>(U[IDX_RHOV * n + idx]) * inv_rho;
        const float R_mix = R_r * inv_rho;
        const float cv_tr = fmaxf(cv_r * inv_rho, 1.0f);
        const float hf0   = hf0_r * inv_rho;
        const float e_int = static_cast<float>(U[IDX_RHOE * n + idx]) * inv_rho - 0.5f * (u * u + v * v);

        float T, Tv = static_cast<float>(Tv_hint[idx]), cv_sound = cv_tr;
        if (is_neq) {
            const float ev = fmaxf(0.0f, static_cast<float>(U[IDX_RHOEV * n + idx]) * inv_rho);
            T = fminf(fmaxf((e_int - ev - hf0) / cv_tr, 100.0f), 30000.0f);
        } else {
            T = solve_T_eq_f32(&d_mp, rs_loc, inv_rho, cv_tr, hf0, e_int, Tv, &cv_sound);
            Tv = T;
            Tv_hint[idx] = static_cast<double>(T);
        }
        const float a = sqrtf((1.0f + R_mix / cv_sound) * R_mix * T);
        const float h = static_cast<float>(d_hmin_opt ? d_hmin_opt[idx] : dx_uniform);
        float spd = fabsf(u) + fabsf(v - static_cast<float>(wy_mesh)) + speed_bound + 2.0f * a;
        if (use_diff) {
            const float bound = diffusion ? fmaxf(4.f / h, h * float(diffusion[idx].stiffness)) : 4.f / h;
            float d_spd = bound * static_cast<float>(max_species_diffusivity(rho, T, le_override));
            if (d_spd > spd) spd = d_spd;
        }
        my_dt = static_cast<float>(cfl) * h / fmaxf(spd, 1.0f);
        if (d_dt_cell) d_dt_cell[idx] = fmin(static_cast<double>(my_dt), dt_max);
        my_T = T; my_dT = T - Tv;
    }
    s_dt[tid] = my_dt; s_T[tid] = my_T; s_dT[tid] = my_dT;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_dt[tid + off] < s_dt[tid]) s_dt[tid] = s_dt[tid + off];
            if (s_T[tid + off]  > s_T[tid])  s_T[tid]  = s_T[tid + off];
            if (s_dT[tid + off] > s_dT[tid]) s_dT[tid] = s_dT[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_min_dt[blockIdx.x] = fmin(static_cast<double>(s_dt[0]), dt_max);
        block_max_T[blockIdx.x]  = static_cast<double>(s_T[0]);
        block_max_dT[blockIdx.x] = static_cast<double>(s_dT[0]);
    }
}

// 把各块的最小步长和温度极值归并到设备统计数组。
__global__ void update_dt_device_kernel(
    int num_blocks,
    const double* __restrict__ b_dt,
    const double* __restrict__ b_T,
    const double* __restrict__ b_dT,
    double* __restrict__ d_dt,
    double* __restrict__ d_stats3) {
    __shared__ double s0[256], s1[256], s2[256];
    int tid = threadIdx.x;
    double m0 = 1e30, m1 = 0.0, m2 = 0.0;
    for (int i = tid; i < num_blocks; i += 256) {
        if (b_dt[i] < m0) m0 = b_dt[i];
        if (b_T[i]  > m1) m1 = b_T[i];
        if (b_dT[i] > m2) m2 = b_dT[i];
    }
    s0[tid] = m0; s1[tid] = m1; s2[tid] = m2;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            if (s0[tid + off] < s0[tid]) s0[tid] = s0[tid + off];
            if (s1[tid + off] > s1[tid]) s1[tid] = s1[tid + off];
            if (s2[tid + off] > s2[tid]) s2[tid] = s2[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *d_dt = s0[0];
        d_stats3[0] = *d_dt;
        d_stats3[1] = s1[0];
        d_stats3[2] = s2[0];
    }
}

// 将背景步长等分给前景子步。
__global__ void scale_dt_kernel(const double* d_dt, double factor, double* d_dt_out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_dt_out = (*d_dt) * factor;
}

// Bound every local step by the same remaining time as the global step.
__global__ void clip_step_kernel(double* dt, double* local, size_t count, const double* time, double stop,
                                 Failure2D* status) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    double remaining = stop - *time;
    if (!i) *dt = fmin(*dt, remaining);
    if (local && i < count && local[i] > remaining) {
        if (status) atomicExch(&status->clipped, 1);
        local[i] = remaining;
    }
}

__global__ void add_time_device_kernel(const double* d_dt, double* d_time) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *d_time += *d_dt;
}

// 沿指定行定位密度梯度峰值，在其下游梯度衰减处采样压力和温度。
__global__ void probe_row_kernel(
    int nx, int ny, int row_j, double inv_2dx, bool is_neq,
    const double* __restrict__ U,
    const double* __restrict__ Tv_hint,
    double* __restrict__ probe) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || row_j < 1 || row_j >= ny - 1) return;
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    auto get_rho = [&](int i, int j) {
        std::size_t idx = static_cast<std::size_t>(j) * nx + i;
        double r = 0.0;
        for (int s = 0; s < NS; ++s) r += U[static_cast<std::size_t>(s) * n + idx];
        return r;
    };
    double gmax = 0.0; int imax = 1;
    for (int i = 1; i < nx - 1; ++i) {
        double gx = (get_rho(i + 1, row_j) - get_rho(i - 1, row_j)) * inv_2dx;
        double gy = (get_rho(i, row_j + 1) - get_rho(i, row_j - 1)) * inv_2dx;
        double g = sqrt(gx * gx + gy * gy);
        if (g > gmax) { gmax = g; imax = i; }
    }
    int iprobe = imax; double thresh = gmax / 3.0;
    for (int i = imax + 1; i < nx - 1; ++i) {
        double gx = (get_rho(i + 1, row_j) - get_rho(i - 1, row_j)) * inv_2dx;
        double gy = (get_rho(i, row_j + 1) - get_rho(i, row_j - 1)) * inv_2dx;
        if (sqrt(gx * gx + gy * gy) < thresh) { iprobe = i; break; }
    }
    std::size_t idx = static_cast<std::size_t>(row_j) * nx + iprobe;
    double Uc[NVAR];
    for (int k = 0; k < NVAR; ++k) Uc[k] = U[static_cast<std::size_t>(k) * n + idx];
    double rho, Y[NS], u, v, p, T = 1000.0, Tv = Tv_hint[idx], a;
    conserved_to_primitive(d_mp, Uc, is_neq, rho, Y, u, v, p, T, Tv, a);
    probe[0] = (iprobe + 0.5) / (2.0 * inv_2dx);
    probe[1] = p; probe[2] = T; probe[3] = T - Tv;
    if constexpr (!ODW_USE_REDUCED_H2_SOLVER)
        for (int s = 0; s < NS; ++s) probe[4 + s] = Y[s];
}

// 先按均匀来流初始化，指定的初始区域在两套网格准备好后应用。
__global__ void init_field_kernel(std::size_t n, double T1, double p1,
                                  double* U, double* Tv_hint, double* p_max, double* d_time) {
    std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx == 0 && d_time) *d_time = 0.0;
    if (idx >= n) return;
    #pragma unroll
    for (int k = 0; k < NVAR; ++k) U[static_cast<std::size_t>(k) * n + idx] = d_U_in[k];
    Tv_hint[idx] = T1;
    p_max[idx] = p1;
}

int main(int argc, char** argv) try {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h"))
        return odw2d::print_help(argv[0], false);
    auto options = parse_options_2d(argc, argv);
    auto& cfg = options.cfg;
    auto& tcfg = options.tcfg;
    const auto& pcfg = options.pasr;
    const int turb_mode = options.mode;
    bool use_graph = options.graph && !cfg.run.init_only;
    int sync_batch = 200;
    auto profile = cfg.inflow.view();
    if (profile.unsteady()) sync_batch = 20;
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));

    bool use_curv = !cfg.grid_file.empty();
    CurvilinearGridHost curv_host;
    CurvilinearGridDevice curv_dev;
    int nx = 0, ny = 0;
    // Plot3D 使用文件内的节点数，二维重叠网格只接受笛卡尔背景。
    if (use_curv) {
        if (!load_plot3d_2d(cfg.grid_file, curv_host)) {
            std::cerr << "ERROR: Failed to load Plot3D grid: " << cfg.grid_file << "\n";
            return 1;
        }
        nx = curv_host.nx;
        ny = curv_host.ny;
    } else {
        if (std::round(cfg.Lx / cfg.dx) > INT_MAX-32 || std::round(cfg.Ly / cfg.dx) < 1)
            throw std::invalid_argument("Invalid grid dimension for --dx");
        nx = static_cast<int>(std::round(cfg.Lx / cfg.dx));
        ny = static_cast<int>(std::round(cfg.Ly / cfg.dx));
    }
    std::size_t n = static_cast<std::size_t>(nx) * ny;
    tcfg.i_wedge = wedge_start(nx, cfg.dx, curv_host, cfg.wedge_x);
    tcfg.top_outflow = cfg.top_outflow;
    double inv_dx = 1.0 / cfg.dx;
    const bool harmonic_moving = cfg.harmonic_motion();
    const bool moving = cfg.move_vy != 0. || harmonic_moving;
    if (harmonic_moving) use_graph = false; // speed now varies every step
    if (cfg.max_steps > 0 && sync_batch > cfg.max_steps) sync_batch = cfg.max_steps;
    if (harmonic_moving && sync_batch > 20) sync_batch = 20;

    MechParams mp = cfg.mechanism();
    preview_inflow(cfg);
    WuVtTableHost vt;
    if (cfg.chem) vt.build(mp);
    double U_in[NVAR];
    compute_inflow_conserved(mp, cfg, U_in);

    OversetDevice ov;
    OversetConfig ov_cfg;
    if (cfg.use_overset) {
        ov_cfg.enabled = true;
        ov_cfg.x0 = cfg.ov_x0;
        ov_cfg.y0 = cfg.ov_y0;
        ov_cfg.Lx_fg = cfg.ov_lx;
        ov_cfg.Ly_fg = cfg.ov_ly;
        ov_cfg.dx_fg = cfg.ov_dx;
        ov_cfg.alpha_deg = cfg.ov_alpha;
        ov_cfg.vy_fg = cfg.move_vy;
        CK(ov.allocate(nx, ny, cfg.dx, ov_cfg, true));
    }
    const size_t nf = ov.fg_size();
    mesh_quality::Reports meshes;
    const auto& limits = cfg.run.quality;
    if (limits.enabled()) {
        meshes.add("bg", mesh_quality::structured(curv_host, nx, ny, cfg.dx), limits);
        if (nf) meshes.add("fg", mesh_quality::uniform(ov.fg_nx, ov.fg_ny, ov.fg_dx), limits);
    }
    restart::Checkpoint cp(layout2d(options, nx, ny, ov.fg_nx, ov.fg_ny, curv_host, mp));
    cp.initialize(cfg);
    auto fg_centre = [&](size_t i, double& x, double& y) {
        ov.fg_center(i % ov.fg_nx, i / ov.fg_nx, x, y);
    };
    reliability::PointLog points(cfg.run, 2);
    locate_points_2d(points, cfg, curv_host, nx, n, nf, fg_centre, [&](size_t i, bool fg) {
        return (fg ? overset_fg_kind(ov, i) : overset_bg_kind(ov, i)) == overset_detail::field;
    });
    const size_t history_bytes = cfg.run.save.empty() ? 0 : cp.layout.count() * sizeof(double);
    std::vector<fick::Metric> host_diffusion;
    if (cfg.use_diffusion && use_curv) host_diffusion = fick::metrics(curv_host);
    const size_t diffusion_bytes = host_diffusion.size() * sizeof(fick::Metric);
    reliability::Performance perf("odw2d_gpu", n + nf,
                                  history_bytes + diffusion_bytes + points.bytes() +
                                  reliability::History::bytes(cfg.run, n) +
                                  device_bytes2d(options, nx, ny, nf, vt.bytes(), curv_host));
    perf.meshes = std::move(meshes);
    if (cfg.run.dry) {
        initial_2d(cfg, mp, curv_host, nx, n, nf, fg_centre);
        perf.preflight();
        return 0;
    }
    if (use_curv) curv_dev.upload(curv_host);
    fick::Metric* diffusion = nullptr;
    if (diffusion_bytes) {
        CK(cudaMalloc(&diffusion, diffusion_bytes));
        CK(cudaMemcpy(diffusion, host_diffusion.data(), diffusion_bytes, cudaMemcpyHostToDevice));
        std::vector<fick::Metric>().swap(host_diffusion);
    }
    double* history = nullptr;
    if (history_bytes) CK(cudaMalloc(&history, history_bytes));
    Failure2D *failure, status{0, -1, 0, 0};
    CK(cudaMalloc(&failure, sizeof(status)));
    CK(cudaMemcpyToSymbol(d_mp,      &mp,      sizeof(MechParams)));
    CK(cudaMemcpyToSymbol(d_vt_meta, &vt.meta, sizeof(WuVtTableMeta)));
    CK(cudaMemcpyToSymbol(d_U_in,    U_in,     NVAR * sizeof(double)));

    InflowPoint* d_csv = nullptr;
    double *d_face_y = nullptr, *d_faces = nullptr;
    // 仅自定义来流分配逐面状态，CSV 数据另拷到显存。
    if (profile.active()) {
        auto y = inlet_face_y(nx, ny, cfg.dx, curv_host);
        CK(cudaMalloc(&d_face_y, y.size() * sizeof(double)));
        CK(cudaMemcpy(d_face_y, y.data(), y.size() * sizeof(double), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_faces, y.size() * NVAR * sizeof(double)));
        if (profile.count) {
            auto bytes = profile.count * sizeof(InflowPoint);
            CK(cudaMalloc(&d_csv, bytes));
            CK(cudaMemcpy(d_csv, profile.points, bytes, cudaMemcpyHostToDevice));
            profile.points = d_csv;
        }
    }
    MechParams* d_mp_dev = nullptr;
    double* d_U_in_dev = nullptr;
    CK(cudaMalloc(&d_mp_dev, sizeof(MechParams)));
    CK(cudaMalloc(&d_U_in_dev, NVAR * sizeof(double)));
    CK(cudaMemcpy(d_mp_dev, &mp, sizeof(MechParams), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_U_in_dev, U_in, NVAR * sizeof(double), cudaMemcpyHostToDevice));

    double *d_U = nullptr, *d_U1 = nullptr, *d_Tv = nullptr, *d_pmax = nullptr, *d_vt_table = nullptr;
    double *d_stiff_trem = nullptr, *d_dt = nullptr, *d_dt_fg = nullptr, *d_dt_cell = nullptr;
    double *d_time = nullptr, *d_stats3 = nullptr, *d_probe = nullptr;
    int    *d_active_idx = nullptr, *d_active_cnt = nullptr, *d_stiff_idx = nullptr, *d_stiff_cnt = nullptr;
    CK(cudaMalloc(&d_U,          n * NVAR * sizeof(double)));
    CK(cudaMalloc(&d_U1,         n * NVAR * sizeof(double)));
    CK(cudaMalloc(&d_Tv,         n * sizeof(double)));
    CK(cudaMalloc(&d_pmax,       n * sizeof(double)));
    if (cfg.chem) {
        CK(cudaMalloc(&d_vt_table,   vt.bytes()));
        CK(cudaMalloc(&d_active_idx, n * sizeof(int)));
        CK(cudaMalloc(&d_active_cnt, sizeof(int)));
        CK(cudaMalloc(&d_stiff_idx,  n * sizeof(int)));
        CK(cudaMalloc(&d_stiff_trem, n * sizeof(double)));
        CK(cudaMalloc(&d_stiff_cnt,  sizeof(int)));
    }
    CK(cudaMalloc(&d_dt,         sizeof(double)));
    CK(cudaMalloc(&d_dt_fg,      sizeof(double)));
    CK(cudaMalloc(&d_dt_cell,    n * sizeof(double)));
    CK(cudaMalloc(&d_time,       sizeof(double)));
    CK(cudaMalloc(&d_stats3,     3 * sizeof(double)));
    CK(cudaMalloc(&d_probe,      2 * output::probe_width * sizeof(double)));
    if (cfg.chem) CK(cudaMemcpy(d_vt_table, vt.table.data(), vt.bytes(), cudaMemcpyHostToDevice));

    int cfl_blocks = static_cast<int>((n + 255) / 256);
    double *d_bdt = nullptr, *d_bT = nullptr, *d_bdT = nullptr;
    CK(cudaMalloc(&d_bdt, cfl_blocks * sizeof(double)));
    CK(cudaMalloc(&d_bT,  cfl_blocks * sizeof(double)));
    CK(cudaMalloc(&d_bdT, cfl_blocks * sizeof(double)));

    // Optional 2-equation kOmegaSST device state (--turb 2)
    SSTDevice sst;
    if (turb_mode == 2) {
        sst.k_in = options.kin;
        sst.omega_in = options.win;
        sst.allocate(nx, ny, cfg.dx, use_curv ? curv_host.y_wall.data() : nullptr);
    }

    // Optional Overset foreground subgrid setup
    SSTDevice fg_sst;
    GpuTurbConfig fg_tcfg = tcfg;
    float* d_fg_taum = nullptr;
    int ov_substeps = 1;
    int *d_fg_act_idx = nullptr, *d_fg_stiff_idx = nullptr;
    double *d_fg_stiff_trem = nullptr;
    // 按两套网格的间距比确定每个背景步中的前景子步数。
    if (cfg.use_overset) {
        CK(ov.allocate(nx, ny, cfg.dx, ov_cfg));
        fg_tcfg.i_wedge = 0;
        while (fg_tcfg.i_wedge < ov.fg_nx &&
               ov.x0 + (fg_tcfg.i_wedge + 0.5)*ov.fg_dx*ov.cos_a < cfg.wedge_x)
            ++fg_tcfg.i_wedge;
        if (turb_mode == 2) {
            std::vector<double> wall(ov.fg_size());
            for (int j = 0; j < ov.fg_ny; ++j)
                for (int i = 0; i < ov.fg_nx; ++i) {
                    double x, y;
                    ov.fg_center(i, j, x, y);
                    wall[size_t(j)*ov.fg_nx+i] = std::max(y, 0.5*ov.fg_dx);
                }
            fg_sst.k_in = options.kin;
            fg_sst.omega_in = options.win;
            fg_sst.allocate(ov.fg_nx, ov.fg_ny, ov.fg_dx, wall.data());
        }
        if (pcfg.enabled) {
            CK(cudaMalloc(&d_fg_taum, ov.fg_size() * sizeof(float)));
            CK(cudaMemset(d_fg_taum, 0, ov.fg_size() * sizeof(float)));
        }
        ov_substeps = std::max(1, static_cast<int>(std::ceil(cfg.dx / ov.fg_dx)));
        if (cfg.chem) {
            CK(cudaMalloc(&d_fg_act_idx,    ov.fg_size() * sizeof(int)));
            CK(cudaMalloc(&d_fg_stiff_idx,  ov.fg_size() * sizeof(int)));
            CK(cudaMalloc(&d_fg_stiff_trem, ov.fg_size() * sizeof(double)));
        }
    }

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    const TransportFrame fg_frame{ov.d_fg_iblank, float(ov.cos_a), float(ov.sin_a), float(ov.y0)};
    init_field_kernel<<<cfl_blocks, 256, 0, stream>>>(n, cfg.initial_tv(), cfg.p1, d_U, d_Tv, d_pmax, d_time);
    auto refresh_faces = [&]() {
        update_inlet<<<(nx + ny + 127) / 128, 128, 0, stream>>>(
            nx + ny, d_face_y, d_time, profile, base_inflow(cfg), cfg.Ly, cfg.is_neq, cfg.theta_deg,
            d_faces);
    };
    if (profile.active() && !profile.unsteady()) refresh_faces();
    if (cfg.use_overset) {
        int fg_blocks = static_cast<int>((ov.fg_size() + 255) / 256);
        overset_classify_iblank_kernel<<<cfl_blocks, 256, 0, stream>>>(ov.geometry(), ov.d_bg_iblank);
        overset_classify_fg_kernel<<<fg_blocks, 256, 0, stream>>>(ov.geometry(), ov.d_fg_iblank);
        // Initialize the same uniform state as the CPU, including pressure
        // history. Initial boxes are applied independently on both grids below.
        init_field_kernel<<<fg_blocks, 256, 0, stream>>>(
            nf, cfg.initial_tv(), cfg.p1, ov.d_U_fg, ov.d_Tv_fg, ov.d_pmax_fg, nullptr);
    }

    if (!cfg.initial_boxes.empty()) {
        CK(cudaStreamSynchronize(stream));
        initial_2d(cfg, mp, curv_host, nx, n, nf, fg_centre,
                   {d_U, d_Tv, d_pmax}, {ov.d_U_fg, ov.d_Tv_fg, ov.d_pmax_fg});
    }

    double h_time = 0., y_wall = 0.;
    int step = 0;
    auto transfer = [&](restart::Frame& f, bool load, double* staging = nullptr) {
        if (!staging) CK(cudaStreamSynchronize(stream));
        size_t pos = 0;
        if (!load) {
            f.data.clear();
            if (!staging) f.data.reserve(cp.layout.count());
            f.time = h_time;
            f.wall = y_wall;
            f.step = step;
        } else {
            h_time = f.time;
            y_wall = f.wall;
            step = f.step;
            CK(cudaMemcpy(d_time, &h_time, sizeof(double), cudaMemcpyHostToDevice));
        }
        fields2d(f, load, pos, n, d_U, d_Tv, d_pmax, sst.d_k, sst.d_omega, staging, stream);
        if (nf)
            fields2d(f, load, pos, nf, ov.d_U_fg, ov.d_Tv_fg, ov.d_pmax_fg, fg_sst.d_k, fg_sst.d_omega,
                     staging, stream);
    };
    if (!cfg.run.load.empty()) {
        transfer(cp.current, true);
    }
    auto validate = [&](bool accepted = false) {
        validate2d<<<cfl_blocks, 256, 0, stream>>>(d_mp_dev, cfg.is_neq, n, d_U, d_Tv, sst.d_k, sst.d_omega,
                                                   failure, d_time, accepted ? d_pmax : nullptr);
        if (nf)
            validate2d<<<(nf + 255) / 256, 256, 0, stream>>>(d_mp_dev, cfg.is_neq, nf, ov.d_U_fg, ov.d_Tv_fg,
                                                             fg_sst.d_k, fg_sst.d_omega, failure, d_time,
                                                             accepted ? ov.d_pmax_fg : nullptr);
    };
    auto check_state = [&] {
        CK(cudaMemcpyAsync(&status, failure, sizeof(status), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        if (status.chemistry)
            throw reliability::divergence(status.cell, status.step + 1, status.time, status.chemistry == 2 ?
                "foreground implicit chemistry solve failed" : "implicit chemistry solve failed");
        if (status.cell >= 0) throw reliability::divergence(status.cell, status.step, status.time);
    };
    status.step = step;
    CK(cudaMemcpy(failure, &status, sizeof(status), cudaMemcpyHostToDevice));
    validate();
    check_state();
    reliability::History log;
    log.open(cfg.run, n);
    points.open(cfg.run);
    auto sample = [&](int accepted, double time, double wall, bool endpoint = true) {
        if (endpoint || cfg.run.history_due(accepted))
            log.sample(accepted, time, History2D{d_mp_dev, d_U, d_Tv, curv_dev.d_area, n, cfg.dx, cfg.is_neq});
        if (endpoint || cfg.run.point_due(accepted))
            points.sample(accepted, time, wall, Points2D{d_mp_dev, d_U, ov.d_U_fg, d_Tv, ov.d_Tv_fg,
                                                        n, nf, cfg.is_neq});
    };
    sample(step, h_time, y_wall);
    if (cfg.run.conservation) totals2d("initial", d_U, n, cfg.dx, curv_host);
    reliability::RunControl control(cfg.run, cfg.t_end, cfg.max_steps, step, h_time);
    if (control.running() && !cfg.run.load.empty()) transfer(cp.previous, true);
    const int first = step;
    status.step = step;
    CK(cudaMemcpy(failure, &status, sizeof(status), cudaMemcpyHostToDevice));
    if (history && !step) transfer(cp.previous, false, history);
    auto update_cfl = [&]() {
        cfl_kernel<<<cfl_blocks, 256, 0, stream>>>(
            n, cfg.is_neq, cfg.use_diffusion, cfg.lewis_num, cfg.cfl, cfg.dt_max, cfg.dx,
            cfg.move_vy, float(cfg.oscillatory_speed_bound()),
            use_curv ? curv_dev.d_hmin : nullptr, diffusion,
            d_U, d_Tv, d_dt_cell, d_bdt, d_bT, d_bdT);
        update_dt_device_kernel<<<1, 256, 0, stream>>>(cfl_blocks, d_bdt, d_bT, d_bdT, d_dt, d_stats3);
    };
    auto clip_step = [&]() {
        clip_step_kernel<<<cfg.use_lts ? cfl_blocks : 1, 256, 0, stream>>>(
            d_dt, cfg.use_lts ? d_dt_cell : nullptr, n, d_time, cfg.t_end, history ? failure : nullptr);
    };

    const char* turb_tag = (turb_mode == 2) ? (tcfg.use_pysr ? ", kOmegaSST+PySR" : ", kOmegaSST")
                         : (turb_mode == 1) ? (tcfg.use_pysr ? ", AlgTurb+PySR" : ", AlgTurb")
                         : "";
    float* d_taum = nullptr;
    if (pcfg.enabled && turb_mode >= 1) {
        CK(cudaMalloc(&d_taum, n * sizeof(float)));
        CK(cudaMemset(d_taum, 0, n * sizeof(float)));
    }
    double vram_mb = perf.bytes / 1048576.;
    std::cout << "GPU: " << prop.name << " (SM " << prop.major << "." << prop.minor << ", " << prop.multiProcessorCount << " SMs)\n"
              << "ODW2D GPU V4-OPT (" << (cfg.is_neq ? "NEQ" : "EQ")
              << (cfg.use_diffusion ? ", Fick-Diff" : "")
              << (turb_mode == 0 ? (tcfg.noslip_wall ? ", Laminar no-slip" : ", Inviscid") : "")
              << (cfg.use_lts ? ", LTS" : "")
              << (moving ? ", ALE-Moving" : "")
              << (use_curv ? ", Plot3D-Curvilinear" : "")
              << (cfg.use_overset ? ", Overset-2D" : "")
              << turb_tag
              << ((pcfg.enabled && turb_mode >= 1) ? "+PaSR" : "")
              << (use_graph ? ", CUDA-Graph" : "")
              << ") grid=" << nx << "x" << ny
              << (cfg.use_overset ? (" + fg " + std::to_string(ov.fg_nx) + "x" + std::to_string(ov.fg_ny)) : "")
              << " (VRAM=" << std::fixed << std::setprecision(1) << vram_mb << " MiB)\n";

    CK(cudaFuncSetAttribute(convective_rk2_fused_kernel<1>,
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared));
    CK(cudaFuncSetAttribute(convective_rk2_fused_kernel<2>,
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared));
    dim3 blk_conv(BX, BY);
    dim3 grd_conv((nx + BX - 1) / BX, (ny + BY - 1) / BY);
    int persistent_blocks = prop.multiProcessorCount * 8;

    int row1 = std::max(1, std::min(ny - 2, static_cast<int>(std::round(options.py1 / cfg.dx))));
    int row2 = std::max(1, std::min(ny - 2, static_cast<int>(std::round(options.py2 / cfg.dx))));
    std::ofstream fprobe;
    if (!use_curv && !cfg.run.init_only) {
        auto probes = cfg.out_prefix + (cfg.is_neq ? "_neq" : "_eq") + "_probes.csv";
        fprobe.open(probes);
        if (!fprobe) throw std::runtime_error("Cannot open probe output");
        output::probe_header(fprobe);
    }

    // 按筛选、混合时间、首个化学子步、刚性补步的顺序提交源项计算。
    auto enqueue_source = [&](double dt_scale, std::size_t n_cells, bool use_lts_loc,
                              const double* dt_ptr, const double* dt_cell_ptr,
                              const int* iblank_ptr, int* act_idx, int* st_idx, double* st_trem,
                              double* U_ptr, double* Tv_ptr, float* taum_ptr = nullptr,
                              bool foreground = false) {
        if (!cfg.chem) return;
        int blks = static_cast<int>((n_cells + 255) / 256);
        reset_counters_kernel<<<1, 1, 0, stream>>>(d_active_cnt, d_stiff_cnt);
        build_active_list_kernel<<<blks, 256, 0, stream>>>(
            n_cells, cfg.is_neq, cfg.independent_tv(), U_ptr, iblank_ptr, act_idx, d_active_cnt);
        if (taum_ptr) {
            const SSTDevice& model = foreground ? fg_sst : sst;
            compute_pasr_taum_kernel<<<persistent_blocks, 256, 0, stream>>>(
                foreground ? ov.fg_nx : nx, foreground ? ov.fg_ny : ny,
                foreground ? 1.0/ov.fg_dx : inv_dx, cfg.is_neq, turb_mode, foreground ? fg_tcfg : tcfg,
                pcfg, foreground ? fg_frame : TransportFrame{},
                d_active_cnt, act_idx, use_curv ? curv_dev.d_hmin : nullptr,
                use_curv ? curv_dev.d_ywall : model.d_ywall,
                U_ptr, model.d_k, model.d_omega, taum_ptr);
        }
        if (cfg.is_neq) {
            chem_tier1_gridstride_kernel<true><<<persistent_blocks, 128, 0, stream>>>(
                n_cells, dt_scale, true, use_lts_loc, dt_ptr, dt_cell_ptr, d_active_cnt, act_idx, d_vt_table,
                U_ptr, Tv_ptr, st_idx, st_trem, d_stiff_cnt, taum_ptr, pcfg.kappa_min, failure, d_time, foreground);
        } else {
            chem_tier1_gridstride_kernel<false><<<persistent_blocks, 128, 0, stream>>>(
                n_cells, dt_scale, false, use_lts_loc, dt_ptr, dt_cell_ptr, d_active_cnt, act_idx, nullptr,
                U_ptr, Tv_ptr, st_idx, st_trem, d_stiff_cnt, taum_ptr, pcfg.kappa_min, failure, d_time, foreground);
        }
        chem_tier2_stiff_kernel<<<persistent_blocks, 64, 0, stream>>>(
            n_cells, cfg.is_neq, d_stiff_cnt, st_idx, st_trem, U_ptr, Tv_ptr, taum_ptr, pcfg.kappa_min,
            failure, d_time, foreground);
    };

    // Enqueues 1 full timestep with ZERO-COPY pointer swaps!
    // 一个完整时间步包含对流、可选输运、网格交换和源项。
    auto enqueue_one_step = [&](float wy_f) {
        tcfg.set_wall_velocity(wy_f);
        clip_step();
        // Replay reads the actual device clock even inside a ten-step graph.
        // 非定常入口每步刷新一次，两次 RK 计算共用同一组面值。
        if (profile.unsteady()) refresh_faces();
        auto convection = [&](auto profiled) {
            constexpr bool custom = decltype(profiled)::value;
            if (use_curv) {
                const double* bc = custom ? d_faces : d_U_in_dev;
                convective_rk2_curvilinear_tiled_kernel<1, custom><<<grd_conv, blk_conv, 0, stream>>>(
                    nx, ny, cfg.is_neq, cfg.use_lts, d_dt, d_dt_cell, curv_dev.d_area, curv_dev.d_Sxi,
                    curv_dev.d_Syi, curv_dev.d_Sxj, curv_dev.d_Syj, bc, d_mp_dev, d_U, d_U1, wy_f, cfg.top_outflow);
                convective_rk2_curvilinear_tiled_kernel<2, custom><<<grd_conv, blk_conv, 0, stream>>>(
                    nx, ny, cfg.is_neq, cfg.use_lts, d_dt, d_dt_cell, curv_dev.d_area, curv_dev.d_Sxi,
                    curv_dev.d_Syi, curv_dev.d_Sxj, curv_dev.d_Syj, bc, d_mp_dev, d_U, d_U1, wy_f, cfg.top_outflow);
            } else {
                convective_rk2_fused_kernel<1, custom><<<grd_conv, blk_conv, 0, stream>>>(
                    nx, ny, inv_dx, cfg.is_neq, cfg.use_lts, wy_f, d_dt, d_dt_cell, d_U, d_U1, d_faces, cfg.top_outflow);
                convective_rk2_fused_kernel<2, custom><<<grd_conv, blk_conv, 0, stream>>>(
                    nx, ny, inv_dx, cfg.is_neq, cfg.use_lts, wy_f, d_dt, d_dt_cell, d_U, d_U1, d_faces, cfg.top_outflow);
            }
        };
        if (profile.active())
            convection(std::true_type{});
        else
            convection(std::false_type{});

        // 2-equation kOmegaSST transport update (--turb 2), updates sst.d_mut with PySR!
        // 先更新 SST，再将涡黏度交给黏性通量核。
        if (turb_mode == 2) {
            if (use_curv) {
                sst_step_curvilinear_tiled_kernel<<<grd_conv, blk_conv, 0, stream>>>(
                    nx, ny, curv_dev.d_hmin, cfg.is_neq, tcfg, cfg.use_lts,
                    d_dt, d_dt_cell, d_mp_dev, d_U, sst.d_ywall, sst.k_in, sst.omega_in,
                    sst.d_k, sst.d_omega, sst.d_k1, sst.d_omega1, sst.d_mut);
            } else {
                sst_step_cartesian_tiled_kernel<<<grd_conv, blk_conv, 0, stream>>>(
                    nx, ny, inv_dx, cfg.is_neq, tcfg, cfg.use_lts,
                    d_dt, d_dt_cell, d_mp_dev, d_U, sst.d_ywall, sst.k_in, sst.omega_in,
                    sst.d_k, sst.d_omega, sst.d_k1, sst.d_omega1, sst.d_mut);
            }
            std::swap(sst.d_k, sst.d_k1);
            std::swap(sst.d_omega, sst.d_omega1);
        }

        // Viscous + Turbulent (+ PySR) step with ZERO-COPY pointer swap!
        if (tcfg.enabled || tcfg.noslip_wall) {
            if (use_curv) {
                turbulent_viscous_curvilinear_tiled_kernel<<<grd_conv, blk_conv, 0, stream>>>(
                    nx, ny, cfg.is_neq, tcfg, cfg.use_lts, d_dt, d_dt_cell,
                    curv_dev.d_area, curv_dev.d_hmin, curv_dev.d_ywall,
                    curv_dev.d_Sxi, curv_dev.d_Syi, curv_dev.d_Sxj, curv_dev.d_Syj,
                    d_mp_dev, d_Tv, (turb_mode == 2 ? sst.d_mut : nullptr), d_U, d_U1);
            } else {
                turbulent_viscous_step_tiled_kernel<<<grd_conv, blk_conv, 0, stream>>>(
                    nx, ny, inv_dx, cfg.is_neq, tcfg, cfg.use_lts, d_dt, d_dt_cell,
                    d_mp_dev, d_Tv, (turb_mode == 2 ? sst.d_mut : nullptr), d_U, d_U1);
            }
            std::swap(d_U, d_U1);
        }

        auto diffuse = [&](fick::Grid grid, const double* dt, const double* local,
                           double* u, const double* tv, double* cache) {
            const int blocks = int((grid.size() + 255) / 256);
            diffusion_cache<<<blocks, 256, 0, stream>>>(grid.size(), cfg.is_neq, u, tv, cache);
            species_diffusion_kernel<<<blocks, 256, 0, stream>>>(
                grid, cfg.is_neq, cfg.lewis_num, cache, dt, local, u);
        };
        if (cfg.use_diffusion)
            diffuse({nx, ny, cfg.dx, curv_dev.d_area, diffusion, cfg.use_overset ? ov.d_bg_iblank : nullptr},
                    d_dt, cfg.use_lts ? d_dt_cell : nullptr, d_U, d_Tv, d_U1);

        // 每个子步开始前由背景填前景边缘，全部子步完成后回填背景。
        if (cfg.use_overset) {
            int fg_blocks = static_cast<int>((ov.fg_size() + 255) / 256);
            ov.vy_fg = wy_f;
            scale_dt_kernel<<<1, 1, 0, stream>>>(d_dt, 1.0 / ov_substeps, d_dt_fg);
            for (int sub = 0; sub < ov_substeps; ++sub) {
                overset_interp_bg_to_fg_kernel<<<fg_blocks, 256, 0, stream>>>(
                    ov.geometry(), ov.d_bg_iblank, ov.d_fg_iblank, d_U, d_Tv, ov.d_U_fg, ov.d_Tv_fg, false,
                    sst.d_k, sst.d_omega, fg_sst.d_k, fg_sst.d_omega);
                overset_fg_step_rk2_kernel<1><<<fg_blocks, 256, 0, stream>>>(
                    ov.geometry(), d_mp_dev, cfg.is_neq, d_dt_fg, ov.d_fg_iblank, ov.d_U_fg, ov.d_U1_fg);
                overset_fg_step_rk2_kernel<2><<<fg_blocks, 256, 0, stream>>>(
                    ov.geometry(), d_mp_dev, cfg.is_neq, d_dt_fg, ov.d_fg_iblank, ov.d_U_fg, ov.d_U1_fg);
                if (fg_tcfg.enabled || fg_tcfg.noslip_wall) {
                    const int fx = ov.fg_nx, fy = ov.fg_ny;
                    const dim3 blocks((fx+BX-1)/BX, (fy+BY-1)/BY);
                    fg_tcfg.set_wall_velocity(wy_f, fg_frame);
                    if (turb_mode == 2) {
                        sst_step_cartesian_tiled_kernel<<<blocks, blk_conv, 0, stream>>>(
                            fx, fy, 1.0/ov.fg_dx, cfg.is_neq, fg_tcfg, false, d_dt_fg, nullptr,
                            d_mp_dev, ov.d_U_fg, fg_sst.d_ywall, fg_sst.k_in, fg_sst.omega_in,
                            fg_sst.d_k, fg_sst.d_omega, fg_sst.d_k1, fg_sst.d_omega1, fg_sst.d_mut, fg_frame);
                        std::swap(fg_sst.d_k, fg_sst.d_k1);
                        std::swap(fg_sst.d_omega, fg_sst.d_omega1);
                    }
                    turbulent_viscous_step_tiled_kernel<<<blocks, blk_conv, 0, stream>>>(
                        fx, fy, 1.0/ov.fg_dx, cfg.is_neq, fg_tcfg, false, d_dt_fg, nullptr,
                        d_mp_dev, ov.d_Tv_fg, fg_sst.d_mut, ov.d_U_fg, ov.d_U1_fg, fg_frame);
                    std::swap(ov.d_U_fg, ov.d_U1_fg);
                }
                if (cfg.use_diffusion)
                    diffuse({ov.fg_nx, ov.fg_ny, ov.fg_dx, nullptr, nullptr, ov.d_fg_iblank},
                            d_dt_fg, nullptr, ov.d_U_fg, ov.d_Tv_fg, ov.d_U1_fg);
                enqueue_source(1.0, ov.fg_size(), false, d_dt_fg, nullptr,
                               ov.d_fg_iblank, d_fg_act_idx, d_fg_stiff_idx, d_fg_stiff_trem,
                               ov.d_U_fg, ov.d_Tv_fg, d_fg_taum, true);
            }
            overset_interp_fg_to_bg_kernel<<<cfl_blocks, 256, 0, stream>>>(
                ov.geometry(), ov.d_bg_iblank, ov.d_U_fg, ov.d_Tv_fg, d_U, d_Tv, false,
                fg_sst.d_k, fg_sst.d_omega, sst.d_k, sst.d_omega);
        }

        enqueue_source(1.0, n, cfg.use_lts, d_dt, d_dt_cell,
                       cfg.use_overset ? ov.d_bg_iblank : nullptr,
                       d_active_idx, d_stiff_idx, d_stiff_trem, d_U, d_Tv, d_taum);
        add_time_device_kernel<<<1, 1, 0, stream>>>(d_dt, d_time);
        count_step2d<<<1, 1, 0, stream>>>(failure);
        validate(true);
    };

    // Each accepted step already includes one full source update. A startup
    // half-step would advance a hot mixture before the physical clock starts.
    CK(cudaStreamSynchronize(stream));

    // 捕获偶数步，使流场和湍流数组交换后回到原来的指针顺序。
    // Capture a 10-step CUDA Graph (even step count guarantees ping-pong pointers return to original!)
    cudaGraph_t step10_graph = nullptr;
    cudaGraphExec_t step10_exec = nullptr;
    if (use_graph) {
        double wy_const = moving ? cfg.move_vy : 0.0;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int s10 = 0; s10 < 10; ++s10) {
            enqueue_one_step(static_cast<float>(wy_const));
        }
        CK(cudaStreamEndCapture(stream, &step10_graph));
        CK(cudaGraphInstantiate(&step10_exec, step10_graph, nullptr, nullptr, 0));
    }

    double next_snap =
        cfg.snap_interval > 0 ? (std::floor(h_time / cfg.snap_interval) + 1) * cfg.snap_interval : cfg.t_end;
    double h_stats3[3]{}, h_probe[2 * output::probe_width]{};
    int h_act = 0, h_stiff = 0, snap_id = 0;
    auto write_snapshot = [&](const std::string& suffix) {
        const auto prefix = cfg.out_prefix + (cfg.is_neq ? "_neq" : "_eq");
        cfg.check_snapshot(prefix, suffix, cfg.use_overset);
        output::Tecplot dat(cfg.tecplot, prefix + suffix, h_time);
        auto download = [](auto* dev, size_t count) {
            std::vector<std::remove_pointer_t<decltype(dev)>> host(dev ? count : 0);
            if (dev) CK(cudaMemcpy(host.data(), dev, count * sizeof(*dev), cudaMemcpyDeviceToHost));
            return host;
        };
        auto write_zone = [&](bool fg, const CurvilinearGridHost& grid) {
            const bool turbulence = cfg.full_out && turb_mode == 2;
            const SSTDevice& model = fg ? fg_sst : sst;
            const size_t count = fg ? ov.fg_size() : n;
            auto k = download(turbulence ? model.d_k : nullptr, count);
            auto w = download(turbulence ? model.d_omega : nullptr, count);
            auto mut = download(turbulence && !cfg.run.init_only ? model.d_mut : nullptr, count);
            auto tau = download(cfg.full_out && !cfg.run.init_only ? (fg ? d_fg_taum : d_taum) : nullptr, count);
            auto diagnostics = [&](size_t i) -> output::Turbulence {
                if (!turbulence) return {};
                return {k[i], w[i], mut.empty() ? 0.f : mut[i]};
            };
            output::zone2d(dat, prefix + (fg ? "_fg" : "") + suffix, fg, cfg, mp,
                           fg ? grid.nx : nx, fg ? grid.ny : ny, grid, y_wall,
                           download(fg ? ov.d_U_fg : d_U, count * NVAR),
                           download(fg ? ov.d_pmax_fg : d_pmax, count),
                           download(fg ? ov.d_fg_iblank : ov.d_bg_iblank, count),
                           diagnostics, tau.empty() ? nullptr : tau.data(), pcfg.kappa_min);
        };
        write_zone(false, curv_host);
        if (cfg.use_overset) {
            CurvilinearGridHost grid;
            grid.nx = ov.fg_nx;
            grid.ny = ov.fg_ny;
            for (int j = 0; j <= grid.ny; ++j)
                for (int i = 0; i <= grid.nx; ++i) {
                    double x, y;
                    ov.to_world(i * ov.fg_dx, j * ov.fg_dx, x, y);
                    grid.x_node.push_back(x);
                    grid.y_node.push_back(y);
                }
            if (!curvilinear_detail::compute_metrics(grid, "overset"))
                throw std::runtime_error("Invalid foreground grid");
            write_zone(true, grid);
        }
        dat.close();
        if (cfg.tecplot) std::cout << "  -> Wrote " << prefix + suffix << ".dat\n";
    };
    if (cfg.run.init_only && cfg.write_fields()) write_snapshot("_init");
    auto wall0 = std::chrono::steady_clock::now();

    auto checkpoint = [&](int accepted, double time, double wall) {
        transfer(cp.current, false);
        cp.current.step = accepted;
        cp.current.time = time;
        cp.current.wall = wall;
        if (accepted > first) {
            cp.previous.data.clear();
            cp.previous.append(history, cp.layout.count());
        }
        cp.save(cfg.run.save);
    };

    // Recompute CFL every harmonic step or every ten fixed-speed steps.
    while (control.running()) {
        if (history && step) {
            if (cfg.use_lts) check_state();
            if (!status.clipped) transfer(cp.previous, false, history);
        }
        update_cfl();
        CK(cudaMemcpyAsync(h_stats3, d_stats3, sizeof(h_stats3), cudaMemcpyDeviceToHost, stream));
        check_state();
        double dt = h_stats3[0];
        if (!(std::isfinite(dt) && h_time + dt > h_time))
            throw std::runtime_error("Invalid CFL time step");
        // Count only the steps that fit. Match the stream's sequence of
        // double additions, including the shortened last step. A partial
        // graph would change ping-pong parity, so submit its tail directly.
        const double prev_time = h_time;
        const int limit = std::min(harmonic_moving ? 1 : 10,
                                   (cfg.max_steps ? cfg.max_steps : INT_MAX) - step);
        int batch = 0;
        double last_dt = dt;
        while (batch < limit && h_time < cfg.t_end) {
            last_dt = std::min(dt, cfg.t_end - h_time);
            h_time += last_dt;
            ++batch;
        }
        if (use_graph && batch == 10 && cfg.run.next_event(step) >= step + batch)
            CK(cudaGraphLaunch(step10_exec, stream));
        else {
            // Keep the ten-step CFL cadence and pointer parity. Only batches with
            // an interior event need individual launches and a partial readback.
            double time = prev_time;
            for (int b = 1; b <= batch; ++b) {
                const double accepted_dt = std::min(dt, cfg.t_end - time);
                enqueue_one_step(static_cast<float>(mean_mesh_vy(cfg, time, accepted_dt)));
                time += accepted_dt;
                if (b < batch && (cp.due(cfg.run, step + b) || cfg.run.sample_due(step + b))) {
                    check_state();
                    if (cfg.run.sample_due(step + b))
                        sample(step + b, time, mesh_displacement(cfg, time), false);
                    if (cp.due(cfg.run, step + b))
                        checkpoint(step + b, time, mesh_displacement(cfg, time));
                }
            }
        }
        step += batch;
        y_wall = mesh_displacement(cfg, h_time);
        control.accepted(step, h_time, wall0);
        if (control.running() && (cp.due(cfg.run, step) || cfg.run.sample_due(step))) {
            check_state();
            if (cfg.run.sample_due(step)) sample(step, h_time, y_wall, false);
            if (cp.due(cfg.run, step)) checkpoint(step, h_time, y_wall);
        }
        if (control.running() && step % sync_batch && h_time < next_snap) continue;

        if (!use_curv) {
            probe_row_kernel<<<1, 1, 0, stream>>>(nx, ny, row1, 0.5 * inv_dx, cfg.is_neq, d_U, d_Tv, d_probe);
            probe_row_kernel<<<1, 1, 0, stream>>>(nx, ny, row2, 0.5 * inv_dx, cfg.is_neq, d_U, d_Tv, d_probe + output::probe_width);
            CK(cudaMemcpyAsync(h_probe, d_probe, 2 * output::probe_width * sizeof(double), cudaMemcpyDeviceToHost, stream));
        }
        CK(cudaMemcpyAsync(&h_time, d_time, sizeof(double), cudaMemcpyDeviceToHost, stream));
        if (cfg.chem) {
            CK(cudaMemcpyAsync(&h_act,   d_active_cnt, sizeof(int),        cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(&h_stiff, d_stiff_cnt,  sizeof(int),        cudaMemcpyDeviceToHost, stream));
        }
        check_state();
        if (!use_curv) {
            fprobe << std::setprecision(8) << h_time * 1e6;
            for (double v : h_probe) fprobe << ',' << v;
            fprobe << '\n';
        }

        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
        double ms_step = elapsed * 1e3 / (step - first);
        std::cout << "step=" << step << " t=" << std::defaultfloat << std::setprecision(12) << h_time * 1e6
                  << " us dt_min=" << std::fixed << std::setprecision(3) << last_dt * 1e9 << " ns active=" << (100.0 * h_act / n)
                  << "% stiff=" << (100.0 * h_stiff / n) << "% maxT=" << std::setprecision(1) << h_stats3[1]
                  << " K max(T-Tv)=" << h_stats3[2] << " K"
                  << (moving ? (" y_wall=" + std::to_string(y_wall * 1e6) + "um") : "")
                  << " | " << std::setprecision(2) << ms_step << " ms/step\n";

        bool done = !control.running();
        // 批末达到快照时间或结束时写出结果，输出前用前景数据补齐背景洞区。
        if (h_time >= next_snap || done) {
            if (cfg.use_overset) {
                overset_interp_fg_to_bg_kernel<<<cfl_blocks, 256, 0, stream>>>(
                    ov.geometry(), ov.d_bg_iblank, ov.d_U_fg, ov.d_Tv_fg, d_U, d_Tv, true,
                    fg_sst.d_k, fg_sst.d_omega, sst.d_k, sst.d_omega);
                CK(cudaStreamSynchronize(stream));
            }
            if (cfg.snap_interval > 0) next_snap = (std::floor(h_time / cfg.snap_interval) + 1) * cfg.snap_interval;
            if (cfg.write_fields()) write_snapshot("_snap" + std::to_string(++snap_id));
        }
    }

    sample(step, h_time, y_wall);
    const double seconds = std::chrono::duration<double>(reliability::Clock::now() - wall0).count();
    if (cfg.run.conservation) totals2d("final", d_U, n, cfg.dx, curv_host);
    if (history) {
        checkpoint(step, h_time, y_wall);
        cudaFree(history);
    }
    perf.write(cfg.run.perf, step - first, h_time, seconds, double(step - first) * (n + nf * ov_substeps),
               control, step);
    cudaFree(failure);
    if (step10_exec) cudaGraphExecDestroy(step10_exec);
    if (step10_graph) cudaGraphDestroy(step10_graph);
    cudaStreamDestroy(stream);
    if (diffusion) cudaFree(diffusion);
    curv_dev.free_dev();
    sst.free_dev();
    if (cfg.use_overset) {
        cudaFree(d_fg_taum);
        cudaFree(d_fg_act_idx); cudaFree(d_fg_stiff_idx); cudaFree(d_fg_stiff_trem);
    }
    cudaFree(d_csv);
    cudaFree(d_face_y);
    cudaFree(d_faces);
    cudaFree(d_mp_dev); cudaFree(d_U_in_dev);
    if (d_taum) cudaFree(d_taum);
    cudaFree(d_U); cudaFree(d_U1); cudaFree(d_Tv); cudaFree(d_pmax); cudaFree(d_vt_table);
    cudaFree(d_active_idx); cudaFree(d_active_cnt); cudaFree(d_stiff_idx); cudaFree(d_stiff_trem); cudaFree(d_stiff_cnt);
    cudaFree(d_dt); cudaFree(d_dt_fg); cudaFree(d_dt_cell); cudaFree(d_time); cudaFree(d_stats3); cudaFree(d_probe);
    cudaFree(d_bdt); cudaFree(d_bT); cudaFree(d_bdT);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "GPU solver error: " << e.what() << '\n';
    return 1;
}
