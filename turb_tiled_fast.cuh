// 二维笛卡尔网格的分块黏性输运和 SST 核函数。
// 每个线程块更新一个方形单元块，邻层数据供梯度和面通量复用。
// 输入包括守恒量、振动温度、湍流参数和全局或局部步长。
// 在共享内存中用单精度计算梯度、应力及扩散通量。
// 两个核分别输出更新后的流场和 k、ω、涡黏度。
#pragma once
#include "turbulence_pysr_gpu.cuh"

namespace odw2d {

// ============================================================================
// ULTRA-FAST SHARED-MEMORY TILED + FP32-FLUX COMPRESSIBLE TURBULENT KERNELS (sm_120)
// Optimized for GeForce RTX 5060 (sm_120, 1:64 FP64:FP32 throughput ratio):
// 1. turbulent_viscous_step_tiled_kernel:
//    - Loads 20x20 FP32 primitive halo + 18x18 FP32 species (s_Y[NS]) & ev tile ONCE
//      into shared memory (~28.4 KB/block -> 0 neighbor global reads in 4-face loop!).
//    - Computes gradients, mu_t (algebraic+PySR or external kOmegaSST), viscous stress,
//      heat flux, and turbulent species/ev diffusion 100% in FP32.
//    - Accumulates conservative updates & species mass renormalization in FP64.
// 2. sst_step_cartesian_tiled_kernel:
//    - Loads 18x18 FP32 halo of (rho, u, v, a, mu_lam, k, omega) ONCE into shared memory.
//    - Evaluates Menter 2003 SST blending (F1/F2), production, upwind convection,
//      central diffusion, semi-implicit update, and PySR multiplier 100% in FP32.
// ============================================================================
constexpr int TBX = TILE_SIZE;
constexpr int TBY = TILE_SIZE;


// 平衡模式需从内能中迭代分离振动能，求得共同温度。
__device__ __forceinline__ float solve_T_eq_f32(
    const MechParams* __restrict__ mp,
    const float rs_loc[NS], float inv_rho,
    float cv_tr, float hf0, float e_int, float T_init) {
    float T = fminf(fmaxf(T_init, 200.0f), 15000.0f);
    if (ODW_USE_REDUCED_H2_SOLVER && T < 380.0f) return T;
    #pragma unroll 1
    for (int it = 0; it < 3; ++it) {
        float ev_mix = 0.0f, cv_vib = 0.0f;
        const float invT = 1.0f / T;
        #pragma unroll 1
        for (int sp = 0; sp < NS; ++sp) {
            const float Y = rs_loc[sp] * inv_rho;
            const int nm = mp->sp[sp].n_modes;
            if (nm <= 0 || Y <= 1e-6f) continue;
            const float yR = Y * static_cast<float>(mp->sp[sp].R);
            for (int m = 0; m < nm; ++m) {
                const float th = static_cast<float>(mp->sp[sp].theta_v[m]);
                const float x = th * invT;
                if (x < 30.0f) {
                    const float ex = __expf(x);
                    const float inv_em1 = 1.0f / (ex - 1.0f);
                    ev_mix += yR * th * inv_em1;
                    cv_vib += yR * (x * x) * ex * inv_em1 * inv_em1;
                }
            }
        }
        const float f  = cv_tr * T + hf0 + ev_mix - e_int;
        const float df = fmaxf(cv_tr + cv_vib, 1.0f);
        const float dT = f / df;
        T = fminf(fmaxf(T - dT, 150.0f), 25000.0f);
        if (fabsf(dT) < 0.2f) break;
    }
    return T;
}

__device__ __forceinline__ float sutherland_mu_f32(float T) {
    float Tc = fmaxf(T, 100.0f);
    return 1.458e-6f * Tc * sqrtf(Tc) / (Tc + 110.4f);
}

// 将无量纲流动特征代入 PySR 表达式并限制修正幅度。
__device__ __forceinline__ float eval_gpu_pysr_factor_f32(
    float S_norm, float W_norm, float M_t, float rho_grad_norm, const GpuTurbConfig& cfg) {
    if (!cfg.use_pysr || !isfinite(S_norm) || !isfinite(W_norm)
        || !isfinite(M_t) || !isfinite(rho_grad_norm)) return 1.0f;
    const float mt_ref = static_cast<float>(cfg.mt_ref);
    const float c0 = static_cast<float>(cfg.c0);
    const float c1 = static_cast<float>(cfg.c1);
    const float c2 = static_cast<float>(cfg.c2);
    const float c3 = static_cast<float>(cfg.c3);
    const float f_min = static_cast<float>(cfg.f_min);
    const float f_max = static_cast<float>(cfg.f_max);
    const float machExcess = fmaxf(0.0f, M_t * M_t - mt_ref * mt_ref);
    const float denom = 1.0f + c1 * machExcess + c2 * rho_grad_norm;
    if (denom == 0.0f) return 1.0f;
    const float f = c0 / denom + c3 * tanhf(0.1f * (S_norm - W_norm));
    if (!isfinite(f) || f_min < 0.0f || f_min > f_max) return 1.0f;
    return fmaxf(f_min, fminf(f, f_max));
}

// 未提供 SST 涡黏度时，用局部速度梯度和壁距估算。
__device__ __forceinline__ float compute_cell_mu_t_f32(
    float rho, float mu_lam, float a,
    float dudx, float dudy, float dvdx, float dvdy,
    float drhodx, float drhody, float dx, float y_wall_dist,
    const GpuTurbConfig& cfg) {
    if (!cfg.enabled || !(rho > 0.0f) || !(cfg.Cs > 0.0)) return 0.0f;
    const float shear = dudy + dvdx;
    const float S = sqrtf(fmaxf(2.0f * (dudx * dudx + dvdy * dvdy) + shear * shear, 0.0f));
    const float omega = fabsf(dvdx - dudy);
    const float y_plus = fmaxf(y_wall_dist, 0.0f) * sqrtf(rho * S / fmaxf(mu_lam, 1e-12f));
    const float Cs_f = static_cast<float>(cfg.Cs);
    const float l_m = fminf(Cs_f * dx, 0.41f * fmaxf(y_wall_dist, 0.5f * dx))
                    * (-expm1f(-y_plus * (1.0f / 26.0f)));
    const float mu_t_base = rho * l_m * l_m * S;
    const float inv_a = 1.0f / fmaxf(a, 1.0f);
    const float S_norm = S * l_m * inv_a;
    const float W_norm = omega * l_m * inv_a;
    const float rho_grad_norm = hypotf(drhodx, drhody) * dx / fmaxf(rho, 1e-10f);
    const float factor = eval_gpu_pysr_factor_f32(S_norm, W_norm, S_norm, rho_grad_norm, cfg);
    const float cap = static_cast<float>(cfg.mu_t_ratio_cap);
    return fminf(fmaxf(0.0f, mu_t_base * factor), fmaxf(0.0f, cap) * mu_lam);
}

// 先装入带两层邻居的流场，再计算各面两侧的输运系数。
__global__ __launch_bounds__(TBX * TBY)
void turbulent_viscous_step_tiled_kernel(
    int nx, int ny, double inv_dx, bool is_neq,
    GpuTurbConfig tcfg, bool use_lts,
    const double* __restrict__ d_dt,
    const double* __restrict__ d_dt_cell,
    const MechParams* __restrict__ d_mp_ptr,
    const double* __restrict__ d_Tv,
    const double* __restrict__ d_mut_ext_opt,
    const double* __restrict__ U_in,
    double* __restrict__ U_out, TransportFrame frame = {}) {
    // 20x20 halo tile of basic primitive fields (6 * 400 * 4 = 9,600 B)
    __shared__ float s_rho[TBY + 4][TBX + 4];
    __shared__ float s_u  [TBY + 4][TBX + 4];
    __shared__ float s_v  [TBY + 4][TBX + 4];
    __shared__ float s_T  [TBY + 4][TBX + 4];
    __shared__ float s_cv [TBY + 4][TBX + 4];
    __shared__ float s_mul[TBY + 4][TBX + 4];
    // 18x18 inner+1-ring tile of gradients, mu_t, species Y[NS], ev (15 * 324 * 4 = 19,440 B)
    // Total shared memory = 29,040 B (~28.4 KB/block -> fits in default 48 KB!)
    __shared__ float s_dudx[TBY + 2][TBX + 2];
    __shared__ float s_dudy[TBY + 2][TBX + 2];
    __shared__ float s_dvdx[TBY + 2][TBX + 2];
    __shared__ float s_dvdy[TBY + 2][TBX + 2];
    __shared__ float s_mut [TBY + 2][TBX + 2];
    __shared__ float s_Y   [NS][TBY + 2][TBX + 2];
    __shared__ float s_ev  [TBY + 2][TBX + 2];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TBX + tx;
    const int i0 = blockIdx.x * TBX;
    const int j0 = blockIdx.y * TBY;
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    const float inv_dx_f = static_cast<float>(inv_dx);
    const float dx_f = 1.0f / inv_dx_f;

    // Stage 1: Cooperatively load 20x20 primitive tile + 18x18 Y[NS], ev tile (100% FP32)
    #pragma unroll 1
    for (int p = tid; p < (TBX + 4) * (TBY + 4); p += TBX * TBY) {
        const int lx = p % (TBX + 4);
        const int ly = p / (TBX + 4);
        const int gi = i0 - 2 + lx;
        const int gj = j0 - 2 + ly;
        const bool wall_ghost = (gj < 0);
        const int ci = gi < 0 ? 0 : (gi >= nx ? nx - 1 : gi);
        const int cj = gj < 0 ? 0 : (gj >= ny ? ny - 1 : gj);
        const std::size_t id = static_cast<std::size_t>(cj) * nx + ci;
        const bool in_inner18 = (lx >= 1 && lx <= TBX + 2 && ly >= 1 && ly <= TBY + 2);

        float rs_loc[NS];
        float rho = 0.0f, cv_r = 0.0f, hf0_r = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            float rs = static_cast<float>(U_in[static_cast<std::size_t>(s) * n + id]);
            if (rs < 0.0f) rs = 0.0f;
            rs_loc[s] = rs;
            rho   += rs;
            cv_r  += rs * static_cast<float>(d_mp_ptr->sp[s].cv_tr);
            hf0_r += rs * static_cast<float>(d_mp_ptr->sp[s].hf0);
        }
        if (rho < 1e-10f) rho = 1e-10f;
        const float inv_rho = 1.0f / rho;
        float u = static_cast<float>(U_in[IDX_RHOU * n + id]) * inv_rho;
        float v = static_cast<float>(U_in[IDX_RHOV * n + id]) * inv_rho;
        frame.local(u, v);
        const float cv_tr = fmaxf(cv_r * inv_rho, 1.0f);
        const float hf0 = hf0_r * inv_rho;
        const float e_int = static_cast<float>(U_in[IDX_RHOE * n + id]) * inv_rho - 0.5f * (u * u + v * v);
        const float ev = is_neq ? fmaxf(0.0f, static_cast<float>(U_in[IDX_RHOEV * n + id]) * inv_rho) : 0.0f;
        float T = is_neq ? ((e_int - ev - hf0) / cv_tr) : static_cast<float>(d_Tv[id]);
        if (!is_neq) {
            T = solve_T_eq_f32(d_mp_ptr, rs_loc, inv_rho, cv_tr, hf0, e_int, T);
        }
        T = fminf(fmaxf(T, 100.0f), 30000.0f);
        // 底壁虚单元按无滑移或滑移条件反射速度。
        if (wall_ghost) {
            if (tcfg.noslip_at(ci)) u = -u;
            v = -v;
        }
        s_rho[ly][lx] = rho;
        s_u  [ly][lx] = u;
        s_v  [ly][lx] = v;
        s_T  [ly][lx] = T;
        s_cv [ly][lx] = cv_tr;
        s_mul[ly][lx] = sutherland_mu_f32(T);
        if (in_inner18) {
            const int gx = lx - 1, gy = ly - 1;
            #pragma unroll 1
            for (int s = 0; s < NS; ++s) {
                s_Y[s][gy][gx] = rs_loc[s] * inv_rho;
            }
            s_ev[gy][gx] = ev;
        }
    }
    __syncthreads();

    // 梯度的计算范围比最终更新区多一圈，保证边缘面也有两侧数据。
    // Stage 2: Compute 18x18 velocity gradients & mu_t in shared memory (100% FP32!)
    #pragma unroll 1
    for (int p = tid; p < (TBX + 2) * (TBY + 2); p += TBX * TBY) {
        const int gx = p % (TBX + 2);
        const int gy = p / (TBX + 2);
        const int sx = gx + 1, sy = gy + 1;
        const float half_inv_dx = 0.5f * inv_dx_f;
        const float dudx = half_inv_dx * (s_u[sy][sx + 1] - s_u[sy][sx - 1]);
        const float dudy = half_inv_dx * (s_u[sy + 1][sx] - s_u[sy - 1][sx]);
        const float dvdx = half_inv_dx * (s_v[sy][sx + 1] - s_v[sy][sx - 1]);
        const float dvdy = half_inv_dx * (s_v[sy + 1][sx] - s_v[sy - 1][sx]);
        s_dudx[gy][gx] = dudx;
        s_dudy[gy][gx] = dudy;
        s_dvdx[gy][gx] = dvdx;
        s_dvdy[gy][gx] = dvdy;

        const int gi = i0 - 1 + gx;
        const int gj = j0 - 1 + gy;
        const int ci = gi < 0 ? 0 : (gi >= nx ? nx - 1 : gi);
        const int cj = gj < 0 ? 0 : (gj >= ny ? ny - 1 : gj);
        if (d_mut_ext_opt) {
            s_mut[gy][gx] = static_cast<float>(d_mut_ext_opt[static_cast<std::size_t>(cj) * nx + ci]);
        } else {
            const float drhodx = half_inv_dx * (s_rho[sy][sx + 1] - s_rho[sy][sx - 1]);
            const float drhody = half_inv_dx * (s_rho[sy + 1][sx] - s_rho[sy - 1][sx]);
            const float T = s_T[sy][sx];
            const float a = sqrtf(490.0f * T);
            const float y_wall = (static_cast<float>(cj) + 0.5f) * dx_f;
            s_mut[gy][gx] = compute_cell_mu_t_f32(
                s_rho[sy][sx], s_mul[sy][sx], a,
                dudx, dudy, dvdx, dvdy, drhodx, drhody, dx_f, y_wall, tcfg);
        }
    }
    __syncthreads();

    const int i = i0 + tx;
    const int j = j0 + ty;
    if (i >= nx || j >= ny) return;
    const std::size_t idx = static_cast<std::size_t>(j) * nx + i;

    if (frame.receptor(idx)) {
        for (int k = 0; k < NVAR; ++k) U_out[k*n + idx] = U_in[k*n + idx];
        return;
    }
    const int sx = tx + 2, sy = ty + 2;
    const int gx = tx + 1, gy = ty + 1;
    const float rhoC = s_rho[sy][sx];
    const float uC   = s_u[sy][sx];
    const float vC   = s_v[sy][sx];
    const float TC   = s_T[sy][sx];
    const float cvC  = s_cv[sy][sx];
    const float mulC = s_mul[sy][sx];
    const float mutC = s_mut[gy][gx];
    const float muC  = mulC + mutC;
    const float inv_Pr_t = 1.0f / fmaxf(static_cast<float>(tcfg.Pr_t), 1e-6f);
    const float inv_Sc_t = 1.0f / fmaxf(static_cast<float>(tcfg.Sc_t), 1e-6f);
    const float cpC  = 1.4f * cvC;
    const float kC   = mulC * cpC * (1.0f / 0.72f) + mutC * cpC * inv_Pr_t;
    const float dt_loc = static_cast<float>(use_lts ? d_dt_cell[idx] : (*d_dt));

    // 根据本地步长限制扩散强度，避免显式更新跨过稳定性上限。
    // Local diffusion-number stability clamp (<= 0.20) in FP32
    const float inv_rhoC = 1.0f / rhoC;
    const float nu_max = fmaxf(fmaxf(muC * inv_rhoC, kC / fmaxf(rhoC * cvC, 1.0f)), mutC * inv_rhoC * inv_Sc_t);
    const float dnum = dt_loc * nu_max * inv_dx_f * inv_dx_f;
    const float stab_scale = (dnum > 0.20f) ? (0.20f / dnum) : 1.0f;
    const double fac = static_cast<double>(dt_loc * stab_scale * inv_dx_f);

    float dMx = 0.0f, dMy = 0.0f, dE = 0.0f, dev = 0.0f;
    float dYs[NS];
    #pragma unroll
    for (int s = 0; s < NS; ++s) dYs[s] = 0.0f;

    const float evC = s_ev[gy][gx];

    // Stage 3: 4-face flux loop — ZERO global memory reads, 100% FP32 shared-memory math!
    const int di[4] = {1, -1, 0, 0};
    const int dj[4] = {0, 0, 1, -1};
    #pragma unroll 1
    for (int dir = 0; dir < 4; ++dir) {
        const int ni = i + di[dir], nj = j + dj[dir];
        const int nsx = sx + di[dir], nsy = sy + dj[dir];
        const int ngx = gx + di[dir], ngy = gy + dj[dir];
        const float nx_f = static_cast<float>(di[dir]);
        const float ny_f = static_cast<float>(dj[dir]);

        const bool is_wall = (nj < 0);
        const bool is_interior_nb = (ni >= 0 && ni < nx && nj >= 0 && nj < ny);
        // 开放边界和滑移壁跳过黏性通量，无滑移壁保留应力且不导热。
        if (!is_interior_nb && !is_wall) continue;
        if (is_wall && !tcfg.noslip_at(i)) continue;

        const float mulN = s_mul[nsy][nsx];
        const float mutN = s_mut[ngy][ngx];
        const float mu_f  = 0.5f * (muC + mulN + mutN);
        const float mut_f = 0.5f * (mutC + mutN);
        const float cpN   = 1.4f * s_cv[nsy][nsx];
        const float kN    = mulN * cpN * (1.0f / 0.72f) + mutN * cpN * inv_Pr_t;
        const float k_f   = 0.5f * (kC + kN);

        const float uN = s_u[nsy][nsx];
        const float vN = s_v[nsy][nsx];
        float u_f = 0.5f * (uC + uN);
        float v_f = 0.5f * (vC + vN);
        float dudx_f = (di[dir] != 0) ? ((uN - uC) * nx_f * inv_dx_f) : (0.5f * (s_dudx[gy][gx] + s_dudx[ngy][ngx]));
        float dvdx_f = (di[dir] != 0) ? ((vN - vC) * nx_f * inv_dx_f) : (0.5f * (s_dvdx[gy][gx] + s_dvdx[ngy][ngx]));
        float dudy_f = (dj[dir] != 0) ? ((uN - uC) * ny_f * inv_dx_f) : (0.5f * (s_dudy[gy][gx] + s_dudy[ngy][ngx]));
        float dvdy_f = (dj[dir] != 0) ? ((vN - vC) * ny_f * inv_dx_f) : (0.5f * (s_dvdy[gy][gx] + s_dvdy[ngy][ngx]));

        if (is_wall) {
            u_f = 0.0f; v_f = 0.0f;
            dudy_f = uC * (2.0f * inv_dx_f);
            dvdy_f = vC * (2.0f * inv_dx_f);
            dudx_f = 0.0f; dvdx_f = 0.0f;
        }

        const float divu = dudx_f + dvdy_f;
        const float txx = mu_f * (2.0f * dudx_f - (2.0f / 3.0f) * divu);
        const float tyy = mu_f * (2.0f * dvdy_f - (2.0f / 3.0f) * divu);
        const float txy = mu_f * (dudy_f + dvdx_f);

        const float fx_mom = txx * nx_f + txy * ny_f;
        const float fy_mom = txy * nx_f + tyy * ny_f;
        const float q_cond = is_wall ? 0.0f : (k_f * (s_T[nsy][nsx] - TC) * inv_dx_f);

        dMx += fx_mom;
        dMy += fy_mom;
        dE  += (u_f * fx_mom + v_f * fy_mom) + q_cond;

        // 组分质量通量同时携带焓和振动能。
        // Turbulent species + vibrational diffusion 100% from shared memory!
        if (is_interior_nb && mut_f > 0.0f) {
            const float rhoD_t = (mut_f * inv_Sc_t) * inv_dx_f;
            #pragma unroll 1
            for (int s = 0; s < NS; ++s) {
                dYs[s] += rhoD_t * (s_Y[s][ngy][ngx] - s_Y[s][gy][gx]);
            }
            if (is_neq) {
                dev += rhoD_t * (s_ev[ngy][ngx] - evC);
            }
        }
    }

    // FP64 mass-conserving conservative update
    double rhoC_d = 0.0, rho_new = 0.0, Un[NS];
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const double Uc_s = U_in[static_cast<std::size_t>(s) * n + idx];
        rhoC_d += fmax(Uc_s, 0.0);
        double v_s = Uc_s + fac * static_cast<double>(dYs[s]);
        if (v_s < 0.0) v_s = 0.0;
        Un[s] = v_s;
        rho_new += v_s;
    }
    const double scale = (rho_new > 1e-30) ? (rhoC_d / rho_new) : 1.0;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        U_out[static_cast<std::size_t>(s) * n + idx] = Un[s] * scale;
    }
    frame.world(dMx, dMy);
    U_out[IDX_RHOU  * n + idx] = U_in[IDX_RHOU  * n + idx] + fac * static_cast<double>(dMx);
    U_out[IDX_RHOV * n + idx] = U_in[IDX_RHOV * n + idx] + fac * static_cast<double>(dMy);
    U_out[IDX_RHOE * n + idx] = U_in[IDX_RHOE * n + idx] + fac * static_cast<double>(dE);
    const double Uc12 = U_in[IDX_RHOEV * n + idx];
    double ev_new = is_neq ? (Uc12 + fac * static_cast<double>(dev)) : Uc12;
    if (ev_new < 0.0) ev_new = 0.0;
    U_out[IDX_RHOEV * n + idx] = ev_new;
}

// ============================================================================
// ULTRA-FAST SHARED-MEMORY TILED + 100% FP32 MENTER kOmegaSST KERNEL (sm_120)
// - Loads 18x18 halo tile of (rho, u, v, a, mu_lam, k, omega) in FP32 (9.1 KB/block).
// - All SST PDE math (F1/F2 tanhf, sqrtf, hypotf, upwind, diffusion, PySR) in FP32!
// ============================================================================
// 从同一时间层读取 k、ω，写入下一层并计算黏性步骤所需的涡黏度。
__global__ __launch_bounds__(TBX * TBY)
void sst_step_cartesian_tiled_kernel(
    int nx, int ny, double inv_dx, bool is_neq,
    GpuTurbConfig tcfg, bool use_lts,
    const double* __restrict__ d_dt,
    const double* __restrict__ d_dt_cell,
    const MechParams* __restrict__ d_mp_ptr,
    const double* __restrict__ U,
    const double* __restrict__ d_ywall,
    double k_in, double omega_in,
    const double* __restrict__ k_in_arr,
    const double* __restrict__ w_in_arr,
    double* __restrict__ k_out,
    double* __restrict__ w_out,
    double* __restrict__ d_mut, TransportFrame frame = {}) {
    __shared__ float s_rho[TBY + 2][TBX + 2];
    __shared__ float s_u  [TBY + 2][TBX + 2];
    __shared__ float s_v  [TBY + 2][TBX + 2];
    __shared__ float s_a  [TBY + 2][TBX + 2];
    __shared__ float s_mul[TBY + 2][TBX + 2];
    __shared__ float s_k  [TBY + 2][TBX + 2];
    __shared__ float s_w  [TBY + 2][TBX + 2];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TBX + tx;
    const int i0 = blockIdx.x * TBX, j0 = blockIdx.y * TBY;
    const std::size_t n = static_cast<std::size_t>(nx) * ny;
    const float inv_dx_f = static_cast<float>(inv_dx);

    #pragma unroll 1
    for (int p = tid; p < (TBX + 2) * (TBY + 2); p += TBX * TBY) {
        const int lx = p % (TBX + 2), ly = p / (TBX + 2);
        const int gi = i0 - 1 + lx, gj = j0 - 1 + ly;
        const int ci = gi < 0 ? 0 : (gi >= nx ? nx - 1 : gi);
        const int cj = gj < 0 ? 0 : (gj >= ny ? ny - 1 : gj);
        const std::size_t id = static_cast<std::size_t>(cj) * nx + ci;

        float rho = 0.0f, R_r = 0.0f, cv_r = 0.0f, hf0_r = 0.0f;
        float rs_loc[NS];
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            float rs = static_cast<float>(U[static_cast<std::size_t>(s) * n + id]);
            if (rs < 0.0f) rs = 0.0f;
            rs_loc[s] = rs;
            rho   += rs;
            R_r   += rs * static_cast<float>(d_mp_ptr->sp[s].R);
            cv_r  += rs * static_cast<float>(d_mp_ptr->sp[s].cv_tr);
            hf0_r += rs * static_cast<float>(d_mp_ptr->sp[s].hf0);
        }
        if (rho < 1e-10f) rho = 1e-10f;
        const float inv_rho = 1.0f / rho;
        float u = static_cast<float>(U[IDX_RHOU * n + id]) * inv_rho;
        float v = static_cast<float>(U[IDX_RHOV * n + id]) * inv_rho;
        const float R_mix = R_r * inv_rho;
        frame.local(u, v);
        const float cv_tr = fmaxf(cv_r * inv_rho, 1.0f);
        const float hf0   = hf0_r * inv_rho;
        const float e_int = static_cast<float>(U[IDX_RHOE * n + id]) * inv_rho - 0.5f * (u * u + v * v);
        float T;
        if (is_neq) {
            const float ev = fmaxf(0.0f, static_cast<float>(U[IDX_RHOEV * n + id]) * inv_rho);
            T = fminf(fmaxf((e_int - ev - hf0) / cv_tr, 100.0f), 30000.0f);
        } else {
            const float T_guess = fminf(fmaxf((e_int - hf0) / cv_tr, 200.0f), 15000.0f);
            T = solve_T_eq_f32(d_mp_ptr, rs_loc, inv_rho, cv_tr, hf0, e_int, T_guess);
        }
        const float a = sqrtf((1.0f + R_mix / cv_tr) * R_mix * T);
        // 壁外速度只用于近壁梯度，取值与壁面滑移选项一致。
        if (gj < 0) {
            if (tcfg.noslip_at(ci)) u = -u;
            v = -v;
        }
        s_rho[ly][lx] = rho;
        s_u  [ly][lx] = u;
        s_v  [ly][lx] = v;
        s_a  [ly][lx] = a;
        s_mul[ly][lx] = sutherland_mu_f32(T);
        s_k  [ly][lx] = fmaxf(static_cast<float>(k_in_arr[id]), 1e-12f);
        s_w  [ly][lx] = fmaxf(static_cast<float>(w_in_arr[id]), 1e-6f);
    }
    __syncthreads();

    const int i = i0 + tx, j = j0 + ty;
    if (i >= nx || j >= ny) return;
    const std::size_t idx = static_cast<std::size_t>(j) * nx + i;
    const int sx = tx + 1, sy = ty + 1;

    constexpr float beta_star = 0.09f, a1 = 0.31f;
    constexpr float sk1 = 0.85f, sk2 = 1.0f, sw1 = 0.5f, sw2 = 0.856f;
    constexpr float b1 = 0.075f, b2 = 0.0828f, g1 = 5.0f / 9.0f, g2 = 0.44f;

    const float rho = s_rho[sy][sx];
    const float u   = s_u[sy][sx], v = s_v[sy][sx];
    const float a   = s_a[sy][sx];
    const float mul = s_mul[sy][sx];
    const float kC  = s_k[sy][sx], wC = s_w[sy][sx];
    const float y   = fmaxf(static_cast<float>(d_ywall[idx]), 1e-9f);
    const float cap = static_cast<float>(tcfg.mu_t_ratio_cap);

    // 仅在来流边界固定湍流量。
    if (!frame.mask && tcfg.sst_inlet(i, j, ny)) {
        k_out[idx] = k_in;
        w_out[idx] = omega_in;
        d_mut[idx] = fmin(static_cast<double>(rho) * k_in / fmax(omega_in, 1e-6), tcfg.mu_t_ratio_cap * static_cast<double>(mul));
        return;
    }

    const float half_inv_dx = 0.5f * inv_dx_f;
    const float dudx   = half_inv_dx * (s_u[sy][sx + 1] - s_u[sy][sx - 1]);
    const float dudy   = half_inv_dx * (s_u[sy + 1][sx] - s_u[sy - 1][sx]);
    const float dvdx   = half_inv_dx * (s_v[sy][sx + 1] - s_v[sy][sx - 1]);
    const float dvdy   = half_inv_dx * (s_v[sy + 1][sx] - s_v[sy - 1][sx]);
    const float drhodx = half_inv_dx * (s_rho[sy][sx + 1] - s_rho[sy][sx - 1]);
    const float drhody = half_inv_dx * (s_rho[sy + 1][sx] - s_rho[sy - 1][sx]);
    const float dkdx   = half_inv_dx * (s_k[sy][sx + 1] - s_k[sy][sx - 1]);
    const float dkdy   = half_inv_dx * (s_k[sy + 1][sx] - s_k[sy - 1][sx]);
    const float dwdx   = half_inv_dx * (s_w[sy][sx + 1] - s_w[sy][sx - 1]);
    const float dwdy   = half_inv_dx * (s_w[sy + 1][sx] - s_w[sy - 1][sx]);

    const float shear = dudy + dvdx;
    const float S2    = 2.0f * (dudx * dudx + dvdy * dvdy) + shear * shear;
    const float S_mag = sqrtf(fmaxf(S2, 0.0f));
    const float W_mag = fabsf(dvdx - dudy);

    const float inv_rho = 1.0f / rho;
    const float nu_l = mul * inv_rho;
    const float inv_wC = 1.0f / fmaxf(wC, 1e-10f);
    const float dk_dot_dw = dkdx * dwdx + dkdy * dwdy;
    const float CD_kw = fmaxf(2.0f * rho * sw2 * dk_dot_dw * inv_wC, 1e-10f);
    const float sqrt_k = sqrtf(kC);
    const float inv_y = 1.0f / y;
    const float inv_y2 = inv_y * inv_y;
    const float term_l = 500.0f * nu_l * inv_y2 * inv_wC;
    const float term_k = sqrt_k * inv_y * inv_wC * (1.0f / beta_star);
    const float arg1 = fminf(fmaxf(term_k, term_l), 4.0f * rho * sw2 * kC / (CD_kw * y * y));
    const float arg1_2 = arg1 * arg1;
    const float F1 = tanhf(arg1_2 * arg1_2);
    const float arg2 = fmaxf(2.0f * term_k, term_l);
    const float F2 = tanhf(arg2 * arg2);

    const float sk    = F1 * sk1 + (1.0f - F1) * sk2;
    const float sw    = F1 * sw1 + (1.0f - F1) * sw2;
    const float beta  = F1 * b1  + (1.0f - F1) * b2;
    const float gamma = F1 * g1  + (1.0f - F1) * g2;

    const float mut_old = fminf(rho * a1 * kC / fmaxf(a1 * wC, S_mag * F2), cap * mul);
    const float Pk = fminf(mut_old * S2, 10.0f * beta_star * rho * kC * wC);

    const float rkC = rho * kC, rwC = rho * wC;
    float conv_k = 0.0f, conv_w = 0.0f;
    conv_k -= (u >= 0.0f ? u * (rkC - s_rho[sy][sx - 1] * s_k[sy][sx - 1])
                         : u * (s_rho[sy][sx + 1] * s_k[sy][sx + 1] - rkC)) * inv_dx_f;
    conv_k -= (v >= 0.0f ? v * (rkC - s_rho[sy - 1][sx] * s_k[sy - 1][sx])
                         : v * (s_rho[sy + 1][sx] * s_k[sy + 1][sx] - rkC)) * inv_dx_f;
    conv_w -= (u >= 0.0f ? u * (rwC - s_rho[sy][sx - 1] * s_w[sy][sx - 1])
                         : u * (s_rho[sy][sx + 1] * s_w[sy][sx + 1] - rwC)) * inv_dx_f;
    conv_w -= (v >= 0.0f ? v * (rwC - s_rho[sy - 1][sx] * s_w[sy - 1][sx])
                         : v * (s_rho[sy + 1][sx] * s_w[sy + 1][sx] - rwC)) * inv_dx_f;

    const float mu_k = mul + sk * mut_old;
    const float mu_w = mul + sw * mut_old;
    const float dt_loc = static_cast<float>(use_lts ? d_dt_cell[idx] : (*d_dt));
    const float inv_dx2 = inv_dx_f * inv_dx_f;
    const float dnum = dt_loc * fmaxf(mu_k, mu_w) * inv_rho * inv_dx2;
    const float dclamp = (dnum > 0.20f) ? (0.20f / dnum) : 1.0f;

    const float lap_k = (s_k[sy][sx + 1] + s_k[sy][sx - 1] + s_k[sy + 1][sx] + s_k[sy - 1][sx] - 4.0f * kC) * inv_dx2;
    const float lap_w = (s_w[sy][sx + 1] + s_w[sy][sx - 1] + s_w[sy + 1][sx] + s_w[sy - 1][sx] - 4.0f * wC) * inv_dx2;
    const float diff_k = mu_k * dclamp * lap_k;
    const float diff_w = mu_w * dclamp * lap_w;

    const float nu_t = fmaxf(mut_old * inv_rho, 1e-15f);
    const float prod_w = gamma * Pk / nu_t;
    const float cross_w = 2.0f * (1.0f - F1) * rho * sw2 * dk_dot_dw * inv_wC;

    float k_new = fmaxf((rkC + dt_loc * (conv_k + diff_k + Pk)) / (rho * (1.0f + dt_loc * beta_star * wC)), 1e-12f);
    float w_new = fmaxf((rwC + dt_loc * (conv_w + diff_w + prod_w + cross_w)) / (rho * (1.0f + dt_loc * beta * wC)), 1e-6f);

    // 无滑移壁抑制湍动能，按运动黏度和壁距计算比耗散率。
    if (frame.receptor(idx)) {
        k_new = kC;
        w_new = wC;
    } else if (j == 0 && tcfg.noslip_at(i)) {
        k_new = 1e-12f;
        w_new = fminf(60.0f * nu_l * inv_y2 * (1.0f / b1), 1e12f);
    }

    k_out[idx] = static_cast<double>(k_new);
    w_out[idx] = static_cast<double>(w_new);

    const float mut_sst = rho * a1 * k_new / fmaxf(a1 * w_new, S_mag * F2);
    const float inv_bw = 1.0f / fmaxf(beta_star * w_new, 1e-6f);
    const float S_norm = S_mag * inv_bw;
    const float W_norm = W_mag * inv_bw;
    const float M_t = sqrtf(2.0f * k_new) / fmaxf(a, 1.0f);
    const float rho_grad_norm = hypotf(drhodx, drhody) / (inv_dx_f * fmaxf(rho, 1e-10f));
    const float f_pysr = eval_gpu_pysr_factor_f32(S_norm, W_norm, M_t, rho_grad_norm, tcfg);
    d_mut[idx] = static_cast<double>(fminf(fmaxf(0.0f, mut_sst * f_pysr), cap * mul));
}

} // namespace odw2d
