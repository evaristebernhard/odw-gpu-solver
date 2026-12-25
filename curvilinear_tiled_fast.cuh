// 二维曲线网格的分块 CUDA 推进，包含对流、SST 和黏性输运。
// 从网格几何数组读取面矢量、面积、壁距和最小尺度。
// 每块计算的单元数由机理规模确定，按重构或求梯度所需的层数装入邻居。
// 对流按面法向求 ALE 通量，黏性项在物理坐标中求梯度。
// 流场和湍流量分别写回对应时间层，缓冲区由主程序切换。
#pragma once
#include "curvilinear_grid.cuh"
#include "k_omega_sst_gpu.cuh"

namespace odw2d {

constexpr int CTBX = TILE_SIZE;
constexpr int CTBY = TILE_SIZE;

#ifdef __CUDACC__
namespace curv_tile {

constexpr int threads = CTBX * CTBY;
constexpr int wide = CTBX + 4, inner = CTBX + 2;

__device__ __forceinline__ float minmod(float a, float b) {
    return a * b > 0.0f ? copysignf(fminf(fabsf(a), fabsf(b)), a) : 0.0f;
}

} // namespace curv_tile

// Launch all three kernels with dim3(CTBX, CTBY) and distinct input/output planes.
// STAGE 选择预测或校正，Profile 决定入口按面读取还是采用统一状态。
template <int STAGE, bool Profile = false>
__global__ __launch_bounds__(CTBX* CTBY) void convective_rk2_curvilinear_tiled_kernel(
    int nx, int ny, bool is_neq, bool use_lts, const double* d_dt_global, const double* d_dt_cell,
    const double* d_area, const double* d_Sxi, const double* d_Syi, const double* d_Sxj,
    const double* d_Syj, const double* d_U_in_dev, const MechParams* d_mp_ptr, double* U, double* U1,
    float wy_mesh = 0.0f, bool top_outflow = false) {
    static_assert(STAGE == 1 || STAGE == 2, "Invalid SSP-RK2 stage");
    using namespace curv_tile;
    __shared__ float sU[NVAR][wide][wide];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * CTBX + tx;
    const int x0 = blockIdx.x * CTBX, y0 = blockIdx.y * CTBY;
    const int i = x0 + tx, j = y0 + ty;
    const std::size_t n = std::size_t(nx) * ny, id = std::size_t(j) * nx + i;
    const double* src = STAGE == 1 ? U : U1;

    // Stage FP64 values alongside sU to avoid register spills across HLLC.
    // 末块不足整块时，块内越界行与外侧邻层使用相同的顶部条件。
    const int row = top_row(j, ny, top_outflow);
    const std::size_t src_id = std::size_t(row) * nx + i;
    __shared__ double center[NVAR][threads];
    static_assert(sizeof(center)+sizeof(sU) <= 48*1024, "Convection tile exceeds 48 KiB");
    #pragma unroll
    for (int k = 0; k < NVAR; ++k) {
        center[k][tid] = i < nx && row < ny ? src[k*n + src_id] : 0.0;
        sU[k][ty + 2][tx + 2] =
            row >= ny ? float(d_U_in_dev[(Profile ? NVAR * inlet_index(i, j, nx, ny) : 0) + k])
                    : float(center[k][tid]);
    }
    // 只补齐沿 i、j 两个方向的邻层，轴向重构不访问对角单元。
    // Two rows/columns on each side. No diagonal stencil touches the corners.
    for (int h = tid; h < 8 * CTBX; h += threads) {
        const int line = h / CTBX, pos = h % CTBX;
        const int edge = (line & 1) + ((line & 2) ? inner : 0);
        const int x = line < 4 ? pos + 2 : edge, y = line < 4 ? edge : pos + 2;
        const int gi = x0 + x - 2, gj = top_row(y0 + y - 2, ny, top_outflow);
        if (gi < nx && gj >= 0) {
            const bool inflow = gi < 0 || gj >= ny;
            const std::size_t p = std::size_t(gj)*nx + gi;
            #pragma unroll
            for (int k = 0; k < NVAR; ++k)
                sU[k][y][x] =
                    float(inflow ? d_U_in_dev[(Profile ? NVAR * inlet_index(gi, gj, nx, ny) : 0) + k]
                                 : src[k * n + p]);
        }
    }
    __syncthreads();
    if (y0 == 0) {
        // 底壁按实际面法向镜像首行，供壁面和紧邻壁面的内面共用。
        // Reflect the first row once for both the wall and the next MUSCL face.
        // The wall Riemann problem is first order and never uses row -2.
        if (ty == 0 && i < nx) {
            const int x = tx + 2;
            const float sx = float(d_Sxj[i]), sy = float(d_Syj[i]);
            const float len = hypotf(sx, sy), ax = sx / len, ay = sy / len;
            float rho = 0.0f;
            #pragma unroll
            for (int k = 0; k < NVAR; ++k) {
                const float q = sU[k][2][x];
                sU[k][1][x] = q;
                if (k < NS) rho += fmaxf(q, 0.0f);
            }
            const float wn = wy_mesh * ay;
            const float jump = 2.0f * (rho*wn - (ax*sU[IDX_RHOU][2][x] + ay*sU[IDX_RHOV][2][x]));
            sU[IDX_RHOU][1][x] += jump * ax;
            sU[IDX_RHOV][1][x] += jump * ay;
            sU[IDX_RHOE][1][x] += jump * wn;
        }
        __syncthreads();
    }
    if (i >= nx || j >= ny) return;

    double div[NVAR]{};
    #pragma unroll 1
    for (int face = 0; face < 4; ++face) {
        const bool jf = face >= 2, wall = face == 2 && j == 0;
        const int up = face & 1;
        const auto f = jf ? id + up*nx : id + j + up;
        const float sx = float(jf ? d_Sxj[f] : d_Sxi[f]);
        const float sy = float(jf ? d_Syj[f] : d_Syi[f]);
        const float len = hypotf(sx, sy), ax = sx / len, ay = sy / len, wn = wy_mesh * ay;
        const int di = !jf, dj = jf;
        const int x = tx + 2 + di*up, y = ty + 2 + dj*up;
        const int last = nx - x0 + 1;
        const int xr = min(x, last), xp = min(x + di, last);
        float L[NVAR], R[NVAR], F[NVAR];
        // Fixed-size register vectors must be scalarized, including the fallback.
        float rl = 0.0f, rr = 0.0f;
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) {
            const float l = sU[k][y-dj][x-di], r = sU[k][y][xr];
            const float m = sU[k][y-2*dj + wall][x-2*di], p = sU[k][y+dj][xp];
            L[k] = wall ? l : l + 0.5f * minmod(l-m, r-l);
            R[k] = wall ? r : r - 0.5f * minmod(r-l, p-r);
            if (k < NS) { rl += L[k]; rr += R[k]; }
        }
        const bool resetL = !(rl > 1e-10f && L[IDX_RHOE] > 0.0f);
        const bool resetR = !(rr > 1e-10f && R[IDX_RHOE] > 0.0f);
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) {
            if (resetL) L[k] = sU[k][y-dj][x-di];
            if (resetR) R[k] = sU[k][y][xr];
        }
        hllc_flux_2d_f32(*d_mp_ptr, L, R, ax, ay, is_neq, F, wn);
        if (!is_neq) F[IDX_RHOEV] = 0.0f;
        // 壁面去掉穿透通量，保留压力及其对移动壁所做的功。
        if (wall) {
            const float pressure = F[IDX_RHOU]*ax + F[IDX_RHOV]*ay;
            #pragma unroll
            for (int k = 0; k < NVAR; ++k) F[k] = 0.0f;
            F[IDX_RHOU] = pressure*ax;
            F[IDX_RHOV] = pressure*ay;
            F[IDX_RHOE] = pressure*wn;
        }
        const double dl = up ? len : -len;
        #pragma unroll
        for (int k = 0; k < NVAR; ++k) div[k] += dl * F[k];
    }
    const double dt_area = (use_lts ? d_dt_cell[id] : *d_dt_global) / d_area[id];
    #pragma unroll
    for (int k = 0; k < NVAR; ++k) {
        const double next = center[k][tid] - dt_area * div[k];
        if constexpr (STAGE == 1) U1[k*n + id] = next;
        else U[k*n + id] = 0.5 * (U[k*n + id] + next);
    }
}

namespace curv_tile {

__device__ __forceinline__ float laminar(float T) {
    const float t = fminf(8000.0f, fmaxf(T, 200.0f));
    return 1.458e-6f * t * sqrtf(t) / (t + 110.4f);
}

__device__ __forceinline__ float pysr(float S, float W, float Mt, float grad,
                                      const GpuTurbConfig& cfg) {
    if (!cfg.use_pysr || !isfinite(S) || !isfinite(W) || !isfinite(Mt) || !isfinite(grad))
        return 1.0f;
    const float ref = float(cfg.mt_ref), lo = float(cfg.f_min), hi = float(cfg.f_max);
    const float den = 1.0f + float(cfg.c1)*fmaxf(0.0f, Mt*Mt - ref*ref) + float(cfg.c2)*grad;
    if (den == 0.0f || !isfinite(lo) || !isfinite(hi) || lo < 0.0f || lo > hi) return 1.0f;
    const float f = float(cfg.c0)/den + float(cfg.c3)*tanhf(0.1f*(S-W));
    return isfinite(f) ? fmaxf(lo, fminf(f, hi)) : 1.0f;
}

// The 18x18 face cells need one additional ring for their centered gradients.
// Only the five differentiated variables extend into that ring.
// 密度和速度比输运系数多存一圈，供边缘单元计算中心差分。
struct FlowTile {
    float rho[wide*wide], u[wide*wide], v[wide*wide];
};

// 相邻下标超出物理边界时先指回本单元，再按边界类型修正。
struct Stencil {
    int l, r, b, t;
    __device__ Stencil(int p, int i, int j, int nx, int ny)
        : l(i ? p-1 : p), r(i+1 < nx ? p+1 : p),
          b(j ? p-wide : p), t(j+1 < ny ? p+wide : p) {}
};

// 单元内缓存应变、旋转和混合函数，用于计算受限涡黏度。
struct SSTLocal {
    float S, W, grad, kw, F1, F2;
    __device__ float viscosity(float rho, float a, float mu, float k, float w,
                               const GpuTurbConfig& cfg) const {
        const float mt = rho*0.31f*k / fmaxf(0.31f*w, S*F2);
        const float scale = fmaxf(0.09f*w, 1e-6f);
        const float factor = pysr(S/scale, W/scale, sqrtf(2.0f*k)/fmaxf(a, 1.0f), grad, cfg);
        return fminf(fmaxf(0.0f, mt*factor), fmaxf(0.0f, float(cfg.mu_t_ratio_cap))*mu);
    }
};

// 两侧单元提供扩散系数和上限，供面上取值。
struct SSTFace {
    float h, Dk, Dw, limit;
};

constexpr int cells = inner*inner;
__device__ __forceinline__ int padded(int p) {
    return p + wide + 1 + 2*(p/inner);
}

} // namespace curv_tile

// 按最小网格尺度离散 SST，线程块内共享邻近单元的扩散参数。
__global__ __launch_bounds__(CTBX * CTBY) void sst_step_curvilinear_tiled_kernel(
    int nx, int ny, const double* d_hmin, bool is_neq, GpuTurbConfig tcfg, bool use_lts,
    const double* d_dt, const double* d_dt_cell, const MechParams* d_mp_ptr, const double* U,
    const double* d_ywall, double k_in, double omega_in, const double* k_in_arr,
    const double* w_in_arr, double* k_out, double* w_out, double* d_mut) {
    using namespace curv_tile;
    __shared__ FlowTile q;
    __shared__ float sk[wide*wide], sw[wide*wide], a[cells], mu[cells];
    // EQ Newton scratch is private to each lane and dead at the first barrier.
    __shared__ union { float rs[NS][threads]; SSTFace face[cells]; } scratch;
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty*CTBX + tx;
    const int x0 = blockIdx.x*CTBX, y0 = blockIdx.y*CTBY;
    const std::size_t n = std::size_t(nx)*ny;
    #pragma unroll 1
    for (int p = tid; p < wide*wide; p += threads) {
        const int x = p%wide, y = p/wide, i = x0+x-2, j = y0+y-2;
        if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
        const auto id = std::size_t(j)*nx + i;
        const bool core = x && y && x <= inner && y <= inner;
        float rho = 0.0f, cv = 0.0f, R = 0.0f, hf = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            const float rs = fmaxf(float(U[s*n+id]), 0.0f);
            rho += rs;
            if (core) {
                const auto& sp = d_mp_ptr->sp[s];
                cv += rs*float(sp.cv_tr);
                R += rs*float(sp.R);
                hf += rs*float(sp.hf0);
                if (!is_neq) scratch.rs[s][tid] = rs;
            }
        }
        rho = fmaxf(rho, 1e-12f);
        const float inv = 1.0f/rho, u = float(U[IDX_RHOU*n+id])*inv, v = float(U[IDX_RHOV*n+id])*inv;
        q.rho[p] = rho;
        q.u[p] = u;
        q.v[p] = v;
        sk[p] = float(k_in_arr[id]);
        sw[p] = float(w_in_arr[id]);
        if (!core) continue;
        cv = fmaxf(cv, 1e-20f);
        const float e = float(U[IDX_RHOE*n+id]) - 0.5f*rho*(u*u+v*v) - hf;
        const float ev = is_neq ? fmaxf(float(U[IDX_RHOEV*n+id]), 0.0f) : 0.0f;
        float T = fminf(30000.0f, fmaxf(100.0f, (e-ev)/cv)), ct = cv;
        if (!is_neq) {
            #pragma unroll 1
            for (int it = 0; it < 6; ++it) {
                float residual = cv*T - e;
                ct = cv;
                #pragma unroll 1
                for (int s = 0; s < NS; ++s) {
                    const float rs = scratch.rs[s][tid];
                    if (!(rs > 0.0f)) continue;
                    const auto& sp = d_mp_ptr->sp[s];
                    #pragma unroll 1
                    for (int m = 0; m < sp.n_modes; ++m) {
                        const float th = float(sp.theta_v[m]), z = th/T;
                        const float pop = 1.0f/(expf(z)-1.0f);
                        const float mode = rs*float(sp.R)*float(sp.g_v[m])*th*pop;
                        residual += mode;
                        ct += mode*(1.0f+pop)*z/T;
                    }
                }
                const float next = fminf(30000.0f, fmaxf(100.0f, T-residual/ct));
                if (next == T) break;
                T = next;
            }
        }
        const int c = (y-1)*inner + x-1;
        mu[c] = laminar(T);
        a[c] = sqrtf((1.0f+R/ct)*R*T*inv);
    }
    __syncthreads();

    // Cover the perimeter before the owner so its source terms stay in registers.
    const int center = (ty+1)*inner + tx+1;
    SSTLocal local{};
    float dt = 0.0f, ywall = 0.0f, mut = 0.0f;
    #pragma unroll 1
    for (int pass = (cells-1-tid)/threads; pass >= 0; --pass) {
        const int t = tid + (pass-1)*threads;
        const int edge = t < 2*inner ? (t < inner ? t : cells-2*inner+t)
                                    : (1+(t-2*inner)/2)*inner + (t&1)*(inner-1);
        const int c = pass ? edge : center, p = padded(c);
        const int i = x0+c%inner-1, j = y0+c/inner-1;
        if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
        const auto id = std::size_t(j)*nx + i;
        const Stencil nb(p, i, j, nx, ny);
        const float h = fmaxf(float(d_hmin[id]), 1e-15f);
        ywall = fmaxf(float(d_ywall[id]), 1e-9f);
        dt = fmaxf(0.0f, float(use_lts ? d_dt_cell[id] : *d_dt));
        const float sx = (i && i+1 < nx ? 0.5f : 1.0f)/h;
        const float sy = (j && j+1 < ny ? 0.5f : 1.0f)/h;
        const float sy_vel = !j && ny > 1 ? 0.5f/h : sy;
        const float ux = (q.u[nb.r]-q.u[nb.l])*sx, vx = (q.v[nb.r]-q.v[nb.l])*sx;
        const float uy = (q.u[nb.t] - (!j && tcfg.noslip_at(i) ? -q.u[nb.b] : q.u[nb.b]))*sy_vel;
        const float vy = (q.v[nb.t] - (!j ? -q.v[nb.b] : q.v[nb.b]))*sy_vel;
        const float rho = q.rho[p], k = fmaxf(sk[p], 1e-12f), w = fmaxf(sw[p], 1e-6f);
        local.S = sqrtf(2.0f*(ux*ux+vy*vy) + (uy+vx)*(uy+vx));
        local.W = fabsf(vx-uy);
        local.grad = hypotf((q.rho[nb.r]-q.rho[nb.l])*sx, (q.rho[nb.t]-q.rho[nb.b])*sy)
                   * h/fmaxf(rho, 1e-10f);
        local.kw = ((sk[nb.r]-sk[nb.l])*sx)*((sw[nb.r]-sw[nb.l])*sx)
                 + ((sk[nb.t]-sk[nb.b])*sy)*((sw[nb.t]-sw[nb.b])*sy);
        const float CD = fmaxf(2.0f*rho*0.856f*local.kw/w, 1e-10f);
        const float outer = sqrtf(k)/(0.09f*w*ywall);
        const float visc = 500.0f*mu[c]/(rho*ywall*ywall*w);
        const float arg1 = fminf(fmaxf(outer, visc), 4.0f*rho*0.856f*k/(CD*ywall*ywall));
        const float arg2 = fmaxf(2.0f*outer, visc);
        local.F1 = tanhf((arg1*arg1)*(arg1*arg1));
        local.F2 = tanhf(arg2*arg2);
        mut = local.viscosity(rho, a[c], mu[c], k, w, tcfg);
        scratch.face[c] = {h, mu[c]+(1.0f-0.15f*local.F1)*mut,
                           mu[c]+(0.856f-0.356f*local.F1)*mut, 0.20f*rho*h/fmaxf(dt, 1e-30f)};
    }
    __syncthreads();
    const int i = x0+tx, j = y0+ty, p = padded(center);
    if (i >= nx || j >= ny) return;
    const auto id = std::size_t(j)*nx + i;
    const float rho = q.rho[p], k = fmaxf(sk[p], 1e-12f), w = fmaxf(sw[p], 1e-6f);
    float kn, wn;
    // 入口优先指定 k、ω，其余底部无滑移单元按壁距设置 ω。
    const bool inflow = tcfg.sst_inlet(i, j, ny);
    if (inflow) {
        kn = float(k_in);
        wn = float(omega_in);
    } else if (!j && tcfg.noslip_at(i)) {
        kn = 1e-12f;
        wn = fminf(1e12f, 60.0f*(mu[center]/rho)/(0.075f*ywall*ywall));
    } else {
        const SSTFace dc = scratch.face[center];
        float fk = 0.0f, fw = 0.0f;
        #pragma unroll 1
        for (int face = 0; face < 4; ++face) {
            const bool x = face < 2;
            const int dir = (face&1) ? 1 : -1;
            if (face == 2 && !j) continue;
            // 出口沿用本单元状态，避免访问块外未填充的邻居。
            if ((face == 1 && i == nx-1) || (face == 3 && j == ny-1)) {
                const float un = x ? q.u[p] : q.v[p];
                fk -= rho*un*k;
                fw -= rho*un*w;
                continue;
            }
            const int b = p + dir*(x ? 1 : wide);
            const SSTFace dn = scratch.face[center + dir*(x ? 1 : inner)];
            const float kb = fmaxf(sk[b], 1e-12f), wb = fmaxf(sw[b], 1e-6f);
            const float un = 0.5f*dir*(x ? q.u[p]+q.u[b] : q.v[p]+q.v[b]);
            const float mass = un*(un >= 0.0f ? rho : q.rho[b]);
            fk -= mass*(un >= 0.0f ? k : kb);
            fw -= mass*(un >= 0.0f ? w : wb);
            const float limit = fminf(dc.limit, dn.limit);
            fk += fminf((dc.Dk+dn.Dk)/(dc.h+dn.h), limit)*(kb-k);
            fw += fminf((dc.Dw+dn.Dw)/(dc.h+dn.h), limit)*(wb-w);
        }
        const float beta = 0.0828f + local.F1*(0.075f-0.0828f);
        const float gamma = 0.44f + local.F1*(5.0f/9.0f-0.44f);
        const float Pk = fminf(mut*local.S*local.S, 0.9f*rho*k*w);
        const float Pw = gamma*Pk/fmaxf(mut/rho, 1e-15f);
        const float cross = 2.0f*(1.0f-local.F1)*rho*0.856f*local.kw/w;
        kn = fmaxf((rho*k+dt*(fk/dc.h+Pk))/(rho*(1.0f+dt*0.09f*w)), 1e-12f);
        wn = fmaxf((rho*w+dt*(fw/dc.h+Pw+cross))/(rho*(1.0f+dt*beta*w)), 1e-6f);
    }
    k_out[id] = inflow ? k_in : double(kn);
    w_out[id] = inflow ? omega_in : double(wn);
    d_mut[id] = local.viscosity(rho, a[center], mu[center], kn, wn, tcfg);
}


namespace curv_tile {

__device__ __forceinline__ float vib(const SpeciesData& sp, float T) {
    float e = 0.0f;
    #pragma unroll 1
    for (int m = 0; m < sp.n_modes; ++m) {
        const float th = float(sp.theta_v[m]), x = th/fmaxf(T, 50.0f);
        if (x <= 80.0f) e += float(sp.g_v[m])*float(sp.R)*th/(expf(x)-1.0f);
    }
    return e;
}

__device__ __forceinline__ float limit_q(float q, float mass, float heat,
                                         float mu, float kappa, float D) {
    return fminf(q, fminf(0.2f*mass/fmaxf(2.0f*mu, D), 0.2f*heat/fmaxf(kappa, 1e-30f)));
}

// Staggered i and j face planes include both sides of every halo cell.
constexpr int faces = inner*(inner+1);
// 两组面错位存放，取同一单元的高低两面时需区分跨度。
struct Metrics {
    float ix[faces], iy[faces], jx[faces], jy[faces];

    __device__ float2 vector(int c, bool jf, int up) const {
        const int f = jf ? c + up*inner : c + c/inner + up;
        return jf ? make_float2(jx[f], jy[f]) : make_float2(ix[f], iy[f]);
    }
    __device__ float2 mean(int c, bool jf) const {
        const float2 l = vector(c, jf, 0), r = vector(c, jf, 1);
        return make_float2(0.5f*(l.x+r.x), 0.5f*(l.y+r.y));
    }
};

// 缓存温度、组分、速度梯度和局部步长，供四面通量复用。
struct Transport {
    float T[cells], cv[cells], lam[cells], mut[cells], ev[cells], Y[NS][cells];
    float ux[cells], uy[cells], vx[cells], vy[cells], area[cells], dt[cells];
};

__device__ __forceinline__ float algebraic(float rho, float a, float lam, float h, float y,
        float ux, float uy, float vx, float vy, float rx, float ry, const GpuTurbConfig& cfg) {
    const float Cs = float(cfg.Cs);
    if (!cfg.enabled || !(rho > 0.0f) || !(Cs > 0.0f)) return 0.0f;
    const float S = sqrtf(2.0f*(ux*ux+vy*vy) + (uy+vx)*(uy+vx));
    const float yp = fmaxf(y, 0.0f)*sqrtf(rho*S/lam);
    const float lm = fminf(Cs*h, 0.41f*fmaxf(y, 0.5f*h)) * (-expm1f(-yp/26.0f));
    const float scale = lm/fmaxf(a, 1.0f);
    const float grad = hypotf(rx, ry)*h/fmaxf(rho, 1e-10f);
    const float f = pysr(S*scale, fabsf(vx-uy)*scale, S*scale, grad, cfg);
    return fminf(fmaxf(0.0f, rho*lm*lm*S*f), fmaxf(0.0f, float(cfg.mu_t_ratio_cap))*lam);
}

} // namespace curv_tile

// 用面矢量把逻辑方向差分变换到物理坐标，再积分应力和热流。
__global__ __launch_bounds__(CTBX * CTBY) void turbulent_viscous_curvilinear_tiled_kernel(
    int nx, int ny, bool is_neq, GpuTurbConfig tcfg, bool use_lts,
    const double* d_dt, const double* d_dt_cell, const double* d_area, const double* d_hmin,
    const double* d_ywall, const double* d_Sxi, const double* d_Syi, const double* d_Sxj,
    const double* d_Syj, const MechParams* d_mp_ptr, const double* d_Tv,
    const double* d_mut_ext_opt, const double* U_in, double* U_out) {
    using namespace curv_tile;
    __shared__ FlowTile q;
    __shared__ Transport s;
    __shared__ Metrics metric;
    static_assert(sizeof(q)+sizeof(s)+sizeof(metric) <= 36*1024, "Viscous tile exceeds 36 KiB");
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty*CTBX + tx;
    const int x0 = blockIdx.x*CTBX, y0 = blockIdx.y*CTBY;
    const std::size_t n = std::size_t(nx)*ny;
    #pragma unroll 1
    for (int f = tid; f < faces; f += threads) {
        const int i = x0+f%(inner+1)-1, j = y0+f/(inner+1)-1;
        if (i >= 0 && j >= 0 && i <= nx && j < ny) {
            const auto id = std::size_t(j)*(nx+1)+i;
            metric.ix[f] = float(d_Sxi[id]);
            metric.iy[f] = float(d_Syi[id]);
        }
        const int a = x0+f%inner-1, b = y0+f/inner-1;
        if (a >= 0 && b >= 0 && a < nx && b <= ny) {
            const auto id = std::size_t(b)*nx+a;
            metric.jx[f] = float(d_Sxj[id]);
            metric.jy[f] = float(d_Syj[id]);
        }
    }
    #pragma unroll 1
    for (int p = tid; p < wide*wide; p += threads) {
        const int x = p%wide, y = p/wide, i = x0+x-2, j = y0+y-2;
        if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
        const auto id = std::size_t(j)*nx + i;
        const int c = (y-1)*inner + x-1;
        const bool core = x && y && x <= inner && y <= inner;
        const float Tv = core && !is_neq ? float(d_Tv[id]) : 0.0f;
        float rho = 0.0f, cv = 0.0f, R = 0.0f, hf = 0.0f, ev = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < NS; ++k) {
            const float raw = float(U_in[k*n+id]), rs = fmaxf(0.0f, raw);
            rho += rs;
            if (core) {
                s.Y[k][c] = raw;
                const auto& sp = d_mp_ptr->sp[k];
                cv += rs*float(sp.cv_tr);
                R += rs*float(sp.R);
                hf += rs*float(sp.hf0);
                if (!is_neq && rs > 0.0f) ev += rs*vib(sp, Tv);
            }
        }
        const float inv = 1.0f/fmaxf(rho, 1e-30f);
        const float u = float(U_in[IDX_RHOU*n+id])*inv, v = float(U_in[IDX_RHOV*n+id])*inv;
        q.rho[p] = rho;
        q.u[p] = u;
        q.v[p] = v;
        if (!core) continue;
        #pragma unroll
        for (int k = 0; k < NS; ++k) s.Y[k][c] *= inv;
        if (is_neq) ev = float(U_in[IDX_RHOEV*n+id]);
        cv = fmaxf(cv*inv, 1e-12f);
        const float e = (float(U_in[IDX_RHOE*n+id])-hf-ev)*inv - 0.5f*(u*u+v*v);
        const float T = fminf(12000.0f, fmaxf(150.0f, e/cv));
        s.T[c] = T;
        s.cv[c] = cv;
        s.ev[c] = ev*inv;
        s.lam[c] = laminar(T);
        s.ux[c] = R*inv; // temporary until the gradient pass
        s.area[c] = float(d_area[id]);
        s.dt[c] = fmaxf(0.0f, float(use_lts ? d_dt_cell[id] : *d_dt));
    }
    __syncthreads();

    const float invPr = 1.0f/fmaxf(float(tcfg.Pr_t), 1e-12f);
    const float invSc = 1.0f/fmaxf(float(tcfg.Sc_t), 1e-12f);
    // 计算完黏度后才能复用其存储空间，避免覆盖邻居仍需读取的数据。
    // Reuse the laminar plane for conductivity once the transport model is done.
    float* kappa = s.lam;
    #pragma unroll 1
    for (int c = tid; c < cells; c += threads) {
        const int i = x0+c%inner-1, j = y0+c/inner-1, p = padded(c);
        if (i < 0 || j < 0 || i >= nx || j >= ny) continue;
        const auto id = std::size_t(j)*nx + i;
        const Stencil nb(p, i, j, nx, ny);
        const float2 si = metric.mean(c, false), sj = metric.mean(c, true);
        const bool wall = !j && tcfg.noslip_at(i);
        const float di = (i && i+1 < nx ? 0.5f : 1.0f)/s.area[c];
        const float dj = ((j || wall) && j+1 < ny ? 0.5f : 1.0f)/s.area[c];
        const float ui = di*(q.u[nb.r]-q.u[nb.l]), vi = di*(q.v[nb.r]-q.v[nb.l]);
        const float uj = dj*(q.u[nb.t]-(wall ? -q.u[nb.b] : q.u[nb.b]));
        const float vj = dj*(q.v[nb.t]-(wall ? -q.v[nb.b] : q.v[nb.b]));
        const float ux = si.x*ui + sj.x*uj, uy = si.y*ui + sj.y*uj;
        const float vx = si.x*vi + sj.x*vj, vy = si.y*vi + sj.y*vj;
        const float R = s.ux[c], cv = s.cv[c], lam = s.lam[c];
        s.ux[c] = ux;
        s.uy[c] = uy;
        s.vx[c] = vx;
        s.vy[c] = vy;
        float mt;
        if (d_mut_ext_opt) {
            mt = float(d_mut_ext_opt[id]);
        } else {
            const float ri = di*(q.rho[nb.r]-q.rho[nb.l]), rj = dj*(q.rho[nb.t]-q.rho[nb.b]);
            const float a = sqrtf((1.0f+R/cv)*R*s.T[c]);
            mt = algebraic(q.rho[p], a, lam, float(d_hmin[id]), float(d_ywall[id]),
                           ux, uy, vx, vy, si.x*ri+sj.x*rj, si.y*ri+sj.y*rj, tcfg);
        }
        s.mut[c] = mt;
        kappa[c] = (cv+R)*(lam/0.72f+mt*invPr);
    }
    __syncthreads();
    const int i = x0+tx, j = y0+ty;
    if (i >= nx || j >= ny) return;
    const auto id = std::size_t(j)*nx+i;
    const int c = (ty+1)*inner+tx+1, p = padded(c);
    const float u = q.u[p], v = q.v[p], T = s.T[c], mass = s.area[c]*q.rho[p];
    const float mu = laminar(T)+s.mut[c], D = s.mut[c]*invSc;
    const float wall_h = !j && tcfg.noslip_at(i) ? fmaxf(float(d_ywall[id]), 1e-30f) : 1.0f;
    double mx = 0.0, my = 0.0, E = 0.0, ev = 0.0, ds[NS]{};
    // Accumulate integrated fluxes. Both owners use the same limited face
    // coefficient, then divide by their own original double area just once.
    #pragma unroll 1
    for (int face = 0; face < 4; ++face) {
        const bool jf = face >= 2;
        const int up = face&1, dir = up ? 1 : -1;
        const int ni = i + (jf ? 0 : dir), nj = j + (jf ? dir : 0);
        if (ni < 0 || ni >= nx || nj >= ny || (nj < 0 && !tcfg.noslip_at(i))) continue;
        const float2 vec = metric.vector(c, jf, up);
        const float len = hypotf(vec.x, vec.y);
        const float ax = dir*vec.x/len, ay = dir*vec.y/len;
        // 无滑移底壁按法向壁距估算应力，绝热条件下不加导热项。
        if (nj < 0) {
            const float f = limit_q(s.dt[c]*len/wall_h, mass, mass*s.cv[c], mu, kappa[c], D);
            const float un = (u*ax+v*ay)/3.0f;
            mx -= double(f*mu*(u+un*ax));
            my -= double(f*mu*(v+un*ay));
            continue;
        }
        const int b = c + dir*(jf ? inner : 1), bp = p + dir*(jf ? wide : 1);
        const float2 mc = metric.mean(c, !jf), mb = metric.mean(b, !jf);
        const float dx = 0.5f*(mc.y+mb.y), dy = -0.5f*(mc.x+mb.x);
        const float dn = ax*dx + ay*dy, h = fmaxf(fabsf(dn), 1e-30f);
        const float skew = copysignf(1.0f, dn)*(ax*dy-ay*dx);
        const float mass_b = s.area[b]*q.rho[bp], mub = laminar(s.T[b])+s.mut[b], Db = s.mut[b]*invSc;
        const float f = limit_q(fminf(s.dt[c], s.dt[b])*len/h, fminf(mass, mass_b),
            fminf(mass*s.cv[c], mass_b*s.cv[b]), fmaxf(mu, mub), fmaxf(kappa[c], kappa[b]), fmaxf(D, Db));
        const float dut = 0.5f*(ax*(s.uy[c]+s.uy[b])-ay*(s.ux[c]+s.ux[b]));
        const float dvt = 0.5f*(ax*(s.vy[c]+s.vy[b])-ay*(s.vx[c]+s.vx[b]));
        const float du = q.u[bp]-u-skew*dut, dv = q.v[bp]-v-skew*dvt;
        const float tn = (4.0f*(ax*du+ay*dv)-2.0f*h*(ax*dvt-ay*dut))/3.0f;
        const float tt = ax*dv-ay*du+h*(ax*dut+ay*dvt);
        const float qmu = 0.5f*f*(mu+mub);
        const float fx = qmu*(ax*tn-ay*tt), fy = qmu*(ay*tn+ax*tt);
        mx += double(fx);
        my += double(fy);
        E += double(0.5f*((u+q.u[bp])*fx + (v+q.v[bp])*fy + f*(kappa[c]+kappa[b])*(s.T[b]-T)));
        const float qD = 0.5f*f*(D+Db), Tf = 0.5f*(T+s.T[b]);
        if (qD == 0.0f) continue;
        if (is_neq) ev += double(qD*(s.ev[b]-s.ev[c]));
        // Scalarize the fixed register vector. Keep the oscillator loop
        // separate so that the compiler generates just one EQ mode evaluator.
        float enthalpy = 0.0f;
        #pragma unroll
        for (int k = 0; k < NS; ++k) {
            const float flux = qD*(s.Y[k][b]-s.Y[k][c]);
            ds[k] += double(flux);
            const auto& sp = d_mp_ptr->sp[k];
            const float hs = float(sp.hf0)+(float(sp.cv_tr)+float(sp.R))*Tf;
            enthalpy += hs*flux;
        }
        if (!is_neq) {
            #pragma unroll 1
            for (int k = 0; k < NS; ++k) {
                const float flux = qD*(s.Y[k][b]-s.Y[k][c]);
                if (flux != 0.0f) enthalpy += vib(d_mp_ptr->sp[k], Tf)*flux;
            }
        }
        E += double(enthalpy);
    }
    const double inv_area = 1.0/d_area[id];
    double rho = 0.0, sum = 0.0;
    #pragma unroll
    for (int k = 0; k < NS; ++k) {
        const double old = U_in[k*n+id];
        rho += fmax(0.0, old);
        ds[k] = fmax(0.0, old+inv_area*ds[k]);
        sum += ds[k];
    }
    const double scale = sum > 0.0 ? rho/sum : 1.0;
    #pragma unroll
    for (int k = 0; k < NS; ++k) U_out[k*n+id] = ds[k]*scale;
    U_out[IDX_RHOU*n+id] = U_in[IDX_RHOU*n+id] + inv_area*mx;
    U_out[IDX_RHOV*n+id] = U_in[IDX_RHOV*n+id] + inv_area*my;
    U_out[IDX_RHOE*n+id] = U_in[IDX_RHOE*n+id] + inv_area*(E+ev);
    U_out[IDX_RHOEV*n+id] = is_neq ? fmax(0.0, U_in[IDX_RHOEV*n+id]+inv_area*ev) : U_in[IDX_RHOEV*n+id];
}

#endif // __CUDACC__
} // namespace odw2d
