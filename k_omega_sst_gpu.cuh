// 二维 k-ω SST 双方程模型及设备场管理。
// 从流场和上一步的 k、ω 计算局部应变率、混合函数和扩散系数。
// 壁距控制近壁项，曲线网格另传入各单元的最小尺度。
// 更新 k 和 ω 后给出涡黏度，供动量、能量及组分输运使用。
// 主机循环与常规 CUDA 核共用单元计算，分块核在相应网格文件中。
#pragma once

#include "turbulence_pysr_gpu.cuh"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace odw2d {

// stage2/0/{k,omega}, shared by the inlet and top patches.
constexpr double sst_k_in = 1227.406624757766;
constexpr double sst_omega_in = 213212.34631385212;

namespace sst_detail {

constexpr double beta_star = 0.09, a1 = 0.31;
constexpr double sigma_k1 = 0.85, sigma_k2 = 1.0, sigma_w1 = 0.5, sigma_w2 = 0.856;
constexpr double beta1 = 0.075, beta2 = 0.0828, gamma1 = 5.0 / 9.0, gamma2 = 0.44;

// 只读输入视图，hmin 为空时按统一网格间距计算。
struct Fields {
    int nx, ny;
    double inv_dx;
    const double *hmin, *U, *ywall, *k, *w;
    const MechParams* mp;
    bool is_neq;
};

// SST 计算仅保留层流黏度和声速。
struct Gas {
    double mu, a;
};

// Accumulate heat capacities per volume directly from the species planes.
// NEQ stores vibrational energy separately. EQ needs no Tv guess or Y scratch.
ODW_HD Gas gas_at(const Fields& f, std::size_t n, std::size_t id, turb_detail::Flow& q) {
    double rho = 0.0;
    double cv = 0.0, R = 0.0, hf = 0.0;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int s = 0; s < NS; ++s) {
        const double rs = fmax(f.U[s*n + id], 0.0);
        const SpeciesData& sp = f.mp->sp[s];
        rho += rs;
        cv += rs * sp.cv_tr;
        R += rs * sp.R;
        hf += rs * sp.hf0;
    }
    rho = fmax(rho, 1e-12);
    const double inv_rho = 1.0 / rho;
    q = {rho, f.U[IDX_RHOU*n + id]*inv_rho, f.U[IDX_RHOV*n + id]*inv_rho};
    cv = fmax(cv, 1e-20);
    const double e = f.U[IDX_RHOE*n + id] - 0.5*q.rho*(q.u*q.u + q.v*q.v) - hf;
    const double ev = f.is_neq ? fmax(f.U[IDX_RHOEV*n + id], 0.0) : 0.0;
    double T = fmin(30000.0, fmax(100.0, (e - ev) / cv));
    double cv_total = cv;
    if (!f.is_neq) {
#ifdef __CUDACC__
        #pragma unroll 1
#endif
        for (int it = 0; it < 6; ++it) {
            double residual = cv*T - e;
            cv_total = cv;
            const double inv_T = 1.0 / T;
#ifdef __CUDACC__
            #pragma unroll 1
#endif
            for (int s = 0; s < NS; ++s) {
                const double rs = f.U[s*n + id];
                if (!(rs > 0.0)) continue;
                const SpeciesData& sp = f.mp->sp[s];
#ifdef __CUDACC__
                #pragma unroll 1
#endif
                for (int m = 0; m < sp.n_modes; ++m) {
                    // Reuse the oscillator population for both energy and dE/dT.
                    const double x = sp.theta_v[m] * inv_T;
                    const double pop = 1.0 / (exp(x) - 1.0);
                    const double mode = rs * sp.R * sp.g_v[m] * sp.theta_v[m] * pop;
                    residual += mode;
                    cv_total += mode * (1.0 + pop) * x * inv_T;
                }
            }
            const double next = fmin(30000.0, fmax(100.0, T - residual / cv_total));
            const bool done = fabs(next - T) <= 1e-9 * T;
            T = next;
            if (done) break;
        }
    }
    return {sutherland_mu(T), sqrt((1.0 + R/cv_total) * R * T / q.rho)};
}

// 汇总单元流动参数、湍流量及混合函数，供源项和面扩散共用。
struct Cell {
    turb_detail::Flow q;
    Gas gas;
    double h, y, k, w;
    double S, W, rho_grad_norm, grad_kw, F1, F2;
};

// 开放边界用单边差分，底壁按滑移条件构造镜像速度。
ODW_HD Cell cell_at(const Fields& f, int i, int j, bool noslip) {
    const std::size_t n = std::size_t(f.nx)*f.ny, id = std::size_t(j)*f.nx + i;
    Cell c;
    c.gas = gas_at(f, n, id, c.q);
    c.h = f.hmin ? fmax(f.hmin[id], 1e-15) : 1.0 / f.inv_dx;
    c.y = fmax(f.ywall[id], 1e-9);
    c.k = fmax(f.k[id], 1e-12);
    c.w = fmax(f.w[id], 1e-6);

    // Local h_min scales both computational directions on a curvilinear grid.
    // Open edges use one-sided differences. Reflect velocity at the bottom.
    const std::size_t l = i > 0 ? id-1 : id, r = i+1 < f.nx ? id+1 : id;
    const std::size_t b = j > 0 ? id-f.nx : id, t = j+1 < f.ny ? id+f.nx : id;
    double rl = 0.0, rr = 0.0, rb = 0.0, rt = 0.0;
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int s = 0; s < NS; ++s) {
        const double* plane = f.U + s*n;
        rl += fmax(plane[l], 0.0);
        rr += fmax(plane[r], 0.0);
        rb += fmax(plane[b], 0.0);
        rt += fmax(plane[t], 0.0);
    }
    const auto flow = [&](std::size_t index, double rho) {
        const double inv = 1.0 / fmax(rho, 1e-12);
        return turb_detail::Flow{rho, f.U[IDX_RHOU*n + index]*inv, f.U[IDX_RHOV*n + index]*inv};
    };
    const auto L = flow(l, rl), R = flow(r, rr), T = flow(t, rt);
    auto B = flow(b, rb);
    if (j == 0) {
        if (noslip) B.u = -B.u;
        B.v = -B.v;
    }
    const double inv_h = 1.0 / c.h;
    const double sx = (l != id && r != id ? 0.5 : 1.0) * inv_h;
    const double sy = (b != id && t != id ? 0.5 : 1.0) * inv_h;
    const double vy = (j == 0 && t != id) ? 0.5 * inv_h : sy;
    const double dudx = (R.u - L.u)*sx, dvdx = (R.v - L.v)*sx;
    const double dudy = (T.u - B.u)*vy, dvdy = (T.v - B.v)*vy;
    const double shear = dudy + dvdx;
    c.S = sqrt(2.0*(dudx*dudx + dvdy*dvdy) + shear*shear);
    c.W = fabs(dvdx - dudy);
    c.rho_grad_norm = hypot((R.rho - L.rho)*sx, (T.rho - B.rho)*sy)
                    * c.h / fmax(c.q.rho, 1e-10);
    const double dkdx = (f.k[r]-f.k[l])*sx, dkdy = (f.k[t]-f.k[b])*sy;
    const double dwdx = (f.w[r]-f.w[l])*sx, dwdy = (f.w[t]-f.w[b])*sy;
    c.grad_kw = dkdx*dwdx + dkdy*dwdy;

    // 仅对 F1 分母中的交叉扩散项设下限，源项保留原来的符号。
    // Floor CD only in the F1 denominator. The omega source keeps its sign.
    const double CD_kw = fmax(2.0*c.q.rho*sigma_w2*c.grad_kw / fmax(c.w, 1e-10), 1e-10);
    const double outer = sqrt(c.k) / (beta_star*c.w*c.y);
    const double inner = 500.0*c.gas.mu / (c.q.rho*c.y*c.y*c.w);
    const double arg1 = fmin(fmax(outer, inner), 4.0*c.q.rho*sigma_w2*c.k/(CD_kw*c.y*c.y));
    const double arg2 = fmax(2.0*outer, inner);
    c.F1 = tanh((arg1*arg1)*(arg1*arg1));
    c.F2 = tanh(arg2*arg2);
    return c;
}

// 用 F2 限制剪切应力，再按配置修正涡黏度。
ODW_HD double viscosity(const Cell& c, double k, double w, const GpuTurbConfig& cfg) {
    const double sst = c.q.rho*a1*k / fmax(a1*w, c.S*c.F2);
    const double scale = fmax(beta_star*w, 1e-6);
    const double Mt = sqrt(2.0*k) / fmax(c.gas.a, 1.0);
    const double factor = eval_gpu_pysr_factor(c.S/scale, c.W/scale, Mt, c.rho_grad_norm, cfg);
    return fmin(fmax(0.0, sst*factor), fmax(0.0, cfg.mu_t_ratio_cap)*c.gas.mu);
}

ODW_HD double blend(double F1, double first, double second) {
    return second + F1*(first - second);
}

// 分别保存 k、ω 的扩散系数和显式步长允许的上限。
struct Diffusion {
    double k, w, limit;
};

ODW_HD Diffusion diffusion(const Cell& c, double mut, double dt) {
    return {c.gas.mu + blend(c.F1, sigma_k1, sigma_k2)*mut,
            c.gas.mu + blend(c.F1, sigma_w1, sigma_w2)*mut,
            0.20 * c.q.rho * c.h / fmax(dt, 1e-300)};
}

// 面上取旧时间层数据，更新后的 k、ω 和涡黏度写到输出数组。
ODW_HD void step_cell(const Fields& f, int i, int j, const GpuTurbConfig& cfg,
                      bool lts, const double* dt_global, const double* dt_cell,
                      double k_in, double omega_in, double* k_out, double* w_out, double* mut_out) {
    const std::size_t id = std::size_t(j)*f.nx + i;
    const Cell c = cell_at(f, i, j, cfg.noslip_at(i));
    const double rho = c.q.rho;
    double k_new, w_new;
    // 入口优先指定湍流量，其余无滑移壁按壁距给定 ω。
    if (cfg.sst_inlet(i, j, f.ny)) {
        // Inflow owns the lower-left corner.
        k_new = k_in;
        w_new = omega_in;
    } else if (j == 0 && cfg.noslip_at(i)) {
        k_new = 1e-12;
        w_new = fmin(1e12, 60.0*(c.gas.mu/rho)/(beta1*c.y*c.y));
    } else {
        const double dt = fmax(0.0, lts ? dt_cell[id] : *dt_global);
        const double mut = viscosity(c, c.k, c.w, cfg);
        const Diffusion dc = diffusion(c, mut, dt);
        double flux_k = 0.0, flux_w = 0.0;
        // Use only the immutable time level, including for face viscosities.
        // d_mut is an output and must never be sampled by adjacent threads.
#ifdef __CUDACC__
        #pragma unroll 1
#endif
        for (int face = 0; face < 4; ++face) {
            const bool x = face < 2;
            const int dir = (face & 1) ? 1 : -1;
            const int ni = i + (x ? dir : 0), nj = j + (x ? 0 : dir);
            if (nj < 0) continue; // impermeable slip wall
            if (ni == f.nx || nj == f.ny) {
                const double un = x ? c.q.u : c.q.v;
                flux_k -= rho*un*c.k;
                flux_w -= rho*un*c.w;
                continue;
            }
            const Cell nb = cell_at(f, ni, nj, cfg.noslip_at(ni));
            const double un = 0.5*dir*(x ? c.q.u + nb.q.u : c.q.v + nb.q.v);
            const double mass = un*(un >= 0.0 ? rho : nb.q.rho);
            flux_k -= mass*(un >= 0.0 ? c.k : nb.k);
            flux_w -= mass*(un >= 0.0 ? c.w : nb.w);

            // Arithmetic face coefficients, bounded on both sides so that
            // dt * D_face / (rho * h * h_face) <= 0.20 even under LTS.
            const double ndt = lts ? dt_cell[std::size_t(nj)*f.nx + ni] : dt;
            const Diffusion dn = diffusion(nb, viscosity(nb, nb.k, nb.w, cfg), ndt);
            const double limit = fmin(dc.limit, dn.limit);
            flux_k += fmin((dc.k + dn.k)/(c.h + nb.h), limit)*(nb.k - c.k);
            flux_w += fmin((dc.w + dn.w)/(c.h + nb.h), limit)*(nb.w - c.w);
        }
        const double beta = blend(c.F1, beta1, beta2);
        const double gamma = blend(c.F1, gamma1, gamma2);
        const double Pk = fmin(mut*c.S*c.S, 10.0*beta_star*rho*c.k*c.w);
        const double Pw = gamma*Pk/fmax(mut/rho, 1e-15);
        const double cross = 2.0*(1.0-c.F1)*rho*sigma_w2*c.grad_kw/c.w;
        k_new = fmax((rho*c.k + dt*(flux_k/c.h + Pk)) /
                     (rho*(1.0 + dt*beta_star*c.w)), 1e-12);
        w_new = fmax((rho*c.w + dt*(flux_w/c.h + Pw + cross)) /
                     (rho*(1.0 + dt*beta*c.w)), 1e-6);
    }
    k_out[id] = k_new;
    w_out[id] = w_new;
    mut_out[id] = viscosity(c, k_new, w_new, cfg);
}

} // namespace sst_detail

inline void sst_init_cpu(std::size_t n, double k_in, double omega_in,
                         double* k, double* w, double* mut) {
    for (std::size_t id = 0; id < n; ++id) {
        k[id] = k_in;
        w[id] = omega_in;
        mut[id] = 0.0;
    }
}

// Use separate input and output planes. Swap both pairs after each step.
// 等距网格用统一的 inv_dx，更新后由调用方交换两套数组。
inline void sst_step_cartesian_cpu(
    int nx, int ny, double inv_dx, bool is_neq, const GpuTurbConfig& tcfg, bool use_lts,
    const double* dt, const double* dt_cell, const MechParams* mp, const double* U,
    const double* ywall, double k_in, double omega_in, const double* k_in_arr,
    const double* w_in_arr, double* k_out, double* w_out, double* mut) {
    const sst_detail::Fields f{nx, ny, inv_dx, nullptr, U, ywall, k_in_arr, w_in_arr, mp, is_neq};
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            sst_detail::step_cell(f, i, j, tcfg, use_lts, dt, dt_cell, k_in, omega_in,
                                  k_out, w_out, mut);
}

// 曲线网格逐单元读取 hmin 和壁距。
inline void sst_step_curvilinear_cpu(
    int nx, int ny, const double* hmin, bool is_neq, const GpuTurbConfig& tcfg, bool use_lts,
    const double* dt, const double* dt_cell, const MechParams* mp, const double* U,
    const double* ywall, double k_in, double omega_in, const double* k_in_arr,
    const double* w_in_arr, double* k_out, double* w_out, double* mut) {
    const sst_detail::Fields f{nx, ny, 0.0, hmin, U, ywall, k_in_arr, w_in_arr, mp, is_neq};
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            sst_detail::step_cell(f, i, j, tcfg, use_lts, dt, dt_cell, k_in, omega_in,
                                  k_out, w_out, mut);
}

#ifdef __CUDACC__

// 用入口 k、ω 初始化设备上的湍流场。
__global__ void sst_init_kernel(std::size_t n, double k_in, double omega_in,
                                double* d_k, double* d_omega, double* d_mut) {
    const std::size_t id = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (id >= n) return;
    d_k[id] = k_in;
    d_omega[id] = omega_in;
    d_mut[id] = 0.0;
}

// 管理两套 k、ω 缓冲区以及壁距和涡黏度数组。
struct SSTDevice {
    std::size_t n = 0;
    double *d_k = nullptr, *d_omega = nullptr, *d_k1 = nullptr, *d_omega1 = nullptr;
    double *d_mut = nullptr, *d_ywall = nullptr;
    double k_in = sst_k_in, omega_in = sst_omega_in;

    SSTDevice() = default;
    SSTDevice(const SSTDevice&) = delete;
    SSTDevice& operator=(const SSTDevice&) = delete;
    ~SSTDevice() { free_dev(); }

    void allocate(int nx, int ny, double dx, const double* h_ywall_opt = nullptr) {
        if (nx <= 0 || ny <= 0 || std::size_t(nx) > std::numeric_limits<std::size_t>::max()/sizeof(double)/ny
            || (!h_ywall_opt && (!(dx > 0.0) || !std::isfinite(dx))))
            throw std::invalid_argument("Invalid SST grid dimensions or spacing");
        const std::size_t count = std::size_t(nx)*ny, bytes = count*sizeof(double);
        std::vector<double> wall;
        if (!h_ywall_opt) {
            wall.resize(count);
            for (int j = 0; j < ny; ++j)
                std::fill_n(wall.data() + std::size_t(j)*nx, nx, (j + 0.5)*dx);
            h_ywall_opt = wall.data();
        }
        auto check = [](cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        };
        SSTDevice pending;
        for (double** ptr : {&pending.d_k, &pending.d_omega, &pending.d_k1, &pending.d_omega1,
                             &pending.d_mut, &pending.d_ywall})
            check(cudaMalloc(ptr, bytes));
        check(cudaMemcpy(pending.d_ywall, h_ywall_opt, bytes, cudaMemcpyHostToDevice));
        sst_init_kernel<<<(count + 255)/256, 256>>>(count, k_in, omega_in, pending.d_k,
                                                   pending.d_omega, pending.d_mut);
        check(cudaGetLastError());
        n = count;
        std::swap(d_k, pending.d_k);
        std::swap(d_omega, pending.d_omega);
        std::swap(d_k1, pending.d_k1);
        std::swap(d_omega1, pending.d_omega1);
        std::swap(d_mut, pending.d_mut);
        std::swap(d_ywall, pending.d_ywall);
    }

    void free_dev() noexcept {
        for (double** ptr : {&d_k, &d_omega, &d_k1, &d_omega1, &d_mut, &d_ywall})
            if (*ptr) cudaFree(std::exchange(*ptr, nullptr));
        n = 0;
    }
};

// Use a 2D launch as in turbulent_viscous_step_kernel. Only the selected
// timestep pointer is dereferenced. Curvilinear callers pass d_hmin for inv_dx.
// 笛卡尔核按二维线程坐标定位单元。
__global__ void sst_step_cartesian_kernel(
    int nx, int ny, double inv_dx, bool is_neq, GpuTurbConfig tcfg, bool use_lts,
    const double* d_dt, const double* d_dt_cell, const MechParams* d_mp_ptr, const double* U,
    const double* d_ywall, double k_in, double omega_in, const double* k_in_arr,
    const double* w_in_arr, double* k_out, double* w_out, double* d_mut) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, j = blockIdx.y*blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    const sst_detail::Fields f{nx, ny, inv_dx, nullptr, U, d_ywall, k_in_arr, w_in_arr, d_mp_ptr, is_neq};
    sst_detail::step_cell(f, i, j, tcfg, use_lts, d_dt, d_dt_cell, k_in, omega_in, k_out, w_out, d_mut);
}

// 曲线网格核沿用同一更新公式，尺度来自几何数组。
__global__ void sst_step_curvilinear_kernel(
    int nx, int ny, const double* d_hmin, bool is_neq, GpuTurbConfig tcfg, bool use_lts,
    const double* d_dt, const double* d_dt_cell, const MechParams* d_mp_ptr, const double* U,
    const double* d_ywall, double k_in, double omega_in, const double* k_in_arr,
    const double* w_in_arr, double* k_out, double* w_out, double* d_mut) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x, j = blockIdx.y*blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    const sst_detail::Fields f{nx, ny, 0.0, d_hmin, U, d_ywall, k_in_arr, w_in_arr, d_mp_ptr, is_neq};
    sst_detail::step_cell(f, i, j, tcfg, use_lts, d_dt, d_dt_cell, k_in, omega_in, k_out, w_out, d_mut);
}

#endif // __CUDACC__

} // namespace odw2d
