// 二维代数湍流模型、PySR 涡黏度修正及黏性输运的公共实现。
// 输入为各组分守恒量、温度信息、网格间距和壁面条件。
// 由速度梯度、壁距和混合长度估算涡黏度，可再乘 PySR 因子。
// 四个面分别计算黏性应力、热传导及组分扩散的贡献。
// 更新结果写入另一组守恒量数组，防止相邻单元读取不同时间层。
#pragma once
#include "diffusion_fick.cuh"
#include <cmath>
#include <cstddef>
#include <vector>

namespace odw2d {

// Both owners of an interior face must apply the same diffusive impulse,
// including when their local steps or transport coefficients differ.
ODW_HD float viscous_weight(float q, float mass, float heat, float mu, float kappa, float D) {
    return fminf(q, fminf(0.2f*mass/fmaxf(2.f*mu, D), 0.2f*heat/fmaxf(kappa, 1e-30f)));
}

ODW_HD float turbulent_vib(const SpeciesData& sp, float T) {
    float e = 0.f;
    #pragma unroll 1
    for (int m = 0; m < sp.n_modes; ++m) {
        const float theta = float(sp.theta_v[m]);
        e += float(sp.g_v[m])*float(sp.R)*theta*oscillator_population(theta/fmaxf(T, 50.f));
    }
    return e;
}

ODW_HD float turbulent_enthalpy(const SpeciesData& sp, float T, bool neq) {
    const float h = float(sp.hf0) + (float(sp.cv_tr) + float(sp.R))*T;
    // In 2T the separately transported vibrational energy is added once to E.
    return neq ? h : h + turbulent_vib(sp, T);
}

// Foreground stencils use local axes. Stored momentum stays in world axes.
struct TransportFrame {
    const int* mask = nullptr;
    float c = 1, s = 0;
    float y0 = 0.f;

    ODW_HD bool receptor(std::size_t p) const { return mask && mask[p] != 1; }
    ODW_HD float wall_distance(int i, int j, float dx) const {
        return fmaxf(.5f*dx, y0 + ((i+.5f)*s + (j+.5f)*c)*dx);
    }
    ODW_HD void local(float& u, float& v) const {
        if (!mask) return;
        float x = c*u + s*v;
        v = c*v - s*u;
        u = x;
    }
    template<class T>
    ODW_HD void world(T& x, T& y) const {
        if (!mask) return;
        T u = c*x - s*y;
        y = s*x + c*y;
        x = u;
    }
};

// Pr_t 和 Sc_t 分别控制湍流热扩散和组分扩散，c0 至 c3 用于 PySR。
struct GpuTurbConfig {
    bool enabled = false;     // --turb 1
    bool use_pysr = false;    // --pysr 1
    bool noslip_wall = false;
    bool top_outflow = false;
    int i_wedge = 0;
    float wall_u = 0.f, wall_v = 0.f;  // velocity in the stencil's local axes
#ifdef __CUDACC__
    double wall_temperature = 0.; // optional separate implicit Fourier step
#endif
    void set_wall_velocity(float wy, TransportFrame frame = {}) {
        wall_u = 0.f;
        wall_v = wy;
        frame.local(wall_u, wall_v);
    }

    ODW_HD bool noslip_at(int i) const { return noslip_wall && i >= i_wedge; }
    ODW_HD bool sst_inlet(int i, int j, int ny) const {
        return i == 0 || (!top_outflow && j == ny - 1);
    }

    double Cs = 0.16;
    double Pr_t = 0.85;
    double Sc_t = 0.70;
    double mu_t_ratio_cap = 200.0;
    double c0 = 1.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
    double f_min = 0.1, f_max = 3.0, mt_ref = 0.25;
};

// ODW_HD already supplies inline on the host and __forceinline__ under nvcc.
// 关闭修正或输入特征无效时返回乘数 1。
ODW_HD double eval_gpu_pysr_factor(double S_norm, double W_norm, double M_t,
                                  double rho_grad_norm, const GpuTurbConfig& cfg) {
    if (!cfg.use_pysr || !ODW_ISFINITE(S_norm) || !ODW_ISFINITE(W_norm)
        || !ODW_ISFINITE(M_t) || !ODW_ISFINITE(rho_grad_norm)) return 1.0;

    // Keep stage2's feature and parameter names. Use device-safe fmax for std::max.
    const GpuTurbConfig& p = cfg;
    const struct { double S_norm, W_norm, M_t, rho_grad_norm; }
        feat{S_norm, W_norm, M_t, rho_grad_norm};

    // === USER PYSR EXPRESSION START ===
    const double machExcess = fmax(0.0, feat.M_t * feat.M_t - p.mt_ref * p.mt_ref);
    const double denominator = 1.0 + p.c1 * machExcess + p.c2 * feat.rho_grad_norm;
    if (denominator == 0.0)
    {
        return 1.0;
    }
    const double f = p.c0 / denominator
        + p.c3 * std::tanh(0.1 * (feat.S_norm - feat.W_norm));
    // === USER PYSR EXPRESSION END ===

    if (!ODW_ISFINITE(f) || !ODW_ISFINITE(p.f_min) || !ODW_ISFINITE(p.f_max)
        || p.f_min < 0.0 || p.f_min > p.f_max) return 1.0;
    return fmax(p.f_min, fmin(f, p.f_max));
}

// 用网格尺度和壁距共同限制混合长度，近壁再施加阻尼。
ODW_HD double compute_cell_mu_t(
    double rho, double T, double a, double dudx, double dudy, double dvdx, double dvdy,
    double drhodx, double drhody, double dx, double y_wall_dist, const GpuTurbConfig& cfg) {
    if (!cfg.enabled || !(rho > 0.0) || !(cfg.Cs > 0.0)) return 0.0;
    const double mu_lam = sutherland_mu(T);
    const double shear = dudy + dvdx;
    const double S = sqrt(2.0 * (dudx*dudx + dvdy*dvdy) + shear*shear);
    const double omega = fabs(dvdx - dudy);
    // Van Driest A+ = 26, estimating u_tau from the local viscous stress mu |S|.
    const double y_plus = fmax(y_wall_dist, 0.0) * sqrt(rho * S / mu_lam);
    const double l_m = fmin(cfg.Cs * dx, 0.41 * fmax(y_wall_dist, 0.5 * dx))
                     * (-expm1(-y_plus / 26.0));
    const double mu_t_base = rho * l_m * l_m * S;
    const double S_norm = S * l_m / fmax(a, 1.0);
    const double W_norm = omega * l_m / fmax(a, 1.0);
    const double M_t = S_norm;
    const double rho_grad_norm = hypot(drhodx, drhody) * dx / fmax(rho, 1e-10);
    const double factor = eval_gpu_pysr_factor(S_norm, W_norm, M_t, rho_grad_norm, cfg);
    return fmin(fmax(0.0, mu_t_base * factor), fmax(0.0, cfg.mu_t_ratio_cap) * mu_lam);
}

// Cell estimate for CFL planning. Bound the full cap, including stress coupling,
// thermal diffusion (cp_tr/cv_tr <= 5/3 for this mechanism) and scalar diffusion.
// 按允许的最大涡黏度估计显式扩散的步长限制。
ODW_HD double max_turb_diffusivity_bound(double rho, double T, const GpuTurbConfig& cfg) {
    const double r = cfg.enabled ? fmax(0.0, cfg.mu_t_ratio_cap) : 0.0;
    const double heat = (5.0 / 3.0) * (1.0 / 0.72 + r / fmax(cfg.Pr_t, 1e-12));
    const double scalar = r / fmax(cfg.Sc_t, 1e-12);
    return fmax(2.0 * (1.0 + r), fmax(heat, scalar)) * sutherland_mu(T) / fmax(rho, 1e-10);
}

namespace turb_detail {

// 求梯度只需密度和两个速度分量。
struct Flow {
    double rho, u, v;
};

ODW_HD Flow flow_at(const double* U, std::size_t n, std::size_t id) {
    double rho = 0.0;
    for (int s = 0; s < NS; ++s) rho += fmax(U[s*n + id], 0.0);
    const double inv_rho = 1.0 / fmax(rho, 1e-30);
    return {rho, U[IDX_RHOU*n + id] * inv_rho, U[IDX_RHOV*n + id] * inv_rho};
}

// 单元缓存还包含质量分数和热力学量，用于构造两侧一致的面通量。
struct Cell {
    Flow flow;
    double dudx, dudy, dvdx, dvdy;
    double T, rho_cv, mu_t, mu, kappa, rho_D;
};

// Each side reconstructs the same cell data from immutable SoA input. Centered
// differences become one-sided at open edges. The wall uses odd velocity ghosts.
// 开边界取单边差分，静止无滑移壁的虚单元速度取反。
ODW_HD Cell cell_at(int i, int j, int nx, int ny, double inv_dx, bool is_neq,
                    const GpuTurbConfig& cfg, const MechParams& mp,
                    const double* Tv, const double* U) {
    const std::size_t n = std::size_t(nx) * ny, id = std::size_t(j) * nx + i;
    Cell c;
    c.flow = flow_at(U, n, id);
    const Flow l = i > 0 ? flow_at(U, n, id-1) : c.flow;
    const Flow r = i+1 < nx ? flow_at(U, n, id+1) : c.flow;
    Flow b = j > 0 ? flow_at(U, n, id-nx) : c.flow;
    const Flow t = j+1 < ny ? flow_at(U, n, id+nx) : c.flow;
    const bool wall = j == 0 && cfg.noslip_at(i);
    if (wall) { b.u = -b.u; b.v = -b.v; }
    const double sx = (i > 0 && i+1 < nx) ? 0.5 * inv_dx : inv_dx;
    const double sy = ((j > 0 || wall) && j+1 < ny) ? 0.5 * inv_dx : inv_dx;
    c.dudx = (r.u - l.u) * sx;
    c.dvdx = (r.v - l.v) * sx;
    c.dudy = (t.u - b.u) * sy;
    c.dvdy = (t.v - b.v) * sy;
    const double drhodx = (r.rho - l.rho) * sx;
    const double drhody = (t.rho - b.rho) * sy;

    double cv, R;
    transport_properties(mp, U, n, id, is_neq, c.flow.rho, c.flow.u, c.flow.v,
                         is_neq ? 0. : Tv[id], c.T, R, cv);
    c.rho_cv = c.flow.rho * cv;
    const double a = sqrt((1.0 + R / cv) * R * c.T);
    const double dx = 1.0 / inv_dx;
    c.mu_t = compute_cell_mu_t(c.flow.rho, c.T, a, c.dudx, c.dudy, c.dvdx, c.dvdy,
                               drhodx, drhody, dx, (j + 0.5) * dx, cfg);
    const double lam = sutherland_mu(c.T);
    c.mu = lam + c.mu_t;
    c.kappa = (cv + R) * (lam / 0.72 + c.mu_t / fmax(cfg.Pr_t, 1e-12));
    c.rho_D = c.mu_t / fmax(cfg.Sc_t, 1e-12);
    return c;
}

// All fluxes below use differences over one cell, absorbing both factors of
// inv_dx into q. Limit the same integrated flux on both sides, including LTS.
ODW_HD double limited_q(double q, double rho, double rho_cv, double mu, double k, double D) {
    const double momentum_species = 0.20 * rho / fmax(2.0 * mu, D);
    const double heat = 0.20 * rho_cv / fmax(k, 1e-30);
    return fmin(q, fmin(momentum_species, heat));
}

// 对单元累加四个面的输运增量，读写数组必须分开。
ODW_HD void step_cell(
    int i, int j, int nx, int ny, double inv_dx, bool is_neq, const GpuTurbConfig& cfg,
    bool use_lts, const double* dt, const double* dt_cell, const MechParams* mp,
    const double* Tv, const double* U, double* out, double* mut_out) {
    const std::size_t n = std::size_t(nx) * ny, idx = std::size_t(j) * nx + i;
    if (!cfg.enabled) {
        for (int k = 0; k < NVAR; ++k) out[k*n + idx] = U[k*n + idx];
        if (mut_out) mut_out[idx] = 0.0;
        return;
    }

    const Cell c = cell_at(i, j, nx, ny, inv_dx, is_neq, cfg, *mp, Tv, U);
    if (mut_out) mut_out[idx] = c.mu_t;
    const double rho = c.flow.rho, u = c.flow.u, v = c.flow.v;
    const double inv_rho = 1.0 / fmax(rho, 1e-30);
    const double q0 = fmax(0.0, use_lts ? dt_cell[idx] : *dt) * inv_dx * inv_dx;
    double dm_x = 0.0, dm_y = 0.0, dE = 0.0, dev = 0.0, ds[NS] = {};

    // Adiabatic, impermeable stationary wall at half a cell. Face velocity
    // and its tangential derivative vanish, so wall work is exactly zero.
    // 绝热静止壁只有黏性力，壁面速度为零，因此没有壁面功。
    if (j == 0 && cfg.noslip_at(i)) {
        const double q = limited_q(q0, rho, c.rho_cv, 2.0*c.mu, c.kappa, c.rho_D);
        dm_x -= q * c.mu * 2.0 * u;
        dm_y -= q * c.mu * (8.0/3.0) * v;
    }
#ifdef __CUDACC__
    #pragma unroll 1
#endif
    for (int dir = 0; dir < 4; ++dir) {
        const bool x = dir < 2;
        const int sign = (dir & 1) ? -1 : 1;
        const int ni = i + (x ? sign : 0), nj = j + (x ? 0 : sign);
        if (ni < 0 || ni >= nx || nj < 0 || nj >= ny) continue;
        const std::size_t id = std::size_t(nj) * nx + ni;
        const Cell b = cell_at(ni, nj, nx, ny, inv_dx, is_neq, cfg, *mp, Tv, U);
        const double mu = 0.5 * (c.mu + b.mu);
        const double k = 0.5 * (c.kappa + b.kappa);
        const double D = 0.5 * (c.rho_D + b.rho_D);
        const double q_pair = use_lts ? fmin(q0, fmax(0.0, dt_cell[id]) * inv_dx * inv_dx) : q0;
        // Bound both cell coefficients and their arithmetic face averages.
        const double q = limited_q(q_pair, fmin(rho, b.flow.rho), fmin(c.rho_cv, b.rho_cv),
                                   fmax(c.mu, b.mu), fmax(c.kappa, b.kappa), fmax(c.rho_D, b.rho_D));

        // Normal two-point differences and averaged transverse gradients.
        // tx,ty are the outward traction components times dx (Stokes hypothesis).
        const double du = b.flow.u - u, dv = b.flow.v - v;
        const double transverse = 0.5 * sign / inv_dx;
        const double tx = mu * (x ? (4.0*du - 2.0*transverse*(c.dvdy + b.dvdy)) / 3.0
                                  : du + transverse*(c.dvdx + b.dvdx));
        const double ty = mu * (x ? dv + transverse*(c.dudy + b.dudy)
                                  : (4.0*dv - 2.0*transverse*(c.dudx + b.dudx)) / 3.0);
        dm_x += q * tx;
        dm_y += q * ty;
        dE += q * (0.5*(u + b.flow.u)*tx + 0.5*(v + b.flow.v)*ty + k*(b.T - c.T));

        const double inv_nb = 1.0 / fmax(b.flow.rho, 1e-30);
        const double Tf = 0.5 * (c.T + b.T);
        // 组分扩散携带焓，双温模式还要同步更新独立的振动能。
        // Transport species enthalpies with their mass fluxes. In NEQ the
        // separate ev flux carries all vibrational energy, exactly once.
        for (int s = 0; s < NS; ++s) {
            const SpeciesData& sp = mp->sp[s];
            const double flux = q * D * (U[s*n + id]*inv_nb - U[s*n + idx]*inv_rho);
            ds[s] += flux;
            dE += (sp.hf0 + (sp.cv_tr + sp.R) * Tf) * flux;
        }
        if (is_neq) {
            dev += q * D * (U[IDX_RHOEV*n + id]*inv_nb - U[IDX_RHOEV*n + idx]*inv_rho);
        } else if (D > 0.0) {
            // Keep the expensive mode loop rolled without forcing ds[] into local memory.
#ifdef __CUDACC__
            #pragma unroll 1
#endif
            for (int s = 0; s < NS; ++s) {
                if (mp->sp[s].n_modes == 0) continue;
                const double dY = U[s*n + id]*inv_nb - U[s*n + idx]*inv_rho;
                if (dY != 0.0) dE += q * D * dY * species_ev(mp->sp[s], Tf);
            }
        }
    }

    double sum = 0.0;
    for (int s = 0; s < NS; ++s) {
        ds[s] = fmax(0.0, U[s*n + idx] + ds[s]);
        sum += ds[s];
    }
    const double scale = sum > 0.0 ? rho / sum : 1.0;
    for (int s = 0; s < NS; ++s) out[s*n + idx] = ds[s] * scale;
    out[IDX_RHOU*n + idx] = U[IDX_RHOU*n + idx] + dm_x;
    out[IDX_RHOV*n + idx] = U[IDX_RHOV*n + idx] + dm_y;
    out[IDX_RHOE*n + idx] = U[IDX_RHOE*n + idx] + dE + dev;
    out[IDX_RHOEV*n + idx] = is_neq ? fmax(0.0, U[IDX_RHOEV*n + idx] + dev) : U[IDX_RHOEV*n + idx];
}

} // namespace turb_detail

// Use separate input and output buffers in the solver's [NVAR][ny][nx] layout.
#ifdef __CUDACC__
// 每个 CUDA 线程负责一个单元，调用与主机相同的面通量计算。
__global__ void turbulent_viscous_step_kernel(
    int nx, int ny, double inv_dx, bool is_neq, GpuTurbConfig tcfg, bool use_lts,
    const double* d_dt, const double* d_dt_cell, const MechParams* d_mp_ptr,
    const double* d_Tv, const double* U_in, double* U_out, double* d_mut_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    turb_detail::step_cell(i, j, nx, ny, inv_dx, is_neq, tcfg, use_lts, d_dt, d_dt_cell,
                           d_mp_ptr, d_Tv, U_in, U_out, d_mut_out);
}
#endif

// 主机循环按相同的二维下标访问各守恒量分量。
inline void turbulent_viscous_step_cpu(
    int nx, int ny, double inv_dx, bool is_neq, const GpuTurbConfig& tcfg, bool use_lts,
    const double* dt, const double* dt_cell, const MechParams* mp, const double* Tv,
    const double* U_in, double* U_out, double* mut_out = nullptr) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            turb_detail::step_cell(i, j, nx, ny, inv_dx, is_neq, tcfg, use_lts, dt, dt_cell,
                                   mp, Tv, U_in, U_out, mut_out);
}

// Vector interface follows species_diffusion_cpu in main_cpu_v4.cpp.
inline void turbulent_viscous_step_cpu(
    int nx, int ny, double dt_global, double inv_dx, bool use_lts,
    const std::vector<double>& dt_cell, const MechParams& mp, bool is_neq,
    const GpuTurbConfig& tcfg, const std::vector<double>& Tv_hint,
    const std::vector<double>& U_in, std::vector<double>& U_out,
    std::vector<double>* mut_out = nullptr) {
    const std::size_t n = std::size_t(nx) * ny;
    U_out.resize(n * NVAR);
    if (mut_out) mut_out->resize(n);
    turbulent_viscous_step_cpu(nx, ny, inv_dx, is_neq, tcfg, use_lts, &dt_global, dt_cell.data(),
                               &mp, Tv_hint.data(), U_in.data(), U_out.data(),
                               mut_out ? mut_out->data() : nullptr);
}

} // namespace odw2d
