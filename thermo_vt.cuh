// 处理单温平衡和双温非平衡混合气的热力学状态。
// 输入为机理参数、组分密度、动量、总能量和振动能。
// 由能量约束求平动转动温度 T、振动温度 Tv、压力及声速。
// 主机按 T 的负三分之一次方等距制表，供 CPU 和 GPU 查用。
// 按各振动模态的弛豫率计算给定时间步内的振动能变化。
#pragma once
#include "mech_data.cuh"
#include <algorithm>
#include <type_traits>
#include <vector>

namespace odw2d {

// L2-resident transposed [NS][MAX_VT_MODES] degree-7 Taylor table for inverse V-T relaxation time:
//   inv_tau_p(T) = 1 / (tau_{s,m,r} * p_atm) = exp(-C_{m,r} - D_{m,r} * T^(-1/3))
// Tabulating the reciprocal directly eliminates division inside the hot loop.
// 表内以碰撞组分为外层、振动模态为内层，顺序与机理中的系数表相反。
struct WuVtTableMeta {
    double negC_T[NS * MAX_VT_MODES]; // [r * MAX_VT_MODES + mid]
    double negD_T[NS * MAX_VT_MODES]; // [r * MAX_VT_MODES + mid]
    double lo, hi, step, invstep;
    int intervals;
    int n_modes;
};

// 主机保存各节点的弛豫率系数，设备端分别接收元数据和表体。
struct WuVtTableHost {
    WuVtTableMeta meta{};
    std::vector<double> table; // (intervals + 1) * NS * MAX_VT_MODES

    // 温度越高，变换后的坐标越小，因此下界由 Tmax 决定。
    void build(const MechParams& mp, double Tmin = 200.0, double Tmax = 20000.0, double a = 0.08) {
        meta.lo = 1.0 / std::cbrt(Tmax);
        meta.hi = 1.0 / std::cbrt(Tmin);
        meta.n_modes = mp.n_total_modes;
        double maxD = 0.0;
        for (int i = 0; i < NS * MAX_VT_MODES; ++i) { meta.negC_T[i] = 0.0; meta.negD_T[i] = 0.0; }
        for (int mid = 0; mid < mp.n_total_modes; ++mid) {
            for (int r = 0; r < NS; ++r) {
                double c = -mp.vt_C[mid * NS + r];
                double d = -mp.vt_D[mid * NS + r];
                meta.negC_T[r * MAX_VT_MODES + mid] = c;
                meta.negD_T[r * MAX_VT_MODES + mid] = d;
                maxD = std::max(maxD, std::abs(d));
            }
        }
        int cnt = std::max(1, static_cast<int>(std::ceil((meta.hi - meta.lo) * maxD / (2.0 * a))));
        if (cnt > 4096) cnt = 4096;
        meta.intervals = cnt;
        meta.step = (meta.hi - meta.lo) / cnt;
        meta.invstep = 1.0 / meta.step;
        table.resize(static_cast<std::size_t>(cnt + 1) * NS * MAX_VT_MODES, 0.0);
        for (int k = 0; k <= cnt; ++k) {
            double z = meta.lo + k * meta.step;
            double* row = table.data() + static_cast<std::size_t>(k) * NS * MAX_VT_MODES;
            for (int r = 0; r < NS; ++r) {
                for (int mid = 0; mid < mp.n_total_modes; ++mid) {
                    int idx = r * MAX_VT_MODES + mid;
                    double ex = meta.negC_T[idx] + meta.negD_T[idx] * z;
                    if (ex > 32.0) ex = 32.0;   // clamp tau_p >= ~1.2e-14
                    if (ex < -300.0) ex = -300.0;
                    row[idx] = std::exp(ex);
                }
            }
        }
    }

    std::size_t bytes() const { return table.size() * sizeof(double); }
};

ODW_HD double safe_exp(double x) {
    if (x > 80.0) x = 80.0;
    if (x < -80.0) x = -80.0;
    return exp(x);
}

template<class Real>
ODW_HD Real oscillator_population(Real x) {
    if (x > 80) return 0;
    if constexpr (std::is_same_v<Real, float>)
        return 1.f / (x < .01f ? expm1f(x) : expf(x) - 1.f);
    else
        return 1. / (x < .01 ? expm1(x) : exp(x) - 1.);
}

// 单模态振动能按单位质量计算，g 为模态简并度。
ODW_HD double species_ev_mode(double R, double theta, double g, double Tv) {
    if (Tv < 50.0) Tv = 50.0;
    double x = theta / Tv;
    if (x > 80.0) return 0.0;
    return g * R * theta * oscillator_population(x);
}

ODW_HD double species_ev(const SpeciesData& sp, double Tv) {
    double ev = 0.0;
    for (int m = 0; m < sp.n_modes; ++m)
        ev += species_ev_mode(sp.R, sp.theta_v[m], sp.g_v[m], Tv);
    return ev;
}

ODW_HD double species_cv_vib(const SpeciesData& sp, double Tv) {
    if (Tv < 50.0) Tv = 50.0;
    double cv = 0.0;
    for (int m = 0; m < sp.n_modes; ++m) {
        double x = sp.theta_v[m] / Tv;
        if (x > 80.0) continue;
        const double n = oscillator_population(x);
        cv += sp.g_v[m] * sp.R * x * x * n * (1. + n);
    }
    return cv;
}

ODW_HD double mixture_ev(const MechParams& mp, const double Y[NS], double Tv) {
    double ev = 0.0;
    for (int s = 0; s < NS; ++s)
        if (Y[s] > 0.0 && mp.sp[s].n_modes > 0) ev += Y[s] * species_ev(mp.sp[s], Tv);
    return ev;
}

template<class Real> struct Equilibrium {
    Real temperature, cv;
};

// Invert sensible energy cv_tr*T + ev(T) for the one-temperature model.
// The energy-only temperature bounds the solution from above. A cached
// temperature can accelerate the solve but cannot replace the energy test.
// Values are either mass fractions or partial densities (also in GPU tiles).
// The chemistry path already has the weights multiplied by each gas constant.
template<bool Weighted = false, class Real, class Row>
ODW_HD Equilibrium<Real> equilibrium(const MechParams& mp, const Row* values, Real cv_tr,
                                     Real target, Real hint, Real scale = 1, int column = 0) {
    constexpr Real tol = std::is_same_v<Real, float> ? Real(4e-7) : Real(2e-13);
    Real low = 100, high = 30000;
    const Real frozen = target / cv_tr;
    if (frozen < high) high = frozen > low ? frozen : low;
    if (mp.n_total_modes == 0) return {high, cv_tr};
    Real t = hint >= low && hint <= high ? hint : high;
    Real cv = cv_tr;
    #pragma unroll 1
    for (int it = 0; it < 12; ++it) {
        Real energy = 0, slope = 0;
        const Real inv_t = 1 / t;
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            Real weight;
            if constexpr (std::is_array_v<Row>) weight = values[s][column];
            else weight = values[s];
            if (!(weight > 0)) continue;
            const auto& sp = mp.sp[s];
            if constexpr (!Weighted) weight *= Real(sp.R) * scale;
            #pragma unroll 1
            for (int m = 0; m < sp.n_modes; ++m) {
                const Real theta = Real(sp.theta_v[m]), x = theta * inv_t;
                const Real n = oscillator_population(x);
                const Real e = weight * Real(sp.g_v[m]) * theta * n;
                energy += e;
                slope += e * x * (1 + n);
            }
        }
        cv = cv_tr + slope * inv_t;
        const Real residual = (target - cv_tr * t) - energy;
        if (residual > 0) low = t;
        else high = t;
        Real next = t + residual / cv;
        if (next < low) next = low;
        if (next > high) next = high;
        if (fabs(next - t) <= tol * t) return {next, cv};
        t = next;
    }
    return {t, cv};
}

ODW_HD float solve_T_eq_f32(const MechParams* mp, const float partial[NS], float inv_rho,
                            float cv_tr, float hf0, float e_int, float hint, float* cv = nullptr) {
    const auto eq = equilibrium(*mp, partial, cv_tr, e_int - hf0, hint, inv_rho);
    if (cv) *cv = eq.cv;
    return eq.temperature;
}

// Modal weights can be Y_s R_s or rho_s R_s as long as the target has
// matching units. Keep the inverse bracketed even for stale, very cold
// hints. Far from the root, log(E) is nearly linear in inverse temperature.
template<class Real>
ODW_HD Real invert_vibrational_energy(const MechParams& mp, const Real weight[NS], Real target,
                                      Real hint, Real fallback) {
    Real low = 100, high = 30000;
    if (!mp.n_total_modes) return fallback;
    if (!(target > 0)) {
        for (int s = 0; s < NS; ++s)
            if (weight[s] > 0 && mp.sp[s].n_modes) return low;
        return fallback;
    }
    Real tv = hint >= low && hint <= high ? hint : Real(1000);
    constexpr Real tol = sizeof(Real) == sizeof(float) ? Real(2e-6) : Real(2e-11);
    #pragma unroll 1
    for (int it = 0; it < 52; ++it) {
        Real energy = 0, slope = 0;  // slope = Tv * dE / dTv
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            if (!(weight[s] > 0)) continue;
            const auto& sp = mp.sp[s];
            #pragma unroll 2
            for (int m = 0; m < sp.n_modes; ++m) {
                const Real theta = Real(sp.theta_v[m]), x = theta / tv;
                if (x > 80) continue;
                const Real occupation = oscillator_population(x);
                const Real e = weight[s] * Real(sp.g_v[m]) * theta * occupation;
                energy += e;
                slope += e * x * (1 + occupation);
            }
        }
        const Real residual = energy - target;
        if (fabs(residual) <= tol * target) return tv;
        if (residual > 0) high = tv;
        else low = tv;
        if (high - low <= tol * tv) return (low + high) / 2;
        Real next = (low + high) / 2;
        // Reserve the last iterations for guaranteed bisection convergence.
        if (it < 12 && slope > 0 && energy > 0) {
            Real proposed;
            if (energy > 2 * target || target > 2 * energy) {
                Real ratio;
                if constexpr (sizeof(Real) == sizeof(float))
                    ratio = logf(energy) - logf(target);
                else
                    ratio = log(energy) - log(target);
                proposed = tv / (1 + ratio * (energy / slope));
            } else {
                proposed = tv - residual * (tv / slope);
            }
            if (proposed > low && proposed < high) next = proposed;
        }
        if (fabs(next - tv) <= tol * tv) return next;
        tv = next;
    }
    return tv;
}

ODW_HD double invert_Tv(const MechParams& mp, const double Y[NS], double ev_target, double Tv_guess,
                        double fallback = 100.) {
    double weight[NS];
    for (int s = 0; s < NS; ++s) weight[s] = Y[s] * mp.sp[s].R;
    return invert_vibrational_energy(mp, weight, ev_target, Tv_guess, fallback);
}

// 先从总能量中扣除动能，再按热力学模型分配内能。
ODW_HD void conserved_to_primitive(
    const MechParams& mp,
    const double U[NVAR],
    bool is_neq,
    double& rho,
    double Y[NS],
    double& u,
    double& v,
    double& p,
    double& T,
    double& Tv,
    double& a,
    double* heat_capacity = nullptr) {
    rho = 0.0;
    for (int s = 0; s < NS; ++s) rho += (U[s] > 0.0 ? U[s] : 0.0);
    if (rho < 1e-12) rho = 1e-12;
    double inv_rho = 1.0 / rho;
    for (int s = 0; s < NS; ++s) Y[s] = (U[s] > 0.0 ? U[s] : 0.0) * inv_rho;

    u = U[IDX_RHOU] * inv_rho;
    v = U[IDX_RHOV] * inv_rho;
    double e_int = U[IDX_RHOE] * inv_rho - 0.5 * (u * u + v * v);

    double R_mix = 0.0, cv_tr_mix = 0.0, hf0_mix = 0.0;
    for (int s = 0; s < NS; ++s) {
        R_mix += Y[s] * mp.sp[s].R;
        cv_tr_mix += Y[s] * mp.sp[s].cv_tr;
        hf0_mix += Y[s] * mp.sp[s].hf0;
    }

    // 双温模式单独输运振动能，扣除该项后可直接解出 T。
    if (is_neq) {
        double ev = U[IDX_RHOEV] * inv_rho;
        if (ev < 0.0) ev = 0.0;
        T = (e_int - ev - hf0_mix) / cv_tr_mix;
        if (T < 100.0) T = 100.0;
        if (T > 30000.0) T = 30000.0;
        Tv = mp.n_total_modes ? invert_Tv(mp, Y, ev, Tv >= 100.0 ? Tv : T, T) : T;
        double gamma_f = 1.0 + R_mix / cv_tr_mix;
        if (heat_capacity) *heat_capacity = cv_tr_mix;
        p = rho * R_mix * T;
        a = sqrt(gamma_f * R_mix * T);
    } else {
        // 单温模式令 Tv=T，迭代时需同时更新振动能及其温度导数。
        const auto eq = equilibrium(mp, Y, cv_tr_mix, e_int - hf0_mix, T);
        if (heat_capacity) *heat_capacity = eq.cv;
        T = Tv = eq.temperature;
        p = rho * R_mix * T;
        a = sqrt((1.0 + R_mix / eq.cv) * R_mix * T);
    }
}

// 用无量纲吉布斯自由能计算反应平衡常数所需的组分项。
ODW_HD double species_g_over_RT(const SpeciesData& sp, double T) {
    if (T < 200.0) T = 200.0;
    if (T > 6000.0) T = 6000.0;
    const double* a = (T < sp.T_mid) ? sp.nasa_lo : sp.nasa_hi;
    double T2 = T * T, T3 = T2 * T, T4 = T2 * T2;
    double h_RT = a[0] + a[1]*T/2.0 + a[2]*T2/3.0 + a[3]*T3/4.0 + a[4]*T4/5.0 + a[5]/T;
    double s_R  = a[0]*log(T) + a[1]*T + a[2]*T2/2.0 + a[3]*T3/3.0 + a[4]*T4/4.0 + a[6];
    return h_RT - s_R;
}

// Fast L2-resident table-accelerated Landau-Teller V-T exchange (eliminates 117 exp() calls per cell!).
// 按碰撞组分的摩尔分数和压力加权，逐模态累加能量交换。
ODW_HD double compute_Q_TV_table(
    const MechParams& mp,
    const WuVtTableMeta& vt,
    const double* __restrict__ vt_table,
    double rho,
    const double Y[NS],
    double p,
    double T,
    double Tv,
    double dt) {
    if (ODW_USE_REDUCED_H2_SOLVER && T < 350.0 && fabs(T - Tv) < 1.0) return 0.0;

    double X[NS];
    double sum_n = 0.0;
    for (int s = 0; s < NS; ++s) { X[s] = Y[s] / mp.sp[s].W; sum_n += X[s]; }
    double inv_n = 1.0 / (sum_n > 1e-30 ? sum_n : 1e-30);
    for (int s = 0; s < NS; ++s) X[s] *= inv_n;

    float p_atm = static_cast<float>(p / P_ATM);
    if (p_atm < 1e-6f) p_atm = 1e-6f;
    float T_clamped = static_cast<float>(T > 200.0 ? T : 200.0);
    float z = 1.0f / cbrtf(T_clamped);

    float inv_tau_mode[MAX_VT_MODES];
    #pragma unroll
    for (int m = 0; m < MAX_VT_MODES; ++m) inv_tau_mode[m] = 0.0f;

    // 表内取最近节点并用多项式修正偏差，表外直接计算指数。
    if (z >= static_cast<float>(vt.lo) && z <= static_cast<float>(vt.hi)) {
        int k = static_cast<int>((z - static_cast<float>(vt.lo)) * static_cast<float>(vt.invstep) + 0.5f);
        if (k < 0) k = 0;
        if (k > vt.intervals) k = vt.intervals;
        float dz = z - (static_cast<float>(vt.lo) + k * static_cast<float>(vt.step));
        const double* __restrict__ row = vt_table + static_cast<std::size_t>(k) * NS * MAX_VT_MODES;

        for (int r = 0; r < NS; ++r) {
            float xr = static_cast<float>(X[r]);
            if (xr <= 0.0f) continue;
            float xr_p = xr * p_atm;
            const double* __restrict__ Dr = vt.negD_T + r * MAX_VT_MODES;
            const double* __restrict__ Rr = row + r * MAX_VT_MODES;
            for (int mid = 0; mid < vt.n_modes; ++mid) {
                float x = static_cast<float>(Dr[mid]) * dz;
                float poly = 1.0f + x * (1.0f + x * (0.5f + x * (
                    0.16666667f + x * (0.041666668f + x * 0.008333334f))));
#ifdef __CUDA_ARCH__
                inv_tau_mode[mid] += xr_p * static_cast<float>(__ldg(&Rr[mid])) * poly;
#else
                inv_tau_mode[mid] += xr_p * static_cast<float>(Rr[mid]) * poly;
#endif
            }
        }
    } else {
        for (int r = 0; r < NS; ++r) {
            float xr = static_cast<float>(X[r]);
            if (xr <= 0.0f) continue;
            float xr_p = xr * p_atm;
            for (int mid = 0; mid < vt.n_modes; ++mid) {
                float ex = static_cast<float>(vt.negC_T[r * MAX_VT_MODES + mid]) + static_cast<float>(vt.negD_T[r * MAX_VT_MODES + mid]) * z;
                if (ex > 32.0f) ex = 32.0f;
                inv_tau_mode[mid] += xr_p * static_cast<float>(safe_exp(ex));
            }
        }
    }

    double d_rho_ev = 0.0;
    float dt_f = static_cast<float>(dt);
    for (int mid = 0; mid < vt.n_modes; ++mid) {
        int s = mp.mode_sp[mid];
        if (Y[s] <= 1e-15 || inv_tau_mode[mid] <= 0.0f) continue;
        int m = mp.mode_local[mid];
        double ev_eq  = species_ev_mode(mp.sp[s].R, mp.sp[s].theta_v[m], mp.sp[s].g_v[m], T);
        double ev_cur = species_ev_mode(mp.sp[s].R, mp.sp[s].theta_v[m], mp.sp[s].g_v[m], Tv);
        float alpha = -expm1f(-dt_f * inv_tau_mode[mid]);
        d_rho_ev += (rho * Y[s]) * (ev_eq - ev_cur) * static_cast<double>(alpha);
    }
    return d_rho_ev;
}

} // namespace odw2d
