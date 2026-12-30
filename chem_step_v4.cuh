// 单元内的振动弛豫与有限速率化学积分，供二维和三维共用。
// 输入为守恒量、机理、弛豫表、剩余步长和振动温度初值。
// 非平衡模式按反应类型选用 QCT 或 CVCV 速率修正。
// 利用氢、氧元素守恒将隐式增量方程缩减为六阶线性系统。
// 就地更新组分和振动能，返回未积分的时间，供刚性单元继续子步。
#pragma once
#include "thermo_vt.cuh"
#include "pasr_tci.cuh"
#include <cfloat>

namespace odw2d {

ODW_HD float fast_expf(float x) {
    if (x > 80.0f) x = 80.0f;
    if (x < -80.0f) x = -80.0f;
#ifdef __CUDA_ARCH__
    return __expf(x);
#else
    return std::exp(x);
#endif
}

ODW_HD float fast_logf(float x) {
#ifdef __CUDA_ARCH__
    return __logf(x);
#else
    return std::log(x);
#endif
}

ODW_HD float fast_powf(float a, float b) {
#ifdef __CUDA_ARCH__
    return __powf(a, b);
#else
    return std::pow(a, b);
#endif
}

ODW_HD float mode_ev_f32(const SpeciesData& sp, int m, float inv_T) {
    const float theta = static_cast<float>(sp.theta_v[m]);
    const float x = theta * inv_T;
    if (x < 40.0f)
        return static_cast<float>(sp.g_v[m]) * static_cast<float>(sp.R) * theta / (fast_expf(x) - 1.0f);
    return 0.0f;
}

ODW_HD float species_ev_f32(const SpeciesData& sp, float T) {
    const float inv_T = 1.0f / fmaxf(T, 50.0f);
    float ev = 0.0f;
    for (int m = 0; m < sp.n_modes; ++m) ev += mode_ev_f32(sp, m, inv_T);
    return ev;
}

// 化学计算只需局部热力学量，已有 Tv 可作为反演初值。
ODW_HD void fast_thermo_chem_f32(
    const MechParams& mp, const double U[NVAR], bool is_neq,
    float& rho_out, float& p_out, float& T_out, float& Tv_out, float Tv_hint_f) {
    float rho = 0.0f, rho_R[NS], cv_tr = 0.0f, R_mix = 0.0f, hf0 = 0.0f;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const float rs = fmaxf(static_cast<float>(U[s]), 0.0f);
        rho += rs;
        rho_R[s] = rs * static_cast<float>(mp.sp[s].R);
        R_mix += rho_R[s];
        cv_tr += rs * static_cast<float>(mp.sp[s].cv_tr);
        hf0 += rs * static_cast<float>(mp.sp[s].hf0);
    }
    rho = fmaxf(rho, 1e-12f);
    const float inv_rho = 1.0f / rho;
    cv_tr *= inv_rho;
    R_mix *= inv_rho;
    hf0 *= inv_rho;
    const float u = static_cast<float>(U[IDX_RHOU]) * inv_rho;
    const float v = static_cast<float>(U[IDX_RHOV]) * inv_rho;
    const float e_int = static_cast<float>(U[IDX_RHOE]) * inv_rho - 0.5f * (u*u + v*v);
    const float ev = is_neq ? fmaxf(static_cast<float>(U[IDX_RHOEV]) * inv_rho, 0.0f) : 0.0f;
    const float T_tr = fminf(30000.0f, fmaxf(100.0f, (e_int - ev - hf0) / fmaxf(cv_tr, 1e-12f)));
    float Tv = 200.0f;
    if (!is_neq || ev > 1e-3f) {
        Tv = (Tv_hint_f >= 100.0f && Tv_hint_f <= 30000.0f) ? Tv_hint_f : T_tr;
        // Solve per unit volume to reuse rho_R across Newton iterations.
        const float target = is_neq ? static_cast<float>(U[IDX_RHOEV]) : rho * (e_int - hf0);
        const float cv_base = is_neq ? 0.0f : rho * cv_tr;
        #pragma unroll 1
        for (int it = 0; it < (is_neq ? 4 : 5); ++it) {
            const float inv_Tv = 1.0f / Tv;
            float energy = cv_base * Tv, cv_T = energy;
            // Reuse each oscillator occupation for both energy and T * dE/dT.
            #pragma unroll 1
            for (int s = 0; s < NS; ++s) {
                const SpeciesData& sp = mp.sp[s];
                if (rho_R[s] <= 0.0f) continue;
                #pragma unroll 2
                for (int m = 0; m < sp.n_modes; ++m) {
                    const float theta = static_cast<float>(sp.theta_v[m]);
                    const float x = theta * inv_Tv;
                    if (x < 40.0f) {
                        const float n = 1.0f / (fast_expf(x) - 1.0f);
                        const float e = rho_R[s] * static_cast<float>(sp.g_v[m]) * theta * n;
                        energy += e;
                        cv_T += e * x * (1.0f + n);
                    }
                }
            }
            if (cv_T <= 1e-12f) break;
            float next = Tv + (target - energy) * (Tv / cv_T);
            // With a stale hint, invert a single effective oscillator to avoid
            // taking a huge Newton step on the cold, nearly flat part of E(Tv).
            if (is_neq && (energy > 2.0f * target || target > 2.0f * energy)) {
                // Approximate the inverse of slope = x / (1 - exp(-x)).
                // x ~ 2*(slope-1) near one and x ~ slope at large slope.
                const float slope = cv_T / energy;
                const float x = fmaxf(0.01f, slope - 1.0f / slope);
                next = Tv * x / fast_logf(1.0f + (fast_expf(x) - 1.0f) * (energy / target));
            }
            next = fminf(30000.0f, fmaxf(100.0f, next));
            const float change = fabsf(next - Tv);
            Tv = next;
            if (change < 0.05f) break;
        }
    }
    rho_out = rho;
    Tv_out = Tv;
    T_out = is_neq ? T_tr : Tv;
    p_out = rho * R_mix * T_out;
}

// 用控制分子的振动特征温度和 T、Tv 计算 CVCV 速率修正因子。
ODW_HD float cvcv_efficiency_f32(float T, float Tv, float theta, float alpha, float U, float Ed, float Ta) {
    if (Ta <= 0.0f || theta <= 0.0f || fabsf(T - Tv) < 1.0f) return 1.0f;
    float Ea = alpha * Ta;
    if (Ea > Ed) Ea = Ed;
    float inv_T = 1.0f / T, inv_Tv = 1.0f / Tv, inv_U = 1.0f / U;
    float inv_Tm = inv_Tv - inv_T - inv_U;
    float inv_T0 = inv_T - inv_U;

    auto Q_pos = [&](float inv_t, float E_lim) -> float {
        float a = theta * inv_t, b = E_lim * inv_t;
        if (fabsf(a) < 1e-5f) return E_lim / theta;
        if (a > 0.0f) return (1.0f - fast_expf(-b)) / (1.0f - fast_expf(-a));
        return (fast_expf(-b) - 1.0f) / (fast_expf(-a) - 1.0f);
    };

    float Q_T_Ed  = Q_pos(inv_T,  Ed), Q_Tv_Ed = Q_pos(inv_Tv, Ed);
    float Q_T_Ea  = Q_pos(inv_T,  Ea), Q_Tv_Ea = Q_pos(inv_Tv, Ea);
    float Q_T0_Ed = Q_pos(inv_T0, Ed), Q_T0_Ea = Q_pos(inv_T0, Ea);
    float Q_Tm_Ed = Q_pos(inv_Tm, Ed), Q_Tm_Ea = Q_pos(inv_Tm, Ea);

    float exp_ea = fast_expf(-Ea * inv_T);
    float num = Q_T_Ed  * (exp_ea * Q_Tv_Ea + (Q_Tm_Ed - Q_Tm_Ea));
    float den = Q_Tv_Ed * (exp_ea * Q_T_Ea  + (Q_T0_Ed - Q_T0_Ea));
    if (den <= 1e-30f) return 1.0f;
    float phi = num / den;
    if (!ODW_ISFINITE(phi)) return 1.0f;
    if (phi < 0.05f) phi = 0.05f;
    if (phi > 5.0f)  phi = 5.0f;
    return phi;
}

ODW_HD float species_g_over_RT_f32(const SpeciesData& sp, float T, float logT) {
    if (T < 200.0f) T = 200.0f;
    if (T > 6000.0f) T = 6000.0f;
    const double* a = (T < sp.T_mid) ? sp.nasa_lo : sp.nasa_hi;
    float a0 = static_cast<float>(a[0]), a1 = static_cast<float>(a[1]);
    float a2 = static_cast<float>(a[2]), a3 = static_cast<float>(a[3]);
    float a4 = static_cast<float>(a[4]), a5 = static_cast<float>(a[5]), a6 = static_cast<float>(a[6]);
    float T2 = T * T, T3 = T2 * T, T4 = T2 * T2;
    float h_RT = a0 + a1*T*0.5f + a2*T2*(1.0f/3.0f) + a3*T3*0.25f + a4*T4*0.2f + a5/T;
    float s_R  = a0*logT + a1*T + a2*T2*0.5f + a3*T3*(1.0f/3.0f) + a4*T4*0.25f + a6;
    return h_RT - s_R;
}

// 带主元选择的原地消元，成功后右端向量 b 存放解。
template <int N, typename Real>
ODW_HD bool solve_lu_pivot_v4(Real a[N][N], Real b[N]) {
    #pragma unroll 1
    for (int k = 0; k < N; ++k) {
        int piv = k;
        Real mx = fabs(a[k][k]);
        for (int i = k + 1; i < N; ++i) {
            Real v = fabs(a[i][k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (!ODW_ISFINITE(mx) || mx < static_cast<Real>(1e-30)) return false;
        if (piv != k) {
            for (int j = k; j < N; ++j) { Real t = a[k][j]; a[k][j] = a[piv][j]; a[piv][j] = t; }
            Real tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        Real inv = static_cast<Real>(1.0) / a[k][k];
        for (int i = k + 1; i < N; ++i) {
            Real f = a[i][k] * inv;
            for (int j = k + 1; j < N; ++j) a[i][j] -= f * a[k][j];
            b[i] -= f * b[k];
        }
    }
    #pragma unroll 1
    for (int i = N - 1; i >= 0; --i) {
        Real s = b[i];
        for (int j = i + 1; j < N; ++j) s -= a[i][j] * b[j];
        s /= a[i][i];
        if (!ODW_ISFINITE(s)) return false;
        b[i] = s;
    }
    return true;
}

// V-T 交换只改变振动能分量，总能量保持不变。
ODW_HD void advance_vt_cell_v4(
    const MechParams& mp,
    const WuVtTableMeta& vt,
    const double* __restrict__ vt_table,
    double U[NVAR],
    double dt_phys,
    double& Tv_hint) {
    float rho, p, T, Tv;
    fast_thermo_chem_f32(mp, U, true, rho, p, T, Tv, static_cast<float>(Tv_hint));
    Tv_hint = Tv;
    if (ODW_USE_REDUCED_H2_SOLVER && T < 350.0f && fabsf(T - Tv) < 1.0f) {
        if (U[IDX_RHOEV] < 0.0) U[IDX_RHOEV] = 0.0;
        return;
    }

    // Same transposed table and Taylor correction as compute_Q_TV_table.
    // Normalize molar densities directly, without forming double Y and X.
    float c[NS], sum_c = 0.0f;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        c[s] = fmaxf(static_cast<float>(U[s]), 0.0f) / static_cast<float>(mp.sp[s].W);
        sum_c += c[s];
    }
    const float scale = fmaxf(p / static_cast<float>(P_ATM), 1e-6f) / fmaxf(sum_c, 1e-30f);
    const float z = 1.0f / cbrtf(fmaxf(T, 200.0f));
    const float lo = static_cast<float>(vt.lo);
    const bool in_table = z >= lo && z <= static_cast<float>(vt.hi);
    int k = static_cast<int>((z - lo) * static_cast<float>(vt.invstep) + 0.5f);
    if (k < 0) k = 0;
    if (k > vt.intervals) k = vt.intervals;
    const float dz = z - (lo + k * static_cast<float>(vt.step));
    const float inv_T = 1.0f / T, inv_Tv = 1.0f / Tv;
    double d_rho_ev_tv = 0.0;
    #pragma unroll 1
    for (int mid = 0; mid < vt.n_modes; ++mid) {
        const int s = mp.mode_sp[mid];
        if (static_cast<float>(U[s]) <= 1e-15f * rho) continue;
        float inv_tau = 0.0f;
        #pragma unroll 1
        for (int r = 0; r < NS; ++r) {
            if (c[r] <= 0.0f) continue;
            const int idx = r * MAX_VT_MODES + mid;
            const float D = static_cast<float>(vt.negD_T[idx]);
            float rate;
            if (in_table) {
                const float x = D * dz;
                const float poly = 1.0f + x * (1.0f + x * (0.5f + x * (
                    0.16666667f + x * (0.041666668f + x * 0.008333334f))));
                rate = static_cast<float>(vt_table[k * NS * MAX_VT_MODES + idx]) * poly;
            } else {
                rate = fast_expf(static_cast<float>(vt.negC_T[idx]) + D * z);
            }
            inv_tau += c[r] * rate;
        }
        const int m = mp.mode_local[mid];
        // 用 expm1 计算本步弛豫比例，减小步长很小时的相消误差。
        const float alpha = -expm1f(-static_cast<float>(dt_phys) * scale * inv_tau);
        const float de = mode_ev_f32(mp.sp[s], m, inv_T) - mode_ev_f32(mp.sp[s], m, inv_Tv);
        d_rho_ev_tv += U[s] * static_cast<double>(de) * static_cast<double>(alpha);
    }
    U[IDX_RHOEV] += d_rho_ev_tv;
    if (U[IDX_RHOEV] < 0.0) U[IDX_RHOEV] = 0.0;
}

// Fixed-temperature mass action. Differentiate the product directly so that a
// missing reactant can still contribute a nonzero Jacobian column at c = 0.
ODW_HD double concentration_product(const float* c, int count, const int* ids,
                                    const Stoich* nu, int derivative = -1) {
    double value = 1.;
    for (int j = 0; j < count; ++j) {
        double x = c[ids[j]], power = nu[j];
        if (j == derivative) {
            value *= power;
            power -= 1.;
            if (power < 0) x = fmax(x, 1.e-30);
        }
        if (power == 1.) value *= x;
        else if (power == 2.) value *= x * x;
        else if (power != 0.) value *= pow(x, power);
    }
    return value;
}

// Effective forward rate and its derivative with respect to [M]. Evaluate
// Arrhenius factors in double (large A and negative beta can cancel).
ODW_HD double forward_rate(const ReactionData& rx, double T, double M, double& dk) {
    const double high = rx.A * pow(T, rx.beta) * exp(-rx.Ta / T);
    dk = rx.third ? high : 0.;
    if (!rx.falloff_type) return rx.third ? high * M : high;
    const double low = rx.A_low * pow(T, rx.beta_low) * exp(-rx.Ta_low / T);
    const double Pr = low * M / fmax(high, 1.e-300);
    const double inv = 1. / (1. + Pr);
    double F = 1., slope = 0.;
    if (rx.falloff_type == 2) {
        const auto* t = rx.troe;
        double center = (1. - t[0]) * exp(-T / t[1]) + t[0] * exp(-T / t[2]);
        if (t[3] > 0.) center += exp(-t[3] / T);
        const double L = log10(fmax(center, 1.e-300));
        const double n = 0.75 - 1.27 * L;
        const double x = log10(fmax(Pr, 1.e-300)) - 0.4 - 0.67 * L;
        const double z = n - 0.14 * x, den = z*z + x*x;
        F = pow(10., L * z*z / den);
        slope = -2. * L * n * x * z / (den * den); // d log F / d log Pr
    }
    dk = low * inv * F * (inv + slope);
    return low * M * inv * F;
}

ODW_HD void accumulate_reaction(const ReactionData& rx, float T, const float* c,
                                const float* gRT, float log_c0, float* omega, float J[NS][NS]) {
    double M = 0.;
    if (rx.third)
        for (int s = 0; s < NS; ++s) M += rx.eff[s] * c[s];
    double dk;
    const double k = forward_rate(rx, T, M, dk);
    double net = concentration_product(c, rx.lhs_count, rx.lhs_sp, rx.lhs_nu);
    double inv_Kc = 0.;
    if (rx.reversible) {
        double exponent = 0.;
        for (int j = 0; j < rx.nnz; ++j)
            exponent += rx.nu[j] * (gRT[rx.ids[j]] - log_c0);
        inv_Kc = exp(exponent);
        net -= inv_Kc * concentration_product(c, rx.rhs_count, rx.rhs_sp, rx.rhs_nu);
    }
    for (int j = 0; j < rx.nnz; ++j) {
        const int row = rx.ids[j];
        omega[row] += float(rx.nu[j] * k * net);
        if (rx.third)
            for (int s = 0; s < NS; ++s)
                J[row][s] += float(rx.nu[j] * dk * net * rx.eff[s]);
    }
    auto add_columns = [&](int count, const int* ids, const Stoich* nu, double rate) {
        for (int i = 0; i < count; ++i) {
            double dq = rate * concentration_product(c, count, ids, nu, i);
            for (int j = 0; j < rx.nnz; ++j)
                J[rx.ids[j]][ids[i]] += float(rx.nu[j] * dq);
        }
    };
    add_columns(rx.lhs_count, rx.lhs_sp, rx.lhs_nu, k);
    if (rx.reversible) add_columns(rx.rhs_count, rx.rhs_sp, rx.rhs_nu, -k * inv_Kc);
}

// Single chemical substep helper: advances U by min(dt_sub, t_rem) and returns remaining time.
// Enables 2-tier GPU execution:
//   Tier 1: ALL active cells run exactly 1 substep (0 warp divergence across >90% of hot cells!).
//   Tier 2: ONLY stiff reaction-front cells with t_rem > 1e-18 spill into d_stiff_idx and finish remaining substeps.
// The diagnostic specialization returns the instantaneous PaSR factor without
// changing the state or solving the implicit system. Cold chemistry is inactive.
// Normal calls return unconsumed time. A negative value means the implicit
// solve failed and must never be treated as an accepted source update.
// 正常调用推进一个化学子步，诊断模式只返回当前 PaSR 反应分数。
template<bool Diagnostic=false>
ODW_HD double advance_chem_single_substep(
    const MechParams& mp,
    double U[NVAR],
    double t_rem,
    bool is_neq,
    bool force_finish,
    double& Tv_hint,
    float pasr_tau_m = 0.0f,
    float pasr_kmin = 0.05f) {
    if constexpr (NR == 0) return Diagnostic ? 1.0 : 0.0;
    constexpr int keep[6] = {1, 3, 4, 5, 6, 7};
    constexpr double h_half[6] = {0.5, 0.0, 0.5, 1.0, 0.5, 1.0};
    constexpr double o_half[6] = {0.0, 0.5, 0.5, 0.5, 1.0, 1.0};

    float rho, p, Tf, Tvf;
    fast_thermo_chem_f32(mp, U, is_neq, rho, p, Tf, Tvf, static_cast<float>(Tv_hint));
    if constexpr (!Diagnostic) Tv_hint = Tvf;
    if ((ODW_USE_REDUCED_H2_SOLVER && Tf < 450.0f) || t_rem <= 1e-18) return Diagnostic ? 1.0 : 0.0;

    float c[NS];
    #pragma unroll 1
    for (int s = 0; s < NS; ++s)
        c[s] = fmaxf(static_cast<float>(U[s]), 0.0f) / static_cast<float>(mp.sp[s].W);

    float logT = fast_logf(Tf > 200.0f ? Tf : 200.0f);
    float log_c0 = fast_logf(static_cast<float>(P_ATM / RU) / Tf);

    float gRT[NS];
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) gRT[s] = species_g_over_RT_f32(mp.sp[s], Tf, logT);

    constexpr int active = ODW_USE_REDUCED_H2_SOLVER ? NS - 1 : NS;
    float J[NS][NS]{};
    float R6[6][6]{};
    float d[NS]{};

    // 逐反应累加净生成率和降维矩阵，正逆反应分别处理非平衡修正。
    #pragma unroll 1
    for (int r = 0; r < NR; ++r) {
        const auto& rx = mp.rx[r];
        if constexpr (ODW_USE_REDUCED_H2_SOLVER) {
            auto eval_arrh = [&](float T_eval) -> float {
                float tp = 1.0f;
                const float beta = static_cast<float>(rx.beta);
                if (beta == 1.0f)       tp = T_eval;
                else if (beta == -1.0f) tp = 1.0f / T_eval;
                else if (beta == -2.0f) tp = 1.0f / (T_eval * T_eval);
                else if (beta != 0.0f)  tp = fast_powf(T_eval, beta);
                return static_cast<float>(rx.A) * tp * fast_expf(-static_cast<float>(rx.Ta) / T_eval);
            };

            float kf_eq = eval_arrh(Tf);
            float kf_f = kf_eq;
            float phi_r = 1.0f;
            if (is_neq) {
                float phi_cvcv = 1.0f;
                if (rx.neq_type == 2 || rx.neq_type_r == 2) {
                    int msp = rx.cvcv_mol_sp;
                    float th = mp.sp[msp].n_modes > 0 ? static_cast<float>(mp.sp[msp].theta_v[0]) : 0.0f;
                    phi_cvcv = cvcv_efficiency_f32(Tf, Tvf, th, static_cast<float>(rx.cvcv_alpha),
                                                   static_cast<float>(rx.cvcv_U), static_cast<float>(rx.cvcv_Ed),
                                                   static_cast<float>(rx.Ta));
                }
                if (rx.neq_type == 1) {
                    float xi = static_cast<float>(rx.qct_xi);
                    float Teff = fast_powf(Tf * fast_powf(Tvf, xi), 1.0f / (1.0f + xi));
                    kf_f = eval_arrh(Teff);
                } else if (rx.neq_type == 2) {
                    kf_f = phi_cvcv * kf_eq;
                }
                if (rx.neq_type_r == 2) {
                    phi_r = phi_cvcv;
                }
            }

            // 由计量数和吉布斯自由能求平衡常数，再从平衡正向速率求逆向速率。
            float dG = 0.0f;
            int sum_nu = 0;
            for (int j = 0; j < rx.nnz; ++j) {
                dG += rx.nu[j] * gRT[rx.ids[j]];
                sum_nu += rx.nu[j];
            }
            float inv_Kc = fast_expf(dG - sum_nu * log_c0);
            float kf = kf_f;
            float kr = phi_r * kf_eq * inv_Kc;

            // 第三体浓度按各碰撞组分的效率加权。
            float m = 1.0f;
            if (rx.third) {
                m = 0.0f;
                #pragma unroll 1
                for (int s = 0; s < NS; ++s) m += static_cast<float>(rx.eff[s]) * c[s];
            }

            int f_ref; float f_fac;
            if (rx.lhs_count == 1) {
                f_ref = rx.lhs_sp[0];
                f_fac = (rx.lhs_nu[0] == 2) ? (kf * m * c[f_ref]) : (kf * m);
            } else {
                float c0 = c[rx.lhs_sp[0]], c1 = c[rx.lhs_sp[1]];
                if (c1 < c0) { f_ref = rx.lhs_sp[1]; f_fac = kf * m * c0; }
                else         { f_ref = rx.lhs_sp[0]; f_fac = kf * m * c1; }
            }

            int b_ref; float b_fac;
            if (rx.rhs_count == 1) {
                b_ref = rx.rhs_sp[0];
                b_fac = (rx.rhs_nu[0] == 2) ? (kr * m * c[b_ref]) : (kr * m);
            } else {
                float c0 = c[rx.rhs_sp[0]], c1 = c[rx.rhs_sp[1]];
                if (c1 < c0) { b_ref = rx.rhs_sp[1]; b_fac = kr * m * c0; }
                else         { b_ref = rx.rhs_sp[0]; b_fac = kr * m * c1; }
            }

            // 将 H₂、O₂ 的列投影到六个独立组分，N₂ 不参与净反应。
            float net = f_fac * c[f_ref] - b_fac * c[b_ref];
            auto add_proj_col = [&](int row, int sp_col, float val) {
                if (sp_col == 0)      { for (int q = 0; q < 6; ++q) R6[row][q] -= static_cast<float>(h_half[q]) * val; }
                else if (sp_col == 2) { for (int q = 0; q < 6; ++q) R6[row][q] -= static_cast<float>(o_half[q]) * val; }
                else {
                    int q = (sp_col == 1) ? 0 : (sp_col == 3 ? 1 : sp_col - 2);
                    R6[row][q] += val;
                }
            };

            for (int j = 0; j < rx.nnz; ++j) {
                int sp = rx.ids[j];
                float nu = static_cast<float>(rx.nu[j]);
                d[sp] += nu * net;
                int p_row = rx.red_ids[j];
                if (p_row >= 0) {
                    add_proj_col(p_row, f_ref, -nu * f_fac);
                    add_proj_col(p_row, b_ref,  nu * b_fac);
                }
            }
        } else {
            accumulate_reaction(rx, Tf, c, gRT, log_c0, d, J);
        }
    }

    // 以各组分生成和消耗时间中的最小值限制化学子步。
    float total_c = 0.0f;
    for (int s = 0; s < NS; ++s) total_c += c[s];
    float tm = 1e15f;
    #pragma unroll 1
    for (int s = 0; s < active; ++s) {
        float ds = d[s];
        float t_s = (ds < -1e-15f)
            ? -(c[s] + 1e-15f) / ds
            : (fmaxf(total_c - c[s], 1e-5f) / fmaxf(ds, 1e-15f));
        if (t_s < tm) tm = t_s;
    }
    double dt_sub = 0.25 * tm;
    if (dt_sub >= t_rem || force_finish) dt_sub = t_rem;

    // PaSR 缩短有效反应时间，返回的剩余时间仍按实际子步扣除。
    const float kappa_pasr = (pasr_tau_m > 0.0f) ? pasr_kappa_f32(tm, pasr_tau_m, pasr_kmin) : 1.0f;
    if constexpr (Diagnostic) return kappa_pasr;
    const float dt_eff = static_cast<float>(dt_sub) * kappa_pasr;
    double inc[active];
    if constexpr (ODW_USE_REDUCED_H2_SOLVER) {
        float b6[6];
        #pragma unroll 1
        for (int i = 0; i < 6; ++i) {
            b6[i] = dt_eff * d[keep[i]];
            for (int j = 0; j < 6; ++j) R6[i][j] = dt_eff * R6[i][j] + (i == j ? 1.0f : 0.0f);
        }
        if (!solve_lu_pivot_v4<6>(R6, b6)) return -1.0;

        // 由氢、氧原子数守恒反算 H₂ 和 O₂ 的摩尔浓度增量。
        inc[0] = -(0.5 * b6[0] + 0.5 * b6[2] + b6[3] + 0.5 * b6[4] + b6[5]);
        inc[1] = b6[0];
        inc[2] = -(0.5 * b6[1] + 0.5 * b6[2] + 0.5 * b6[3] + b6[4] + b6[5]);
        inc[3] = b6[1];
        inc[4] = b6[2];
        inc[5] = b6[3];
        inc[6] = b6[4];
        inc[7] = b6[5];
    } else {
        for (int i = 0; i < NS; ++i) {
            d[i] *= dt_eff;
            for (int j = 0; j < NS; ++j)
                J[i][j] = (i == j ? 1.f : 0.f) - dt_eff * J[i][j];
        }
        if (!solve_lu_pivot_v4<NS, float>(J, d)) return -1.0;
        for (int s = 0; s < NS; ++s) inc[s] = d[s];
    }

    // 若有组分将耗尽，所有增量按同一比例缩小，保留元素守恒关系。
    // Limit the projected increment as a whole. Clipping species separately
    // would create atoms if a forced final substep exhausted a reactant.
    float fraction = 1.0f;
    #pragma unroll 1
    for (int s = 0; s < active; ++s) {
        inc[s] *= mp.sp[s].W;
        if (U[s] < 0.0) U[s] = 0.0;
        if (inc[s] < -U[s]) {
            // Leave room for rounding in the two casts and FP32 division.
            const float available = static_cast<float>(U[s]);
            const float needed = fmaxf(FLT_MIN, static_cast<float>(-inc[s]));
            fraction = fminf(fraction, (1.0f - 4.0f * FLT_EPSILON) * available / needed);
        }
    }
    double d_rho_ev_cv = 0.0;
    #pragma unroll 1
    for (int s = 0; s < active; ++s) {
        const double d_rho_s = inc[s] * fraction;
        U[s] += d_rho_s;
        if (is_neq && mp.sp[s].n_modes > 0)
            d_rho_ev_cv += d_rho_s * species_ev_f32(mp.sp[s], Tvf);
    }
    if (is_neq) {
        U[IDX_RHOEV] += d_rho_ev_cv;
        if (U[IDX_RHOEV] < 0.0) U[IDX_RHOEV] = 0.0;
    }
    return t_rem - dt_sub;
}

} // namespace odw2d
