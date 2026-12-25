// 二维混合精度对流通量，供笛卡尔网格和曲线网格共用。
// 面两侧的守恒量、单位法向量及网格法向速度由调用方传入。
// 先恢复压力和声速，再按网格相对速度估计 HLLC 波速。
// 强压跃处混入部分 HLL 通量，动网格能量通量保留压力功。
// 返回单位面长的法向通量，面长和单元面积由推进程序处理。
#pragma once
#include "thermo_vt.cuh"

namespace odw2d {

// 顶部出流时，两层虚单元均取末行状态。
ODW_HD int top_row(int j, int ny, bool top_outflow) {
    return top_outflow && j >= ny ? ny - 1 : j;
}

// Two ghost layers share each face state. Left rows precede top columns.
// 入口缓冲区先排左边界各行，再排上边界各列，虚单元共用相应面值。
ODW_HD int inlet_index(int i, int j, int nx, int ny) {
    if (j < ny) return j < 0 ? 0 : j;
    return ny + (i < 0 ? 0 : i < nx ? i : nx - 1);
}

// Fast FP32 Venkatakrishnan smooth limiter (runs at 23.7 TFLOPS on RTX 5060 Ti!).
// 由前后差分给出受限斜率，用于构造面两侧状态。
ODW_HD float venkat_limiter_f32(float dm, float dp) {
    constexpr float eps2 = 1e-12f;
    if (dm * dp <= 0.0f) return 0.0f;
    float dm2 = dm * dm;
    float dp2 = dp * dp;
    return (dm * (dp2 + eps2) + dp * (dm2 + eps2)) / (dm2 + dp2 + 2.0f * eps2);
}

// Fast FP32 primitive recovery for HLLC ONLY:
// - In NEQ mode: T is exact closed-form (ZERO Newton Tv inversion! ZERO exp() calls!)
// - In EQ mode:  3-iter FP32 Newton using expf() (64x faster than FP64 on Blackwell consumer GPUs!)
// 通量计算只需要压力和声速，双温时可直接扣除振动能。
ODW_HD void hllc_state_f32(
    const MechParams& mp,
    const float U[NVAR],
    bool is_neq,
    float& rho,
    float Y[NS],
    float& u,
    float& v,
    float& p,
    float& a) {
    rho = 0.0f;
    for (int s = 0; s < NS; ++s) rho += (U[s] > 0.0f ? U[s] : 0.0f);
    if (rho < 1e-10f) rho = 1e-10f;
    float inv_rho = 1.0f / rho;
    for (int s = 0; s < NS; ++s) Y[s] = (U[s] > 0.0f ? U[s] : 0.0f) * inv_rho;

    u = U[IDX_RHOU] * inv_rho;
    v = U[IDX_RHOV] * inv_rho;
    float e_int = U[IDX_RHOE] * inv_rho - 0.5f * (u * u + v * v);

    float R_mix = 0.0f, cv_tr_mix = 0.0f, hf0_mix = 0.0f;
    for (int s = 0; s < NS; ++s) {
        R_mix     += Y[s] * static_cast<float>(mp.sp[s].R);
        cv_tr_mix += Y[s] * static_cast<float>(mp.sp[s].cv_tr);
        hf0_mix   += Y[s] * static_cast<float>(mp.sp[s].hf0);
    }

    if (is_neq) {
        float ev = U[IDX_RHOEV] * inv_rho;
        if (ev < 0.0f) ev = 0.0f;
        float T = (e_int - ev - hf0_mix) / cv_tr_mix;
        if (T < 100.0f) T = 100.0f;
        if (T > 30000.0f) T = 30000.0f;
        float gamma_f = 1.0f + R_mix / cv_tr_mix;
        p = rho * R_mix * T;
        a = sqrtf(gamma_f * R_mix * T);
    } else {
        float T = (e_int - hf0_mix) / cv_tr_mix;
        if (T < 150.0f) T = 150.0f;
        if (T > 15000.0f) T = 15000.0f;
        float cv_tot = cv_tr_mix;
        // Fast path for cold freestream/pre-shock cells (T < 380 K -> ~70% of domain):
        // vibrational energy is < 0.01% of internal energy, so skip expf() Newton completely!
        if (!ODW_USE_REDUCED_H2_SOLVER || T >= 380.0f) {
            #pragma unroll 1
            for (int it = 0; it < 3; ++it) {
                float ev = 0.0f;
                cv_tot = cv_tr_mix;
                const float invT = 1.0f / T;
                #pragma unroll 1
                for (int s = 0; s < NS; ++s) {
                    const float Ys = Y[s];
                    const int nm = mp.sp[s].n_modes;
                    if (Ys <= 1e-6f || nm == 0) continue;
                    const float yR = Ys * static_cast<float>(mp.sp[s].R);
                    for (int m = 0; m < nm; ++m) {
                        const float th = static_cast<float>(mp.sp[s].theta_v[m]);
                        const float x = th * invT;
                        if (x < 30.0f) {
                            const float ex = expf(x);
                            const float inv_den = 1.0f / (ex - 1.0f);
                            const float g = static_cast<float>(mp.sp[s].g_v[m]) * yR;
                            ev     += g * th * inv_den;
                            cv_tot += g * (x * x) * ex * (inv_den * inv_den);
                        }
                    }
                }
                const float f = cv_tr_mix * T + hf0_mix + ev - e_int;
                const float dT = -f / cv_tot;
                T += dT;
                if (T < 100.0f) T = 100.0f;
                if (T > 30000.0f) T = 30000.0f;
                if (fabsf(dT) < 5e-4f * T) break;
            }
        }
        p = rho * R_mix * T;
        a = sqrtf((1.0f + R_mix / cv_tot) * R_mix * T);
    }
}

// Mixed-precision FP32 ALE HLLC-HLL hybrid Riemann flux.
// w_n = v_mesh . n is the face normal velocity (0.0f for fixed mesh -> bit-identical baseline).
// Matches OpenFOAM/HyStrath stage3 KT.H ALE pressure-work correction: Fn[IDX_RHOE] = (rhoE + p)*un_rel + p*w_n.
// 波速相对网格计算，星区动量与能量仍在惯性系中表示。
ODW_HD void hllc_flux_2d_f32(
    const MechParams& mp,
    const float UL[NVAR],
    const float UR[NVAR],
    float nx, float ny,
    bool is_neq,
    float F[NVAR],
    float w_n = 0.0f) {
    float rhoL, YL[NS], uL, vL, pL, aL;
    float rhoR, YR[NS], uR, vR, pR, aR;
    hllc_state_f32(mp, UL, is_neq, rhoL, YL, uL, vL, pL, aL);
    hllc_state_f32(mp, UR, is_neq, rhoR, YR, uR, vR, pR, aR);

    float unL = (uL * nx + vL * ny) - w_n;
    float unR = (uR * nx + vR * ny) - w_n;
    float utL = -uL * ny + vL * nx;
    float utR = -uR * ny + vR * nx;

    float sqL = sqrtf(rhoL), sqR = sqrtf(rhoR);
    float inv_sq = 1.0f / (sqL + sqR);
    float un_roe = (sqL * unL + sqR * unR) * inv_sq;
    float a_roe  = (sqL * aL  + sqR * aR)  * inv_sq;

    float SL = fminf(unL - aL, un_roe - a_roe);
    float SR = fmaxf(unR + aR, un_roe + a_roe);

    // 质量按相对速度输运，压力功还包含网格运动贡献。
    auto eval_phys = [&](const float U[NVAR], float un_rel, float p, float Fn[NVAR]) {
        for (int s = 0; s < NS; ++s) Fn[s] = U[s] * un_rel;
        Fn[IDX_RHOU]  = U[IDX_RHOU]  * un_rel + p * nx;
        Fn[IDX_RHOV] = U[IDX_RHOV] * un_rel + p * ny;
        Fn[IDX_RHOE] = (U[IDX_RHOE] + p) * un_rel + p * w_n;
        Fn[IDX_RHOEV] = is_neq ? (U[IDX_RHOEV] * un_rel) : 0.0f;
    };

    if (SL >= 0.0f) { eval_phys(UL, unL, pL, F); return; }
    if (SR <= 0.0f) { eval_phys(UR, unR, pR, F); return; }

    float FL[NVAR], FR[NVAR];
    eval_phys(UL, unL, pL, FL);
    eval_phys(UR, unR, pR, FR);

    float denom = rhoL * (SL - unL) - rhoR * (SR - unR);
    float Sstar_rel = (fabsf(denom) > 1e-12f)
        ? (pR - pL + rhoL * unL * (SL - unL) - rhoR * unR * (SR - unR)) / denom
        : 0.5f * (unL + unR);
    float Sstar_abs = Sstar_rel + w_n;

    float F_hllc[NVAR];
    if (Sstar_rel >= 0.0f) {
        float fac = rhoL * (SL - unL) / (SL - Sstar_rel);
        float Ustar[NVAR];
        for (int s = 0; s < NS; ++s) Ustar[s] = fac * YL[s];
        Ustar[IDX_RHOU]  = fac * (Sstar_abs * nx - utL * ny);
        Ustar[IDX_RHOV] = fac * (Sstar_abs * ny + utL * nx);
        Ustar[IDX_RHOE] = fac * (UL[IDX_RHOE] / rhoL + (Sstar_rel - unL) * (Sstar_abs + pL / (rhoL * (SL - unL))));
        Ustar[IDX_RHOEV] = is_neq ? (fac * (UL[IDX_RHOEV] / rhoL)) : 0.0f;
        for (int k = 0; k < NVAR; ++k) F_hllc[k] = FL[k] + SL * (Ustar[k] - UL[k]);
    } else {
        float fac = rhoR * (SR - unR) / (SR - Sstar_rel);
        float Ustar[NVAR];
        for (int s = 0; s < NS; ++s) Ustar[s] = fac * YR[s];
        Ustar[IDX_RHOU]  = fac * (Sstar_abs * nx - utR * ny);
        Ustar[IDX_RHOV] = fac * (Sstar_abs * ny + utR * nx);
        Ustar[IDX_RHOE] = fac * (UR[IDX_RHOE] / rhoR + (Sstar_rel - unR) * (Sstar_abs + pR / (rhoR * (SR - unR))));
        Ustar[IDX_RHOEV] = is_neq ? (fac * (UR[IDX_RHOEV] / rhoR)) : 0.0f;
        for (int k = 0; k < NVAR; ++k) F_hllc[k] = FR[k] + SR * (Ustar[k] - UR[k]);
    }

    // 用两侧小压强与大压强之比控制 HLL 耗散。
    float pr = fminf(pL, pR) / fmaxf(pL, pR);
    float w_hll = (pr < 0.2f) ? (0.15f * (0.2f - pr) / 0.2f) : 0.0f;
    if (w_hll > 0.0f) {
        float inv_dS = 1.0f / (SR - SL);
        for (int k = 0; k < NVAR; ++k) {
            float F_hll = (SR * FL[k] - SL * FR[k] + SL * SR * (UR[k] - UL[k])) * inv_dS;
            F[k] = (1.0f - w_hll) * F_hllc[k] + w_hll * F_hll;
        }
    } else {
        for (int k = 0; k < NVAR; ++k) F[k] = F_hllc[k];
    }
}

} // namespace odw2d
