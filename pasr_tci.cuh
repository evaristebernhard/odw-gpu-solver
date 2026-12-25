// 部分搅拌反应器（PaSR）模型，用混合时间修正化学反应速率。
// 二维由 SST 的 k、ω 或代数模型的涡黏度和应变率估算混合时间。
// 三维的混合时间在 turb_sst_3d_unstruct.cuh 中另行计算。
// 化学子步提供反应时间，两种时间均以秒计。
// 输出无量纲反应分数 κ，供化学积分和快照诊断使用。
#pragma once
#include "odw2d_common.hpp"
#include <cmath>

namespace odw2d {

// ============================================================================
// PaSR (Partially Stirred Reactor) Turbulence-Chemistry Interaction (TCI)
// Shared host/device header for both GPU (CUDA sm_120) and Standalone CPU (OpenMP).
//
// Physics (Chomiak / Golovitchev / OpenFOAM PaSR):
//   omega_dot_eff = kappa * omega_dot_laminar
//   kappa = clamp(tau_c / (tau_c + tau_m), kappa_min, 1.0)
//   tau_m = C_mix * sqrt(tau_K * tau_t)
//     - kOmegaSST (--turb 2): eps = beta* k omega, tau_t = 1/(beta* omega), tau_K = sqrt(nu_l / eps)
//     - Algebraic (--turb 1): eps = nu_t * S^2,   tau_t = 1/S,             tau_K = sqrt(nu_l / eps)
//     - Laminar   (--turb 0 or --pasr 0): tau_m = 0 => kappa = 1.0 (exact laminar limit)
// ============================================================================
// C_mix 调节混合时间，kappa_min 限制反应分数的下界。
struct PaSRConfig {
    bool  enabled   = false; // --pasr 1
    float C_mix     = 0.1f;  // --pasr_cmix (standard OpenFOAM/H2 supersonic PaSR constant)
    float kappa_min = 0.05f; // --pasr_kmin (floor to avoid unphysical numerical flameout)
};

// SST 用 k 和 ω 估算耗散率，再取小尺度与大尺度时间的几何平均。
ODW_HD float pasr_tau_mix_sst_f32(float k, float omega, float nu_lam, float C_mix) {
    if (C_mix <= 0.0f || k <= 1e-11f || omega <= 1e-6f || nu_lam <= 0.0f) return 0.0f;
    constexpr float beta_star = 0.09f;
    const float eps   = fmaxf(beta_star * k * omega, 1e-12f);
    const float tau_t = 1.0f / fmaxf(beta_star * omega, 1e-6f);
    const float tau_K = sqrtf(nu_lam / eps);
    const float tau_m = C_mix * sqrtf(fmaxf(tau_K * tau_t, 0.0f));
    return ODW_ISFINITE(tau_m) ? fminf(tau_m, 1e-2f) : 0.0f;
}

// 代数模型用局部应变率和运动涡黏度估算耗散率。
ODW_HD float pasr_tau_mix_alg_f32(float rho, float mu_lam, float mu_t, float S_mag, float C_mix) {
    if (C_mix <= 0.0f || rho <= 1e-10f || mu_lam <= 0.0f || mu_t <= 1e-12f || S_mag <= 1e-6f) return 0.0f;
    const float inv_rho = 1.0f / rho;
    const float nu_lam  = mu_lam * inv_rho;
    const float nu_t    = mu_t * inv_rho;
    const float eps     = fmaxf(nu_t * S_mag * S_mag, 1e-12f);
    const float tau_t   = 1.0f / S_mag;
    const float tau_K   = sqrtf(nu_lam / eps);
    const float tau_m   = C_mix * sqrtf(fmaxf(tau_K * tau_t, 0.0f));
    return ODW_ISFINITE(tau_m) ? fminf(tau_m, 1e-2f) : 0.0f;
}

// 混合时间为零或无效时返回 1，保留原化学速率。
ODW_HD float pasr_kappa_f32(float tau_c, float tau_m, float kappa_min) {
    if (tau_m <= 0.0f || !ODW_ISFINITE(tau_m)) return 1.0f;
    const float tc = fminf(fmaxf(tau_c, 1e-11f), 1e-2f);
    const float k  = tc / (tc + tau_m);
    if (!ODW_ISFINITE(k)) return 1.0f;
    return fmaxf(fminf(kappa_min, 1.0f), fminf(1.0f, k));
}

} // namespace odw2d
