// 二维笛卡尔网格上的多组分 Fick 扩散。
// 输入相邻单元的质量分数、T、Tv、网格间距和 Lewis 数。
// 用 Sutherland 黏度及各组分 Lewis 数确定扩散强度。
// 按面平均质量分数修正扩散通量，使各组分净质量通量之和为零。
// 向中心单元累加组分、总焓及双温模式下的振动能通量。
#pragma once
#include "mech_data.cuh"
#include "thermo_vt.cuh"
#include <cmath>

namespace odw2d {

ODW_HD double sutherland_mu(double T) {
    double Tc = (T > 200.0) ? ((T < 8000.0) ? T : 8000.0) : 200.0;
    return 1.458e-6 * Tc * std::sqrt(Tc) / (Tc + 110.4);
}

// 正值指定统一 Lewis 数，否则按机理中的组分顺序查表。
ODW_HD double species_lewis(int s, double le_override) {
    if (le_override > 0.0) return le_override;
    if constexpr (!ODW_USE_REDUCED_H2_SOLVER) return 1.0;
    constexpr double le_h2air[] = {0.30, 0.18, 1.11, 0.70, 0.73, 0.83, 1.10, 1.12, 1.00};
    return le_h2air[s];
}

// 最小 Lewis 数对应最大扩散系数，用于限制显式步长。
ODW_HD double max_species_diffusivity(double rho, double T, double le_override) {
    double le_min = (le_override > 0.0) ? le_override : (ODW_USE_REDUCED_H2_SOLVER ? 0.18 : 1.0);
    double rho_safe = (rho > 1e-12) ? rho : 1e-12;
    return sutherland_mu(T) / (rho_safe * 0.72 * le_min);
}

// Compute inward Fick diffusive flux from neighbor N into center C (symmetric for all 4 faces, zero scratch arrays)
// 以从邻居 N 流入中心 C 为正，调用方负责累加四个面并乘时间和几何因子。
ODW_HD void add_fick_inward_flux(
    const MechParams& mp, bool is_neq, double le_override, double inv_dx,
    const double YC[NS], double TC, double TvC,
    const double YN[NS], double TN, double TvN,
    double dU[NS], double& dE, double& dev) {
    double Tf  = 0.5 * (TC + TN);
    double Tvf = is_neq ? 0.5 * (TvC + TvN) : Tf;
    double mu_f = sutherland_mu(Tf);
    double coef = mu_f * inv_dx / 0.72;

    // 先求未修正的总质量通量，再按面上组分占比分摊校正量。
    double sum_F = 0.0;
    for (int s = 0; s < NS; ++s) {
        sum_F += (coef / species_lewis(s, le_override)) * (YN[s] - YC[s]);
    }
    for (int s = 0; s < NS; ++s) {
        double Fs = (coef / species_lewis(s, le_override)) * (YN[s] - YC[s]) - 0.5 * (YC[s] + YN[s]) * sum_F;
        dU[s] += Fs;
        double evs = (mp.sp[s].n_modes > 0) ? species_ev(mp.sp[s], Tvf) : 0.0;
        double hs  = (mp.sp[s].cv_tr + mp.sp[s].R) * Tf + mp.sp[s].hf0 + evs;
        dE += hs * Fs;
        if (is_neq) dev += evs * Fs;
    }
}

// 从守恒量恢复扩散所需的 Y 和 T，双温模式沿用传入的 Tv。
ODW_HD void fast_cell_Y_T(
    const MechParams& mp, const double U[NVAR], double Tv_in, bool is_neq,
    double Y[NS], double& T_out, double& Tv_out) {
    double rho = 0.0;
    for (int s = 0; s < NS; ++s) rho += (U[s] > 0.0 ? U[s] : 0.0);
    double inv_rho = 1.0 / (rho > 1e-30 ? rho : 1e-30);
    double cv_tr = 0.0, hf0 = 0.0;
    for (int s = 0; s < NS; ++s) {
        double ys = (U[s] > 0.0 ? U[s] : 0.0) * inv_rho;
        Y[s] = ys;
        cv_tr += ys * mp.sp[s].cv_tr;
        hf0   += ys * mp.sp[s].hf0;
    }
    double u = U[IDX_RHOU] * inv_rho, v = U[IDX_RHOV] * inv_rho;
    double e_int = U[IDX_RHOE] * inv_rho - 0.5 * (u * u + v * v);
    double ev = is_neq ? (U[IDX_RHOEV] * inv_rho) : mixture_ev(mp, Y, Tv_in);
    double T = (e_int - hf0 - ev) / (cv_tr > 1e-12 ? cv_tr : 1e-12);
    if (T < 150.0) T = 150.0;
    if (T > 12000.0) T = 12000.0;
    T_out = T;
    Tv_out = is_neq ? Tv_in : T;
}

} // namespace odw2d
