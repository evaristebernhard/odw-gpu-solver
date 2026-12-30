// 二维和三维 CUDA 扩散共用 Lewis 数，面通量分别在各自的网格上计算。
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
ODW_HD double min_species_lewis(double le_override) {
    return le_override > 0.0 ? le_override : (ODW_USE_REDUCED_H2_SOLVER ? 0.18 : 1.0);
}
ODW_HD double max_species_diffusivity(double rho, double T, double le_override) {
    double le_min = min_species_lewis(le_override);
    double rho_safe = (rho > 1e-12) ? rho : 1e-12;
    return sutherland_mu(T) / (rho_safe * 0.72 * le_min);
}

// Both temperatures must follow the current energy, even after a transport
// step when the temperature cached by the chemistry solver is stale.
ODW_HD void fast_cell_Y_T(
    const MechParams& mp, const double U[NVAR], double Tv_in, bool is_neq,
    double Y[NS], double& T_out, double& Tv_out) {
    double rho, u, v, p, a;
    T_out = Tv_out = Tv_in;
    conserved_to_primitive(mp, U, is_neq, rho, Y, u, v, p, T_out, Tv_out, a);
}

// The untiled transport paths only need the translational temperature,
// mixture gas constant and heat capacity, so avoid a separate Tv inversion.
ODW_HD void transport_properties(const MechParams& mp, const double* U, std::size_t n, std::size_t id,
                                 bool neq, double rho, double u, double v, double hint,
                                 double& T, double& R, double& cv) {
    double y[NS], hf = 0.;
    R = cv = 0.;
    const double inv = 1. / fmax(rho, 1e-30);
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        y[s] = fmax(U[s*n + id], 0.) * inv;
        cv += y[s] * mp.sp[s].cv_tr;
        R += y[s] * mp.sp[s].R;
        hf += y[s] * mp.sp[s].hf0;
    }
    cv = fmax(cv, 1e-12);
    const double e = U[IDX_RHOE*n + id] * inv - .5 * (u*u + v*v) - hf;
    if (neq) {
        const double ev = fmax(0., U[IDX_RHOEV*n + id] * inv);
        T = fmin(30000., fmax(100., (e - ev) / cv));
    } else {
        const auto eq = equilibrium(mp, y, cv, e, hint);
        T = eq.temperature;
        cv = eq.cv;
    }
}

} // namespace odw2d
