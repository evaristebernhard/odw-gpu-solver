#pragma once
#include "chem_step_v4.cuh"
#include "reliability.hpp"

namespace odw2d {
// The scratch array contains a single packed conservative state. No PaSR
// multiplier or reaction substep is applied to an instantaneous sample.
constexpr int heat_index = NS + NR;
constexpr int rate_count = heat_index + 1 + NR;

__device__ inline void evaluate_rates(const MechParams& mp, double* scratch, bool neq,
                                      double hint, double T, double Tv, double* rates) {
    advance_chem_single_substep<true, true>(mp, scratch, 1., neq, false, hint, 0.f, 0.f, rates);

    // Use the accepted T and Tv and the same caloric model as the energy
    // flux. Molecular weights turn J/kg into J/kmol. This diagnostic is
    // never added to total energy, which already carries formation energy.
    double h[NS];
    #pragma unroll 1
    for (int k = 0; k < NS; ++k) {
        const auto& sp = mp.sp[k];
        h[k] = sp.W * ((sp.cv_tr + sp.R) * T + sp.hf0 + species_ev(sp, neq ? Tv : T));
    }
    double heat = 0.;
    #pragma unroll 1
    for (int r = 0; r < NR; ++r) {
        const auto& rx = mp.rx[r];
        double delta = 0.;
        for (int j = 0; j < rx.nnz; ++j) delta += rx.nu[j] * h[rx.ids[j]];
        const double q = rates[NS+r] == 0. ? 0. : -rates[NS+r] * delta;
        rates[heat_index+1+r] = q;
        heat += q;
    }
    rates[heat_index] = heat;
}

inline void rate_header(std::ostream& out) {
    for (const std::string name : SPECIES_NAMES)
        out << ',' << reliability::csv_header("omega_" + name + "_kmol_m3_s");
    for (int r = 0; r < NR; ++r) out << ",rop_" << r+1 << "_kmol_m3_s";
    out << ",heat_release_W_m3";
    for (int r = 0; r < NR; ++r) out << ",heat_release_" << r+1 << "_W_m3";
}
} // namespace odw2d
