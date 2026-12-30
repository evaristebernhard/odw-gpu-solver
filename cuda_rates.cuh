#pragma once
#include "chem_step_v4.cuh"
#include "reliability.hpp"

namespace odw2d {
// The scratch array contains a single packed conservative state. No PaSR
// multiplier or reaction substep is applied to an instantaneous sample.
constexpr int heat_index = NS + NR;
constexpr int pair_index = heat_index + 1 + NR;

constexpr int rate_columns(bool enabled, bool pairs) {
    return enabled ? pair_index + (pairs ? 2 * NR : 0) : 0;
}

// Host preflight, allocation, CUDA writes and CSV serialization share a
// row width. No space for directional rates is reserved unless requested.
struct RateRow {
    double *values, *pairs;
    __device__ RateRow(double* data, size_t i, int width)
        : values(data + i * width), pairs(width > pair_index ? values + pair_index : nullptr) {}
};

__device__ inline void evaluate_rates(const MechParams& mp, double* scratch, bool neq,
                                      double hint, double T, double Tv, RateRow row) {
    double* rates = row.values;
    advance_chem_single_substep<true, true>(mp, scratch, 1., neq, false, hint, 0.f, 0.f, rates, row.pairs);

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

inline void rate_header(std::ostream& out, int width) {
    for (const std::string name : SPECIES_NAMES)
        out << ',' << reliability::csv_header("omega_" + name + "_kmol_m3_s");
    for (int r = 0; r < NR; ++r) out << ",rop_" << r+1 << "_kmol_m3_s";
    out << ",heat_release_W_m3";
    for (int r = 0; r < NR; ++r) out << ",heat_release_" << r+1 << "_W_m3";
    if (width > pair_index)
        for (int r = 0; r < NR; ++r)
            out << ",rop_fwd_" << r+1 << "_kmol_m3_s,rop_rev_" << r+1 << "_kmol_m3_s";
}
} // namespace odw2d
