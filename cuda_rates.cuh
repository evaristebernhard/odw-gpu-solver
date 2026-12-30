#pragma once
#include "chem_step_v4.cuh"
#include "reliability.hpp"

namespace odw2d {
// The scratch array contains a single packed conservative state. No PaSR
// multiplier or reaction substep is applied to an instantaneous sample.
constexpr int rate_count = NS + NR;

__device__ inline void evaluate_rates(const MechParams& mp, double* scratch, bool neq,
                                      double hint, double* rates) {
    advance_chem_single_substep<true, true>(mp, scratch, 1., neq, false, hint, 0.f, 0.f, rates);
}

inline void rate_header(std::ostream& out) {
    for (const std::string name : SPECIES_NAMES)
        out << ',' << reliability::csv_header("omega_" + name + "_kmol_m3_s");
    for (int r = 0; r < NR; ++r) out << ",rop_" << r+1 << "_kmol_m3_s";
}
} // namespace odw2d
