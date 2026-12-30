#pragma once
#include "chem_step_v4.cuh"

namespace odw2d {
// A temperature test can cull cold equilibrium chemistry. In NEQ the
// *current* vibrational energy can differ from equilibrium after transport,
// even if the prescribed inlet had Tv=T. The V-T routine checks both
// temperatures itself. Never cull that work on the inlet settings.
template<bool ThreeD>
__device__ __forceinline__ bool needs_cuda_source(const MechParams& mp, bool neq,
                                                 const double* u, size_t stride) {
    if (neq || !ODW_USE_REDUCED_H2_SOLVER) return true;
    double rho = 0, cutoff = 0;
    // A conservative lower bound on the energy at the 450 K reaction
    // threshold: omit the positive vibrational contribution and leave slack
    // for the mixed precision thermodynamic conversion.
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        const double rs = fmax(u[s*stride], 0.);
        rho += rs;
        cutoff += rs * (mp.sp[s].hf0 + 380. * mp.sp[s].cv_tr);
    }
    const double x = u[IDX_RHOU*stride], y = u[IDX_RHOV*stride];
    double momentum2 = x*x + y*y;
    if constexpr (ThreeD) {
        const double z = u[IDX3_RHOW*stride];
        momentum2 += z*z;
    }
    constexpr int energy = ThreeD ? IDX3_RHOE : IDX_RHOE;
    return u[energy*stride] - 0.5 * momentum2 / fmax(rho, 1.e-12) >= cutoff;
}
} // namespace odw2d
