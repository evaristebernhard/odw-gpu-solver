#pragma once
#include "chem_step_v4.cuh"

namespace odw2d {
// The reduced EQ mechanism can skip cold cells. Other mechanisms and NEQ
// visit every active cell, so a dense grid needs no first-tier index list.
ODW_HD bool compact_cuda_sources(bool neq, bool masked = false) {
    return masked || (!neq && ODW_USE_REDUCED_H2_SOLVER);
}

// Only threads with a cell to enqueue call this helper. Any participating
// subset, including a partial last warp, reserves contiguous entries.
__device__ __forceinline__ int cuda_list_slot(int* count) {
    const unsigned mask = __activemask();
    const int lane = threadIdx.x & 31, leader = __ffs(mask) - 1;
    int start = 0;
    if (lane == leader) start = atomicAdd(count, __popc(mask));
    start = __shfl_sync(mask, start, leader);
    return start + __popc(mask & ((1u << lane) - 1u));
}

// A temperature test can cull cold equilibrium chemistry. In NEQ the
// *current* vibrational energy can differ from equilibrium after transport,
// even if the prescribed inlet had Tv=T. The V-T routine checks both
// temperatures itself. Never cull that work on the inlet settings.
template<bool ThreeD>
__device__ __forceinline__ bool needs_cuda_source(const MechParams& mp, bool neq,
                                                 const double* u, size_t stride) {
    if (!compact_cuda_sources(neq)) return true;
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
