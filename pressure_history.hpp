#pragma once
#include "odw2d_common.hpp"

namespace odw2d {
// The 2D fields use a cell-count stride and the 3D records are contiguous.
// Recover pressure without solving for Tv. In 2T, only its stored energy is
// needed. Fusing this with the state check avoids a second per-step sweep.
template<int Dimension>
ODW_HD bool record_pressure(const MechParams& mp, bool neq, const double* u, size_t stride,
                            double* peak) {
    static_assert(Dimension == 2 || Dimension == 3);
    double rho = 0., hf = 0., cv = 0., R = 0.;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const double value = u[s * stride];
        if (!ODW_ISFINITE(value)) return false;
        if (value <= 0.) continue;
        rho += value;
        hf += value * mp.sp[s].hf0;
        cv += value * mp.sp[s].cv_tr;
        R += value * mp.sp[s].R;
    }
    if (!(rho > 0.)) return false;
    double m2 = 0.;
    for (int d = 0; d < Dimension; ++d) {
        const double m = u[(NS+d)*stride];
        m2 += m*m;
    }
    const double ev = u[(NS+Dimension+1)*stride];
    const double e = u[(NS+Dimension)*stride] - hf - (neq ? fmax(0., ev) : 0.) - .5*m2/rho;
    if (!ODW_ISFINITE(ev) || !ODW_ISFINITE(e) || !(e > 0.)) return false;
    if (!peak) return true;
    double T;
    if (neq) {
        T = fmin(30000., fmax(100., e/cv));
    } else {
        double y[NS];
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) y[s] = fmax(u[s*stride],0.)/rho;
        T = equilibrium(mp, y, cv/rho, e/rho, 1000.).temperature;
    }
    const double pressure = R*T;
    if (!(pressure > 0. && ODW_ISFINITE(pressure) && ODW_ISFINITE(*peak))) return false;
    *peak = fmax(*peak, pressure);
    return true;
}
} // namespace odw2d
