#pragma once
#include "flux_hllc_3d_unstruct.cuh"

namespace odw3d {
// Area integrals for a boundary or a plane. Species flows use the same
// signed bulk mass flux as the surface and exclude molecular diffusion.
struct SurfaceIntegral {
    double area = 0, mass = 0, p = 0, pt = 0, mach = 0, temperature = 0;
    double species[NS]{}, species_flow[NS]{};
    double mean_speed = 0, variance = 0;
#ifdef __CUDACC__
    double wall_heat = 0;
#endif

    ODW_HD void add(const Primitive& q, double weight, double flux, double speed, double sound) {
        const double gamma = sound * sound * q.q[Rho] / q.q[P];
        const double ma = speed / sound;
        // The first sample has exactly zero variance. Initializing by
        // multiplying and then dividing by its weight can seed a false
        // O(sqrt(epsilon)) loss of uniformity in parallel reductions.
        if (!area) mean_speed = speed;
        area += weight;
        mass += flux * weight;
        p += q.q[P] * weight;
        pt += q.q[P] * pow(1. + 0.5 * (gamma - 1.) * ma * ma, gamma / (gamma - 1.)) * weight;
        mach += ma * weight;
        temperature += q.q[Temp] * weight;
        for (int k = 0; k < NS; ++k) {
            species[k] += q.q[Y0 + k] * weight;
            species_flow[k] += q.q[Y0 + k] * flux * weight;
        }
        const double delta = speed - mean_speed;
        mean_speed += delta * weight / area;
        variance += weight * delta * (speed - mean_speed);
    }
    double uniformity() const {
        return mean_speed ? 1. - sqrt(std::max(0., variance / area)) / (2. * mean_speed) : 1.;
    }
};
} // namespace odw3d
