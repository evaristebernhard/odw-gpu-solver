// Interior-face Fick transport for the unstructured CUDA Heun integrator.
// Included after the shared 3D device state and gradient kernels.
#pragma once

namespace odw3d::gpu {

// mu/(Pr Le_s) + mu_t/Sc_t is rho D_s. Both adjacent control volumes
// use exactly the same face coefficients, including for the CFL estimate.
struct Diffusivity {
    double molecular, turbulent;
    __device__ Diffusivity(const Step& d, int i, int j) {
        molecular = (.5/.72) * (double(d.tr[i].mu) + d.tr[j].mu);
        turbulent = d.sst ? .5 * (double(d.tr[i].mut) + d.tr[j].mut) / d.schmidt_t : 0.;
    }
    __device__ double at(double le) const { return molecular/le + turbulent; }
};

__device__ inline bool fick_neighbours(const Step& d, int i, int j) {
    // Receptors provide an exterior state to their active neighbours.
    // Physical boundary faces carry no imposed diffusive species flux.
    return j >= 0 && (!d.iblank || (d.iblank[i] != Hole && d.iblank[j] != Hole));
}

__device__ __forceinline__ double fick_limit(const Step& d, int i) {
    const auto& g = d.g;
    double conductance = 0;
    for (int k = g.off[i]; k < g.off[i+1]; ++k) {
        int f = g.idx[k], j = g.sign[k] > 0 ? g.neighbour[f] : g.owner[f];
        if (!fick_neighbours(d, i, j)) continue;
        conductance += d.fick[f].w * Diffusivity(d, i, j).at(min_species_lewis(d.lewis));
    }
    return conductance > 0 ? .5 * g.volume[i] * d.at(Rho, i) / conductance : 1.e300;
}

// A separate graph node lets both sides read the completed SST properties.
// Apply an explicit diffusion bound as well as the ordinary acoustic CFL.
// The factor of two allows for the mixture correction in the species flux.
__global__ void fick_dt_3d_kernel(const Control* ctl) {
    const Step& d = ctl->current();
    if (ctl->p.done || blockIdx.x*blockDim.x >= d.n) return;
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    double dt = 1.e300;
    if (i < d.n && d.active(i)) dt = fick_limit(d, i);
    dt = block_min(dt);
    if (!threadIdx.x) d.min_dt[blockIdx.x] = fmin(dt, d.min_dt[blockIdx.x]);
}

// Limit outgoing transfers using the donor's stage inventory split between
// all incident faces. One common factor preserves the mixture correction,
// enthalpy and vibrational energy. Advection still has the RK retry guard.
__device__ inline double donor_limit(const Step& d, const State* src, double dt,
                                     int i, int j, int component, double rate) {
    if (rate == 0) return 1.;
    int p = rate > 0 ? i : j;
    int faces = d.g.off[p+1] - d.g.off[p];
    double inventory = d.g.volume[p] * src[p].u[component];
    return fmin(1., fmax(0., inventory) / (faces * dt * fabs(rate)));
}

// Positive rates leave the owner. The gradient correction recovers the
// normal derivative for a linear field even on a skew cell-centre line.
// Each interior face updates the existing area-integrated flux exactly once.
__global__ void fick_flux_3d_kernel(const Control* ctl, bool stage) {
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    const Step& d = ctl->current();
    if (ctl->p.done || f >= d.nf) return;
    int i = d.g.owner[f], j = d.g.neighbour[f];
    if (!fick_neighbours(d, i, j) || (!d.active(i) && !d.active(j))) return;
    const auto metric = d.fick[f];
    const F3 skew = xyz(metric);
    const Diffusivity coeff(d, i, j);
    const State* src = stage ? d.stage.u : d.base.u;
    double flux[FLUX_SIZE]{}, net = 0., weight = 0.;
#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        double a = d.at(Y0+s, i), b = d.at(Y0+s, j);
        if (!(a + b > 0)) continue;
        F3 grad = (xyz(d.slope(Y0+s, i)) + xyz(d.slope(Y0+s, j))) * .5f;
        double jump = (b - a) - dot(grad, skew);
        flux[s] = -metric.w * coeff.at(species_lewis(s, d.lewis)) * jump;
        net += flux[s];
        weight += a + b;
    }
    if (!(weight > 0)) return;
    // Normalize face fractions in FP64. The stored FP32 fractions need
    // not sum to one exactly after the thermodynamic inversion.
    double correction = net / weight;
    double T = .5 * (double(d.at(Temp, i)) + d.at(Temp, j));
    double Tv = d.neq ? .5 * (double(d.at(VibT, i)) + d.at(VibT, j)) : T;
    double scale = 1.;
#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        double rate = flux[s] -= correction * (double(d.at(Y0+s, i)) + d.at(Y0+s, j));
        if (rate == 0) continue;
        scale = fmin(scale, donor_limit(d, src, ctl->dt, i, j, s, rate));
        const auto& sp = mech.sp[s];
        double ev = species_ev(sp, Tv);
        flux[IDX3_RHOE] += ((sp.cv_tr + sp.R)*T + sp.hf0 + ev) * rate;
        if (d.neq) flux[IDX3_RHOEV] += ev * rate;
    }
    if (d.neq)
        scale = fmin(scale, donor_limit(d, src, ctl->dt, i, j, IDX3_RHOEV, flux[IDX3_RHOEV]));
    if (!scale) return;
#pragma unroll
    for (int k = 0; k < FLUX_SIZE; k += 4) {
        auto& q = d.flux[(k/4)*d.nf + f];
        q = {float(q.x + scale*flux[k]), float(q.y + scale*flux[k+1]),
             float(q.z + scale*flux[k+2]), float(q.w + scale*flux[k+3])};
    }
}
} // namespace odw3d::gpu
