#pragma once
// Included after the host or CUDA Step definition in solver_3d_unstruct.hpp.
#include "restart_io.hpp"
#include "pressure_history.hpp"
#include "run_history.hpp"
#include "point_probe.hpp"
#ifdef __CUDACC__
#include "cuda_chem_preview.cuh"
#include "cuda_heat.cuh"
#endif
namespace odw3d {
#ifdef __CUDACC__
struct ChemPreview3D {
    const State* states;
    const double* tv;
    const int* mask;
    bool neq;
    __device__ bool active(int i) const { return !mask || mask[i] == Active; }
    __device__ reliability::chem_preview::Estimate estimate(int i) const {
        double packed[NVAR];
        pack_chem(states[i].u, packed);
        return reliability::chem_preview::inspect(gpu::mech, packed, neq, tv[i]);
    }
};
#endif
struct Points3D {
    const State *bg, *fg;
    const double *bg_tv, *fg_tv;
    const MechParams* mp;
    bool neq;
#ifdef __CUDACC__
    __device__ void rates(reliability::PointIndex index, double T, double Tv, odw2d::RateRow out) const {
        double packed[NVAR];
        pack_chem((index.foreground ? fg : bg)[index.cell].u, packed);
        const double hint = (index.foreground ? fg_tv : bg_tv)[index.cell];
        odw2d::evaluate_rates(gpu::mech, packed, neq, hint, T, Tv, out);
    }
#endif
    ODW_HD reliability::PointValues operator()(reliability::PointIndex index) const {
#ifdef __CUDA_ARCH__
        const auto& mechanism = gpu::mech;
#else
        const auto& mechanism = *mp;
#endif
        const auto& state = (index.foreground ? fg : bg)[index.cell];
        double tv = (index.foreground ? fg_tv : bg_tv)[index.cell], a;
        auto q = decode(mechanism, state, {}, neq, tv, a);
        reliability::PointValues v{q.q[Rho], q.q[P], q.q[Temp], tv, q.q[U], q.q[V], q.q[W],
                                   norm(q.velocity()) / a, {}};
        for (int k = 0; k < NS; ++k) v.Y[k] = q.q[Y0 + k];
        return v;
    }
};

struct History3D {
    const State* state;
    const double *hint, *volume;
    const MechParams* mp;
    bool neq;
#ifdef __CUDACC__
    __device__ double species_density(size_t i, int s) const { return state[i].u[s]; }
    __device__ double measure(size_t i) const { return volume[i]; }
#endif
    ODW_HD reliability::HistoryCell operator()(size_t i) const {
        double tv = hint[i], a;
#ifdef __CUDA_ARCH__
        const auto& mechanism = gpu::mech;
#else
        const auto& mechanism = *mp;
#endif
        const auto& v = state[i];
        auto q = decode(mechanism, v, {}, neq, tv, a);
        return {volume[i], q.q[Rho], v.u[IDX3_RHOU], v.u[IDX3_RHOV], v.u[IDX3_RHOW],
                v.u[IDX3_RHOE], q.q[P], q.q[Temp], tv, norm(q.velocity()) / a};
    }
};

inline restart::Layout layout3d(const Options& o, const Mesh3D& m, const Overset3D& ov,
                                const MechParams& mp) {
    const auto& s = o.sim;
    restart::Checksum hash;
    restart::Inputs inputs;
    if (!s.run.load.empty() || !s.run.save.empty()) {
        inputs.common(s, mp);
        // The 3D integrator clips dt at snapshots, so their schedule affects the trajectory.
        inputs.model.fields(o.order, o.pasr.enabled, o.pasr.C_mix, o.pasr.kappa_min, s.snap_interval);
#ifdef __CUDACC__
        if (o.periodic_z) inputs.boundary.name("cuda_periodic_z_1");
        if (s.use_diffusion) {
            inputs.model.name("cuda_3d_fick_v1");
            inputs.model.fields(s.lewis_num);
            if (o.turb == 2) inputs.model.fields(o.schmidt_t);
        }
#endif
        for (const auto& [name, bc] : o.patches.specs) {
            inputs.boundary.name(name);
            inputs.boundary.fields(bc.type, bc.pressure, bc.tt, bc.mdot, bc.dir.x, bc.dir.y, bc.dir.z);
            if (bc.tv > 0) {
                inputs.boundary.name("tv");
                inputs.boundary.fields(bc.tv);
            }
#ifdef __CUDACC__
            if (bc.tw > 0) {
                inputs.boundary.name("cuda_isothermal_wall_v1");
                inputs.boundary.fields(bc.tw);
            }
#endif
        }
        for (auto grid : {&m, &ov.fg}) {
            hash.array(grid->points);
            hash.array(grid->face_off);
            hash.array(grid->face_nodes);
            hash.array(grid->owner);
            hash.array(grid->neighbour);
            inputs.boundary.array(grid->bc_type);
            inputs.boundary.array(grid->patch);
            for (const auto& name : grid->patch_names) inputs.boundary.name(name);
        }
    }
    return {3, unsigned(m.ncells), 1, unsigned(ov.fg.ncells), 1, s.is_neq, unsigned(o.turb), hash.value, inputs};
}

#ifdef __CUDACC__
// Endpoints and replay frames share a validator. Complete the pressure
// peak in a separate export buffer so saving cannot alter live history.
struct Volume3D {
    const State* u;
    const Pair* kw;
    const double *hint, *peak, *volume;
    double* output;
    bool neq;
    __device__ bool operator()(size_t i, reliability::volume_cuda::Record& sum) const {
        const auto& q = u[i];
        if (!valid(q, gpu::mech, neq) || !isfinite(hint[i]) || !isfinite(peak[i]) || !(peak[i] > 0))
            return false;
        if (kw && (!(kw[i].k > 0 && kw[i].w > 0) || !isfinite(kw[i].k) || !isfinite(kw[i].w)))
            return false;
        if (output) {
            double p = peak[i];
            if (!record_pressure<3>(gpu::mech, neq, q.u, 1, &p)) return false;
            output[i] = p;
        }
        if (volume) {
            double rho = 0;
            for (int s = 0; s < NS; ++s) rho += q.u[s];
            sum.add(volume[i], rho, q.u[IDX3_RHOU], q.u[IDX3_RHOV], q.u[IDX3_RHOW], q.u[IDX3_RHOE]);
        }
        return true;
    }
};

inline reliability::Integrals inspect3d(const Step& d, int step, double time, const char* why,
                                        bool integrate = false, double* endpoint = nullptr) {
    Volume3D view{d.base.u, d.sst ? d.base.kw : nullptr, d.tv, d.peak,
                  integrate ? d.g.volume : nullptr, endpoint, d.neq};
    return reliability::volume_cuda::inspect(view, d.n, d.summary, step, time, why);
}
#else
// Every 3D step records the pressure of its input state during the first
// decode. Include the accepted endpoint in the exported copy as well, without
// mutating device history or requiring another kernel on non-checkpoint steps.
inline void complete_peak3d(restart::Frame& f, const restart::Layout& layout, const MechParams& mp) {
    if (f.step == 0) return;
    const auto h = layout.header();
    size_t start = 0;
    for (const size_t n : {h.background(), h.foreground()}) {
        if (!n) continue;
        const double* state = f.data.data()+start;
        double* peak = f.data.data()+start+n*(NVAR3D+1);
        size_t bad = n;
#ifdef _OPENMP
#pragma omp parallel for reduction(min:bad)
#endif
        for (size_t i=0; i<n; ++i)
            if (!record_pressure<3>(mp, h.neq, state+i*NVAR3D, 1, peak+i))
                bad = std::min(bad, i);
        if (bad < n) throw reliability::divergence(bad, f.step, f.time, "invalid checkpoint pressure");
        start += n*h.width();
    }
}

#endif
inline void transfer3d(restart::Frame& f, size_t count, bool load, bool history, Step& d, Step& fg,
                       const Mesh3D& m, const Overset3D& ov, double& time, int& step) {
    size_t pos = 0;
    if (load) {
        time = f.time;
        step = f.step;
    } else {
        f.data.clear();
        f.data.reserve(count);
        if (!history) {
            f.time = time;
            f.step = step;
        }
    }
    auto field = [&](auto* data, size_t count) {
        if (load)
            f.restore(pos, data, count);
        else
            f.append(data, count);
    };
    auto grid = [&](Step& grid_step, size_t n) {
        Flow flow = grid_step.base;
        double *hint = grid_step.tv, *peak = grid_step.peak;
#ifdef __CUDACC__
        if (history) {
            flow = grid_step.history;
            hint = grid_step.old_tv;
            peak = grid_step.old_peak;
        } else if (!load && f.step > 0) {
            peak = grid_step.export_peak;
            inspect3d(grid_step, f.step, f.time, "invalid checkpoint endpoint", false, peak);
        }
#endif
        field(flow.u, n);
        field(hint, n);
        field(peak, n);
        if (d.sst) field(flow.kw, n);
#ifdef __CUDACC__
        if (load)
            inspect3d(grid_step, f.step, f.time,
                      &grid_step == &d ? "invalid background checkpoint" : "invalid foreground checkpoint");
#endif
    };
    grid(d, m.ncells);
    if (ov.fg.ncells) grid(fg, ov.fg.ncells);
}

inline void diagnostics3d(const Options& o, const Mesh3D& m, const MechParams& mp, Storage& mem,
                          const Step& d, int step, double time, bool final) {
    const auto& s = o.sim;
#ifdef __CUDACC__
    if (s.run.conservation)
        inspect3d(d, step, time, "invalid volume state", true).print(final ? "final" : "initial");
#else
    double a;
    vector<State> u(m.ncells);
    mem.download(u.data(), d.base.u, m.ncells);
    reliability::Integrals sum;
    for (int i = 0; i < m.ncells; ++i) {
        if (!valid(u[i], mp, d.neq)) throw reliability::divergence(i, step, time);
        auto v = u[i].u;
        sum.add(m.V[i], std::accumulate(v, v + NS, 0.), v[IDX3_RHOU], v[IDX3_RHOV], v[IDX3_RHOW],
                v[IDX3_RHOE]);
    }
    if (s.run.conservation) sum.print(final ? "final" : "initial");
    if (!final || !s.run.surface_csv.empty() || (!o.forces && o.probes.empty())) return;
    vector<Primitive> cells(m.ncells);
    vector<double> hints(m.ncells);
    mem.download(hints.data(), d.tv, m.ncells);
    for (int i = 0; i < m.ncells; ++i)
        cells[i] = decode(mp, u[i], {}, d.neq, hints[i], a);
    if (o.forces) wall_forces(m, cells, {0., eval_mesh_vy(s, time), 0.});
    double dy = mesh_displacement(s, time);
    for (const auto& probe : o.probes)
        probe.report(m, cells, mp, d.neq, dy);
#endif
}

#ifndef __CUDACC__
// Persistent host arrays in addition to those owned by Storage.
template <class... T> size_t payload(const vector<T>&... v) {
    return ((v.size() * sizeof(T)) + ...);
}
inline size_t mesh_bytes(const Mesh3D& g) {
    return payload(g.points, g.V, g.xc, g.yc, g.zc, g.y_wall, g.h_min, g.cell_face_off, g.cell_face_idx,
                   g.cell_face_sign, g.face_off, g.face_nodes, g.vtk_cell_types, g.vtk_conn, g.vtk_off,
                   g.owner, g.neighbour, g.bc_type, g.patch, g.Sfx, g.Sfy, g.Sfz, g.Sf, g.xf, g.yf, g.zf);
}
inline size_t host_bytes3d(const Mesh3D& m, const Overset3D& ov, const PatchLayout& layout,
                           const SimConfig& s, const WuVtTableHost& vt) {
    return mesh_bytes(m) + mesh_bytes(ov.fg) +
           payload(ov.bg_iblank, ov.fg_iblank, ov.fg_donors, ov.bg_donors, layout.slots, layout.y,
                   layout.ranges, layout.faces, s.inflow.table, vt.table);
}
#endif
} // namespace odw3d
