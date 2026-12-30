#pragma once
// Included after the host or CUDA Step definition.
#include <set>
#include "patch_stats_3d.hpp"
#include "probes_3d.hpp"

namespace odw3d {
#ifdef __CUDACC__
struct SurfaceState {
    State u;
    double tv;
};
__global__ void gather_surface(const State* u, const double* tv, const int* ids, int n, SurfaceState* dst) {
    int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = {u[ids[i]], tv[ids[i]]};
}
#endif

// Use the accepted background representation, including interpolated receptor
// cells. Never add the overlapping foreground area a second time.
class SurfaceHistory {
    const Options& o;
    const Mesh3D& m;
    vector<PlaneProbe::Cuts> cuts;
    vector<int> ids, slot;
    vector<Primitive> cells;
    vector<SurfaceIntegral> patches, planes;
    vector<WallLoad> loads;
    bool moving_cut = false;
    double offset = 0;
    int last = -1;
    std::ofstream out;
#ifdef __CUDACC__
    vector<SurfaceState> block;
    int* indices = nullptr;
    SurfaceState* gathered = nullptr;
#endif

    void select(double dy) {
        for (int i : ids) slot[i] = -1;
        ids.clear();
        auto include = [&](int i) {
            if (slot[i] != -1) return;
            slot[i] = int(ids.size());
            ids.push_back(i);
        };
        for (int f = 0; f < m.nfaces; ++f)
            if (m.neighbour[f] < 0) include(m.owner[f]);
        for (size_t j = 0; j < o.probes.size(); ++j) {
            const auto& probe = o.probes[j];
            if (cuts[j].empty() || probe.axis == 1) cuts[j] = probe.cuts(m, dy);
            for (const auto& w : cuts[j]) include(w.first);
        }
        offset = dy;
    }

    void gather(const MechParams& mp, const Step& d, int step, double time) {
        cells.resize(ids.size());
        auto unpack = [&](size_t j, const State& u, double tv) {
            if (!valid(u, mp, d.neq) || !std::isfinite(tv))
                throw reliability::divergence(ids[j], step, time, "invalid surface sample");
            double a;
            cells[j] = decode(mp, u, {}, d.neq, tv, a);
        };
#ifdef __CUDACC__
        for (size_t begin = 0; begin < ids.size(); begin += block.size()) {
            const int n = int(std::min(block.size(), ids.size() - begin));
            checked(cudaMemcpy(indices, ids.data() + begin, n * sizeof(int), cudaMemcpyHostToDevice));
            gather_surface<<<(n + 255) / 256, 256>>>(d.base.u, d.tv, indices, n, gathered);
            checked(cudaGetLastError());
            checked(cudaMemcpy(block.data(), gathered, n * sizeof(SurfaceState), cudaMemcpyDeviceToHost));
            for (int k = 0; k < n; ++k) unpack(begin + k, block[k].u, block[k].tv);
        }
#else
        for (size_t j = 0; j < ids.size(); ++j) unpack(j, d.base.u[ids[j]], d.tv[ids[j]]);
#endif
    }

    static string field(const string& value) {
        string escaped = "\"";
        for (char c : value) {
            if (c == '"') escaped += '"';
            escaped += c;
        }
        return escaped + '"';
    }

    void row(int step, double time, const string& name, const SurfaceIntegral& v,
             const PlaneProbe* plane, const WallLoad* load) {
        auto number = [&](double x) {
            if (!std::isfinite(x)) throw std::runtime_error("invalid surface aggregate: " + name);
            out << ',' << x;
        };
        out << step << ',' << time << (plane ? ",plane," : ",patch,") << field(name) << ',';
        if (plane) out << "xyz"[plane->axis] << ',' << plane->coordinate;
        else out << ',';
        number(v.area);
        number(v.mass);
        number(v.p / v.area);
        number(v.pt / v.area);
        number(v.mach / v.area);
        number(v.temperature / v.area);
        if (plane) number(v.uniformity());
        else out << ',';
        if (load && load->area) {
            for (const Vec& force : {load->pressure, load->shear})
                for (int axis = 0; axis < 3; ++axis) number(force.axis(axis));
        } else out << ",,,,,,";
        for (double mass_fraction : v.species) number(mass_fraction / v.area);
        for (double flow : v.species_flow) number(flow);
        out << '\n';
    }

public:
    bool enabled() const { return !o.sim.run.surface_csv.empty(); }

    SurfaceHistory(const Options& opts, const Mesh3D& mesh, Storage& mem, double initial_time)
        : o(opts), m(mesh) {
        if (!enabled()) return;
        const auto& s = o.sim;
        std::set<string> names;
        for (const auto& p : o.probes) {
            if (!names.insert(p.name).second)
                throw std::invalid_argument("duplicate --plane_probe name: " + p.name);
            moving_cut |= p.axis == 1 && (s.move_vy || s.move_amp);
        }
        cuts.resize(o.probes.size());
        slot.resize(m.ncells, -1);
        select(mesh_displacement(s, initial_time));
        std::cout << "surface_cells=" << ids.size() << " planes=" << cuts.size() << std::endl;
#ifdef __CUDACC__
        // Bound the staging memory even on a very fine mesh or a moving cut.
        const size_t capacity = std::min<size_t>(16384, moving_cut ? size_t(m.ncells) : ids.size());
        if (capacity) {
            indices = mem.allocate<int>(capacity);
            gathered = mem.allocate<SurfaceState>(capacity);
            if (!mem.plan) block.resize(capacity);
        }
#else
        mem.bytes += payload(slot, ids) + ids.size() * sizeof(Primitive);
        for (const auto& weights : cuts) mem.bytes += payload(weights);
#endif
        if (mem.plan) return;
        out.open(s.run.surface_csv);
        if (!out) throw std::runtime_error("cannot open surface CSV " + s.run.surface_csv);
        out << std::setprecision(17)
            << "step,time_s,kind,name,axis,coordinate_m,area_m2,mdot_kg_s,p_Pa,pt_Pa,Mach,T_K,"
               "U_unif,Fx_N,Fy_N,Fz_N,Fvx_N,Fvy_N,Fvz_N";
        for (auto name : odw2d::SPECIES_NAMES) out << ',' << field(string("Y_") + name);
        for (auto name : odw2d::SPECIES_NAMES) out << ',' << field(string("mdot_") + name + "_kg_s");
        out << '\n';
    }

    void sample(const PatchLayout& layout, const MechParams& mp, const Step& d, int step, double time) {
        if (!enabled() || step <= last) return;
        const auto& s = o.sim;
        const double dy = mesh_displacement(s, time);
        if (moving_cut && dy != offset) select(dy);
        gather(mp, d, step, time);
        auto cell = [&](int i) -> const Primitive& { return cells.at(slot.at(i)); };
        patches = patch_totals(m, layout, s, mp, d.inlet, time, cell);
        if (o.forces) loads = wall_loads(m, cell, {0., eval_mesh_vy(s, time), 0.});
        planes.clear();
        for (size_t j = 0; j < cuts.size(); ++j)
            planes.push_back(o.probes[j].integrate(cuts[j], mp, s.is_neq, cell));
        for (size_t j = 0; j < patches.size(); ++j)
            if (patches[j].area)
                row(step, time, m.patch_names[j], patches[j], nullptr, o.forces ? &loads[j] : nullptr);
        for (size_t j = 0; j < planes.size(); ++j)
            row(step, time, o.probes[j].name, planes[j], &o.probes[j], nullptr);
        out.flush();
        if (!out) throw std::runtime_error("cannot write surface CSV " + s.run.surface_csv);
        last = step;
    }

    void report(bool show_patches) const {
        if (show_patches) report_patches(m, o.sim, patches);
        if (o.forces) report_wall_loads(m, loads);
        for (size_t j = 0; j < planes.size(); ++j) o.probes[j].report(planes[j]);
    }
};
} // namespace odw3d
