#pragma once
// Included after the host or CUDA Step definition.
#include <set>
#include "patch_stats_3d.hpp"
#include "probes_3d.hpp"

#ifdef __CUDACC__
#include "cuda_surfaces_3d.cuh"
#endif

namespace odw3d {

// Use the accepted background representation, including interpolated receptor
// cells. Never add the overlapping foreground area a second time.
class SurfaceHistory {
    const Options& o;
    const Mesh3D& m;
    vector<PlaneProbe::Cuts> cuts;
    vector<SurfaceIntegral> patches, planes;
    vector<WallLoad> loads;
    bool moving_cut = false;
    double offset = 0;
    reliability::SampleStamp last;
    std::ofstream out;
#ifdef __CUDACC__
    surface_cuda::Plan device;
    vector<double> wall_temperature;
#else
    vector<int> ids, slot;
    vector<Primitive> cells;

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
        for (size_t j = 0; j < ids.size(); ++j) unpack(j, d.base.u[ids[j]], d.tv[ids[j]]);
    }
#endif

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
#ifdef __CUDACC__
        if (!wall_temperature.empty()) {
            auto bc = o.patches.specs.find(name);
            if (!plane && bc != o.patches.specs.end() && bc->second.tw) {
                number(bc->second.tw);
                number(v.wall_heat);
                number(v.wall_heat / v.area);
            } else out << ",,,";
        }
#endif
        out << '\n';
    }

public:
    bool enabled() const {
#ifdef __CUDACC__
        if (o.forces || !o.probes.empty() || m.named || o.patch_stats || !o.patches.specs.empty() ||
            o.sim.run.conservation) return true;
#endif
        return !o.sim.run.surface_csv.empty();
    }

    SurfaceHistory(const Options& opts, const Mesh3D& mesh, Storage& mem, double initial_time,
                   [[maybe_unused]] const PatchLayout& layout)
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
#ifdef __CUDACC__
        offset = mesh_displacement(s, initial_time);
        for (size_t j = 0; j < cuts.size(); ++j) cuts[j] = o.probes[j].cuts(m, offset);
        device.open(mem, o, m, layout, cuts, moving_cut);
        wall_temperature = layout.wall_temperature;
#else
        slot.resize(m.ncells, -1);
        select(mesh_displacement(s, initial_time));
        std::cout << "surface_cells=" << ids.size() << " planes=" << cuts.size() << std::endl;
        mem.bytes += payload(slot, ids) + ids.size() * sizeof(Primitive);
        for (const auto& weights : cuts) mem.bytes += payload(weights);
#endif
        if (mem.plan || s.run.surface_csv.empty()) return;
        out.open(s.run.surface_csv);
        if (!out) throw std::runtime_error("cannot open surface CSV " + s.run.surface_csv);
        out << std::setprecision(17)
            << "step,time_s,kind,name,axis,coordinate_m,area_m2,mdot_kg_s,p_Pa,pt_Pa,Mach,T_K,"
               "U_unif,Fx_N,Fy_N,Fz_N,Fvx_N,Fvy_N,Fvz_N";
        for (auto name : odw2d::SPECIES_NAMES) out << ',' << field(string("Y_") + name);
        for (auto name : odw2d::SPECIES_NAMES) out << ',' << field(string("mdot_") + name + "_kg_s");
#ifdef __CUDACC__
        if (!wall_temperature.empty()) out << ",wall_T_K,wall_heat_W,wall_q_W_m2";
#endif
        out << '\n';
    }

    void sample(const PatchLayout& layout, const MechParams& mp, const Step& d, int step, double time) {
        if (!enabled() || !last.accepts(step, time)) return;
        const auto& s = o.sim;
        const double dy = mesh_displacement(s, time);
#ifdef __CUDACC__
        if (moving_cut && dy != offset) {
            for (size_t j = 0; j < o.probes.size(); ++j) {
                if (o.probes[j].axis != 1) continue;
                cuts[j] = o.probes[j].cuts(m, dy);
                device.cut(j, 1, cuts[j]);
            }
            offset = dy;
        }
        device.sample(o, d, step, time, patches, planes, loads);
        if (s.run.surface_csv.empty()) {
            last = {step, time};
            return;
        }
#else
        if (moving_cut && dy != offset) select(dy);
        gather(mp, d, step, time);
        auto cell = [&](int i) -> const Primitive& { return cells.at(slot.at(i)); };
        patches = patch_totals(m, layout, s, mp, d.inlet, time, cell);
        if (o.forces) loads = wall_loads(m, cell, {0., eval_mesh_vy(s, time), 0.});
        planes.clear();
        for (size_t j = 0; j < cuts.size(); ++j)
            planes.push_back(o.probes[j].integrate(cuts[j], mp, s.is_neq, cell));
#endif
        for (size_t j = 0; j < patches.size(); ++j)
            if (patches[j].area)
                row(step, time, m.patch_names[j], patches[j], nullptr, o.forces ? &loads[j] : nullptr);
        for (size_t j = 0; j < planes.size(); ++j)
            row(step, time, o.probes[j].name, planes[j], &o.probes[j], nullptr);
        out.flush();
        if (!out) throw std::runtime_error("cannot write surface CSV " + s.run.surface_csv);
        last = {step, time};
    }

    void report(bool show_patches) const {
        if (show_patches) report_patches(m, o.sim, patches);
#ifdef __CUDACC__
        for (size_t i = 0; i < wall_temperature.size(); ++i) {
            if (!wall_temperature[i]) continue;
            const auto& v = patches[i];
            if (!(v.area > 0.) || !std::isfinite(v.wall_heat / v.area))
                throw std::runtime_error("invalid thermal wall sample: " + m.patch_names[i]);
            std::cout << "wall_heat patch=" << m.patch_names[i] << " wall_T_K=" << wall_temperature[i]
                      << " wall_heat_W=" << v.wall_heat << " wall_q_W_m2=" << v.wall_heat / v.area << '\n';
        }
#endif
        if (o.forces) report_wall_loads(m, loads);
        for (size_t j = 0; j < planes.size(); ++j) o.probes[j].report(planes[j]);
    }
};
} // namespace odw3d
