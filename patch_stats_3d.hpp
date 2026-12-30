#pragma once
#include "patch_bc_3d.hpp"
#include "surface_integral_3d.hpp"

namespace odw3d {
// Evaluate the accepted state, never stale predictor fluxes or a speculative GPU stage.
template<class Cell>
inline vector<SurfaceIntegral> patch_totals(const Mesh3D& m, const PatchLayout& layout, const SimConfig& s,
                                            const MechParams& mp, const Primitive& inlet, double time, Cell cell) {
    Vec mesh{0., eval_mesh_vy(s, time), 0.};
    vector<Primitive> prescribed(layout.faces.size());
    for (const auto& r : layout.ranges) {
        double mean_p = 0.;
        if (r.bc.mdot > 0)
            for (int j = r.begin; j < r.end; ++j) {
                const auto& f = layout.faces[j];
                mean_p += cell(f.cell).q[P] * f.area / r.area;
            }
        for (int j = r.begin; j < r.end; ++j) {
            const auto& f = layout.faces[j];
            prescribed[j] = patch_state(mp, s.is_neq, cell(f.cell), inlet, r, f, mesh, mean_p);
        }
    }
    vector<SurfaceIntegral> totals(m.patch_names.size());
    for (int f = 0; f < m.nfaces; ++f) {
        if (m.neighbour[f] >= 0) continue;
        auto& t = totals[m.patch[f]];
        Vec n = m.normal(f);
        Primitive q = cell(m.owner[f]);
        int slot = layout.slots.empty() ? -1 : layout.slots[f];
        double mass;
        if (slot >= int(layout.y.size())) {
            q = prescribed[slot - layout.y.size()];
            mass = q.q[Rho] * dot(q.velocity() - mesh, n);
        } else if (m.bc_type[f] == Inflow) {
            Primitive b = inlet;
            if (slot >= 0) {
                auto profile = s.inflow.view();
                auto values = profile.sample(m.yf[f], time, s.Ly, base_inflow(s));
                b = face_inflow(mp, values, s.is_neq, s.theta_deg);
            }
            State flux;
            mass = hllc(mp, s.is_neq, q, b, n, mesh, flux);
            q = b;
        } else if (m.bc_type[f] >= Slip) {
            mass = 0.;
            q.velocity(m.bc_type[f] == NoSlip ? mesh : q.velocity() - n * dot(q.velocity() - mesh, n));
        } else mass = q.q[Rho] * dot(q.velocity() - mesh, n);
        t.add(q, m.Sf[f], mass, norm(q.velocity() - mesh), gas(mp, q, s.is_neq).a);
    }
    return totals;
}

inline void report_patches(const Mesh3D& m, const SimConfig& s, const vector<SurfaceIntegral>& totals) {
    std::cout << "Patch summary (area m^2, mdot kg/s outward, p_avg and pt_avg Pa)\n";
    double incoming = 0, outgoing = 0;
    for (size_t id = 0; id < totals.size(); ++id) {
        const auto& t = totals[id];
        if (!t.area) continue;
        incoming += std::max(0., -t.mass);
        outgoing += std::max(0., t.mass);
        std::cout << "patch=" << m.patch_names[id] << " area=" << t.area << " mdot=" << t.mass
                  << " p_avg=" << t.p / t.area << " pt_avg=" << t.pt / t.area
                  << " Ma_avg=" << t.mach / t.area << '\n';
    }
    if (s.run.conservation) {
        double scale = incoming ? incoming : outgoing;
        std::cout << "boundary_mass_imbalance_pct=" << (scale ? 100 * (outgoing - incoming) / scale : 0.)
                  << '\n';
    }
}
inline void patch_summary(const Mesh3D& m, const PatchLayout& layout, const SimConfig& s,
                          const MechParams& mp, const Primitive& inlet, double time,
                          const vector<State>& state, const vector<double>& tv) {
    auto cell = [&](int i) {
        double a, hint = tv[i];
        return decode(mp, state[i], {}, s.is_neq, hint, a);
    };
    report_patches(m, s, patch_totals(m, layout, s, mp, inlet, time, cell));
}
} // namespace odw3d
