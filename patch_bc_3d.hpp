#pragma once
#include "turb_sst_3d_unstruct.cuh"
#include "odw2d_common.hpp"
#include <cstdlib>

namespace odw3d {
// 将公共入口守恒量转换为三维面状态，展向速度为零。
ODW_HD Primitive face_inflow(const MechParams& mp, InflowValues q, bool neq, double theta,
                             const double* fractions = nullptr) {
    double u[NVAR];
    if (fractions) inflow_from_mass(mp, q, neq, theta, fractions, u);
    else inflow_conserved(mp, q, neq, theta, u);
    Primitive result{};
    double rho = 0;
    for (int s = 0; s < NS; ++s)
        rho += u[s];
    result.q[Rho] = rho;
    result.q[U] = u[IDX_RHOU] / rho;
    result.q[V] = u[IDX_RHOV] / rho;
    result.q[P] = q.p;
    result.q[Temp] = q.T;
    result.q[Ev] = u[IDX_RHOEV] / rho;
    for (int s = 0; s < NS; ++s)
        result.q[Y0 + s] = u[s] / rho;
    result.q[K] = k_in;
    result.q[Omega] = omega_in;
    return result;
}

#ifdef __CUDACC__
// The RK face update and accepted-state surface integrals must sample
// the same composition, including at a held endpoint of a time series.
ODW_HD Primitive profile_inflow(const MechParams& mp, const InflowProfile& profile, double y, double t,
                                double Ly, InflowValues base, bool neq, double theta) {
    double fractions[NS];
    const auto q = profile.sample_mixture(mp, y, t, Ly, base, fractions);
    return face_inflow(mp, q, neq, theta, profile.fractions ? fractions : nullptr);
}
#endif

// One percent turbulence intensity for industrial inlets. Keep k positive at rest.
ODW_HD double inlet_k(double speed2) { return 1.5e-4 * fmax(1., speed2); }

struct PatchBC {
    int type = Internal;
    double pressure = 0, tt = 0, mdot = 0, tv = 0;
    Vec dir{};
#ifdef __CUDACC__
    double tw = 0; // zero is the adiabatic default
#endif
};

struct PatchOptions {
    std::map<string, PatchBC> specs;

    static string trim(const string& s) {
        auto first = s.find_first_not_of(" \t\r\n");
        return first == string::npos ? "" : s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
    }
    static vector<string> split(const string& s, char sep) {
        vector<string> fields;
        size_t start = 0;
        for (;;) {
            size_t end = s.find(sep, start);
            fields.push_back(trim(s.substr(start, end - start)));
            if (end == string::npos) return fields;
            start = end + 1;
        }
    }
    void add(const string& spec) {
        auto check = [&](bool ok) {
            if (!ok) throw std::invalid_argument("invalid --bc " + spec);
        };
        auto number = [&](const string& s) {
            char* end;
            double x = std::strtod(s.c_str(), &end);
            check(!s.empty() && !*end && std::isfinite(x));
            return x;
        };
        auto fields = split(spec, ':');
        check((fields.size() == 2 || fields.size() == 3) && !fields[0].empty());
        const auto& type = fields[1];
        std::map<string, string> args;
        if (fields.size() == 3) {
            for (auto& item : split(fields[2], ',')) {
                auto kv = split(item, '=');
                check(kv.size() == 2 && args.emplace(kv[0], kv[1]).second);
            }
        }
        auto positive = [&](const string& key) {
            check(args.count(key));
            double x = number(args.at(key));
            check(x > 0);
            args.erase(key);
            return x;
        };
        PatchBC bc;
        if (type == "total_inlet" || type == "massflow_inlet") {
            bc.type = Inflow;
            bc.tt = positive("tt");
            if (args.count("tv")) {
                bc.tv = positive("tv");
                check(bc.tv >= 100 && bc.tv <= 30000);
            }
            if (type == "total_inlet") bc.pressure = positive("pt");
            else bc.mdot = positive("mdot");
            if (args.count("dir")) {
                auto v = split(args.at("dir"), ';');
                check(v.size() == 3);
                Vec d{number(v[0]), number(v[1]), number(v[2])};
                check(norm(d) > 0 && std::isfinite(norm(d)));
                bc.dir = d * (1. / norm(d));
                args.erase("dir");
            }
        } else if (type == "pressure_outlet") {
            bc.type = PressureOutlet;
            bc.pressure = positive("p");
        } else if (type == "noslip_wall") {
            bc.type = NoSlip;
#ifdef __CUDACC__
            if (args.count("tw")) {
                bc.tw = positive("tw");
                check(bc.tw >= 100 && bc.tw <= 30000);
            }
#endif
        } else if (type == "slip_wall") bc.type = Slip;
        else if (type == "symmetry") bc.type = Symmetry;
        else check(false);
        check(args.empty() && specs.emplace(fields[0], bc).second);
    }
    void load(const string& path) {
        std::ifstream in(path);
        if (!in) throw std::invalid_argument("cannot open --bc_file " + path);
        for (string line; std::getline(in, line);) {
            line = trim(line.substr(0, line.find('#')));
            if (!line.empty()) add(line);
        }
        if (!in.eof()) throw std::invalid_argument("cannot read --bc_file " + path);
    }
    mesh_detail::Overrides overrides() const {
        mesh_detail::Overrides result;
        for (const auto& item : specs) result[item.first] = item.second.type;
        return result;
    }
};

// Only open, prescribed boundaries require work at each RK stage.
struct PatchFace {
    int cell;
    double area;
    Vec normal, direction;
};
struct PatchRange {
    PatchBC bc;
    int begin, end;
    double area, mean_sec2, max_sec2;
};
struct PatchView {
    int count;
    const PatchRange* ranges;
    const PatchFace* faces;
};
struct PatchLayout {
    vector<int> slots;
    vector<double> y;
    vector<PatchRange> ranges;
    vector<PatchFace> faces;
#ifdef __CUDACC__
    vector<double> wall_temperature;
#endif

    PatchLayout(const Mesh3D& m, const PatchOptions& options, bool profile) {
        if (!profile && options.specs.empty()) return;
#ifdef __CUDACC__
        for (size_t id = 0; id < m.patch_names.size(); ++id) {
            auto it = options.specs.find(m.patch_names[id]);
            if (it == options.specs.end() || !it->second.tw) continue;
            if (wall_temperature.empty()) wall_temperature.resize(m.patch_names.size());
            wall_temperature[id] = it->second.tw;
        }
#endif
        slots.assign(m.nfaces, -1);
        vector<vector<int>> by_patch(m.patch_names.size());
        for (int f = 0; f < m.nfaces; ++f) {
            if (m.bc_type[f] != Inflow && m.bc_type[f] != PressureOutlet) continue;
            int id = m.patch[f];
            if (options.specs.count(m.patch_names[id])) by_patch[id].push_back(f);
            else {
                slots[f] = int(y.size());
                y.push_back(m.yf[f]);
            }
        }
        for (size_t id = 0; id < by_patch.size(); ++id) {
            if (by_patch[id].empty()) continue;
            const auto& name = m.patch_names[id];
            PatchRange r{options.specs.at(name), int(faces.size()), 0, 0., 0., 0.};
            for (int f : by_patch[id]) {
                Vec n = m.normal(f), d = norm(r.bc.dir) ? r.bc.dir : n * -1.;
                double cosine = -dot(d, n);
                mesh_detail::require(cosine > 0, "dir must point into patch " + name);
                double sec2 = 1. / (cosine * cosine);
                r.area += m.Sf[f];
                r.mean_sec2 += m.Sf[f] * sec2;
                r.max_sec2 = std::max(r.max_sec2, sec2);
                slots[f] = int(y.size() + faces.size());
                faces.push_back({m.owner[f], m.Sf[f], n, d});
            }
            r.mean_sec2 /= r.area;
            r.end = int(faces.size());
            ranges.push_back(r);
        }
    }
};

// Frozen local gamma. Velocities and stagnation conditions refer to the mesh frame.
ODW_HD Primitive patch_state(const MechParams& mp, bool neq, const Primitive& inner,
                             const Primitive& inlet, const PatchRange& r, const PatchFace& f,
                             Vec mesh, double mean_p) {
    const auto& bc = r.bc;
    Vec v = inner.velocity() - mesh;
    double un = dot(v, f.normal);
    Gas g = gas(mp, inner, neq);
    double gamma = g.a * g.a * inner.q[Rho] / inner.q[P];
    double gm = gamma - 1.;
    if (bc.type == PressureOutlet) {
        if (dot(v, v) >= g.a * g.a) return inner;
        Primitive b = inner;
        double ratio = bc.pressure / inner.q[P];
        b.q[P] = bc.pressure;
        b.q[Rho] *= pow(ratio, 1. / gamma);
        b.q[Temp] *= pow(ratio, gm / gamma);
        b.velocity(inner.velocity() + f.normal * (2. * g.a * (1. - sqrt(b.q[Temp] / inner.q[Temp])) / gm));
        return b;
    }
    Primitive b = inlet;
    double R = inlet.q[P] / (inlet.q[Rho] * inlet.q[Temp]);
    double cp = gas(mp, inlet, neq).cp;
    double cosine = -dot(f.direction, f.normal);
    double speed;
    if (bc.mdot > 0) {
        // Uniform density and normal velocity. Close rho*R*<T> = <p>
        // with T = Tt - |v|^2/(2 cp), including oblique directions.
        double j = bc.mdot / r.area;
        double a = mean_p / (j * R);
        double vn = 2. * bc.tt / (a + sqrt(a * a + 2. * bc.tt * r.mean_sec2 / cp));
        vn = fmin(vn, sqrt(1.98 * cp * bc.tt / r.max_sec2));
        speed = vn / cosine;
        b.q[Rho] = j / vn;
        b.q[Temp] = bc.tt - speed * speed / (2. * cp);
        b.q[P] = b.q[Rho] * R * b.q[Temp];
    } else {
        double invariant = un + 2. * g.a / gm;
        gamma = cp / (cp - R);
        gm = gamma - 1.;
        if (un <= -g.a) {
            // No outgoing wave. Extrapolate Mach to close the prescribed total state.
            double ma2 = dot(v, v) / (g.a * g.a);
            speed = sqrt(gamma * R * bc.tt * ma2 / (1. + 0.5 * gm * ma2));
        } else {
            // Solve J+ = -V cos(theta) + 2 a(V)/(gamma-1) on the inflow branch.
            double k = 2. / gm;
            double A = cosine * cosine + k;
            double B = cosine * invariant;
            double C = invariant * invariant - k * k * gamma * R * bc.tt;
            speed = fmax(0., (sqrt(fmax(0., B * B - A * C)) - B) / A);
            speed = fmin(speed, sqrt(gamma * R * bc.tt / (cosine * cosine + 0.5 * gm)));
        }
        b.q[Temp] = bc.tt - speed * speed / (2. * cp);
        b.q[P] = bc.pressure * pow(b.q[Temp] / bc.tt, gamma / gm);
        b.q[Rho] = b.q[P] / (R * b.q[Temp]);
    }
    b.q[K] = inlet_k(speed * speed);
    b.velocity(mesh + f.direction * speed);
    b.q[Ev] = mixture_ev(mp, b.q + Y0, neq && bc.tv > 0 ? bc.tv : b.q[Temp]);
    return b;
}
} // namespace odw3d
