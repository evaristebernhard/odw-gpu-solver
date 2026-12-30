#pragma once
#include "turb_sst_3d_unstruct.cuh"
#include "odw2d_common.hpp"
#include "surface_integral_3d.hpp"

namespace odw3d {
inline double mesh_displacement(const SimConfig& s, double time) {
    const double freq = 6.28318530717958647692 * s.move_freq;
    return s.move_vy * time + (freq > 0 ? s.move_amp * (1. - cos(freq * time)) / freq : 0.);
}

struct PlaneProbe {
    string name;
    int axis;
    double coordinate;
    explicit PlaneProbe(const string& spec) {
        auto pos = spec.find(':');
        if (!pos || pos == string::npos || pos + 3 >= spec.size() || spec[pos + 2] != '=' ||
            string("xyz").find(spec[pos + 1]) == string::npos ||
            spec.find_first_of(" \t\r\n") != string::npos || spec.find('=') != pos + 2)
            throw std::invalid_argument("--plane_probe expects name:x=coordinate (axis x, y or z)");
        name = spec.substr(0, pos);
        axis = int(string("xyz").find(spec[pos + 1]));
        try {
            coordinate = SimConfig::finite_number("--plane_probe", spec.substr(pos + 3));
        } catch (const std::exception&) {
            throw std::invalid_argument("invalid --plane_probe coordinate: " + spec);
        }
    }

    // By area-vector closure, the cut surface equals the negative projection
    // of the clipped original faces. A strict half-space picks one cell when
    // the plane coincides with an internal face, even on mixed polyhedra.
    double area(const Mesh3D& m, int i, double cut, double direction) const {
        double result = 0;
        bool below = false, above = false;
        Vec center{m.xc[i], m.yc[i], m.zc[i]};
        for (int j = m.cell_face_off[i]; j < m.cell_face_off[i + 1]; ++j) {
            int f = m.cell_face_idx[j], start = m.face_off[f], end = m.face_off[f + 1];
            Vec a = m.points[m.face_nodes[end - 1]], first{}, last{};
            bool empty = true;
            double sum = 0;
            auto emit = [&](Vec point) {
                point = point - center;
                if (empty) {
                    first = point;
                    empty = false;
                } else
                    sum += cross(last, point).axis(axis);
                last = point;
            };
            for (int k = start; k < end; ++k) {
                Vec b = m.points[m.face_nodes[k]];
                double da = direction * (a.axis(axis) - cut), db = direction * (b.axis(axis) - cut);
                if ((da < 0) != (db < 0)) emit(a + (b - a) * (da / (da - db)));
                if (db < 0) {
                    emit(b);
                    below = true;
                } else
                    above = true;
                a = b;
            }
            result -= direction * 0.5 * m.cell_face_sign[j] * (sum + cross(last, first).axis(axis));
        }
        return below && above ? std::max(0., result) : 0.;
    }

    using Cuts = vector<std::pair<int, double>>;
    Cuts cuts(const Mesh3D& m, double dy) const {
        const double cut = coordinate - (axis == 1 ? dy : 0.);
        // Use the interior trace at the lower end of the mesh.
        const bool lower =
            std::none_of(m.points.begin(), m.points.end(), [&](Vec v) { return v.axis(axis) < cut; });
        Cuts result;
        for (int i = 0; i < m.ncells; ++i) {
            const double weight = area(m, i, cut, lower ? -1. : 1.);
            if (weight > 0) result.emplace_back(i, weight);
        }
        if (result.empty()) throw std::runtime_error("--plane_probe does not intersect mesh: " + name);
        return result;
    }
    template<class Cell>
    SurfaceIntegral integrate(const Cuts& weights, const MechParams& mp, bool neq, Cell cell) const {
        SurfaceIntegral result;
        for (const auto& item : weights) {
            const auto& q = cell(item.first);
            Vec v = q.velocity();
            result.add(q, item.second, q.q[Rho] * v.axis(axis), norm(v), gas(mp, q, neq).a);
        }
        return result;
    }
    void report(const SurfaceIntegral& values) const {
        std::cout << "plane_probe=" << name << " axis=" << "xyz"[axis] << " coord=" << coordinate
                  << " area=" << values.area << " mdot=" << values.mass << " p_avg=" << values.p / values.area
                  << " pt_avg=" << values.pt / values.area << " Ma_avg=" << values.mach / values.area
                  << " U_unif=" << values.uniformity() << '\n';
    }
    void report(const Mesh3D& m, const vector<Primitive>& cells, const MechParams& mp, bool neq,
                double dy) const {
        report(integrate(cuts(m, dy), mp, neq, [&](int i) -> const Primitive& { return cells[i]; }));
    }
};

struct WallLoad {
    Vec pressure{}, shear{};
    double area = 0;
};
template<class Cell>
inline vector<WallLoad> wall_loads(const Mesh3D& m, Cell cell, Vec motion) {
    vector<WallLoad> sums(m.patch_names.size());
    for (int f = 0; f < m.nfaces; ++f) {
        if (m.bc_type[f] != Slip && m.bc_type[f] != NoSlip) continue;
        auto& sum = sums[m.patch[f]];
        int i = m.owner[f];
        const auto& q = cell(i);
        Vec normal = m.normal(f);
        sum.area += m.Sf[f];
        sum.pressure = sum.pressure + normal * (m.Sf[f] * q.q[P]);
        if (m.bc_type[f] == NoSlip) {
            Vec offset{m.xf[f] - m.xc[i], m.yf[f] - m.yc[i], m.zf[f] - m.zc[i]};
            double distance = std::max(1.e-12, fabs(dot(offset, normal)));
            Vec v = q.velocity() - motion;
            Vec tangent = v - normal * dot(v, normal);
            sum.shear = sum.shear + tangent * (sutherland(q.q[Temp]) * m.Sf[f] / distance);
        }
    }
    return sums;
}
inline void report_wall_loads(const Mesh3D& m, const vector<WallLoad>& sums) {
    for (size_t j = 0; j < sums.size(); ++j) {
        auto& f = sums[j];
        if (!f.area) continue;
        std::cout << "wall_forces patch=" << m.patch_names[j] << " area=" << f.area << " Fx=" << f.pressure.x
                  << " Fy=" << f.pressure.y << " Fz=" << f.pressure.z << " Fvx=" << f.shear.x
                  << " Fvy=" << f.shear.y << " Fvz=" << f.shear.z << '\n';
    }
}
inline void wall_forces(const Mesh3D& m, const vector<Primitive>& cells, Vec motion) {
    report_wall_loads(m, wall_loads(m, [&](int i) -> const Primitive& { return cells[i]; }, motion));
}
} // namespace odw3d
