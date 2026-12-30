#pragma once
#include "turb_sst_3d_unstruct.cuh"
#include "odw2d_common.hpp"

namespace odw3d {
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

    void report(const Mesh3D& m, const vector<Primitive>& cells, const MechParams& mp, bool neq,
                double dy) const {
        double cut = coordinate - (axis == 1 ? dy : 0.);
        // Use the interior trace at the lower end of the mesh.
        bool lower =
            std::none_of(m.points.begin(), m.points.end(), [&](Vec v) { return v.axis(axis) < cut; });
        double total = 0, mdot = 0, pressure = 0, pt = 0, mach = 0, mean = 0, variance = 0;
        for (int i = 0; i < m.ncells; ++i) {
            double weight = area(m, i, cut, lower ? -1. : 1.);
            if (!weight) continue;
            const auto& q = cells[i];
            Vec v = q.velocity();
            double speed = norm(v), a = gas(mp, q, neq).a, ma = speed / a;
            double gamma = a * a * q.q[Rho] / q.q[P];
            total += weight;
            mdot += weight * q.q[Rho] * v.axis(axis);
            pressure += weight * q.q[P];
            pt += weight * q.q[P] * pow(1. + 0.5 * (gamma - 1.) * ma * ma, gamma / (gamma - 1.));
            mach += weight * ma;
            double delta = speed - mean;
            mean += delta * weight / total;
            variance += weight * delta * (speed - mean);
        }
        if (!total) throw std::runtime_error("--plane_probe does not intersect mesh: " + name);
        double uniform = mean ? 1. - sqrt(std::max(0., variance / total)) / (2. * mean) : 1.;
        std::cout << "plane_probe=" << name << " axis=" << "xyz"[axis] << " coord=" << coordinate
                  << " area=" << total << " mdot=" << mdot << " p_avg=" << pressure / total
                  << " pt_avg=" << pt / total << " Ma_avg=" << mach / total << " U_unif=" << uniform << '\n';
    }
};

inline void wall_forces(const Mesh3D& m, const vector<Primitive>& cells, Vec motion) {
    struct Forces {
        Vec pressure{}, shear{};
        double area = 0;
    };
    vector<Forces> sums(m.patch_names.size());
    for (int f = 0; f < m.nfaces; ++f) {
        if (m.bc_type[f] != Slip && m.bc_type[f] != NoSlip) continue;
        auto& sum = sums[m.patch[f]];
        int i = m.owner[f];
        const auto& q = cells[i];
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
    for (size_t j = 0; j < sums.size(); ++j) {
        auto& f = sums[j];
        if (!f.area) continue;
        std::cout << "wall_forces patch=" << m.patch_names[j] << " area=" << f.area << " Fx=" << f.pressure.x
                  << " Fy=" << f.pressure.y << " Fz=" << f.pressure.z << " Fvx=" << f.shear.x
                  << " Fvy=" << f.shear.y << " Fvz=" << f.shear.z << '\n';
    }
}
} // namespace odw3d
