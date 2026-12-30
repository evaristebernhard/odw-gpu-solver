#pragma once
#include "inflow_profile.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace odw2d {

#ifdef __CUDACC__
// Two specified centre coordinates select a disk or a cylinder along the
// omitted axis. All three select a ball. Share the exact comparison order
// between host preflight and CUDA, including centres on a radial boundary.
struct RadialRegion {
    double x = 0., y = 0., z = 0., inner = 0., outer = 0.;
    unsigned axes = 0;

    void validate() const {
        if (axes != 3 && axes != 5 && axes != 6 && axes != 7)
            throw std::invalid_argument("--init_box radial regions require two or three of cx,cy,cz");
        if (!(inner >= 0. && inner < outer && std::isnormal(outer*outer) &&
              (inner == 0. || std::isnormal(inner*inner))))
            throw std::invalid_argument("--init_box requires 0 <= rmin < r with representable squared radii");
    }

    __host__ __device__ bool contains(double px, double py, double pz) const {
        if (!axes) return true;
        const double dx = axes & 1 ? px-x : 0.;
        const double dy = axes & 2 ? py-y : 0.;
        const double dz = axes & 4 ? pz-z : 0.;
        const double d2 = ::fma(dx, dx, ::fma(dy, dy, dz*dz));
        return d2 >= inner*inner && d2 < outer*outer;
    }
};
#endif

// Physical coordinates in metres at t = 0. Half-open boxes tile a mesh
// without double ownership at a shared edge, including imported meshes.
struct InitialBox {
    static constexpr double bound = std::numeric_limits<double>::max();
    std::array<double, 3> lo{-bound, -bound, -bound}, hi{bound, bound, bound};
    double p = 0, T = 0, Tv = 0, Mach = -1, phi = -1, theta = 0;
    bool has_theta = false, has_z = false;
#ifdef __CUDACC__
    // Sparse named entries in the command line, dense mechanism order in
    // the normalized input and restart fingerprint. Unlisted species are zero.
    char basis = 0;
    std::array<double, NS> composition{};
    bool has_velocity = false, has_w = false;
    std::array<double, 3> velocity{};
    RadialRegion radial;

    void component(const std::string& key, double value) {
        if (basis && basis != key.front())
            throw std::invalid_argument("--init_box cannot mix X_ and Y_ entries");
        basis = key.front();
        const auto name = key.substr(2);
        for (int s = 0; s < NS; ++s) {
            if (name != SPECIES_NAMES[s]) continue;
            if (value < 0.) throw std::invalid_argument("--init_box negative fraction " + key);
            composition[s] = value;
            return;
        }
        throw std::invalid_argument("--init_box unknown species " + name);
    }
    void mixture(const MechParams& mp, InflowValues q, bool neq, double angle, double* state) const {
        double y[NS], total = 0.;
        for (int s = 0; s < NS; ++s) {
            y[s] = composition[s] * (basis == 'X' ? mp.sp[s].W : 1.);
            total += y[s];
        }
        double gas = 0.;
        for (int s = 0; s < NS; ++s) {
            if (basis == 'X') y[s] /= total;
            gas += y[s]*mp.sp[s].R;
        }
        mixture_inflow_conserved(mp, q, neq, angle, y, gas, state);
    }
#endif

    bool contains(double x, double y, double z) const {
        if (!(x >= lo[0] && x < hi[0] && y >= lo[1] && y < hi[1] && z >= lo[2] && z < hi[2]))
            return false;
#ifdef __CUDACC__
        return radial.contains(x, y, z);
#else
        return true;
#endif
    }

    explicit InitialBox(const std::string& text) {
        auto invalid = [&] {
            throw std::invalid_argument("invalid --init_box '" + text +
                "' (use x=lo:hi,y=lo:hi[,z=lo:hi],p=Pa,T=K,Tv=K,Mach=M,theta=deg,phi=X)");
        };
        auto number = [&](const std::string& s) {
            size_t used = 0;
            double v = 0;
            try { v = std::stod(s, &used); }
            catch (const std::exception&) { invalid(); }
            if (used != s.size() || !std::isfinite(v)) invalid();
            return v;
        };
        std::set<std::string> seen;
        bool state = false;
        for (size_t start = 0;;) {
            auto end = text.find(',', start);
            auto pair = text.substr(start, end - start);
            auto split = pair.find('=');
            if (split == std::string::npos) invalid();
            auto key = pair.substr(0, split);
            auto value = pair.substr(split + 1);
            if (!seen.insert(key).second) invalid();
            if (key == "x" || key == "y" || key == "z") {
                size_t axis = key == "x" ? 0 : key == "y" ? 1 : 2;
                auto colon = value.find(':');
                if (colon == std::string::npos) invalid();
                lo[axis] = number(value.substr(0, colon));
                hi[axis] = number(value.substr(colon + 1));
                if (lo[axis] >= hi[axis]) invalid();
                if (axis == 2) has_z = true;
#ifdef __CUDACC__
            } else if (key == "cx" || key == "cy" || key == "cz" || key == "r" || key == "rmin") {
                const double v = number(value);
                if (key == "cx") { radial.x = v; radial.axes |= 1; }
                else if (key == "cy") { radial.y = v; radial.axes |= 2; }
                else if (key == "cz") { radial.z = v; radial.axes |= 4; has_z = true; }
                else if (key == "r") radial.outer = v;
                else radial.inner = v;
#endif
            } else {
                double v = number(value);
                if (key == "p" && v > 0) p = v;
#ifdef __CUDACC__
                else if (key.rfind("Y_", 0) == 0 || key.rfind("X_", 0) == 0) component(key, v);
                else if (key == "u" || key == "v" || key == "w") {
                    velocity[key == "u" ? 0 : key == "v" ? 1 : 2] = v;
                    has_velocity = true;
                    if (key == "w") has_w = true;
                }
#endif
                else if (key == "T" && v >= 100 && v <= 30000) T = v;
                else if (key == "Tv" && v >= 100 && v <= 30000) Tv = v;
                else if (key == "Mach" && v >= 0) Mach = v;
                else if (key == "phi" && ODW_USE_REDUCED_H2_SOLVER && v >= 0) phi = v;
                else if (key == "theta") { has_theta = true; theta = v; }
                else invalid();
                state = true;
            }
            if (end == std::string::npos) break;
            start = end + 1;
        }
        if (!state) invalid();
#ifdef __CUDACC__
        if (radial.axes || seen.count("r") || seen.count("rmin")) radial.validate();
        if (has_velocity && (Mach >= 0. || has_theta))
            throw std::invalid_argument("--init_box cannot combine u,v,w with Mach or theta");
        if (basis) {
            if (phi >= 0.) throw std::invalid_argument("--init_box cannot combine phi and explicit composition");
            double sum = 0.;
            for (double value : composition) sum += value;
            if (!(sum > 0.) || !std::isfinite(sum))
                throw std::invalid_argument("--init_box fractions require a positive finite sum");
            for (double& value : composition) value /= sum;
        }
#endif
    }
};

struct InitialState {
    double u[NVAR], tv, p, rho;
#ifdef __CUDACC__
    double rhow;
#endif
};

// Prepare one conserved state per box. Validation needs just the centres
// and the same precedence rule used to fill the CUDA arrays.
class InitialField {
    const std::vector<InitialBox>& boxes;
    std::vector<InitialState> states;
    std::vector<std::array<size_t, 2>> cells;

  public:
    InitialField(const std::vector<InitialBox>& b, const MechParams& mp, InflowValues base,
                 bool neq, double theta, int dim) : boxes(b), cells(b.size()) {
        if (boxes.empty()) return;
        auto add = [&](InflowValues q, double angle, [[maybe_unused]] const InitialBox* box) {
            InitialState s{};
#ifdef __CUDACC__
            // Build a quiescent mixture first. Add the complete kinetic
            // energy once, including any signed spanwise velocity.
            if (box && box->has_velocity) {
                if (dim == 2 && box->has_w) throw std::invalid_argument("--init_box w requires a 3D mesh");
                q.Mach = 0.;
                angle = 0.;
            }
            if (box && box->basis) box->mixture(mp, q, neq, angle, s.u);
            else
#endif
                inflow_conserved(mp, q, neq, angle, s.u);
            s.tv = q.Tv > 0 ? q.Tv : q.T;
            s.p = q.p;
            for (int k = 0; k < NS; ++k) s.rho += s.u[k];
#ifdef __CUDACC__
            if (box && box->has_velocity) {
                const auto& v = box->velocity;
                s.u[IDX_RHOU] = s.rho*v[0];
                s.u[IDX_RHOV] = s.rho*v[1];
                s.rhow = s.rho*v[2];
                const double kinetic = .5*s.rho*(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]);
                s.u[IDX_RHOE] += kinetic;
                if (!std::isfinite(s.rhow) || !std::isfinite(kinetic) ||
                    !std::isfinite(s.u[IDX_RHOU]*s.u[IDX_RHOU] + s.u[IDX_RHOV]*s.u[IDX_RHOV] + s.rhow*s.rhow))
                    throw std::invalid_argument("nonphysical --init_box velocity");
            }
#endif
            if (!std::isfinite(s.rho) || s.rho <= 0 ||
                !std::all_of(s.u, s.u + NVAR, [](double v) { return std::isfinite(v); }))
                throw std::invalid_argument("nonphysical --init_box state");
            states.push_back(s);
        };
        add(base, theta, nullptr);
        for (const auto& box : boxes) {
            if (dim == 2 && box.has_z) throw std::invalid_argument("--init_box z requires a 3D mesh");
            InflowValues q = base;
            if (box.p > 0) q.p = box.p;
            if (box.T > 0) q.T = box.T;
            if (box.Tv > 0) q.Tv = box.Tv;
            if (box.Mach >= 0) q.Mach = box.Mach;
            if (box.phi >= 0) q.phi = box.phi;
            add(q, box.has_theta ? box.theta : theta, &box);
        }
    }
    bool active() const { return !boxes.empty(); }
#ifdef __CUDACC__
    const InitialState& region_state(size_t i) const { return states.at(i+1); }
    void selected(size_t i, bool foreground, size_t count) { cells.at(i)[foreground] = count; }
#endif
    const InitialState& sample(double x, double y, double z, bool foreground) {
        // Later boxes take priority. Each starts from the uniform inlet.
        for (size_t i = boxes.size(); i > 0; --i)
            if (boxes[i - 1].contains(x, y, z)) {
                ++cells[i - 1][foreground];
                return states[i];
            }
        return states[0];
    }
    void report() const {
        for (size_t i = 0; i < cells.size(); ++i) {
            const auto& n = cells[i];
            if (!n[0] && !n[1])
                throw std::invalid_argument("--init_box " + std::to_string(i + 1) +
                                            " selects no cell centres after overlap resolution");
            std::cout << "init_box=" << i + 1 << " bg_cells=" << n[0] << " fg_cells=" << n[1] << '\n';
        }
    }
};

template <class T>
inline void copy_initial(T* dest, const T* src, size_t n) {
#ifdef __CUDACC__
    auto err = cudaMemcpy(dest, src, n * sizeof(T), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#else
    std::copy_n(src, n, dest);
#endif
}

// Bounded host staging avoids a second full-size copy of a large GPU field.
// The dry run traverses the same centres and performs no copies.
template<class Centre>
inline void apply_boxes_2d(InitialField& field, size_t n, bool fg, bool dry,
                           double* u, double* tv, double* peak, Centre centre) {
    if (!field.active()) return;
    const size_t batch = std::min<size_t>(n, 16384);
    std::vector<double> buf(dry ? 0 : batch * (NVAR + 2));
    for (size_t start = 0; start < n; start += batch) {
        const auto count = std::min(batch, n - start);
        for (size_t i = 0; i < count; ++i) {
            double x, y;
            centre(start + i, x, y);
            const auto& state = field.sample(x, y, 0., fg);
            if (dry) continue;
            for (int k = 0; k < NVAR; ++k) buf[k * batch + i] = state.u[k];
            buf[NVAR * batch + i] = state.tv;
            buf[(NVAR + 1) * batch + i] = state.p;
        }
        if (dry) continue;
        for (int k = 0; k < NVAR; ++k) copy_initial(u + n * k + start, buf.data() + batch * k, count);
        copy_initial(tv + start, buf.data() + batch * NVAR, count);
        copy_initial(peak + start, buf.data() + batch * (NVAR + 1), count);
    }
}

} // namespace odw2d
