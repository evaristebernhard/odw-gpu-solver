#pragma once

// Host-side geometric diagnostics. Count all cells of each block, including
// overset holes, and only compare cells sharing an interior face of that block.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mesh_quality {
struct Limits {
    bool report = false;
    double min_h = 0, angle = 180, ratio = std::numeric_limits<double>::infinity();
    bool enforce = false;

    bool enabled() const { return report || enforce; }

    bool parse(const std::string& key, const std::string& value) {
        if (key == "--mesh_quality") {
            if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
            report = value == "1";
        } else if (key == "--min_cell_h" || key == "--max_nonorth_deg" || key == "--max_cell_ratio") {
            std::size_t used;
            const double x = std::stod(value, &used);
            if (used != value.size() || !std::isfinite(x))
                throw std::invalid_argument(key + " expects a finite number");
            if (key == "--min_cell_h") {
                if (x <= 0) throw std::invalid_argument(key + " expects a positive length in metres");
                min_h = x;
            } else if (key == "--max_nonorth_deg") {
                if (x < 0 || x > 180) throw std::invalid_argument(key + " expects an angle in [0,180]");
                angle = x;
            } else {
                if (x < 1) throw std::invalid_argument(key + " expects a ratio >= 1");
                ratio = x;
            }
            enforce = true;
        } else return false;
        return true;
    }
};

struct Pair {
    double value;
    std::int64_t owner = -1, neighbour = -1;
    void observe(double x, std::int64_t a, std::int64_t b) {
        if (!std::isfinite(x)) throw std::runtime_error("invalid face metric at cell " + std::to_string(a));
        if (owner < 0 || x > value) *this = {x, a, b};
    }
};

struct Metrics {
    int dimension;
    std::size_t cells = 0, boundary = 0, interior = 0;
    double total = 0, smallest = 0, largest = 0, min_h = 0, closure = 0;
    std::int64_t min_h_cell = -1, closure_cell = -1;
    Pair angle{0}, ratio{1};

    void observe_cell(std::int64_t c, double measure, double h, double residual) {
        if (!(measure > 0 && h > 0 && residual >= 0) ||
            !std::isfinite(measure) || !std::isfinite(h) || !std::isfinite(residual))
            throw std::runtime_error("invalid mesh quality at cell " + std::to_string(c));
        if (!cells || measure < smallest) smallest = measure;
        largest = std::max(largest, measure);
        if (!cells || h < min_h) { min_h = h; min_h_cell = c; }
        if (!cells || residual > closure) { closure = residual; closure_cell = c; }
        total += measure;
        ++cells;
    }

    // atan2 retains the sign of the normal projection, including angles over
    // 90 degrees, and avoids loss of precision near orthogonality.
    void observe_face(std::int64_t a, std::int64_t b, double va, double vb,
                      double sx, double sy, double sz, double dx, double dy, double dz) {
        double cross = std::hypot(sy*dz - sz*dy, sz*dx - sx*dz, sx*dy - sy*dx);
        double dot = sx*dx + sy*dy + sz*dz;
        if (!std::isfinite(dot) || !std::isfinite(cross) || (dot == 0 && cross == 0))
            throw std::runtime_error("degenerate interior face at cell " + std::to_string(a));
        angle.observe(std::atan2(cross, dot) * (180.0 / std::acos(-1.0)), a, b);
        ratio.observe(std::max(va, vb) / std::min(va, vb), a, b);
        ++interior;
    }

    std::string json(const char* grid) const {
        if (!cells || !std::isfinite(total)) throw std::runtime_error("empty or overflowing mesh");
        std::ostringstream out;
        out << std::setprecision(17) << "{\"grid\":" << std::quoted(grid)
            << ",\"dimension\":" << dimension << ",\"cells\":" << cells
            << ",\"boundary_faces\":" << boundary << ",\"interior_faces\":" << interior
            << ",\"total_measure\":" << total << ",\"min_measure\":" << smallest
            << ",\"max_measure\":" << largest << ",\"min_h_m\":" << min_h
            << ",\"min_h_cell\":" << min_h_cell << ",\"max_closure_rel\":" << closure
            << ",\"max_closure_cell\":" << closure_cell
            << ",\"max_nonorth_deg\":" << angle.value << ",\"max_nonorth_owner\":" << angle.owner
            << ",\"max_nonorth_neighbour\":" << angle.neighbour
            << ",\"max_cell_ratio\":" << ratio.value << ",\"max_ratio_owner\":" << ratio.owner
            << ",\"max_ratio_neighbour\":" << ratio.neighbour << "}";
        return out.str();
    }

    void check(const char* grid, const Limits& limits) const {
        // Allow round-off when an analytically uniform/skew grid sits on a limit.
        constexpr double tol = 1.e-12;
        std::ostringstream msg;
        msg << std::setprecision(17) << "mesh quality grid=" << grid;
        if (min_h < limits.min_h * (1 - tol))
            msg << " --min_cell_h=" << limits.min_h << " actual=" << min_h << " cell=" << min_h_cell;
        else if (angle.value > limits.angle + 1.e-10)
            msg << " --max_nonorth_deg=" << limits.angle << " actual=" << angle.value
                << " owner=" << angle.owner << " neighbour=" << angle.neighbour;
        else if (ratio.value * (1 - tol) > limits.ratio)
            msg << " --max_cell_ratio=" << limits.ratio << " actual=" << ratio.value
                << " owner=" << ratio.owner << " neighbour=" << ratio.neighbour;
        else return;
        throw std::invalid_argument(msg.str());
    }
};

// Uniform grids (including rigidly rotated foreground grids) need no scan.
inline Metrics uniform(std::size_t nx, std::size_t ny, double dx) {
    Metrics q{2};
    q.observe_cell(0, dx*dx, dx, 0);
    q.cells = nx*ny;
    q.total *= q.cells;
    q.interior = (nx - 1)*ny + (ny - 1)*nx;
    q.boundary = 2*(nx+ny);
    if (q.interior) {
        q.angle.observe(0, 0, 1);
        q.ratio.observe(1, 0, 1);
    }
    return q;
}

template<class Grid>
Metrics structured(const Grid& g, std::size_t nx, std::size_t ny, double dx) {
    if (g.area.empty()) return uniform(nx, ny, dx);
    Metrics q{2};
    q.boundary = 2*(nx+ny);
    for (std::size_t j = 0; j < ny; ++j)
        for (std::size_t i = 0; i < nx; ++i) {
            const auto a = j*nx+i, left = a+j, right = left+1, top = a+nx;
            const double sx = g.Sxi[right]-g.Sxi[left] + g.Sxj[top]-g.Sxj[a];
            const double sy = g.Syi[right]-g.Syi[left] + g.Syj[top]-g.Syj[a];
            const double perimeter = g.Lxi[left]+g.Lxi[right]+g.Lyj[a]+g.Lyj[top];
            q.observe_cell(a, g.area[a], g.h_min[a], std::hypot(sx, sy)/perimeter);
            auto face = [&](std::size_t b, double x, double y) {
                q.observe_face(a, b, g.area[a], g.area[b], x, y, 0, g.xc[b]-g.xc[a], g.yc[b]-g.yc[a], 0);
            };
            if (i+1 < nx) face(a+1, g.Sxi[right], g.Syi[right]);
            if (j+1 < ny) face(top, g.Sxj[top], g.Syj[top]);
        }
    return q;
}

template<class Mesh>
Metrics unstructured(const Mesh& m) {
    Metrics q{3};
    for (int c = 0; c < m.ncells; ++c) {
        double x = 0, y = 0, z = 0, surface = 0;
        for (int k = m.cell_face_off[c]; k < m.cell_face_off[c+1]; ++k) {
            const int f = m.cell_face_idx[k], sign = m.cell_face_sign[k];
            x += sign*m.Sfx[f];
            y += sign*m.Sfy[f];
            z += sign*m.Sfz[f];
            surface += m.Sf[f];
        }
        q.observe_cell(c, m.V[c], m.h_min[c], std::hypot(x, y, z)/surface);
    }
    for (int f = 0; f < m.nfaces; ++f) {
        const int a = m.owner[f], b = m.neighbour[f];
        if (b < 0) { ++q.boundary; continue; }
        q.observe_face(a, b, m.V[a], m.V[b], m.Sfx[f], m.Sfy[f], m.Sfz[f],
                       m.xc[b]-m.xc[a], m.yc[b]-m.yc[a], m.span.dz(f, m.zc[a], m.zc[b]));
    }
    return q;
}

struct Reports {
    std::string entries;
    void add(const char* grid, const Metrics& q, const Limits& limits) {
        const std::string entry = q.json(grid);
        std::cout << "mesh_quality=" << entry << std::endl;
        q.check(grid, limits);
        if (!entries.empty()) entries += ", ";
        entries += entry;
    }
};
} // namespace mesh_quality
