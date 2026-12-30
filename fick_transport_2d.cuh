#pragma once
#include "curvilinear_grid.cuh"
#include "diffusion_fick.cuh"
#include <stdexcept>

namespace odw2d::fick {

// Positive i and j faces are shared by adjacent cells. Coefficients map
// differences of cell averages to grad(Y) dot S, including the edge length.
struct Face {
    double normal, transverse;
};
struct Metric {
    Face plus[2]{};
    double stiffness = 0;
};

struct Stencil {
    std::size_t a, b, lo, hi;
    ODW_HD Stencil(int nx, int ny, std::size_t start, int axis)
        : a(start), b(a + (axis ? nx : 1)) {
        const int pos = axis ? int(a % nx) : int(a / nx);
        const int count = axis ? nx : ny;
        const int stride = axis ? 1 : nx;
        lo = pos > 0 ? a - stride : a;
        hi = pos + 1 < count ? a + stride : a;
    }
    ODW_HD double difference(const double* y, Face f, const int* mask) const {
        const double along = f.normal * (y[b] - y[a]);
        if (f.transverse == 0.) return along;
        const auto stride = b - a;
        if (mask && (!mask[lo] || !mask[hi] || !mask[lo + stride] || !mask[hi + stride])) return along;
        return along + f.transverse * ((y[hi] - y[lo]) + (y[hi + stride] - y[lo + stride]));
    }
};

// Decompose S = alpha*(xc_b-xc_a) + beta*(xt_hi-xt_lo). The transverse
// points are midpoints of center pairs on the neighboring rows. This
// reproduces affine fields on skew quadrilaterals, including edge stencils.
inline std::vector<Metric> metrics(const CurvilinearGridHost& g) {
    using curvilinear_detail::Point;
    using curvilinear_detail::cross;
    const int nx = g.nx, ny = g.ny;
    std::vector<Metric> result(g.area.size());
    auto center = [&](std::size_t c) -> Point { return {g.xc[c], g.yc[c]}; };
    for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
        const std::size_t p = std::size_t(j) * nx + i;
        for (int axis = 0; axis < 2; ++axis) {
            if (axis ? j + 1 == ny : i + 1 == nx) continue;
            const Stencil w(nx, ny, p, axis);
            const auto f = axis ? p + nx : std::size_t(j) * (nx + 1) + i + 1;
            const Point S = axis ? Point{g.Sxj[f], g.Syj[f]} : Point{g.Sxi[f], g.Syi[f]};
            const Point d = center(w.b) - center(w.a);
            const double dot = S.x*d.x + S.y*d.y;
            if (!(dot > 0)) throw std::invalid_argument("Plot3D Fick face has nonpositive center spacing");
            Face face{};
            if (w.lo == w.hi) {
                // One cell in the transverse direction. Assume zero tangential gradient.
                face.normal = (S.x*S.x + S.y*S.y) / dot;
            } else {
                auto t1 = center(w.hi) - center(w.lo);
                auto t2 = center(w.hi + (w.b-w.a)) - center(w.lo + (w.b-w.a));
                Point t{.5*(t1.x+t2.x), .5*(t1.y+t2.y)};
                const double det = cross(d, t);
                if (std::abs(det) <= 1e-12 * std::hypot(d.x, d.y) * std::hypot(t.x, t.y))
                    throw std::invalid_argument("Plot3D Fick face has degenerate transverse stencil");
                face.normal = cross(S, t) / det;
                face.transverse = .5 * cross(d, S) / det;
                if (std::abs(face.transverse) < 1e-14 * face.normal) face.transverse = 0.;
            }
            const double bound = face.normal + 4 * std::abs(face.transverse);
            if (!(face.normal > 0) || !std::isfinite(bound))
                throw std::invalid_argument("invalid Plot3D Fick diffusion metric");
            result[p].plus[axis] = face;
            for (auto id : {w.a, w.b}) result[id].stiffness += bound / g.area[id];
        }
    }
    return result;
}

struct Grid {
    int nx, ny;
    double dx;
    const double* areas;
    const Metric* geometry;
    const int* mask;
    ODW_HD std::size_t size() const { return std::size_t(nx) * ny; }
    ODW_HD double area(std::size_t p) const { return areas ? areas[p] : dx * dx; }
};

// Cache the state in the spare RK buffer. Every flux reads only the
// immutable cache, so each thread can update its own conserved cell in place.
constexpr int density = NS, temperature = NS + 1, vibration = NS + 2, vib_energy = NS + 3;
static_assert(vib_energy + 1 == NVAR);
ODW_HD void prepare(const MechParams& mp, bool neq, std::size_t n, std::size_t p,
                    const double* u, const double* hints, double* cache) {
    double q[NVAR], y[NS], T, Tv, rho = 0;
    for (int k = 0; k < NVAR; ++k) q[k] = u[k*n + p];
    fast_cell_Y_T(mp, q, hints[p], neq, y, T, Tv);
    for (int k = 0; k < NS; ++k) {
        cache[k*n + p] = y[k];
        rho += fmax(q[k], 0.);
    }
    cache[density*n + p] = rho;
    cache[temperature*n + p] = T;
    cache[vibration*n + p] = Tv;
    cache[vib_energy*n + p] = q[IDX_RHOEV];
}

struct Change {
    double species[NS]{}, energy = 0, ev = 0;
};

// Both cells evaluate the face in exactly the same order. A positive rate
// is into a from b. The correction velocity cancels net diffusive mass.
// An outgoing transfer can use at most a quarter of its donor's inventory,
// leaving room for the other three faces. Limit all components together so
// that species and their energy cross the face consistently.
ODW_HD void contribute(Grid g, const MechParams& mp, bool neq, double le, const double* cache,
                        double dt, const double* local, int axis, std::size_t a, int sign, Change& du) {
    const Stencil w(g.nx, g.ny, a, axis);
    const auto n = g.size(), b = w.b;
    if (g.mask && (!g.mask[a] || !g.mask[b])) return;
    const Face f = g.geometry ? g.geometry[a].plus[axis] : Face{1., 0.};
    const double Tf = .5 * (cache[temperature*n + a] + cache[temperature*n + b]);
    const double Tvf = neq ? .5 * (cache[vibration*n + a] + cache[vibration*n + b]) : Tf;
    const double mu = sutherland_mu(Tf) / .72;
    const double va = g.area(a), vb = g.area(b);
    const double ma = va * cache[density*n + a], mb = vb * cache[density*n + b];
    double rates[NS], sum = 0;
    #pragma unroll 1
    for (int k = 0; k < NS; ++k) {
        const auto* y = cache + k*n;
        rates[k] = (y[a] > 0 || y[b] > 0) ? mu * w.difference(y, f, g.mask) / species_lewis(k, le) : 0.;
        sum += rates[k];
    }
    double interval = local ? fmin(local[a], local[b]) : dt;
    double energy = 0, ev = 0;
    #pragma unroll 1
    for (int k = 0; k < NS; ++k) {
        const auto* y = cache + k*n;
        const double rate = rates[k] -= .5 * (y[a] + y[b]) * sum;
        if (!rate) continue;
        const double available = rate > 0 ? mb * y[b] : ma * y[a];
        interval = fmin(interval, .25 * available / fabs(rate));
        const auto& sp = mp.sp[k];
        const double vibr = species_ev(sp, Tvf);
        energy += ((sp.cv_tr + sp.R) * Tf + sp.hf0 + vibr) * rate;
        if (neq) ev += vibr * rate;
    }
    if (ev) {
        const double available = ev > 0 ? vb * cache[vib_energy*n + b] : va * cache[vib_energy*n + a];
        interval = fmin(interval, .25 * fmax(0., available) / fabs(ev));
    }
    const double scale = sign * interval;
    for (int k = 0; k < NS; ++k) du.species[k] += scale * rates[k];
    du.energy += scale * energy;
    du.ev += scale * ev;
}

ODW_HD void update(Grid g, const MechParams& mp, bool neq, double le, const double* cache,
                   double dt, const double* local, std::size_t p, double* u) {
    if (g.mask && g.mask[p] != 1) return;
    const int i = int(p % g.nx), j = int(p / g.nx);
    Change du{};
    if (i + 1 < g.nx) contribute(g, mp, neq, le, cache, dt, local, 0, p, 1, du);
    if (i > 0) contribute(g, mp, neq, le, cache, dt, local, 0, p - 1, -1, du);
    if (j + 1 < g.ny) contribute(g, mp, neq, le, cache, dt, local, 1, p, 1, du);
    if (j > 0) contribute(g, mp, neq, le, cache, dt, local, 1, p - g.nx, -1, du);
    const auto n = g.size();
    const double inv = 1. / g.area(p);
    for (int k = 0; k < NS; ++k) {
        auto& value = u[k*n + p];
        value += inv * du.species[k];
        if (value < 0) value = 0;
    }
    u[IDX_RHOE*n + p] += inv * du.energy;
    if (neq) {
        auto& value = u[IDX_RHOEV*n + p];
        value += inv * du.ev;
        if (value < 0) value = 0;
    }
}

} // namespace odw2d::fick
