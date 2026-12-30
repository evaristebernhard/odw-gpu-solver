// Direct tests of the face operator. No CFD time loop.
#include "../odw2d_common.hpp"
#include "../fick_transport_2d.cuh"
#include <cassert>
#include <iostream>

using namespace odw2d;
using Field = std::vector<double>;

static CurvilinearGridHost grid(int nx, int ny, bool mirror, bool skew) {
    CurvilinearGridHost g;
    g.nx = nx;
    g.ny = ny;
    for (int j = 0; j <= ny; ++j) for (int i = 0; i <= nx; ++i) {
        const double x = skew ? 2*i + .37*j + .02*i*j + .03*j*j : i;
        const double y = skew ? .1*i + .92*j + .012*i*i + .003*i*j : j;
        g.x_node.push_back((mirror ? -1. : 1.) * 1e-4 * x);
        g.y_node.push_back(1e-4 * y);
    }
    assert(curvilinear_detail::compute_metrics(g, "test"));
    return g;
}

static void linear(const CurvilinearGridHost& g, const std::vector<fick::Metric>& metrics) {
    Field y(g.area.size());
    for (size_t p = 0; p < y.size(); ++p) y[p] = .15 + 180 * g.xc[p] - 72 * g.yc[p];
    for (int j = 0; j < g.ny; ++j) for (int i = 0; i < g.nx; ++i) {
        const size_t p = size_t(j) * g.nx + i;
        for (int a = 0; a < 2; ++a) {
            if (a ? j + 1 == g.ny : i + 1 == g.nx) continue;
            const auto face = a ? p + g.nx : p + j + 1;
            const double exact = 180 * (a ? g.Sxj[face] : g.Sxi[face]) - 72 * (a ? g.Syj[face] : g.Syi[face]);
            fick::Stencil w(g.nx, g.ny, p, a);
            const double value = w.difference(y.data(), metrics[p].plus[a], nullptr);
            assert(std::abs(value - exact) < 5.e-15);
        }
        assert(metrics[p].stiffness > 0);
    }
}

static Field sample(const MechParams& mp, size_t n, bool neq) {
    Field state(NVAR * n);
    for (size_t p = 0; p < n; ++p) {
        double u[NVAR];
        InflowValues q{101325., 600. + 4.*p, .2, (p%5) ? .4 : 2.8, 340. + p};
        inflow_conserved(mp, q, neq, 15., u);
        for (int k = 0; k < NVAR; ++k) state[k*n + p] = u[k];
    }
    return state;
}

static Field apply(const MechParams& mp, fick::Grid g, const Field& original, bool neq, double dt,
                   bool lts, double le = 0) {
    const size_t n = g.size();
    Field state = original, hints(n, 110.), cache(NVAR*n), local(n);
    for (size_t p = 0; p < n; ++p) {
        local[p] = dt * (1 + p%4);
        fick::prepare(mp, neq, n, p, state.data(), hints.data(), cache.data());
    }
    for (size_t p = 0; p < n; ++p)
        fick::update(g, mp, neq, le, cache.data(), dt, lts ? local.data() : nullptr, p, state.data());
    return state;
}

static void budgets(const MechParams& mp, fick::Grid g, bool neq, double dt, bool lts) {
    const auto n = g.size();
    const auto initial = sample(mp, n, neq);
    const auto result = apply(mp, g, initial, neq, dt, lts);
    assert(initial != result);
    for (int k = 0; k < NVAR; ++k) {
        long double change = 0., scale = 0.;
        for (size_t p = 0; p < n; ++p) {
            const auto a = initial[k*n+p], b = result[k*n+p];
            assert(std::isfinite(b));
            if (k < NS || k == IDX_RHOEV) assert(b >= 0.);
            if (k == IDX_RHOU || k == IDX_RHOV || (!neq && k == IDX_RHOEV)) assert(a == b);
            change += (b-a) * g.area(p);
            scale += std::abs(a) * g.area(p);
        }
        assert(std::abs(change) <= 2.e-14L * scale);
    }
    for (size_t p = 0; p < n; ++p) {
        double total = 0.;
        for (int k = 0; k < NS; ++k) total += result[k*n+p] - initial[k*n+p];
        assert(std::abs(total) < 2.e-15);
    }
}

static void two_cells(const MechParams& mp) {
    constexpr double h = 1e-4, dt = 1e-9;
    const fick::Grid cart{2, 1, h, nullptr, nullptr, nullptr};
    const auto g = grid(2, 1, false, false);
    const auto metric = fick::metrics(g);
    const fick::Grid curved{2, 1, h, g.area.data(), metric.data(), nullptr};
    const auto before = sample(mp, 2, true);
    const auto after = apply(mp, cart, before, true, dt, false, 1.);
    const auto mapped = apply(mp, curved, before, true, dt, false, 1.);
    const double coefficient = dt * sutherland_mu(602.) / (.72 * h*h);
    double rho[2]{};
    for (int k = 0; k < NS; ++k)
        for (int j : {0, 1}) rho[j] += before[k*2+j];
    for (int k = 0; k < NS; ++k) {
        const double change = coefficient * (before[k*2+1] / rho[1] - before[k*2] / rho[0]);
        assert(std::abs((after[k*2]-before[k*2]) - change) < 2e-16);
        assert(std::abs((after[k*2+1]-before[k*2+1]) + change) < 2e-16);
    }
    for (size_t j = 0; j < after.size(); ++j)
        assert(std::abs(after[j]-mapped[j]) < 1e-13 * std::max(1., std::abs(after[j])));
    const int mask[] = {1, 0};
    auto blanked = cart;
    blanked.mask = mask;
    assert(apply(mp, blanked, before, true, dt, false) == before);
}

int main() {
    const auto mp = build_default_wu_case1_mech();
    two_cells(mp);
    for (bool mirror : {false, true}) {
        const auto shape = grid(7, 6, mirror, true);
        const auto metric = fick::metrics(shape);
        linear(shape, metric);
        const fick::Grid g{7, 6, 1e-4, shape.area.data(), metric.data(), nullptr};
        // Deliberately large dt exercises the inventory limiter in isolation.
        for (double dt : {1e-9, 1.})
            for (bool lts : {false, true})
                for (bool neq : {false, true}) budgets(mp, g, neq, dt, lts);
    }
    std::cout << "Fick face geometry, nonnegativity, mass and energy budgets passed\n";
}
