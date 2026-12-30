// Run from the solver directory. See ODW3D.md for build instructions.
#include "../solver_3d_unstruct.hpp"
#include <cassert>
using namespace odw3d;

static void close_enough(double a, double b) {
    assert(std::abs(a - b) <= 1.e-11 * std::max(1., std::abs(b)));
}

static void profiles() {
    SimConfig cfg;
    auto base = base_inflow(cfg);
    InflowProfile p;
    assert(!p.active());
    p.phi0 = 1.2;
    p.phi1 = 0.6;
    p.T0 = 300;
    p.T1 = 500;
    p.M0 = 8;
    p.M1 = 6;
    p.delta = cfg.Ly / 2;
    p.wave = Wave::Sin;
    p.amp = {0.2, 0.1, -0.2, 0.25};
    auto q = p.sample(cfg.Ly / 4, 0.25 / p.freq, cfg.Ly, base);
    close_enough(q.p, base.p * 1.2);
    close_enough(q.T, 385.);
    close_enough(q.Tv, q.T);
    close_enough(q.Mach, 7.5 * pow(0.5, 1. / 7) * 0.8);
    close_enough(q.phi, 1.05 * 1.25);
    close_enough(p.sample(-1, 0, cfg.Ly, base).Mach, 8 * pow(0.05, 1. / 7));
    close_enough(p.sample(1, 0, cfg.Ly, base).phi, 0.6);
    p.wave = Wave::Step;
    close_enough(p.sample(0, p.step - 1e-12, cfg.Ly, base).p, base.p);
    close_enough(p.sample(0, p.step, cfg.Ly, base).p, base.p * 1.2);
    p.wave = Wave::Pulse;
    close_enough(p.sample(0, p.step + p.width, cfg.Ly, base).p, base.p * (1 + 0.2 * exp(-0.5)));

    InflowPoint points[] = {{0, base}, {2, {110000, 400, 6, 0.8}}, {3, {120000, 500, 5, 0.6}}};
    p = {};
    p.count = 3;
    p.points = points;
    close_enough(p.sample(2.5, 0, cfg.Ly, base).phi, 0.7);
    p.time_series = true;
    close_enough(p.sample(0, 2.5, cfg.Ly, base).T, 450);
    close_enough(p.lookup(-1).p, base.p);
    close_enough(p.lookup(4).Mach, 5);
    base.Tv = 1200;
    close_enough(p.sample(0, 2.5, cfg.Ly, base).Tv, 1200);
    points[1].value.Tv = 800;
    points[2].value.Tv = 1000;
    close_enough(p.sample(0, 2.5, cfg.Ly, base).Tv, 900);
    p.Tv0 = 400;
    p.Tv1 = 800;
    p.wave = Wave::Step;
    p.amp.Tv = 0.1;
    close_enough(p.sample(cfg.Ly / 2, p.step, cfg.Ly, base).Tv, 660);

    auto mp = build_default_wu_case1_mech();
    q.Tv = 1200;
    for (bool neq : {false, true}) {
        double u[NVAR], rho, y[NS], vx, vy, pressure, t = q.T, tv = q.Tv, sound;
        inflow_conserved(mp, q, neq, cfg.theta_deg, u);
        conserved_to_primitive(mp, u, neq, rho, y, vx, vy, pressure, t, tv, sound);
        close_enough(pressure, q.p);
        close_enough(t, q.T);
        close_enough(tv, neq ? q.Tv : q.T);
        close_enough(u[IDX_RHOEV], rho * mixture_ev(mp, y, tv));
        close_enough(std::hypot(vx, vy) / sound, q.Mach);
        close_enough(y[0] * mp.sp[2].W / (2 * y[2] * mp.sp[0].W), q.phi);
    }
}

static void geometry() {
    auto m = make_mesh_3d(3, 2, 2, 3., 2., 2., true, true);
    assert(m.ncells == 60 && m.nfaces == 152);
    for (int c = 0; c < m.ncells; ++c) {
        close_enough(m.V[c], c % 5 == 0 ? 1. / 3 : 1. / 6);
        close_enough(m.y_wall[c], m.yc[c]);
        assert(m.cell_face_off[c + 1] - m.cell_face_off[c] == 4);
        Vec x{m.xc[c], m.yc[c], m.zc[c]};
        for (int j = m.cell_face_off[c]; j < m.cell_face_off[c + 1]; ++j) {
            int f = m.cell_face_idx[j], s = m.cell_face_sign[j];
            Vec area{m.Sfx[f], m.Sfy[f], m.Sfz[f]}, face{m.xf[f], m.yf[f], m.zf[f]};
            assert(dot(face - x, area) * s > 0);
            assert((s == 1 ? m.owner[f] : m.neighbour[f]) == c);
        }
    }
    auto mixed = read_gmsh_3d("tests/odw3d_mixed.msh", true);
    assert(mixed.ncells == 4 && mixed.nfaces == 17);
    double vol[] = {1., 1. / 3, 1. / 6, 0.5};
    for (int i = 0; i < 4; ++i)
        close_enough(mixed.V[i], vol[i]);
    assert(mixed.bc_type[2] == Inflow);
    TecplotMesh fe(mixed);
    assert(!fe.tets && fe.cells.size() == 4);
    for (int i = 0; i < 4; ++i) {
        auto ids = fe.cells[i].nodes;
        std::sort(ids.begin(), ids.end());
        assert(std::unique(ids.begin(), ids.end()) - ids.begin() == mixed.vtk_off[i+1] - mixed.vtk_off[i]);
    }
    auto box = make_mesh_3d(3, 3, 3, 1., 2., 3., false, false);
    output::Data data(box.ncells, true, true, nullptr);
    for (int i = 0; i < box.ncells; ++i)
        data.rows[i][output::Density] = 3 * box.xc[i] + 4 * box.yc[i] - 12 * box.zc[i];
    for (int i = 0; i < box.ncells; ++i)
        assert(std::abs(schlieren(box, i, data) - 13) < 1.e-7);
}

static void overset() {
    using overset_detail::center;
    mesh_detail::Walls walls;
    Mesh3D bg = make_mesh_3d(10, 8, 4, 10., 8., 4., true, true, &walls);
    Overset3DConfig cfg;
    cfg.origin = {2., 1., 0.5};
    cfg.lx = 5.;
    cfg.ly = cfg.lz = 3.;
    cfg.dx = 0.5;
    cfg.nz = 3;
    Overset3D ov;
    ov.build(cfg, bg, 4, walls);
    const auto& fg = ov.fg;
    assert(fg.ncells == 10 * 6 * 3 && ov.fg_donors.size() == 28 * 3);
    assert(!ov.bg_donors.empty());
    for (int c = 0; c < fg.ncells; ++c) {
        int i = c % 10, j = c / 10 % 6;
        assert((ov.fg_iblank[c] == Fringe) == (i == 0 || i == 9 || j == 0 || j == 5));
        close_enough(fg.y_wall[c], fg.yc[c]);
    }
    // Compare the spatial hash against exhaustive 3D search on the tetrahedra.
    for (const auto& row : ov.fg_donors) {
        Vec x = center(fg, row.receptor);
        vector<std::pair<double, int>> distances;
        for (int c = 0; c < bg.ncells; ++c)
            if (ov.bg_iblank[c] == Active) {
                Vec d = center(bg, c) - x;
                distances.emplace_back(dot(d, d), c);
            }
        std::partial_sort(distances.begin(), distances.begin() + 4, distances.end());
        double sum = 0.;
        for (int j = 0; j < 4; ++j) {
            assert(row.idx[j] == distances[j].second);
            sum += 1. / sqrt(distances[j].first);
        }
        for (int j = 0; j < 4; ++j)
            close_enough(row.w[j], 1. / (sum * sqrt(distances[j].first)));
    }
    // A linear field must survive the rotated inverse mapping in all components.
    vector<State> u(fg.ncells), result(bg.ncells);
    vector<Pair> kw(fg.ncells), out_kw(bg.ncells);
    vector<double> tv(fg.ncells), out_tv(bg.ncells);
    for (int c = 0; c < fg.ncells; ++c) {
        double value = fg.xc[c] + 2 * fg.yc[c] + 3 * fg.zc[c];
        for (int j = 0; j < NVAR3D; ++j)
            u[c].u[j] = value + j;
        kw[c] = {value, 2 * value};
        tv[c] = value + 300;
    }
    exchange3d(ov.bg_donors.data(), int(ov.bg_donors.size()), {u.data(), kw.data(), tv.data()},
               {result.data(), out_kw.data(), out_tv.data()}, true);
    for (int c = 0; c < bg.ncells; ++c) {
        if (ov.bg_iblank[c] == Active) {
            assert(out_tv[c] == 0.);
            continue;
        }
        assert(bg.zc[c] >= 0.5 && bg.zc[c] <= 3.5);
        double value = bg.xc[c] + 2 * bg.yc[c] + 3 * std::clamp(bg.zc[c], 1., 3.);
        for (int j = 0; j < NVAR3D; ++j)
            close_enough(result[c].u[j], value + j);
        close_enough(out_kw[c].k, value);
        close_enough(out_kw[c].w, 2 * value);
        close_enough(out_tv[c], value + 300);
    }
}

static void physics() {
    MechParams mp = build_default_wu_case1_mech();
    SimConfig s;
    s.T1 = 2300.;
    s.Ma1 = 0.2;
    double inlet[NVAR];
    compute_inflow_conserved(mp, s, inlet);
    State state{};
    std::copy_n(inlet, IDX_RHOE, state.u);
    state.u[IDX3_RHOW] = 0.75 * inlet[IDX_RHOV];
    state.u[IDX3_RHOV] = 0.5 * inlet[IDX_RHOV];
    double rho = std::accumulate(inlet, inlet + NS, 0.);
    state.u[IDX3_RHOE] =
        inlet[IDX_RHOE] +
        (state.u[IDX3_RHOW] * state.u[IDX3_RHOW] + state.u[IDX3_RHOV] * state.u[IDX3_RHOV] - inlet[IDX_RHOV] * inlet[IDX_RHOV]) / (2 * rho);
    state.u[IDX3_RHOEV] = inlet[IDX_RHOEV];
    double tv = s.T1, a;
    auto q = decode(mp, state, {}, true, tv, a);
    close_enough(q.q[Temp], s.T1);
    // A uniform flow gives the exact physical ALE flux on any oblique plane.
    Vec n{2. / 3, 1. / 3, -2. / 3}, grid{21., 7., -11.};
    State flux;
    double mass = hllc(mp, true, q, q, n, grid, flux);
    double rel = dot(q.velocity() - grid, n);
    close_enough(mass, rho * rel);
    for (int j = 0; j < NVAR3D; ++j) {
        double f = state.u[j] * rel;
        if (j >= IDX3_RHOU && j <= IDX3_RHOW)
            f += s.p1 * n.axis(j - IDX3_RHOU);
        if (j == IDX3_RHOE)
            f += s.p1 * dot(q.velocity(), n);
        close_enough(flux.u[j], f);
    }
    // Compare a 3D source update with a direct call to the original 0D functions.
    WuVtTableHost vt;
    vt.build(mp);
    Step d{};
    int bad = 0, count = 0, stiff;
    double rem;
    float tau = mixing_time(omega_in, 0.1);
    assert(tau == float(0.1 / (0.09 * omega_in)));
    d.mp = &mp;
    d.neq = true;
    d.vt = &vt.meta;
    d.table = vt.table.data();
    d.taum = &tau;
    d.kmin = 0.05f;
    d.tv = &tv;
    d.dt = 1e-8;
    d.bad = &bad;
    d.count = &count;
    d.stiff = &stiff;
    d.remaining = &rem;
    d.next.u = &state;
    State old = state;
    double u[NVAR], hint = tv;
    pack_chem(old.u, u);
    advance_vt_cell_v4(mp, vt.meta, vt.table.data(), u, d.dt, hint);
    double left = d.dt;
    for (int i = 0; i < 16 && left > 1.e-18; ++i)
        left = advance_chem_single_substep(mp, u, left, true, i == 15, hint, tau, d.kmin);
    execute<Task::Tier1>(d, 0);
    execute<Task::Tier2>(d, 0);
    assert(!bad);
    for (int j = 0; j < NS; ++j)
        assert(state.u[j] == u[j]);
    assert(state.u[IDX3_RHOEV] == u[IDX_RHOEV]);
    for (int j = IDX3_RHOU; j <= IDX3_RHOE; ++j)
        assert(state.u[j] == old.u[j]);

    // A rejected linear solve must not be reported as a completed source step.
    // Poison a coefficient in the test copy of the mechanism only.
    state = old;
    pack_chem(old.u, u);
    double original[NVAR];
    std::copy_n(u, NVAR, original);
    mp.rx[0].A = std::numeric_limits<double>::quiet_NaN();
    assert(advance_chem_single_substep(mp, u, d.dt, true, false, hint) < 0.);
    assert(std::equal(u, u + NVAR, original));
    count = bad = 0;
    execute<Task::Tier1>(d, 0);
    assert(bad == 1 && count == 0);
    assert(std::equal(state.u, state.u + NVAR3D, old.u));
}
static void donor_limit() {
    Cell cell{};
    Grid grid{};
    grid.cell = &cell;
    Primitive q{};
    q.q[Rho] = q.q[P] = 1.;
    q.q[Y0] = 0.01;
    q.q[Y0 + 1] = 0.99;
    Grad grad{};
    grad.phi[Y0] = grad.phi[Y0 + 1] = 1.;
    grad.raw[Y0].x = 0.01;
    grad.raw[Y0 + 1].x = -0.2;
    auto face = reconstruct(0, {1., 0., 0.}, grid, &q, &grad, true);
    close_enough(face.q[Y0], 0.02);
    close_enough(face.q[Y0] + face.q[Y0 + 1], 1.);
}

static void vibrational_inverse() {
    const auto mp = build_default_wu_case1_mech();
    // Span both temperature limits and very different oscillator mixtures.
    for (int mixture : {-1, 0, 2, 5, 8}) {
        double y[NS]{};
        if (mixture < 0) {
            y[0] = .03;
            y[2] = .22;
            y[8] = .75;
        } else {
            y[mixture] = 1.;
        }
        float weights[NS];
        for (int s = 0; s < NS; ++s) weights[s] = float(y[s] * mp.sp[s].R);
        for (double tv : {100., 101., 120., 150., 200., 300., 500., 1450., 10000., 29800., 30000.}) {
            const double energy = mixture_ev(mp, y, tv);
            assert(energy > 0.);
            for (double guess : {0., 100., 240., 1000., 4000., 30000.}) {
                const double t64 = invert_Tv(mp, y, energy, guess);
                const float t32 = invert_vibrational_energy(mp, weights, float(energy), float(guess), 800.f);
                assert(std::abs(t64 - tv) < 1e-9 * tv);
                assert(std::abs(t32 - tv) < 8e-6 * tv);
            }
        }
    }
    double y[NS]{};
    y[1] = 1.; // atomic H has no vibrational modes
    assert(invert_Tv(mp, y, 0., 300., 750.) == 750.);
}

static void mechanism_identity() {
    SimConfig cfg;
    auto mp = build_default_wu_case1_mech();
    auto digest = [&]() {
        restart::Inputs inputs;
        inputs.common(cfg, mp);
        return inputs.mechanism.value;
    };
    const auto initial = digest();
    const auto rate = mp.rx[0].A;
    mp.rx[0].A *= 1.01;
    assert(digest() != initial);
    mp.rx[0].A = rate;
    assert(digest() == initial);
    mp.sp[0].nasa_hi[3] += 1.e-12;
    assert(digest() != initial);
}

int main() {
    vibrational_inverse();
    mechanism_identity();
    donor_limit();
    profiles();
    geometry();
    overset();
    physics();
    std::cout << "3D geometry, overset, ALE flux and chemistry checks passed\n";
}
