// Constant-volume, adiabatic, homogeneous reactor for testing the same local
// chemistry and vibration kernels used by the 2D and 3D flow solvers.
#include "chem_step_v4.cuh"
#include "export_h2.hpp"
#include "odw2d_common.hpp"
#include <limits>

using namespace odw2d;

namespace {
struct Reactor {
    SimConfig gas;
    double dt = 1e-9, tv0 = 0., rise = 400.;
    int every = 10;
    bool vt_only = false;
    std::string path = "reactor.csv";

    Reactor(int argc, char** argv) {
        gas.T1 = 1500.;
        gas.Ma1 = 0.;
        gas.t_end = 2.5e-5;
        gas.is_neq = false;
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (++i == argc) throw std::invalid_argument("missing value for " + key);
            std::string value = argv[i];
            if (value.empty() || value.rfind("--", 0) == 0)
                throw std::invalid_argument("missing value for " + key);
            auto number = [&] { return SimConfig::finite_number(key, value); };
            if (key == "--out") path = value;
            else if (key == "--dt") dt = number();
            else if (key == "--Tv1") {
                tv0 = number();
                if (!(tv0 >= 100 && tv0 <= 30000)) throw std::invalid_argument("invalid --Tv1");
            } else if (key == "--ignition_dT") rise = number();
            else if (key == "--sample_every") every = reliability::Options::interval(key, value);
            else if (key == "--vt_only") {
                if (value != "0" && value != "1") throw std::invalid_argument("--vt_only expects 0 or 1");
                vt_only = value == "1";
            } else if (key == "--tend" || key == "--mode" || key == "--T1" || key == "--p1" ||
                       key == "--chem" || key == "--phi" || key == "--inflow_Y") {
                if (!gas.parse_shared(key, value)) throw std::invalid_argument("unsupported " + key);
            } else throw std::invalid_argument("unknown option " + key);
        }
        if (!(dt > 1.e-18 && gas.t_end > 1.e-18 && rise > 0 && gas.T1 >= 100 && gas.T1 <= 30000))
            throw std::invalid_argument("invalid --dt, --tend, --ignition_dT or --T1");
        if ((tv0 || vt_only) && !gas.is_neq) throw std::invalid_argument("--Tv1 and --vt_only require --mode neq");
        if (vt_only && !gas.chem) throw std::invalid_argument("--vt_only needs --chem 1");
    }
};

int solve(const Reactor& opts) {
    const auto& cfg = opts.gas;
    const auto mp = cfg.mechanism();
    if (!mp.n_total_modes && (opts.tv0 || opts.vt_only))
        throw std::invalid_argument("mechanism has no vibrational modes");
    WuVtTableHost vt;
    if (cfg.is_neq && cfg.chem) vt.build(mp);
    double state[NVAR];
    compute_inflow_conserved(mp, cfg, state);
    double hint = opts.tv0 ? opts.tv0 : cfg.T1;
    if (opts.tv0) {
        double ev = 0.;
        for (int i = 0; i < NS; ++i) ev += state[i] * species_ev(mp.sp[i], hint);
        state[IDX_RHOE] += ev - state[IDX_RHOEV];
        state[IDX_RHOEV] = ev;
    }
    double steps = cfg.t_end / opts.dt;
    if (steps > std::numeric_limits<int>::max() - 1.)
        throw std::invalid_argument("too many steps, increase --dt");
    // Round away an ulp-sized remainder without skipping a physical final step.
    int count = std::max(1, int(std::ceil(steps - 4 * std::numeric_limits<double>::epsilon() * steps)));
    std::ofstream file(opts.path);
    if (!file) throw std::runtime_error("cannot open " + opts.path);
    file << std::setprecision(17) << "step,time_s,T_K,Tv_K,p_Pa,rho_kg_m3,rhoE_J_m3,rhoEv_J_m3";
    for (const char* name : SPECIES_NAMES) file << ",Y_" << name;
    file << '\n';
    double t = 0., old_t = 0., old_T = cfg.T1, ignition = -1.;
    int forced = 0;
    double T = cfg.T1;
    for (int step = 0; step <= count; ++step) {
        t = step == count ? cfg.t_end : step * opts.dt;
        if (step && cfg.chem) {
            double left = t - old_t;
            if (cfg.is_neq) advance_vt_cell_v4(mp, vt.meta, vt.table.data(), state, left, hint);
            if (!opts.vt_only) {
                for (int sub = 0; sub < 16 && left > 1.e-18; ++sub) {
                    if (sub == 15) ++forced;
                    left = advance_chem_single_substep(mp, state, left, cfg.is_neq, sub == 15, hint);
                }
            }
        }
        double rho, y[NS], u, v, p, tv = hint, a;
        conserved_to_primitive(mp, state, cfg.is_neq, rho, y, u, v, p, T, tv, a);
        if (!(p > 0 && std::isfinite(p) && std::isfinite(tv) && std::isfinite(T) && rho > 0 &&
              std::isfinite(state[IDX_RHOE]) && std::isfinite(state[IDX_RHOEV])))
            throw reliability::divergence(0, step, t);
        for (int i = 0; i < NS; ++i)
            if (!(state[i] >= 0 && std::isfinite(state[i])))
                throw reliability::divergence(0, step, t, "invalid species density");
        double threshold = cfg.T1 + opts.rise;
        if (ignition < 0 && old_T < threshold && T >= threshold)
            ignition = old_t + (t - old_t) * (threshold - old_T) / (T - old_T);
        if (step % opts.every == 0 || step == count) {
            double ev = cfg.is_neq ? state[IDX_RHOEV] : rho * mixture_ev(mp, y, T);
            file << step << ',' << t << ',' << T << ',' << tv << ',' << p << ',' << rho << ','
                 << state[IDX_RHOE] << ',' << ev;
            for (double value : y) file << ',' << value;
            file << '\n';
        }
        old_T = T;
        old_t = t;
    }
    file.close();
    if (!file) throw std::runtime_error("cannot write " + opts.path);
    std::cout << std::setprecision(17) << "steps=" << count << " time_s=" << t << " T_K=" << T
              << " substep_cap_hits=" << forced << " ignition_dT_K=" << opts.rise << " ignition_s=";
    if (ignition >= 0) std::cout << ignition;
    else std::cout << "none";
    std::cout << '\n';
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "零维绝热定容反应器，默认单温、1500 K、101325 Pa、dt=1e-9 s、tend=2.5e-5 s\n"
                     "  --T1 K --p1 Pa --mode eq|neq --chem 0|1\n"
#ifdef ODW_CUSTOM_MECH
                     "  --inflow_Y CSV   按编译机理的组分顺序\n"
#else
                     "  --phi X          氢气/空气当量比\n"
                     "  --export_yaml 文件   单独使用，导出内置单温机理后退出\n"
#endif
                     "  --Tv1 K --vt_only 0|1   双温初始振动温度和仅弛豫开关\n"
                     "  --dt S --tend S --sample_every N --out 文件.csv\n"
                     "  --ignition_dT K   温升判据，默认 400 K，未达到时报告 none\n";
        return 0;
    }
#ifndef ODW_CUSTOM_MECH
    if (argc == 3 && std::string(argv[1]) == "--export_yaml") {
        std::ofstream out(argv[2]);
        export_h2_yaml(out);
        out.close();
        if (!out) throw std::runtime_error("cannot write mechanism YAML");
        return 0;
    }
#endif
    return solve(Reactor(argc, argv));
} catch (const std::exception& e) {
    std::cerr << "odw0d: " << e.what() << '\n';
    return 1;
}
