// Independent, homogeneous constant-volume reactors. Each CUDA thread owns
// its state across a bounded set of steps, without inter-cell transport.
#include <cuda_runtime.h>
#include "cuda_rates.cuh"
#include "cuda_chem_preview.cuh"
#include "reactor_gpu_options.hpp"
#include "export_h2.hpp"
#include <unistd.h>

namespace reactor_gpu {
ODW_MECH_STORAGE MechParams mechanism{};
ODW_MECH_STORAGE WuVtTableMeta vt_meta;

struct State {
    double u[NVAR];
    double T, Tv, p, rho, ev, hint;
    double rho0, threshold, ignition;
    int cap_hits, error, forced, first_forced;
};

struct Preview {
    const State* states;
    bool neq;
    __device__ bool active(int) const { return true; }
    __device__ reliability::chem_preview::Estimate estimate(int i) const {
        double u[NVAR];
        for (int k = 0; k < NVAR; ++k) u[k] = states[i].u[k];
        return reliability::chem_preview::inspect(mechanism, u, neq, states[i].hint);
    }
};

struct Model {
    double dt, end;
    int end_step;
    bool neq, chemistry, vt;
    reliability::ChemBudget budget;
    ODW_HD double clock_at(int step) const { return step == end_step ? end : dt*step; }
};

using Failure = unsigned long long;
__device__ void fail(Failure* failure, State& a, int i, int step, int code) {
    a.error = code;
    atomicMin(failure, (Failure(step) << 32) | unsigned(i));
}

// Keep diagnostics independent of the time interval between output samples.
// T and Tv for the output come from the state after the last source update.
__device__ bool decode(State& a, bool neq) {
    double y[NS], u, v, sound;
    for (int s = 0; s < NS; ++s)
        if (!(isfinite(a.u[s]) && a.u[s] >= 0)) return false;
    if (!isfinite(a.u[IDX_RHOE]) || !isfinite(a.u[IDX_RHOEV]) || !isfinite(a.hint)) return false;
    a.Tv = a.hint;
    conserved_to_primitive(mechanism, a.u, neq, a.rho, y, u, v, a.p, a.T, a.Tv, sound);
    a.ev = neq ? a.u[IDX_RHOEV] : a.rho * mixture_ev(mechanism, y, a.T);
    return a.rho > 1.e-12 && isfinite(a.rho) && a.p > 0 && isfinite(a.p) &&
           isfinite(a.T) && isfinite(a.Tv) && isfinite(a.ev) && a.ev >= 0;
}

__global__ void initialize(const InflowValues* inputs, double* fractions, State* states, int n, bool neq,
                           bool mole_input, double rise, Failure* failure) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto q = inputs[i];
    State a{};
    if (fractions) {
        double* y = fractions + size_t(i)*NS;
        if (mole_input) mole_to_mass(mechanism, y);
        inflow_from_mass(mechanism, q, neq, 0., y, a.u);
    } else inflow_conserved(mechanism, q, neq, 0., a.u);
    a.T = q.T;
    a.hint = q.Tv > 0 ? q.Tv : q.T;
    a.ignition = -1;
    a.threshold = q.T + rise;
    if (!decode(a, neq) || !isfinite(a.threshold) || !(a.threshold > q.T))
        fail(failure, a, i, 0, 1);
    a.rho0 = a.rho;
    states[i] = a;
}

// Only accepted output states need rates. Do not change a reactor's
// temperature hint, conserved state or integration substep counter.
__global__ void production(const State* states, int n, bool neq, double* rates, int width) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    double u[NVAR];
    for (int k = 0; k < NVAR; ++k) u[k] = states[i].u[k];
    evaluate_rates(mechanism, u, neq, states[i].hint, states[i].T, states[i].Tv,
                   RateRow(rates, i, width));
}

__global__ void advance(State* states, int n, Model model, const double* table, int first,
                        int stop, Failure* failure) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    State a = states[i];
    for (int step = first+1; step <= stop; ++step) {
        const double from = model.clock_at(step-1), to = model.clock_at(step);
        const double old = a.T;
        double remaining = to - from;
        if (!(remaining > 0)) { fail(failure, a, i, step, 2); break; }
        if (model.vt)
            advance_vt_cell_v4(mechanism, vt_meta, table, a.u, remaining, a.hint);
        if (model.chemistry) {
            bool forced = false;
            for (int sub = 0; sub < model.budget.limit && remaining > 1.e-18; ++sub) {
                const bool last = sub == model.budget.limit-1;
                if (last) ++a.cap_hits;
                remaining = advance_chem_single_substep(mechanism, a.u, remaining, model.neq,
                                                        {last, model.budget.strict, &forced}, a.hint);
            }
            if (remaining == chem_limit_error) { fail(failure, a, i, step, 5); break; }
            if (!(remaining >= 0 && remaining <= 1.e-18)) { fail(failure, a, i, step, 3); break; }
            if (forced && ++a.forced == 1) a.first_forced = step;
        }
        if (!decode(a, model.neq)) { fail(failure, a, i, step, 4); break; }
        if (model.chemistry && a.ignition < 0 && old < a.threshold && a.T >= a.threshold)
            a.ignition = from + (to - from) * (a.threshold - old) / (a.T - old);
    }
    states[i] = a;
}

static void cuda_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) { if (n) cuda_check(cudaMalloc(&ptr, n*sizeof(T))); }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const T* data, size_t n) {
        if (n) cuda_check(cudaMemcpy(ptr, data, n*sizeof(T), cudaMemcpyHostToDevice));
    }
};

// Publish one complete file. A failed condition must leave any previous
// report intact, even when earlier samples have already been streamed.
struct Output {
    std::string tmp;
    std::ofstream file;
    explicit Output(const std::string& path) : tmp(path + ".tmp.XXXXXX") {
        const int fd = mkstemp(tmp.data());
        if (fd < 0) throw std::runtime_error("cannot stage output " + path);
        close(fd);
        file.open(tmp);
        if (!file) {
            std::remove(tmp.c_str());
            throw std::runtime_error("cannot write " + path);
        }
        file.exceptions(std::ios::badbit | std::ios::failbit);
    }
    ~Output() { if (!tmp.empty()) std::remove(tmp.c_str()); }
    void finish(const std::string& path) {
        file.close();
        if (std::rename(tmp.c_str(), path.c_str())) throw std::runtime_error("cannot publish " + path);
        tmp.clear();
    }
};

int solve(Settings opt) {
    const auto& cfg = opt.gas;
    cfg.run.gpu.activate();
    const auto mp = cfg.mechanism();
    if (opt.separate_tv && !mp.n_total_modes)
        throw std::invalid_argument("mechanism has no vibrational modes for Tv_K");
    const Model model{opt.dt, cfg.t_end, opt.end_step, cfg.is_neq, cfg.reactions() && NR > 0,
                      cfg.is_neq && cfg.chem && mp.n_total_modes > 0, cfg.run.chem_budget};
    WuVtTableHost vt;
    if (model.vt) vt.build(mp);
    const int n = int(opt.ids.size());
    const int limit = cfg.max_steps ? std::min(cfg.max_steps, model.end_step) : model.end_step;
    const int width = rate_columns(opt.rates, opt.rate_pairs);
    const size_t rate_values = size_t(n) * width;
    const size_t bytes = reliability::chem_preview::bytes(cfg.run.chem_preview_dt, n) +
                         opt.inputs.size()*(sizeof(InflowValues) + sizeof(State)) +
                         (opt.fractions.size() + rate_values)*sizeof(double) +
                         sizeof(Failure) + vt.bytes() + sizeof(mp) + sizeof(vt.meta);
    reliability::Performance perf("odw0d_gpu", n, bytes);
    std::cout << "reactors=" << n << " target_steps=" << limit << " species=" << NS
              << " mode=" << (model.neq ? "neq" : "eq") << " reactions=" << model.chemistry
              << " vt=" << model.vt << " batch_steps=" << opt.batch << '\n';
    if (cfg.run.dry) {
        perf.preflight();
        return 0;
    }

    Buffer<InflowValues> inputs(n);
    Buffer<double> fractions(opt.fractions.size()), rates(rate_values);
    fractions.upload(opt.fractions.data(), opt.fractions.size());
    Buffer<State> states(n);
    Buffer<Failure> failure(1);
    Buffer<double> table(vt.table.size());
    inputs.upload(opt.inputs.data(), n);
    table.upload(vt.table.data(), vt.table.size());
    cuda_check(cudaMemcpyToSymbol(mechanism, &mp, sizeof(mp)));
    cuda_check(cudaMemcpyToSymbol(vt_meta, &vt.meta, sizeof(vt.meta)));
    cuda_check(cudaMemset(failure.ptr, 0xff, sizeof(Failure)));
    constexpr int threads = 128;
    const int blocks = 1 + (n-1)/threads;
    auto verify = [&] {
        cuda_check(cudaGetLastError());
        Failure status;
        cuda_check(cudaMemcpy(&status, failure.ptr, sizeof(status), cudaMemcpyDeviceToHost));
        if (status == ~Failure(0)) return;
        const int i = int(unsigned(status)), step = int(status >> 32);
        State bad;
        cuda_check(cudaMemcpy(&bad, states.ptr+i, sizeof(bad), cudaMemcpyDeviceToHost));
        const std::string cause = bad.error == 1 ? "invalid initial state" : bad.error == 2 ? "invalid time step" :
                                  bad.error == 3 ? "implicit chemistry solve failed" :
                                  bad.error == 5 ? model.budget.failure() : "invalid reactor state";
        throw reliability::divergence(i, step, model.clock_at(step), (cause + " id=" + opt.ids.at(i)).c_str());
    };
    initialize<<<blocks, threads>>>(inputs.ptr, fractions.ptr, states.ptr, n, model.neq, opt.mole_input,
                                    opt.rise, failure.ptr);
    verify();
    // Y0 columns retain the exact normalized initial mass fractions, even
    // in summary-only runs where no initial state is copied back.
    if (opt.mole_input)
        cuda_check(cudaMemcpy(opt.fractions.data(), fractions.ptr, opt.fractions.size()*sizeof(double),
                              cudaMemcpyDeviceToHost));
    reliability::chem_preview::scan(perf.chem_preview, "reactor", 0, cfg.run.chem_preview_dt, n,
        Preview{states.ptr, model.neq}, [&](int i) {
            return reliability::chem_preview::Location{0., 0., 0., opt.ids.at(i)};
        });
    Output output(opt.output);
    auto& file = output.file;
    file << std::setprecision(17) << "id,step,time_s,T_K,Tv_K,p_Pa,rho_kg_m3,rhoE_J_m3,rhoEv_J_m3";
    for (const std::string name : SPECIES_NAMES) file << ',' << reliability::csv_header("Y_" + name);
    file << ",T0_K,Tv0_K,p0_Pa";
    const bool explicit_y = !opt.fractions.empty() || cfg.inflow.mix.basis;
    const bool phi = ODW_USE_REDUCED_H2_SOLVER && !explicit_y;
    if (phi) file << ",phi";
    if (explicit_y)
        for (const std::string name : SPECIES_NAMES) file << ',' << reliability::csv_header("Y0_" + name);
    file << ",mass_rel_change,substep_cap_hits,ignition_s";
    if (opt.rates) rate_header(file, width);
    file << '\n';
    std::vector<State> host(n);
    std::vector<double> measured(rate_values);
    auto write = [&](int step) {
        if (opt.rates) {
            production<<<blocks, threads>>>(states.ptr, n, model.neq, rates.ptr, width);
            cuda_check(cudaGetLastError());
            cuda_check(cudaMemcpy(measured.data(), rates.ptr, rate_values*sizeof(double), cudaMemcpyDeviceToHost));
        }
        cuda_check(cudaMemcpy(host.data(), states.ptr, n*sizeof(State), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            const auto& a = host[i];
            const auto& q = opt.inputs[i];
            file << opt.ids[i] << ',' << step << ',' << model.clock_at(step) << ',' << a.T << ',' << a.Tv
                 << ',' << a.p << ',' << a.rho << ',' << a.u[IDX_RHOE] << ',' << a.ev;
            for (int s = 0; s < NS; ++s) file << ',' << a.u[s]/a.rho;
            file << ',' << q.T << ',' << (q.Tv > 0 ? q.Tv : q.T) << ',' << q.p;
            if (phi) file << ',' << q.phi;
            if (explicit_y) {
                const auto* initial = opt.fractions.empty() ? mp.inflow_y : opt.fractions.data()+size_t(i)*NS;
                for (int s = 0; s < NS; ++s) file << ',' << initial[s];
            }
            file << ',' << (a.rho-a.rho0)/a.rho0 << ',' << a.cap_hits << ',';
            if (a.ignition >= 0) file << a.ignition;
            if (opt.rates) {
                for (int k = 0; k < width; ++k) {
                    double rate = measured[size_t(i)*width+k];
                    if (!std::isfinite(rate))
                        throw std::runtime_error("non-finite rate id=" + opt.ids[i] +
                                                 " step=" + std::to_string(step));
                    file << ',' << rate;
                }
            }
            file << '\n';
        }
    };

    int step = 0;
    reliability::RunControl control(cfg.run, cfg.t_end, cfg.max_steps, 0, 0);
    if (!opt.summary || !control.running()) write(0);
    const auto start = reliability::Clock::now();
    while (control.running()) {
        int count = std::min(opt.batch, limit-step);
        if (!opt.summary) count = std::min(count, opt.sample - step%opt.sample);
        if (count <= 0) throw std::logic_error("invalid reactor batch");
        advance<<<blocks, threads>>>(states.ptr, n, model, table.ptr, step, step+count, failure.ptr);
        verify();
        step += count;
        control.accepted(step, model.clock_at(step), start);
        if (!control.running() || (!opt.summary && step % opt.sample == 0)) write(step);
    }
    const double elapsed = std::chrono::duration<double>(reliability::Clock::now()-start).count();
    output.finish(opt.output);
    perf.chemistry = {model.budget, {}, model.chemistry, true};
    for (int i = 0; i < n; ++i)
        perf.chemistry.counts.add_reactor(i, host[i].forced, host[i].first_forced);
    perf.write(cfg.run.perf, step, model.clock_at(step), elapsed, double(step)*n, control, step);
    const auto ignited = std::count_if(host.begin(), host.end(), [](const State& a){ return a.ignition >= 0; });
    std::cout << std::setprecision(17) << "steps=" << step << " time_s=" << model.clock_at(step)
              << " ignition_dT_K=" << opt.rise << " ignited=" << ignited << " file=" << opt.output << '\n';
    return 0;
}
} // namespace reactor_gpu

int main(int argc, char** argv) try {
    if (reliability::list_gpus(argc, argv)) return 0;
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        std::cout << "CUDA homogeneous adiabatic constant-volume reactors\n"
                     "  --list_gpus  show visible CUDA devices and exit (use alone)\n"
                     "  --device N  select a visible CUDA device by zero-based ordinal\n"
                     "  --mode eq|neq --chem 0|1 --vt_only 0|1 --T1 K --Tv1 K --p1 Pa\n"
                     "  --chem_max_substeps N  chemistry substep limit per source update (default 16)\n"
                     "  --chem_strict 1  stop instead of forcing the last substep at the limit\n"
                     "  --chem_preview_dt SEC  estimate the first substep at the initial state\n"
#ifdef ODW_CUSTOM_MECH
                     "  --inflow_Y LIST --conditions_csv FILE  id,p_Pa,T_K[,Tv_K]\n"
#else
                     "  --phi VALUE --conditions_csv FILE  id,p_Pa,T_K,phi[,Tv_K]\n"
                     "  --export_yaml FILE  write built-in EQ mechanism and exit (use alone)\n"
#endif
                     "  --dt S --tend S --max_steps N --batch_steps N --ignition_dT K\n"
                     "  --inflow_mix X_H2=2,X_O2=1,X_N2=3.76  fixed X_ or Y_ ratios for all rows\n"
                     "  alternative CSV header: id,p_Pa,T_K[,Tv_K] then all Y_ or X_ species in mechanism order\n"
                     "  --species_columns named  allow any order and set unlisted species to zero\n"
                     "  --rates 1  add net rates in kmol/(m^3 s) and heat release by reaction in W/m^3\n"
                     "  --rate_pairs 1  also record forward and reverse progress (requires --rates 1)\n"
                     "  --out FILE --sample_every N --summary_only 0|1 --perf_json FILE\n"
                     "  --dry_run 1 checks settings, --init_only 1 writes step zero\n";
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--export_yaml") {
#ifdef ODW_CUSTOM_MECH
        throw std::invalid_argument("--export_yaml requires the built-in H2 mechanism");
#else
        if (argc != 3 || !*argv[2] || std::string(argv[2]).rfind("--", 0) == 0)
            throw std::invalid_argument("use --export_yaml FILE alone");
        reactor_gpu::Output output(argv[2]);
        odw2d::export_h2_yaml(output.file);
        output.finish(argv[2]);
        return 0;
#endif
    }
    return reactor_gpu::solve(reactor_gpu::Settings(argc, argv));
} catch (const std::exception& e) {
    std::cerr << "odw0d_gpu: " << e.what() << '\n';
    return 1;
}
