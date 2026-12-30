#pragma once
#include "reliability.hpp"
#include <cfloat>
#include <vector>
#ifdef __CUDACC__
#include "cuda_species_history.cuh"
#endif

namespace reliability {
// Statistics of accepted background cells. Use the same cell volumes for
// conservation integrals and relative changes between successive samples.
struct HistoryCell {
    double volume, rho, px, py, pz, energy, p, t, tv, mach;
};
struct Previous {
    double rho, p;
};
struct Partial {
    double mass, px, py, pz, energy;
    double min_t, max_t, min_p, max_p, max_dt_vib, max_mach;
    double drho2, rho2, dp2, p2;
    size_t bad;

    ODW_HD static Partial empty() {
        Partial a{};
        a.min_t = a.min_p = DBL_MAX;
        a.bad = size_t(-1);
        return a;
    }
    ODW_HD void add(size_t i, HistoryCell q, Previous* prev, bool initial) {
        if (!(q.rho > 0 && q.p > 0 && q.t > 0 && q.volume > 0 && ODW_ISFINITE(q.p) &&
              ODW_ISFINITE(q.t) && ODW_ISFINITE(q.tv) && ODW_ISFINITE(q.mach))) {
            bad = i < bad ? i : bad;
            return;
        }
        const Previous now{q.rho, q.p};
        const Previous old = initial ? now : prev[i];
        prev[i] = now;
        const double drho = q.rho - old.rho, dp = q.p - old.p, v = q.volume;
        drho2 += v * drho * drho;
        rho2 += v * old.rho * old.rho;
        dp2 += v * dp * dp;
        p2 += v * old.p * old.p;
        mass += v * q.rho;
        px += v * q.px;
        py += v * q.py;
        pz += v * q.pz;
        energy += v * q.energy;
        min_t = fmin(min_t, q.t);
        max_t = fmax(max_t, q.t);
        min_p = fmin(min_p, q.p);
        max_p = fmax(max_p, q.p);
        max_dt_vib = fmax(max_dt_vib, fabs(q.t - q.tv));
        max_mach = fmax(max_mach, q.mach);
    }
    ODW_HD void merge(const Partial& b) {
        mass += b.mass;
        px += b.px;
        py += b.py;
        pz += b.pz;
        energy += b.energy;
        min_t = fmin(min_t, b.min_t);
        max_t = fmax(max_t, b.max_t);
        min_p = fmin(min_p, b.min_p);
        max_p = fmax(max_p, b.max_p);
        max_dt_vib = fmax(max_dt_vib, b.max_dt_vib);
        max_mach = fmax(max_mach, b.max_mach);
        drho2 += b.drho2;
        rho2 += b.rho2;
        dp2 += b.dp2;
        p2 += b.p2;
        bad = b.bad < bad ? b.bad : bad;
    }
};

constexpr int history_block = 128;
#ifdef __CUDACC__
// Transfer a bounded array of partial sums, never a full field per log entry.
template <class View>
__global__ void reduce_history(View view, size_t n, Previous* prev, bool initial, Partial* dst) {
    __shared__ Partial data[history_block];
    int j = threadIdx.x;
    auto row = Partial::empty();
    for (size_t i = blockIdx.x * blockDim.x + j; i < n; i += gridDim.x * blockDim.x)
        row.add(i, view(i), prev, initial);
    data[j] = row;
    __syncthreads();
    for (int half = history_block / 2; half; half /= 2) {
        if (j < half) data[j].merge(data[j + half]);
        __syncthreads();
    }
    if (!j) dst[blockIdx.x] = data[0];
}
#endif

class History {
    std::ofstream out;
    std::vector<Partial> partials;
    size_t n = 0;
    SampleStamp last;
#ifdef __CUDACC__
    Previous* previous = nullptr;
    Partial* device = nullptr;
    species_cuda::History species;
    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
#else
    std::vector<Previous> previous;
#endif
    static size_t blocks(size_t n) { return std::min<size_t>(1024, (n + history_block - 1) / history_block); }

  public:
    static size_t bytes(const Options& o, size_t n) {
        if (o.history.empty()) return 0;
        size_t count = n * sizeof(Previous) + blocks(n) * sizeof(Partial);
#ifdef __CUDACC__
        if (o.history_species) count += species_cuda::History::bytes(n);
#endif
        return count;
    }
    void open(const Options& o, size_t count) {
        if (o.history.empty() || o.dry) return;
        n = count;
        partials.resize(blocks(n));
#ifdef __CUDACC__
        check(cudaMalloc(&previous, n * sizeof(Previous)));
        check(cudaMalloc(&device, partials.size() * sizeof(Partial)));
#else
        previous.resize(n);
#endif
        out.open(o.history);
        if (!out) throw std::runtime_error("cannot open history CSV " + o.history);
        out << "step,time_s,mass_kg,Px_kg_m_s,Py_kg_m_s,Pz_kg_m_s,E_tot_J,"
               "T_min_K,T_max_K,p_min_Pa,p_max_Pa,max_abs_T_Tv_K,Ma_max,rho_rel_l2,p_rel_l2";
#ifdef __CUDACC__
        if (o.history_species) species.open(n, out);
#endif
        out << '\n' << std::setprecision(17);
    }
#ifdef __CUDACC__
    ~History() {
        if (device) cudaFree(device);
        if (previous) cudaFree(previous);
    }
#endif
    template <class View> void sample(int step, double time, View view) {
        // On continuation, emit the loaded state once and suppress CFL replay.
        if (!n || !last.accepts(step, time)) return;
        const bool initial = last.step < 0;
        const int count = int(partials.size());
#ifdef __CUDACC__
        reduce_history<<<count, history_block>>>(view, n, previous, initial, device);
        check(cudaGetLastError());
        check(cudaMemcpy(partials.data(), device, count * sizeof(Partial), cudaMemcpyDeviceToHost));
#else
#pragma omp parallel for schedule(static)
        for (int j = 0; j < count; ++j) {
            auto part = Partial::empty();
            for (size_t i = n * j / count; i < n * (j + 1) / count; ++i)
                part.add(i, view(i), previous.data(), initial);
            partials[j] = part;
        }
#endif
        auto a = Partial::empty();
        for (const auto& part : partials) a.merge(part);
        if (a.bad < n) throw divergence(a.bad, step, time, "invalid history state");
#ifdef __CUDACC__
        species.sample(view, n, previous);
#endif
        out << step << ',' << time;
        for (double v : {a.mass, a.px, a.py, a.pz, a.energy, a.min_t, a.max_t, a.min_p, a.max_p,
                         a.max_dt_vib, a.max_mach, sqrt(a.drho2 / a.rho2), sqrt(a.dp2 / a.p2)}) {
            if (!std::isfinite(v)) throw std::runtime_error("non-finite history aggregate");
            out << ',' << v;
        }
#ifdef __CUDACC__
        species.write(out, a.mass);
#endif
        out << std::endl;
        if (!out) throw std::runtime_error("cannot write history CSV");
        last = {step, time};
    }
};
} // namespace reliability
