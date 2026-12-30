#pragma once
#include "cuda_run_resources.cuh"
#include "point_probe.hpp"
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace reliability::heat_cuda {
using odw2d::NR;

// A 2D cell represents unit span. On an overset mesh neither fringe nor
// covered cells contribute. Report each grid separately since the active
// volumes of two interpolating meshes need not partition the physical domain.
struct Grid {
    const int* mask;
    int active;
    bool foreground;
    const double* volumes;
    double uniform;
    __device__ bool include(size_t i) const { return !mask || mask[i] == active; }
    __device__ double volume(size_t i) const { return volumes ? volumes[i] : uniform; }
};

struct Extreme {
    double q, T, Tv;
    int cell;
};
struct Summary {
    double volume, net, positive, negative;
    Extreme high, low;
    int count, heating, cooling, bad;

    __device__ static Summary empty() {
        Summary s{};
        s.bad = s.high.cell = s.low.cell = INT_MAX;
        s.high.q = -DBL_MAX;
        s.low.q = DBL_MAX;
        return s;
    }
    __device__ void extremes(Extreme hi, Extreme lo) {
        if (hi.q > high.q || (hi.q == high.q && hi.cell < high.cell)) high = hi;
        if (lo.q < low.q || (lo.q == low.q && lo.cell < low.cell)) low = lo;
    }
    __device__ void add(int i, double v, double q, double T, double Tv) {
        if (!(v > 0. && T > 0. && Tv > 0.) || !isfinite(v) || !isfinite(q) || !isfinite(T) || !isfinite(Tv)) {
            bad = min(bad, i);
            return;
        }
        const double power = v*q;
        ++count;
        volume += v;
        net += power;
        if (q > 0.) { ++heating; positive += power; }
        if (q < 0.) { ++cooling; negative += power; }
        const Extreme point{q, T, Tv, i};
        extremes(point, point);
    }
    __device__ void merge(const Summary& other) {
        volume += other.volume;
        net += other.net;
        positive += other.positive;
        negative += other.negative;
        count += other.count;
        heating += other.heating;
        cooling += other.cooling;
        bad = min(bad, other.bad);
        extremes(other.high, other.low);
    }
};

// Evaluate exactly the same instantaneous mechanism as --point_rates. The
// conserved state and the temperature used to seed inversion remain untouched.
template<class View>
__device__ inline double evaluate(const View& view, PointIndex point, double& T, double& Tv,
                                  double* power, double volume) {
    auto state = view(point);
    T = state.T;
    Tv = state.Tv;
    double rates[odw2d::pair_index];
    view.rates(point, T, Tv, odw2d::RateRow(rates, 0, odw2d::pair_index));
    if (power) {
        #pragma unroll 1
        for (int r = 0; r < NR; ++r) power[r] += volume*rates[odw2d::heat_index + 1 + r];
    }
    return rates[odw2d::heat_index];
}

constexpr int threads = 128;
inline int blocks(size_t n) { return int(std::min<size_t>(threads, (n + threads - 1) / threads)); }

constexpr size_t tile_size = 65536;
template<class View>
__global__ void map_cells(View view, Grid grid, size_t start, size_t count, double* tile) {
    const size_t j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= count) return;
    const size_t i = start+j;
    double T, Tv;
    tile[j] = grid.include(i) ? evaluate(view, {i, grid.foreground}, T, Tv, nullptr, 0.) : 0.;
}

// Keep the block order and the summation tree fixed even for ragged grids.
// Only a bounded array of block totals and an optional NR-column matrix are
// needed. A second pass leaves one result per grid on the device.
template<bool Final, bool Reactions, class View>
__global__ void reduce(View view, Grid grid, size_t n, Summary* summaries, double* powers, int width) {
    const int tid = threadIdx.x;
    __shared__ Summary rows[threads];
    __shared__ double lane[threads];
    Summary s = Summary::empty();
    double partial[Reactions && NR ? NR : 1]{};
    if constexpr (Final) {
        if (tid < width) {
            s = summaries[tid];
            if constexpr (Reactions)
                for (int r = 0; r < NR; ++r) partial[r] = powers[r * width + tid];
        }
    } else {
        for (size_t i = blockIdx.x*threads + tid; i < n; i += gridDim.x*threads) {
            if (!grid.include(i)) continue;
            double T, Tv;
            const double v = grid.volume(i);
            const double q = evaluate(view, {i, grid.foreground}, T, Tv, Reactions ? partial : nullptr, v);
            s.add(int(i), v, q, T, Tv);
        }
    }
    rows[tid] = s;
    __syncthreads();
    for (int half = threads/2; half; half /= 2) {
        if (tid < half) rows[tid].merge(rows[tid+half]);
        __syncthreads();
    }
    if (!tid) summaries[Final ? width : blockIdx.x] = rows[0];
    if constexpr (Reactions) {
        #pragma unroll 1
        for (int r = 0; r < NR; ++r) {
            lane[tid] = partial[r];
            __syncthreads();
            for (int half = threads/2; half; half /= 2) {
                if (tid < half) lane[tid] += lane[tid+half];
                __syncthreads();
            }
            if (!tid) powers[Final ? NR*width + r : r*width + blockIdx.x] = lane[0];
        }
    }
}

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class History {
    std::ofstream out;
    odw_cuda::DeviceArrays storage;
    Summary* sums = nullptr;
    double* powers = nullptr;
    double* tile = nullptr;
    struct Last { int step = -1; double time = 0.; };
    Last last[2];

    template<bool Reactions, class View>
    void run(View view, Grid grid, size_t n, int width) const {
        reduce<false, Reactions><<<width, threads>>>(view, grid, n, sums, powers, width);
        check(cudaGetLastError());
        reduce<true, Reactions><<<1, threads>>>(view, grid, n, sums, powers, width);
        check(cudaGetLastError());
    }
  public:
    static size_t bytes(const Options& o, size_t n) {
        const size_t map_bytes = o.heat_field ? std::min(n, tile_size)*sizeof(double) : 0;
        if (o.heat_csv.empty()) return map_bytes;
        if (n > INT_MAX) throw std::invalid_argument("too many cells for heat release history");
        return map_bytes + size_t(blocks(n)+1)*(sizeof(Summary) + (o.heat_reactions ? NR*sizeof(double) : 0));
    }
    void open(const Options& o, size_t n) {
        if (o.dry || !bytes(o, n)) return;
        if (o.heat_field) tile = storage.allocate<double>(std::min(n, tile_size));
        if (o.heat_csv.empty()) return;
        const size_t count = blocks(n)+1;
        sums = storage.allocate<Summary>(count);
        if (o.heat_reactions) powers = storage.allocate<double>(count*NR);
        out.open(o.heat_csv);
        if (!out) throw std::runtime_error("cannot open heat CSV " + o.heat_csv);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << "step,time_s,grid,active_cells,heating_cells,cooling_cells,volume_m3,"
               "heat_release_W,heat_positive_W,heat_negative_W";
        for (const std::string name : {"max", "min"})
            out << ",heat_release_" << name << "_W_m3," << name << "_cell," << name << "_x_m,"
                << name << "_y_m," << name << "_z_m," << name << "_T_K," << name << "_Tv_K";
        if (powers) for (int r = 0; r < NR; ++r) out << ",heat_release_" << r+1 << "_W";
        out << '\n' << std::setprecision(17);
    }

    // Only requested snapshots need per-cell transfers. Both grids reuse a
    // single allocation. The final tile may have fewer than 128 entries.
    template<class View>
    std::vector<double> field(size_t n, View view, Grid grid) const {
        if (!tile) return {};
        std::vector<double> values(n);
        for (size_t first = 0; first < n; first += tile_size) {
            const size_t count = std::min(tile_size, n-first);
            map_cells<<<(count+threads-1)/threads, threads>>>(view, grid, first, count, tile);
            check(cudaGetLastError());
            check(cudaMemcpy(values.data()+first, tile, count*sizeof(double), cudaMemcpyDeviceToHost));
        }
        return values;
    }

    template<class View, class Locate>
    void sample(int step, double time, size_t n, View view, Grid grid, Locate locate) {
        auto& previous = last[grid.foreground];
        if (!sums || !n || step < previous.step || (step == previous.step && time <= previous.time)) return;
        const int width = blocks(n);
        if (powers) run<true>(view, grid, n, width);
        else run<false>(view, grid, n, width);
        Summary s;
        check(cudaMemcpy(&s, sums+width, sizeof(s), cudaMemcpyDeviceToHost));
        const char* name = grid.foreground ? "fg" : "bg";
        if (s.bad != INT_MAX)
            throw divergence(s.bad, step, time, grid.foreground ? "invalid foreground heat release" :
                                                                  "invalid background heat release");
        if (!std::isfinite(s.volume) || !std::isfinite(s.net) ||
            !std::isfinite(s.positive) || !std::isfinite(s.negative))
            throw std::runtime_error("non-finite integrated heat release");
        std::array<double, NR> reactions;
        if (powers) {
            check(cudaMemcpy(reactions.data(), powers + NR*width, NR*sizeof(double), cudaMemcpyDeviceToHost));
            for (double value : reactions)
                if (!std::isfinite(value)) throw std::runtime_error("non-finite reaction power");
        }
        out << step << ',' << time << ',' << name << ',' << s.count << ',' << s.heating << ',' << s.cooling
            << ',' << s.volume << ',' << s.net << ',' << s.positive << ',' << s.negative;
        for (auto e : {s.high, s.low}) {
            if (!s.count) { out << ",,,,,,,"; continue; }
            const auto where = locate(e.cell);
            if (!std::isfinite(where.x) || !std::isfinite(where.y) || !std::isfinite(where.z))
                throw std::runtime_error("non-finite heat release coordinates");
            out << ',' << e.q << ',' << e.cell << ',' << where.x << ',' << where.y << ',' << where.z
                << ',' << e.T << ',' << e.Tv;
        }
        if (powers) for (double value : reactions) out << ',' << value;
        out << '\n' << std::flush;
        previous = {step, time};
    }
};
} // namespace reliability::heat_cuda
