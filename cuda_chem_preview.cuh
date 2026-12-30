#pragma once
#include "chem_step_v4.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace reliability::chem_preview {

// Evaluate the first proposed reaction substep at a fixed state. Every thread
// has its own packed copy. Neither the V-T split nor the LU solve runs here.
struct Estimate {
    double dt = 0.;  // zero for the low-temperature cutoff, negative on failure
    int species = -1;
    bool nonzero = false;
};

__device__ inline Estimate inspect(const odw2d::MechParams& mp, double* u, bool neq, double tv) {
    Estimate q;
    odw2d::advance_chem_single_substep<true>(mp, u, 1., neq, false, tv, 0.f, 0.f, nullptr, nullptr, &q);
    return q;
}

// One summary per grid. Exclude both holes and interpolation receivers. A
// cold cell or one with exactly zero net production has no limiting species.
struct Summary {
    double minimum;
    int cells, cold, zero, split, cell, species, bad;

    __device__ void minimum_at(double dt, int i, int s) {
        if (dt < minimum || (dt == minimum && i < cell)) {
            minimum = dt;
            cell = i;
            species = s;
        }
    }
    __device__ void add(Estimate q, int i, double trial) {
        ++cells;
        if (!(q.dt >= 0.) || !isfinite(q.dt)) bad = min(bad, i);
        else if (!q.dt) ++cold;
        else if (!q.nonzero) ++zero;
        else {
            if (trial - q.dt > 1.e-18) ++split;
            minimum_at(q.dt, i, q.species);
        }
    }
    __device__ void merge(const Summary& other) {
        cells += other.cells;
        cold += other.cold;
        zero += other.zero;
        split += other.split;
        bad = min(bad, other.bad);
        minimum_at(other.minimum, other.cell, other.species);
    }
};

constexpr int threads = 128;
inline int blocks(size_t n) { return int(std::min<size_t>(threads, (n + threads - 1) / threads)); }
inline size_t bytes(double trial, size_t n) { return trial ? blocks(n)*sizeof(Summary) : 0; }

template<bool Finish, class Field>
__global__ void reduce(Field field, size_t n, double trial, Summary* scratch) {
    const int tid = threadIdx.x;
    __shared__ Summary rows[threads];
    Summary local{DBL_MAX, 0, 0, 0, 0, INT_MAX, -1, INT_MAX};
    if constexpr (Finish) {
        if (size_t(tid) < n) local = scratch[tid];
    } else {
        for (size_t i = blockIdx.x * threads + tid; i < n; i += gridDim.x * threads)
            if (field.active(int(i))) local.add(field.estimate(int(i)), int(i), trial);
    }
    rows[tid] = local;
    __syncthreads();
    for (int half = threads/2; half; half /= 2) {
        if (tid < half) rows[tid].merge(rows[tid + half]);
        __syncthreads();
    }
    if (!tid) scratch[blockIdx.x] = rows[0];
}

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Location {
    double x = 0., y = 0., z = 0.;
    std::string id;
};

// Each scan releases its bounded scratch space before the next grid.
// Only the final summary crosses the device boundary.
template<class Field, class Locate>
void scan(std::string& records, const char* grid, int step, double trial, size_t n,
          Field field, Locate locate) {
    if (!trial || !n) return;
    if (n > INT_MAX) throw std::invalid_argument("too many cells for chemistry preview");
    const int count = blocks(n);
    Summary* buffer = nullptr;
    check(cudaMalloc(&buffer, bytes(trial, n)));
    std::unique_ptr<Summary, decltype(&cudaFree)> release(buffer, cudaFree);
    reduce<false><<<count, threads>>>(field, n, trial, buffer);
    check(cudaGetLastError());
    if (count > 1) {
        reduce<true><<<1, threads>>>(field, count, trial, buffer);
        check(cudaGetLastError());
    }
    Summary q;
    check(cudaMemcpy(&q, buffer, sizeof(q), cudaMemcpyDeviceToHost));
    if (q.bad != INT_MAX)
        throw std::runtime_error("invalid chemistry preview grid=" + std::string(grid) +
                                 " cell=" + std::to_string(q.bad));
    std::ostringstream out;
    out << std::setprecision(17) << "{\"grid\":" << std::quoted(grid) << ",\"step\":" << step
        << ",\"trial_dt_s\":" << trial << ",\"active_cells\":" << q.cells
        << ",\"cold_cells\":" << q.cold << ",\"zero_rate_cells\":" << q.zero
        << ",\"split_cells\":" << q.split;
    if (q.cell != INT_MAX) {
        const auto place = locate(q.cell);
        out << ",\"min_substep_s\":" << q.minimum << ",\"cell\":" << q.cell;
        if (q.species >= 0)
            out << ",\"species\":" << std::quoted(std::string(odw2d::SPECIES_NAMES[q.species]));
        if (!place.id.empty()) out << ",\"reactor_id\":" << std::quoted(place.id);
        else {
            if (!std::isfinite(place.x) || !std::isfinite(place.y) || !std::isfinite(place.z))
                throw std::runtime_error("invalid chemistry preview coordinates");
            out << ",\"x_m\":" << place.x << ",\"y_m\":" << place.y << ",\"z_m\":" << place.z;
        }
    }
    out << '}';
    if (!records.empty()) records += ',';
    records += out.str();
    std::cout << "chem_preview=" << out.str() << '\n';
}
} // namespace reliability::chem_preview
