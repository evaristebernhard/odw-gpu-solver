#pragma once
#include "mech_data.cuh"
#include "reliability.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <ostream>
#include <stdexcept>

namespace reliability::species_cuda {
using odw2d::NS;

// Compute raw species inventories in the same accepted background state as
// the main history. Report negative fractions rather than clipping them here.
struct Record {
    double mass, low, high;
    int low_cell, high_cell;

    __device__ void add(const Record& other) {
        mass += other.mass;
        if (other.low < low || (other.low == low && other.low_cell < low_cell)) {
            low = other.low;
            low_cell = other.low_cell;
        }
        if (other.high > high || (other.high == high && other.high_cell < high_cell)) {
            high = other.high;
            high_cell = other.high_cell;
        }
    }
};

constexpr int threads = 128;
inline int blocks(size_t n) { return int(std::min<size_t>(128, (n + threads - 1) / threads)); }

// One row of blocks per species. The second pass reduces the rows to NS
// records, so host transfers are independent of the number of cells.
template<bool Finish, class View, class Previous>
__global__ void reduce(View field, size_t n, const Previous* density, Record* scratch, int width) {
    const int s = blockIdx.y, tid = threadIdx.x;
    __shared__ Record partition[threads];
    Record local{0., DBL_MAX, -DBL_MAX, INT_MAX, INT_MAX};
    if constexpr (Finish) {
        if (tid < width) local = scratch[s*width+tid];
    } else {
        for (size_t i = blockIdx.x * threads + tid; i < n; i += gridDim.x * threads) {
            const double rhoY = field.species_density(i, s);
            const double y = rhoY / density[i].rho;
            local.add({field.measure(i)*rhoY, y, y, int(i), int(i)});
        }
    }
    partition[tid] = local;
    __syncthreads();
    for (int half = threads/2; half; half /= 2) {
        if (tid < half) partition[tid].add(partition[tid+half]);
        __syncthreads();
    }
    if (!tid) scratch[Finish ? NS*width+s : s*width+blockIdx.x] = partition[0];
}

class History {
    Record* device = nullptr;
    std::array<Record, NS> result;
    int width = 0;
    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
  public:
    static size_t bytes(size_t count) { return sizeof(Record)*NS*(blocks(count)+1); }
    History() = default;
    History(const History&) = delete;
    History& operator=(const History&) = delete;
    ~History() { if (device) cudaFree(device); }
    void open(size_t n, std::ostream& stream) {
        width = blocks(n);
        check(cudaMalloc(&device, bytes(n)));
        for (const std::string name : odw2d::SPECIES_NAMES) {
            stream << ',' << csv_header("mass_" + name + "_kg");
            for (auto suffix : {"_min", "_max", "_min_cell", "_max_cell"})
                stream << ',' << csv_header("Y_" + name + suffix);
        }
        stream << ",species_mass_rel_error";
        if constexpr (odw2d::ODW_USE_REDUCED_H2_SOLVER)
            stream << ",element_H_kg,element_O_kg,element_N_kg";
    }
    template<class View, class Previous>
    void sample(View field, size_t n, const Previous* density) {
        if (!device) return;
        reduce<false><<<dim3(width, NS), threads>>>(field, n, density, device, width);
        check(cudaGetLastError());
        reduce<true><<<dim3(1, NS), threads>>>(field, n, density, device, width);
        check(cudaGetLastError());
        check(cudaMemcpy(result.data(), device + NS*width, NS*sizeof(Record), cudaMemcpyDeviceToHost));
        for (auto r : result)
            if (!(std::isfinite(r.mass) && std::isfinite(r.low) && std::isfinite(r.high) &&
                  r.low <= r.high && size_t(r.low_cell) < n && size_t(r.high_cell) < n))
                throw std::runtime_error("invalid species history aggregate");
    }
    void write(std::ostream& stream, double total) const {
        if (!device) return;
        double sum = 0;
        for (const auto& r : result) {
            stream << ',' << r.mass << ',' << r.low << ',' << r.high << ',' << r.low_cell << ',' << r.high_cell;
            sum += r.mass;
        }
        stream << ',' << (sum-total)/total;
#ifndef ODW_CUSTOM_MECH
        // Built-in mechanism order and atomic weights match mech_data.cuh.
        static_assert(NS == 9);
        constexpr int H[] = {2,1,0,0,1,2,1,2,0}, O[] = {0,0,2,1,1,1,2,2,0};
        double hydrogen = 0, oxygen = 0;
        for (int s = 0; s < NS-1; ++s) {
            const double h = H[s]*1.00794, o = O[s]*15.9994;
            hydrogen += result[s].mass * (h/(h+o));
            oxygen += result[s].mass * (o/(h+o));
        }
        stream << ',' << hydrogen << ',' << oxygen << ',' << result[NS-1].mass;
#endif
    }
};
} // namespace reliability::species_cuda
