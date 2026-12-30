#pragma once
#include "reliability.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>

namespace reliability::volume_cuda {

// Keep the reduction tree fixed for a given grid. The first pass reads
// raw conserved quantities without the positivity floor of the EOS.
struct Record {
    double mass, x, y, z, energy;
    int bad;
    __device__ void add(double volume, double rho, double px, double py, double pz, double e) {
        mass += volume*rho;
        x += volume*px;
        y += volume*py;
        z += volume*pz;
        energy += volume*e;
    }
    __device__ void merge(const Record& r) {
        mass += r.mass;
        x += r.x;
        y += r.y;
        z += r.z;
        energy += r.energy;
        bad = bad < r.bad ? bad : r.bad;
    }
};

constexpr int width = 128;
inline int blocks(size_t n) { return int(std::min<size_t>(width, (n+width-1)/width)); }

// A view supplies contributions and its aggregate defines merge(). Both
// volume and wall integrals use the same fixed-order two-pass reduction.
template<bool Finish, class View, class Total>
__global__ void reduce(View view, size_t n, Total* data) {
    __shared__ Total scratch[width];
    int j = threadIdx.x;
    Total a{};
    a.bad = INT_MAX;
    if constexpr (Finish) {
        if (j < n) a = data[j];
    } else {
        for (size_t i = blockIdx.x*width+j; i < n; i += gridDim.x*width) {
            if (!view(i, a)) {
                a.bad = int(i);
                break;
            }
        }
    }
    scratch[j] = a;
    __syncthreads();
    for (int h = width/2; h; h /= 2) {
        if (j < h) scratch[j].merge(scratch[j+h]);
        __syncthreads();
    }
    if (!j) data[blockIdx.x] = scratch[0];
}

template<class View>
Integrals inspect(View view, size_t n, Record* data, int step, double time, const char* why) {
    auto check = [](cudaError_t err) {
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
    const int count = blocks(n);
    reduce<false><<<count, width>>>(view, n, data);
    check(cudaGetLastError());
    if (count > 1) {
        reduce<true><<<1, width>>>(view, count, data);
        check(cudaGetLastError());
    }
    Record a;
    check(cudaMemcpy(&a, data, sizeof(a), cudaMemcpyDeviceToHost));
    if (a.bad != INT_MAX) throw divergence(a.bad, step, time, why);
    for (double v : {a.mass, a.x, a.y, a.z, a.energy})
        if (!std::isfinite(v)) throw std::runtime_error("non-finite GPU volume integral");
    return {a.mass, a.x, a.y, a.z, a.energy};
}
} // namespace reliability::volume_cuda
