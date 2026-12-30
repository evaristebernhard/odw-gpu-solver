#pragma once
#include "cuda_run_resources.cuh"
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace reliability::cfl_preview {

// The regular solver and the diagnostic share the per-cell time step.
// The preview additionally carries the winning index and the cause of the limit.
struct Limit {
    double dt;
    bool fick;
};

struct Minimum {
    double dt;
    int cell, checked;
    bool fick;

    __device__ void consider(Limit r, int i) {
        // Never let an invalid time step disappear in a floating-point minimum.
        if (!(r.dt > 0.) || !isfinite(r.dt)) r.dt = 0.;
        if (r.dt < dt || (r.dt == dt && i < cell)) {
            dt = r.dt;
            cell = i;
            fick = r.fick;
        }
    }
    __device__ void merge(const Minimum& other) {
        checked += other.checked;
        if (other.checked) consider({other.dt, other.fick}, other.cell);
    }
};

constexpr int threads = 256;
inline int blocks(size_t n) { return int(std::min<size_t>(512, (n+threads-1)/threads)); }
inline size_t bytes(bool enabled, size_t n) { return enabled ? blocks(n)*sizeof(Minimum) : 0; }

__device__ __forceinline__ void write_block(Minimum local, Minimum* scratch,
                                             Minimum* values, bool append = false) {
    const int t = threadIdx.x;
    values[t] = local;
    __syncthreads();
    for (int j = threads/2; j; j /= 2) {
        if (t < j) values[t].merge(values[t+j]);
        __syncthreads();
    }
    if (!t) {
        if (append) values[0].merge(scratch[blockIdx.x]);
        scratch[blockIdx.x] = values[0];
    }
}

template<class View>
__global__ void reduce(View view, size_t count, Minimum* scratch) {
    __shared__ Minimum values[threads];
    Minimum local{DBL_MAX, INT_MAX, 0, false};
    for (size_t i = size_t(blockIdx.x)*threads+threadIdx.x; i < count; i += gridDim.x*threads) {
        if (!view.active(int(i))) continue;
        ++local.checked;
        local.consider(view.limit(int(i)), int(i));
    }
    write_block(local, scratch, values);
}

__global__ void finish(Minimum* scratch, int count) {
    __shared__ Minimum values[threads];
    Minimum local{DBL_MAX, INT_MAX, 0, false};
    for (int i = threadIdx.x; i < count; i += threads) local.merge(scratch[i]);
    write_block(local, scratch, values);
}

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// substeps == 0 denotes an independently stepped 3D foreground. Its dt
// describes one local step and never constrains the background directly.
template<class Launch, class Locate>
void scan(std::string& records, const char* name, int step, double time, double cfl,
          double dt_max, int interval, int substeps, size_t n, Launch launch, Locate locate) {
    if (!n) return;
    if (n > INT_MAX) throw std::invalid_argument("too many cells for CFL preview");
    const int count = blocks(n);
    odw_cuda::DeviceArrays arrays;
    auto* scratch = arrays.allocate<Minimum>(count);
    launch(count, scratch);
    check(cudaGetLastError());
    if (count > 1) {
        finish<<<1, threads>>>(scratch, count);
        check(cudaGetLastError());
    }
    Minimum q;
    check(cudaMemcpy(&q, scratch, sizeof(q), cudaMemcpyDeviceToHost));
    std::ostringstream out;
    out << std::setprecision(17) << "{\"grid\":\"" << name << "\",\"step\":" << step
        << ",\"time_s\":" << time << ",\"checked_cells\":" << q.checked
        << ",\"cfl\":" << cfl << ",\"interval_steps\":" << interval;
    if (substeps) out << ",\"substeps\":" << substeps;
    if (q.checked) {
        if (!(q.dt > 0.))
            throw std::runtime_error("invalid CFL limit on " + std::string(name) +
                                     " cell " + std::to_string(q.cell));
        const auto p = locate(q.cell);
        const double scaled = q.dt * std::max(substeps, 1);
        out << ",\"dt_cfl_s\":" << q.dt << ",\"dt_limit_s\":" << std::min(dt_max, scaled)
            << ",\"dt_max_limited\":" << (scaled > dt_max ? "true" : "false")
            << ",\"limiter\":\"" << (q.fick ? "fick" : "flow") << "\",\"cell\":" << q.cell
            << ",\"x_m\":" << p.x << ",\"y_m\":" << p.y << ",\"z_m\":" << p.z;
    }
    out << '}';
    if (!records.empty()) records += ',';
    records += out.str();
    std::cout << "cfl_preview=" << out.str() << '\n';
}

} // namespace reliability::cfl_preview
