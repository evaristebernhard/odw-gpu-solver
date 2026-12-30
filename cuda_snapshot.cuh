#pragma once
#include "cuda_run_resources.cuh"
#include "reliability.hpp"
#include "tecplot_writer.hpp"
#include <climits>

// A single scratch allocation is reused by both grids and all file formats.
// Only the requested columns cross the bus. No conserved-state, hint or
// turbulence array is downloaded for snapshot conversion.
namespace odw2d::output {
constexpr size_t snapshot_limit = 2u << 20;
constexpr int snapshot_threads = 128;

template<bool Three, bool Full, class View>
__global__ void pack_snapshot(View grid, size_t start, size_t n, double* out) {
    const size_t i = blockIdx.x * snapshot_threads + threadIdx.x;
    if (i < n)
        grid.template store<Full>(start+i, out+i*column_count(Three, Full));
}

template<bool Three>
class SnapshotBuffer {
    odw_cuda::DeviceArrays storage;
    double* fields = nullptr;
    size_t capacity = 0;
    bool full = false;

    static size_t rows(size_t n, bool full) {
        const size_t count = snapshot_limit / (sizeof(double)*column_count(Three, full));
        return std::min(n, std::max<size_t>(1, count/snapshot_threads*snapshot_threads));
    }
    static void check(cudaError_t err) {
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }

  public:
    static size_t bytes(size_t n, bool full) {
        return rows(n, full)*column_count(Three, full)*sizeof(double);
    }
    void open(size_t n, bool all) {
        capacity = rows(n, all);
        full = all;
        fields = storage.allocate<double>(capacity*column_count(Three, full));
    }
    template<class View>
    void download(View grid, Data& data, reliability::SnapshotStats& stats) const {
        if (!fields || !capacity || data.count != column_count(Three, full))
            throw std::logic_error("invalid CUDA snapshot buffer");
        const size_t n = data.rows.size();
        for (size_t start = 0; start < n; start += capacity) {
            const size_t count = std::min(n-start, capacity);
            const int blocks = (count+snapshot_threads-1)/snapshot_threads;
            if (full)
                pack_snapshot<Three, true><<<blocks, snapshot_threads>>>(grid, start, count, fields);
            else
                pack_snapshot<Three, false><<<blocks, snapshot_threads>>>(grid, start, count, fields);
            check(cudaGetLastError());
            const size_t bytes = count*data.count*sizeof(double);
            check(cudaMemcpy(data.rows[start], fields, bytes, cudaMemcpyDeviceToHost));
            ++stats.tiles;
            stats.field_bytes += bytes;
        }
        ++stats.zones;
        stats.cells += n;
        stats.heat_bytes += data.heat.size()*sizeof(double);
        // The 3D mesh retains a host copy of its mask. Only 2D downloads it.
        if (!Three && data.mask) stats.mask_bytes += n*sizeof(int);
    }
};

// The legacy 2D binary VTK payload is field-major, big-endian float32.
// Convert it on device so a VTK-only run transfers just the file payload.
template<bool Full, class View>
__global__ void pack_vtk2d(View grid, size_t first, size_t count, const int* mask,
                          uint32_t* out, unsigned* bad) {
    const size_t i = blockIdx.x * snapshot_threads + threadIdx.x;
    if (i >= count) return;
    constexpr int cols = column_count(false, Full);
    double row[cols];
    grid.template store<Full>(first+i, row);
    #pragma unroll
    for (int k = 0; k < cols; ++k) {
        const float v = __double2float_rn(row[k]);
        if (!isfinite(v)) atomicMin(bad, unsigned(first+i));
        out[k*count+i] = __byte_perm(__float_as_uint(v), 0, 0x0123);
    }
    if (mask) out[cols*count+i] = __byte_perm(unsigned(mask[first+i]), 0, 0x0123);
}

class BinarySnapshot2D {
    odw_cuda::DeviceArrays storage;
    uint32_t* tile = nullptr;
    unsigned* bad = nullptr;
    size_t capacity = 0;
    bool full = false, masked = false;

    static size_t rows(size_t n, bool full, bool masked) {
        const auto width = column_count(false, full)+masked;
        const size_t count = snapshot_limit / (sizeof(uint32_t)*width);
        return std::min(n, std::max<size_t>(1, count/snapshot_threads*snapshot_threads));
    }
  public:
    static size_t bytes(size_t n, bool full, bool masked) {
        return rows(n, full, masked)*(column_count(false, full)+masked)*sizeof(uint32_t)+sizeof(unsigned);
    }
    void open(size_t n, bool all, bool mask) {
        full = all;
        masked = mask;
        capacity = rows(n, all, mask);
        tile = storage.allocate<uint32_t>(capacity*(column_count(false, full)+masked));
        bad = storage.allocate<unsigned>(1);
    }
    template<class View>
    std::vector<uint32_t> download(View grid, const int* mask, size_t heat_size,
                                   reliability::SnapshotStats& stats) const {
        if (!tile || !capacity || masked != bool(mask) || grid.n >= UINT_MAX)
            throw std::logic_error("invalid binary CUDA snapshot buffer");
        const size_t n = grid.n;
        const int fields = column_count(false, full), width = fields+masked;
        std::vector<uint32_t> words(n*width);
        reliability::cuda_status(cudaMemset(bad, 0xff, sizeof(unsigned)));
        for (size_t start = 0; start < n; start += capacity) {
            const size_t count = std::min(n-start, capacity);
            const int blocks = (count+snapshot_threads-1)/snapshot_threads;
            if (full)
                pack_vtk2d<true><<<blocks, snapshot_threads>>>(grid, start, count, mask, tile, bad);
            else
                pack_vtk2d<false><<<blocks, snapshot_threads>>>(grid, start, count, mask, tile, bad);
            reliability::cuda_status(cudaGetLastError());
            const size_t pitch = count*sizeof(uint32_t);
            reliability::cuda_status(cudaMemcpy2D(words.data()+start, n*sizeof(uint32_t), tile, pitch,
                                                  pitch, width, cudaMemcpyDeviceToHost));
            ++stats.tiles;
        }
        unsigned error;
        reliability::cuda_status(cudaMemcpy(&error, bad, sizeof(error), cudaMemcpyDeviceToHost));
        if (error != UINT_MAX)
            throw std::runtime_error("non-finite VTK float at cell " + std::to_string(error));
        ++stats.zones;
        stats.cells += n;
        stats.field_bytes += n*fields*sizeof(uint32_t);
        stats.mask_bytes += masked*n*sizeof(uint32_t);
        stats.heat_bytes += heat_size*sizeof(double);
        stats.status_bytes += sizeof(error);
        return words;
    }
};

template<class State>
__device__ inline double snapshot_density(const State& u, size_t offset, size_t stride) {
    double rho = 0.;
    for (int k = 0; k < NS; ++k) rho += fmax(0., u[offset + k*stride]);
    return fmax(1.e-12, rho);
}
} // namespace odw2d::output
