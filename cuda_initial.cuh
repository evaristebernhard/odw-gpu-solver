#pragma once
#include "cuda_run_resources.cuh"
#include "initial_conditions.hpp"
#include <climits>

namespace odw2d::initial_cuda {
using Count = unsigned long long;
constexpr size_t tile = 16384;
constexpr int threads = 128;

struct Region {
    double lo[3], hi[3];
    RadialRegion radial;
    InitialState state;
    __device__ bool contains(double3 point) const {
        return point.x >= lo[0] && point.x < hi[0] && point.y >= lo[1] && point.y < hi[1] &&
               point.z >= lo[2] && point.z < hi[2] && radial.contains(point.x, point.y, point.z);
    }
};

// For structured grids reconstruct the centre from the integer index. Make
// multiplication and addition separate to match the half-open host preflight
// even when an edge passes exactly through a rotated cell centre.
struct Lattice {
    int nx;
    double dx, x0 = 0., y0 = 0., cosine = 1., sine = 0.;
    __device__ double3 operator()(size_t i) const {
        const double a = (i%nx+.5)*dx, b = (i/nx+.5)*dx;
        return {__dadd_rn(__dadd_rn(x0, __dmul_rn(a, cosine)), -__dmul_rn(b, sine)),
                __dadd_rn(__dadd_rn(y0, __dmul_rn(a, sine)), __dmul_rn(b, cosine)), 0.};
    }
};
struct Coordinates {
    const double *x, *y, *z;
    __device__ double3 operator()(size_t i) const { return {x[i], y[i], z ? z[i] : 0.}; }
};
struct Field2D {
    size_t n;
    double *u, *tv, *peak;
    __device__ void operator()(size_t cell, const InitialState& s) const {
        for (int k = 0; k < NVAR; ++k) u[k*n+cell] = s.u[k];
        tv[cell] = s.tv;
        peak[cell] = s.p;
    }
};

// The solver already initialized every cell to its inlet. Each thread writes
// at most once and counts just the winning region, including on the fringe.
template<class Centres, class Store>
__global__ void fill(const Region* regions, int nr, Count* counts, size_t first,
                     size_t n, Centres centres, Store store) {
    const size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= n) return;
    const auto point = centres(i);
    int r = nr-1;
    while (r >= 0 && !regions[r].contains(point)) --r;
    if (r < 0) return;
    store(first+i, regions[r].state);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const auto mask = __match_any_sync(__activemask(), r);
    if ((threadIdx.x & 31) == __ffs(mask)-1)
        atomicAdd(counts+r, Count(__popc(mask)));
#else
    atomicAdd(counts+r, Count(1));
#endif
}

inline void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

class Regions {
    odw_cuda::DeviceArrays storage;
    InitialField& field;
    Region* regions;
    Count* counts;
    double* coords;
    int nr, dimensions;
    size_t capacity;

    void reset() { check(cudaMemset(counts, 0, nr*sizeof(Count))); }
    void finish(bool foreground) {
        std::vector<Count> host(nr);
        check(cudaMemcpy(host.data(), counts, nr*sizeof(Count), cudaMemcpyDeviceToHost));
        for (int r = 0; r < nr; ++r) field.selected(r, foreground, host[r]);
    }
  public:
    static size_t bytes(size_t count, size_t n, int axes) {
        if (!count) return 0;
        if (count > INT_MAX) throw std::invalid_argument("too many initial regions");
        if (!n || (axes != 0 && axes != 2 && axes != 3))
            throw std::invalid_argument("invalid CUDA initial grid dimensions");
        return count*(sizeof(Region)+sizeof(Count)) + std::min(tile, n)*axes*sizeof(double);
    }
    // Reuse the region table, counts and coordinate tile for both grids.
    // The table is released before the first time step.
    Regions(InitialField& f, const std::vector<InitialBox>& boxes, size_t n, int axes) : field(f) {
        if (!bytes(boxes.size(), n, axes)) throw std::invalid_argument("empty CUDA region table");
        nr = int(boxes.size());
        dimensions = axes;
        std::vector<Region> host(nr);
        for (int i = 0; i < nr; ++i) {
            std::copy_n(boxes[i].lo.data(), 3, host[i].lo);
            std::copy_n(boxes[i].hi.data(), 3, host[i].hi);
            host[i].radial = boxes[i].radial;
            host[i].state = f.region_state(i);
        }
        regions = storage.allocate<Region>(nr);
        counts = storage.allocate<Count>(nr);
        capacity = std::min(tile, n);
        coords = storage.allocate<double>(capacity*axes);
        check(cudaMemcpy(regions, host.data(), nr*sizeof(Region), cudaMemcpyHostToDevice));
    }

    // Lattices reconstruct centres. Grids with a full snapshot can supply
    // the device-resident centre arrays used for density gradients.
    template<class Centres, class Store>
    void resident(Centres centres, size_t n, bool foreground, Store dest) {
        reset();
        fill<<<(n+threads-1)/threads, threads>>>(regions, nr, counts, 0, n, centres, dest);
        check(cudaGetLastError());
        finish(foreground);
    }

    void regular(Lattice centres, bool foreground, Field2D dest) {
        resident(centres, dest.n, foreground, dest);
    }

    template<class Store>
    void irregular(Coordinates source, size_t n, bool foreground, Store dest) {
        if (!source.x || !source.y || dimensions != (source.z ? 3 : 2))
            throw std::invalid_argument("inconsistent CUDA initial coordinates");
        reset();
        for (size_t first = 0; first < n; first += capacity) {
            const size_t m = std::min(n-first, capacity);
            auto copy = [&](const double* from, int axis) -> const double* {
                if (!from) return nullptr;
                double* to = coords+axis*capacity;
                check(cudaMemcpy(to, from+first, m*sizeof(double), cudaMemcpyHostToDevice));
                return to;
            };
            Coordinates centres{copy(source.x, 0), copy(source.y, 1), copy(source.z, 2)};
            fill<<<(m+threads-1)/threads, threads>>>(regions, nr, counts, first, m, centres, dest);
            check(cudaGetLastError());
        }
        finish(foreground);
    }
};
} // namespace odw2d::initial_cuda
