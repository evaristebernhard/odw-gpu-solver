// Test the same GPU reservations used by both tiers of the flow solvers.
// A work list may have any ordering, but every eligible cell must occur once.
#include <cuda_runtime.h>
#include "../cuda_sources.cuh"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__host__ __device__ bool selected(int i, int mode) {
    switch (mode) {
        case 0: return false;
        case 1: return true;
        case 2: return (i & 31) == 31;
        case 3: return i % 3 != 0;
        default: return (unsigned(i)*2654435761u >> 28) < 3;
    }
}

__global__ void compact(int n, int mode, int* slots, int* count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (!selected(i, mode)) continue;
        const int pos = odw2d::cuda_list_slot(count);
        if (pos >= 0 && pos < n) slots[pos] = i;
    }
}

void verify() {
    constexpr int capacity = 32771;
    int *slots, *count;
    check(cudaMalloc(&slots, capacity*sizeof(int)));
    check(cudaMalloc(&count, sizeof(int)));
    int tests = 0;
    for (int n : {1, 17, 31, 32, 33, 127, 128, 129, 259, capacity}) {
        for (int width : {64, 128, 256}) {
            for (int mode = 0; mode < 5; ++mode) {
                check(cudaMemset(slots, 0xff, n*sizeof(int)));
                check(cudaMemset(count, 0, sizeof(int)));
                compact<<<3, width>>>(n, mode, slots, count);
                check(cudaGetLastError());
                int actual = -1;
                check(cudaMemcpy(&actual, count, sizeof(int), cudaMemcpyDeviceToHost));
                std::vector<int> expect, got(n);
                for (int i = 0; i < n; ++i)
                    if (selected(i, mode)) expect.push_back(i);
                check(cudaMemcpy(got.data(), slots, n*sizeof(int), cudaMemcpyDeviceToHost));
                if (actual != int(expect.size())) throw std::runtime_error("work list size mismatch");
                std::sort(got.begin(), got.begin()+actual);
                expect.resize(n, -1);
                if (got != expect) throw std::runtime_error("missing or duplicate cell");
                ++tests;
            }
        }
    }
    check(cudaFree(slots));
    check(cudaFree(count));
    std::cout << "CUDA work list checks passed: " << tests << '\n';
}
} // namespace

int main() {
    try {
        verify();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
