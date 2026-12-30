#pragma once
#include <cuda_runtime.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace odw_cuda {

// A solver can swap its raw field pointers freely. Ownership stays with the
// allocation, including when initialization or a later checkpoint write fails.
class DeviceArrays {
    struct Free {
        void operator()(void* p) const noexcept { cudaFree(p); }
    };
    using Owner = std::unique_ptr<void, Free>;
    std::vector<Owner> arrays;
  public:
    template<class T>
    T* allocate(size_t count) {
        if (!count) return nullptr;
        if (count > std::numeric_limits<size_t>::max()/sizeof(T))
            throw std::overflow_error("CUDA buffer size overflow");
        const size_t bytes = count*sizeof(T);
        T* p = nullptr;
        const auto status = cudaMalloc(&p, bytes);
        if (status != cudaSuccess)
            throw std::runtime_error("cudaMalloc(" + std::to_string(bytes) + "): " + cudaGetErrorString(status));
        arrays.push_back(Owner(p));
        return p;
    }
};

// Own the stream and the graph at every intermediate stage of construction.
// This must also unwind if a kernel launch or graph instantiation fails before
// the enclosing runner's constructor returns.
class Execution {
    cudaStream_t queue{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    bool capturing = false;
  public:
    Execution() = default;
    Execution(const Execution&) = delete;
    Execution& operator=(const Execution&) = delete;
    ~Execution() {
        if (capturing) cudaStreamEndCapture(queue, &graph);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        if (queue) cudaStreamDestroy(queue);
    }
    cudaError_t open(unsigned flags) { return cudaStreamCreateWithFlags(&queue, flags); }
    cudaStream_t stream() const { return queue; }
    cudaError_t begin(cudaStreamCaptureMode mode) {
        const auto result = cudaStreamBeginCapture(queue, mode);
        capturing = result == cudaSuccess;
        return result;
    }
    cudaError_t instantiate() {
        auto result = cudaStreamEndCapture(queue, &graph);
        capturing = false;
        if (result != cudaSuccess) return result;
        result = cudaGraphInstantiate(&executable, graph, 0);
        if (result != cudaSuccess) return result;
        result = cudaGraphDestroy(graph);
        if (result == cudaSuccess) graph = nullptr;
        return result;
    }
    cudaError_t launch() const { return cudaGraphLaunch(executable, queue); }
};
} // namespace odw_cuda
