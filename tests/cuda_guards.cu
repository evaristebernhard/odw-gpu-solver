// Compile one solver translation unit with test-only device allocation checks.
// Normal CUDA builds do not include this file. Keep the 256-byte alignment of
// the payload, and check both margins after all streams have completed.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <string>

namespace guard_test {
constexpr size_t margin = 256;
constexpr int guard_failure = 91;
using Byte = unsigned char;
struct Allocation {
    Byte* base;
    size_t bytes;
    const char* file;
    int line;
};
std::map<void*, Allocation> live;
unsigned allocated = 0, checked = 0, damaged = 0;
unsigned fail_at = 0;
bool fail_graph = false;
int streams = 0, graphs = 0, executables = 0;
Byte fill = 0;

// The two invocations use complementary patterns in both margins and payload.
// Copy the short margins back at teardown, never the entire solver allocation.
template<class T>
cudaError_t allocate(const char* file, int line, T** ptr, size_t bytes) {
    if (!ptr || !bytes) return cudaErrorInvalidValue;
    if (fail_at == allocated + 1) {
        std::cerr << "guard: injected allocation failure at " << file << ':' << line << '\n';
        return cudaErrorMemoryAllocation;
    }
    if (bytes > std::numeric_limits<size_t>::max() - 2*margin) return cudaErrorMemoryAllocation;
    Byte* base = nullptr;
    auto status = cudaMalloc(&base, bytes + 2*margin);
    if (status != cudaSuccess) return status;
    Byte* data = base + margin;
    status = cudaMemset(base, fill ^ 0xa5, margin);
    if (status == cudaSuccess) status = cudaMemset(data, fill, bytes);
    if (status == cudaSuccess) status = cudaMemset(data + bytes, fill ^ 0x5a, margin);
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status != cudaSuccess) {
        cudaFree(base);
        return status;
    }
    live.emplace(data, Allocation{base, bytes, file, line});
    ++allocated;
    *ptr = reinterpret_cast<T*>(data);
    return cudaSuccess;
}

cudaError_t release(void* ptr) {
    if (!ptr) return cudaSuccess;
    auto it = live.find(ptr);
    if (it == live.end()) {
        std::cerr << "guard: untracked or duplicate device free\n";
        ++damaged;
        return cudaErrorInvalidDevicePointer;
    }
    auto a = it->second;
    live.erase(it);
    auto status = cudaDeviceSynchronize();
    for (bool after : {false, true}) {
        if (status != cudaSuccess) break;
        std::array<Byte, margin> data{};
        auto start = after ? a.base + margin + a.bytes : a.base;
        status = cudaMemcpy(data.data(), start, data.size(), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) break;
        const Byte expected = fill ^ (after ? 0x5a : 0xa5);
        auto p = std::find_if(data.begin(), data.end(), [=](Byte b){ return b != expected; });
        if (p != data.end()) {
            ++damaged;
            std::cerr << "guard: " << (after ? "suffix" : "prefix") << " changed at offset "
                      << (p-data.begin()) << " for " << a.bytes << " bytes allocated at "
                      << a.file << ':' << a.line << '\n';
        }
    }
    auto freed = cudaFree(a.base);
    if (status == cudaSuccess) status = freed;
    if (status == cudaSuccess) ++checked;
    else {
        std::cerr << "guard: " << cudaGetErrorString(status) << " at " << a.file << ':' << a.line << '\n';
        ++damaged;
    }
    return status;
}

// Count application-owned handles only. Fail instantiation after the graph
// has been captured, when both a stream and a graph need to be unwound.
cudaError_t count(cudaError_t status, int& total, int delta) {
    if (status == cudaSuccess) total += delta;
    else if (delta < 0) ++damaged;
    return status;
}
cudaError_t open(cudaStream_t* out, unsigned flags) {
    return count(cudaStreamCreateWithFlags(out, flags), streams, 1);
}
cudaError_t capture(cudaStream_t queue, cudaGraph_t* out) {
    return count(cudaStreamEndCapture(queue, out), graphs, 1);
}
cudaError_t instantiate(cudaGraphExec_t* out, cudaGraph_t graph, unsigned long long flags) {
    if (fail_graph) {
        std::cerr << "guard: injected graph instantiation failure\n";
        return cudaErrorMemoryAllocation;
    }
    return count(cudaGraphInstantiate(out, graph, flags), executables, 1);
}
cudaError_t close_stream(cudaStream_t s) { return count(cudaStreamDestroy(s), streams, -1); }
cudaError_t close_graph(cudaGraph_t g) { return count(cudaGraphDestroy(g), graphs, -1); }
cudaError_t close_exec(cudaGraphExec_t e) { return count(cudaGraphExecDestroy(e), executables, -1); }

// Exercise the checker itself using known in-bounds writes to test margins.
int self_test() {
    Byte* data = nullptr;
    if (allocate(__FILE__, __LINE__, &data, 17) != cudaSuccess) return 1;
    auto a = live.at(data);
    if (cudaMemset(a.base + margin-1, 0, 1) != cudaSuccess ||
        cudaMemset(a.base + margin+17, 0, 1) != cudaSuccess) return 1;
    return release(data) == cudaSuccess && damaged == 2 ? 0 : 1;
}

int finish(int code) {
    const size_t leaked = live.size();
    while (!live.empty()) {
        const auto a = live.begin()->second;
        std::cerr << "guard: live allocation " << a.bytes << " bytes at " << a.file << ':' << a.line << '\n';
        release(live.begin()->first);
    }
    std::cerr << "cuda_guards allocated=" << allocated << " checked=" << checked
              << " live=" << leaked << " damaged=" << damaged << " fill=" << int(fill)
              << " streams=" << streams << " graphs=" << graphs << " executables=" << executables << '\n';
    return damaged || leaked || checked != allocated || streams || graphs || executables ? guard_failure : code;
}
} // namespace guard_test

#define cudaMalloc(...) guard_test::allocate(__FILE__, __LINE__, __VA_ARGS__)
#define cudaFree guard_test::release
#define cudaStreamCreateWithFlags guard_test::open
#define cudaStreamEndCapture guard_test::capture
#define cudaGraphInstantiate guard_test::instantiate
#define cudaStreamDestroy guard_test::close_stream
#define cudaGraphDestroy guard_test::close_graph
#define cudaGraphExecDestroy guard_test::close_exec
#define main guarded_solver_main
#if ODW_GUARD_DIM == 2
#include "../main_gpu_v4.cu"
#elif ODW_GUARD_DIM == 3
#include "../main_3d_unstruct_gpu.cu"
#elif defined(ODW_GUARD_DIM) && ODW_GUARD_DIM == 0
#include "../main_0d_gpu.cu"
#else
#error "Set ODW_GUARD_DIM to 0, 2 or 3"
#endif
#undef main
#undef cudaFree
#undef cudaMalloc
#undef cudaStreamCreateWithFlags
#undef cudaStreamEndCapture
#undef cudaGraphInstantiate
#undef cudaStreamDestroy
#undef cudaGraphDestroy
#undef cudaGraphExecDestroy

int main(int argc, char** argv) {
    if (const char* fault = std::getenv("ODW_TEST_FAULT")) {
        if (std::string(fault) == "graph") guard_test::fail_graph = true;
        else guard_test::fail_at = unsigned(std::strtoul(fault, nullptr, 10));
    }
    if (const char* value = std::getenv("ODW_TEST_FILL")) {
        if (std::string(value) == "255") guard_test::fill = 255;
        else if (std::string(value) != "0") return 2;
    }
    if (argc == 2 && std::string(argv[1]) == "--test-guards")
        return guard_test::finish(guard_test::self_test());
    return guard_test::finish(guarded_solver_main(argc, argv));
}
