#pragma once
#include <cuda_runtime.h>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace reliability {
inline void cuda_status(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Ordinals always refer to the current process's visible CUDA devices.
// In particular, do not rewrite CUDA_VISIBLE_DEVICES set by a job scheduler.
struct DeviceChoice {
    int ordinal = -1;

    void parse(const std::string& value) {
        if (ordinal != -1) throw std::invalid_argument("duplicate --device");
        const char* end = value.data() + value.size();
        const auto result = std::from_chars(value.data(), end, ordinal);
        if (result.ec != std::errc{} || result.ptr != end || value.front() == '-')
            throw std::invalid_argument("--device expects a nonnegative CUDA ordinal");
    }

    int activate() const {
        if (ordinal != -1) {
            int n;
            cuda_status(cudaGetDeviceCount(&n));
            if (ordinal >= n)
                throw std::invalid_argument("--device " + std::to_string(ordinal) +
                                            " unavailable, visible CUDA devices=" + std::to_string(n));
            cuda_status(cudaSetDevice(ordinal));
        }
        int selected;
        cuda_status(cudaGetDevice(&selected));
        return selected;
    }
};

inline bool list_gpus(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) != "--list_gpus") return false;
    if (argc != 2) throw std::invalid_argument("use --list_gpus alone");
    int n = 0;
    const auto status = cudaGetDeviceCount(&n);
    if (status != cudaErrorNoDevice) cuda_status(status);
    std::ostringstream result;
    result << "[";
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp p{};
        cuda_status(cudaGetDeviceProperties(&p, i));
        result << (i ? ",\n " : "") << "{\"device_id\":" << i << ",\"gpu_name\":" << std::quoted(p.name)
               << ",\"compute_capability\":\"" << p.major << '.' << p.minor
               << "\",\"sm_count\":" << p.multiProcessorCount << ",\"vram_total_bytes\":" << p.totalGlobalMem << '}';
    }
    std::cout << result.str() << "]\n";
    return true;
}
} // namespace reliability
