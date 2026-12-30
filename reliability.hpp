#pragma once
#include "mech_data.cuh"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace reliability {
struct Options {
    std::string save, load, perf;
    bool dry = false, conservation = false;
    int restart_every = 0;

    static int interval(const std::string& key, const std::string& value) {
        int n = 0;
        auto end = value.data() + value.size();
        auto result = std::from_chars(value.data(), end, n);
        if (result.ec != std::errc{} || result.ptr != end || n < 1)
            throw std::invalid_argument(key + " expects a positive integer");
        return n;
    }
    bool checkpoint_due(int step) const { return restart_every && step % restart_every == 0; }
    // A step boundary can stop a graph batch without modifying the numerical dt.
    int next_event(int step) const {
        if (!restart_every) return INT_MAX;
        int distance = restart_every - step % restart_every;
        return step + std::min(INT_MAX - step, distance);
    }

    static void distinct(const std::string& a, const std::string& b) {
        if (a.empty() || b.empty()) return;
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::weakly_canonical(fs::absolute(a)) == fs::weakly_canonical(fs::absolute(b)) ||
            fs::equivalent(a, b, ec))
            throw std::invalid_argument("conflicting file paths: " + a + " and " + b);
    }
    void validate() const {
        if (restart_every && save.empty())
            throw std::invalid_argument("--restart_every requires --restart_save");
        distinct(perf, load);
        distinct(perf, save);
    }

    bool parse(const std::string& key, const std::string& value) {
        if (key == "--restart_save")
            save = value;
        else if (key == "--restart_every")
            restart_every = interval(key, value);
        else if (key == "--restart_load")
            load = value;
        else if (key == "--perf_json")
            perf = value;
        else if (key == "--dry_run" || key == "--check_conservation") {
            if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
            (key == "--dry_run" ? dry : conservation) = value == "1";
        } else
            return false;
        return true;
    }
};

inline std::runtime_error divergence(size_t cell, int step, double time,
                                     const char* why = "non-finite state or non-positive pressure") {
    std::ostringstream msg;
    msg << why << " cell=" << cell << " step=" << step << " time=" << std::setprecision(17) << time;
    return std::runtime_error(msg.str());
}

struct Integrals {
    double mass = 0, x = 0, y = 0, z = 0, energy = 0;
    void add(double volume, double rho, double px, double py, double pz, double e) {
        mass += volume * rho;
        x += volume * px;
        y += volume * py;
        z += volume * pz;
        energy += volume * e;
    }
    void print(const char* phase) const {
        std::cout << std::defaultfloat << std::setprecision(16) << "conservation=" << phase
                  << " mass=" << mass << " Px=" << x << " Py=" << y << " Pz=" << z << " E_tot=" << energy
                  << '\n';
    }
};

using Clock = std::chrono::steady_clock;
struct Performance {
    const char* binary;
    size_t cells, bytes;
    static constexpr double MB = 1.e6;
#ifdef __CUDACC__
    size_t available{}, total{};
    cudaDeviceProp device{};
#endif
    Performance(const char* name, size_t n, size_t storage) : binary(name), cells(n), bytes(storage) {
#ifdef __CUDACC__
        auto check = [](cudaError_t status) {
            if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        };
        int id;
        check(cudaGetDevice(&id));
        check(cudaGetDeviceProperties(&device, id));
        check(cudaMemGetInfo(&available, &total));
#endif
    }
    void preflight() const {
        std::cout << "dry_run binary=" << binary << " n_cells=" << cells << " est_mem_bytes=" << bytes
                  << " est_mem_mb=" << std::setprecision(12) << bytes / MB
#ifdef __CUDACC__
                  << " gpu_name=" << std::quoted(device.name) << " vram_free_mb=" << available / MB
                  << " vram_total_mb=" << total / MB
#endif
                  << std::endl;
#ifdef __CUDACC__
        if (bytes > .95 * available)
            throw std::runtime_error("estimated GPU buffers exceed 95% of free VRAM");
#endif
    }
    void write(const std::string& path, int steps, double time, double seconds, double updates) const {
        if (path.empty()) return;
        std::ofstream out(path);
        out << std::setprecision(17) << "{\n  \"binary\": " << std::quoted(binary)
            << ",\n  \"n_cells\": " << cells << ",\n  \"steps\": " << steps << ",\n  \"final_time\": " << time
            << ",\n  \"wall_s\": " << seconds
            << ",\n  \"ms_per_step\": " << (steps ? seconds * 1000 / steps : 0.)
            << ",\n  \"mcups\": " << (seconds > 0 ? updates / seconds / 1.e6 : 0.)
            << ",\n  \"est_mem_mb\": " << bytes / MB
#ifdef __CUDACC__
            << ",\n  \"gpu_name\": " << std::quoted(device.name) << ",\n  \"vram_total_mb\": " << total / MB
#endif
            << "\n}\n";
        out.close();
        if (!out) throw std::runtime_error("cannot write performance JSON " + path);
    }
};
} // namespace reliability
