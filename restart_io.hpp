#pragma once
#include "reliability.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
#include <unistd.h>

namespace restart {
// Native-endian, fixed-width fields. Hash the header and both state records,
// including auxiliary fields (peak pressure and equilibrium temperature hints).
struct Checksum {
    uint64_t value = 14695981039346656037ULL;
    void add(const void* data, size_t n) {
        auto p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < n; ++i)
            value = (value ^ p[i]) * 1099511628211ULL;
    }
    template <class T> void array(const std::vector<T>& a) { add(a.data(), a.size() * sizeof(T)); }
};

struct Layout {
    uint32_t dimension, nx, ny, fx, fy, neq, turb;
    uint64_t mesh;
    size_t count() const {
        return (size_t(nx) * ny + size_t(fx) * fy) * (odw2d::NS + dimension + 4 + (turb == 2 ? 2 : 0));
    }
};

struct Frame {
    double time = 0, wall = 0;
    int32_t step = 0;
    std::vector<double> data;

    template <class T> static constexpr size_t width() {
        static_assert(std::is_trivially_copyable_v<T> && (std::is_same_v<T, float> || sizeof(T) % 8 == 0));
        return std::is_same_v<T, float> ? 1 : sizeof(T) / sizeof(double);
    }
    template <class T> void append(const T* src, size_t n) {
        if (!n) return;
        const auto start = data.size();
        data.resize(start + n * width<T>());
#ifdef __CUDACC__
        auto err = cudaMemcpy(data.data() + start, src, n * sizeof(T), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#else
        if constexpr (std::is_same_v<T, float>)
            std::copy_n(src, n, data.data() + start);
        else
            std::memcpy(data.data() + start, src, n * sizeof(T));
#endif
    }
    template <class T> void restore(size_t& pos, T* dst, size_t n) const {
        if (!n) return;
        if (pos + n * width<T>() > data.size()) throw std::runtime_error("restart field size mismatch");
#ifdef __CUDACC__
        auto err = cudaMemcpy(dst, data.data() + pos, n * sizeof(T), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#else
        if constexpr (std::is_same_v<T, float>)
            std::copy_n(data.data() + pos, n, dst);
        else
            std::memcpy(dst, data.data() + pos, n * sizeof(T));
#endif
        pos += n * width<T>();
    }
};

// A shortened final step changes the discretization. Keep the accepted state
// plus the start of the affected CFL interval for continuation past that cut.
struct Checkpoint {
    Layout layout;
    Frame current, previous;

    explicit Checkpoint(Layout l) : layout(l) {}
    void initialize(const reliability::Options& opts, double end) {
        if (!opts.perf.empty() && (opts.perf == opts.save || opts.perf == opts.load))
            throw std::invalid_argument("--perf_json must use a separate path from restart files");
        if (!opts.load.empty()) load(opts.load, end);
    }
    bool resume(double end, int limit) const {
        return current.time < end && (!limit || current.step < limit);
    }
    void transfer(std::iostream& io, bool reading) {
        Checksum checksum;
        auto bytes = [&](void* p, size_t n) {
            if (reading)
                io.read(static_cast<char*>(p), n);
            else
                io.write(static_cast<char*>(p), n);
            if (!io) throw std::runtime_error("truncated checkpoint or I/O failure");
            checksum.add(p, n);
        };
        auto expect = [&](auto value, const char* name) {
            auto actual = value;
            bytes(&actual, sizeof(actual));
            if (value != actual) throw std::runtime_error(std::string("incompatible checkpoint ") + name);
        };
        expect(uint64_t(0x54535257444fULL), "magic"); // ODWRST
        expect(uint32_t(1), "version");
        expect(layout.dimension, "dimension");
        expect(uint32_t(odw2d::NS), "NS");
        expect(layout.nx, "nx/cells");
        expect(layout.ny, "ny");
        expect(layout.fx, "foreground nx/cells");
        expect(layout.fy, "foreground ny");
        expect(layout.neq, "is_neq");
        expect(layout.turb, "turb_model");
        expect(layout.mesh, "mesh");
        for (auto* f : {&current, &previous}) {
            bytes(&f->time, sizeof(f->time));
            bytes(&f->step, sizeof(f->step));
            bytes(&f->wall, sizeof(f->wall));
            if (reading) f->data.resize(layout.count());
            if (f->data.size() != layout.count()) throw std::runtime_error("checkpoint field size mismatch");
            bytes(f->data.data(), f->data.size() * sizeof(double));
            if (!(f->time >= 0 && std::isfinite(f->time) && std::isfinite(f->wall) && f->step >= 0))
                throw std::runtime_error("invalid checkpoint clock");
        }
        if (previous.time > current.time || previous.step > current.step)
            throw std::runtime_error("invalid checkpoint history");
        expect(checksum.value, "checksum (corrupt file)");
        for (auto* f : {&current, &previous}) {
            const size_t n = size_t(layout.nx) * layout.ny;
            const size_t width = layout.count() / (n + size_t(layout.fx) * layout.fy);
            for (size_t i = 0; i < f->data.size(); ++i) {
                if (std::isfinite(f->data[i])) continue;
                const size_t count = i < n * width ? n : size_t(layout.fx) * layout.fy;
                const size_t off = i < n * width ? i : i - n * width;
                const size_t vars = odw2d::NS + layout.dimension + 2;
                size_t cell = off % count;
                if (layout.dimension == 3) {
                    if (off < vars * count)
                        cell = off / vars;
                    else if (off >= (vars + 2) * count)
                        cell = (off - (vars + 2) * count) / 2;
                }
                throw reliability::divergence(cell, f->step, f->time, "non-finite checkpoint state");
            }
        }
        if (reading && io.peek() != EOF) throw std::runtime_error("unexpected trailing checkpoint data");
    }
    void load(const std::string& path, double end) {
        std::fstream in(path, std::ios::binary | std::ios::in);
        if (!in) throw std::runtime_error("cannot open restart checkpoint " + path);
        transfer(in, true);
        if (end < current.time) throw std::runtime_error("--tend precedes checkpoint time");
    }
    void save(const std::string& path) {
        auto tmp = path + ".tmp.XXXXXX";
        int fd = mkstemp(tmp.data());
        if (fd < 0) throw std::runtime_error("cannot create restart checkpoint " + path);
        ::close(fd);
        try {
            std::fstream out(tmp, std::ios::binary | std::ios::out | std::ios::trunc);
            transfer(out, false);
            out.close();
            if (!out || std::rename(tmp.c_str(), path.c_str()))
                throw std::runtime_error("cannot write restart checkpoint " + path);
        } catch (...) {
            std::remove(tmp.c_str());
            throw;
        }
    }
};
} // namespace restart
