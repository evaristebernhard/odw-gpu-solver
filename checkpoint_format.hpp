#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// Keep the wire format independent of the solver, mesh, mechanism and CUDA.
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
    template <class... T> void fields(const T&... x) {
        static_assert((std::is_trivially_copyable_v<T> && ...));
        (add(&x, sizeof(x)), ...);
    }
    void name(const std::string& str) {
        fields(uint64_t(str.size()));
        add(str.data(), str.size());
    }
    template <class T> void array(const std::vector<T>& a) {
        fields(uint64_t(a.size()));
        add(a.data(), a.size() * sizeof(T));
    }
};

constexpr uint64_t magic_v2 = 0x54535257444fULL; // ODWRST
constexpr uint32_t version_v2 = 2;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

// Serialization visits the individual fields in order, never struct padding.
struct Header {
    uint64_t magic = magic_v2;
    uint32_t version = version_v2;
    uint32_t dimension = 0, species = 0, nx = 0, ny = 0, fx = 0, fy = 0, neq = 0, turb = 0;
    uint64_t mesh = 0, mechanism = 0, inflow = 0, model = 0, boundary = 0;
    static constexpr uint64_t bytes = 6*sizeof(uint64_t) + 9*sizeof(uint32_t);
    static constexpr uint64_t clock_bytes = 2*sizeof(double) + sizeof(int32_t);

    template<class F> void visit(F field) {
        field(magic, "magic");
        field(version, "version (expected v2 with input checks)");
        field(dimension, "dimension");
        field(species, "NS");
        field(nx, "nx/cells");
        field(ny, "ny");
        field(fx, "foreground nx/cells");
        field(fy, "foreground ny");
        field(neq, "is_neq");
        field(turb, "turb_model");
        field(mesh, "mesh");
        field(mechanism, "mechanism");
        field(inflow, "inflow");
        field(model, "model or time stepping");
        field(boundary, "boundary conditions");
    }
    uint64_t background() const { return uint64_t(nx)*ny; }
    uint64_t foreground() const { return uint64_t(fx)*fy; }
    uint64_t variables() const { return uint64_t(species) + dimension + 2; }
    uint64_t width() const { return variables() + 2 + (turb == 2 ? 2 : 0); }

    uint64_t count() const {
        if (magic != magic_v2) throw std::runtime_error("incompatible checkpoint magic");
        if (version != version_v2) throw std::runtime_error("incompatible checkpoint version (expected v2)");
        if ((dimension != 2 && dimension != 3) || !species || !nx || !ny || neq > 1 || turb > 2 ||
            (dimension == 2 && ((!fx) != (!fy))) || (dimension == 3 && (ny != 1 || fy != 1 || turb == 1)))
            throw std::runtime_error("invalid checkpoint layout");
        // Check before adding the two cell counts or multiplying by the stride.
        constexpr uint64_t fixed = bytes + 2*clock_bytes + sizeof(uint64_t);
        constexpr uint64_t max_elements = (std::numeric_limits<int64_t>::max()-fixed)/(2*sizeof(double));
        const auto max_cells = max_elements/width();
        if (background() > max_cells || foreground() > max_cells-background())
            throw std::runtime_error("checkpoint size overflow");
        return (background() + foreground()) * width();
    }
    uint64_t file_bytes() const {
        return bytes + 2*(clock_bytes + count()*sizeof(double)) + sizeof(uint64_t);
    }
};

struct Clock {
    double time = 0, wall = 0;
    int32_t step = 0;
    void check() const {
        if (!(time >= 0 && std::isfinite(time) && std::isfinite(wall) && step >= 0))
            throw std::runtime_error("invalid checkpoint clock");
    }
    void check_previous(const Clock& other) const {
        if (other.time > time || other.step > step)
            throw std::runtime_error("invalid checkpoint history");
    }
};

struct FieldIndex {
    uint64_t field, cell;
};

// Index within one grid block. The 2D state is SoA. The 3D state and SST
// variables are interleaved by cell, with two scalar arrays in between.
inline FieldIndex decode(const Header& h, uint64_t cells, uint64_t offset) {
    const auto vars = h.variables();
    if (h.dimension == 3) {
        if (offset < vars*cells) return {offset%vars, offset/vars};
        if (offset >= (vars+2)*cells) {
            offset -= (vars+2)*cells;
            return {vars+2+offset%2, offset/2};
        }
    }
    return {offset/cells, offset%cells};
}
} // namespace restart
