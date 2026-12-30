#pragma once
#include "odw2d_common.hpp"
#include "checkpoint_format.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
#include <unistd.h>

namespace restart {

// Fingerprint the numerical inputs, not object padding, addresses, file paths or
// compiler-dependent derived values. An equal species count is not a mechanism ID.
struct Inputs {
    Checksum mechanism, inflow, model, boundary;
    void common(const odw2d::SimConfig& c, const odw2d::MechParams& mp) {
        using namespace odw2d;
        mechanism.fields(NS, NR, ODW_USE_REDUCED_H2_SOLVER, RU);
        for (int i = 0; i < NS; ++i) {
            const auto& s = mp.sp[i];
            mechanism.name(SPECIES_NAMES[i]);
            mechanism.fields(s.W, s.R, s.cv_tr, s.T_mid, s.nasa_lo, s.nasa_hi, s.n_modes);
            for (int j = 0; j < s.n_modes; ++j) mechanism.fields(s.theta_v[j], s.g_v[j]);
        }
        for (int i = 0; i < NR; ++i) {
            const auto& r = mp.rx[i];
            mechanism.fields(r.lhs_count, r.rhs_count, r.third, r.reversible, r.A, r.beta, r.Ta,
                             r.falloff_type, r.neq_type, r.neq_type_r, r.qct_xi, r.cvcv_alpha,
                             r.cvcv_U, r.cvcv_Ed, r.cvcv_mol_sp);
            for (int j = 0; j < r.lhs_count; ++j) mechanism.fields(r.lhs_sp[j], r.lhs_nu[j]);
            for (int j = 0; j < r.rhs_count; ++j) mechanism.fields(r.rhs_sp[j], r.rhs_nu[j]);
            if (r.third) mechanism.fields(r.eff);
            if (r.falloff_type) mechanism.fields(r.A_low, r.beta_low, r.Ta_low, r.troe);
        }
        const auto& p = c.inflow.profile;
        inflow.fields(c.p1, c.T1, c.Ma1, c.phi, c.theta_deg, c.Ly, p.phi0, p.phi1, p.T0, p.T1,
                      p.M0, p.M1, p.delta, p.wave, p.amp.p, p.amp.T, p.amp.Mach, p.amp.phi,
                      p.freq, p.step, p.width, p.time_series, p.count);
        for (const auto& row : c.inflow.table)
            inflow.fields(row.x, row.value.p, row.value.T, row.value.Mach, row.value.phi);
        if (p.space_time) {
            inflow.name("time-height");
            for (const auto& row : c.inflow.table) inflow.fields(row.time);
        }
#ifdef __CUDACC__
        if (p.basis) {
            inflow.name("inlet_species");
            inflow.fields(p.basis);
            inflow.array(c.inflow.fractions);
        }
#endif
        if (c.independent_tv()) {
            inflow.name("Tv");
            inflow.fields(c.Tv1, p.Tv0, p.Tv1, p.amp.Tv);
            for (const auto& row : c.inflow.table) inflow.fields(row.value.Tv);
        }
        if (!c.initial_boxes.empty()) {
            inflow.name("initial_boxes");
            inflow.fields(uint64_t(c.initial_boxes.size()));
            for (const auto& b : c.initial_boxes) {
                inflow.fields(b.lo, b.hi, b.p, b.T, b.Tv, b.Mach, b.phi, b.has_theta, b.theta);
#ifdef __CUDACC__
                if (b.mix.basis) {
                    inflow.name("initial_composition");
                    inflow.fields(b.mix.basis, b.mix.ratios);
                }
                if (b.has_velocity) {
                    inflow.name("initial_velocity");
                    inflow.fields(b.velocity);
                }
                if (b.radial.axes) {
                    inflow.name("initial_radius");
                    const auto& r = b.radial;
                    inflow.fields(r.axes, r.x, r.y, r.z, r.inner, r.outer);
                }
#endif
            }
        }
#ifdef ODW_CUSTOM_MECH
        inflow.fields(mp.inflow_y);
#elif defined(__CUDACC__)
        if (mp.fixed_composition) {
            inflow.name("fixed_mixture");
            inflow.fields(mp.inflow_y);
        }
#endif
        model.fields(c.chem, c.cfl, c.move_vy, c.move_amp, c.move_freq);
#ifdef __CUDACC__
        if (c.vt_only) model.name("vt_only");
        else if (c.chem && c.is_neq && ODW_USE_REDUCED_H2_SOLVER) {
            if (!c.independent_tv()) model.name("vt_all_active");
            model.name("h2_cvcv_shi_eq5");
        }
        if (c.run.chem_budget.customized()) {
            model.name("cuda_chem_substeps");
            model.fields(c.run.chem_budget.limit, c.run.chem_budget.strict);
        }
#endif
        if (c.dt_max < std::numeric_limits<double>::max()) {
            model.name("dt_max");
            model.fields(c.dt_max);
        }
    }
};

struct Layout {
    uint32_t dimension, nx, ny, fx, fy, neq, turb;
    uint64_t mesh;
    Inputs inputs;
    Header header() const {
        return {magic_v2, version_v2, dimension, uint32_t(odw2d::NS), nx, ny, fx, fy, neq, turb,
                mesh, inputs.mechanism.value, inputs.inflow.value, inputs.model.value, inputs.boundary.value};
    }
    size_t count() const {
        const auto n = header().count();
        if (n > std::vector<double>().max_size()) throw std::runtime_error("checkpoint size overflow");
        return size_t(n);
    }
};

struct Frame : Clock {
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
    int loaded_step = 0;

    explicit Checkpoint(Layout l) : layout(l) {}
    void initialize(const odw2d::SimConfig& cfg) {
        const auto& opts = cfg.run;
        opts.validate();
        const bool plane = layout.dimension == 2;
        const bool overset = layout.fx != 0;
        const auto prefix = cfg.out_prefix + (plane ? (cfg.is_neq ? "_neq" : "_eq") : "");
        if (opts.init_only) cfg.check_snapshot(prefix, "_init", overset);
        if (plane && cfg.grid_file.empty() && !opts.init_only) opts.separate_output(prefix + "_probes.csv");
        const auto tag = plane || overset ? "_snap" : "_";
        if (!opts.init_only && cfg.tecplot) opts.reserve_series(prefix + tag, ".dat");
        if (!opts.init_only && cfg.vtk) {
            opts.reserve_series(prefix + tag, ".vtk");
            if (overset) opts.reserve_series(prefix + "_fg" + tag, ".vtk");
        }
        if (!opts.load.empty()) {
            load(opts.load, cfg.t_end);
            loaded_step = current.step;
            if (cfg.max_steps && cfg.max_steps < current.step)
                throw std::invalid_argument("--max_steps precedes checkpoint step");
        }
    }
    bool due(const reliability::Options& opts, int step) const {
        // Never replace a good checkpoint with an older state during replay.
        return step > loaded_step && opts.checkpoint_due(step);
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
        auto header = layout.header();
        header.visit(expect);
        for (auto* f : {&current, &previous}) {
            bytes(&f->time, sizeof(f->time));
            bytes(&f->step, sizeof(f->step));
            bytes(&f->wall, sizeof(f->wall));
            if (reading) f->data.resize(layout.count());
            if (f->data.size() != layout.count()) throw std::runtime_error("checkpoint field size mismatch");
            bytes(f->data.data(), f->data.size() * sizeof(double));
            f->check();
        }
        current.check_previous(previous);
        expect(checksum.value, "checksum (corrupt file)");
        for (auto* f : {&current, &previous}) {
            const size_t n = size_t(layout.nx) * layout.ny;
            const size_t width = layout.count() / (n + size_t(layout.fx) * layout.fy);
            for (size_t i = 0; i < f->data.size(); ++i) {
                if (std::isfinite(f->data[i])) continue;
                const size_t count = i < n * width ? n : size_t(layout.fx) * layout.fy;
                const size_t off = i < n * width ? i : i - n * width;
                const auto index = decode(header, count, off);
                throw reliability::divergence(index.cell, f->step, f->time, "non-finite checkpoint state");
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
        // An initial checkpoint has no earlier CFL interval to replay.
        if (current.step == 0 && previous.data.empty()) previous = current;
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
            std::cout << "checkpoint_step=" << current.step << " time_s=" << std::defaultfloat
                      << std::setprecision(17) << current.time << " file=" << std::quoted(path) << std::endl;
        } catch (...) {
            std::remove(tmp.c_str());
            throw;
        }
    }
};
} // namespace restart
