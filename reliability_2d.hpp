#pragma once
#include "restart_io.hpp"
#include "pressure_history.hpp"
#include "run_history.hpp"
#include "point_probe.hpp"
#include "curvilinear_grid.cuh"
#include "options_2d.hpp"
#ifdef __CUDACC__
#include "cuda_sources.cuh"
#include "cuda_volume.cuh"
#endif

namespace odw2d {
struct InitialBuffers2D {
    double *u = nullptr, *tv = nullptr, *peak = nullptr;
};

template <class ForegroundCentre>
inline void initial_2d(const SimConfig& cfg, const MechParams& mp,
                       const CurvilinearGridHost& grid, int nx, size_t n, size_t nf,
                       ForegroundCentre centre, InitialBuffers2D bg = {}, InitialBuffers2D fg = {}) {
    if (cfg.initial_boxes.empty()) return;
    InitialField field(cfg.initial_boxes, mp, base_inflow(cfg), cfg.is_neq, cfg.theta_deg, 2);
    const bool check_only = cfg.run.dry || !cfg.run.load.empty();
    apply_boxes_2d(field, n, false, check_only, bg.u, bg.tv, bg.peak, [&](size_t p, double& x, double& y) {
        x = grid.xc.empty() ? (p % nx + 0.5) * cfg.dx : grid.xc[p];
        y = grid.yc.empty() ? (p / nx + 0.5) * cfg.dx : grid.yc[p];
    });
    if (nf) apply_boxes_2d(field, nf, true, check_only, fg.u, fg.tv, fg.peak, centre);
    field.report();
}

template<class Centre, class Active>
inline void locate_points_2d(reliability::PointLog& points, const SimConfig& cfg,
                             const CurvilinearGridHost& grid, int nx, size_t n, size_t nf,
                             Centre fg_centre, Active active) {
    if (!points.enabled()) return;
    for (size_t i = 0; i < n; ++i) {
        if (nf && !active(i, false)) continue;
        const double x = grid.xc.empty() ? (i % nx + .5) * cfg.dx : grid.xc[i];
        const double y = grid.yc.empty() ? (i / nx + .5) * cfg.dx : grid.yc[i];
        points.consider(i, false, x, y);
    }
    for (size_t i = 0; i < nf; ++i) {
        if (!active(i, true)) continue;
        double x, y;
        fg_centre(i, x, y);
        points.consider(i, true, x, y);
    }
    points.verify(cfg.run);
}

struct Points2D {
    const MechParams* mp;
    const double *bg, *fg, *bg_tv, *fg_tv;
    size_t nb, nf;
    bool neq;
    ODW_HD double load(reliability::PointIndex index, double* state) const {
        const size_t i = index.cell, n = index.foreground ? nf : nb;
        const auto* u = index.foreground ? fg : bg;
        for (int k = 0; k < NVAR; ++k) state[k] = u[k * n + i];
        return (index.foreground ? fg_tv : bg_tv)[i];
    }
#ifdef __CUDACC__
    __device__ void rates(reliability::PointIndex index, double T, double Tv, RateRow out) const {
        double state[NVAR];
        const double hint = load(index, state);
        evaluate_rates(*mp, state, neq, hint, T, Tv, out);
    }
#endif
    ODW_HD reliability::PointValues operator()(reliability::PointIndex index) const {
        double state[NVAR], a;
        reliability::PointValues q{};
        q.T = 1000.;
        q.Tv = load(index, state);
        conserved_to_primitive(*mp, state, neq, q.rho, q.Y, q.u, q.v, q.p, q.T, q.Tv, a);
        q.mach = sqrt(q.u * q.u + q.v * q.v) / a;
        return q;
    }
};

struct History2D {
    const MechParams* mp;
    const double *state, *hint, *area;
    size_t n;
    double dx;
    bool neq;
#ifdef __CUDACC__
    __device__ double species_density(size_t i, int s) const { return state[size_t(s)*n+i]; }
    __device__ double measure(size_t i) const { return area ? area[i] : dx*dx; }
#endif
    ODW_HD reliability::HistoryCell operator()(size_t i) const {
        double q[NVAR], y[NS], rho, u, v, p, t = 0., tv = hint[i], a;
        for (int k = 0; k < NVAR; ++k) q[k] = state[k * n + i];
        conserved_to_primitive(*mp, q, neq, rho, y, u, v, p, t, tv, a);
        return {area ? area[i] : dx * dx, rho, q[IDX_RHOU], q[IDX_RHOV], 0., q[IDX_RHOE],
                p, t, tv, sqrt(u * u + v * v) / a};
    }
};

inline restart::Layout layout2d(const Options2D& o, int nx, int ny, int fx, int fy,
                                const CurvilinearGridHost& g, const MechParams& mp) {
    restart::Checksum hash;
    restart::Inputs inputs;
    const auto& c = o.cfg;
    if (!c.run.load.empty() || !c.run.save.empty()) {
        inputs.common(c, mp);
        const auto& t = o.tcfg;
        inputs.boundary.fields(t.noslip_wall, c.wedge_x, c.top_outflow);
        inputs.model.fields(c.use_lts, c.use_diffusion, c.lewis_num, t.Pr_t, t.Sc_t, t.use_pysr,
                            t.c0, t.c1, t.c2, t.c3, o.kin, o.win, o.pasr.enabled, o.pasr.C_mix,
                            o.pasr.kappa_min);
        // Older executables silently omitted diffusion on Plot3D and the
        // foreground grid and used a different Cartesian face update.
        if (c.use_diffusion) inputs.model.fields(uint32_t(2));
        // Older harmonic runs froze ALE speed for a GPU batch and integrated
        // wall position with the initial velocity of each interval.
        if (c.harmonic_motion()) inputs.model.fields(uint32_t(0x414c4502));
        if (t.enabled || t.noslip_wall) inputs.model.fields(uint32_t(0x56495302));
#ifdef __CUDACC__
        if (c.inflow.profile.unsteady() && c.inflow_stages == 2)
            inputs.boundary.name("cuda_2d_rk_inlet");
        if (!c.harmonic_motion() && c.cfl_interval() != 10) {
            inputs.model.name("cuda_2d_cfl_interval");
            inputs.model.fields(c.cfl_interval());
        }
        if (fx) {
            inputs.model.name("gpu_overset_fill_every_step");
            inputs.model.name("gpu_overset_foreground_cfl");
        }
        if (t.wall_temperature > 0.) {
            inputs.boundary.name("cuda_2d_implicit_wall_v1");
            inputs.boundary.fields(t.wall_temperature);
        }
#endif
        if (g.area.empty()) hash.add(&c.dx, sizeof(double));
        hash.array(g.x_node);
        hash.array(g.y_node);
        if (fx)
            for (double v : {c.ov_dx, c.ov_x0, c.ov_y0, c.ov_alpha})
                hash.add(&v, sizeof(v));
    }
    return {2,        unsigned(nx),     unsigned(ny), unsigned(fx), unsigned(fy),
            c.is_neq, unsigned(o.mode), hash.value, inputs};
}

template <class T>
inline void fields2d(restart::Frame& f, bool load, size_t& pos, size_t n, double* u, double* tv, double* peak,
                     T* k, T* w
#ifdef __CUDACC__
                     , double* history = nullptr, cudaStream_t stream = nullptr
#endif
) {
    auto field = [&](auto* data, size_t count) {
#ifdef __CUDACC__
        if (history) {
            auto err = cudaMemcpyAsync(history + pos, data, count * sizeof(double), cudaMemcpyDeviceToDevice,
                                       stream);
            if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
            pos += count;
            return;
        }
#endif
        if (load)
            f.restore(pos, data, count);
        else
            f.append(data, count);
    };
    field(u, n * NVAR);
    field(tv, n);
    field(peak, n);
    if (k) {
        field(k, n);
        field(w, n);
    }
}

#ifdef __CUDACC__
struct Volume2D {
    const double *u, *area;
    size_t n;
    double dx;
    __device__ bool operator()(size_t i, reliability::volume_cuda::Record& sum) const {
        double rho = 0;
        for (int j = 0; j < NS; ++j) rho += u[j*n+i];
        sum.add(area ? area[i] : dx*dx, rho, u[IDX_RHOU*n+i], u[IDX_RHOV*n+i], 0., u[IDX_RHOE*n+i]);
        return rho > 0 && isfinite(rho);
    }
};
#else
inline void totals2d(const char* phase, const double* u, size_t n, double dx, const CurvilinearGridHost& g) {
    reliability::Integrals sum;
    for (size_t i = 0; i < n; ++i) {
        double rho = 0;
        for (int j = 0; j < NS; ++j)
            rho += u[j * n + i];
        sum.add(g.area.empty() ? dx * dx : g.area[i], rho, u[IDX_RHOU * n + i], u[IDX_RHOV * n + i], 0.,
                u[IDX_RHOE * n + i]);
    }
    sum.print(phase);
}
#endif

// Check thermal energy before the primitive decoder's temperature floor.
template <class T>
ODW_HD bool healthy2d(const MechParams& mp, bool neq, size_t n, size_t i, const double* u, const double* tv,
                      const T* k, const T* w, double* peak) {
    return ODW_ISFINITE(tv[i]) && (!k || (ODW_ISFINITE(k[i]) && ODW_ISFINITE(w[i]))) &&
           record_pressure<2>(mp, neq, u+i, n, peak ? peak+i : nullptr);
}

#ifdef __CUDACC__
struct Failure2D {
    int step, cell;
    double time;
    int clipped;
    int chemistry = 0;
    bool limit_error = false;
    reliability::ChemBudget budget{};
    reliability::ChemCounts counts{};
};
__device__ inline void chem_failure2d(Failure2D* failure, int cell, const double* time, bool foreground,
                                       bool limit_error) {
    if (atomicCAS(&failure->cell, -1, cell) == -1) {
        failure->time = *time;
        failure->chemistry = foreground ? 2 : 1;
        failure->limit_error = limit_error;
    }
}
__global__ void validate2d(const MechParams* mp, bool neq, int n, const double* u, const double* tv,
                           const double* k, const double* w, Failure2D* failure, const double* time, double* peak) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !healthy2d(*mp, neq, n, i, u, tv, k, w, peak) && atomicCAS(&failure->cell, -1, i) == -1)
        failure->time = *time;
}
__global__ void count_step2d(Failure2D* failure) {
    if (failure->cell < 0) ++failure->step;
}

inline size_t device_bytes2d(const Options2D& o, int nx, int ny, size_t fg, size_t table,
                             const CurvilinearGridHost& grid) {
    const auto& c = o.cfg;
    size_t n = size_t(nx) * ny;
    if (n > INT_MAX || fg > INT_MAX) throw std::invalid_argument("grid exceeds CUDA index range");
    // Two conserved arrays, Tv, peak, CFL, reductions and scalar/probe buffers.
    size_t blocks = (n + 255) / 256;
    size_t doubles = (2 * NVAR + 2) * n + blocks + 2 * std::min<size_t>(blocks, 1024)
                     + NVAR + 2 + 2 * output::probe_width;
    if (c.use_lts) doubles += n;
    if (fg) doubles += (2 * NVAR + 2) * fg + 1 + (fg+255)/256;
    if (!grid.area.empty()) doubles += 3 * n + 2 * (grid.Sxi.size() + grid.Sxj.size());
    if (o.mode == 2) doubles += 6 * (n + fg);
    if (c.inflow.profile.active()) doubles += (size_t(nx) + ny) * (NVAR + 1);
    size_t bytes = sizeof(MechParams) + sizeof(Failure2D) + doubles * sizeof(double) +
                   c.inflow.table.size() * sizeof(InflowPoint) + c.inflow.fractions.size() * sizeof(double);
    if (fg) bytes += (fg + n) * sizeof(int);
    if (o.pasr.enabled) bytes += (n + fg) * sizeof(float);
    if (c.chem) bytes += table;
    if (c.run.conservation)
        bytes += reliability::volume_cuda::blocks(n) * sizeof(reliability::volume_cuda::Record);
    if (c.reactions()) {
        bytes += 2 * sizeof(int) + (n + fg) * (sizeof(int) + sizeof(double));
        if (compact_cuda_sources(c.is_neq, fg != 0)) bytes += (n + fg) * sizeof(int);
    }
    return bytes;
}
#endif
} // namespace odw2d
