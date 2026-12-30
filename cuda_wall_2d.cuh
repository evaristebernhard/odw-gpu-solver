#pragma once
// Bottom faces of the structured CUDA mesh. Areas, loads and powers use
// a one-metre span. All geometry is invariant under the solver's rigid ALE.
#include "reliability_2d.hpp"
#include "cuda_volume.cuh"

namespace odw2d::wall_cuda {

struct Face {
    double nx, ny, length, distance, volume;
};

struct Wall {
    const MechParams* mp;
    const double *area, *sx, *sy, *distance;
    size_t cells;
    int first, count;
    double dx, tw;
    bool neq, noslip;

    __device__ Face face(int i) const {
        if (!area) return {0., -1., dx, .5*dx, dx*dx};
        const double len = hypot(sx[i], sy[i]);
        return {-sx[i]/len, -sy[i]/len, len, distance[i], area[i]};
    }
};

struct Cell {
    double rho, y[NS], u, v, p, T, tv, cv, mu, conductivity;

    __device__ void read(const Wall& w, int i, const double* field, const double* hints) {
        double state[NVAR], sound;
        for (int k = 0; k < NVAR; ++k) state[k] = field[k*w.cells+i];
        T = tv = hints[i];
        conserved_to_primitive(*w.mp, state, w.neq, rho, y, u, v, p, T, tv, sound, &cv);
        mu = sutherland_mu(T);
        conductivity = mu*(cv+p/(rho*T))/.72;
    }

    // Solve e(T') - e(T) = beta * (Tw - T') at fixed composition,
    // density, momentum and (in NEQ) vibrational energy. Freeze lambda at T.
    // For EQ the linear term beta*T' augments the existing energy inversion.
    __device__ double energy_change(const Wall& w, double beta) const {
        double change = cv*(beta/(cv+beta))*(w.tw-T);
        if (w.neq || !w.mp->n_total_modes) return change;
        double frozen = 0.;
        for (int k = 0; k < NS; ++k) frozen += y[k]*w.mp->sp[k].cv_tr;
        double vib = mixture_ev(*w.mp, y, T);
        double target = frozen*T + vib + beta*w.tw;
        double next = equilibrium(*w.mp, y, frozen+beta, target, T+change/cv).temperature;
        // Avoid subtracting nearly equal energies for small time steps
        // and nearly equal temperatures in the stiff limit.
        return beta <= cv ? beta*(w.tw-next) :
            frozen*(next-T) + (mixture_ev(*w.mp, y, next)-vib);
    }
};

__global__ void exchange(Wall w, const double* dt, const double* local, double* field, const double* tv) {
    const int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= w.count) return;
    const int i = w.first+j;
    Face f = w.face(i);
    Cell c;
    c.read(w, i, field, tv);
    const double beta = (local ? local[i] : *dt)*c.conductivity*f.length/(f.distance*f.volume*c.rho);
    field[IDX_RHOE*w.cells+i] += c.rho*c.energy_change(w, beta);
}

struct Result {
    double area, p, T, tv, fx, fy, vx, vy, heat, minimum, maximum;
    int bad;

    __device__ void merge(const Result& b) {
        bad = bad < b.bad ? bad : b.bad;
        if (b.area == 0.) return;
        minimum = area ? fmin(minimum, b.minimum) : b.minimum;
        maximum = area ? fmax(maximum, b.maximum) : b.maximum;
        area += b.area;
        p += b.p;
        T += b.T;
        tv += b.tv;
        fx += b.fx;
        fy += b.fy;
        vx += b.vx;
        vy += b.vy;
        heat += b.heat;
    }
};

struct Sample {
    Wall w;
    const double *field, *tv;
    double motion;

    __device__ bool operator()(size_t j, Result& r) const {
        const int i = w.first+int(j);
        Face f = w.face(i);
        Cell c;
        c.read(w, i, field, tv);
        if (!isfinite(c.T) || !isfinite(c.tv) || !(c.p > 0.)) return false;
        r.p += f.length*c.p;
        r.T += f.length*c.T;
        r.tv += f.length*c.tv;
        r.fx += f.length*c.p*f.nx;
        r.fy += f.length*c.p*f.ny;
        if (w.noslip) {
            const double v = c.v-motion, un = c.u*f.nx+v*f.ny;
            const double shear = f.length*c.mu/f.distance;
            r.vx += shear*(c.u-un*f.nx);
            r.vy += shear*(v-un*f.ny);
        }
        if (w.tw) {
            double q = c.conductivity*(c.T-w.tw)/f.distance;
            r.heat += f.length*q;
            r.minimum = r.area ? fmin(r.minimum, q) : q;
            r.maximum = r.area ? fmax(r.maximum, q) : q;
        }
        r.area += f.length;
        return true;
    }
};

class History {
    reliability::SampleStamp last;
    int blocks = 0;
    Result* data = nullptr;
    std::ofstream out;

    static void check(cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
public:
    History() = default;
    History(const History&) = delete;
    History& operator=(const History&) = delete;
    ~History() { if (data) cudaFree(data); }

    void plan(const Options2D& o, int nx, const CurvilinearGridHost& grid, const OversetDevice& ov) {
        const auto& t = o.tcfg;
        const bool enabled = !o.cfg.run.surface_csv.empty();
        if (!t.wall_temperature && !enabled) return;
        const int start = t.i_wedge;
        if (start >= nx)
            throw std::invalid_argument("no bottom wall faces at or after --wedge_x");
        double length = 0.;
        for (int i = start; i < nx; ++i) {
            if (o.cfg.use_overset && overset_bg_kind(ov, i) != overset_detail::field)
                throw std::invalid_argument("overset masks the sampled bottom wall at i=" + std::to_string(i));
            if (!grid.area.empty() && !(grid.y_wall[i] > 0.))
                throw std::invalid_argument("invalid wall distance at i=" + std::to_string(i));
            length += grid.area.empty() ? o.cfg.dx : grid.Lyj[i];
        }
        // A second active wall on the foreground needs a conservative
        // partition of the shared length before it can be heated or counted.
        if (o.cfg.use_overset) {
            for (int i = 0; i < ov.fg_nx; ++i) {
                double x, y;
                ov.fg_center(i, 0, x, y);
                if (x >= o.cfg.wedge_x && y < ov.fg_dx && overset_fg_kind(ov, i) == overset_detail::field)
                    throw std::invalid_argument("active foreground overlaps the sampled bottom wall");
            }
        }
        if (enabled) blocks = reliability::volume_cuda::blocks(nx-start);
        std::cout << "surface_cells=" << nx-start << " bottom_wall_length_m=" << length;
        if (t.wall_temperature) std::cout << " wall_T_K=" << t.wall_temperature;
        std::cout << std::endl;
    }
    size_t bytes() const { return blocks*sizeof(Result); }

    void open(const std::string& path, const Wall& w) {
        if (!blocks) return;
        check(cudaMalloc(&data, bytes()));
        out.open(path);
        if (!out) throw std::runtime_error("cannot open surface CSV " + path);
        out << std::setprecision(17)
            << "step,time_s,kind,name,axis,coordinate_m,area_m2,mdot_kg_s,p_Pa,T_K,Tv_K,Fx_N,Fy_N,Fvx_N,Fvy_N";
        if (w.tw) out << ",wall_T_K,wall_heat_W,wall_q_W_m2,wall_q_min_W_m2,wall_q_max_W_m2";
        out << '\n';
    }

    void sample(int step, double time, const Sample& view) {
        if (!blocks || !last.accepts(step, time)) return;
        using namespace reliability::volume_cuda;
        reduce<false><<<blocks, width>>>(view, view.w.count, data);
        check(cudaGetLastError());
        if (blocks > 1) {
            reduce<true><<<1, width>>>(view, blocks, data);
            check(cudaGetLastError());
        }
        Result r;
        check(cudaMemcpy(&r, data, sizeof(r), cudaMemcpyDeviceToHost));
        if (r.bad != INT_MAX)
            throw reliability::divergence(view.w.first+r.bad, step, time, "invalid bottom wall sample");
        auto number = [&](double v) {
            if (!std::isfinite(v)) throw std::runtime_error("invalid bottom wall aggregate");
            out << ',' << v;
        };
        out << step << ',' << time << ",patch,wall,,";
        for (double v : {r.area, 0., r.p/r.area, r.T/r.area, r.tv/r.area, r.fx, r.fy, r.vx, r.vy}) number(v);
        if (view.w.tw)
            for (double v : {view.w.tw, r.heat, r.heat/r.area, r.minimum, r.maximum}) number(v);
        out << '\n';
        out.flush();
        if (!out) throw std::runtime_error("cannot write bottom wall CSV");
        last = {step, time};
    }
};
} // namespace odw2d::wall_cuda
