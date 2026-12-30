#pragma once
#include "reliability.hpp"
#ifdef __CUDACC__
#include "cuda_rates.cuh"
#endif
#include <array>
#include <limits>
#include <set>

namespace reliability {

// A probe follows a fixed active cell as the grid translates. Locations
// are chosen once on the initial mesh. Ties prefer the first cell visited.
struct PointIndex {
    size_t cell;
    bool foreground;
};
struct PointValues {
    double rho, p, T, Tv, u, v, w, mach, Y[odw2d::NS];
};
struct PointLocation {
    std::string name;
    std::array<double, 3> target{}, centre{};
    double distance = std::numeric_limits<double>::infinity();
    PointIndex index{};

    PointLocation(const std::string& spec, int dim) {
        auto invalid = [&] {
            throw std::invalid_argument("invalid --point_probe '" + spec +
                                        (dim == 2 ? "' (use name:x,y)" : "' (use name:x,y,z)"));
        };
        size_t pos = spec.find(':');
        if (pos == std::string::npos || !pos) invalid();
        name = spec.substr(0, pos);
        auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); };
        if (!letter(name.front())) invalid();
        for (char c : name)
            if (!letter(c) && !(c >= '0' && c <= '9') && c != '_' && c != '-' && c != '.') invalid();
        for (int j = 0; j < dim; ++j) {
            const auto end = spec.find(',', pos + 1);
            if ((end == std::string::npos) != (j == dim - 1)) invalid();
            const auto value = spec.substr(pos + 1, end - pos - 1);
            size_t used = 0;
            try { target[j] = std::stod(value, &used); }
            catch (const std::exception&) { invalid(); }
            if (used != value.size() || !std::isfinite(target[j])) invalid();
            pos = end;
        }
    }
};

#ifdef __CUDACC__
template <class View>
__global__ void gather_points(const PointIndex* cells, size_t n, View view, PointValues* values) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) values[i] = view(cells[i]);
}

// Keep the ordinary sample kernel identical with diagnostics on and off.
// Inlining kinetics into it can change rounding in the primitive decode.
template <class View>
__global__ void gather_point_rates(const PointIndex* cells, size_t n, View view,
                                   const PointValues* values, double* rates, int width) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) view.rates(cells[i], values[i].T, values[i].Tv, odw2d::RateRow(rates, i, width));
}
#endif

class PointLog {
    std::vector<PointLocation> locations;
    std::vector<PointValues> values;
    std::ofstream out;
    SampleStamp last;
#ifdef __CUDACC__
    PointIndex* device_cells = nullptr;
    PointValues* device_values = nullptr;
    double* device_rates = nullptr;
    int rate_width;
    std::vector<double> rates;
    static void check(cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    }
#endif

  public:
    explicit PointLog(const Options& opts, int dim) {
#ifdef __CUDACC__
        rate_width = odw2d::rate_columns(opts.point_rates, opts.rate_pairs);
#endif
        std::set<std::string> names;
        for (const auto& spec : opts.point_specs) {
            locations.emplace_back(spec, dim);
            if (!names.insert(locations.back().name).second)
                throw std::invalid_argument("duplicate --point_probe name " + locations.back().name);
        }
    }
    PointLog(const PointLog&) = delete;
    PointLog& operator=(const PointLog&) = delete;
#ifdef __CUDACC__
    ~PointLog() {
        if (device_rates) cudaFree(device_rates);
        if (device_values) cudaFree(device_values);
        if (device_cells) cudaFree(device_cells);
    }
#endif
    bool enabled() const { return !locations.empty(); }
    size_t bytes() const {
#ifdef __CUDACC__
        return locations.size() * (sizeof(PointIndex) + sizeof(PointValues) + rate_width * sizeof(double));
#else
        return locations.size() * (sizeof(PointLocation) + sizeof(PointValues));
#endif
    }
    void consider(size_t i, bool fg, double x, double y, double z = 0) {
        for (auto& p : locations) {
            const double dx = x - p.target[0], dy = y - p.target[1], dz = z - p.target[2];
            const double r = std::hypot(dx, dy, dz);
            if (r < p.distance) {
                p.centre = {x, y, z};
                p.distance = r;
                p.index = {i, fg};
            }
        }
    }
    void verify(const Options& opts) const {
        for (const auto& p : locations) {
            if (!std::isfinite(p.distance))
                throw std::invalid_argument("no active cell for --point_probe " + p.name);
            std::ostringstream line;
            line << std::setprecision(17) << "point_probe=" << p.name
                 << " grid=" << (p.index.foreground ? "fg" : "bg") << " cell=" << p.index.cell
                 << " x_m=" << p.centre[0] << " y_m=" << p.centre[1] << " z_m=" << p.centre[2]
                 << " distance_m=" << p.distance;
            if (opts.point_max_dist > 0 && p.distance > opts.point_max_dist)
                throw std::invalid_argument(line.str() + " exceeds --point_max_dist");
            std::cout << line.str() << '\n';
        }
    }
    void open(const Options& opts) {
        if (!enabled() || opts.dry) return;
        values.resize(locations.size());
#ifdef __CUDACC__
        std::vector<PointIndex> cells;
        for (const auto& p : locations) cells.push_back(p.index);
        check(cudaMalloc(&device_cells, cells.size() * sizeof(PointIndex)));
        check(cudaMalloc(&device_values, cells.size() * sizeof(PointValues)));
        if (rate_width) {
            rates.resize(cells.size() * rate_width);
            check(cudaMalloc(&device_rates, rates.size() * sizeof(double)));
        }
        check(cudaMemcpy(device_cells, cells.data(), cells.size() * sizeof(PointIndex), cudaMemcpyHostToDevice));
#endif
        out.open(opts.point_csv);
        if (!out) throw std::runtime_error("cannot open point CSV " + opts.point_csv);
        out << "step,time_s,name,grid,cell,x_m,y_m,z_m,distance_m,rho_kg_m3,p_Pa,T_K,Tv_K,u_m_s,v_m_s,w_m_s,Mach";
        for (const std::string name : odw2d::SPECIES_NAMES) out << ',' << csv_header("Y_" + name);
#ifdef __CUDACC__
        if (rate_width) odw2d::rate_header(out, rate_width);
#endif
        out << '\n' << std::setprecision(17);
    }
    template<class View> void sample(int step, double t, double dy, View view) {
        if (!enabled() || !last.accepts(step, t)) return;
#ifdef __CUDACC__
        const size_t n = locations.size();
        gather_points<<<(n + 63) / 64, 64>>>(device_cells, n, view, device_values);
        check(cudaGetLastError());
        if (rate_width) {
            gather_point_rates<<<(n + 63) / 64, 64>>>(device_cells, n, view, device_values, device_rates, rate_width);
            check(cudaGetLastError());
        }
        check(cudaMemcpy(values.data(), device_values, n * sizeof(PointValues), cudaMemcpyDeviceToHost));
        if (rate_width) {
            check(cudaMemcpy(rates.data(), device_rates, rates.size() * sizeof(double), cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < rates.size(); ++j) {
                if (!std::isfinite(rates[j])) {
                    const auto& bad = locations[j / rate_width];
                    throw divergence(bad.index.cell, step, t, ("non-finite point rate " + bad.name).c_str());
                }
            }
        }
#else
        for (size_t j = 0; j < locations.size(); ++j)
            values[j] = view(locations[j].index);
#endif
        for (size_t j = 0; j < locations.size(); ++j) {
            const auto& p = locations[j];
            const auto& q = values[j];
            bool ok = q.rho > 0 && q.p > 0 && q.T > 0 && q.Tv > 0;
            for (double a : {t, dy, q.rho, q.p, q.T, q.Tv, q.u, q.v, q.w, q.mach}) ok &= std::isfinite(a);
            for (double a : q.Y) ok &= std::isfinite(a);
            if (!ok) throw divergence(p.index.cell, step, t, "invalid point probe sample");
            out << step << ',' << t << ',' << p.name << ',' << (p.index.foreground ? "fg" : "bg")
                << ',' << p.index.cell << ',' << p.centre[0] << ',' << p.centre[1] + dy << ',' << p.centre[2]
                << ',' << p.distance << ',' << q.rho << ',' << q.p << ',' << q.T << ',' << q.Tv
                << ',' << q.u << ',' << q.v << ',' << q.w << ',' << q.mach;
            for (double a : q.Y) out << ',' << a;
#ifdef __CUDACC__
            for (int k = 0; k < rate_width; ++k) out << ',' << rates[j * rate_width + k];
#endif
            out << '\n';
        }
        out.flush();
        if (!out) throw std::runtime_error("cannot write point probe CSV");
        last = {step, t};
    }
};
} // namespace reliability
