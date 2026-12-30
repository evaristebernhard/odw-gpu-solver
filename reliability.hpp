#pragma once
#include "mech_data.cuh"
#include "mesh_quality.hpp"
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
#include <vector>
#ifdef __CUDACC__
#include "cuda_device.cuh"
#include "cuda_chem_control.cuh"
#endif

namespace reliability {
// Mechanism names can contain commas (for example some hydrocarbon isomers).
inline std::string csv_header(const std::string& name) {
    if (name.find_first_of(",\"\r\n") == std::string::npos) return name;
    std::string quoted = "\"";
    for (char c : name) {
        if (c == '"') quoted += '"';
        quoted += c;
    }
    return quoted + '"';
}

// A restart first publishes the loaded state. CFL replay can visit earlier
// steps, revisit the identical endpoint or extend the last clipped step.
// Only the last of these advances time at an unchanged step number.
struct SampleStamp {
    int step = -1;
    double time = -1.;
    bool accepts(int next, [[maybe_unused]] double t) const {
#ifdef __CUDACC__
        if (next == step) return t > time;
#endif
        return next > step;
    }
};

struct Options {
    mesh_quality::Limits quality;
    std::string save, load, perf, history, point_csv, stop_file, surface_csv, heat_csv;
    std::vector<std::string> inputs, point_specs;
    bool dry = false, init_only = false, conservation = false;
#ifdef __CUDACC__
    bool history_species = false, point_rates = false, rate_pairs = false;
    bool heat_reactions = false, heat_field = false;
    ChemBudget chem_budget;
    double chem_preview_dt = 0.;
    bool cfl_preview = false;
    DeviceChoice gpu;
#endif
    int restart_every = 0, history_every = 0, point_every = 0, surface_every = 0, heat_every = 0;
    double point_max_dist = 0, wall_limit_s = 0;

    static int interval(const std::string& key, const std::string& value) {
        int n = 0;
        auto end = value.data() + value.size();
        auto result = std::from_chars(value.data(), end, n);
        if (result.ec != std::errc{} || result.ptr != end || n < 1)
            throw std::invalid_argument(key + " expects a positive integer");
        return n;
    }
    bool checkpoint_due(int step) const { return restart_every && step % restart_every == 0; }
    bool stop_requested() const {
        if (stop_file.empty()) return false;
        const auto status = std::filesystem::status(stop_file);
        if (!std::filesystem::exists(status)) return false;
        if (!std::filesystem::is_regular_file(status))
            throw std::invalid_argument("--stop_file expects a regular file path");
        return true;
    }
    int sample_interval() const { return history.empty() ? 0 : (history_every ? history_every : 100); }
    int point_interval() const { return point_specs.empty() ? 0 : (point_every ? point_every : 100); }
    int surface_interval() const { return surface_csv.empty() ? 0 : (surface_every ? surface_every : 100); }
    int heat_interval() const { return heat_csv.empty() ? 0 : (heat_every ? heat_every : 100); }
    bool history_due(int step) const { return !history.empty() && step % sample_interval() == 0; }
    bool point_due(int step) const { return !point_specs.empty() && step % point_interval() == 0; }
    bool surface_due(int step) const { return !surface_csv.empty() && step % surface_interval() == 0; }
    bool heat_due(int step) const { return !heat_csv.empty() && step % heat_interval() == 0; }
    bool sample_due(int step) const {
        return history_due(step) || point_due(step) || surface_due(step) || heat_due(step);
    }
    // A step boundary can stop a graph batch without modifying the numerical dt.
    int next_event(int step) const {
        int distance = INT_MAX - step;
        for (int n : {restart_every, sample_interval(), point_interval(), surface_interval(), heat_interval()})
            if (n) distance = std::min(distance, n - step % n);
        return step + distance;
    }

    static void distinct(const std::string& a, const std::string& b) {
        if (a.empty() || b.empty()) return;
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::weakly_canonical(fs::absolute(a)) == fs::weakly_canonical(fs::absolute(b)) ||
            fs::equivalent(a, b, ec))
            throw std::invalid_argument("conflicting file paths: " + a + " and " + b);
    }
    void separate_output(const std::string& path) const {
        for (const auto* file : {&load, &save, &perf, &history, &point_csv, &stop_file, &surface_csv, &heat_csv})
            distinct(*file, path);
        for (const auto& input : inputs) distinct(input, path);
    }
    // Reserve the numeric series before opening any output. Individual
    // snapshots are checked again for hard links or symlinks at write time.
    void reserve_series(const std::string& prefix, const std::string& suffix) const {
        namespace fs = std::filesystem;
        const auto stem = fs::path(prefix);
        const auto name = stem.filename().string();
        auto check = [&](const std::string& path) {
            if (path.empty()) return;
            const fs::path p(path);
            const auto f = p.stem().string();
            if (p.extension() != suffix || f.size() <= name.size() || f.compare(0, name.size(), name) ||
                f.find_first_not_of("0123456789", name.size()) != std::string::npos) return;
            if (fs::weakly_canonical(fs::absolute(p).parent_path()) ==
                fs::weakly_canonical(fs::absolute(stem).parent_path()))
                throw std::invalid_argument("conflicting file paths: " + path + " matches snapshot series");
        };
        for (const auto* file : {&load, &save, &perf, &history, &point_csv, &stop_file, &surface_csv, &heat_csv})
            check(*file);
        for (const auto& input : inputs) check(input);
    }
    void validate() const {
        if (restart_every && save.empty())
            throw std::invalid_argument("--restart_every requires --restart_save");
        if (history_every && history.empty())
            throw std::invalid_argument("--history_every requires --history_csv");
#ifdef __CUDACC__
        if (history_species && history.empty())
            throw std::invalid_argument("--history_species requires --history_csv");
        if (point_rates && point_specs.empty())
            throw std::invalid_argument("--point_rates requires --point_probe");
        if (rate_pairs && !point_rates)
            throw std::invalid_argument("--rate_pairs requires --point_rates 1");
        if (heat_every && heat_csv.empty())
            throw std::invalid_argument("--heat_every requires --heat_csv");
        if (heat_reactions && heat_csv.empty())
            throw std::invalid_argument("--heat_reactions requires --heat_csv");
#endif
        if (surface_every && surface_csv.empty())
            throw std::invalid_argument("--surface_every requires --surface_csv");
        if (point_specs.empty() && (!point_csv.empty() || point_every || point_max_dist))
            throw std::invalid_argument("point output options require --point_probe");
        if (!point_specs.empty() && point_csv.empty())
            throw std::invalid_argument("--point_probe requires --point_csv");
        distinct(perf, load);
        distinct(perf, save);
        distinct(history, load);
        distinct(history, save);
        distinct(history, perf);
        for (const auto* file : {&load, &save, &perf, &history}) distinct(point_csv, *file);
        for (const auto* file : {&load, &save, &perf, &history, &point_csv, &stop_file})
            distinct(surface_csv, *file);
        for (const auto* file : {&load, &save, &perf, &history, &point_csv, &stop_file, &surface_csv})
            distinct(heat_csv, *file);
        if (!stop_file.empty()) {
            stop_requested();
            for (const auto* file : {&load, &save, &perf, &history, &point_csv}) distinct(stop_file, *file);
            for (const auto& input : inputs) distinct(stop_file, input);
        }
        for (const auto& input : inputs)
            for (const auto* out : {&save, &perf, &history, &point_csv, &surface_csv, &heat_csv}) distinct(input, *out);
    }

    bool parse(const std::string& key, const std::string& value) {
        if (quality.parse(key, value)) return true;
        if (key == "--grid" || key == "--inflow_csv" || key == "--mesh_file" ||
            key == "--msh" || key == "--bc_file")
            inputs.push_back(value);
        if (key == "--polymesh")
            for (const auto* part : {"points", "faces", "owner", "neighbour", "boundary"})
                inputs.push_back(value + "/" + part);
        if (key == "--restart_save")
            save = value;
        else if (key == "--restart_every")
            restart_every = interval(key, value);
        else if (key == "--restart_load")
            load = value;
        else if (key == "--stop_file") {
            if (value.empty()) throw std::invalid_argument("--stop_file expects a path");
            stop_file = value;
        }
        else if (key == "--wall_limit_s") {
            size_t used;
            wall_limit_s = std::stod(value, &used);
            if (used != value.size() || !std::isfinite(wall_limit_s) || !(wall_limit_s > 0))
                throw std::invalid_argument("--wall_limit_s expects a positive duration in seconds");
        }
        else if (key == "--perf_json")
            perf = value;
        else if (key == "--history_csv")
            history = value;
        else if (key == "--history_every")
            history_every = interval(key, value);
#ifdef __CUDACC__
        else if (key == "--device")
            gpu.parse(value);
        else if (key == "--heat_csv")
            heat_csv = value;
        else if (key == "--heat_every")
            heat_every = interval(key, value);
        else if (key == "--heat_reactions" || key == "--heat_field") {
            if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
            (key == "--heat_field" ? heat_field : heat_reactions) = value == "1";
        }
        else if (key == "--cfl_preview") {
            if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
            cfl_preview = value == "1";
        }
        else if (key == "--chem_max_substeps")
            chem_budget.limit = interval(key, value);
        else if (key == "--chem_preview_dt") {
            std::size_t used;
            try {
                chem_preview_dt = std::stod(value, &used);
            } catch (const std::logic_error&) {
                throw std::invalid_argument(key + " expects a finite interval above 1e-18 seconds");
            }
            if (used != value.size() || !std::isfinite(chem_preview_dt) || !(chem_preview_dt > 1.e-18))
                throw std::invalid_argument(key + " expects a finite interval above 1e-18 seconds");
        }
        else if (key == "--chem_strict") {
            if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
            chem_budget.strict = value == "1";
        }
        else if (key == "--history_species" || key == "--point_rates" || key == "--rate_pairs") {
            if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
            if (key == "--history_species") history_species = value == "1";
            else if (key == "--point_rates") point_rates = value == "1";
            else rate_pairs = value == "1";
        }
#endif
        else if (key == "--point_probe")
            point_specs.push_back(value);
        else if (key == "--point_csv")
            point_csv = value;
        else if (key == "--point_every")
            point_every = interval(key, value);
        else if (key == "--point_max_dist") {
            size_t used;
            point_max_dist = std::stod(value, &used);
            if (used != value.size() || !std::isfinite(point_max_dist) || !(point_max_dist > 0))
                throw std::invalid_argument("--point_max_dist expects a positive distance in metres");
        }
        else if (key == "--dry_run" || key == "--init_only" || key == "--check_conservation") {
            if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
            if (key == "--dry_run") dry = value == "1";
            else if (key == "--init_only") init_only = value == "1";
            else conservation = value == "1";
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

// Optional cooperative stops only take effect on an accepted background
// state. A restart can replay an earlier CFL interval. Do not publish a
// checkpoint from that replay before passing the state the user loaded.
struct RunControl {
    const Options& options;
    const double end;
    const int limit, loaded_step;
    const char* reason = nullptr;

    RunControl(const Options& opts, double tend, int max_steps, int step, double t)
        : options(opts), end(tend), limit(max_steps), loaded_step(step) {
        if (opts.init_only) reason = "init_only";
        else if (!reached(step, t) && opts.stop_requested()) reason = "stop_file";
    }
    bool running() const { return reason == nullptr; }
    bool controlled() const { return options.wall_limit_s > 0 || !options.stop_file.empty(); }
    bool reached(int step, double t) {
        if (t >= end) reason = "tend";
        else if (limit && step >= limit) reason = "max_steps";
        else if (step == INT_MAX) throw std::overflow_error("step count exceeds INT_MAX");
        return !running();
    }
    void accepted(int step, double t, Clock::time_point start) {
        if (reached(step, t) || step <= loaded_step || !controlled()) return;
        if (options.stop_requested()) reason = "stop_file";
        else if (options.wall_limit_s > 0 &&
                 std::chrono::duration<double>(Clock::now() - start).count() >= options.wall_limit_s)
            reason = "wall_limit_s";
    }
};

#ifdef __CUDACC__
struct SnapshotStats {
    uint64_t zones = 0, cells = 0, tiles = 0, field_bytes = 0, mask_bytes = 0, heat_bytes = 0, status_bytes = 0;
    void write(std::ostream& out) const {
        if (!zones) return;
        out << ",\n  \"snapshot_transfers\": {\"zones\":" << zones << ",\"cells\":" << cells
            << ",\"field_tiles\":" << tiles << ",\"fields_bytes\":" << field_bytes
            << ",\"mask_bytes\":" << mask_bytes << ",\"heat_bytes\":" << heat_bytes
            << ",\"status_bytes\":" << status_bytes
            << ",\"d2h_bytes\":" << field_bytes+mask_bytes+heat_bytes+status_bytes << '}';
    }
};
#endif
struct Performance {
    mesh_quality::Reports meshes;
    const char* binary;
    size_t cells, bytes;
    static constexpr double MB = 1.e6;
#ifdef __CUDACC__
    size_t available{}, total{};
    int device_id{};
    cudaDeviceProp device{};
    ChemReport chemistry{};
    SnapshotStats snapshots{};
    std::string chem_preview, cfl_preview;
#endif
    Performance(const char* name, size_t n, size_t storage) : binary(name), cells(n), bytes(storage) {
#ifdef __CUDACC__
        cuda_status(cudaGetDevice(&device_id));
        cuda_status(cudaGetDeviceProperties(&device, device_id));
        cuda_status(cudaMemGetInfo(&available, &total));
#endif
    }
    void preflight() const {
        std::cout << "dry_run binary=" << binary << " n_cells=" << cells << " est_mem_bytes=" << bytes
                  << " est_mem_mb=" << std::setprecision(12) << bytes / MB
#ifdef __CUDACC__
                  << " device_id=" << device_id << " compute_capability=" << device.major << '.' << device.minor
                  << " gpu_name=" << std::quoted(device.name) << " vram_free_mb=" << available / MB
                  << " vram_total_mb=" << total / MB
#endif
                  << std::endl;
#ifdef __CUDACC__
        if (bytes > .95 * available)
            throw std::runtime_error("estimated GPU buffers exceed 95% of free VRAM");
#endif
    }
    void write(const std::string& path, int steps, double time, double seconds, double updates,
               const RunControl& control, int final_step) const {
        if (control.running()) throw std::logic_error("missing stop reason");
#ifdef __CUDACC__
        chemistry.warn();
#endif
        if (control.controlled())
            std::cout << "stop_reason=" << control.reason << " final_step=" << final_step << std::endl;
        if (path.empty()) return;
        std::ofstream out(path);
        out << std::setprecision(17) << "{\n  \"binary\": " << std::quoted(binary)
            << ",\n  \"n_cells\": " << cells << ",\n  \"steps\": " << steps << ",\n  \"final_time\": " << time
            << ",\n  \"stop_reason\": " << std::quoted(control.reason)
            << ",\n  \"loaded_step\": " << control.loaded_step << ",\n  \"final_step\": " << final_step
            << ",\n  \"wall_s\": " << seconds
            << ",\n  \"ms_per_step\": " << (steps ? seconds * 1000 / steps : 0.)
            << ",\n  \"mcups\": " << (seconds > 0 ? updates / seconds / 1.e6 : 0.)
            << ",\n  \"est_mem_mb\": " << bytes / MB;
#ifdef __CUDACC__
        out << ",\n  \"device_id\": " << device_id << ",\n  \"compute_capability\": \""
            << device.major << '.' << device.minor << "\",\n  \"gpu_name\": " << std::quoted(device.name)
            << ",\n  \"vram_total_mb\": " << total / MB << ",\n  \"vram_free_mb\": " << available / MB;
        chemistry.write(out);
        snapshots.write(out);
        if (!chem_preview.empty()) out << ",\n  \"chem_preview\": [" << chem_preview << "]";
        if (!cfl_preview.empty()) out << ",\n  \"cfl_preview\": [" << cfl_preview << "]";
#endif
        if (!meshes.entries.empty()) out << ",\n  \"mesh_quality\": [" << meshes.entries << "]";
        out << "\n}\n";
        out.close();
        if (!out) throw std::runtime_error("cannot write performance JSON " + path);
    }
};
} // namespace reliability
