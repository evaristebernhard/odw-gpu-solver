#pragma once
#include "odw2d_common.hpp"
#include "k_omega_sst_gpu.cuh"
#include "pasr_tci.cuh"
#include <climits>

namespace odw2d {
struct Options2D {
    SimConfig cfg;
    GpuTurbConfig tcfg;
    PaSRConfig pasr;
    int mode = 0;
    double py1 = 0.00155, py2 = 0.00245;
    bool graph = true;
    double kin = sst_k_in, win = sst_omega_in;
};

inline Options2D parse_options_2d(int argc, char** argv) {
    Options2D options;
    auto& [cfg, tcfg, pasr, mode, py1, py2, graph, kin, win] = options;
#ifndef __CUDACC__
    // CPU 默认网格较粗、终止时间较短，跨后端对比时请显式给出两项。
    cfg.dx = 64e-6;
    cfg.t_end = 5e-6;
#endif
    // 按选项和值成对解析，来流和输出格式先交给公共配置。
    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        if (++a == argc) throw std::invalid_argument("Missing value for " + arg);
        const std::string value = argv[a];
        if (cfg.parse_2d(arg, value)) continue;
        auto number = [&] { return SimConfig::finite_number(arg, value); };
        auto integer = [&] {
            double x = number();
            if (x < 0 || x > INT_MAX || x != std::floor(x))
                throw std::invalid_argument(arg + " expects a nonnegative integer");
            return int(x);
        };
        auto flag = [&] {
            if (value != "0" && value != "1") throw std::invalid_argument(arg + " expects 0 or 1");
            return value == "1";
        };
        if (arg == "--diff" || arg == "--diffusion") cfg.use_diffusion = flag();
        else if (arg == "--le" || arg == "--lewis") cfg.lewis_num = number();
        else if (arg == "--lts") cfg.use_lts = flag();
#ifdef __CUDACC__
        else if (arg == "--cfl_every") {
            cfg.cfl_every = integer();
            if (cfg.cfl_every < 1 || cfg.cfl_every > 10)
                throw std::invalid_argument("--cfl_every expects an integer from 1 to 10");
        }
#endif
        else if (arg == "--max_steps") cfg.max_steps = integer();
        // 沿 y 方向的网格速度由常量和正弦分量叠加。
        else if (arg == "--move_vy") cfg.move_vy = number();
        else if (arg == "--move_amp") cfg.move_amp = number();
        else if (arg == "--move_freq") cfg.move_freq = number();
        else if (arg == "--turb") mode = integer();
        else if (arg == "--pysr") tcfg.use_pysr = flag();
        else if (arg == "--noslip") tcfg.noslip_wall = flag();
#ifdef __CUDACC__
        else if (arg == "--wall_T") {
            tcfg.wall_temperature = number();
            if (tcfg.wall_temperature < 100. || tcfg.wall_temperature > 30000.)
                throw std::invalid_argument("--wall_T expects a temperature in [100, 30000] K");
        } else if (arg == "--surface_csv") cfg.run.surface_csv = value;
        else if (arg == "--surface_every")
            cfg.run.surface_every = reliability::Options::interval(arg, value);
#endif
        else if (arg == "--pysr_c0") tcfg.c0 = number();
        else if (arg == "--pysr_c1") tcfg.c1 = number();
        else if (arg == "--pysr_c2") tcfg.c2 = number();
        else if (arg == "--pysr_c3") tcfg.c3 = number();
        else if (arg == "--grid") cfg.grid_file = value;
        else if (arg == "--out") cfg.out_prefix = value;
        else if (arg == "--snap") cfg.snap_interval = number();
        else if (arg == "--py1") py1 = number();
        else if (arg == "--py2") py2 = number();
        else if (arg == "--prt") tcfg.Pr_t = number();
        else if (arg == "--sct") tcfg.Sc_t = number();
        // 入口湍流量和 PaSR 混合参数在此设置。
        else if (arg == "--sst_kin") kin = number();
        else if (arg == "--sst_win") win = number();
        else if (arg == "--pasr") pasr.enabled = flag();
        else if (arg == "--pasr_cmix") pasr.C_mix = float(number());
        else if (arg == "--pasr_kmin") pasr.kappa_min = float(number());
        // 这里指定局部前景网格的位置、尺寸、间距和转角。
        else if (arg == "--overset") cfg.use_overset = flag();
        else if (arg == "--ov_x0") cfg.ov_x0 = number();
        else if (arg == "--ov_y0") cfg.ov_y0 = number();
        else if (arg == "--ov_lx") cfg.ov_lx = number();
        else if (arg == "--ov_ly") cfg.ov_ly = number();
        else if (arg == "--ov_dx") cfg.ov_dx = number();
        else if (arg == "--ov_alpha") cfg.ov_alpha = number();
        else if (arg == "--nograph") graph = !flag();
        else throw std::invalid_argument("Unknown option " + arg);
    }
    cfg.validate_inflow();
    cfg.validate_motion();
#ifdef __CUDACC__
    if (tcfg.wall_temperature && !tcfg.noslip_wall)
        throw std::invalid_argument("--wall_T requires --noslip 1");
#endif
    if (cfg.use_overset && !cfg.grid_file.empty())
        throw std::invalid_argument("--overset requires a Cartesian background and cannot be combined with --grid");
    if (mode > 2 || cfg.snap_interval < 0 || !std::isfinite(pasr.C_mix)
        || !(tcfg.Pr_t > 0 && tcfg.Sc_t > 0 && float(kin) > 0 && float(win) > 0
             && std::isfinite(float(kin)) && std::isfinite(float(win)))
        || !(pasr.C_mix >= 0 && pasr.kappa_min >= 0 && pasr.kappa_min <= 1))
        throw std::invalid_argument("Invalid simulation parameters");
    tcfg.enabled = mode != 0;
    pasr.enabled = pasr.enabled && tcfg.enabled && cfg.reactions();
    return options;
}
} // namespace odw2d
