// 二维算例配置，三维求解器也复用其中的来流、时间和输出选项。
// 长度、时间和压力分别按 m、s 和 Pa 输入，来流倾角用度。
// SimConfig 给出基准工况，各入口可在解析命令行前覆盖部分默认值。
// ALE 接口按当前时刻返回网格沿 y 方向的速度。
// 初场和均匀入口共用同一组守恒量，非均匀入口另按面采样。
#pragma once
#include "inflow_profile.cuh"
#include "initial_conditions.hpp"
#include "reliability.hpp"
#include "thermo_vt.cuh"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace odw2d {

// 帮助在读网格和初始化 CUDA 之前输出。只列出当前维度和后端可用的参数。
inline int print_help(const char* program, bool three_d) {
    std::cout << "用法  " << program << " [选项 值] ...    -h, --help 显示帮助\n"
              << "单位  长度 m，时间 s，速度 m/s，频率 Hz，温度 K，角度 °\n\n";
    if (three_d) {
        std::cout << "三维非结构网格与输运\n"
                     "  --mesh_type hex|tet   六面体或四面体，默认 hex\n"
                     "  --nx N --ny N --nz N  各向分块数，默认 100×50×4\n"
                     "  --Lx X --Ly Y --Lz Z  计算域尺寸，默认 0.006×0.003×0.0004\n"
                     "  --mesh_type gmsh --mesh_file 文件   Gmsh 4.1 ASCII\n"
                     "  --bc patch:type[:k=v,...] --bc_file 文件 --patch_stats 0|1\n"
                     "  --surface_csv 文件 --surface_every N   记录各边界和截面，默认每 100 步\n"
                     "  --wall_forces 0|1 --plane_probe name:x=coord\n"
                     "  --msh 文件            Gmsh 2.2 ASCII\n"
                     "  --polymesh 目录       OpenFOAM 串行 ASCII polyMesh\n"
                     "  --order 1|2           一阶常值或二阶受限重构（默认 2）\n"
                     "  --turb 0|2            0 层流，2 k-ω SST\n";
#ifdef __CUDACC__
        std::cout << "  --sync_batch N        每次同步前的图回放次数，0 自动选择\n"
                     "  --periodic_z 0|1      将展向两端的匹配面设为周期边界，默认关闭\n"
                     "  --bc wall:noslip_wall:tw=400   指定恒温壁，省略 tw 时绝热\n"
                     "  --diff 0|1 --le Le    内部面组分和能量扩散，Le≤0 时按组分取值\n"
                     "  --sct Sc              --diff 1 --turb 2 时的湍流施密特数，默认 0.70\n";
#endif
    } else {
        std::cout << "二维结构网格与输运\n"
                     "  --dx H                笛卡尔网格间距，计算域 0.006×0.003\n"
                     "  --grid 文件.xyz       导入单块 Plot3D 曲线网格，停用 Overset\n"
                     "  --wedge_x X           底壁起点（m），此前为对称边界（默认 -1e30，全段为壁）\n"
                     "  --top_outflow 0|1     顶边 0 指定来流（默认），1 零梯度出流\n"
                     "  --diff 0|1 --le Le    笛卡尔、Plot3D 及重叠网格 Fick 扩散，Le≤0 时按组分取值\n"
                     "  --lts 0|1             局部时间步，供稳态计算使用\n"
                     "  --turb 0|1|2          0 层流，1 代数模型，2 k-ω SST\n"
                     "  --pysr 0|1            修正涡黏度，系数用 --pysr_c0 至 --pysr_c3\n"
                     "  --prt Pr --sct Sc     湍流普朗特数和施密特数\n"
                     "  --pasr_kmin K         PaSR 反应分数下限\n"
                     "  --py1 Y --py2 Y       笛卡尔网格两条探针线的高度\n";
#ifdef __CUDACC__
        std::cout << "  --nograph 1           关闭 CUDA Graph\n"
                     "  --cfl_every N         每 1 到 10 步重新估计 CFL，默认 10，谐振固定为 1\n"
                     "  --inflow_stages 1|2   二维非定常入口取步初和步末（默认 2），或只取步初（1）\n"
                     "  --wall_T K            无滑移底壁温度，默认绝热，需 --noslip 1\n"
                     "  --surface_csv 文件 --surface_every N   底壁载荷与导热，按 1 m 展宽统计\n";
#endif
        std::cout << "  --sst_kin K --sst_win W   SST 入口湍动能和比耗散率\n";
    }
    std::cout << "\n物理模型与时间推进\n"
                 "  --Ma1 M --p1 Pa       初始和来流马赫数、静压（基准值 7、101325 Pa）\n"
                 "  --T1 K                初始和来流温度（默认 300 K）\n"
                 "  --Tv1 K               双温初场及来流振动温度，默认跟随局部 T\n"
                 "  --init_box SPEC       可重复设局部初场，如 x=0:0.001,T=900,Mach=0（长度 m）\n"
#ifdef __CUDACC__
                 "                        用 u,v 和三维 w 指定速度分量（m/s），与 Mach、theta 互斥\n"
                 "                        GPU 径向范围用 cx,cy[,cz],r[,rmin]，选取 rmin <= 距离 < r（m）\n"
                 "                        GPU 可追加质量比 Y_O2=0.23,Y_N2=0.77 或摩尔比 X_O2=1,X_N2=3.76\n"
                 "  --inflow_mix SPEC     固定基准和入口组分，如 X_H2=2,X_O2=1,X_N2=3.76，替代 --phi\n"
#endif
#ifdef ODW_CUSTOM_MECH
                 "  --inflow_Y CSV        按机理顺序指定组分质量分数\n"
#else
                 "  --phi X               氢气/空气当量比（默认 1）\n"
#endif
                 "  --theta DEG           来流倾角（°），从 +x 向 -y 为正，默认 33.0\n"
                 "  --chem 0|1            化学和 V-T 弛豫（有反应时默认开启）\n"
#ifdef __CUDACC__
                 "  --vt_only 0|1         仅 V-T 弛豫，需 --mode neq --chem 1\n"
                 "  --chem_max_substeps N 每次反应源项更新的子步上限，默认 16\n"
                 "  --chem_strict 0|1     超出上限时停止，默认用最后一个子步完成并告警\n"
                 "  --chem_preview_dt 秒   在初态或读入的断点上预估首个子步，配合 --init_only 1 可不推进\n"
                 "  --cfl_preview 0|1      在初态或断点上定位限制 CFL 步长的单元，配合 --init_only 1 可不推进\n"
#endif
                 "  --mode eq|neq         EQ 单温，NEQ 双温非平衡（默认）\n"
                 "  --noslip 0|1          0 滑移壁，1 无滑移壁\n"
                 "  --pasr 0|1 --pasr_cmix C   湍流下启用 PaSR，混合系数默认 0.1\n"
                 "  --cfl C --tend T      CFL 数和终止时间\n"
                 "  --dt_max S            时间步上限（秒），默认由 CFL 决定\n"
                 "  --max_steps N         0 按时间停止，正数时步数和时间先到即停\n"
              << "  --move_vy V --move_amp A --move_freq F   ALE 速度 vy = V + A sin(2πFt)\n"
                 "\n重叠网格（Overset）\n"
                 "  --overset 0|1 --ov_dx H --ov_alpha A    前景网格开关、间距和转角\n"
                 "  --ov_x0 X --ov_y0 Y --ov_lx L --ov_ly W   前景原点和局部边长\n";
    if (three_d)
        std::cout << "  --ov_z0 Z --ov_lz L --ov_nz N    展向起点、长度和层数\n";
    std::cout << "\n非均匀与非定常来流\n"
                 "  --inflow_phi_y0 A --inflow_phi_y1 B   当量比沿 y 线性变化\n"
                 "  --inflow_T_y0 A --inflow_T_y1 B       温度端点（成对设置）\n"
                 "  --inflow_Tv_y0 A --inflow_Tv_y1 B     振动温度端点（成对设置）\n"
                 "  --inflow_Tv_amp A     振动温度相对扰动幅值\n"
                 "  --inflow_M_y0 A --inflow_M_y1 B       马赫数端点（成对设置）\n"
                 "  --inflow_bl_delta D   入口边界层厚度\n"
                 "  --inflow_csv 文件     y_m、t_s 或 t_s,y_m，后接 p_Pa,T_K,Mach,phi[,Tv_K]\n"
#ifdef __CUDACC__
                 "                        GPU 可将 phi[,Tv_K] 换为 [Tv_K,] 后接多列 X_ 或 Y_ 组分\n"
#endif
                 "  --inflow_at Y,T       查询指定高度(m)和时刻(s)的入口值，可重复\n"
                 "  --inflow_unsteady none|sin|step|pulse   无扰动、正弦、阶跃或高斯脉冲\n"
                 "  --inflow_p_amp A --inflow_T_amp A     压力、温度的相对幅值\n"
                 "  --inflow_M_amp A --inflow_phi_amp A   马赫数、当量比的相对幅值\n"
                 "  --inflow_freq F       正弦频率\n"
                 "  --inflow_t_step T --inflow_t_width W  阶跃时刻或脉冲中心、脉宽\n"
                 "\n结果输出\n"
                 "  --restart_load 文件 --restart_save 文件 --check_conservation 0|1\n"
                 "  --restart_every N     每 N 个累计步原子替换检查点，结束时也保存\n"
                 "  --stop_file 文件 --wall_limit_s 秒    检测到标志文件或达到运行时长则正常收尾\n"
                 "  --history_csv 文件 --history_every N   运行历史，默认每 100 步采样\n"
#ifdef __CUDACC__
                 "  --history_species 0|1   GPU 追加组分质量、质量分数极值和单元号\n"
                 "  --list_gpus            单独使用，以 JSON 列出可见 CUDA 设备\n"
                 "  --device N             选择可见 CUDA 设备，序号从 0 开始\n"
                 "  --point_rates 0|1       GPU 测点追加机理净速率和放热率（不含 PaSR），需开启反应\n"
                 "  --rate_pairs 0|1        额外记录各反应的正逆速率，需 --point_rates 1\n"
                 "  --heat_csv 文件 --heat_every N   各网格活动单元的化学放热功率和极值，默认每 100 步\n"
                 "  --heat_reactions 0|1    在 --heat_csv 中追加每条反应的净功率（W），不含 PaSR\n"
                 "  --heat_field 0|1        VTK 和 Tecplot 快照追加活动单元的 heat_release_W_m3\n"
#endif
                 "  --dry_run 0|1 --perf_json 文件\n"
                 "  --mesh_quality 0|1 [--max_nonorth_deg 角度] [--max_cell_ratio 比值] [--min_cell_h 米]\n"
                 "  --init_only 0|1        仅导出初始或读入状态，不推进时间\n"
                 "  --point_probe 名称:x,y[,z] --point_csv 文件   最近的有效单元，可重复\n"
                 "  --point_every N --point_max_dist M   采样间隔步数和可选最大距离（米）\n"
                 "  --out 前缀 --snap S   文件名前缀和快照间隔\n"
                 "  --out_fmt vtk|tecplot|both|none   全场输出格式，none 仅停用全场文件\n"
                 "  --full_out 0|1        0 基本场，1 完整场（默认）\n";
    return 0;
}

// 二维 CPU 入口会重设 dx 和 t_end，三维入口另设网格尺寸和文件名前缀。
struct SimConfig {
    reliability::Options run;
    InflowOptions inflow;
    std::vector<InitialBox> initial_boxes;
    bool chem = NR > 0;
    bool vt_only = false;
    bool reactions() const { return chem && !vt_only; }
    double phi = 1.;
    double Tv1 = 0.;
    double initial_tv() const { return Tv1 > 0 ? Tv1 : T1; }
    void validate_inflow() const {
        if (!(T1 >= 100 && T1 <= 30000))
            throw reliability::divergence(0, 0, 0., "--T1 outside [100,30000] K");
        inflow.validate(T1, Tv1);
        if (inflow.profile.wave == Wave::Sin) {
            double end = t_end;
            for (const auto& q : inflow.queries) end = std::max(end, q.time);
            if (!std::isfinite(6.28318530717958647692 * inflow.profile.freq * end))
                throw std::invalid_argument("invalid --inflow_freq or waveform phase");
        }
    }
    bool independent_tv() const {
        return Tv1 > 0 || inflow.independent_tv() ||
               std::any_of(initial_boxes.begin(), initial_boxes.end(), [](const InitialBox& b) { return b.Tv > 0; });
    }

    MechParams mechanism() const {
#ifdef ODW_CUSTOM_MECH
        auto mp = build_custom_mech();
        std::copy(inflow.mass_fractions.begin(), inflow.mass_fractions.end(), mp.inflow_y);
#else
        auto mp = build_default_wu_case1_mech();
#endif
#ifdef __CUDACC__
        inflow.validate_mixture();
        if (inflow.mix.basis) {
            std::copy(inflow.mix.ratios.begin(), inflow.mix.ratios.end(), mp.inflow_y);
            if (inflow.mix.basis == 'X') mole_to_mass(mp, mp.inflow_y);
#ifndef ODW_CUSTOM_MECH
            mp.fixed_composition = true;
#endif
        }
#endif
        if (vt_only && !is_neq) throw std::invalid_argument("--vt_only requires --mode neq");
        if (vt_only && !chem) throw std::invalid_argument("--vt_only needs --chem 1");
        if (vt_only && !mp.n_total_modes)
            throw std::invalid_argument("mechanism has no vibrational modes for --vt_only");
#ifdef __CUDACC__
        if (run.point_rates && (!reactions() || NR == 0))
            throw std::invalid_argument("--point_rates requires enabled reactions and a reacting mechanism");
        if (!run.heat_csv.empty() && (!reactions() || NR == 0))
            throw std::invalid_argument("--heat_csv requires enabled reactions and a reacting mechanism");
        if (run.heat_field && (!reactions() || NR == 0))
            throw std::invalid_argument("--heat_field requires enabled reactions and a reacting mechanism");
        if (run.heat_field && !write_fields())
            throw std::invalid_argument("--heat_field requires VTK or Tecplot output");
        if (run.chem_budget.customized() && (!reactions() || NR == 0))
            throw std::invalid_argument("chemistry substep controls require enabled reactions");
        if (run.chem_preview_dt && (!reactions() || NR == 0))
            throw std::invalid_argument("--chem_preview_dt requires enabled reactions");
#endif
        if (independent_tv() && !is_neq)
            throw std::invalid_argument("independent Tv requires --mode neq");
        if (independent_tv() && !mp.n_total_modes)
            throw std::invalid_argument("mechanism has no vibrational modes for independent Tv");
        return mp;
    }
    bool vtk = true, tecplot = false, full_out = true;
    bool write_fields() const { return vtk || tecplot; }
    void check_snapshot(const std::string& prefix, const std::string& suffix, bool foreground) const {
        if (tecplot) run.separate_output(prefix + suffix + ".dat");
        if (vtk) {
            run.separate_output(prefix + suffix + ".vtk");
            if (foreground) run.separate_output(prefix + "_fg" + suffix + ".vtk");
        }
    }

    static double finite_number(const std::string& key, const std::string& value) {
        std::size_t used;
        double x = std::stod(value, &used);
        if (used != value.size() || !std::isfinite(x))
            throw std::invalid_argument(key + " expects a finite number");
        return x;
    }

    // 先解析四个程序共用的参数，返回 false 时由各自的入口继续匹配。
    bool parse_shared(const std::string& key, const std::string& value) {
        if (value.empty() || value.rfind("--", 0) == 0)
            throw std::invalid_argument("Missing value for " + key);
        if (run.parse(key, value)) return true;
        if (key == "--init_box") {
            initial_boxes.emplace_back(value);
#ifdef __CUDACC__
        } else if (key == "--vt_only") {
            if (value != "0" && value != "1") throw std::invalid_argument("--vt_only expects 0 or 1");
            vt_only = value == "1";
#endif
        } else if (key == "--chem") {
            if (value != "0" && value != "1") throw std::invalid_argument("--chem expects 0 or 1");
            chem = value == "1";
        } else if (key == "--mode") {
            if (value != "eq" && value != "neq")
                throw std::invalid_argument("--mode expects eq or neq, got " + value);
            is_neq = value == "neq";
        } else if (key == "--tend" || key == "--cfl" || key == "--dt_max") {
            const double x = finite_number(key, value);
            if (x <= 0) throw std::invalid_argument(key + " must be positive");
            if (key == "--dt_max") dt_max = x;
            else (key == "--tend" ? t_end : cfl) = x;
        } else if (key == "--Ma1") {
            Ma1 = finite_number(key, value);
            if (Ma1 < 0) throw std::invalid_argument("--Ma1 must be nonnegative");
        } else if (key == "--p1") {
            p1 = finite_number(key, value);
            if (p1 <= 0) throw std::invalid_argument("--p1 must be positive");
        } else if (key == "--T1") {
            T1 = finite_number(key, value);
            if (T1 <= 0) throw std::invalid_argument("--T1 must be positive");
        } else if (key == "--Tv1") {
            Tv1 = finite_number(key, value);
            if (Tv1 < 100 || Tv1 > 30000) throw std::invalid_argument("--Tv1 expects 100 to 30000 K");
        } else if (key == "--phi" && ODW_USE_REDUCED_H2_SOLVER) {
#ifdef __CUDACC__
            inflow.specified_phi = true;
#endif
            phi = finite_number(key, value);
            if (phi < 0) throw std::invalid_argument("--phi must be nonnegative");
        } else if (key == "--theta") {
            theta_deg = finite_number(key, value);
        } else if (key == "--out_fmt") {
            vtk = value == "vtk" || value == "both";
            tecplot = value == "tecplot" || value == "both";
            if (!write_fields() && value != "none")
                throw std::invalid_argument("--out_fmt expects vtk, tecplot, both or none");
        } else if (key == "--full_out") {
            if (value != "0" && value != "1") throw std::invalid_argument("--full_out expects 0 or 1");
            full_out = value == "1";
        } else if (key.rfind("--inflow_", 0) == 0)
            inflow.parse(key, value);
        else
            return false;
        return true;
    }

    // 二维边界选项不用于三维网格。
    bool parse_2d(const std::string& key, const std::string& value) {
        if (key == "--dx") {
            dx = finite_number(key, value);
            if (dx <= 0) throw std::invalid_argument("--dx must be positive");
        } else if (key == "--wedge_x") {
            wedge_x = finite_number(key, value);
        } else if (key == "--top_outflow") {
            if (value != "0" && value != "1") throw std::invalid_argument("--top_outflow expects 0 or 1");
            top_outflow = value == "1";
#ifdef __CUDACC__
        } else if (key == "--inflow_stages") {
            if (value != "1" && value != "2")
                throw std::invalid_argument("--inflow_stages expects 1 or 2");
            inflow_stages = value == "2" ? 2 : 1;
#endif
        } else
            return parse_shared(key, value);
        return true;
    }

    double wedge_x = -1e30;
    bool top_outflow = false;
    double Lx = 0.006;      // 6 mm (Wu et al. Fig. 2)
    double Ly = 0.003;      // 3 mm
    double dx = 4e-6;       // 4 um default (use 64e-6 for quick test, 2e-6 for fine)
    double cfl = 0.45;
    double dt_max = std::numeric_limits<double>::max();
    double t_end = 121e-6;  // 121 us
    double snap_interval = 40e-6; // dump snapshots (e.g. 40, 80, 120, 121 us)
    bool is_neq = true;
    bool use_diffusion = false; // --diff 1 enables Fick species + enthalpy diffusion
    double lewis_num = 0.0;     // <=0: H2/air species Lewis numbers; >0: uniform Le
    // 局部时间步用于加快稳态收敛，各单元推进的物理时间不同。
    // Local Time Stepping (LTS) for steady-state convergence acceleration
    bool use_lts = false;       // --lts 1 enables per-cell local time step
#ifdef __CUDACC__
    int inflow_stages = 2;
    int cfl_every = 10;
    int cfl_interval() const { return harmonic_motion() ? 1 : cfl_every; }
#endif
    int max_steps = 0;          // --max_steps N (0 = use t_end; >0 = cap at N steps)
    // ALE Moving Mesh (rigid normal wall/grid motion, matching OpenFOAM stage3 hy2DyMFoam)
    double move_vy = 0.0;       // --move_vy <m/s> constant y-normal mesh velocity
    double move_amp = 0.0;      // --move_amp <m/s> harmonic wall velocity amplitude
    double move_freq = 0.0;     // --move_freq <Hz> harmonic frequency
    bool harmonic_motion() const { return move_amp != 0. && move_freq != 0.; }
    double oscillatory_speed_bound() const { return harmonic_motion() ? std::abs(move_amp) : 0.; }
    void validate_motion() const {
        if (!(move_freq >= 0.) || !std::isfinite(6.28318530717958647692 * move_freq) ||
            !std::isfinite(6.28318530717958647692 * move_freq * t_end))
            throw std::invalid_argument("invalid --move_freq or oscillation phase");
        const double peak = std::abs(move_vy) + oscillatory_speed_bound();
        if (!(peak <= std::numeric_limits<float>::max()) || !std::isfinite(peak * t_end))
            throw std::invalid_argument("invalid --move_vy or --move_amp");
    }
    // Pointwise Plot3D structured curvilinear grid import
    std::string grid_file = ""; // --grid <file.xyz>
    // 2D Structured Overset (Chimera) foreground subgrid
    bool use_overset = false;   // --overset 1
    double ov_x0 = 0.0010;
    double ov_y0 = 0.0002;
    double ov_lx = 0.0025;
    double ov_ly = 0.0012;
    double ov_dx = 0.0;         // <=0 => 0.5 * dx (2x local refinement)
    double ov_alpha = 0.0;      // foreground tilt angle in degrees
    // Wu et al. Table 1 Case 1: Ma=7, T1=300 K, p1=101325 Pa, stoichiometric H2/air, theta=33 deg
    double Ma1 = 7.0;
    double T1 = 300.0;
    double p1 = 101325.0;
    double theta_deg = 33.0;
    std::string out_prefix = "wu_case1";
};

// move_amp 是速度幅值，不能直接填入位移幅值。
inline double eval_mesh_vy(const SimConfig& cfg, double t) {
    constexpr double TWO_PI = 6.28318530717958647692;
    return cfg.move_vy + cfg.move_amp * std::sin(TWO_PI * cfg.move_freq * t);
}

// Use the integrated velocity over an accepted step for 2D ALE fluxes.
// This form avoids subtracting two nearly equal cosines near t=0.
inline double mean_mesh_vy(const SimConfig& cfg, double t, double dt) {
    if (!cfg.harmonic_motion()) return cfg.move_vy;
    const double omega = 6.28318530717958647692 * cfg.move_freq;
    const double half = (0.5 * omega) * dt;
    const double sinc = half == 0. ? 1. : std::sin(half) / half;
    return cfg.move_vy + cfg.move_amp * std::sin(omega * t + half) * sinc;
}

inline double mesh_displacement(const SimConfig& cfg, double time) {
    return time * mean_mesh_vy(cfg, 0., time);
}

// 基准混合物的当量比为 1，剖面和时变扰动在此基础上施加。
inline InflowValues base_inflow(const SimConfig& cfg) {
    return {cfg.p1, cfg.T1, cfg.Ma1, cfg.phi, cfg.Tv1};
}
#ifdef __CUDACC__
inline void preview_inflow(const SimConfig& cfg, const MechParams& mp) {
#else
inline void preview_inflow(const SimConfig& cfg) {
#endif
    const auto profile = cfg.inflow.view();
    size_t id = 0;
    for (const auto& query : cfg.inflow.queries) {
#ifdef __CUDACC__
        double fractions[NS];
        const auto v = profile.sample_mixture(mp, query.y, query.time, cfg.Ly, base_inflow(cfg), fractions);
#else
        const auto v = profile.sample(query.y, query.time, cfg.Ly, base_inflow(cfg));
#endif
        std::ostringstream row;
        row << std::setprecision(17) << "inflow_at=" << ++id << " y_m=" << query.y
            << " time_s=" << query.time << " p_Pa=" << v.p << " T_K=" << v.T
            << " Tv_K=" << v.Tv << " Mach=" << v.Mach;
#ifdef __CUDACC__
        if (cfg.inflow.mix.basis || profile.fractions) {
            const auto* y = profile.fractions ? fractions : mp.inflow_y;
            for (int s = 0; s < NS; ++s) row << " Y_" << SPECIES_NAMES[s] << "=" << y[s];
        } else
#endif
            row << " phi=" << v.phi;
        std::cout << row.str() << '\n';
    }
}
inline void compute_inflow_conserved(const MechParams& mp, const SimConfig& cfg, double U_in[NVAR]) {
    inflow_conserved(mp, base_inflow(cfg), cfg.is_neq, cfg.theta_deg, U_in);
}

} // namespace odw2d
