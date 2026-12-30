// 默认氢气与空气机理、可选的生成机理及 CPU、GPU 共用的数据布局。
// 按表 A.1 录入 9 个组分、19 个反应的计量数和速率参数。
// 热力学数据包括 NASA 多项式、平动转动热容和各振动模态。
// 主机启动时生成反应索引和振动模态与碰撞组分的弛豫参数。
// 返回的 MechParams 供状态换算、化学子步和 V-T 制表使用。
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define ODW_HD __host__ __device__ __forceinline__
#ifdef __CUDA_ARCH__
#define ODW_ISFINITE(x) ::isfinite(x)
#else
#define ODW_ISFINITE(x) std::isfinite(x)
#endif
#define ODW_HD_NOINLINE __host__ __device__ __noinline__
#else
#define ODW_HD inline
#define ODW_ISFINITE(x) std::isfinite(x)
#define ODW_HD_NOINLINE inline
#endif

namespace odw2d { constexpr double RU = 8314.462618; } // J / (kmol * K)

#ifdef ODW_MECH_HEADER
#include ODW_MECH_HEADER
#endif

namespace odw2d {

#ifdef ODW_CUSTOM_MECH
constexpr bool ODW_USE_REDUCED_H2_SOLVER = false;
using Stoich = float;
// Detailed mechanisms and VT tables can exceed CUDA's 64 KiB constant space.
#define ODW_MECH_STORAGE __device__
#else
constexpr bool ODW_USE_REDUCED_H2_SOLVER = true;
using Stoich = int;
#define ODW_MECH_STORAGE __constant__
constexpr int NS = 9, NR = 19, MAX_VT_MODES = 16;
inline constexpr const char* SPECIES_NAMES[NS] = {
    "H2", "H", "O2", "O", "OH", "H2O", "HO2", "H2O2", "N2"};
#endif

constexpr int NVAR = NS + 4, IDX_RHOU = NS, IDX_RHOV = NS + 1,
              IDX_RHOE = NS + 2, IDX_RHOEV = NS + 3;
constexpr int NVAR3D = NS + 5, IDX3_RHOU = NS, IDX3_RHOV = NS + 1,
              IDX3_RHOW = NS + 2, IDX3_RHOE = NS + 3, IDX3_RHOEV = NS + 4;
// Keep both FP32 halo and FP64 center tiles within 48 KiB.
constexpr int TILE_SIZE = NVAR <= 13 ? 16 : NVAR <= 45 ? 8 : NVAR <= 128 ? 4 : 2;
constexpr double P_ATM = 101325.0;

// 单个组分的热容和能量按质量计，分子量按 kg/kmol 计。
struct SpeciesData {
    double W;        // molar mass [kg/kmol]
    double R;        // specific gas constant RU / W [J/(kg*K)]
    double cv_tr;    // translational-rotational cv [J/(kg*K)]
    double hf0;      // formation energy offset e_tr(T_ref) alignment [J/kg]
    int n_modes;     // number of vibrational modes (0..3)
    double theta_v[3]; // characteristic vibrational temperatures [K]
    double g_v[3];     // degeneracies
    // NASA-7 polynomials for Gibbs free energy (Kc) and EQ enthalpy
    double T_mid = 1000.0;
    double nasa_lo[7];
    double nasa_hi[7];
};

// 反应物和生成物分开存放，nu 记录净计量数，red_ids 指向降维方程。
struct ReactionData {
    int lhs_count, lhs_sp[3], rhs_count, rhs_sp[3];
    Stoich lhs_nu[3], rhs_nu[3];
    int third;
    int nnz, ids[6], red_ids[6];
    Stoich nu[6];
    bool reversible = true;
    int falloff_type = 0; // 0: none, 1: Lindemann, 2: Troe
    double A_low, beta_low, Ta_low, troe[4]; // a, T3, T1, optional T2
    double A;      // pre-exponential [SI: kmol, m^3, s]
    double beta;   // temperature exponent
    double Ta;     // activation temperature E_a / R [K]
    double eff[NS];// third-body efficiencies
    // Thermal non-equilibrium coupling (Wu et al. Section 2.2):
    // 正、逆反应各自选择非平衡修正，不能用正向标志代替逆向标志。
    // neq_type: 0 = equilibrium k(T), 1 = QCT-Park (Eq. 16-17), 2 = CVCV (Eq. 18)
    int neq_type;    // forward: 0 = thermal, 1 = QCT-Park, 2 = CVCV
    int neq_type_r;  // reverse: 0 = thermal, 2 = CVCV (matches HFOAM Table 1)
    double qct_xi;   // QCT-Park exponent xi (Voelkel et al. 2016)
    double cvcv_alpha; // CVCV vibrational coupling fraction alpha
    double cvcv_U;     // CVCV preferential parameter U [K]
    double cvcv_Ed;    // Dissociation / cutoff energy [K]
    int cvcv_mol_sp;   // Controlling vibrating molecule species index
};

// 按全局模态号查所属组分及其局部模态号，再按碰撞组分查 C、D。
struct MechParams {
    SpeciesData sp[NS];
    ReactionData rx[NR > 0 ? NR : 1];
#if defined(ODW_CUSTOM_MECH) || defined(__CUDACC__)
    double inflow_y[NS];
#endif
#if defined(__CUDACC__) && !defined(ODW_CUSTOM_MECH)
    bool fixed_composition;
#endif
    // Precomputed V-T pair parameters: tau_{s,m,r} * p_atm = exp(C + D * T^(-1/3))
    // Flat index: mode_id * NS + collider
    int n_total_modes;
    int mode_sp[MAX_VT_MODES];
    int mode_local[MAX_VT_MODES];
    double vt_C[MAX_VT_MODES * NS];
    double vt_D[MAX_VT_MODES * NS];
};

inline void align_formation_energy(SpeciesData& sp) {
    const double Tref = 298.15;
    const double* a = Tref < sp.T_mid ? sp.nasa_lo : sp.nasa_hi;
    double h_nasa = sp.R * Tref * (a[0] + a[1]*Tref/2.0 + a[2]*Tref*Tref/3.0
                  + a[3]*Tref*Tref*Tref/4.0 + a[4]*Tref*Tref*Tref*Tref/5.0 + a[5]/Tref);
    double ev_ref = 0.0;
    for (int m = 0; m < sp.n_modes; ++m) {
        double x = sp.theta_v[m] / Tref;
        ev_ref += sp.g_v[m] * sp.R * sp.theta_v[m] / (std::exp(x) - 1.0);
    }
    // e(Tref) = cv_tr * Tref + hf0 + ev_ref = h_nasa - R * Tref
    sp.hf0 = (h_nasa - sp.R * Tref) - sp.cv_tr * Tref - ev_ref;
}

inline void build_vt_parameters(MechParams& mp) {
    // 先枚举有效振动模态，再为每个碰撞组分生成弛豫系数。
    // Build V-T mode list and Millikan-White parameters (Eq. 12-14 of Wu et al. 2025)
    // Skrebkov overrides can be loaded from HFOAM case via import script or edited directly here.
    int mid = 0;
    for (int s = 0; s < NS; ++s) {
        for (int m = 0; m < mp.sp[s].n_modes; ++m) {
            mp.mode_sp[mid] = s;
            mp.mode_local[mid] = m;
            double th = mp.sp[s].theta_v[m];
            for (int r = 0; r < NS; ++r) {
                double mu_sr = (mp.sp[s].W * mp.sp[r].W) / (mp.sp[s].W + mp.sp[r].W); // g/mol
                double A_smr = 1.16e-3 * std::sqrt(mu_sr) * std::pow(th, 4.0 / 3.0);
                double C_val = -A_smr * 0.015 * std::pow(mu_sr, 0.25) - 18.42;
                double D_val = A_smr;
                mp.vt_C[mid * NS + r] = C_val;
                mp.vt_D[mid * NS + r] = D_val;
            }
            ++mid;
        }
    }
    mp.n_total_modes = mid;
}

#ifndef ODW_CUSTOM_MECH
// 所有算例共用这份机理，网格和边界条件由求解器另外设置。
inline MechParams build_default_wu_case1_mech() {
    MechParams mp{};

    // Molar masses [kg/kmol]
    const double W[NS] = {
        2.01588, 1.00794, 31.9988, 15.9994, 17.00734,
        18.01528, 33.00674, 34.01468, 28.0134
    };
    // Translational-rotational DOF/2: 1.5 (atoms), 2.5 (linear), 3.0 (nonlinear)
    const double dof_half[NS] = {2.5, 1.5, 2.5, 1.5, 2.5, 3.0, 3.0, 3.0, 2.5};

    // Standard NASA-7 coefficients (GRI/NASA/Jachimowski standard thermdat, Tmid=1000 K)
    const double nasa_lo[NS][7] = {
        {2.34433112e+00, 7.98052075e-03, -1.94781510e-05, 2.01572094e-08, -7.37611761e-12, -9.17935173e+02, 6.83010238e-01}, // H2
        {2.50000000e+00, 0.0, 0.0, 0.0, 0.0, 2.54736599e+04, -4.46682853e-01}, // H
        {3.78245636e+00, -2.99673416e-03, 9.84730201e-06, -9.68129509e-09, 3.24372837e-12, -1.06394356e+03, 3.65767573e+00}, // O2
        {3.16826710e+00, -3.27931884e-03, 6.64306396e-06, -6.12806624e-09, 2.11265971e-12, 2.91222592e+04, 2.05193346e+00}, // O
        {3.99201543e+00, -2.40131752e-03, 4.61793841e-06, -3.88113333e-09, 1.36411470e-12, 3.61508056e+03, -1.03925458e-01}, // OH
        {4.19864056e+00, -2.03643410e-03, 6.52040211e-06, -5.48797062e-09, 1.77197817e-12, -3.02937267e+04, -8.49032208e-01}, // H2O
        {4.30179801e+00, -4.74912051e-03, 2.11582891e-05, -2.42763894e-08, 9.29225124e-12, 2.94808040e+02, 3.71666245e+00}, // HO2
        {4.27611269e+00, -5.42822417e-04, 1.67335701e-05, -2.15770813e-08, 8.62454363e-12, -1.77025821e+04, 3.43505074e+00}, // H2O2
        {3.29867700e+00, 1.40824040e-03, -3.96322200e-06, 5.64151500e-09, -2.44485400e-12, -1.02089990e+03, 3.95037200e+00}  // N2
    };
    const double nasa_hi[NS][7] = {
        {3.33727920e+00, -4.94024731e-05, 4.99456778e-07, -1.79566394e-10, 2.00255376e-14, -9.50158922e+02, -3.20502331e+00}, // H2
        {2.50000000e+00, 0.0, 0.0, 0.0, 0.0, 2.54736599e+04, -4.46682853e-01}, // H
        {3.28253784e+00, 1.48308754e-03, -7.57966669e-07, 2.09470555e-10, -2.16717794e-14, -1.08845772e+03, 5.45323129e+00}, // O2
        {2.56942078e+00, -8.59741137e-05, 4.19484589e-08, -1.00177799e-11, 1.22833691e-15, 2.92175791e+04, 4.78433864e+00}, // O
        {3.09288767e+00, 5.48429716e-04, 1.26505228e-07, -8.79461556e-11, 1.17412376e-14, 3.85865700e+03, 4.47669610e+00}, // OH
        {3.03399249e+00, 2.17691804e-03, -1.64072518e-07, -9.70419870e-11, 1.68200992e-14, -3.00042971e+04, 4.96677010e+00}, // H2O
        {4.01721090e+00, 2.21982023e-03, -5.77905212e-07, 7.13778152e-11, -3.69464310e-15, 1.11864166e+02, 3.78510215e+00}, // HO2
        {4.16500285e+00, 4.90831694e-03, -1.90139225e-06, 3.71185986e-10, -2.87908305e-14, -1.78617877e+04, 2.91615662e+00}, // H2O2
        {2.92664000e+00, 1.48797680e-03, -5.68476000e-07, 1.00970380e-10, -6.75335100e-15, -9.22797700e+02, 5.98052800e+00}  // N2
    };

    // Characteristic vibrational temperatures [K] and degeneracies (NIST/Wu 2025)
    const int nmod[NS] = {1, 0, 1, 0, 1, 3, 3, 3, 1};
    const double thv[NS][3] = {
        {6332.0, 0, 0},             // H2
        {0, 0, 0},                  // H
        {2273.0, 0, 0},             // O2
        {0, 0, 0},                  // O
        {5370.0, 0, 0},             // OH
        {2295.0, 5261.0, 5404.0},   // H2O (bend, sym stretch, asym stretch)
        {1580.0, 2000.0, 4944.0},   // HO2
        {1250.0, 1850.0, 5180.0},   // H2O2 (grouped modes, g=2 on stretch/bend)
        {3395.0, 0, 0}              // N2
    };
    const double gv[NS][3] = {
        {1, 0, 0}, {0, 0, 0}, {1, 0, 0}, {0, 0, 0}, {1, 0, 0},
        {1, 1, 1}, {1, 1, 1}, {2, 2, 2}, {1, 0, 0}
    };

    // 在参考温度下对齐生成焓，避免在总能量中重复计入振动能。
    // Compute exact formation energy offset hf0 so that at T = 298.15 K,
    // h_tr(298.15) + e_v(298.15) == h_NASA(298.15).
    for (int s = 0; s < NS; ++s) {
        auto& sp = mp.sp[s];
        sp.W = W[s];
        sp.R = RU / W[s];
        sp.cv_tr = dof_half[s] * sp.R;
        sp.n_modes = nmod[s];
        for (int m = 0; m < 3; ++m) { sp.theta_v[m] = thv[s][m]; sp.g_v[m] = gv[s][m]; }
        for (int k = 0; k < 7; ++k) { sp.nasa_lo[k] = nasa_lo[s][k]; sp.nasa_hi[k] = nasa_hi[s][k]; }

        align_formation_energy(sp);
    }

    // Jachimowski (1992) 9-species / 19-reaction H2/air mechanism (SI units: kmol, m^3, s, K)
    // Note: CGS A [cm^3/(mol*s)] -> SI [m^3/(kmol*s)] = A_cgs * 1e-3 (bimolecular)
    //       CGS A [cm^6/(mol^2*s)] -> SI [m^6/(kmol^2*s)] = A_cgs * 1e-6 (termolecular)
    //       Unimolecular [1/s] unchanged.
    // Order matches chem_kernel.hpp:
    //  0: H2 + O2 = H + HO2        1: H + O2 = O + OH         2: O + H2 = H + OH
    //  3: OH + H2 = H + H2O        4: 2 OH = O + H2O          5: H + OH + M = H2O + M
    //  6: 2 H + M = H2 + M         7: H + O + M = OH + M      8: H + O2 + M = HO2 + M
    //  9: H + HO2 = 2 OH          10: H + HO2 = O + H2O      11: O + HO2 = O2 + OH
    // 12: OH + HO2 = O2 + H2O     13: 2 HO2 = O2 + H2O2      14: H + H2O2 = H2 + HO2
    // 15: O + H2O2 = OH + HO2     16: OH + H2O2 = H2O + HO2  17: H2O2 + M = 2 OH + M
    // 18: 2 O + M = O2 + M
    struct RxInit {
        int lc, l0, l1, ln0, rc, r0, r1, rn0, third;
        double A_si, beta, Ta_K;
        int neq_f, neq_r; double xi; double alpha; int mol_sp;
    };
    // 速率参数采用 kmol、m、s 和 K，Ta 已除以气体常数。
    // Exact Table A.1 (Wilson-MacCormack 1992 modified Jachimowski-1988) + HFOAM forward/reverse NEQ models
    const RxInit inits[NR] = {
        {2,0,2,1, 2,1,6,1, 0, 1.00e+11,  0.00, 28180.29, 0, 2, 0.0,  0.5, 0}, // R1:  H2+O2=H+HO2   (热/CVCV, Ea=56000)
        {2,1,2,1, 2,3,4,1, 0, 2.60e+11,  0.00,  8454.09, 1, 0, 0.31, 0.0, 2}, // R2:  H+O2=O+OH     (QCT-Park/热)
        {2,0,3,1, 2,1,4,1, 0, 1.80e+07,  1.00,  4478.65, 1, 0, 0.25, 0.0, 0}, // R3:  O+H2=H+OH     (QCT-Park/热)
        {2,0,4,1, 2,1,5,1, 0, 2.20e+10,  0.00,  2591.58, 1, 0, 0.29, 0.0, 0}, // R4:  OH+H2=H+H2O   (QCT-Park/热)
        {1,4,0,2, 2,3,5,1, 0, 6.30e+09,  0.00,   548.51, 2, 2, 0.0,  0.5, 4}, // R5:  2OH=O+H2O     (CVCV/CVCV)
        {2,1,4,1, 1,5,0,1, 1, 2.20e+16, -2.00,     0.00, 2, 2, 0.0,  0.5, 5}, // R6:  H+OH+M=H2O+M  (CVCV/CVCV)
        {1,1,0,2, 1,0,0,1, 1, 6.40e+11, -1.00,     0.00, 0, 2, 0.0,  0.5, 0}, // R7:  2H+M=H2+M     (热/CVCV)
        {2,1,3,1, 1,4,0,1, 1, 6.00e+10, -0.60,     0.00, 0, 2, 0.0,  0.5, 4}, // R8:  H+O+M=OH+M    (热/CVCV)
        {2,1,2,1, 1,6,0,1, 1, 2.10e+09,  0.00,  -503.22, 2, 2, 0.0,  0.5, 2}, // R9:  H+O2+M=HO2+M  (CVCV/CVCV)
        {2,1,6,1, 1,4,0,2, 0, 1.40e+11,  0.00,   543.48, 2, 2, 0.0,  0.5, 6}, // R10: H+HO2=2OH     (CVCV/CVCV)
        {2,1,6,1, 2,3,5,1, 0, 1.00e+10,  0.00,   543.48, 2, 0, 0.0,  0.5, 6}, // R11: H+HO2=O+H2O   (CVCV/热, Ea=1080)
        {2,3,6,1, 2,2,4,1, 0, 1.50e+10,  0.00,   478.06, 2, 0, 0.0,  0.5, 6}, // R12: O+HO2=O2+OH   (CVCV/热)
        {2,4,6,1, 2,2,5,1, 0, 8.00e+09,  0.00,     0.00, 0, 0, 0.0,  0.5, 6}, // R13: OH+HO2=O2+H2O (热/热)
        {1,6,0,2, 2,2,7,1, 0, 2.00e+09,  0.00,     0.00, 2, 0, 0.0,  0.5, 6}, // R14: 2HO2=O2+H2O2  (CVCV/热)
        {2,1,7,1, 2,0,6,1, 0, 1.40e+09,  0.00,  1811.59, 2, 0, 0.0,  0.5, 7}, // R15: H+H2O2=H2+HO2 (CVCV/热)
        {2,3,7,1, 2,4,6,1, 0, 1.40e+10,  0.00,  3220.61, 2, 0, 0.0,  0.5, 7}, // R16: O+H2O2=OH+HO2 (CVCV/热)
        {2,4,7,1, 2,5,6,1, 0, 6.10e+09,  0.00,   719.60, 0, 0, 0.0,  0.5, 7}, // R17: OH+H2O2=H2O+HO2 (热/热)
        {1,7,0,1, 1,4,0,2, 1, 1.20e+14,  0.00, 22896.49, 2, 2, 0.0,  0.5, 7}, // R18: H2O2+M=2OH+M  (CVCV/CVCV)
        {1,3,0,2, 1,2,0,1, 1, 6.00e+07,  0.00,  -905.80, 0, 2, 0.0,  0.5, 2}  // R19: 2O+M=O2+M     (热/CVCV)
    };

    const int sp_to_red[NS] = {-1, 0, -2, 1, 2, 3, 4, 5, -3};
    for (int r = 0; r < NR; ++r) {
        const auto& in = inits[r];
        auto& rx = mp.rx[r];
        rx.lhs_count = in.lc; rx.lhs_sp[0] = in.l0; rx.lhs_sp[1] = in.l1; rx.lhs_nu[0] = in.ln0; rx.lhs_nu[1] = (in.lc == 2 ? 1 : 0);
        rx.rhs_count = in.rc; rx.rhs_sp[0] = in.r0; rx.rhs_sp[1] = in.r1; rx.rhs_nu[0] = in.rn0; rx.rhs_nu[1] = (in.rc == 2 ? 1 : 0);
        rx.third = in.third;
        rx.A = in.A_si; rx.beta = in.beta; rx.Ta = in.Ta_K;
        rx.neq_type = in.neq_f;
        rx.neq_type_r = in.neq_r;
        rx.qct_xi = in.xi;
        rx.cvcv_alpha = in.alpha;
        rx.cvcv_U = 50000.0;
        rx.cvcv_Ed = 55000.0;
        rx.cvcv_mol_sp = in.mol_sp;
        for (int s = 0; s < NS; ++s) rx.eff[s] = 1.0;
        // Standard Jachimowski third-body efficiencies (H2O=6.0, H2=2.0 on main recombinations)
        if (r == 5) { rx.eff[5] = 6.0; }
        if (r == 6) { rx.eff[0] = 2.0; rx.eff[5] = 6.0; }
        if (r == 7) { rx.eff[5] = 5.0; }
        if (r == 8) { rx.eff[0] = 2.0; rx.eff[5] = 16.0; }
        if (r == 17) { rx.eff[5] = 15.0; }

        int nu_net[NS] = {};
        for (int j = 0; j < rx.lhs_count; ++j) nu_net[rx.lhs_sp[j]] -= rx.lhs_nu[j];
        for (int j = 0; j < rx.rhs_count; ++j) nu_net[rx.rhs_sp[j]] += rx.rhs_nu[j];
        rx.nnz = 0;
        for (int s = 0; s < NS; ++s) {
            if (nu_net[s] != 0) {
                rx.ids[rx.nnz] = s;
                rx.red_ids[rx.nnz] = sp_to_red[s];
                rx.nu[rx.nnz] = nu_net[s];
                ++rx.nnz;
            }
        }
    }

    build_vt_parameters(mp);
    return mp;
}
#endif

} // namespace odw2d
