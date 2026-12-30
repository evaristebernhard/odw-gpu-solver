// 按入口面中心的高度 y 和时刻 t 构造氢气与空气的来流状态。
// 输入为基准工况、空间端点值、时间波形或一维、时空 CSV 表。
// 先插值再施加相对扰动，最后按边界层厚度修正马赫数。
// 由当量比确定组分，用给定倾角分解速度，双温入口可独立指定 Tv。
// 二维直接使用输出的守恒量，三维再补入展向分量。
#pragma once
#include "thermo_vt.cuh"
#ifdef __CUDACC__
#include "cuda_mixture.cuh"
#endif
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace odw2d {

// Tv=0 表示沿用最终的局部静温，包括剖面和时间扰动。
struct InflowValues {
    double p, T, Mach, phi;
    double Tv = 0;
};
// A space-time row has x=y and belongs to one contiguous time slice.
// Indices rather than pointers keep the table relocatable on CUDA.
struct InflowPoint {
    double x;
    InflowValues value;
    double time = 0.;
    int first = 0, last = 0;
};
enum class Wave { None, Sin, Step, Pulse };

ODW_HD double interpolate(double a, double b, double f) {
    return a + (b - a) * f;
}

// Trivially copyable. The caller substitutes device storage for the table on CUDA.
// 剖面只保存表指针，拷到 GPU 前须将其换成设备地址。
struct InflowProfile {
    double phi0 = -1, phi1 = -1, T0 = -1, T1 = -1, M0 = -1, M1 = -1, delta = 0;
    double Tv0 = -1, Tv1 = -1;
    Wave wave = Wave::None;
    InflowValues amp{};
    double freq = 2e5, step = 2e-6, width = 1e-6;
    bool time_series = false, space_time = false;
    int count = 0;
    const InflowPoint* points = nullptr;
#ifdef __CUDACC__
    const double* fractions = nullptr; // packed by row, only for named composition tables
    char basis = 0;
#endif

    bool unsteady() const { return time_series || wave != Wave::None; }
    bool active() const {
        return count || unsteady() || delta > 0 || phi0 >= 0 || T0 >= 0 || Tv0 >= 0 || M0 >= 0;
    }
    // 区间内用二分查找和线性插值，超出范围时保持最近端点值。
    ODW_HD static InflowValues blend(InflowValues a, InflowValues b, double f) {
        return {interpolate(a.p, b.p, f), interpolate(a.T, b.T, f), interpolate(a.Mach, b.Mach, f),
                interpolate(a.phi, b.phi, f), interpolate(a.Tv, b.Tv, f)};
    }
    // Record the same rows and interpolation fractions for every species
    // without doing another binary search or storing NS values at each face.
    struct Segment { int lo, hi; double weight; };
    struct Stencil { Segment a, b; double time_weight; };

    ODW_HD InflowValues lookup(double x, int lo, int hi, Segment* where) const {
        if (hi < 0) hi = count - 1;
        if (x <= points[lo].x || x >= points[hi].x) {
            const int row = x <= points[lo].x ? lo : hi;
            if (where) *where = {row, row, 0.};
            return points[row].value;
        }
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            if (x < points[mid].x)
                hi = mid;
            else
                lo = mid;
        }
        double f = (x - points[lo].x) / (points[hi].x - points[lo].x);
        if (where) *where = {lo, hi, f};
        return blend(points[lo].value, points[hi].value, f);
    }
    // Interpolate height within each bracketing slice first. Height stations
    // and their number may differ from one measurement time to the next.
    ODW_HD InflowValues lookup_space_time(double y, double t, Stencil* where) const {
        int lo = 0, hi = count - 1;
        auto* first = where ? &where->a : nullptr;
        if (t <= points[lo].time) return lookup(y, lo, points[lo].last, first);
        if (t >= points[hi].time) return lookup(y, points[hi].first, hi, first);
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            if (points[mid].time <= t) lo = mid;
            else hi = mid;
        }
        const auto a = lookup(y, points[lo].first, lo, first);
        if (t == points[lo].time) return a;
        const auto b = lookup(y, hi, points[hi].last, where ? &where->b : nullptr);
        const double f = (t-points[lo].time)/(points[hi].time-points[lo].time);
        if (where) where->time_weight = f;
        return blend(a, b, f);
    }
    // 显式指定的端点只覆盖对应物理量，其他量保留查表值或基准值。
    ODW_HD InflowValues sample(double y, double t, double Ly, InflowValues base, Stencil* where = nullptr) const {
        if (count) {
            const double uniform_tv = base.Tv;
            if (where) where->time_weight = 0.;
            base = space_time ? lookup_space_time(y, t, where) :
                lookup(time_series ? t : y, 0, count-1, where ? &where->a : nullptr);
            if (!base.Tv) base.Tv = uniform_tv;
        }
        double r = fmin(1., fmax(0., y / Ly));
        if (phi0 >= 0) base.phi = interpolate(phi0, phi1, r);
        if (T0 >= 0) base.T = interpolate(T0, T1, r);
        if (Tv0 >= 0) base.Tv = interpolate(Tv0, Tv1, r);
        if (M0 >= 0) base.Mach = interpolate(M0, M1, r);
        double f = 0;
        // 阶跃从 step 开始，高斯脉冲以 step 为中心、width 为标准差。
        if (wave == Wave::Sin) f = sin(6.28318530717958647692 * freq * t);
        if (wave == Wave::Step) f = t >= step ? 1. : 0.;
        if (wave == Wave::Pulse) {
            double z = (t - step) / fmax(width, 1e-12);
            f = exp(-0.5 * z * z);
        }
        base.p *= 1 + amp.p * f;
        base.T *= 1 + amp.T * f;
        base.Tv = (base.Tv > 0 ? base.Tv : base.T) * (1 + amp.Tv * f);
        base.Mach *= 1 + amp.Mach * f;
        base.phi *= 1 + amp.phi * f;
        if (delta > 0 && y < delta) base.Mach *= pow(fmin(1., fmax(0.05, y / delta)), 1. / 7.);
        return base;
    }
#ifdef __CUDACC__
    ODW_HD double ratio(Segment piece, int s) const {
        const double a = fractions[size_t(piece.lo)*NS+s];
        const double b = fractions[size_t(piece.hi)*NS+s];
        // Convex form retains tiny trace abundances near either endpoint.
        return a == b ? a : (1.-piece.weight)*a + piece.weight*b;
    }
    ODW_HD InflowValues sample_mixture(const MechParams& mp, double y, double t, double Ly,
                                       InflowValues base, double* output) const {
        if (!fractions) return sample(y, t, Ly, base);
        Stencil where{};
        const auto q = sample(y, t, Ly, base, &where);
        for (int s = 0; s < NS; ++s) {
            double v = ratio(where.a, s);
            if (where.time_weight > 0.) {
                const double b = ratio(where.b, s);
                if (v != b) v = (1.-where.time_weight)*v + where.time_weight*b;
            }
            output[s] = v;
        }
        if (basis == 'X') mole_to_mass(mp, output);
        return q;
    }
#endif
};

// 主机端持有表数据，view() 返回供各面共用的只读视图。
struct InflowOptions {
    InflowProfile profile;
#ifdef __CUDACC__
    MixtureSpec mix;
    std::vector<double> fractions;
    bool specified_phi = false, profile_phi = false, table_phi = false;

    void validate_mixture() const {
        if (profile.basis && profile_phi)
            throw std::invalid_argument("inflow species columns cannot combine with a phi profile");
        if (!table.empty() && !table_phi && !profile.basis && !mix.basis && ODW_USE_REDUCED_H2_SOLVER)
            throw std::invalid_argument("inflow CSV header needs phi or species columns without --inflow_mix");
        if (!mix.basis) return;
        if (specified_phi || profile_phi || table_phi)
            throw std::invalid_argument("--inflow_mix cannot combine with phi or a phi profile");
#ifdef ODW_CUSTOM_MECH
        if (!mass_fractions.empty()) throw std::invalid_argument("--inflow_mix replaces --inflow_Y");
#endif
    }
#endif
#ifdef ODW_CUSTOM_MECH
    std::vector<double> mass_fractions;

    void parse_mass_fractions(const std::string& value) {
        std::istringstream in(value);
        mass_fractions.resize(NS);
        double sum = 0;
        for (int s = 0; s < NS; ++s) {
            double& y = mass_fractions[s];
            if ((s && (in >> std::ws).get() != ',') ||
                !(in >> y) || !std::isfinite(y) || y < 0)
                throw std::invalid_argument("--inflow_Y expects NS nonnegative mass fractions");
            sum += y;
        }
        if (!(in >> std::ws).eof() || !std::isfinite(sum) || sum <= 0)
            throw std::invalid_argument("Invalid --inflow_Y");
        for (double& y : mass_fractions) y /= sum;
    }
#endif
    std::vector<InflowPoint> table;
    struct Query { double y, time; };
    std::vector<Query> queries;
    bool independent_tv() const {
        return profile.Tv0 >= 0 || profile.amp.Tv != 0 || (!table.empty() && table.front().value.Tv > 0);
    }
    InflowProfile view() const {
        auto v = profile;
        v.points = table.data();
#ifdef __CUDACC__
        v.fractions = fractions.empty() ? nullptr : fractions.data();
#endif
        return v;
    }
    // 一维表按首列递增，时空表按时间分组，每组内按高度递增。
    void read_csv(const std::string& path) {
        std::ifstream in(path);
        std::string line;
        if (!std::getline(in, line)) throw std::runtime_error("Cannot read inflow CSV " + path);
        if (line.compare(0, 3, "\xef\xbb\xbf") == 0) line.erase(0, 3);
        const auto columns = std::count(line.begin(), line.end(), ',') + 1;
#ifdef __CUDACC__
        const char* expected = "inflow CSV header expects y_m, t_s or t_s,y_m followed by p_Pa,T_K,Mach and phi[,Tv_K] or [Tv_K,]X_... or Y_...";
        if (columns < 4 || columns > NS+6) throw std::invalid_argument(expected);
#else
        const char* expected = "inflow CSV header expects y_m, t_s or t_s,y_m followed by p_Pa,T_K,Mach,phi[,Tv_K]";
        if (columns < 5 || columns > 7) throw std::invalid_argument(expected);
#endif
        std::istringstream header(line);
        std::vector<std::string> names(columns);
        for (int j = 0; j < columns; ++j) {
            std::string field;
            std::getline(header, field, ',');
            std::istringstream part(field);
            if (!(part >> names[j]) || !(part >> std::ws).eof()) throw std::invalid_argument(expected);
        }
        auto height = [](const std::string& name) { return name == "y" || name == "y_m"; };
        profile.time_series = names[0] == "t" || names[0] == "t_s";
        profile.space_time = profile.time_series && height(names[1]);
        const int offset = profile.space_time ? 2 : 1;
        if ((!profile.time_series && !height(names[0])) || columns < offset+3 ||
            (names[offset] != "p_Pa" && names[offset] != "p") ||
            (names[offset+1] != "T_K" && names[offset+1] != "T") ||
            (names[offset+2] != "Mach" && names[offset+2] != "Ma"))
            throw std::invalid_argument(expected);
        size_t first = offset+3;
        const bool has_phi = first < names.size() && names[first] == "phi";
        if (has_phi) ++first;
        const bool has_tv = first < names.size() && names[first] == "Tv_K";
        if (has_tv) ++first;
#ifdef __CUDACC__
        MixtureColumns species;
        if (first != names.size()) {
            if (has_phi) throw std::invalid_argument(expected);
            species.parse(names, first, false, "inflow CSV header");
        }
        table_phi = has_phi;
        profile.basis = species.basis;
        fractions.clear();
#else
        if (!has_phi || first != names.size()) throw std::invalid_argument(expected);
#endif
        table.clear();
        size_t line_number = 1;
        while (std::getline(in, line)) {
            ++line_number;
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            std::istringstream row(line);
            char a, b, c, d, e, split;
            InflowPoint pt{};
            auto& v = pt.value;
            if ((profile.space_time && (!(row >> pt.time >> split) || split != ',' || !std::isfinite(pt.time))) ||
                !(row >> pt.x >> a >> v.p >> b >> v.T >> c >> v.Mach) || a != ',' || b != ',' || c != ',' ||
                (has_phi && (!(row >> d >> v.phi) || d != ',')) ||
                (has_tv && (!(row >> e >> v.Tv) || e != ',' || !(v.Tv >= 100 && v.Tv <= 30000))) ||
                !std::isfinite(pt.x) ||
                !(v.p > 0 && v.T >= 100 && v.T <= 30000 && v.Mach >= 0 && v.phi >= 0) ||
                !std::isfinite(v.p) || !std::isfinite(v.Mach) || !std::isfinite(v.phi))
                throw std::invalid_argument("Invalid inflow CSV row " + std::to_string(line_number));
#ifdef __CUDACC__
            if (species.basis) {
                try {
                    species.append(fractions, names, first, [&](size_t k) {
                        char comma;
                        double value;
                        if (!(row >> comma >> value) || comma != ',' || !std::isfinite(value))
                            throw std::invalid_argument("invalid fraction " + names[k]);
                        return value;
                    });
                } catch (const std::invalid_argument& err) {
                    throw std::invalid_argument("Invalid inflow CSV row "+std::to_string(line_number)+" "+err.what());
                }
            }
#endif
            if (!(row >> std::ws).eof())
                throw std::invalid_argument("Invalid inflow CSV row " + std::to_string(line_number));
            if (table.size() >= size_t(std::numeric_limits<int>::max()))
                throw std::invalid_argument("inflow CSV exceeds index range");
            if (!table.empty()) {
                const auto& prev = table.back();
                if (pt.time < prev.time || !std::isfinite(pt.time - prev.time) ||
                    (pt.time == prev.time && (pt.x <= prev.x || !std::isfinite(pt.x - prev.x))))
                    throw std::invalid_argument("Invalid inflow CSV row " + std::to_string(line_number) +
                                                " (coordinates must be strictly increasing within each time slice)");
            }
            table.push_back(pt);
        }
        if (table.empty() || in.bad()) throw std::invalid_argument("Empty or unreadable inflow CSV");
        profile.count = int(table.size());
        if (profile.space_time) {
            int first = 0;
            while (first < profile.count) {
                int end = first + 1;
                while (end < profile.count && table[end].time == table[first].time) ++end;
                for (int j = first; j < end; ++j) {
                    table[j].first = first;
                    table[j].last = end-1;
                }
                first = end;
            }
        }
    }
    // 先处理文件和波形名称，再把剩余参数解析为有限数值。
    void parse(const std::string& key, const std::string& value) {
        auto& p = profile;
#ifdef __CUDACC__
        if (key == "--inflow_mix") return mix.parse(value, key);
        if (key == "--inflow_phi_y0" || key == "--inflow_phi_y1" || key == "--inflow_phi_amp")
            profile_phi = true;
#endif
#ifdef ODW_CUSTOM_MECH
        if (key == "--inflow_Y") return parse_mass_fractions(value);
#endif
        if (key == "--inflow_csv") return read_csv(value);
        if (key == "--inflow_at") {
            Query q{};
            char comma;
            std::istringstream in(value);
            if (!(in >> q.y >> comma >> q.time) || comma != ',' || !(in >> std::ws).eof() ||
                !std::isfinite(q.y) || !std::isfinite(q.time) || q.time < 0)
                throw std::invalid_argument("--inflow_at expects y_m,time_s with nonnegative time");
            queries.push_back(q);
            return;
        }
        if (key == "--inflow_unsteady") {
            if (value == "none")
                p.wave = Wave::None;
            else if (value == "sin")
                p.wave = Wave::Sin;
            else if (value == "step")
                p.wave = Wave::Step;
            else if (value == "pulse")
                p.wave = Wave::Pulse;
            else
                throw std::invalid_argument("Expected none, sin, step or pulse");
            return;
        }
        size_t used;
        double x = std::stod(value, &used);
        if (!std::isfinite(x) || used != value.size()) throw std::invalid_argument(key + " " + value);
        if (key == "--inflow_phi_y0")
            p.phi0 = x;
        else if (key == "--inflow_phi_y1")
            p.phi1 = x;
        else if (key == "--inflow_T_y0")
            p.T0 = x;
        else if (key == "--inflow_T_y1")
            p.T1 = x;
        else if (key == "--inflow_Tv_y0")
            p.Tv0 = x;
        else if (key == "--inflow_Tv_y1")
            p.Tv1 = x;
        else if (key == "--inflow_M_y0")
            p.M0 = x;
        else if (key == "--inflow_M_y1")
            p.M1 = x;
        else if (key == "--inflow_bl_delta")
            p.delta = x;
        else if (key == "--inflow_p_amp")
            p.amp.p = x;
        else if (key == "--inflow_T_amp")
            p.amp.T = x;
        else if (key == "--inflow_Tv_amp")
            p.amp.Tv = x;
        else if (key == "--inflow_M_amp")
            p.amp.Mach = x;
        else if (key == "--inflow_phi_amp")
            p.amp.phi = x;
        else if (key == "--inflow_freq")
            p.freq = x;
        else if (key == "--inflow_t_step")
            p.step = x;
        else if (key == "--inflow_t_width")
            p.width = x;
        else
            throw std::invalid_argument("Unknown option " + key);
    }
    // 检查端点是否成对给出，并用扰动下限排除非物理状态。
    void validate(double base_T = 300., double base_Tv = 0.) const {
        const auto& p = profile;
        auto pair = [](double a, double b) { return (a == -1 && b == -1) || (a >= 0 && b >= 0); };
        if (!pair(p.phi0, p.phi1) || !pair(p.T0, p.T1) || !pair(p.M0, p.M1) || p.T0 == 0 || p.T1 == 0 ||
            p.delta < 0 || p.freq < 0)
            throw std::invalid_argument(
                "Specify each inflow endpoint pair together with physical values");
        if (!(p.Tv0 == -1 && p.Tv1 == -1) &&
            !(p.Tv0 >= 100 && p.Tv0 <= 30000 && p.Tv1 >= 100 && p.Tv1 <= 30000))
            throw std::invalid_argument("--inflow_Tv_y0 and --inflow_Tv_y1 must both be in [100,30000] K");
        auto minimum = [&](double amp) { return p.wave == Wave::Sin ? -fabs(amp) : amp; };
        if (p.wave != Wave::None && (minimum(p.amp.p) <= -1 || minimum(p.amp.T) <= -1 ||
                                     minimum(p.amp.Tv) <= -1 || minimum(p.amp.Mach) < -1 ||
                                     minimum(p.amp.phi) < -1))
            throw std::invalid_argument("Unphysical inflow amplitude");
        // When Tv follows T, both relative amplitudes act on the same
        // waveform. Test the quadratic's interior extremum as well as endpoints.
        auto range = [&](double initial, double a, double b, const char* field) {
            auto check = [&](double f) {
                double v = initial * (1 + a * f) * (1 + b * f);
                if (!(v >= 100 && v <= 30000))
                    throw std::invalid_argument(std::string("inflow ") + field +
                                                " outside [100,30000] K including waveform");
            };
            check(0.);
            if (p.wave == Wave::None || (p.wave == Wave::Sin && p.freq == 0)) return;
            check(1.);
            if (p.wave == Wave::Sin) check(-1.);
            if (p.wave != Wave::Step && a != 0 && b != 0) {
                double f = -0.5 * (1. / a + 1. / b);
                if (f > (p.wave == Wave::Sin ? -1. : 0.) && f < 1.) check(f);
            }
        };
        auto temperatures = [&](double T, double Tv) {
            for (int side : {0, 1}) {
                double t = p.T0 >= 0 ? (side ? p.T1 : p.T0) : T;
                double tv = p.Tv0 >= 0 ? (side ? p.Tv1 : p.Tv0) : (Tv > 0 ? Tv : base_Tv);
                range(t, p.amp.T, 0., "T");
                range(tv > 0 ? tv : t, tv > 0 ? 0. : p.amp.T, p.amp.Tv, "Tv");
            }
        };
        if (table.empty()) temperatures(base_T, base_Tv);
        else for (const auto& pt : table) temperatures(pt.value.T, pt.value.Tv);
    }
};

// 氢氧摩尔比为 2φ，归一化后按分子量换算质量分数。
ODW_HD void mixture_inflow_conserved(const MechParams& mp, InflowValues q, bool neq, double theta_deg,
                                     const double* Y, double R_mix, double U_in[NVAR]) {
    double rho = q.p / (R_mix * q.T);

    double cv_tr = 0.0, hf0 = 0.0, cv_vib = 0.0;
    for (int s = 0; s < NS; ++s) {
        cv_tr += Y[s] * mp.sp[s].cv_tr;
        hf0 += Y[s] * mp.sp[s].hf0;
        if (mp.sp[s].n_modes > 0) cv_vib += Y[s] * species_cv_vib(mp.sp[s], q.T);
    }
    // 双温来流用冻结声速，单温来流的热容还要计入振动贡献。
    double gamma = 1.0 + R_mix / (neq ? cv_tr : (cv_tr + cv_vib));
    double a1 = sqrt(gamma * R_mix * q.T);
    double U_mag = q.Mach * a1;
    double rad = theta_deg * 3.14159265358979323846 / 180.0;
    double u1 = U_mag * cos(rad);
    double v1 = -U_mag * sin(rad);

    double ev1 = mixture_ev(mp, Y, neq && q.Tv > 0 ? q.Tv : q.T);
    double e_int = cv_tr * q.T + hf0 + ev1;
    double E1 = e_int + 0.5 * (u1 * u1 + v1 * v1);

    for (int s = 0; s < NS; ++s)
        U_in[s] = rho * Y[s];
    U_in[IDX_RHOU] = rho * u1;
    U_in[IDX_RHOV] = rho * v1;
    U_in[IDX_RHOE] = rho * E1;
    U_in[IDX_RHOEV] = rho * ev1;
}

ODW_HD void inflow_from_mass(const MechParams& mp, InflowValues q, bool neq, double theta_deg,
                            const double* y, double U_in[NVAR]) {
    double gas = 0.;
    for (int s = 0; s < NS; ++s) gas += y[s]*mp.sp[s].R;
    mixture_inflow_conserved(mp, q, neq, theta_deg, y, gas, U_in);
}

ODW_HD void inflow_conserved(const MechParams& mp, InflowValues q, bool neq, double theta_deg,
                             double U_in[NVAR], [[maybe_unused]] bool override_phi = false) {
#ifdef ODW_CUSTOM_MECH
    inflow_from_mass(mp, q, neq, theta_deg, mp.inflow_y, U_in);
#else
#ifdef __CUDACC__
    if (mp.fixed_composition && !override_phi)
        return inflow_from_mass(mp, q, neq, theta_deg, mp.inflow_y, U_in);
#endif
    // H2/air: 2 phi H2 + 1 O2 + 3.76 N2
    double X[NS] = {2.0 * q.phi, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.76};
    double sum_x = 0.0;
    for (int s = 0; s < NS; ++s)
        sum_x += X[s];
    for (int s = 0; s < NS; ++s)
        X[s] /= sum_x;

    double W_mix = 0.0;
    for (int s = 0; s < NS; ++s)
        W_mix += X[s] * mp.sp[s].W;
    double Y[NS];
    for (int s = 0; s < NS; ++s)
        Y[s] = X[s] * mp.sp[s].W / W_mix;

    double R_mix = RU / W_mix;
    mixture_inflow_conserved(mp, q, neq, theta_deg, Y, R_mix, U_in);
#endif
}

} // namespace odw2d
