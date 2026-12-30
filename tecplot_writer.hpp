// 二维和三维快照共用的字段定义及 Tecplot 文本输出。
// 输入为网格坐标、单元物理量、时刻以及可选的重叠网格标记。
// 二维按单元中心逐点写入，三维按变量分块写节点和单元数据。
// 每个时刻生成一个 .dat 文件，背景和前景各占一个区域。
// VTK 也使用这里的字段顺序、基本场范围和有限值检查。
#pragma once
#include "mech_data.cuh"
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace odw2d::output {
// Keep legacy VTK fields first, including the 3D Mach field.
// 基本场排在最前，新增字段时须同步核对 names 和各维度的输出列数。
// Legacy snapshots place water and OH first. Custom snapshots keep file order.
constexpr int basic_species = ODW_USE_REDUCED_H2_SOLVER ? 2 : NS;
enum Field {
    Temperature, Vibrational, Pressure, Peak,
    Mach = Peak + 1 + basic_species, Density, VelX, VelY, Difference, Schlieren,
    Kinetic = Schlieren + 1 + NS - basic_species, Frequency, Eddy, Kappa, VelZ, Count
};
ODW_HD constexpr int species_column(int s) {
    if constexpr (ODW_USE_REDUCED_H2_SOLVER) {
        constexpr int columns[] = {Schlieren+1, Schlieren+2, Schlieren+3, Schlieren+4,
                                   Peak+2, Peak+1, Schlieren+5, Schlieren+6, Schlieren+7};
        return columns[s];
    }
    return Peak + 1 + s;
}
inline const auto names = [] {
    std::array<std::string, Count> n{"T", "Tv", "p", "p_max_smokefoil"};
    n[Mach] = "Mach"; n[Density] = "rho"; n[VelX] = "u"; n[VelY] = "v";
    n[Difference] = "T_minus_Tv"; n[Schlieren] = "schlieren";
    for (int s = 0; s < NS; ++s) n[species_column(s)] = std::string("Y_") + SPECIES_NAMES[s];
    n[Kinetic] = "k"; n[Frequency] = "omega"; n[Eddy] = "mu_t"; n[Kappa] = "pasr_kappa";
    n[VelZ] = "w";
    return n;
}();
using Row = std::array<double, Count>;

ODW_HD constexpr int column_count(bool three, bool full) {
    return full ? (three ? Count : VelZ) : (three ? Density : Mach);
}

template<bool Three, bool Full>
ODW_HD void store_fields(double* r, double T, double Tv, double p, double peak, const double* Y,
                         double rho, double u, double v, double w, double a) {
    r[Temperature] = T; r[Vibrational] = Tv; r[Pressure] = p; r[Peak] = p < peak ? peak : p;
    for (int s = 0; s < NS; ++s) {
        const int j = species_column(s);
        if (j < column_count(Three, Full)) r[j] = Y[s];
    }
    if constexpr (Three || Full) r[Mach] = sqrt(u * u + v * v + w * w) / a;
    if constexpr (Full) {
        r[Density] = rho; r[VelX] = u; r[VelY] = v;
        if constexpr (Three) r[VelZ] = w;
        r[Difference] = T - Tv;
        r[Schlieren] = r[Kinetic] = r[Frequency] = r[Eddy] = r[Kappa] = 0.;
    }
}

inline Row fields(double T, double Tv, double p, double peak, const double* Y, double rho, double u,
                  double v, double w, double a) {
    Row r{};
    store_fields<true, true>(r.data(), T, Tv, p, peak, Y, rho, u, v, w, a);
    return r;
}

constexpr int probe_width = 4 + (ODW_USE_REDUCED_H2_SOLVER ? 0 : NS);
inline void probe_header(std::ostream& out) {
    out << "t_us";
    for (int i : {1, 2}) {
        out << ",x" << i << "_m,p" << i << "_Pa,T" << i << "_K,dT" << i << "_K";
        if constexpr (!ODW_USE_REDUCED_H2_SOLVER)
            for (auto name : SPECIES_NAMES) out << ",Y_" << name << "_" << i;
    }
    out << '\n';
}

// 每个原始单元对应一行，iblank 单独存放，不计入物理量列数。
#ifdef __CUDACC__
// CUDA writes tightly packed rows directly into the output buffer. Compact
// snapshots never reserve unrequested species and turbulence columns.
class PackedRows {
    size_t width;
    std::vector<double> data;
  public:
    PackedRows(size_t n, size_t columns) : width(columns), data(n*columns) {}
    size_t size() const { return data.size()/width; }
    const double* operator[](size_t i) const { return data.data() + i*width; }
    double* operator[](size_t i) { return data.data() + i*width; }
};
#endif
struct Data {
    int count;
#ifdef __CUDACC__
    PackedRows rows;
#else
    std::vector<Row> rows;
#endif
    const std::vector<int>* mask;
    std::vector<double> heat;
    static constexpr const char* heat_name = "heat_release_W_m3";

    Data(size_t n, bool three, bool full, const std::vector<int>* iblank)
        : count(column_count(three, full)),
#ifdef __CUDACC__
          rows(n, count),
#else
          rows(n),
#endif
          mask(iblank) {
        if (mask && mask->size() != n) throw std::invalid_argument("Invalid iblank size");
    }
    // 只检查本次实际写出的列，发现非有限值时报告字段名。
    void check() const {
        if (!heat.empty() && heat.size() != rows.size()) throw std::invalid_argument("Invalid heat field size");
        for (double q : heat)
            if (!std::isfinite(q)) throw std::runtime_error("Nonfinite heat_release_W_m3");
        for (size_t i = 0; i < rows.size(); ++i)
            for (int j = 0; j < count; ++j)
                if (!std::isfinite(rows[i][j]))
                    throw std::runtime_error(std::string("Nonfinite ") + names[j]);
    }
};

// One writer per snapshot. A second call appends the foreground with the same variables.
// 同一快照共享文件头，第二次写入时只追加前景区域。
class Tecplot {
    std::ofstream out;
    double time;
    int variables = 0;

    void header(const char* title, const Data& data, int dim) {
        if (!variables) {
            out << "TITLE = \"ODW " << dim << "D\"\nVARIABLES = \"X\" \"Y\"";
            if (dim == 3) out << " \"Z\"";
            for (int k = 0; k < data.count; ++k)
                out << " \"" << names[k] << '"';
            if (!data.heat.empty()) out << " \"" << Data::heat_name << '"';
            if (data.mask) out << " \"iblank\"";
            out << '\n';
            variables = dim + data.count + !data.heat.empty() + (data.mask != nullptr);
        }
        out << "ZONE T=\"" << title << "\"";
    }

  public:
    Tecplot(bool enabled, const std::string& stem, double t) : time(t) {
        if (enabled) {
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.open(stem + ".dat");
            out << std::setprecision(17);
        }
    }
    void close() {
        if (out.is_open()) out.close();
    }

    // 二维坐标与场值都位于单元中心，按 i 最快的顺序写出。
    template <class X, class Y>
    void ordered(const char* title, int nx, int ny, X x, Y y, const Data& data) {
        header(title, data, 2);
        out << ", I=" << nx << ", J=" << ny << ", DATAPACKING=POINT, SOLUTIONTIME=" << time << '\n';
        for (size_t i = 0; i < data.rows.size(); ++i) {
            out << x(i) << ' ' << y(i);
            for (int k = 0; k < data.count; ++k)
                out << ' ' << data.rows[i][k];
            if (!data.heat.empty()) out << ' ' << data.heat[i];
            if (data.mask) out << ' ' << (*data.mask)[i];
            out << '\n';
        }
    }

    // 三维坐标按节点写入，场值按源单元映射，连接表改用从 1 开始的节点号。
    template <class Geometry>
    void unstructured(const char* title, const Geometry& g, double dy, const Data& data) {
        header(title, data, 3);
        out << ", N=" << g.points.size() << ", E=" << g.cells.size()
            << ", ZONETYPE=" << (g.tets ? "FETETRAHEDRON" : "FEBRICK")
            << ", DATAPACKING=BLOCK, VARLOCATION=([4-" << variables
            << "]=CELLCENTERED), SOLUTIONTIME=" << time << '\n';
        for (int j = 0; j < 3; ++j)
            for (auto p : g.points)
                out << p.axis(j) + (j == 1 ? dy : 0.) << '\n';
        for (int k = 0; k < data.count; ++k)
            for (const auto& cell : g.cells)
                out << data.rows[cell.source][k] << '\n';
        if (!data.heat.empty())
            for (const auto& cell : g.cells)
                out << data.heat[cell.source] << '\n';
        if (data.mask)
            for (const auto& cell : g.cells)
                out << (*data.mask)[cell.source] << '\n';
        int width = g.tets ? 4 : 8;
        for (const auto& cell : g.cells)
            for (int k = 0; k < width; ++k)
                out << cell.nodes[k] + 1 << (k + 1 == width ? '\n' : ' ');
    }
};
} // namespace odw2d::output
