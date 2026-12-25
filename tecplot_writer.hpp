// 二维和三维快照共用的字段定义及 Tecplot 文本输出。
// 输入为网格坐标、单元物理量、时刻以及可选的重叠网格标记。
// 二维按单元中心逐点写入，三维按变量分块写节点和单元数据。
// 每个时刻生成一个 .dat 文件，背景和前景各占一个区域。
// VTK 也使用这里的字段顺序、基本场范围和有限值检查。
#pragma once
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
enum Field {
    Temperature,
    Vibrational,
    Pressure,
    Peak,
    Water,
    OH,
    Mach,
    Density,
    VelX,
    VelY,
    Difference,
    Schlieren,
    H2,
    H,
    O2,
    O,
    HO2,
    H2O2,
    N2,
    Kinetic,
    Frequency,
    Eddy,
    Kappa,
    VelZ,
    Count
};
inline constexpr const char* names[] = {
    "T",    "Tv",         "p",     "p_max_smokefoil", "Y_H2O",     "Y_OH", "Mach",
    "rho",  "u",          "v",     "T_minus_Tv",      "schlieren", "Y_H2", "Y_H",
    "Y_O2", "Y_O",        "Y_HO2", "Y_H2O2",          "Y_N2",      "k",    "omega",
    "mu_t", "pasr_kappa", "w"};
static_assert(sizeof(names) / sizeof(*names) == Count);
using Row = std::array<double, Count>;

// 将热力学量、速度和质量分数整理成一行，并计算马赫数和温差。
inline Row fields(double T, double Tv, double p, double peak, const double* Y, double rho, double u,
                  double v, double w, double a) {
    return {T,
            Tv,
            p,
            std::max(p, peak),
            Y[5],
            Y[4],
            std::sqrt(u * u + v * v + w * w) / a,
            rho,
            u,
            v,
            T - Tv,
            0,
            Y[0],
            Y[1],
            Y[2],
            Y[3],
            Y[6],
            Y[7],
            Y[8],
            0,
            0,
            0,
            0,
            w};
}

// 每个原始单元对应一行，iblank 单独存放，不计入物理量列数。
struct Data {
    int count;
    std::vector<Row> rows;
    const std::vector<int>* mask;

    Data(size_t n, bool three, bool full, const std::vector<int>* iblank)
        : count(full ? (three ? Count : VelZ) : (three ? 7 : 6)), rows(n), mask(iblank) {
        if (mask && mask->size() != n) throw std::invalid_argument("Invalid iblank size");
    }
    // 只检查本次实际写出的列，发现非有限值时报告字段名。
    void check() const {
        for (const auto& row : rows)
            for (int j = 0; j < count; ++j)
                if (!std::isfinite(row[j]))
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
            if (data.mask) out << " \"iblank\"";
            out << '\n';
            variables = dim + data.count + (data.mask != nullptr);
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
