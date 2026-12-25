// 将二维求解器的守恒量转换为 VTK 和 Tecplot 快照。
// 输入为主机上的分量数组、压力峰值、网格几何和壁面位移。
// 每个单元恢复 T、Tv、压力、速度和质量分数。
// 全量输出还计算密度梯度模，并按需附加 SST 和 PaSR 诊断量。
// 重叠网格先写背景再写前景，两个区域共用同一时刻。
#pragma once
#include "chem_step_v4.cuh"
#include "curvilinear_grid.cuh"
#include "tecplot_writer.hpp"

namespace odw2d::output {
// 均匀网格把单元中心写成采样点，曲线网格写真实节点和单元数据。
inline void vtk2d(const std::string& path, const Data& data, int nx, int ny, double dx, double dy,
                  const CurvilinearGridHost& grid) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    out << std::setprecision(17) << "# vtk DataFile Version 3.0\nODW 2D\nBINARY\n";
    using curvilinear_detail::write_big_endian;
    const size_t n = data.rows.size();
    if (grid.x_node.empty()) {
        out << "DATASET STRUCTURED_POINTS\nDIMENSIONS " << nx << ' ' << ny << " 1\n"
            << "ORIGIN " << 0.5 * dx << ' ' << dy + 0.5 * dx << " 0\n"
            << "SPACING " << dx << ' ' << dx << " 1\nPOINT_DATA " << n << '\n';
    } else {
        out << "DATASET STRUCTURED_GRID\nDIMENSIONS " << nx + 1 << ' ' << ny + 1 << " 1\n"
            << "POINTS " << grid.x_node.size() << " double\n";
        for (size_t i = 0; i < grid.x_node.size(); ++i) {
            write_big_endian<uint64_t>(out, grid.x_node[i]);
            write_big_endian<uint64_t>(out, grid.y_node[i] + dy);
            write_big_endian<uint64_t>(out, 0.);
        }
        out << "\nCELL_DATA " << n << '\n';
    }
    // 二进制 VTK 使用大端字节序，物理量写成浮点数，iblank 写成整数。
    std::vector<uint32_t> buffer(n);
    for (int k = 0; k < data.count + (data.mask != nullptr); ++k) {
        if (k == data.count)
            out << "SCALARS iblank int 1\n";
        else
            out << "SCALARS " << names[k] << " float 1\n";
        out << "LOOKUP_TABLE default\n";
        for (size_t i = 0; i < n; ++i) {
            uint32_t word;
            if (k == data.count)
                word = (*data.mask)[i];
            else {
                float value = float(data.rows[i][k]);
                std::memcpy(&word, &value, sizeof(word));
            }
            buffer[i] = __builtin_bswap32(word);
        }
        out.write(reinterpret_cast<const char*>(buffer.data()), n * sizeof(uint32_t));
        out << '\n';
    }
    out.close();
}

// 快照只读取湍动能、比耗散率和涡黏度。
struct Turbulence {
    double k, omega, mut;
};
// The 2D foreground advances inviscid transport and chemistry. It has no
// independent SST/PaSR arrays. Sample those four background diagnostics at
// the rotated cell centers for visualization only.
// 前景没有独立的 SST 和 PaSR 场，从背景插值得到的诊断值仅用于显示。
struct OversetDiagnostics {
    int nx, ny;
    double dx;
    std::vector<std::array<double, 4>> values;

    void sample(double x, double y, Row& row) const {
        double a = std::clamp(x / dx - 0.5, 0., nx - 1.), b = std::clamp(y / dx - 0.5, 0., ny - 1.);
        int i = int(a), j = int(b);
        size_t p = size_t(j) * nx + i, r = p + (i + 1 < nx), stride = j + 1 < ny ? nx : 0;
        for (int k = 0; k < 4; ++k) {
            double lo = interpolate(values[p][k], values[r][k], a - i);
            double hi = interpolate(values[p + stride][k], values[r + stride][k], a - i);
            row[Kinetic + k] = interpolate(lo, hi, b - j);
        }
    }
};

// 未提供湍流场时用零值填充相应列。
struct NoTurbulence {
    Turbulence operator()(size_t) const { return {}; }
};

// 每次处理一个网格区域，VTK 分文件写，Tecplot 共用一个文件。
template <class Turb = NoTurbulence>
inline void zone2d(Tecplot& dat, const std::string& stem, bool foreground, const SimConfig& cfg,
                   const MechParams& mp, int nx, int ny, const CurvilinearGridHost& grid, double dy,
                   const std::vector<double>& U, const std::vector<double>& peak,
                   const std::vector<int>& mask, OversetDiagnostics& diagnostics, Turb turbulence = {},
                   const float* tau = nullptr, float kmin = 0.05f) {
    size_t n = size_t(nx) * ny;
    Data data(n, false, cfg.full_out, mask.empty() ? nullptr : &mask);
    if (cfg.full_out && cfg.use_overset && !foreground) diagnostics.values.resize(n);
    auto x = [&](size_t i) { return grid.xc.empty() ? (i % nx + 0.5) * cfg.dx : grid.xc[i]; };
    auto y = [&](size_t i) { return dy + (grid.yc.empty() ? (i / nx + 0.5) * cfg.dx : grid.yc[i]); };
    for (size_t i = 0; i < n; ++i) {
        double state[NVAR], rho, Y[NS], u, v, p, T = 1000, Tv = 1000, a;
        for (int k = 0; k < NVAR; ++k)
            state[k] = U[k * n + i];
        conserved_to_primitive(mp, state, cfg.is_neq, rho, Y, u, v, p, T, Tv, a);
        auto& r = data.rows[i];
        r = fields(T, Tv, p, peak[i], Y, rho, u, v, 0, a);
        // Retain the background smokefoil recorded at the solver's CFL cadence.
        if (!foreground) r[Peak] = peak[i];
        if (!cfg.full_out) continue;
        if (foreground) {
            diagnostics.sample(grid.xc[i], grid.yc[i], r);
            continue;
        }
        auto t = turbulence(i);
        r[Kinetic] = t.k;
        r[Frequency] = t.omega;
        r[Eddy] = t.mut;
        if (tau)
            r[Kappa] =
                advance_chem_single_substep<true>(mp, state, 1., cfg.is_neq, false, Tv, tau[i], kmin);
        if (cfg.use_overset) diagnostics.values[i] = {r[Kinetic], r[Frequency], r[Eddy], r[Kappa]};
    }
    // 沿两条网格线差分，再换算到物理坐标，得到纹影量 |∇ρ|。
    // Differentiate along both lines of cell centers, then invert the local
    // coordinate Jacobian. Use one-sided differences next to the boundaries.
    if (cfg.full_out)
        for (size_t i = 0; i < n; ++i) {
            size_t l = i % nx ? i - 1 : i, r = i % nx + 1 < size_t(nx) ? i + 1 : i;
            size_t b = i >= size_t(nx) ? i - nx : i, t = i + nx < n ? i + nx : i;
            double xi = x(r) - x(l), yi = y(r) - y(l), xj = x(t) - x(b), yj = y(t) - y(b);
            double di = data.rows[r][Density] - data.rows[l][Density];
            double dj = data.rows[t][Density] - data.rows[b][Density];
            double det = xi * yj - xj * yi;
            if (det != 0)
                data.rows[i][Schlieren] =
                    std::hypot(di * yj - dj * yi, xi * dj - xj * di) / std::abs(det);
            else if (l != r || t != b)
                data.rows[i][Schlieren] = std::abs(di + dj) / std::hypot(xi + xj, yi + yj);
        }
    data.check();
    if (cfg.vtk) {
        vtk2d(stem + ".vtk", data, nx, ny, cfg.dx, dy, grid);
        std::cout << "  -> Wrote " << stem << ".vtk\n";
    }
    if (cfg.tecplot) dat.ordered(foreground ? "Foreground_Overset" : "Background", nx, ny, x, y, data);
}
} // namespace odw2d::output
