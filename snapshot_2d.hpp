// 将二维求解器的守恒量转换为 VTK 和 Tecplot 快照。
// CUDA 在设备上恢复快照所需的列，主机负责网格坐标和文件格式。
// 每个单元恢复 T、Tv、压力、速度和质量分数。
// 全量输出还计算密度梯度模，并按需附加 SST 和 PaSR 诊断量。
// 重叠网格先写背景再写前景，两个区域共用同一时刻。
#pragma once
#include "chem_step_v4.cuh"
#include "curvilinear_grid.cuh"
#include "tecplot_writer.hpp"
#ifdef __CUDACC__
#include "cuda_snapshot.cuh"
#endif

namespace odw2d::output {
// 均匀网格把单元中心写成采样点，曲线网格写真实节点和单元数据。
template<class Emit>
inline void vtk2d_file(const std::string& path, int nx, int ny, double dx, double dy,
                       const CurvilinearGridHost& grid, int count, bool mask,
                       const std::vector<double>& heat, Emit emit) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    out << std::setprecision(17) << "# vtk DataFile Version 3.0\nODW 2D\nBINARY\n";
    using curvilinear_detail::write_big_endian;
    const size_t n = size_t(nx)*ny;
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
    for (int k = 0; k < count + mask; ++k) {
        if (k == count)
            out << "SCALARS iblank int 1\n";
        else
            out << "SCALARS " << names[k] << " float 1\n";
        out << "LOOKUP_TABLE default\n";
        emit(out, k);
        out << '\n';
    }
    if (!heat.empty()) {
        out << "SCALARS " << Data::heat_name << " double 1\nLOOKUP_TABLE default\n";
        for (double q : heat) write_big_endian<uint64_t>(out, q);
        out << '\n';
    }
    out.close();
}

inline void vtk2d(const std::string& path, const Data& data, int nx, int ny, double dx, double dy,
                  const CurvilinearGridHost& grid) {
    const size_t n = data.rows.size();
    std::vector<uint32_t> buffer(n);
    vtk2d_file(path, nx, ny, dx, dy, grid, data.count, data.mask, data.heat, [&](std::ofstream& out, int k) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t word;
            if (k == data.count)
                word = (*data.mask)[i];
            else {
                float value = float(data.rows[i][k]);
                if (!std::isfinite(value))
                    throw std::runtime_error(std::string("VTK float overflow in ") + names[k]);
                std::memcpy(&word, &value, sizeof(word));
            }
            buffer[i] = __builtin_bswap32(word);
        }
        out.write(reinterpret_cast<const char*>(buffer.data()), n * sizeof(uint32_t));
    });
}

inline void write_zone2d(Tecplot& dat, const std::string& stem, bool foreground, const SimConfig& cfg,
                         int nx, int ny, const CurvilinearGridHost& grid, double dy, const Data& data) {
    data.check();
    if (cfg.vtk) {
        vtk2d(stem + ".vtk", data, nx, ny, cfg.dx, dy, grid);
        std::cout << "  -> Wrote " << stem << ".vtk\n";
    }
    if (cfg.tecplot) {
        auto x = [&](size_t i) { return grid.xc.empty() ? (i % nx + 0.5) * cfg.dx : grid.xc[i]; };
        auto y = [&](size_t i) { return dy + (grid.yc.empty() ? (i / nx + 0.5) * cfg.dx : grid.yc[i]); };
        dat.ordered(foreground ? "Foreground_Overset" : "Background", nx, ny, x, y, data);
    }
}

#ifdef __CUDACC__
struct Snapshot2D {
    size_t n, nx;
    double dx;
    const double *x, *y, *u, *tv, *peak, *k, *omega, *mut;
    const float* tau;
    const MechParams* mp;
    float kmin;
    bool neq;

    __device__ double rho(size_t i) const { return snapshot_density(u, i, n); }
    __device__ double gradient(size_t i) const {
        const size_t l = i%nx ? i-1 : i, r = i%nx+1<nx ? i+1 : i;
        const size_t b = i>=nx ? i-nx : i, t = i+nx<n ? i+nx : i;
        const double di = rho(r)-rho(l), dj = rho(t)-rho(b);
        // The Euclidean norm is invariant under foreground rotation and ALE
        // translation. Use the actual centre differences on a Plot3D grid.
        if (!x) {
            const double gx = l == r ? 0. : di / ((r-l)*dx);
            const double gy = b == t ? 0. : dj / (((t-b)/nx)*dx);
            return hypot(gx, gy);
        }
        const double xi = x[r]-x[l], yi = y[r]-y[l], xj = x[t]-x[b], yj = y[t]-y[b];
        const double det = xi*yj-xj*yi;
        if (det != 0.) return hypot(di*yj-dj*yi, xi*dj-xj*di)/fabs(det);
        return l!=r || t!=b ? fabs(di+dj)/hypot(xi+xj, yi+yj) : 0.;
    }
    template<bool Full>
    __device__ void store(size_t i, double* row) const {
        double state[NVAR], density, Y[NS], vx, vy, p, T = 1000., Tv = tv[i], a;
        for (int s = 0; s < NVAR; ++s) state[s] = u[s*n+i];
        conserved_to_primitive(*mp, state, neq, density, Y, vx, vy, p, T, Tv, a);
        store_fields<false, Full>(row, T, Tv, p, peak[i], Y, density, vx, vy, 0., a);
        if constexpr (Full) {
            row[Schlieren] = gradient(i);
            if (k) {
                row[Kinetic] = k[i];
                row[Frequency] = omega[i];
                if (mut) row[Eddy] = mut[i];
            }
            if (tau)
                row[Kappa] = advance_chem_single_substep<true>(*mp, state, 1., neq, false, Tv, tau[i], kmin);
        }
    }
};
#else
// 快照只读取湍动能、比耗散率和涡黏度。
struct Turbulence {
    double k, omega, mut;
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
                   const std::vector<int>& mask, Turb turbulence = {},
                   const float* tau = nullptr, float kmin = 0.05f, std::vector<double> heat = {}) {
    size_t n = size_t(nx) * ny;
    Data data(n, false, cfg.full_out, mask.empty() ? nullptr : &mask);
    data.heat = std::move(heat);
    auto x = [&](size_t i) { return grid.xc.empty() ? (i % nx + 0.5) * cfg.dx : grid.xc[i]; };
    auto y = [&](size_t i) { return dy + (grid.yc.empty() ? (i / nx + 0.5) * cfg.dx : grid.yc[i]); };
    for (size_t i = 0; i < n; ++i) {
        double state[NVAR], rho, Y[NS], u, v, p, T = 1000, Tv = 1000, a;
        for (int k = 0; k < NVAR; ++k)
            state[k] = U[k * n + i];
        conserved_to_primitive(mp, state, cfg.is_neq, rho, Y, u, v, p, T, Tv, a);
        auto& r = data.rows[i];
        r = fields(T, Tv, p, peak[i], Y, rho, u, v, 0, a);
        if (!cfg.full_out) continue;
        auto t = turbulence(i);
        r[Kinetic] = t.k;
        r[Frequency] = t.omega;
        r[Eddy] = t.mut;
        if (tau)
            r[Kappa] =
                advance_chem_single_substep<true>(mp, state, 1., cfg.is_neq, false, Tv, tau[i], kmin);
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
    write_zone2d(dat, stem, foreground, cfg, nx, ny, grid, dy, data);
}
#endif
} // namespace odw2d::output
