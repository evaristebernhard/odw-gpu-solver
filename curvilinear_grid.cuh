// 二维单块 Plot3D 网格读入、几何计算及曲线网格输运。
// 支持文本和带 Fortran 记录标记的二进制坐标数据。
// 从节点坐标计算单元面积、中心、面矢量、壁距和最小尺度。
// 面矢量含边长，方向按逻辑坐标递增方向约定。
// 设备端利用这些几何量计算 ALE 对流及黏性通量并更新守恒量。
#pragma once

#include "flux_hllc_fast.cuh"
#include "turbulence_pysr_gpu.cuh"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace odw2d {

// 节点、单元和两组面各有自己的行跨度，均以 i 为连续下标。
struct CurvilinearGridHost {
    int nx = 0, ny = 0;
    // All arrays are i-fastest. Nodes have dimensions (nx + 1, ny + 1).
    std::vector<double> x_node, y_node;
    std::vector<double> xc, yc, area, h_min;
    // Face vectors point toward increasing i or j and include the edge length.
    // The i-face and j-face arrays have dimensions (nx + 1, ny) and (nx, ny + 1).
    std::vector<double> Sxi, Syi, Lxi;
    std::vector<double> Sxj, Syj, Lyj;
    std::vector<double> y_wall;
};

// 按底面中点从左至右找壁面起点，返回 nx 表示整段对称。
inline int wedge_start(int nx, double dx, const CurvilinearGridHost& g, double wedge_x) {
    if (wedge_x <= -1e20) return 0;
    for (int i = 0; i < nx; ++i) {
        double x = g.x_node.empty() ? (i + 0.5) * dx : 0.5 * (g.x_node[i] + g.x_node[i + 1]);
        if (x >= wedge_x) return i;
    }
    return nx;
}

// 按左边界、上边界的顺序收集入口面中心高度，与来流数组顺序一致。
inline std::vector<double> inlet_face_y(int nx, int ny, double dx, const CurvilinearGridHost& g) {
    std::vector<double> y(ny + nx);
    for (int j = 0; j < ny; ++j) {
        size_t p = size_t(j) * (nx + 1);
        y[j] = g.y_node.empty() ? (j + 0.5) * dx : 0.5 * (g.y_node[p] + g.y_node[p + nx + 1]);
    }
    for (int i = 0; i < nx; ++i) {
        size_t p = size_t(ny) * (nx + 1) + i;
        y[ny + i] = g.y_node.empty() ? ny * dx : 0.5 * (g.y_node[p] + g.y_node[p + 1]);
    }
    return y;
}

namespace curvilinear_detail {

inline bool set_dimensions(CurvilinearGridHost& g, std::uint32_t ni, std::uint32_t nj) {
    if (ni < 2 || nj < 2 || ni > std::numeric_limits<int>::max() ||
        nj > std::numeric_limits<int>::max() || ni > g.x_node.max_size() / nj) {
        return false;
    }
    g.nx = static_cast<int>(ni) - 1;
    g.ny = static_cast<int>(nj) - 1;
    return true;
}

inline bool read_dimension(std::istream& input, std::uint32_t& value) {
    std::string token;
    if (!(input >> token)) return false;
    const char* end = token.data() + token.size();
    const char* begin = token.data() + (token.front() == '+');
    const auto result = std::from_chars(begin, end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

// 读入各坐标分量，兼容 Fortran 双精度数使用的 D 指数。
inline bool read_ascii_coordinates(std::istream& input, CurvilinearGridHost& g, bool has_nk) {
    std::uint32_t nk;
    if (has_nk && (!read_dimension(input, nk) || nk != 1)) return false;

    std::string token;
    auto read_value = [&](double& value) {
        if (!(input >> token)) return false;
        // Fortran writers can use D exponents for double precision.
        const auto exponent = token.find_first_of("Dd");
        if (exponent != std::string::npos) token[exponent] = 'e';
        const char* end = token.data() + token.size();
        const char* begin = token.data() + (token.front() == '+');
        const auto result = std::from_chars(begin, end, value);
        return result.ec == std::errc{} && result.ptr == end && std::isfinite(value);
    };
    for (double& value : g.x_node) if (!read_value(value)) return false;
    for (double& value : g.y_node) if (!read_value(value)) return false;
    auto at_end = [&] { return (input.eof() || (input >> std::ws).eof()) && !input.bad(); };
    if (at_end()) return true;
    if (!has_nk) return false;
    double z;
    for (std::size_t i = 0; i < g.x_node.size(); ++i) if (!read_value(z)) return false;
    return at_end();
}

inline bool read_ascii(std::istream& input, std::size_t bytes, CurvilinearGridHost& g) {
    input.imbue(std::locale::classic());
    std::uint32_t ni, nj;
    if (!read_dimension(input, ni)) return false;
    if (ni == 1 && !read_dimension(input, ni)) return false;
    if (!read_dimension(input, nj) || !set_dimensions(g, ni, nj)) return false;
    const std::size_t n = static_cast<std::size_t>(ni) * nj;
    // At least one byte per coordinate, before accounting for separators.
    if (n > bytes / 2) return false;
    const auto coordinates = input.tellg();
    g.x_node.resize(n);
    g.y_node.resize(n);
    if (read_ascii_coordinates(input, g, false)) return true;
    input.clear();
    input.seekg(coordinates);
    return read_ascii_coordinates(input, g, true);
}

template <typename UInt>
inline UInt read_integer(const unsigned char* bytes, bool big_endian) {
    UInt value = 0;
    for (std::size_t k = 0; k < sizeof(UInt); ++k) {
        value = (value << 8) | bytes[big_endian ? k : sizeof(UInt) - 1 - k];
    }
    return value;
}

// 校验二进制记录首尾的字节数，避免把记录标记误读成坐标。
struct FortranRecords {
    const std::vector<unsigned char>& data;
    bool big_endian;
    std::size_t offset = 0;

    const unsigned char* next(std::size_t& size) {
        if (data.size() - offset < 8) return nullptr;
        const auto* record = data.data() + offset;
        size = read_integer<std::uint32_t>(record, big_endian);
        if (size > data.size() - offset - 8 ||
            read_integer<std::uint32_t>(record + 4 + size, big_endian) != size) {
            return nullptr;
        }
        offset += size + 8;
        return record + 4;
    }

    bool done() const { return offset == data.size(); }
};

template <typename Real, typename UInt>
inline bool decode_binary_coordinates(const std::array<const unsigned char*, 3>& components,
                                      std::size_t n, bool big_endian, CurvilinearGridHost& g) {
    g.x_node.resize(n);
    g.y_node.resize(n);
    double* output[] = {g.x_node.data(), g.y_node.data(), nullptr};
    for (std::size_t component = 0; component < components.size() && components[component]; ++component) {
        const auto* src = components[component];
        for (std::size_t i = 0; i < n; ++i, src += sizeof(Real)) {
            const auto bits = read_integer<UInt>(src, big_endian);
            Real value;
            std::memcpy(&value, &bits, sizeof(value));
            if (!std::isfinite(value)) return false;
            if (output[component]) output[component][i] = value;
        }
    }
    return true;
}

// 根据记录长度判断坐标精度，兼容分量合写和分开写入。
inline bool read_binary(const std::vector<unsigned char>& data, bool big_endian, CurvilinearGridHost& g) {
    FortranRecords records{data, big_endian};
    std::size_t size;
    const auto* dimensions = records.next(size);
    if (!dimensions) return false;
    if (size == 4) {
        if (read_integer<std::uint32_t>(dimensions, big_endian) != 1) return false;
        dimensions = records.next(size);
    }
    if (!dimensions || (size != 8 && size != 12)) return false;
    const bool has_nk = size == 12;
    if (has_nk && read_integer<std::uint32_t>(dimensions + 8, big_endian) != 1) return false;
    const auto ni = read_integer<std::uint32_t>(dimensions, big_endian);
    const auto nj = read_integer<std::uint32_t>(dimensions + 4, big_endian);
    if (!set_dimensions(g, ni, nj)) return false;
    const std::size_t n = static_cast<std::size_t>(ni) * nj;

    const auto* first = records.next(size);
    if (!first || size % n != 0) return false;
    std::array<const unsigned char*, 3> components{first, nullptr, nullptr};
    std::size_t width = size / n;
    if (records.done()) {
        // A single record holds X and Y, with an optional Z for nk == 1.
        const bool has_z = has_nk && (width == 12 || width == 24);
        width /= has_z ? 3 : 2;
        if ((width != 4 && width != 8) || size != n * width * (has_z ? 3 : 2)) return false;
        components[1] = first + n * width;
        if (has_z) components[2] = components[1] + n * width;
    } else {
        // Some writers put each coordinate array in its own record.
        if (width != 4 && width != 8) return false;
        for (std::size_t k = 1; k < components.size() && !records.done(); ++k) {
            if (k == 2 && !has_nk) return false;
            std::size_t component_size;
            components[k] = records.next(component_size);
            if (!components[k] || component_size != size) return false;
        }
        if (!records.done()) return false;
    }
    return width == 4 ? decode_binary_coordinates<float, std::uint32_t>(components, n, big_endian, g)
                      : decode_binary_coordinates<double, std::uint64_t>(components, n, big_endian, g);
}

// 局部二维坐标用于叉积求面积和判别节点绕序。
struct Point {
    double x, y;
};

inline Point operator-(Point a, Point b) { return {a.x - b.x, a.y - b.y}; }
inline double cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }

// 由四边形顶点生成几何量，检查退化单元及网格方向。
inline bool compute_metrics(CurvilinearGridHost& g, const std::string& path) {
    const std::size_t nx = g.nx, ny = g.ny, ni = nx + 1;
    auto node = [&](std::size_t k) { return Point{g.x_node[k], g.y_node[k]}; };
    g.xc.resize(nx * ny);
    g.yc.resize(nx * ny);
    g.area.resize(nx * ny);
    g.h_min.resize(nx * ny);
    g.y_wall.resize(nx * ny);

    // A shared face must have the same orientation for both neighboring cells.
    double orientation = 0.0;
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const auto k = j * ni + i;
            const Point origin = node(k);
            const Point b = node(k + 1) - origin;
            const Point c = node(k + ni + 1) - origin;
            const Point d = node(k + ni) - origin;
            // Translated shoelace formula, split along the diagonal from origin to c.
            const double abc = cross(b, c), acd = cross(c, d);
            const double twice_area = abc + acd;
            if (orientation == 0.0) orientation = twice_area < 0.0 ? -1.0 : 1.0;
            if (!std::isfinite(twice_area) || !(orientation * twice_area > 0.0) ||
                !(orientation * cross(b, d) > 0.0) || !(orientation * abc > 0.0) ||
                !(orientation * acd > 0.0) || !(orientation * cross(c - b, d - c) > 0.0)) {
                std::fprintf(stderr, "Plot3D '%s': degenerate, folded, or inconsistently oriented cell (%zu, %zu)\n",
                             path.c_str(), i, j);
                return false;
            }
            const auto cell = j * nx + i;
            const double wb = (abc / twice_area) / 3.0, wd = (acd / twice_area) / 3.0;
            g.xc[cell] = origin.x + (b.x + c.x) * wb + (c.x + d.x) * wd;
            g.yc[cell] = origin.y + (b.y + c.y) * wb + (c.y + d.y) * wd;
            g.area[cell] = 0.5 * std::abs(twice_area);
        }
    }

    auto faces = [&](std::vector<double>& sx, std::vector<double>& sy, std::vector<double>& length,
                     std::size_t cols, std::size_t rows, std::size_t step, double sign) {
        sx.resize(cols * rows);
        sy.resize(cols * rows);
        length.resize(cols * rows);
        for (std::size_t j = 0; j < rows; ++j) {
            for (std::size_t i = 0; i < cols; ++i) {
                const auto k = j * ni + i;
                const auto f = j * cols + i;
                const Point edge = node(k + step) - node(k);
                sx[f] = sign * edge.y;
                sy[f] = -sign * edge.x;
                length[f] = std::hypot(edge.x, edge.y);
                if (!(length[f] > 0.0) || !std::isfinite(length[f])) return false;
            }
        }
        return true;
    };
    if (!faces(g.Sxi, g.Syi, g.Lxi, ni, ny, ni, orientation) ||
        !faces(g.Sxj, g.Syj, g.Lyj, nx, ny + 1, 1, -orientation)) {
        std::fprintf(stderr, "Plot3D '%s': invalid face length\n", path.c_str());
        return false;
    }
    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const auto cell = j * nx + i;
            const auto face_i = j * ni + i;
            const double longest = std::max({g.Lxi[face_i], g.Lxi[face_i + 1],
                                             g.Lyj[cell], g.Lyj[cell + nx]});
            g.h_min[cell] = g.area[cell] / longest;
            // 将中心到下壁面中点的连线投影到局部法向，得到 SST 所需壁距。
            // Project the centroid-to-wall-midpoint vector onto the local unit normal.
            const double dx = g.xc[cell] - (g.x_node[i] + 0.5 * (g.x_node[i + 1] - g.x_node[i]));
            const double dy = g.yc[cell] - (g.y_node[i] + 0.5 * (g.y_node[i + 1] - g.y_node[i]));
            g.y_wall[cell] = std::abs(dx * (g.Sxj[i] / g.Lyj[i]) + dy * (g.Syj[i] / g.Lyj[i]));
            if (!(g.h_min[cell] > 0.0) || !std::isfinite(g.h_min[cell]) ||
                !std::isfinite(g.y_wall[cell]) ||
                !std::isfinite(g.xc[cell]) || !std::isfinite(g.yc[cell])) {
                std::fprintf(stderr, "Plot3D '%s': invalid metrics at cell (%zu, %zu)\n", path.c_str(), i, j);
                return false;
            }
        }
    }
    if (orientation < 0.0) {
        std::fprintf(stderr, "Plot3D '%s': clockwise cell ordering; corrected face normals and used positive areas\n",
                     path.c_str());
    }
    return true;
}

template <typename UInt, typename Real>
inline void write_big_endian(std::ostream& stream, Real value) {
    static_assert(sizeof(UInt) == sizeof(Real));
    UInt bits;
    std::memcpy(&bits, &value, sizeof(bits));
    unsigned char bytes[sizeof(bits)];
    for (std::size_t k = 0; k < sizeof(bits); ++k) {
        bytes[sizeof(bits) - 1 - k] = static_cast<unsigned char>(bits >> (8 * k));
    }
    stream.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

} // namespace curvilinear_detail

// 先识别文件格式，坐标读取成功后统一计算几何量。
inline bool load_plot3d_2d(const std::string& path, CurvilinearGridHost& g) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        std::fprintf(stderr, "Plot3D '%s': cannot open grid\n", path.c_str());
        return false;
    }
    CurvilinearGridHost loaded;
    const auto bytes = input.tellg();
    std::array<unsigned char, 4> prefix{};
    input.seekg(0);
    if (bytes < static_cast<std::streamoff>(prefix.size()) ||
        !input.read(reinterpret_cast<char*>(prefix.data()), prefix.size())) {
        std::fprintf(stderr, "Plot3D '%s': missing grid header\n", path.c_str());
        return false;
    }
    input.seekg(0);
    using curvilinear_detail::read_integer;
    const auto le = read_integer<std::uint32_t>(prefix.data(), false);
    const auto be = read_integer<std::uint32_t>(prefix.data(), true);
    const auto is_marker = [](std::uint32_t value) { return value == 4 || value == 8 || value == 12; };
    bool parsed;
    if (is_marker(le) || is_marker(be)) {
        std::vector<unsigned char> binary(static_cast<std::size_t>(bytes));
        parsed = input.read(reinterpret_cast<char*>(binary.data()), bytes) &&
                 curvilinear_detail::read_binary(binary, is_marker(be), loaded);
    } else {
        parsed = curvilinear_detail::read_ascii(input, static_cast<std::size_t>(bytes), loaded);
    }
    if (!parsed) {
        std::fprintf(stderr, "Plot3D '%s': expected one 2D block with finite coordinates and optional nk=1\n",
                     path.c_str());
        return false;
    }
    if (!curvilinear_detail::compute_metrics(loaded, path)) return false;
    g = std::move(loaded);
    return true;
}

#ifdef __CUDACC__

// 设备端保留推进所需的几何数组，原始节点由主机保存用于输出。
struct CurvilinearGridDevice {
    double* d_area = nullptr;
    double* d_hmin = nullptr;
    double* d_ywall = nullptr;
    double* d_Sxi = nullptr;
    double* d_Syi = nullptr;
    double* d_Sxj = nullptr;
    double* d_Syj = nullptr;

    CurvilinearGridDevice() = default;
    CurvilinearGridDevice(const CurvilinearGridDevice&) = delete;
    CurvilinearGridDevice& operator=(const CurvilinearGridDevice&) = delete;
    ~CurvilinearGridDevice() { free_dev(); }

    void upload(const CurvilinearGridHost& g) {
        if (g.nx <= 0 || g.ny <= 0) throw std::invalid_argument("CUDA grid has invalid dimensions");
        const auto nx = static_cast<std::size_t>(g.nx), ny = static_cast<std::size_t>(g.ny);
        if (g.area.size() != nx * ny || g.h_min.size() != nx * ny || g.y_wall.size() != nx * ny ||
            g.Sxi.size() != (nx + 1) * ny || g.Syi.size() != (nx + 1) * ny ||
            g.Sxj.size() != nx * (ny + 1) || g.Syj.size() != nx * (ny + 1)) {
            throw std::invalid_argument("CUDA grid metric array sizes do not match dimensions");
        }
        auto check = [](cudaError_t status) {
            if (status != cudaSuccess) {
                throw std::runtime_error(std::string("CUDA grid upload: ") + cudaGetErrorString(status));
            }
        };
        auto copy = [&](double*& dst, const std::vector<double>& src) {
            const auto bytes = src.size() * sizeof(double);
            check(cudaMalloc(&dst, bytes));
            check(cudaMemcpy(dst, src.data(), bytes, cudaMemcpyHostToDevice));
        };
        CurvilinearGridDevice pending;
        copy(pending.d_area, g.area);
        copy(pending.d_hmin, g.h_min);
        copy(pending.d_ywall, g.y_wall);
        copy(pending.d_Sxi, g.Sxi);
        copy(pending.d_Syi, g.Syi);
        copy(pending.d_Sxj, g.Sxj);
        copy(pending.d_Syj, g.Syj);
        std::swap(d_area, pending.d_area);
        std::swap(d_hmin, pending.d_hmin);
        std::swap(d_ywall, pending.d_ywall);
        std::swap(d_Sxi, pending.d_Sxi);
        std::swap(d_Syi, pending.d_Syi);
        std::swap(d_Sxj, pending.d_Sxj);
        std::swap(d_Syj, pending.d_Syj);
    }

    void free_dev() noexcept {
        for (double** ptr : {&d_area, &d_hmin, &d_ywall, &d_Sxi, &d_Syi, &d_Sxj, &d_Syj}) {
            if (*ptr) cudaFree(std::exchange(*ptr, nullptr));
        }
    }
};

namespace curvilinear_detail {

constexpr int momentum_x = IDX_RHOU, momentum_y = IDX_RHOV, total_energy = IDX_RHOE;

// 用基址和分量跨度统一访问内部单元及入口状态。
struct CellView {
    const double* base;
    std::size_t stride;

    __device__ float operator[](int k) const { return static_cast<float>(base[k * stride]); }
};

// 出口沿用最外层单元，底壁镜像在面重构时处理。
__device__ inline CellView cell_view(int i, int j, int nx, int ny, std::size_t n,
                                     const double* src, const double* inflow, bool top_outflow) {
    j = top_row(j, ny, top_outflow);
    if (i < 0 || j >= ny) return {inflow, 1};
    if (i >= nx) i = nx - 1;
    // The face reconstruction applies the wall condition to this mirrored row.
    if (j < 0) j = -1 - j;
    return {src + static_cast<std::size_t>(j) * nx + i, n};
}

// 反射相对壁面的法向速度，并按动能变化修正总能量。
__device__ inline void reflect_wall(CellView interior, double nx, double ny, float wy_mesh,
                                    float& mx, float& my, float& energy) {
    mx = interior[momentum_x];
    my = interior[momentum_y];
    energy = interior[total_energy];
    if (wy_mesh == 0.0f) {
        const double twice_normal = 2.0 * (mx * nx + my * ny);
        mx = static_cast<float>(mx - twice_normal * nx);
        my = static_cast<float>(my - twice_normal * ny);
        return;
    }
    double rho = 0.0;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) rho += fmaxf(interior[s], 0.0f);
    const double wn = wy_mesh * ny;
    // vn_ghost = 2*wn - vn. The kinetic energy change is wn times the momentum jump.
    const double jump = 2.0 * (rho * wn - (mx * nx + my * ny));
    mx = static_cast<float>(mx + jump * nx);
    my = static_cast<float>(my + jump * ny);
    energy = static_cast<float>(energy + wn * jump);
}

// 壁面直接使用镜像状态，邻壁内面重构也要补齐壁外数据。
static __device__ __noinline__ void face_flux(int i, int j, bool j_face, int nx, int ny,
                                             std::size_t n, const double* src, const double* inflow,
                                             const MechParams& mp, bool is_neq, double fnx, double fny,
                                             const double* Sxj, const double* Syj, float F[NVAR],
                                             float wy_mesh, bool top_outflow) {
    const int di = !j_face, dj = j_face;
    const CellView right = cell_view(i, j, nx, ny, n, src, inflow, top_outflow);
    float UL[NVAR], UR[NVAR];
    const bool at_wall = j_face && j == 0;
    if (at_wall) {
        #pragma unroll 1
        for (int k = 0; k < NVAR; ++k) UL[k] = UR[k] = right[k];
        reflect_wall(right, fnx, fny, wy_mesh, UL[momentum_x], UL[momentum_y], UL[total_energy]);
    } else {
        const CellView left = cell_view(i - di, j - dj, nx, ny, n, src, inflow, top_outflow);
        const CellView left_neighbor = cell_view(i - 2 * di, j - 2 * dj, nx, ny, n, src, inflow, top_outflow);
        const CellView right_neighbor = cell_view(i + di, j + dj, nx, ny, n, src, inflow, top_outflow);
        const bool stencil_crosses_wall = j_face && j == 1;
        float ghost_mx = 0.0f, ghost_my = 0.0f, ghost_E = 0.0f;
        if (stencil_crosses_wall) {
            const double sx = Sxj[i], sy = Syj[i];
            const double length = hypot(sx, sy);
            reflect_wall(left_neighbor, sx / length, sy / length, wy_mesh, ghost_mx, ghost_my, ghost_E);
        }
        #pragma unroll 1
        for (int k = 0; k < NVAR; ++k) {
            float um = left_neighbor[k];
            if (stencil_crosses_wall && k == momentum_x) um = ghost_mx;
            if (stencil_crosses_wall && k == momentum_y) um = ghost_my;
            if (stencil_crosses_wall && k == total_energy) um = ghost_E;
            const float ul = left[k], ur = right[k], up = right_neighbor[k];
            UL[k] = ul + 0.5f * venkat_limiter_f32(ul - um, ur - ul);
            UR[k] = ur - 0.5f * venkat_limiter_f32(ur - ul, up - ur);
        }
        float rho_l = 0.0f, rho_r = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < NS; ++k) { rho_l += UL[k]; rho_r += UR[k]; }
        const bool reset_l = !(rho_l > 1e-10f && UL[total_energy] > 0.0f);
        const bool reset_r = !(rho_r > 1e-10f && UR[total_energy] > 0.0f);
        if (reset_l || reset_r) {
            #pragma unroll 1
            for (int k = 0; k < NVAR; ++k) {
                if (reset_l) UL[k] = left[k];
                if (reset_r) UR[k] = right[k];
            }
        }
    }
    const float w_n = wy_mesh * static_cast<float>(fny);
    hllc_flux_2d_f32(mp, UL, UR, static_cast<float>(fnx), static_cast<float>(fny), is_neq, F, w_n);
    // EQ can start with nonzero rho*ev but has no separate vibrational equation.
    // Suppress the jump against the zero EQ star value.
    if (!is_neq) F[IDX_RHOEV] = 0.0f;
    if (at_wall) {
        // 不可穿透壁面只传递法向压力和移动壁面压力功。
        // The impermeable wall transfers normal momentum and does pressure work.
        const double pressure = F[momentum_x] * fnx + F[momentum_y] * fny;
        #pragma unroll 1
        for (int k = 0; k < NVAR; ++k) F[k] = 0.0f;
        F[momentum_x] = static_cast<float>(pressure * fnx);
        F[momentum_y] = static_cast<float>(pressure * fny);
        if (wy_mesh != 0.0f) F[total_energy] = static_cast<float>(pressure * w_n);
    }
}

} // namespace curvilinear_detail

// Launch over a 2D cell grid with distinct SoA buffers. Only the selected dt pointer is read.
// 按面长累加四面通量，除以单元面积后执行相应的 RK2 阶段。
template <int STAGE>
__global__ void convective_rk2_curvilinear_kernel(
    int nx, int ny, bool is_neq, bool use_lts, const double* d_dt_global, const double* d_dt_cell,
    const double* d_area, const double* d_Sxi, const double* d_Syi, const double* d_Sxj,
    const double* d_Syj, const double* d_U_in_dev, const MechParams* d_mp_ptr,
    double* U, double* U1, float wy_mesh = 0.0f, bool top_outflow = false) {
    static_assert(STAGE == 1 || STAGE == 2, "SSP-RK2 stage must be 1 or 2");
    const auto ii = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto jj = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (ii >= static_cast<std::size_t>(nx) || jj >= static_cast<std::size_t>(ny)) return;
    const int i = static_cast<int>(ii), j = static_cast<int>(jj);
    const auto n = static_cast<std::size_t>(nx) * ny;
    const auto cell = jj * nx + ii;
    const double* src = STAGE == 1 ? U : U1;
    double divergence[NVAR]{};

    #pragma unroll 1
    for (int face = 0; face < 4; ++face) {
        const bool j_face = face >= 2;
        const int upper = face & 1;
        const int fi = i + (j_face ? 0 : upper), fj = j + (j_face ? upper : 0);
        const auto f = static_cast<std::size_t>(fj) * (j_face ? nx : nx + 1) + fi;
        const double sx = j_face ? d_Sxj[f] : d_Sxi[f];
        const double sy = j_face ? d_Syj[f] : d_Syi[f];
        const double length = hypot(sx, sy);
        float F[NVAR];
        curvilinear_detail::face_flux(fi, fj, j_face, nx, ny, n, src, d_U_in_dev, *d_mp_ptr,
                                       is_neq, sx / length, sy / length, d_Sxj, d_Syj, F, wy_mesh, top_outflow);
        const double signed_length = upper ? length : -length;
        #pragma unroll 1
        for (int k = 0; k < NVAR; ++k) divergence[k] += signed_length * F[k];
    }

    const double dt_area = (use_lts ? d_dt_cell[cell] : *d_dt_global) / d_area[cell];
    #pragma unroll 1
    for (int k = 0; k < NVAR; ++k) {
        const auto offset = static_cast<std::size_t>(k) * n + cell;
        const double next = src[offset] - dt_area * divergence[k];
        if constexpr (STAGE == 1) U1[offset] = next;
        else U[offset] = 0.5 * (U[offset] + next);
    }
}

namespace curvilinear_detail {

// 用相对两面的平均面矢量建立逻辑梯度到物理梯度的变换。
struct ViscousGrid {
    int nx, ny;
    const double *area, *hmin, *ywall, *Sxi, *Syi, *Sxj, *Syj;

    // Opposite face averages are the cofactors of the cell-center mapping.
    __device__ Point metric(std::size_t id, bool j_face) const {
        const auto f = j_face ? id : id + id / nx;
        const auto next = f + (j_face ? nx : 1);
        const double* sx = j_face ? Sxj : Sxi;
        const double* sy = j_face ? Syj : Syi;
        return {0.5 * (sx[f] + sx[next]), 0.5 * (sy[f] + sy[next])};
    }
};

// 由邻居差分和几何系数恢复物理空间的梯度及输运参数。
__device__ inline turb_detail::Cell viscous_cell(
    int i, int j, const ViscousGrid& g, const GpuTurbConfig& cfg, bool is_neq,
    const MechParams& mp, const double* Tv, const double* mut_ext, const double* U) {
    using turb_detail::flow_at;
    const std::size_t n = std::size_t(g.nx) * g.ny, id = std::size_t(j) * g.nx + i;
    turb_detail::Cell c;
    c.flow = flow_at(U, n, id);
    const auto l = i > 0 ? flow_at(U, n, id - 1) : c.flow;
    const auto r = i + 1 < g.nx ? flow_at(U, n, id + 1) : c.flow;
    auto b = j > 0 ? flow_at(U, n, id - g.nx) : c.flow;
    const auto t = j + 1 < g.ny ? flow_at(U, n, id + g.nx) : c.flow;
    const bool wall = j == 0 && cfg.noslip_at(i);
    if (wall) { b.u = -b.u; b.v = -b.v; }

    // Transform centered logical derivatives (one-sided on open boundaries).
    const Point si = g.metric(id, false), sj = g.metric(id, true);
    const double inv_area = 1.0 / g.area[id];
    const double di = (i > 0 && i + 1 < g.nx ? 0.5 : 1.0) * inv_area;
    const double dj = ((j > 0 || wall) && j + 1 < g.ny ? 0.5 : 1.0) * inv_area;
    auto grad = [&](double ri, double tj) {
        return Point{si.x * (di * ri) + sj.x * (dj * tj),
                     si.y * (di * ri) + sj.y * (dj * tj)};
    };
    const Point gu = grad(r.u - l.u, t.u - b.u), gv = grad(r.v - l.v, t.v - b.v);
    c.dudx = gu.x; c.dudy = gu.y;
    c.dvdx = gv.x; c.dvdy = gv.y;

    // Stream fast_cell_Y_T's sums from SoA, including R and cv for transport.
    const double inv_rho = 1.0 / fmax(c.flow.rho, 1e-30);
    double cv = 0.0, R = 0.0, hf = 0.0, ev = is_neq ? U[IDX_RHOEV*n + id] * inv_rho : 0.0;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const double Y = fmax(U[s*n + id], 0.0) * inv_rho;
        const SpeciesData& sp = mp.sp[s];
        cv += Y * sp.cv_tr;
        R += Y * sp.R;
        hf += Y * sp.hf0;
        if (!is_neq && Y > 0.0 && sp.n_modes > 0) ev += Y * species_ev(sp, Tv[id]);
    }
    cv = fmax(cv, 1e-12);
    const double e = U[IDX_RHOE*n + id] * inv_rho - 0.5 * (c.flow.u*c.flow.u + c.flow.v*c.flow.v);
    c.T = fmin(12000.0, fmax(150.0, (e - hf - ev) / cv));
    c.rho_cv = c.flow.rho * cv;
    if (mut_ext) {
        c.mu_t = mut_ext[id];
    } else {
        const Point gr = grad(r.rho - l.rho, t.rho - b.rho);
        const double a = sqrt((1.0 + R / cv) * R * c.T);
        c.mu_t = compute_cell_mu_t(c.flow.rho, c.T, a, gu.x, gu.y, gv.x, gv.y,
                                   gr.x, gr.y, g.hmin[id], g.ywall[id], cfg);
    }
    const double lam = sutherland_mu(c.T);
    c.mu = lam + c.mu_t;
    c.kappa = (cv + R) * (lam / 0.72 + c.mu_t / fmax(cfg.Pr_t, 1e-12));
    c.rho_D = c.mu_t / fmax(cfg.Sc_t, 1e-12);
    return c;
}

} // namespace curvilinear_detail

// Distinct SoA buffers. Outside faces are zero-flux except for stationary no-slip traction.
// 在局部法向和切向上算黏性通量，再投回全局动量分量。
__global__ void turbulent_viscous_curvilinear_kernel(
    int nx, int ny, bool is_neq, GpuTurbConfig tcfg, bool use_lts,
    const double* d_dt, const double* d_dt_cell, const double* d_area, const double* d_hmin,
    const double* d_ywall, const double* d_Sxi, const double* d_Syi, const double* d_Sxj,
    const double* d_Syj, const MechParams* d_mp_ptr, const double* d_Tv,
    const double* d_mut_ext_opt, const double* U_in, double* U_out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    const std::size_t n = std::size_t(nx) * ny, idx = std::size_t(j) * nx + i;
    const curvilinear_detail::ViscousGrid g{nx, ny, d_area, d_hmin, d_ywall, d_Sxi, d_Syi, d_Sxj, d_Syj};
    const auto c = viscous_cell(i, j, g, tcfg, is_neq, *d_mp_ptr, d_Tv, d_mut_ext_opt, U_in);
    const double rho = c.flow.rho, u = c.flow.u, v = c.flow.v;
    const double inv_rho = 1.0 / fmax(rho, 1e-30);
    const double area = d_area[idx], dt = fmax(0.0, use_lts ? d_dt_cell[idx] : *d_dt);
    double dmx = 0.0, dmy = 0.0, dE = 0.0, dev = 0.0, ds[NS]{};

    #pragma unroll 1
    for (int face = 0; face < 4; ++face) {
        const bool jf = face >= 2;
        const int upper = face & 1, sign = upper ? 1 : -1;
        const int ni = i + (jf ? 0 : sign), nj = j + (jf ? sign : 0);
        if (ni < 0 || ni >= nx || nj >= ny || (nj < 0 && !tcfg.noslip_at(i))) continue;
        const auto f = jf ? idx + upper * nx : idx + j + upper;
        const double sx = jf ? d_Sxj[f] : d_Sxi[f], sy = jf ? d_Syj[f] : d_Syi[f];
        const double length = hypot(sx, sy);
        const double ax = sign * sx / length, ay = sign * sy / length;
        if (nj < 0) {
            // 绝热无滑移壁保留法向和切向应力，热通量取零。
            // Adiabatic wall. Normal and tangential traction have factors 4/3 and 1.
            const double q = turb_detail::limited_q(dt * length / fmax(d_ywall[idx], 1e-30),
                area * rho, area * c.rho_cv, c.mu, c.kappa, c.rho_D) / area;
            const double un = (u * ax + v * ay) / 3.0;
            dmx -= q * c.mu * (u + un * ax);
            dmy -= q * c.mu * (v + un * ay);
            continue;
        }
        const auto id = std::size_t(nj) * nx + ni;
        const auto b = viscous_cell(ni, nj, g, tcfg, is_neq, *d_mp_ptr, d_Tv, d_mut_ext_opt, U_in);
        // Rotate the transverse cofactors to estimate the center-to-center vector.
        // Resolve it along the outward normal and tangent, also for clockwise grids.
        const auto mc = g.metric(idx, !jf), mb = g.metric(id, !jf);
        const double dx = 0.5 * (mc.y + mb.y), dy = -0.5 * (mc.x + mb.x);
        const double dn = ax * dx + ay * dy;
        const double h = fmax(fabs(dn), 1e-30);
        const double skew = copysign(1.0, dn) * (ax * dy - ay * dx);
        // Limit the integrated dt*length/h identically on both sides before
        // dividing by the receiving area. Each face diffusion number is <= 0.20.
        const double dt_face = use_lts ? fmin(dt, fmax(0.0, d_dt_cell[id])) : dt;
        const double q = turb_detail::limited_q(dt_face * length / h,
            fmin(area * rho, d_area[id] * b.flow.rho), fmin(area * c.rho_cv, d_area[id] * b.rho_cv),
            fmax(c.mu, b.mu), fmax(c.kappa, b.kappa), fmax(c.rho_D, b.rho_D)) / area;

        // Stokes stress in the face basis. Subtract the tangential contribution
        // to the velocity jump on skew cells before forming normal derivatives.
        const double dut = 0.5 * (ax * (c.dudy + b.dudy) - ay * (c.dudx + b.dudx));
        const double dvt = 0.5 * (ax * (c.dvdy + b.dvdy) - ay * (c.dvdx + b.dvdx));
        const double du = b.flow.u - u - skew * dut, dv = b.flow.v - v - skew * dvt;
        const double tn = (4.0 * (ax * du + ay * dv) - 2.0 * h * (ax * dvt - ay * dut)) / 3.0;
        const double tt = ax * dv - ay * du + h * (ax * dut + ay * dvt);
        const double qmu = q * 0.5 * (c.mu + b.mu);
        const double tx = qmu * (ax * tn - ay * tt), ty = qmu * (ay * tn + ax * tt);
        dmx += tx;
        dmy += ty;
        dE += 0.5 * ((u + b.flow.u) * tx + (v + b.flow.v) * ty
                    + q * (c.kappa + b.kappa) * (b.T - c.T));

        const double Tf = 0.5 * (c.T + b.T), qD = q * 0.5 * (c.rho_D + b.rho_D);
        if (qD == 0.0) continue;
        const double inv_nb = 1.0 / fmax(b.flow.rho, 1e-30);
        // In NEQ the specific vibrational energy flux enters total energy separately.
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            const SpeciesData& sp = d_mp_ptr->sp[s];
            const double flux = qD * (U_in[s*n + id] * inv_nb - U_in[s*n + idx] * inv_rho);
            ds[s] += flux;
            double hs = sp.hf0 + (sp.cv_tr + sp.R) * Tf;
            if (!is_neq && flux != 0.0 && sp.n_modes > 0) hs += species_ev(sp, Tf);
            dE += hs * flux;
        }
        if (is_neq) {
            dev += qD * (U_in[IDX_RHOEV*n + id] * inv_nb - U_in[IDX_RHOEV*n + idx] * inv_rho);
        }
    }
    double sum = 0.0;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        ds[s] = fmax(0.0, U_in[s*n + idx] + ds[s]);
        sum += ds[s];
    }
    const double scale = sum > 0.0 ? rho / sum : 1.0;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) U_out[s*n + idx] = ds[s] * scale;
    U_out[IDX_RHOU*n + idx] = U_in[IDX_RHOU*n + idx] + dmx;
    U_out[IDX_RHOV*n + idx] = U_in[IDX_RHOV*n + idx] + dmy;
    U_out[IDX_RHOE*n + idx] = U_in[IDX_RHOE*n + idx] + dE + dev;
    U_out[IDX_RHOEV*n + idx] = is_neq ? fmax(0.0, U_in[IDX_RHOEV*n + idx] + dev) : U_in[IDX_RHOEV*n + idx];
}

#endif // __CUDACC__

} // namespace odw2d
