// 二维 CUDA 重叠网格，背景为笛卡尔网格，前景可旋转和局部加密。
// 由两套网格的间距、前景原点及转角构造坐标变换和单元标记。
// 标记 0 为洞区，1 为计算区，2 为接收插值的边缘区。
// 双向交换守恒量、Tv 和 SST 变量，插值时动量始终按全局方向存储。
// 前景在局部坐标中计算 HLLC 通量，用 RK2 完成对流子步。
#pragma once

#include <cuda_runtime.h>

#include "flux_hllc_fast.cuh"
#include "odw2d_common.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace odw2d {

// 前景原点取局部坐标的左下角，alpha_deg 用度表示。
struct OversetConfig {
    bool enabled = false;
    double x0 = 0.0010, y0 = 0.0002;
    double Lx_fg = 0.0025, Ly_fg = 0.0012;
    double dx_fg = 0.0;
    double alpha_deg = 0.0;
    int fringe_width = 2;
    double vx_fg = 0.0, vy_fg = 0.0; // World-frame translation velocity.
};

// Pass by value to 1D kernel launches sized for the destination grid.
// Both grids use the background SoA layout and world-frame momentum.
// 核函数按值接收几何参数，用正逆旋转在两套坐标之间定位单元中心。
struct OversetGeometry {
    int bg_nx = 0, bg_ny = 0, fg_nx = 0, fg_ny = 0;
    double bg_dx = 0.0, fg_dx = 0.0, x0 = 0.0, y0 = 0.0;
    double cos_a = 1.0, sin_a = 0.0;
    int fringe_width = 2;
    double vx_fg = 0.0, vy_fg = 0.0;

    ODW_HD std::size_t bg_size() const { return static_cast<std::size_t>(bg_nx) * bg_ny; }
    ODW_HD std::size_t fg_size() const { return static_cast<std::size_t>(fg_nx) * fg_ny; }

    ODW_HD void to_world(double xi, double eta, double& x, double& y) const {
        x = x0 + xi * cos_a - eta * sin_a;
        y = y0 + xi * sin_a + eta * cos_a;
    }

    ODW_HD void to_local(double x, double y, double& xi, double& eta) const {
        const double dx = x - x0, dy = y - y0;
        xi = dx * cos_a + dy * sin_a;
        eta = -dx * sin_a + dy * cos_a;
    }

    ODW_HD void fg_center(int i, int j, double& x, double& y) const {
        to_world((i + 0.5) * fg_dx, (j + 0.5) * fg_dx, x, y);
    }
};

// 管理前景两层流场、温度、峰值压力和两套网格的标记数组。
struct OversetDevice : OversetGeometry {
    int* d_bg_iblank = nullptr;
    int* d_fg_iblank = nullptr;
    double* d_U_fg = nullptr;
    double* d_U1_fg = nullptr;
    double* d_Tv_fg = nullptr;
    double* d_pmax_fg = nullptr;

    OversetDevice() = default;
    OversetDevice(const OversetDevice&) = delete;
    OversetDevice& operator=(const OversetDevice&) = delete;
    ~OversetDevice() { free_dev(); }

    OversetGeometry geometry() const { return *this; }

    // Fill old background holes before reclassification if they will be uncovered.
    // The caller supplies the pose and exchanges fringe data at each RK stage.
    void translate(double dt) {
        x0 += vx_fg * dt;
        y0 += vy_fg * dt;
    }

    // The caller uses cfg.enabled to decide whether to allocate. After success,
    // classify the masks and initialize U/Tv from the background before stepping.
    // 按目标间距取整得到前景单元数，再按实际尺寸分配显存。
    cudaError_t allocate(int nx, int ny, double dx, const OversetConfig& cfg, bool plan_only = false) {
        const double fg_spacing = cfg.dx_fg <= 0.0 ? 0.5 * dx : cfg.dx_fg;
        if (nx <= 0 || ny <= 0 || !std::isfinite(dx) || dx <= 0.0 ||
            !std::isfinite(cfg.dx_fg) || !std::isfinite(fg_spacing) || fg_spacing <= 0.0 ||
            !std::isfinite(cfg.x0) || !std::isfinite(cfg.y0) ||
            !std::isfinite(cfg.alpha_deg) || !std::isfinite(cfg.vx_fg) ||
            !std::isfinite(cfg.vy_fg) || cfg.fringe_width < 0) {
            return cudaErrorInvalidValue;
        }
        // As in the background grid, round the requested lengths to whole cells.
        const double cells_x = std::round(cfg.Lx_fg / fg_spacing);
        const double cells_y = std::round(cfg.Ly_fg / fg_spacing);
        constexpr int max_dim = std::numeric_limits<int>::max() - 1;
        if (!(cells_x >= 1.0 && cells_x <= max_dim && cells_y >= 1.0 && cells_y <= max_dim)) {
            return cudaErrorInvalidValue;
        }

        OversetGeometry grid{};
        grid.bg_nx = nx;
        grid.bg_ny = ny;
        grid.fg_nx = static_cast<int>(cells_x);
        grid.fg_ny = static_cast<int>(cells_y);
        grid.bg_dx = dx;
        grid.fg_dx = fg_spacing;
        grid.x0 = cfg.x0;
        grid.y0 = cfg.y0;
        const double angle = std::remainder(cfg.alpha_deg, 360.0) * (3.14159265358979323846 / 180.0);
        grid.cos_a = std::cos(angle);
        grid.sin_a = std::sin(angle);
        grid.fringe_width = cfg.fringe_width;
        grid.vx_fg = cfg.vx_fg;
        grid.vy_fg = cfg.vy_fg;

        const std::size_t n = grid.fg_size();
        if (n > std::numeric_limits<std::size_t>::max() / (NVAR * sizeof(double)) ||
            grid.bg_size() > std::numeric_limits<std::size_t>::max() / sizeof(int)) {
            return cudaErrorInvalidValue;
        }
        if (plan_only) { static_cast<OversetGeometry&>(*this) = grid; return cudaSuccess; }
        cudaError_t status = free_dev();
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&d_bg_iblank, grid.bg_size() * sizeof(int));
        if (status == cudaSuccess) status = cudaMalloc(&d_fg_iblank, n * sizeof(int));
        if (status == cudaSuccess) status = cudaMalloc(&d_U_fg, n * NVAR * sizeof(double));
        if (status == cudaSuccess) status = cudaMalloc(&d_U1_fg, n * NVAR * sizeof(double));
        if (status == cudaSuccess) status = cudaMalloc(&d_Tv_fg, n * sizeof(double));
        if (status == cudaSuccess) status = cudaMalloc(&d_pmax_fg, n * sizeof(double));
        if (status == cudaSuccess) status = cudaMemset(d_pmax_fg, 0, n * sizeof(double));
        if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
        if (status != cudaSuccess) {
            free_dev();
            return status;
        }
        static_cast<OversetGeometry&>(*this) = grid;
        return cudaSuccess;
    }

    cudaError_t free_dev() {
        cudaError_t status = cudaSuccess;
        auto release = [&status](auto*& ptr) {
            if (!ptr) return;
            const cudaError_t error = cudaFree(ptr);
            if (status == cudaSuccess) status = error;
            ptr = nullptr;
        };
        release(d_bg_iblank);
        release(d_fg_iblank);
        release(d_U_fg);
        release(d_U1_fg);
        release(d_Tv_fg);
        release(d_pmax_fg);
        static_cast<OversetGeometry&>(*this) = {};
        return status;
    }
};

namespace overset_detail {

constexpr int hole = 0, field = 1, fringe = 2;
constexpr int momentum_x = IDX_RHOU, momentum_y = IDX_RHOV, energy = IDX_RHOE, vib_energy = IDX_RHOEV;
constexpr double min_density = 1e-10;

__device__ __forceinline__ std::size_t thread_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

// Preserve the interpolated total density when clipping negative species.
// When it falls below the floor, preserve positive species ratios if available.
// 截断负组分后按比例恢复总密度，防止插值引入额外质量。
__device__ __forceinline__ void repair_state(double state[NVAR]) {
    double rho = 0.0, positive = 0.0;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        rho += state[s];
        state[s] = fmax(state[s], 0.0);
        positive += state[s];
    }
    const double target = fmax(rho, min_density);
    if (positive == 0.0) {
        state[NS - 1] = target;
    } else if (positive != target) {
        #pragma unroll 1
        for (int s = 0; s < NS; ++s) state[s] = (state[s] / positive) * target;
    }
    state[vib_energy] = fmax(state[vib_energy], 0.0);
}

// 每个接收点对应四个供体单元和双线性权重。
struct Bilinear {
    std::size_t cell[4];
    double weight[4];
};

__device__ __forceinline__ Bilinear bilinear(
    double x, double y, double dx, int nx, int ny) {
    const double gx = fmin(fmax(x / dx - 0.5, 0.0), nx - 1.0);
    const double gy = fmin(fmax(y / dx - 0.5, 0.0), ny - 1.0);
    const int i = static_cast<int>(gx), j = static_cast<int>(gy);
    const int ir = min(i + 1, nx - 1), jt = min(j + 1, ny - 1);
    const double fx = gx - i, fy = gy - j;
    const std::size_t lower = static_cast<std::size_t>(j) * nx;
    const std::size_t upper = static_cast<std::size_t>(jt) * nx;
    return {{lower + i, lower + ir, upper + i, upper + ir},
            {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy}};
}

__device__ __forceinline__ double sample(const double* data, const Bilinear& stencil) {
    double value = 0.0;
    #pragma unroll 1
    for (int d = 0; d < 4; ++d) {
        if (stencil.weight[d] > 0.0) value += stencil.weight[d] * data[stencil.cell[d]];
    }
    return value;
}

__device__ __forceinline__ void interpolate(
    const Bilinear& stencil, std::size_t n_src, const double* U_src, const double* Tv_src,
    std::size_t n_dst, std::size_t dst, double* U_dst, double* Tv_dst) {
    double state[NVAR];
    #pragma unroll 1
    for (int k = 0; k < NVAR; ++k) state[k] = sample(U_src + k * n_src, stencil);
    repair_state(state);
    #pragma unroll 1
    for (int k = 0; k < NVAR; ++k) U_dst[k * n_dst + dst] = state[k];
    Tv_dst[dst] = sample(Tv_src, stencil);
}

} // namespace overset_detail

// Shared by the device masks and host-side point probe selection.
ODW_HD int overset_bg_kind(const OversetGeometry& grid, size_t idx) {
    using namespace overset_detail;
    const int i = idx % grid.bg_nx, j = idx / grid.bg_nx;
    double xi, eta;
    grid.to_local((i + 0.5) * grid.bg_dx, (j + 0.5) * grid.bg_dx, xi, eta);
    const double edge = fmin(fmin(xi, grid.fg_nx * grid.fg_dx - xi),
                             fmin(eta, grid.fg_ny * grid.fg_dx - eta));
    return edge > 3.0 * grid.fg_dx ? hole : (edge >= grid.fg_dx ? fringe : field);
}

// 前景外围由背景供值，贴近物理底壁的单元仍参与求解。
ODW_HD int overset_fg_kind(const OversetGeometry& grid, size_t idx) {
    using namespace overset_detail;
    const int i = idx % grid.fg_nx, j = idx / grid.fg_nx;
    const int width = grid.fringe_width;
    const bool outer = i < width || i >= grid.fg_nx - width ||
                       j < width || j >= grid.fg_ny - width;
    double x, y;
    grid.fg_center(i, j, x, y);
    const bool bottom_wall = j < width && y < grid.fg_dx;
    return outer && !bottom_wall ? fringe : field;
}

static __global__ void overset_classify_iblank_kernel(OversetGeometry grid, int* bg_iblank) {
    const size_t idx = overset_detail::thread_index();
    if (idx < grid.bg_size()) bg_iblank[idx] = overset_bg_kind(grid, idx);
}

static __global__ void overset_classify_fg_kernel(OversetGeometry grid, int* fg_iblank) {
    const size_t idx = overset_detail::thread_index();
    if (idx < grid.fg_size()) fg_iblank[idx] = overset_fg_kind(grid, idx);
}

// Initialize from the full background before it advances with holes. Subsequent
// exchanges renormalize donor weights around holes and keep the last receiver
// state when its stencil has no usable donors. A null mask uses the full grid.
// 首次可填满整个前景，后续只更新接收带，剔除洞区供体并重新归一化。
static __global__ void overset_interp_bg_to_fg_kernel(
    OversetGeometry grid, const int* bg_iblank, const int* fg_iblank,
    const double* U_bg, const double* Tv_bg, double* U_fg, double* Tv_fg,
    bool init_all, const double* k_bg, const double* w_bg, double* k_fg, double* w_fg) {
    using namespace overset_detail;
    const std::size_t idx = thread_index();
    if (idx >= grid.fg_size() || (!init_all && fg_iblank[idx] != fringe)) return;
    double x, y;
    grid.fg_center(idx % grid.fg_nx, idx / grid.fg_nx, x, y);
    Bilinear stencil = bilinear(x, y, grid.bg_dx, grid.bg_nx, grid.bg_ny);
    if (!init_all && bg_iblank) {
        double total = 0.0;
        #pragma unroll 1
        for (int d = 0; d < 4; ++d) {
            if (bg_iblank[stencil.cell[d]] == hole) stencil.weight[d] = 0.0;
            total += stencil.weight[d];
        }
        if (total == 0.0) return;
        #pragma unroll 1
        for (int d = 0; d < 4; ++d) stencil.weight[d] /= total;
    }
    interpolate(stencil, grid.bg_size(), U_bg, Tv_bg, grid.fg_size(), idx, U_fg, Tv_fg);
    if (k_fg) {
        k_fg[idx] = sample(k_bg, stencil);
        w_fg[idx] = sample(w_bg, stencil);
    }
}

// 通常只回填背景接收带，输出快照时还可填充洞区。
static __global__ void overset_interp_fg_to_bg_kernel(
    OversetGeometry grid, const int* bg_iblank,
    const double* U_fg, const double* Tv_fg, double* U_bg, double* Tv_bg,
    bool fill_holes, const double* k_fg, const double* w_fg, double* k_bg, double* w_bg) {
    using namespace overset_detail;
    const std::size_t idx = thread_index();
    if (idx >= grid.bg_size()) return;
    const int mark = bg_iblank[idx];
    if (mark != fringe && !(fill_holes && mark == hole)) return;
    const int i = idx % grid.bg_nx, j = idx / grid.bg_nx;
    double xi, eta;
    grid.to_local((i + 0.5) * grid.bg_dx, (j + 0.5) * grid.bg_dx, xi, eta);
    const Bilinear stencil = bilinear(xi, eta, grid.fg_dx, grid.fg_nx, grid.fg_ny);
    interpolate(stencil, grid.fg_size(), U_fg, Tv_fg, grid.bg_size(), idx, U_bg, Tv_bg);
    if (k_bg) {
        k_bg[idx] = sample(k_fg, stencil);
        w_bg[idx] = sample(w_fg, stencil);
    }
}

namespace overset_detail {

__device__ __forceinline__ float minmod(float dm, float dp) {
    return (dm > 0.0f && dp > 0.0f) || (dm < 0.0f && dp < 0.0f)
        ? copysignf(fminf(fabsf(dm), fabsf(dp)), dm) : 0.0f;
}

__device__ __forceinline__ void shift_to_face_frame(float state[NVAR], int normal, float speed) {
    float rho = 0.0f;
    #pragma unroll 1
    for (int s = 0; s < NS; ++s) rho += state[s];
    state[energy] += speed * (0.5f * speed * rho - state[normal]);
    state[normal] -= speed * rho;
}

// One out-of-line Riemann solve shared by both axes and RK stages.
// 先将动量转到前景坐标，再转到随面运动的参考系求解黎曼问题。
static __device__ __noinline__ void fg_face_flux(
    const MechParams& mp, OversetGeometry grid, const double* U, bool is_neq,
    int i, int j, bool along_x, bool upper, float flux[NVAR]) {
    const int extent = along_x ? grid.fg_nx : grid.fg_ny;
    const int right = (along_x ? i : j) + static_cast<int>(upper);
    const std::size_t stride = along_x ? 1 : grid.fg_nx;
    const std::size_t base = along_x ? static_cast<std::size_t>(j) * grid.fg_nx : i;
    const std::size_t lm = base + stride * max(0, right - 2);
    const std::size_t l = base + stride * max(0, right - 1);
    const std::size_t r = base + stride * min(right, extent - 1);
    const std::size_t rp = base + stride * min(right + 1, extent - 1);
    const std::size_t n = grid.fg_size();

    float left[NVAR], right_state[NVAR];
    #pragma unroll 1
    for (int k = 0; k < NVAR; ++k) {
        const double* plane = U + k * n;
        const float um = static_cast<float>(plane[lm]), u0 = static_cast<float>(plane[l]);
        const float u1 = static_cast<float>(plane[r]), up = static_cast<float>(plane[rp]);
        left[k] = u0 + 0.5f * minmod(u0 - um, u1 - u0);
        right_state[k] = u1 - 0.5f * minmod(u1 - u0, up - u1);
    }

    const float c = static_cast<float>(grid.cos_a), s = static_cast<float>(grid.sin_a);
    const float mx_l = left[momentum_x], mx_r = right_state[momentum_x];
    left[momentum_x] = c * mx_l + s * left[momentum_y];
    left[momentum_y] = -s * mx_l + c * left[momentum_y];
    right_state[momentum_x] = c * mx_r + s * right_state[momentum_y];
    right_state[momentum_y] = -s * mx_r + c * right_state[momentum_y];

    const int normal = along_x ? momentum_x : momentum_y;
    const float speed = static_cast<float>(along_x
        ? grid.cos_a * grid.vx_fg + grid.sin_a * grid.vy_fg
        : -grid.sin_a * grid.vx_fg + grid.cos_a * grid.vy_fg);
    if (speed != 0.0f) {
        shift_to_face_frame(left, normal, speed);
        shift_to_face_frame(right_state, normal, speed);
    }
    // 若前景下边缘贴近物理壁面，反射相对法向动量。
    if (!along_x && right == 0) {
        double x, y;
        grid.fg_center(i, 0, x, y);
        if (y < grid.fg_dx) left[momentum_y] = -right_state[momentum_y];
    }
    hllc_flux_2d_f32(mp, left, right_state, along_x ? 1.0f : 0.0f,
                    along_x ? 0.0f : 1.0f, is_neq, flux);

    // 依次恢复惯性系能量、法向动量和全局方向的动量通量。
    // Galilean transformation of the ALE flux back to inertial conserved variables.
    if (speed != 0.0f) {
        float mass_flux = 0.0f;
        #pragma unroll 1
        for (int sidx = 0; sidx < NS; ++sidx) mass_flux += flux[sidx];
        flux[energy] += speed * (flux[normal] + 0.5f * speed * mass_flux);
        flux[normal] += speed * mass_flux;
    }
}

static __device__ __noinline__ float fg_pressure(
    const MechParams& mp, const double state[NVAR], bool is_neq) {
    float U[NVAR];
    #pragma unroll 1
    for (int k = 0; k < NVAR; ++k) U[k] = static_cast<float>(state[k]);
    float rho, Y[NS], u, v, p, a;
    hllc_state_f32(mp, U, is_neq, rho, Y, u, v, p, a);
    return p;
}

} // namespace overset_detail

// Stage 1 reads U and writes U1, copying the donor fringe for the next stencil.
// Refresh U1's fringe before stage 2 when stage-specific donor data is available.
// Stage 2 updates U's field cells in place and leaves U's donor fringe untouched.
// Mech and dt point to device-accessible data.
// 预测步保留插值带供校正步重构，校正步只更新计算区。
template <int STAGE>
__global__ void overset_fg_step_rk2_kernel(
    OversetGeometry grid, const MechParams* mech, bool is_neq, const double* dt,
    const int* fg_iblank, double* U, double* U1, double* pmax = nullptr) {
    static_assert(STAGE == 1 || STAGE == 2, "Overset RK2 stage must be 1 or 2");
    using namespace overset_detail;
    const std::size_t idx = thread_index(), n = grid.fg_size();
    if (idx >= n) return;
    if (fg_iblank[idx] == fringe) {
        if constexpr (STAGE == 1) {
            #pragma unroll 1
            for (int k = 0; k < NVAR; ++k) U1[k * n + idx] = U[k * n + idx];
        }
        return;
    }
    const int i = idx % grid.fg_nx, j = idx / grid.fg_nx;
    const double* src = STAGE == 1 ? U : U1;
    double state[NVAR] = {};
    #pragma unroll 1
    for (int face = 0; face < 4; ++face) {
        const bool upper = (face & 1) != 0;
        float flux[NVAR];
        fg_face_flux(*mech, grid, src, is_neq, i, j, face < 2, upper, flux);
        const double sign = upper ? 1.0 : -1.0;
        #pragma unroll 1
        for (int k = 0; k < NVAR; ++k) state[k] += sign * flux[k];
    }
    const double mx = state[momentum_x], my = state[momentum_y];
    state[momentum_x] = grid.cos_a * mx - grid.sin_a * my;
    state[momentum_y] = grid.sin_a * mx + grid.cos_a * my;

    const double scale = *dt / grid.fg_dx;
    #pragma unroll 1
    for (int k = 0; k < NVAR; ++k) {
        const std::size_t off = k * n + idx;
        const double euler = src[off] - scale * state[k];
        if constexpr (STAGE == 1) state[k] = euler;
        else state[k] = 0.5 * (U[off] + euler);
    }
    repair_state(state);
    double* dst = STAGE == 1 ? U1 : U;
    #pragma unroll 1
    for (int k = 0; k < NVAR; ++k) dst[k * n + idx] = state[k];
    if constexpr (STAGE == 2) {
        if (pmax) pmax[idx] = fmax(pmax[idx], static_cast<double>(fg_pressure(*mech, state, is_neq)));
    }
}

// Apply to per-cell chemistry/V-T activity flags before compacting the active list.
// 压缩化学活动单元列表前排除洞区和接收带。
static __global__ void overset_mask_active_kernel(
    std::size_t n, const int* bg_iblank, int* active) {
    const std::size_t idx = overset_detail::thread_index();
    if (idx < n && bg_iblank[idx] == overset_detail::hole) active[idx] = 0;
}

} // namespace odw2d
