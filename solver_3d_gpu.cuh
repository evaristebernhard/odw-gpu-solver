// 三维 CUDA 时间推进，负责设备数据布局、步长选择和计算图调度。
// 输入为三维网格、初始状态、机理表及可选的重叠网格连接表。
// 每次回放尝试一个 RK2 输运步，随后推进振动弛豫与化学反应。
// 设备端判断本步是否有效，管理缩步重试和前景子步同步。
// 主机按批读取进度，在输出时刻取得最新流场和统计量。
#pragma once
#include "cuda_sources.cuh"
#include "cuda_run_resources.cuh"
#include "cuda_cfl_preview.cuh"
#include "cuda_initial.cuh"
#include "cuda_snapshot.cuh"
#include "diffusion_fick.cuh"
#include "cuda_volume.cuh"
// CUDA implementation included by solver_3d_unstruct.hpp after the shared state helpers.
namespace odw3d {
namespace gpu {
ODW_MECH_STORAGE MechParams mech{};
ODW_MECH_STORAGE WuVtTableMeta vt_meta;
inline void set_constants(const MechParams& mp, const WuVtTableMeta& vt) {
    checked(cudaMemcpyToSymbol(mech, &mp, sizeof(mp)));
    checked(cudaMemcpyToSymbol(vt_meta, &vt, sizeof(vt)));
}

// Store four flux components per vector, padding the final vector.
constexpr int FLUX_SIZE = ((NVAR3D + 2 + 3) / 4) * 4;
constexpr int GRAD_WIDTH = NQ % 3 == 0 ? 3 : 1;
enum { VibT = NQ, Sound, Cp, Energy, Fields };
// 面通量使用黏度和扩散系数，单元更新使用最后两项 SST 源项。
struct Coeff {
    float mu, mut, conduct, dk, dw, sk, sw;
};
// 几何数据按面或单元编号存放，normal 的第四个分量为面面积。
struct Geometry {
    const int* __restrict__ owner, * __restrict__ neighbour, * __restrict__ bc;
    const int* __restrict__ off, * __restrict__ idx, * __restrict__ sign;
    // Internal right = (centre-to-face offset, negative gradient weight).
    // No neighbour exists at a wall. Its otherwise unused right record
    // holds (1/dn, 0, 0, Tw) for an isothermal face, zeros for adiabatic.
    const float4* __restrict__ normal, * __restrict__ left, * __restrict__ right;
    const double* volume;
    const float2* lengths;
};
} // namespace gpu

// 一套网格对应一个 Step，base、stage 和 next 分别存步初、预测和候选状态。
struct Step {
    gpu::Geometry g;
    int n, nf, stride;
    const double* table;
    Primitive inlet;
    Flow base, stage, next;
    Flow history;
    double *old_tv, *old_peak;
    double* export_peak;
    reliability::volume_cuda::Record* summary;
    double *tv, *peak, *remaining, *min_dt;
    float *q, *taum;
    float4 *grad, *flux;
    gpu::Coeff* tr;
    int *hot, *stiff;
    const int* iblank;
    bool neq, sst, isothermal;
    const float4* fick;
    double lewis, schmidt_t;
    float cmix, kmin;
    FaceInlets faces;
    const InflowPoint* inlet_table;
    const double* inlet_fractions;
    PatchView patches;
    __device__ bool active(int i) const { return !iblank || __ldg(iblank + i) == Active; }
    __device__ float at(int v, int i) const { return __ldg(q + v * stride + i); }
    __device__ float4 slope(int v, int i) const { return __ldg(grad + v * stride + i); }
};

// Initialize uniform conserved and SST fields in one pass. Avoid four
// full host arrays, including when a grid has no user-defined regions.
__global__ void uniform_state(int n, Flow base, double* hints, double* peaks, State inlet, Pair kw,
                              double tv, double pressure) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    base.u[i] = inlet;
    base.kw[i] = kw;
    hints[i] = tv;
    peaks[i] = pressure;
}

struct Initial3D {
    Flow base;
    double *hints, *peaks;
    Pair kw;
    double inlet_rho;

    __device__ void operator()(size_t i, const InitialState& q) const {
        auto& u = base.u[i].u;
        for (int k = 0; k < IDX_RHOE; ++k) u[k] = q.u[k];
        u[IDX3_RHOW] = q.rhow;
        u[IDX3_RHOE] = q.u[IDX_RHOE];
        u[IDX3_RHOEV] = q.u[IDX_RHOEV];
        const double ratio = q.rho/inlet_rho;
        base.kw[i] = {kw.k*ratio, kw.w*ratio};
        hints[i] = q.tv;
        peaks[i] = q.p;
    }
};

// 原始变量按分量排列，单元方向的跨度补齐到 32 的倍数。
inline void initialize_grid(Storage& mem, Step& d, const Mesh3D& m, const SimConfig& s,
                            const State& inlet, Pair kw, double tv,
                            const vector<double>& wall_temperature = {},
                            const vector<int>& mask = {}) {
    int n = d.n = m.ncells, nf = d.nf = m.nfaces;
    d.stride = (n + 31) & ~31;
    d.isothermal = !wall_temperature.empty();
    if (s.use_diffusion && NS > 1) {
        // Cache the tangential centre displacement and area / normal
        // distance. Rigid grid translation preserves both quantities.
        vector<float4> geometry(mem.plan ? 0 : nf);
        for (int f = 0; f < nf; ++f) {
            int i = m.owner[f], j = m.neighbour[f];
            if (j < 0) continue;
            Vec delta{m.xc[j]-m.xc[i], m.yc[j]-m.yc[i], m.span.dz(f, m.zc[i], m.zc[j])};
            Vec normal = Vec{m.Sfx[f], m.Sfy[f], m.Sfz[f]} * (1./m.Sf[f]);
            double dn = dot(delta, normal);
            Vec skew = delta - normal*dn;
            if (!(dn > 0 && float(m.Sf[f]/dn) > 0 && std::isfinite(float(m.Sf[f]/dn)) &&
                  std::isfinite(float(norm(skew)))))
                throw std::invalid_argument("invalid 3D Fick centre spacing at face " + std::to_string(f));
            if (!mem.plan)
                geometry[f] = {float(skew.x), float(skew.y), float(skew.z), float(m.Sf[f]/dn)};
        }
        d.fick = mem.plan ? mem.allocate<float4>(nf) : mem.copy(geometry);
    }
    vector<float4> right(mem.plan ? 0 : nf);
    if (d.isothermal) {
        vector<double> area(m.patch_names.size());
        for (int f = 0; f < nf; ++f) {
            if (m.bc_type[f] != NoSlip) continue;
            const int patch = m.patch[f], cell = m.owner[f];
            const double tw = wall_temperature[patch];
            if (!tw) continue;
            if (!mask.empty() && mask[cell] != Active)
                throw std::invalid_argument("overset receptor touches isothermal wall " + m.patch_names[patch]);
            Vec dx{m.xf[f]-m.xc[cell], m.yf[f]-m.yc[cell], m.zf[f]-m.zc[cell]};
            double dn = dot(dx, m.normal(f));
            if (!(dn > 0. && std::isnormal(float(1./dn)) && std::isnormal(float(m.Sf[f]))))
                throw std::invalid_argument("invalid thermal wall geometry at face " + std::to_string(f));
            if (!mem.plan) right[f] = {float(1./dn), 0.f, 0.f, float(tw)};
            area[patch] += m.Sf[f];
        }
        for (size_t p = 0; p < area.size(); ++p) {
            if (!wall_temperature[p]) continue;
            if (!(area[p] > 0.))
                throw std::invalid_argument("empty isothermal wall " + m.patch_names[p]);
            std::cout << "isothermal_wall=" << m.patch_names[p] << " wall_T_K=" << wall_temperature[p]
                      << " area_m2=" << area[p] << std::endl;
        }
    }
    if (mem.plan) {
        mem.allocate<float4>(size_t(3) * nf);
        mem.allocate<float2>(n);
    } else {
        vector<float4> normal(nf), left(nf);
        vector<float2> lengths(n);
        for (int i = 0; i < n; ++i)
            lengths[i] = {float(m.y_wall[i]), float(m.h_min[i])};
        // 先以双精度求面心与形心的偏移，刚体平移时这些偏移可复用。
        // Rigid ALE translation leaves all offsets invariant. Subtract in FP64 before
        // narrowing, especially for imported meshes far from the coordinate origin.
        for (int i = 0; i < nf; ++i) {
            Vec a = Vec{m.Sfx[i], m.Sfy[i], m.Sfz[i]} * (1. / m.Sf[i]);
            normal[i] = {float(a.x), float(a.y), float(a.z), float(m.Sf[i])};
            auto offset = [&](int c) -> Vec {
                return {m.xf[i] - m.xc[c], m.yf[i] - m.yc[c], m.zf[i] - m.zc[c]};
            };
            int l = m.owner[i], r = m.neighbour[i];
            Vec x = offset(l), y = r >= 0 ? offset(r) : Vec{};
            if (i >= m.span.first) {
                x.z = m.span.high - m.zc[l];
                y.z = m.span.low - m.zc[r];
            }
            double dl = fabs(dot(x, a)), dr = fabs(dot(y, a)), den = fmax(dl + dr, 1.e-30);
            double wl =
                r >= 0 ? dl / den : ((m.bc_type[i] == Inflow || m.bc_type[i] == PressureOutlet) ? 1. : 0.5);
            double wr = r >= 0 ? dr / den : 0.;
            left[i] = {float(x.x), float(x.y), float(x.z), float(wl * m.Sf[i] / m.V[l])};
            if (r >= 0)
                right[i] = {float(y.x), float(y.y), float(y.z), float(-wr * m.Sf[i] / m.V[r])};
        }
        d.g.normal = mem.copy(normal);
        d.g.left = mem.copy(left);
        d.g.right = mem.copy(right);
        d.g.lengths = mem.copy(lengths);
    }
    d.g.owner = mem.copy(m.owner);
    d.g.neighbour = mem.copy(m.neighbour);
    d.g.bc = mem.copy(m.bc_type);
    d.g.off = mem.copy(m.cell_face_off);
    d.g.idx = mem.copy(m.cell_face_idx);
    d.g.sign = mem.copy(m.cell_face_sign);
    d.g.volume = mem.copy(m.V);
    if (s.run.conservation || !s.run.load.empty() || !s.run.save.empty())
        d.summary = mem.allocate<reliability::volume_cuda::Record>(reliability::volume_cuda::blocks(n));
    if (!s.run.save.empty()) {
        d.history = {mem.allocate<State>(n), d.sst ? mem.allocate<Pair>(n) : nullptr};
        d.old_tv = mem.allocate<double>(n);
        d.old_peak = mem.allocate<double>(n);
        d.export_peak = mem.allocate<double>(n);
    }
    d.base = {mem.allocate<State>(n), mem.allocate<Pair>(n)};
    d.stage = {mem.allocate<State>(n), mem.allocate<Pair>(n)};
    d.next = {mem.allocate<State>(n), mem.allocate<Pair>(n)};
    d.tv = mem.allocate<double>(n);
    d.peak = mem.allocate<double>(n);
    if (!mem.plan) {
        // With regions, even uncovered cells used the prescribed initial
        // hint. The inlet decode may have rounded that hint in EQ mode.
        const double hint = s.initial_boxes.empty() ? tv : s.initial_tv();
        uniform_state<<<(size_t(n)+127)/128, 128>>>(n, d.base, d.tv, d.peak, inlet, kw, hint, s.p1);
        checked(cudaGetLastError());
    }
    d.q = mem.allocate<float>(size_t(d.stride) * gpu::Fields);
    d.grad = mem.allocate<float4>(size_t(d.stride) * NQ);
    d.tr = mem.allocate<gpu::Coeff>(n);
    d.flux = mem.allocate<float4>(size_t(nf) * (gpu::FLUX_SIZE / 4));
    if (s.reactions()) {
        if (d.sst && d.cmix > 0) d.taum = mem.allocate<float>(n);
        d.remaining = mem.allocate<double>(n);
        d.stiff = mem.allocate<int>(n);
        if (compact_cuda_sources(s.is_neq)) d.hot = mem.allocate<int>(n);
    }
    d.min_dt = mem.allocate<double>((n + 127) / 128);
}

namespace gpu {
// 主机只需读取进度、重试次数和错误标记即可判断是否继续回放。
struct Progress {
    double time, stop, previous;
    int steps, retries, error, stop_step;
    long long substeps;
    bool done;
    int limit_grid;
    reliability::ChemCounts counts;
};
// 在设备端跟踪当前网格、阶段时刻和重试状态，重试时切换到一阶重构。
struct Control {
    Progress p;
    Step grid[2];
    double cfl, dt_max, vy, amplitude, frequency, dt, end, target;
    float speed[2];
    int attempt, bad_rk, bad_chem, hot, stiff;
    reliability::ChemBudget budget;
    bool second, overset, fg;
    __device__ const Step& current() const { return grid[fg]; }
    __device__ bool limited() const { return second && !attempt; }
    __device__ float motion(double t) const {
        return float(amplitude ? vy + amplitude * sin(frequency * t) : vy);
    }
};
} // namespace gpu
} // namespace odw3d
#include "flux_3d_gpu.cuh"
#include "fick_3d_gpu.cuh"

namespace odw3d::gpu {
// Preserve the beginning of the last background step across graph batches,
// including foreground fields before the first overset exchange.
__global__ void remember(Control* c) {
    if (c->p.done || c->fg || c->attempt) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!i) c->p.previous = c->p.time;
    for (int j = 0; j <= int(c->overset); ++j) {
        const Step& d = c->grid[j];
        if (i >= d.n) continue;
        d.history.u[i] = d.base.u[i];
        if (d.sst) d.history.kw[i] = d.base.kw[i];
        d.old_tv[i] = d.tv[i];
        d.old_peak[i] = d.peak[i];
    }
}

// 非定常来流分别按步初和预测步末时刻更新物理入口面。
__global__ void update_inlets(Control* c, bool stage, InflowProfile profile, InflowValues base,
                              double Ly, double theta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto& d = c->current();
    if (c->p.done || i >= d.faces.count) return;
    double t = stage ? c->end : c->p.time;
    d.faces.values[i] = profile_inflow(mech, profile, d.faces.y[i], t, Ly, base, d.neq, theta);
}

// Each block owns one range. Only mass-flow patches need a pressure reduction.
__global__ void update_patches(Control* c, bool stage) {
    const Step& d = c->current();
    if (c->p.done || blockIdx.x >= d.patches.count) return;
    const auto& r = d.patches.ranges[blockIdx.x];
    int lane = threadIdx.x;
    double mean_p = 0.;
    if (r.bc.mdot > 0) {
        __shared__ double sum[block];
        for (int j = r.begin + lane; j < r.end; j += block) {
            const auto& f = d.patches.faces[j];
            mean_p += d.at(P, f.cell) * f.area / r.area;
        }
        sum[lane] = mean_p;
        __syncthreads();
        for (int stride = block / 2; stride; stride /= 2) {
            if (lane < stride) sum[lane] += sum[lane + stride];
            __syncthreads();
        }
        mean_p = sum[0];
    }
    for (int j = r.begin + lane; j < r.end; j += block) {
        const auto& f = d.patches.faces[j];
        Primitive a;
        for (int k = 0; k < NQ; ++k) a.q[k] = d.at(k, f.cell);
        d.faces.values[d.faces.count + j] = patch_state(
            mech, d.neq, a, d.inlet, r, f, {0., c->speed[stage], 0.}, mean_p);
    }
}

// One reduction over block minima, with the step clipped to the snapshot
// time (background) or the accepted background step end (foreground).
// 归约全局步长，背景不越过输出时刻，前景不越过当前背景步末。
__global__ void select_dt_kernel(Control* c) {
    if (c->p.done)
        return;
    const Step& d = c->current();
    double dt = 1.e300;
    for (int j = threadIdx.x; j < (d.n + block - 1) / block; j += block)
        dt = fmin(dt, d.min_dt[j]);
    dt = block_min(dt);
    if (threadIdx.x)
        return;
    double stop = c->fg ? c->target : c->p.stop;
    double t = c->p.time;
    c->dt = c->attempt ? c->dt * 0.5 : fmin(c->dt_max, fmin(c->cfl * dt, stop - t));
    c->end = c->dt >= stop - t ? stop : t + c->dt;
    c->speed[1] = c->motion(c->end);
    c->hot = c->stiff = 0;
    c->bad_rk = c->bad_chem = 0;
    if (!(c->end > t)) {
        c->p.done = true;
        c->p.error = INT_MIN;
    }
}

// 按单元汇总已乘面积的面通量，以双精度累加后执行 RK2 更新。
__global__ void gather_3d_kernel(Control* c, bool stage) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Step& d = c->current();
    if (c->p.done || i >= d.n)
        return;
    Flow dst = stage ? d.next : d.stage;
    // 接收单元不做本地推进，但必须为下一阶段的面重构保留值。
    if (!d.active(i)) {
        dst.u[i] = d.base.u[i];
        dst.kw[i] = d.base.kw[i];
        return;
    }
    double sum[FLUX_SIZE]{};
    const auto& g = d.g;
    for (int j = __ldg(g.off + i); j < __ldg(g.off + i + 1); ++j) {
        int f = __ldg(g.idx + j), sign = __ldg(g.sign + j);
#pragma unroll
        for (int k = 0; k < FLUX_SIZE; k += 4) {
            float4 a = __ldg(d.flux + (k / 4) * d.nf + f);
            sum[k] += sign * a.x;
            sum[k + 1] += sign * a.y;
            sum[k + 2] += sign * a.z;
            sum[k + 3] += sign * a.w;
        }
    }
    double dt = c->dt, scale = dt / __ldg(g.volume + i);
    Flow src = stage ? d.stage : d.base;
    State result;
#pragma unroll
    for (int j = 0; j < NVAR3D; ++j) {
        double u = src.u[i].u[j] - scale * sum[j];
        result.u[j] = stage ? 0.5 * (d.base.u[i].u[j] + u) : u;
    }
    Pair kw = src.kw[i];
    if (d.sst) {
        kw.k += dt * d.tr[i].sk - scale * sum[NVAR3D];
        kw.w += dt * d.tr[i].sw - scale * sum[NVAR3D + 1];
        if (stage) {
            kw.k = 0.5 * (d.base.kw[i].k + kw.k);
            kw.w = 0.5 * (d.base.kw[i].w + kw.w);
        }
    }
    if (!valid(result, mech, d.neq) || !isfinite(kw.k) || !isfinite(kw.w) || !(kw.k > 0 && kw.w > 0)) {
        mark_bad(&c->bad_rk, i);
        // Keep speculative corrector reads valid. Only finish_kernel can commit.
        dst.u[i] = d.base.u[i];
        dst.kw[i] = d.base.kw[i];
        return;
    }
    dst.u[i] = result;
    dst.kw[i] = kw;
    if (!stage || (!d.hot && !d.taum))
        return;

    if (d.hot && !needs_cuda_source<true>(mech, d.neq, result.u, 1)) return;
    if (d.taum) {
        double rho = 0;
        #pragma unroll
        for (int s = 0; s < NS; ++s) rho += result.u[s];
        d.taum[i] = mixing_time(kw.w / rho, d.cmix);
    }
    if (d.hot) d.hot[cuda_list_slot(&c->hot)] = i;
}

// A successful corrector is required before relaxing the selected grid.
// Only vibrational energy and the inversion hint may change here.
__global__ void vt_only_3d_kernel(Control* c) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    const Step& d = c->current();
    if (c->p.done || c->bad_rk || i >= d.n || !d.active(i)) return;
    State state = d.next.u[i];
    double u[NVAR], tv = d.tv[i];
    pack_chem(state.u, u);
    advance_vt_cell_v4(mech, vt_meta, d.table, u, c->dt, tv);
    state.u[IDX3_RHOEV] = d.next.u[i].u[IDX3_RHOEV] = u[IDX_RHOEV];
    d.tv[i] = tv;
    if (!valid(state, mech, true) || !isfinite(tv)) mark_bad(&c->bad_chem, i);
}

// 第一轮直接遍历有效单元或读取筛选清单，第二轮只补算刚性单元。
template <bool tier2, bool neq>
__global__ void __launch_bounds__(128, 4) chemistry_3d_kernel(Control* c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const Step& d = c->current();
    int count = tier2 ? c->stiff : (d.hot ? c->hot : d.n);
    if (c->p.done || c->bad_rk || i >= count) return;
    if (!tier2 && !d.hot && !d.active(i)) return;
    int cell = tier2 ? d.stiff[i] : (d.hot ? d.hot[i] : i);
    State state = d.next.u[cell];
    double u[NVAR], tv = d.tv[cell];
    pack_chem(state.u, u);
    float tau = d.taum ? d.taum[cell] : 0.f;
    double rem;
    const auto budget = c->budget;
    bool forced = false;
    if constexpr (!tier2) {
        if constexpr (neq)
            advance_vt_cell_v4(mech, vt_meta, d.table, u, c->dt, tv);
        rem = advance_chem_single_substep(mech, u, c->dt, neq,
                  {budget.limit == 1, budget.strict, &forced}, tv, tau, d.kmin);
        if (rem > 1.e-18) {
            int pos = cuda_list_slot(&c->stiff);
            d.stiff[pos] = cell;
            d.remaining[pos] = rem;
        }
    } else {
        rem = d.remaining[i];
        for (int sub = 1; sub < budget.limit && rem > 1.e-18; ++sub)
            rem = advance_chem_single_substep(mech, u, rem, neq,
                      {sub == budget.limit-1, budget.strict, &forced}, tv, tau, d.kmin);
    }
    if (!(rem >= 0.)) {
        if (atomicCAS(&c->bad_chem, 0, cell+1) == 0 && rem == chem_limit_error)
            c->p.limit_grid = c->fg ? 2 : 1;
        return;
    }
    if (forced) c->p.counts.record(c->p.steps+1, c->fg, cell);
#pragma unroll
    for (int s = 0; s < NS; ++s)
        state.u[s] = d.next.u[cell].u[s] = u[s];
    state.u[IDX3_RHOEV] = d.next.u[cell].u[IDX3_RHOEV] = u[IDX_RHOEV];
    d.tv[cell] = tv;
    if (!valid(state, mech, neq) || !isfinite(tv))
        mark_bad(&c->bad_chem, cell);
}

// Transfer only accepted states. While subcycling the foreground, the
// background remains frozen until the foreground reaches its target.
// 背景成功后填充前景边缘，前景追上背景时刻后才反向回填。
__global__ void exchange_kernel(Control* c, const Donors3D<4>* to_fg, int nfg, const Donors3D<8>* to_bg,
                                int nbg) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (c->p.done || c->bad_rk || c->bad_chem)
        return;
    const Step &a = c->current(), &b = c->grid[!c->fg];
    OversetFields src{a.next.u, a.next.kw, a.tv}, dst{b.base.u, b.base.kw, b.tv};
    if (!c->fg && i < nfg)
        interpolate3d(to_fg[i], src, dst, a.sst);
    if (c->fg && c->end >= c->target && i < nbg)
        interpolate3d(to_bg[i], src, dst, a.sst);
}
// RK 失败则保留步初状态重试，化学失败则记录错误并结束回放。
__global__ void finish_kernel(Control* c) {
    Progress& p = c->p;
    if (p.done)
        return;
    if (c->bad_rk) {
        if (++c->attempt > 8) {
            p.error = c->bad_rk;
            p.done = true;
        } else
            ++p.retries;
        return;
    }
    if (c->bad_chem) {
        p.error = -c->bad_chem;
        p.done = true;
        return;
    }
    c->attempt = 0;
    // 只有通过检查的候选解才能成为下一步的初值。
    Step& d = c->grid[c->fg];
    Flow tmp = d.base;
    d.base = d.next;
    d.next = tmp;
    if (c->overset && !c->fg) {
        c->target = c->end;
        c->fg = true;
        return;
    }
    p.time = c->end;
    c->speed[0] = c->speed[1];
    if (c->fg) {
        ++p.substeps;
        if (p.time < c->target)
            return;
        c->fg = false;
    }
    ++p.steps;
    p.done = p.time >= p.stop || p.steps >= p.stop_step;
}

inline void refresh_inlets(const SimConfig& s, const Step& a, Control* device,
                           bool stage, cudaStream_t stream) {
    auto profile = s.inflow.view();
    profile.points = a.inlet_table;
    profile.fractions = a.inlet_fractions;
    update_inlets<<<(a.faces.count + 127) / 128, 128, 0, stream>>>(
        device, stage, profile, base_inflow(s), s.Ly, s.theta_deg);
}

// Preview uses the same inlet, patch, gradient and transport kernels as the
// predictor. Only the stage scratch arrays are writable in this mode.
template<bool Update>
inline void prepare_stage(const SimConfig& s, const Step& a, Control* device,
                          int cells, bool stage, cudaStream_t stream) {
    if (a.neq)
        compute_primitives_3d_kernel<true, Update><<<cells, block, 0, stream>>>(device, stage);
    else
        compute_primitives_3d_kernel<false, Update><<<cells, block, 0, stream>>>(device, stage);
    if (a.patches.count)
        update_patches<<<a.patches.count, block, 0, stream>>>(device, stage);
    if (a.faces.values) {
        if (a.faces.count && (!Update || s.inflow.profile.unsteady()))
            refresh_inlets(s, a, device, stage, stream);
        gradients_3d_kernel<true><<<dim3(cells, NQ / GRAD_WIDTH), block, 0, stream>>>(device, stage);
    } else
        gradients_3d_kernel<false><<<dim3(cells, NQ / GRAD_WIDTH), block, 0, stream>>>(device, stage);
    properties_3d_kernel<<<cells, block, 0, stream>>>(device, stage || !Update);
}

struct CFL3D {
    const Control* ctl;
    __device__ bool active(int i) const { return ctl->current().active(i); }
    __device__ reliability::cfl_preview::Limit limit(int i) const {
        const Step& d = ctl->current();
        const double flow = flow_limit(d, i, d.tr[i], ctl->speed[0]);
        const double species = d.fick ? fick_limit(d, i) : 1.e300;
        return {ctl->cfl * fmin(flow, species), species < flow};
    }
};

inline void preview_cfl(std::string& records, const Options& o, const Step& d,
                        const Mesh3D& grid, int step, double time, bool fg) {
    const auto& s = o.sim;
    Control init{};
    init.grid[0] = d;
    init.p.time = time;
    init.cfl = s.cfl;
    init.second = o.order == 2;
    init.speed[0] = float(eval_mesh_vy(s, time));
    odw_cuda::DeviceArrays arrays;
    auto* device = arrays.allocate<Control>(1);
    checked(cudaMemcpy(device, &init, sizeof(init), cudaMemcpyHostToDevice));
    prepare_stage<false>(s, d, device, (d.n + block - 1) / block, false, nullptr);
    checked(cudaGetLastError());
    const double dy = mesh_displacement(s, time);
    reliability::cfl_preview::scan(records, fg ? "fg" : "bg", step, time, s.cfl, s.dt_max,
        1, fg ? 0 : 1, d.n, [&](int count, auto* scratch) {
            namespace preview = reliability::cfl_preview;
            preview::reduce<<<count, preview::threads>>>(CFL3D{device}, d.n, scratch);
        }, [&](int i) {
            return Vec{grid.xc[i], grid.yc[i]+dy, grid.zc[i]};
        });
}

// One graph launch attempts one step on the currently selected grid.
// Progress::done masks the tail of a batch at a snapshot or a step limit.
// 主机持有流和计算图，设备上的 Control 决定每次回放推进哪套网格。
struct Runner {
    Step &bg, &fg;
    Control* device;
    Progress last{};
    reliability::ChemBudget budget;
    int batch;
    odw_cuda::Execution execution;

    Runner(Storage& mem, const Options& o, Step& a, Step& b, const Donors3D<4>* to_fg,
           const Donors3D<8>* to_bg, int nfg, int nbg, double time, int step)
        : bg(a), fg(b) {
        const auto& s = o.sim;
        Control init{};
        budget = init.budget = s.run.chem_budget;
        init.grid[0] = a;
        init.grid[1] = b;
        init.cfl = s.cfl;
        init.dt_max = s.dt_max;
        init.vy = s.move_vy;
        init.amplitude = s.move_amp;
        init.frequency = 6.28318530717958647692 * s.move_freq;
        init.p.time = time;
        init.p.steps = step;
        last = init.p;
        init.speed[0] = float(eval_mesh_vy(s, time));
        init.second = o.order == 2;
        init.overset = o.ov.enabled;
        batch = o.sync_batch ? o.sync_batch : (s.move_amp || s.move_vy ? 20 : 64);
        device = mem.allocate(1, &init);
        int cells = (std::max(a.n, b.n) + block - 1) / block;
        int faces = (std::max(a.nf, b.nf) + block - 1) / block;

        if (mem.plan || s.run.init_only) return;
        checked(execution.open(cudaStreamNonBlocking));
        const auto stream = execution.stream();
        if (a.faces.count && !s.inflow.profile.unsteady()) {
            refresh_inlets(s, a, device, false, stream);
            checked(cudaStreamSynchronize(stream));
        }
        checked(execution.begin(cudaStreamCaptureModeThreadLocal));
        if (a.history.u) remember<<<cells, block, 0, stream>>>(device);
        // 预测和校正都要重新取面状态和通量，步长只在预测阶段确定。
        for (int stage = 0; stage < 2; ++stage) {
            prepare_stage<true>(s, a, device, cells, stage, stream);
            if (!stage && a.fick)
                fick_dt_3d_kernel<<<cells, block, 0, stream>>>(device);
            if (!stage)
                select_dt_kernel<<<1, block, 0, stream>>>(device);
            if (a.faces.values)
                face_flux_3d_kernel<true><<<faces, block, 0, stream>>>(device, stage);
            else
                face_flux_3d_kernel<false><<<faces, block, 0, stream>>>(device, stage);
            if (a.fick)
                fick_flux_3d_kernel<<<faces, block, 0, stream>>>(device, stage);
            gather_3d_kernel<<<cells, block, 0, stream>>>(device, stage);
        }
        if (s.vt_only) {
            vt_only_3d_kernel<<<cells, block, 0, stream>>>(device);
        } else if (s.reactions()) {
            if (a.neq) {
                chemistry_3d_kernel<false, true><<<cells, block, 0, stream>>>(device);
                chemistry_3d_kernel<true, true><<<cells * 2, block / 2, 0, stream>>>(device);
            } else {
                chemistry_3d_kernel<false, false><<<cells, block, 0, stream>>>(device);
                chemistry_3d_kernel<true, false><<<cells * 2, block / 2, 0, stream>>>(device);
            }
        }
        if (init.overset)
            exchange_kernel<<<(std::max(nfg, nbg) + block - 1) / block, block, 0, stream>>>(
                device, to_fg, nfg, to_bg, nbg);
        finish_kernel<<<1, 1, 0, stream>>>(device);
        checked(cudaGetLastError());
        checked(execution.instantiate());
    }
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;
    // 按批次回放至指定时刻或步数上限，批内多余的核由 done 标志跳过。
    Progress advance(double stop, int stop_step) {
        const auto stream = execution.stream();
        Progress p = last;
        p.stop = stop;
        p.stop_step = stop_step;
        p.done = false;
        checked(cudaMemcpyAsync(&device->p, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
        do {
            int launches = std::min(batch, stop_step - p.steps);
            for (int k = 0; k < launches; ++k)
                checked(execution.launch());
            checked(cudaMemcpyAsync(&p, &device->p, sizeof(p), cudaMemcpyDeviceToHost, stream));
            checked(cudaStreamSynchronize(stream));
        } while (!p.done);
        if (p.error == INT_MIN)
            throw std::runtime_error("time step underflow");
        if (p.limit_grid)
            throw reliability::divergence(std::abs(p.error)-1, p.steps+1, p.time,
                                          budget.failure(p.limit_grid == 2).c_str());
        if (p.error)
            throw reliability::divergence(std::abs(p.error) - 1, p.steps + 1, p.time,
                                          p.error > 0 ? "invalid RK state" : "invalid chemistry");
        // 按成功步数的奇偶性同步主机端指针，使快照读取最新时间层。
        // Mirror the device buffer swaps for snapshot downloads only.
        if ((p.steps - last.steps) & 1)
            std::swap(bg.base, bg.next);
        if ((p.substeps - last.substeps) & 1)
            std::swap(fg.base, fg.next);
        last = p;
        return p;
    }
};
} // namespace odw3d::gpu
