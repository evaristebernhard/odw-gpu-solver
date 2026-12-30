// 三维非结构求解器的公共入口、OpenMP 推进和快照管理。
// 读取命令行与网格，初始化来流、化学机理及可选的前景网格。
// 按面计算 ALE HLLC 和黏性通量，按单元汇总并执行两阶段 RK2。
// 在输运步后积分化学源项，前景按子步追上背景时间。
// CUDA 构建将推进交给设备端，两个后端共用输出与终止条件。
#pragma once
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include <omp.h>
#endif
#include "turb_sst_3d_unstruct.cuh"
#include "overset_3d.cuh"
#include "tecplot_mesh_3d.hpp"
#include "gmsh_reader_3d.hpp"
#ifdef __CUDACC__
#include "periodic_3d.hpp"
#endif
#include "patch_stats_3d.hpp"
#include "probes_3d.hpp"
#include "restart_io.hpp"
#include <chrono>
#include <memory>
#include <limits>
#include <type_traits>
#include <climits>

namespace odw3d {
// 三维网格、空间阶数和湍流选项独立保存，来流与时间参数沿用 SimConfig。
struct Options {
    SimConfig sim;
    int nx = 100, ny = 50, nz = 4, order = 2, turb = 0;
    double Lz = 0.0004;
    string kind = "hex", msh, foam;
    bool noslip = false, patch_stats = false;
    string mesh_file;
    bool forces = false;
    vector<PlaneProbe> probes;
    PatchOptions patches;
    PaSRConfig pasr;
    Overset3DConfig ov;
#ifdef __CUDACC__
    int sync_batch = 0;
    bool periodic_z = false;
    double schmidt_t = 0.70;
#endif
    Options() { sim.out_prefix = "odw3d"; }
};
// 所有计算选项都需要一个值，整数、开关和实数分别校验。
inline Options parse(int argc, char** argv) {
    Options o;
    auto& s = o.sim;
    bool initial_mach = false;
#ifdef __CUDACC__
    bool supplied_sct = false;
#endif
    for (int i = 1; i < argc; ++i) {
        string key = argv[i];
        if (i + 1 == argc)
            throw std::invalid_argument("missing value for " + key);
        string value = argv[++i];
        auto number = [&]() {
            size_t used;
            double x = std::stod(value, &used);
            if (used != value.size() || !std::isfinite(x))
                throw std::invalid_argument(key + " " + value);
            return x;
        };
        auto integer = [&]() {
            double x = number();
            if (x < 0 || x > INT_MAX || x != floor(x))
                throw std::invalid_argument(key + " " + value);
            return int(x);
        };
        auto flag = [&]() {
            int x = integer();
            if (x > 1)
                throw std::invalid_argument(key + " expects 0 or 1");
            return x != 0;
        };
        // 先解析共享参数，再选择内置网格或外部网格路径。
        if (key == "--Ma1") initial_mach = true;
        if (s.parse_shared(key, value)) continue;
        if (key == "--wall_forces") {
            if (value != "0" && value != "1") throw std::invalid_argument(key + " expects 0 or 1");
            o.forces = value == "1";
        } else if (key == "--plane_probe")
            o.probes.emplace_back(value);
        else if (key == "--surface_csv")
            s.run.surface_csv = value;
        else if (key == "--surface_every")
            s.run.surface_every = reliability::Options::interval(key, value);
        else if (key == "--mesh_type")
            o.kind = value;
        else if (key == "--mesh_file")
            o.mesh_file = value;
        else if (key == "--bc")
            o.patches.add(value);
        else if (key == "--bc_file")
            o.patches.load(value);
        else if (key == "--patch_stats") {
            if (value != "0" && value != "1") throw std::invalid_argument("--patch_stats expects 0 or 1");
            o.patch_stats = value == "1";
        } else if (key == "--msh")
            o.msh = value;
        else if (key == "--polymesh")
            o.foam = value;
        else if (key == "--nx")
            o.nx = integer();
        else if (key == "--ny")
            o.ny = integer();
        else if (key == "--nz")
            o.nz = integer();
        else if (key == "--Lx")
            s.Lx = number();
        else if (key == "--Ly")
            s.Ly = number();
        else if (key == "--Lz")
            o.Lz = number();
        // 快照间隔和终止时间均用秒，sync_batch 仅控制 GPU 回读频率。
        else if (key == "--snap")
            s.snap_interval = number();
#ifdef __CUDACC__
        else if (key == "--sync_batch")
            o.sync_batch = integer();
#endif
        else if (key == "--max_steps")
            s.max_steps = integer();
        else if (key == "--out")
            s.out_prefix = value;
        // ALE 沿 y 方向刚体平移，幅值是速度，频率按 Hz 输入。
        else if (key == "--move_amp")
            s.move_amp = number();
        else if (key == "--move_freq")
            s.move_freq = number();
        else if (key == "--move_vy")
            s.move_vy = number();
        // 三维支持单温或双温、两种重构阶数，以及层流或 SST。
        else if (key == "--order")
            o.order = integer();
        else if (key == "--turb")
            o.turb = integer();
#ifdef __CUDACC__
        else if (key == "--periodic_z")
            o.periodic_z = flag();
        else if (key == "--diff" || key == "--diffusion")
            s.use_diffusion = flag();
        else if (key == "--le" || key == "--lewis")
            s.lewis_num = std::max(0., number());
        else if (key == "--sct") {
            o.schmidt_t = number();
            supplied_sct = true;
        }
#endif
        else if (key == "--noslip")
            o.noslip = flag();
        // 前景原点为全局坐标，局部边长与转角共同决定覆盖范围。
        else if (key == "--overset")
            o.ov.enabled = flag();
        else if (key == "--ov_x0")
            o.ov.origin.x = number();
        else if (key == "--ov_y0")
            o.ov.origin.y = number();
        else if (key == "--ov_z0")
            o.ov.origin.z = number();
        else if (key == "--ov_lx")
            o.ov.lx = number();
        else if (key == "--ov_ly")
            o.ov.ly = number();
        else if (key == "--ov_lz")
            o.ov.lz = number();
        else if (key == "--ov_dx")
            o.ov.dx = number();
        else if (key == "--ov_nz")
            o.ov.nz = integer();
        else if (key == "--ov_alpha")
            o.ov.alpha = number();
        // 三维 PaSR 的混合时间取自 SST，层流下不参与反应速率修正。
        else if (key == "--pasr")
            o.pasr.enabled = flag();
        else if (key == "--pasr_cmix")
            o.pasr.C_mix = float(number());
        else
            throw std::invalid_argument("unknown option or invalid value: " + key + " " + value);
    }
    s.validate_inflow();
    s.validate_motion();
#ifdef __CUDACC__
    if (supplied_sct && (!s.use_diffusion || o.turb != 2))
        throw std::invalid_argument("--sct requires --diff 1 --turb 2 in 3D");
    if (!(o.schmidt_t > 0) || !std::isfinite(1./o.schmidt_t))
        throw std::invalid_argument("--sct expects a positive Schmidt number");
    if (s.lewis_num && !std::isfinite(1./(.72*s.lewis_num)))
        throw std::invalid_argument("invalid --le diffusivity");
#endif
    bool gmsh = o.kind == "gmsh";
#ifdef __CUDACC__
    if (o.periodic_z && o.msh.empty() && o.foam.empty() && o.kind == "tet" && (o.nz%2))
        throw std::invalid_argument("--periodic_z requires even --nz for the built-in tetrahedral mesh");
#endif
    if (gmsh != !o.mesh_file.empty() || (gmsh && (!o.foam.empty() || !o.msh.empty())))
        throw std::invalid_argument("use --mesh_type gmsh with --mesh_file <path.msh> only");
    for (auto& item : o.patches.specs) {
        if (!initial_mach && item.second.type < Slip) s.Ma1 = 0.;
        if (item.second.type == Inflow && !item.second.tv) item.second.tv = s.Tv1;
    }
    if (s.Ma1 < 0 || s.p1 <= 0 || (o.kind != "hex" && o.kind != "tet" && o.kind != "gmsh") || (!o.msh.empty() && !o.foam.empty()) ||
        (o.order != 1 && o.order != 2) || (o.turb != 0 && o.turb != 2) || s.cfl <= 0 || s.cfl > 1 ||
        s.t_end <= 0 || s.snap_interval < 0 || o.pasr.C_mix < 0 ||
        !std::isfinite(o.pasr.C_mix) || s.out_prefix.empty())
        throw std::invalid_argument("invalid mesh, scheme, time or output parameters");
    return o;
}

#ifdef __CUDACC__
inline void checked(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(code));
}
#endif
// Single owner for host or device arrays. Only POD views enter kernels.
// 统一管理主机或设备内存的释放，核函数只接收指针视图。
struct Storage {
    vector<std::shared_ptr<void>> arrays;
    size_t bytes = 0;
    bool plan = false;
    template <class T> T* filled(int n, T value) { return plan ? allocate<T>(n) : copy(vector<T>(n, value)); }
    template <class T> T* allocate(size_t n, const T* src = nullptr) {
        T* p;
        bytes += n * sizeof(T);
        if (plan) return nullptr;
#ifdef __CUDACC__
        checked(cudaMalloc(&p, n * sizeof(T)));
        arrays.push_back(std::shared_ptr<void>(p, [](void* x) { cudaFree(x); }));
        if (src)
            checked(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
#else
        p = new T[n];
        arrays.emplace_back(p, [](void* x) { delete[] static_cast<T*>(x); });
        if (src)
            std::copy_n(src, n, p);
#endif
        return p;
    }
    template <class T> T* copy(const vector<T>& v) { return allocate(v.size(), v.data()); }
    template <class T> void download(T* dest, const T* src, size_t n) {
#ifdef __CUDACC__
        checked(cudaMemcpy(dest, src, n * sizeof(T), cudaMemcpyDeviceToHost));
#else
        std::copy_n(src, n, dest);
#endif
    }
    void clear(int* p) {
#ifdef __CUDACC__
        checked(cudaMemset(p, 0, sizeof(int)));
#else
        *p = 0;
#endif
    }
    int read(int* p) {
        int value;
        download(&value, p, 1);
        return value;
    }
};

// 一个时间层由主流守恒量和 SST 输运量组成。
struct Flow {
    State* u;
    Pair* kw;
};
#ifndef __CUDACC__
// CPU 推进数据按网格分配，面通量和单元场使用不同长度的数组。
struct Step {
    Grid g;
    const MechParams* mp;
    const WuVtTableMeta* vt;
    const double* table;
    Primitive inlet;
    Primitive* q;
    Grad* grad;
    Transport* tr;
    State* Fface;
    Pair* Fkw;
    Flow base, stage, next;
    double *tv, *peak, *local_dt, *remaining;
    float* taum;
    int *stiff, *count, *bad;
    bool neq, sst, second, corrector, inlets_ready;
    float cmix, kmin;
    Vec mesh;
    double dt;
    double* scratch;
    const int* iblank;
    FaceInlets faces;
    PatchView patches;
    ODW_HD bool active(int i) const { return !iblank || iblank[i] == Active; }
    OversetFields fields() const { return {base.u, base.kw, tv}; }
};
#endif

// 检查组分非负、各分量有限，以及扣除动能等项后的热能是否为正。
ODW_HD bool valid(const State& a, const MechParams& mp, bool neq) {
    double rho = 0, hf = 0;
    for (int s = 0; s < NS; ++s) {
        if (!(a.u[s] >= 0.))
            return false;
        rho += a.u[s];
        hf += mp.sp[s].hf0 * a.u[s];
    }
    for (int j = 0; j < NVAR3D; ++j)
        if (!ODW_ISFINITE(a.u[j]))
            return false;
    Vec m{a.u[IDX3_RHOU], a.u[IDX3_RHOV], a.u[IDX3_RHOW]};
    return rho > 0 && (!neq || a.u[IDX3_RHOEV] >= 0) &&
           a.u[IDX3_RHOE] - hf - (neq ? a.u[IDX3_RHOEV] : 0.) > 0.5 * dot(m, m) / rho;
}
// 用单元号加一记录首个异常位置，零表示未发现异常。
ODW_HD void mark_bad(int* bad, int i) {
#ifdef __CUDA_ARCH__
    atomicCAS(bad, 0, i + 1);
#else
#pragma omp critical(odw3d_failure)
    {
        if (!*bad)
            *bad = i + 1;
    }
#endif
}
ODW_HD int reserve_stiff(int* count) {
#ifdef __CUDA_ARCH__
    return atomicAdd(count, 1);
#else
    int pos;
#pragma omp atomic capture
    pos = (*count)++;
    return pos;
#endif
}

#ifdef __CUDACC__
} // namespace odw3d
#include "solver_3d_gpu.cuh"
namespace odw3d {
#else
// OpenMP 任务按面或按单元执行，Flux 的索引是面号，其余任务按相应列表取值。
enum class Task { Decode, Gradient, Properties, Flux, Gather, Tier1, Tier2 };
template <Task task> ODW_HD void execute(const Step& d, int i) {
    const Grid& g = d.g;
    Flow current = d.corrector ? d.stage : d.base;
    if constexpr (task == Task::Decode) {
        double a, tv = d.tv[i];
        Primitive q = decode(*d.mp, current.u[i], current.kw[i], d.neq, tv, a);
        d.q[i] = q;
        if (!d.corrector) {
            d.peak[i] = fmax(d.peak[i], q.q[P]);
            if (d.active(i))
                d.tv[i] = tv;
        }
    } else if constexpr (task == Task::Gradient) {
        gradients(i, g, d.q, d.inlet, d.mesh, d.second, d.grad[i], d.faces);
    } else if constexpr (task == Task::Properties) {
        const Primitive& q = d.q[i];
        const Cell& cell = g.cell[i];
        Gas state = gas(*d.mp, q, d.neq);
        Transport t = transport(q, d.grad[i], cell.wall, state.cp, d.sst);
        d.tr[i] = t;
        // 插值单元不限制时间步，活动单元按所有面的谱半径求局部步长。
        if (!d.corrector) {
            if (!d.active(i)) {
                d.local_dt[i] = 1.e300;
                return;
            }
            double spectral = 0;
            Vec v = q.velocity() - d.mesh;
            double diff = 4. * (t.mu + t.mut) / (q.q[Rho] * cell.h);
            for (int j = g.off[i]; j < g.off[i + 1]; ++j) {
                const Face& f = g.face[g.idx[j]];
                spectral += f.area * (fabs(dot(v, f.n)) + state.a + diff);
            }
            double rate = 0.5 * spectral / cell.vol;
            if (d.sst)
                rate += C_mu * q.q[Omega];
            d.local_dt[i] = ODW_ISFINITE(rate) && rate > 0 ? 1. / rate : 0.;
        }
    } else if constexpr (task == Task::Flux) {
        // 每个内面只求一次通量，边界面通过外侧状态施加边界条件。
        const Face& f = g.face[i];
        if (!d.active(f.l) && (f.r < 0 || !d.active(f.r)))
            return;
        const auto& inlet = d.faces.get(i, f.bc, d.inlet);
        Primitive l = reconstruct(f.l, f.x, g, d.q, d.grad, d.second);
        Primitive r = f.r >= 0 ? reconstruct(f.r, f.x, g, d.q, d.grad, d.second)
                               : outside(l, inlet, f, d.mesh, false);
        // Characteristic states already live on the face. Use their physical
        // flux without a second Riemann jump (especially for prescribed mdot).
        if (f.r < 0 && d.faces.values && d.faces.slot[i] >= d.faces.count) l = r;
        State flux;
        double mass = hllc(*d.mp, d.neq, l, r, f.n, d.mesh, flux);
        // 不可穿透面只保留法向压力及压力功，随后再叠加黏性项。
        if (f.bc >= Slip) {
            // Exact impermeability, including oblique normals. Retain the
            // Riemann wall pressure and its work against the moving wall.
            double pw = dot({flux.u[IDX3_RHOU], flux.u[IDX3_RHOV], flux.u[IDX3_RHOW]}, f.n);
            pw = fmax(pw, 0.);
            mass = 0.;
            flux = {};
            flux.u[IDX3_RHOU] = pw * f.n.x;
            flux.u[IDX3_RHOV] = pw * f.n.y;
            flux.u[IDX3_RHOW] = pw * f.n.z;
            flux.u[IDX3_RHOE] = pw * dot(d.mesh, f.n);
        }
        Pair kw;
        viscous_flux(f, g, d.q, d.grad, d.tr, inlet, d.mesh, d.sst, mass, flux, kw);
        for (int j = 0; j < NVAR3D; ++j)
            d.Fface[i].u[j] = flux.u[j] * f.area;
        d.Fkw[i] = {kw.k * f.area, kw.w * f.area};
    } else if constexpr (task == Task::Gather) {
        // 对各面按方向符号求和，校正阶段将候选解与步初状态平均。
        Flow dst = d.corrector ? d.next : d.stage;
        if (!d.active(i)) {
            // Keep both RK buffers populated for neighbouring face reconstructions.
            dst.u[i] = d.base.u[i];
            dst.kw[i] = d.base.kw[i];
            return;
        }
        State sum{};
        Pair ts{};
        for (int j = g.off[i]; j < g.off[i + 1]; ++j) {
            int f = g.idx[j], sign = g.sign[j];
            for (int k = 0; k < NVAR3D; ++k)
                sum.u[k] += sign * d.Fface[f].u[k];
            ts.k += sign * d.Fkw[f].k;
            ts.w += sign * d.Fkw[f].w;
        }
        double dt = d.dt, scale = dt / g.cell[i].vol;
        State result;
        for (int j = 0; j < NVAR3D; ++j) {
            double u = current.u[i].u[j] - scale * sum.u[j];
            result.u[j] = d.corrector ? 0.5 * (d.base.u[i].u[j] + u) : u;
        }
        Pair kw = current.kw[i];
        if (d.sst) {
            kw.k += dt * d.tr[i].source.k - scale * ts.k;
            kw.w += dt * d.tr[i].source.w - scale * ts.w;
            if (d.corrector) {
                kw.k = 0.5 * (kw.k + d.base.kw[i].k);
                kw.w = 0.5 * (kw.w + d.base.kw[i].w);
            }
        }
        if (!valid(result, *d.mp, d.neq) || !ODW_ISFINITE(kw.k) || !ODW_ISFINITE(kw.w) ||
            !(kw.k > 0 && kw.w > 0))
            mark_bad(d.bad, i);
        dst.u[i] = result;
        dst.kw[i] = kw;
        if (d.corrector && d.taum) {
            double rho = 0;
            for (int s = 0; s < NS; ++s)
                rho += result.u[s];
            d.taum[i] = d.sst && d.cmix > 0 ? mixing_time(kw.w / rho, d.cmix) : 0.f;
        }
    } else {
        // 第一轮遍历活动单元，第二轮按刚性列表补完剩余时间。
        if constexpr (task == Task::Tier2)
            if (i >= *d.count)
                return;
        int c = task == Task::Tier1 ? i : d.stiff[i];
        if (!d.active(c))
            return;
        State& state = d.next.u[c];
        double U2[NVAR], tv = d.tv[c];
        pack_chem(state.u, U2);
        double rem;
        if constexpr (task == Task::Tier1) {
            if (d.neq)
                advance_vt_cell_v4(*d.mp, *d.vt, d.table, U2, d.dt, tv);
            rem = advance_chem_single_substep(*d.mp, U2, d.dt, d.neq, false, tv, d.taum[c], d.kmin);
            if (rem > 1e-18) {
                int pos = reserve_stiff(d.count);
                d.stiff[pos] = c;
                d.remaining[pos] = rem;
            }
        } else {
            rem = d.remaining[i];
            for (int sub = 0; sub < 15 && rem > 1e-18; ++sub)
                rem =
                    advance_chem_single_substep(*d.mp, U2, rem, d.neq, sub == 14, tv, d.taum[c], d.kmin);
        }
        if (!(rem >= 0.)) {
            mark_bad(d.bad, c);
            return;
        }
        for (int s = 0; s < NS; ++s)
            state.u[s] = U2[s];
        state.u[IDX3_RHOEV] = U2[IDX_RHOEV];
        d.tv[c] = tv;
        if (!valid(state, *d.mp, d.neq) || !ODW_ISFINITE(tv))
            mark_bad(d.bad, c);
    }
}

template <Task task> inline void launch(const Step& d, int n) {
    if constexpr (task == Task::Tier2)
        n = *d.count;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
        execute<task>(d, i);
}
inline void prepare(const Step& d, int n) {
    launch<Task::Decode>(d, n);
    for (int i = 0; i < d.patches.count; ++i) {
        auto& r = d.patches.ranges[i];
        double mean_p = 0.;
        if (r.bc.mdot > 0)
            for (int j = r.begin; j < r.end; ++j) {
                auto& f = d.patches.faces[j];
                mean_p += d.q[f.cell].q[P] * f.area / r.area;
            }
#pragma omp parallel for schedule(static)
        for (int j = r.begin; j < r.end; ++j) {
            auto& f = d.patches.faces[j];
            d.faces.values[d.faces.count + j] =
                patch_state(*d.mp, d.neq, d.q[f.cell], d.inlet, r, f, d.mesh, mean_p);
        }
    }
    launch<Task::Gradient>(d, n);
    launch<Task::Properties>(d, n);
}
inline double stable_dt(Storage& mem, const Step& d, int n, double* scratch) {
    (void)mem;
    (void)scratch;
    return *std::min_element(d.local_dt, d.local_dt + n);
}
#endif

#ifdef __CUDACC__
// The flux stencil stores single-precision face offsets. Retain original
// double-precision centres for the full snapshot only. This also avoids
// uploading them again on every frame of a translating mesh.
struct SnapshotMesh3D {
    const int *cell_face_off, *cell_face_idx, *owner, *neighbour;
    const double *xc, *yc, *zc;
    const State* u;
    const int* sign;
    PeriodicSpan span;
    __device__ double density(int i) const { return output::snapshot_density(u[i].u, 0, 1); }
};
inline SnapshotMesh3D snapshot_mesh(Storage& mem, const Step& d, const Mesh3D& m, const SimConfig& s) {
    if (!s.write_fields() || !s.full_out) return {};
    return {d.g.off, d.g.idx, d.g.owner, d.g.neighbour,
            mem.copy(m.xc), mem.copy(m.yc), mem.copy(m.zc), d.base.u, d.g.sign, m.span};
}
#endif

// Weighted least-squares gradient of the accepted density. The diagonal
// regularization gives a zero normal derivative on a one-cell-thick mesh.
// 由相邻形心的密度差做加权最小二乘拟合，取梯度模作纹影量。
#ifdef __CUDACC__
__device__ inline double schlieren(const SnapshotMesh3D& m, int i, double density) {
#else
inline double schlieren(const Mesh3D& m, int i, const output::Data& data) {
#endif
    Vec a{1e-9, 0, 0}, b{0, 1e-9, 0}, c{0, 0, 1e-9}, rhs{};
    for (int k = m.cell_face_off[i]; k < m.cell_face_off[i + 1]; ++k) {
        int f = m.cell_face_idx[k];
        int j = m.owner[f] == i ? m.neighbour[f] : m.owner[f];
        if (j < 0) continue;
        Vec r{m.xc[j] - m.xc[i], m.yc[j] - m.yc[i], m.zc[j] - m.zc[i]};
#ifdef __CUDACC__
        if (f >= m.span.first)
            r.z = m.sign[k]*m.span.dz(f, m.zc[m.owner[f]], m.zc[m.neighbour[f]]);
#endif
        Vec w = r * (1. / dot(r, r));
        a = a + w * r.x;
        b = b + w * r.y;
        c = c + w * r.z;
#ifdef __CUDACC__
        rhs = rhs + w * (m.density(j) - density);
#else
        rhs = rhs + w * (data.rows[j][output::Density] - data.rows[i][output::Density]);
#endif
    }
    // Cholesky avoids a cancellation-prone determinant on corner tetrahedra
    // with fewer than three independent neighbors.
    double l11 = sqrt(a.x), l21 = b.x / l11, l31 = c.x / l11;
    double l22 = sqrt(b.y - l21 * l21), l32 = (c.y - l31 * l21) / l22;
    double l33 = sqrt(c.z - l31 * l31 - l32 * l32);
    double u = rhs.x / l11, v = (rhs.y - l21 * u) / l22;
    double z = (rhs.z - l31 * u - l32 * v) / (l33 * l33);
    double y = (v - l32 * z) / l22, x = (u - l21 * y - l31 * z) / l11;
    return norm({x, y, z});
}

#ifdef __CUDACC__
struct Snapshot3D {
    SnapshotMesh3D mesh;
    Flow base;
    const double *hint, *peak;
    const gpu::Coeff* tr;
    float cmix, kmin;
    bool neq, sst;

    template<bool Full>
    __device__ void store(size_t i, double* row) const {
        const State& u = base.u[i];
        const Pair kw = Full && sst ? base.kw[i] : Pair{};
        double tv = hint[i], a;
        auto q = decode(gpu::mech, u, kw, neq, tv, a);
        output::store_fields<true, Full>(row, q.q[Temp], tv, q.q[P], peak[i], q.q+Y0, q.q[Rho],
                                         q.q[U], q.q[V], q.q[W], a);
        if (!valid(u, gpu::mech, neq) || !isfinite(tv) || !isfinite(peak[i]) ||
            !(q.q[P] > 0.) || !isfinite(q.q[P]) || !isfinite(kw.k) || !isfinite(kw.w) ||
            (tr && !isfinite(tr[i].mut))) {
            row[output::Temperature] = nan("");
            return;
        }
        if constexpr (Full) {
            row[output::Schlieren] = schlieren(mesh, int(i), q.q[Rho]);
            if (sst) {
                row[output::Kinetic] = q.q[K];
                row[output::Frequency] = q.q[Omega];
                if (tr) row[output::Eddy] = tr[i].mut;
                if (tr && cmix > 0.) {
                    double scratch[NVAR];
                    pack_chem(u.u, scratch);
                    const float tau = mixing_time(q.q[Omega], cmix);
                    row[output::Kappa] =
                        advance_chem_single_substep<true>(gpu::mech, scratch, 1., neq, false, tv, tau, kmin);
                }
            }
        }
    }
};

inline void snapshot(const Mesh3D& m, const SimConfig& s, const Step& d, double time, int step,
                     const string& stem, output::Tecplot& dat, const vector<int>* iblank, bool foreground,
                     vector<double> heat_values, SnapshotMesh3D mesh, const output::SnapshotBuffer<true>& snapshots,
                     reliability::SnapshotStats& stats) {
    output::Data data(m.ncells, true, s.full_out, iblank);
    data.heat = std::move(heat_values);
    // The runner may have rotated the accepted buffers between snapshots.
    mesh.u = d.base.u;
    Snapshot3D view{mesh, d.base, d.tv, d.peak, s.full_out && d.sst && !s.run.init_only ? d.tr : nullptr,
                    d.cmix, d.kmin, d.neq, d.sst};
    snapshots.download(view, data, stats);
    output::Row lo, hi;
    lo.fill(1e300);
    hi.fill(-1e300);
    double delta = -1e300;
    for (int i = 0; i < m.ncells; ++i) {
        const double* r = data.rows[i];
        if (!std::isfinite(r[output::Temperature])) throw reliability::divergence(i, step, time);
        for (int j = 0; j < output::Density; ++j) {
            lo[j] = std::min(lo[j], r[j]);
            hi[j] = std::max(hi[j], r[j]);
        }
        delta = std::max(delta, r[output::Temperature]-r[output::Vibrational]);
    }
#else
// 只读已接受的时间层，按需恢复湍流诊断量并输出当前网格。
inline void snapshot(const Mesh3D& m, const MechParams& mp, const SimConfig& s, Storage& mem,
                     const Step& d, double time, int step, const string& stem, output::Tecplot& dat,
                     const vector<int>* iblank = nullptr, bool foreground = false,
                     const PatchLayout* summary = nullptr, vector<double> heat_values = {}) {
    int n = m.ncells;
    vector<State> state(n);
    vector<double> peak(n), tv(n);
    mem.download(state.data(), d.base.u, n);
    mem.download(peak.data(), d.peak, n);
    mem.download(tv.data(), d.tv, n);
    bool turbulence = s.full_out && d.sst;
    vector<Pair> kw(turbulence ? n : 0);
    using Coeff = std::remove_pointer_t<decltype(d.tr)>;
    vector<Coeff> tr(kw.size());
    if (turbulence) {
        mem.download(kw.data(), d.base.kw, n);
        // Transport scratch is neither initialized nor part of a checkpoint.
        if (!s.run.init_only) mem.download(tr.data(), d.tr, n);
    }
    output::Data data(n, true, s.full_out, iblank);
    data.heat = std::move(heat_values);
    output::Row lo, hi;
    lo.fill(1e300);
    hi.fill(-1e300);
    double delta = -1e300;
    for (int i = 0; i < n; ++i) {
        double a;
        auto q = decode(mp, state[i], turbulence ? kw[i] : Pair{}, s.is_neq, tv[i], a);
        if (!valid(state[i], mp, s.is_neq) || !std::isfinite(tv[i]) || !std::isfinite(peak[i]) ||
            !std::isfinite(q.q[P]) || !(q.q[P] > 0) ||
            (turbulence && (!std::isfinite(kw[i].k) || !std::isfinite(kw[i].w) || !std::isfinite(tr[i].mut))))
            throw reliability::divergence(i, step, time);
        auto& r = data.rows[i];
        r = output::fields(q.q[Temp], tv[i], q.q[P], peak[i], q.q + Y0, q.q[Rho], q.q[U], q.q[V], q.q[W],
                           a);
        if (turbulence) {
            r[output::Kinetic] = q.q[K];
            r[output::Frequency] = q.q[Omega];
            r[output::Eddy] = tr[i].mut;
            if (d.cmix > 0 && !s.run.init_only) {
                double u[NVAR];
                pack_chem(state[i].u, u);
                float tau = mixing_time(q.q[Omega], d.cmix);
                r[output::Kappa] =
                    advance_chem_single_substep<true>(mp, u, 1., s.is_neq, false, tv[i], tau, d.kmin);
            }
        }
        for (int j = 0; j < output::Density; ++j) {
            lo[j] = std::min(lo[j], r[j]);
            hi[j] = std::max(hi[j], r[j]);
        }
        delta = std::max(delta, r[output::Difference]);
    }
    if (s.full_out)
        for (int i = 0; i < n; ++i)
            data.rows[i][output::Schlieren] = schlieren(m, i, data);
#endif
    data.check();
    const double dy = mesh_displacement(s, time);
    if (s.vtk) write_vtk_unstructured_3d(stem + ".vtk", m, data, dy);
    if (s.tecplot)
        dat.unstructured(foreground ? "Foreground_Overset" : "Background", TecplotMesh(m), dy, data);
    std::cout << std::setprecision(12) << "step=" << step << " t=" << time;
    if (s.vtk) std::cout << " file=" << stem << ".vtk";
    if (s.tecplot && !foreground) std::cout << " file=" << stem << ".dat";
    for (int j = 0; j < output::Density; ++j)
        std::cout << " " << output::names[j] << "=[" << lo[j] << "," << hi[j] << "]";
    std::cout << " max(T-Tv)=" << delta << std::endl;
#ifndef __CUDACC__
    if (summary) patch_summary(m, *summary, s, mp, d.inlet, time, state, tv);
#endif
}

#ifndef __CUDACC__
// 构建 CPU 面和单元视图，为步初、预测及候选解分别分配存储。
inline void initialize_grid(Storage& mem, Step& d, const Mesh3D& m, const SimConfig& s,
                            const State& inlet, Pair kw, double tv) {
    int n = m.ncells, nf = m.nfaces;
    if (mem.plan) {
        mem.allocate<Cell>(n);
        mem.allocate<Face>(nf);
        mem.copy(m.cell_face_off);
        mem.copy(m.cell_face_idx);
        mem.copy(m.cell_face_sign);
    } else {
        vector<Cell> cells(n);
        vector<Face> faces(nf);
        for (int i = 0; i < n; ++i)
            cells[i] = {{m.xc[i], m.yc[i], m.zc[i]}, m.V[i], m.y_wall[i], m.h_min[i]};
        for (int i = 0; i < nf; ++i) {
            Vec normal = Vec{m.Sfx[i], m.Sfy[i], m.Sfz[i]} * (1. / m.Sf[i]);
            faces[i] = {
                {m.xf[i], m.yf[i], m.zf[i]}, normal, m.Sf[i], m.owner[i], m.neighbour[i], m.bc_type[i]};
        }
        d.g = {mem.copy(cells), mem.copy(faces), mem.copy(m.cell_face_off), mem.copy(m.cell_face_idx),
               mem.copy(m.cell_face_sign)};
    }
    d.base = {mem.filled(n, inlet), mem.filled(n, kw)};
    d.stage = {mem.allocate<State>(n), mem.allocate<Pair>(n)};
    d.next = {mem.allocate<State>(n), mem.allocate<Pair>(n)};
    d.tv = mem.filled(n, tv);
    d.peak = mem.filled(n, s.p1);
    d.q = mem.allocate<Primitive>(n);
    d.grad = mem.allocate<Grad>(n);
    d.tr = mem.allocate<Transport>(n);
    d.local_dt = mem.allocate<double>(n);
    d.Fface = mem.allocate<State>(nf);
    d.Fkw = mem.allocate<Pair>(nf);
    if (s.chem) {
        d.taum = mem.allocate<float>(n);
        d.remaining = mem.allocate<double>(n);
        d.stiff = mem.allocate<int>(n);
        d.count = mem.allocate<int>(1);
    }
    d.bad = mem.allocate<int>(1);
    d.scratch = mem.allocate<double>((n + 127) / 128);
}

// One accepted transport + chemistry step on either mesh, capped at stop.
// Re-evaluate CFL on each foreground substep, including after a retry.
// 将本步限制在 stop 以内，返回实际推进到的时刻。
inline double advance_grid(Storage& mem, Step& d, const Mesh3D& m, const Options& o, double time, double stop,
                           int& retries, int step) {
    int n = m.ncells, nf = m.nfaces;
    const auto& s = o.sim;
    // 定常入口仅在初始时刻计算，非定常入口在预测和校正阶段分别采样。
    auto refresh = [&](double t) {
        if (!d.faces.count) return;
        const auto profile = s.inflow.view();
        if (d.inlets_ready && !profile.unsteady()) return;
        d.inlets_ready = true;
        for (int i = 0; i < d.faces.count; ++i) {
            auto q = profile.sample(d.faces.y[i], t, s.Ly, base_inflow(s));
            d.faces.values[i] = face_inflow(*d.mp, q, d.neq, s.theta_deg);
        }
    };
    refresh(time);
    d.corrector = false;
    d.second = o.order == 2;
    d.mesh = {0., eval_mesh_vy(s, time), 0.};
    prepare(d, n);
    d.dt = std::min({s.cfl * stable_dt(mem, d, n, d.scratch), stop - time, s.dt_max});
    // Retry the entire conservative update with a smaller global step.
    // The base state remains immutable until both stages succeed.
    // 输运状态无效时退回一阶重构并减半步长，从未改动的步初解重新计算。
    for (int attempt = 0;; ++attempt) {
        if (!(time + d.dt > time))
            throw std::runtime_error("time step underflow");
        mem.clear(d.bad);
        int bad = 0;
        // 两个阶段按各自时刻更新网格速度和入口，再计算面通量及单元增量。
        for (int stage = 0; stage < 2; ++stage) {
            d.corrector = stage == 1;
            d.mesh.y = eval_mesh_vy(s, time + stage * d.dt);
            if (stage || attempt) {
                refresh(time + stage * d.dt);
                prepare(d, n);
            }
            launch<Task::Flux>(d, nf);
            launch<Task::Gather>(d, n);
            bad = mem.read(d.bad);
            if (bad)
                break;
        }
        if (!bad)
            break;
        if (attempt >= 8) throw reliability::divergence(bad - 1, step + 1, time, "invalid RK state");
        ++retries;
        d.second = false;
        d.dt *= 0.5;
    }
    // 输运成功后才推进源项，化学检查通过再交换新旧时间层。
    if (s.chem) {
        mem.clear(d.count);
        launch<Task::Tier1>(d, n);
        launch<Task::Tier2>(d, n);
        int bad = mem.read(d.bad);
        if (bad) throw reliability::divergence(bad - 1, step + 1, time, "invalid chemistry");
    }
    std::swap(d.base, d.next);
    return d.dt >= stop - time ? stop : time + d.dt;
}

inline void overset3d_interp_bg_to_fg(const Step& bg, const Step& fg, const Donors3D<4>* rows, int n) {
    exchange3d(rows, n, bg.fields(), fg.fields(), bg.sst);
}
inline void overset3d_interp_fg_to_bg(const Step& fg, const Step& bg, const Donors3D<8>* rows, int n) {
    exchange3d(rows, n, fg.fields(), bg.fields(), bg.sst);
}

#endif

} // namespace odw3d
#include "reliability_3d.hpp"
#include "surface_history_3d.hpp"
namespace odw3d {
// Insert the spanwise momentum slot before total and vibrational energy.
inline State planar_state(const double* u) {
    State q{};
    std::copy_n(u, IDX_RHOE, q.u);
    q.u[IDX3_RHOE] = u[IDX_RHOE];
    q.u[IDX3_RHOEV] = u[IDX_RHOEV];
    return q;
}

inline void apply_boxes_3d(InitialField& field, const Mesh3D& mesh, Step& d, bool foreground,
                           bool check_only, Pair kw, double rho) {
    const size_t n = mesh.ncells, batch = std::min<size_t>(n, 16384);
    const size_t buffer = check_only ? 0 : batch;
    vector<State> u(buffer);
    vector<Pair> turbulence(buffer);
    vector<double> tv(buffer), peak(buffer);
    for (size_t start = 0; start < n; start += batch) {
        const auto count = std::min(n - start, batch);
        for (size_t j = 0; j < count; ++j) {
            const auto i = start + j;
            const auto& q = field.sample(mesh.xc[i], mesh.yc[i], mesh.zc[i], foreground);
            if (check_only) continue;
            u[j] = planar_state(q.u);
            // The stored SST variables are rho*k and rho*omega.
            const double ratio = q.rho / rho;
            turbulence[j] = {kw.k * ratio, kw.w * ratio};
            tv[j] = q.tv;
            peak[j] = q.p;
        }
        if (check_only) continue;
        copy_initial(d.base.u + start, u.data(), count);
        copy_initial(d.base.kw + start, turbulence.data(), count);
        copy_initial(d.tv + start, tv.data(), count);
        copy_initial(d.peak + start, peak.data(), count);
    }
}

// 生成或读取背景网格，需要 SST 重叠网格时保留物理壁面供前景查询。
inline int solve(const Options& o) {
    const auto& s = o.sim;
#ifdef __CUDACC__
    s.run.gpu.activate();
#endif
    Overset3D ov;
    Mesh3D m;
    {
        mesh_detail::Walls walls;
        auto* physical = o.ov.enabled && o.turb == 2 ? &walls : nullptr;
        auto overrides = o.patches.overrides();
        bool generated = o.foam.empty() && o.msh.empty() && o.mesh_file.empty();
        m = o.kind == "gmsh" ? mesh_detail::Gmsh41(o.mesh_file, o.noslip).load(physical, overrides)
            : !o.foam.empty() ? read_polymesh_3d(o.foam, o.noslip, physical, overrides)
            : !o.msh.empty() ? read_gmsh_3d(o.msh, o.noslip, physical, overrides)
            : make_mesh_3d(o.nx, o.ny, o.nz, s.Lx, s.Ly, o.Lz, o.kind == "tet", o.noslip, physical, overrides);
#ifdef __CUDACC__
        if (o.periodic_z) join_span(m, overrides, "bg");
#endif
        if (o.ov.enabled)
            ov.build(o.ov, m, generated ? o.nz : 0, walls);
#ifdef __CUDACC__
        if (o.periodic_z && o.ov.enabled) join_span(ov.fg, {}, "fg");
#endif
    }
    std::cout << "cells=" << m.ncells << " faces=" << m.nfaces
              << " boundary=" << std::count(m.neighbour.begin(), m.neighbour.end(), -1)
              << " volume=" << std::accumulate(m.V.begin(), m.V.end(), 0.) << std::endl;
    mesh_quality::Reports meshes;
    if (s.run.quality.enabled()) {
        meshes.add("bg", mesh_quality::unstructured(m), s.run.quality);
        if (o.ov.enabled) meshes.add("fg", mesh_quality::unstructured(ov.fg), s.run.quality);
    }
    PatchLayout layout(m, o.patches, s.inflow.profile.active());
    Storage mem;
    mem.plan = s.run.dry;
    Step d{};
    MechParams mp = s.mechanism();
#ifdef __CUDACC__
    preview_inflow(s, mp);
#else
    preview_inflow(s);
#endif
    bool independent_tv = s.independent_tv();
    for (const auto& item : o.patches.specs) independent_tv |= item.second.tv > 0;
    if (independent_tv && (!s.is_neq || !mp.n_total_modes))
        throw std::invalid_argument("inlet tv requires --mode neq with vibrational modes");
    WuVtTableHost vt;
    if (s.chem) vt.build(mp);
#ifdef __CUDACC__
    if (!mem.plan) gpu::set_constants(mp, vt.meta);
    if (s.use_diffusion) {
        d.lewis = s.lewis_num;
        d.schmidt_t = o.schmidt_t;
        std::cout << "3D CUDA Fick-Diff Le=" << d.lewis;
        if (o.turb == 2) std::cout << " Sc_t=" << d.schmidt_t;
        std::cout << std::endl;
    }
#else
    d.mp = mem.allocate(1, &mp);
    d.vt = mem.allocate(1, &vt.meta);
#endif
    if (s.chem) d.table = mem.copy(vt.table);
    d.neq = s.is_neq;
    d.sst = o.turb == 2;
    d.cmix = s.reactions() && o.pasr.enabled ? o.pasr.C_mix : 0.f;
    d.kmin = o.pasr.kappa_min;
    double inlet2[NVAR];
    compute_inflow_conserved(mp, s, inlet2);
    State inlet = planar_state(inlet2);
    double rho = std::accumulate(inlet.u, inlet.u + NS, 0.);
    Pair kw{rho * k_in, rho * omega_in};
    for (const auto& r : layout.ranges)
        if (r.bc.type == Inflow) {
            double u = inlet.u[IDX3_RHOU] / rho, v = inlet.u[IDX3_RHOV] / rho;
            kw.k = rho * inlet_k(u * u + v * v);
        }
    double tv = s.initial_tv(), a;
    if (!valid(inlet, mp, d.neq)) throw reliability::divergence(0, 0, 0.);
    d.inlet = decode(mp, inlet, kw, d.neq, tv, a);
    // Copy only common settings and read-only chemistry tables before allocating grids.
    Step fg = d;
#ifdef __CUDACC__
    initialize_grid(mem, d, m, s, inlet, kw, tv, layout.wall_temperature, ov.bg_iblank);
    // The accepted-state sampler and the RK graph use the same immutable
    // inflow table, including when only the initial state is requested.
    if (!s.inflow.table.empty()) d.inlet_table = mem.copy(s.inflow.table);
    if (!s.inflow.fractions.empty()) d.inlet_fractions = mem.copy(s.inflow.fractions);
#else
    initialize_grid(mem, d, m, s, inlet, kw, tv);
#endif
    if (!layout.y.empty() || !layout.faces.empty()) {
        d.faces = {int(layout.y.size()), mem.copy(layout.slots),
                   layout.y.empty() ? nullptr : mem.copy(layout.y),
                   mem.allocate<Primitive>(layout.y.size() + layout.faces.size())};
        if (!layout.faces.empty()) {
#ifdef __CUDACC__
            // Independent face states scale across SMs. Keep each mass-flow
            // patch together for its common pressure reduction.
            vector<PatchRange> ranges;
            for (auto r : layout.ranges) {
                int end = r.end;
                while (r.begin < end) {
                    r.end = r.bc.mdot > 0 ? end : std::min(end, r.begin + gpu::block);
                    ranges.push_back(r);
                    r.begin = r.end;
                }
            }
#else
            const auto& ranges = layout.ranges;
#endif
            d.patches = {int(ranges.size()), mem.copy(ranges), mem.copy(layout.faces)};
        }
    }
    const Donors3D<4>* to_fg = nullptr;
    const Donors3D<8>* to_bg = nullptr;
    int nfg = int(ov.fg_donors.size()), nbg = int(ov.bg_donors.size());
    if (o.ov.enabled) {
        initialize_grid(mem, fg, ov.fg, s, inlet, kw, tv);
        d.iblank = mem.copy(ov.bg_iblank);
        fg.iblank = mem.copy(ov.fg_iblank);
        to_fg = mem.copy(ov.fg_donors);
        if (nbg)
            to_bg = mem.copy(ov.bg_donors);
        std::cout << "overset fg_cells=" << ov.fg.ncells << " fg_faces=" << ov.fg.nfaces
                  << " fg_fringe=" << nfg << " bg_receptors=" << nbg << std::endl;
        if (!nbg)
            std::cerr << "overset warning: no background centroids in foreground interior\n";
    }
    double time = 0, ms = 0;
    int step = 0, retries = 0, snap = 0;
    restart::Checkpoint cp(layout3d(o, m, ov, mp));
    cp.initialize(s);
#ifdef __CUDACC__
    const size_t largest_grid = std::max(m.ncells, ov.fg.ncells);
    const auto bg_snapshot = snapshot_mesh(mem, d, m, s);
    const auto fg_snapshot = o.ov.enabled ? snapshot_mesh(mem, fg, ov.fg, s) : SnapshotMesh3D{};
    const int initial_axes = s.write_fields() && s.full_out ? 0 : 3;
    const size_t initial_bytes = s.run.load.empty() ?
        initial_cuda::Regions::bytes(s.initial_boxes.size(), largest_grid, initial_axes) : 0;
#endif
    if (!s.initial_boxes.empty()) {
        InitialField field(s.initial_boxes, mp, base_inflow(s), s.is_neq, s.theta_deg, 3);
        const bool check_only = mem.plan || !s.run.load.empty();
#ifdef __CUDACC__
        if (!check_only) {
            initial_cuda::Regions regions(field, s.initial_boxes, largest_grid, initial_axes);
            auto assign = [&](const Mesh3D& grid, const Step& state, bool foreground) {
                const Initial3D dest{state.base, state.tv, state.peak, kw, rho};
                const auto& g = foreground ? fg_snapshot : bg_snapshot;
                if (g.xc)
                    regions.resident(initial_cuda::Coordinates{g.xc, g.yc, g.zc}, grid.ncells, foreground, dest);
                else
                    regions.irregular({grid.xc.data(), grid.yc.data(), grid.zc.data()}, grid.ncells, foreground, dest);
            };
            assign(m, d, false);
            if (o.ov.enabled) assign(ov.fg, fg, true);
        } else
#endif
        {
            apply_boxes_3d(field, m, d, false, check_only, kw, rho);
            if (o.ov.enabled) apply_boxes_3d(field, ov.fg, fg, true, check_only, kw, rho);
        }
        field.report();
    }
    SurfaceHistory surfaces(o, m, mem, cp.current.time, layout);
    reliability::PointLog points(s.run, 3);
    if (points.enabled()) {
        auto locate = [&](const Mesh3D& grid, const vector<int>& mask, bool foreground) {
            for (int i = 0; i < grid.ncells; ++i)
                if (mask.empty() || mask[i] == Active)
                    points.consider(i, foreground, grid.xc[i], grid.yc[i], grid.zc[i]);
        };
        locate(m, ov.bg_iblank, false);
        if (o.ov.enabled) locate(ov.fg, ov.fg_iblank, true);
        points.verify(s.run);
        points.open(s.run);
    }
    reliability::History log;
    log.open(s.run, m.ncells);
#ifdef __CUDACC__
    reliability::heat_cuda::History heat;
    heat.open(s.run, largest_grid);
    auto point_view = [&] { return Points3D{d.base.u, fg.base.u, d.tv, fg.tv, &mp, d.neq}; };
    auto heat_grid = [](const Step& state, bool foreground) -> reliability::heat_cuda::Grid {
        return {state.iblank, Active, foreground, state.g.volume, 0.};
    };
#endif
    auto sample = [&](bool endpoint = true) {
#ifdef __CUDACC__
        const double* volume = d.g.volume;
        if (!s.run.heat_csv.empty() && (endpoint || s.run.heat_due(step))) {
            const double dy = mesh_displacement(s, time);
            auto scan = [&](const Mesh3D& grid, const Step& state, bool foreground) {
                heat.sample(step, time, grid.ncells, point_view(), heat_grid(state, foreground), [&](int i) {
                    return reliability::chem_preview::Location{grid.xc[i], grid.yc[i]+dy, grid.zc[i]};
                });
            };
            scan(m, d, false);
            if (o.ov.enabled) scan(ov.fg, fg, true);
        }
#else
        const double* volume = m.V.data();
#endif
        if (endpoint || s.run.history_due(step))
            log.sample(step, time, History3D{d.base.u, d.tv, volume, &mp, d.neq});
        if (points.enabled() && (endpoint || s.run.point_due(step))) {
            const double dy = mesh_displacement(s, time);
            points.sample(step, time, dy, Points3D{d.base.u, fg.base.u, d.tv, fg.tv, &mp, d.neq});
        }
        if (!s.run.surface_csv.empty() && (endpoint || s.run.surface_due(step)))
            surfaces.sample(layout, mp, d, step, time);
    };
    auto transfer = [&](restart::Frame& f, bool load, bool history = false) {
        transfer3d(f, cp.layout.count(), load, history, d, fg, m, ov, time, step);
    };
    reliability::RunControl control(s.run, s.t_end, s.max_steps, cp.current.step, cp.current.time);
#ifdef __CUDACC__
    std::string chem_preview, cfl_preview;
#endif
    if (!mem.plan) {
        if (!s.run.load.empty()) {
            transfer(cp.current, true);
        }
        if (!s.run.load.empty() || s.run.conservation) diagnostics3d(o, m, mp, mem, d, step, time, false);
#ifdef __CUDACC__
        if (s.run.cfl_preview) {
            gpu::preview_cfl(cfl_preview, o, d, m, step, time, false);
            if (o.ov.enabled) gpu::preview_cfl(cfl_preview, o, fg, ov.fg, step, time, true);
        }
        if (const double trial = s.run.chem_preview_dt) {
            const double dy = mesh_displacement(s, time);
            auto preview = [&](const char* name, const Mesh3D& grid, const auto& state) {
                reliability::chem_preview::scan(chem_preview, name, step, trial, grid.ncells,
                    ChemPreview3D{state.base.u, state.tv, state.iblank, state.neq}, [&](int i) {
                        return reliability::chem_preview::Location{grid.xc[i], grid.yc[i]+dy, grid.zc[i]};
                    });
            };
            preview("bg", m, d);
            if (o.ov.enabled) preview("fg", ov.fg, fg);
        }
#endif
        sample();
        if (control.running() && !s.run.load.empty()) transfer(cp.previous, true);
    }
    const int first = step;
    size_t cells = size_t(m.ncells) + ov.fg.ncells;
#ifdef __CUDACC__
    output::SnapshotBuffer<true> snapshots;
    const auto snapshot_bytes = s.write_fields() ? snapshots.bytes(largest_grid, s.full_out) : 0;
    if (!mem.plan && snapshot_bytes) snapshots.open(largest_grid, s.full_out);
    gpu::Runner runner(mem, o, d, fg, to_fg, to_bg, nfg, nbg, time, step);
    reliability::Performance perf("odw3d_gpu", cells,
                                  initial_bytes + snapshot_bytes +
                                  reliability::heat_cuda::History::bytes(s.run, largest_grid) +
                                  reliability::chem_preview::bytes(s.run.chem_preview_dt, largest_grid) +
                                  reliability::cfl_preview::bytes(s.run.cfl_preview, largest_grid) +
                                  (s.run.cfl_preview ? sizeof(gpu::Control) : 0) +
                                  mem.bytes + points.bytes() + reliability::History::bytes(s.run, m.ncells));
    perf.chem_preview = std::move(chem_preview);
    perf.cfl_preview = std::move(cfl_preview);
    std::cout << "CUDA solver buffers (bytes)=" << perf.bytes << std::endl;
#else
    size_t bytes = mem.bytes + host_bytes3d(m, ov, layout, s, vt);
    if (!s.run.load.empty() || !s.run.save.empty()) bytes += 2 * cp.layout.count() * sizeof(double);
    reliability::Performance perf("odw3d_cpu", cells,
                                  bytes + points.bytes() + reliability::History::bytes(s.run, m.ncells));
    std::cout << "OpenMP threads=" << omp_get_max_threads() << std::endl;
#endif
    perf.meshes = std::move(meshes);
    if (mem.plan) {
        perf.preflight();
        return 0;
    }
    auto checkpoint = [&] {
        transfer(cp.current, false);
#ifdef __CUDACC__
        if (step > first) {
            cp.previous.time = runner.last.previous;
            cp.previous.step = step - 1;
            transfer(cp.previous, false, true);
        }
#else
        complete_peak3d(cp.current, cp.layout, mp);
#endif
        cp.save(s.run.save);
    };
    using Clock = std::chrono::steady_clock;
    double next_snap = s.snap_interval > 0 ? s.snap_interval : s.t_end;
    if (s.snap_interval > 0 && !s.run.init_only)
        while (next_snap <= time) {
            next_snap += s.snap_interval;
            ++snap;
        }
    auto write_snapshot = [&](const string& suffix, bool summary) {
        s.check_snapshot(s.out_prefix, suffix, o.ov.enabled);
        output::Tecplot dat(s.tecplot, s.out_prefix + suffix, time);
        auto zone = [&](const Mesh3D& mesh, const Step& state, bool foreground) {
            const auto* mask = o.ov.enabled ? (foreground ? &ov.fg_iblank : &ov.bg_iblank) : nullptr;
#ifdef __CUDACC__
            snapshot(mesh, s, state, time, step, s.out_prefix + (foreground ? "_fg" : "") + suffix,
                     dat, mask, foreground, heat.field(mesh.ncells, point_view(), heat_grid(state, foreground)),
                     foreground ? fg_snapshot : bg_snapshot, snapshots, perf.snapshots);
#else
            snapshot(mesh, mp, s, mem, state, time, step, s.out_prefix + (foreground ? "_fg" : "") + suffix,
                     dat, mask, foreground, !foreground && summary ? &layout : nullptr);
#endif
        };
        zone(m, d, false);
        if (o.ov.enabled) zone(ov.fg, fg, true);
        dat.close();
    };
    if (s.run.init_only && s.write_fields()) write_snapshot("_init", false);
    const auto wall_start = Clock::now();
    long long ov_substeps = 0;
    const bool show_patches = m.named || o.patch_stats || !o.patches.specs.empty() || s.run.conservation;
    // 终止时间和步数上限先到即停，单步不越过下一快照时刻。
    while (control.running()) {
        auto begin = Clock::now();
        double stop = std::min(next_snap, s.t_end);
#ifdef __CUDACC__
        int stop_step = std::min(s.max_steps ? s.max_steps : INT_MAX, s.run.next_event(step));
        if (control.controlled()) stop_step = step + std::min(runner.batch, stop_step - step);
        auto progress = runner.advance(stop, stop_step);
        step = progress.steps;
        time = progress.time;
        retries = progress.retries;
        ov_substeps = progress.substeps;
#else
        if (!s.run.save.empty()) transfer(cp.previous, false);
        double end = advance_grid(mem, d, m, o, time, stop, retries, step);
        if (o.ov.enabled) {
            overset3d_interp_bg_to_fg(d, fg, to_fg, nfg);
            // 前景从本步起点分步追到背景终点，然后把接收区状态传回背景。
            for (double t = time; t < end; ++ov_substeps)
                t = advance_grid(mem, fg, ov.fg, o, t, end, retries, step);
            overset3d_interp_fg_to_bg(fg, d, to_bg, nbg);
        }
        time = end;
        ++step;
#endif
        ms += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        control.accepted(step, time, wall_start);
        bool final_step = !control.running();
        if (final_step || s.run.sample_due(step)) sample(final_step);
        if (!final_step && cp.due(s.run, step)) checkpoint();
        // 背景与前景共用同一快照时间，VTK 分开写，Tecplot 追加区域。
        if (time >= next_snap || final_step) {
            next_snap += s.snap_interval;
            if (s.write_fields()) {
                const auto suffix = o.ov.enabled ? "_snap" + std::to_string(++snap) : "_" + std::to_string(step);
                write_snapshot(suffix, final_step && show_patches && !surfaces.enabled());
            }
        }
    }
    if (surfaces.enabled()) {
        surfaces.sample(layout, mp, d, step, time);
        surfaces.report(show_patches);
    }
#ifndef __CUDACC__
    else if ((step == first || !s.write_fields()) && show_patches) {
        vector<State> state(m.ncells);
        vector<double> hints(m.ncells);
        mem.download(state.data(), d.base.u, m.ncells);
        mem.download(hints.data(), d.tv, m.ncells);
        patch_summary(m, layout, s, mp, d.inlet, time, state, hints);
    }
#endif
    const double wall_s = std::chrono::duration<double>(Clock::now() - wall_start).count();
    if (s.run.conservation || (!surfaces.enabled() && (o.forces || !o.probes.empty())))
        diagnostics3d(o, m, mp, mem, d, step, time, true);
    if (!s.run.save.empty()) checkpoint();
#ifdef __CUDACC__
    perf.chemistry = {s.run.chem_budget, runner.last.counts, s.reactions() && NR > 0};
#endif
    perf.write(s.run.perf, step - first, time, wall_s,
               double(step - first) * m.ncells + double(ov_substeps) * ov.fg.ncells, control, step);
    std::cout << std::setprecision(10) << "steps=" << step << " retries=" << retries
              << " ms/step=" << (step > first ? ms / (step - first) : 0.);
    if (o.ov.enabled)
        std::cout << " ov_substeps=" << ov_substeps;
#ifdef __CUDACC__
    size_t free, total;
    checked(cudaMemGetInfo(&free, &total));
    std::cout << " VRAM_buffers_MiB=" << perf.bytes / 1048576.
              << " device_used_MiB=" << (total - free) / 1048576.;
#endif
    std::cout << std::endl;
    return 0;
}
// 两个三维程序共用帮助和异常处理，帮助分支无需网格或 CUDA 设备。
inline int run(int argc, char** argv) {
    if (argc > 1 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h"))
        return odw2d::print_help(argv[0], true);
    try {
#ifdef __CUDACC__
        if (reliability::list_gpus(argc, argv)) return 0;
#endif
        return solve(parse(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "odw3d: " << e.what() << std::endl;
        return 1;
    }
}
} // namespace odw3d
