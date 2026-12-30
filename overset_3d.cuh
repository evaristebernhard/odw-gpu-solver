// 三维重叠网格连接与双向插值，适用于生成或导入的背景网格。
// 输入前景原点、尺寸、间距和转角，生成绕 z 轴旋转的六面体网格。
// 背景向前景供值时，按距离倒数加权邻近的活动单元。
// 前景向背景回填时，在局部坐标中作八点三线性插值。
// 连接表可重复使用，交换量包括守恒量、Tv 和可选的 SST 变量。
#pragma once
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif
#include "flux_hllc_3d_unstruct.cuh"

namespace odw3d {

// lz 为 -1 时沿用背景展向长度，前景起点仍由 origin.z 指定。
struct Overset3DConfig {
    bool enabled = false;
    Vec origin{0.0010, 0.0002, 0.0};
    double lx = 0.0025, ly = 0.0012, lz = -1., dx = 30e-6, alpha = 15.;
    int nz = 0;
};

// 当前连接算法将被覆盖的背景单元标为 Fringe，由前景回填。
enum Iblank3D { Hole = 0, Active = 1, Fringe = 2 };

// Compact rows are only allocated and launched for receptors.
// 每行对应一个接收单元，索引和权重均指向另一套网格。
template <int N> struct Donors3D {
    int receptor, idx[N];
    double w[N];
};

namespace overset_detail {
inline Vec center(const Mesh3D& m, int i) { return {m.xc[i], m.yc[i], m.zc[i]}; }

// Collision-free uniform spatial hash with linked lists of active cells.
// Limit the directory size even for sparse or highly anisotropic meshes.
// 将活动背景单元按空间分箱，逐层扩大搜索范围，选出最近的四个供体。
class SpatialHash {
    const Mesh3D& m;
    vector<int> head, next;
    double h, low[3];
    int dim[3];
    int bin(double x, int a) const {
        return int(std::clamp((x - low[a]) / h, 0., double(dim[a] - 1)));
    }
    int key(int i, int j, int k) const { return i + dim[0] * (j + dim[1] * k); }

  public:
    SpatialHash(const Mesh3D& bg, const vector<int>& flags) : m(bg), next(bg.ncells, -1) {
        double span[3];
        int a = 0;
        for (auto v : {&m.xc, &m.yc, &m.zc}) {
            auto bounds = std::minmax_element(v->begin(), v->end());
            low[a] = *bounds.first;
            span[a++] = *bounds.second - *bounds.first;
        }
        h = std::cbrt(std::accumulate(m.V.begin(), m.V.end(), 0.) / m.ncells);
        mesh_detail::require(h > 0 && std::isfinite(h), "invalid background cell volumes");
        for (;;) {
            double bins = 1;
            for (int j = 0; j < 3; ++j)
                bins *= 1 + floor(span[j] / h);
            if (bins <= std::min(8. * m.ncells, double(INT_MAX))) {
                for (int j = 0; j < 3; ++j)
                    dim[j] = 1 + int(floor(span[j] / h));
                head.assign(int(bins), -1);
                break;
            }
            h *= 2.;
        }
        for (int c = 0; c < m.ncells; ++c) {
            if (flags[c] != Active)
                continue;
            int b = key(bin(m.xc[c], 0), bin(m.yc[c], 1), bin(m.zc[c], 2));
            next[c] = head[b];
            head[b] = c;
        }
    }

  private:
    using Candidate = std::pair<double, int>;
    using Candidates = std::array<Candidate, 4>;
    void search(Vec p, Candidates& best) const {
        int b[3] = {bin(p.x, 0), bin(p.y, 1), bin(p.z, 2)};
        // Visit successive shells until no unvisited bin can beat donor four.
        for (int previous = -1, r = 0;; previous = r, r = 2 * r + 1) {
            int lo[3], hi[3];
            double bound = 1e300;
            for (int a = 0; a < 3; ++a) {
                lo[a] = std::max(0, b[a] - r);
                hi[a] = b[a] + std::min(dim[a] - 1 - b[a], r);
                if (lo[a] > 0)
                    bound = std::min(bound, p.axis(a) - (low[a] + lo[a] * h));
                if (hi[a] + 1 < dim[a])
                    bound = std::min(bound, low[a] + (hi[a] + 1) * h - p.axis(a));
            }
            for (int k = lo[2]; k <= hi[2]; ++k)
                for (int j = lo[1]; j <= hi[1]; ++j)
                    for (int i = lo[0]; i <= hi[0]; ++i) {
                        if (std::max({abs(i - b[0]), abs(j - b[1]), abs(k - b[2])}) <= previous)
                            continue;
                        for (int c = head[key(i, j, k)]; c >= 0; c = next[c]) {
                            Vec d = center(m, c) - p;
                            Candidate item{dot(d, d), c};
                            if (item < best.back()) {
                                int slot = 3;
                                if (m.span.enabled())
                                    for (int t = 0; t < 3; ++t)
                                        if (best[t].second == c) slot = t;
                                if (item >= best[slot]) continue;
                                best[slot] = item;
                                for (int t = slot; t > 0 && best[t] < best[t - 1]; --t)
                                    std::swap(best[t], best[t - 1]);
                            }
                        }
                    }
            if (bound == 1e300 || bound * bound > best.back().first)
                break;
        }
    }

  public:
    Donors3D<4> nearest(Vec p, int receptor) const {
        Candidates best;
        best.fill({1e300, -1});
        search(p, best);
        if (m.span.enabled()) {
            // Keep the closest image of each distinct donor. Searching the
            // two adjacent images suffices for a full-span foreground.
            const double period = m.span.high-m.span.low;
            if (p.z-m.span.low <= sqrt(best.back().first)) search({p.x, p.y, p.z+period}, best);
            if (m.span.high-p.z <= sqrt(best.back().first)) search({p.x, p.y, p.z-period}, best);
        }
        mesh_detail::require(best[0].second >= 0, "overset needs active background donors");
        Donors3D<4> row{};
        row.receptor = receptor;
        double sum = 0.;
        for (int t = 0; t < 4; ++t) {
            // 接收点与供体重合时只取该点，避免距离倒数发散。
            // Unused slots on tiny meshes must still hold a valid index.
            row.idx[t] = best[t].second < 0 ? best[0].second : best[t].second;
            if (best[0].first == 0.)
                row.w[t] = t == 0 ? 1. : 0.;
            else if (best[t].second >= 0)
                row.w[t] = 1. / sqrt(best[t].first);
            sum += row.w[t];
        }
        for (double& w : row.w)
            w /= sum;
        return row;
    }
};

// 局部坐标按三向间距归一化，插值基准为单元中心。
struct Box {
    Vec origin;
    double cs, sn, dx, dy, dz;
    int nx, ny, nz;
    Vec rotate(Vec p) const { return {cs * p.x - sn * p.y, sn * p.x + cs * p.y, p.z}; }
    Vec local(Vec p) const {
        Vec d = p - origin;
        return {(cs * d.x + sn * d.y) / dx, (cs * d.y - sn * d.x) / dy, d.z / dz};
    }
    Donors3D<8> trilinear(Vec p, int receptor, bool periodic = false) const {
        Donors3D<8> row{};
        row.receptor = receptor;
        // Wrap the two end-centre intervals only on a periodic grid.
        double z = periodic ? p.z - 0.5 : std::clamp(p.z - 0.5, 0., double(nz - 1));
        int i = int(p.x - 0.5), j = int(p.y - 0.5), k = int(floor(z));
        double a = p.x - 0.5 - i, b = p.y - 0.5 - j, c = z - k;
        for (int t = 0; t < 8; ++t) {
            int x = i + (t & 1), y = j + ((t >> 1) & 1), l = k + (t >> 2);
            if (periodic) l = l < 0 ? nz-1 : l == nz ? 0 : l;
            else l = std::min(l, nz-1);
            row.idx[t] = x + nx * (y + ny * l);
            row.w[t] = (t & 1 ? a : 1 - a) * (t & 2 ? b : 1 - b) * (t & 4 ? c : 1 - c);
        }
        return row;
    }
};
} // namespace overset_detail

// 前景网格、双向接收标记和供体映射在初始化时一次建好。
struct Overset3D {
    Mesh3D fg;
    vector<int> bg_iblank, fg_iblank;
    vector<Donors3D<4>> fg_donors;
    vector<Donors3D<8>> bg_donors;

    // 先旋转节点和面矢量，再用背景物理壁面重算前景壁距。
    void build(const Overset3DConfig& cfg, const Mesh3D& bg, int background_nz,
               const mesh_detail::Walls& walls) {
        using namespace overset_detail;
        auto bounds = std::minmax_element(bg.points.begin(), bg.points.end(),
                                         [](Vec a, Vec b) { return a.z < b.z; });
        double lz = cfg.lz == -1. ? bounds.second->z - bounds.first->z : cfg.lz;
        mesh_detail::require(cfg.dx > 0 && lz > 0, "ov_dx must be positive and ov_lz positive or -1");
        if (bg.span.enabled()) {
            const double span = bg.span.high-bg.span.low;
            mesh_detail::require(fabs(lz-span) <= 1.e-12*span && fabs(cfg.origin.z-bg.span.low) <= 1.e-12*span,
                                 "--periodic_z requires equal background and foreground z bounds");
        }
        auto count = [&](double length, int minimum) {
            // Keep decimal half-cell ties (e.g. 2.5 mm / 40 um) rounding up.
            double n = std::round(std::nextafter(length / cfg.dx, INFINITY));
            mesh_detail::require(n >= minimum && n < INT_MAX, "invalid overset dimensions");
            return int(n);
        };
        int nx = count(cfg.lx, 3), ny = count(cfg.ly, 3);
        int nz = cfg.nz ? cfg.nz : background_nz;
        if (!nz)
            nz = std::max(2, count(lz, 0));
        double angle = std::remainder(cfg.alpha, 360.) * (3.14159265358979323846 / 180.);
        Box box{cfg.origin, cos(angle), sin(angle), cfg.lx / nx, cfg.ly / ny, lz / nz, nx, ny, nz};
        fg = make_mesh_3d(nx, ny, nz, cfg.lx, cfg.ly, lz, false, false);
        for (Vec& p : fg.points)
            p = box.origin + box.rotate(p);
        for (int f = 0; f < fg.nfaces; ++f) {
            Vec x = box.origin + box.rotate({fg.xf[f], fg.yf[f], fg.zf[f]});
            Vec s = box.rotate({fg.Sfx[f], fg.Sfy[f], fg.Sfz[f]});
            fg.xf[f] = x.x;
            fg.yf[f] = x.y;
            fg.zf[f] = x.z;
            fg.Sfx[f] = s.x;
            fg.Sfy[f] = s.y;
            // 前景侧面在插值带外取零法向梯度，展向端面仍保持对称。
            // Zero normal gradient outside the imposed x-y fringe. Keep z symmetry.
            if (fg.neighbour[f] < 0 && fg.bc_type[f] != Symmetry)
                fg.bc_type[f] = Outflow;
        }
        bg_iblank.assign(bg.ncells, Active);
        bg_donors.clear();
        for (int c = 0; c < bg.ncells; ++c) {
            Vec p = box.local(center(bg, c));
            if (p.x >= 1 && p.x <= nx - 1 && p.y >= 1 && p.y <= ny - 1 && p.z >= 0 && p.z <= nz) {
                bg_iblank[c] = Fringe;
                bg_donors.push_back(box.trilinear(p, c, bg.span.enabled()));
            }
        }
        SpatialHash hash(bg, bg_iblank);
        fg_iblank.assign(fg.ncells, Active);
        fg_donors.clear();
        for (int c = 0; c < fg.ncells; ++c) {
            Vec p = box.origin + box.rotate(center(fg, c));
            fg.xc[c] = p.x;
            fg.yc[c] = p.y;
            fg.zc[c] = p.z;
            fg.y_wall[c] = walls.tree.empty() ? 1e15
                                              : sqrt(walls.query(int(walls.tree.size()) - 1, p, 1e300));
            int i = c % nx, j = (c / nx) % ny;
            if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1) {
                fg_iblank[c] = Fringe;
                fg_donors.push_back(hash.nearest(p, c));
            }
        }
    }
};

// 交换时只传递流场、湍流守恒量和振动温度的数组地址。
struct OversetFields {
    State* u;
    Pair* kw;
    double* tv;
};

// 同一组权重作用于所有分量，未启用 SST 时跳过湍流数组。
template <int N>
ODW_HD void interpolate3d(const Donors3D<N>& row, OversetFields src, OversetFields dst, bool sst) {
    State u{};
    Pair kw{};
    double tv = 0.;
    for (int j = 0; j < N; ++j) {
        int c = row.idx[j];
        double w = row.w[j];
        for (int v = 0; v < NVAR3D; ++v)
            u.u[v] += w * src.u[c].u[v];
        tv += w * src.tv[c];
        if (sst) {
            kw.k += w * src.kw[c].k;
            kw.w += w * src.kw[c].w;
        }
    }
    int i = row.receptor;
    dst.u[i] = u;
    dst.tv[i] = tv;
    if (sst)
        dst.kw[i] = kw;
}
#ifdef __CUDACC__
// 一个线程处理一行插值表，写入唯一的接收单元。
template <int N>
__global__ void interpolate3d_kernel(const Donors3D<N>* rows, int n, OversetFields src,
                                     OversetFields dst, bool sst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        interpolate3d(rows[i], src, dst, sst);
}
#endif
// 按后端选择 CUDA 核或 OpenMP 循环，两者共用插值公式。
template <int N>
inline void exchange3d(const Donors3D<N>* rows, int n, OversetFields src, OversetFields dst, bool sst) {
    if (!n)
        return;
#ifdef __CUDACC__
    interpolate3d_kernel<<<(n + 127) / 128, 128>>>(rows, n, src, dst, sst);
    auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
#else
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i)
        interpolate3d(rows[i], src, dst, sst);
#endif
}
} // namespace odw3d
