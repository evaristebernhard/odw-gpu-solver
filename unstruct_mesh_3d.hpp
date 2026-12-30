// 三维非结构网格的生成、导入、几何预处理和 VTK 输出。
// 输入可为规则分块尺寸、Gmsh 2.2 文本或 OpenFOAM polyMesh 目录。
// 按共享面建立单元邻接关系，保存面方向、边界类型和节点连接表。
// 用有向面积与体积积分求面心、形心、体积和单元特征长度。
// 输出 Mesh3D，供通量重构、壁距查询、重叠网格和快照共用。
#pragma once
#include "mech_data.cuh"
#include "tecplot_writer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace odw3d {
using std::string;
using std::vector;

// 几何计算采用双精度三维向量，axis 按坐标轴序号取分量。
struct Vec {
    double x, y, z;
    ODW_HD Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    ODW_HD Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    ODW_HD Vec operator*(double a) const { return {x * a, y * a, z * a}; }
    ODW_HD double axis(int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
ODW_HD double dot(Vec a, Vec b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
ODW_HD double norm(Vec a) {
    return sqrt(dot(a, a));
}
ODW_HD Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// 边界枚举从 Slip 起均为不可穿透面，通量计算依赖这个顺序。
enum Boundary { Internal, Inflow, Outflow, PressureOutlet, Slip, NoSlip, Symmetry };
// Shared spanwise faces are last. Their owner is at the upper end, and
// their neighbour is the translated image of a cell at the lower end.
struct PeriodicSpan {
    int first = INT_MAX;
    double low = 0., high = 0.;
    bool enabled() const { return first != INT_MAX; }
    ODW_HD double dz(int face, double owner, double neighbour) const {
        return face < first ? neighbour-owner : (high-owner)+(neighbour-low);
    }
};
// 每个面只存一次，单元通过偏移表查面号和相对该单元的方向符号。
struct Mesh3D {
    int ncells = 0, nfaces = 0;
    vector<Vec> points;
    vector<double> V, xc, yc, zc, y_wall, h_min;
    vector<int> cell_face_off, cell_face_idx, cell_face_sign;
    vector<int> face_off{0}, face_nodes;
    vector<int> vtk_cell_types, vtk_conn, vtk_off{0};
    vector<int> owner, neighbour, bc_type, patch;
    vector<string> patch_names;
    bool named = false;
    Vec normal(int f) const { return Vec{Sfx[f], Sfy[f], Sfz[f]} * (1. / Sf[f]); }
    vector<double> Sfx, Sfy, Sfz, Sf, xf, yf, zf;
    PeriodicSpan span;
};

namespace mesh_detail {
using Polygon = vector<int>;
using Overrides = std::map<string, int>;
inline void require(bool ok, const string& why) {
    if (!ok)
        throw std::runtime_error("mesh: " + why);
}
inline int size32(size_t n) {
    require(n <= INT_MAX, "32-bit mesh index overflow");
    return int(n);
}
inline string lower(string s) {
    for (char& c : s)
        c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
// 先识别边界名称及类型，显式滑移设置优先于通用壁面选项。
inline int classify(string name, string type, bool noslip) {
    name = lower(name);
    type = lower(type);
    auto has = [&](const char* word) { return name.find(word) != string::npos; };
    if (type == "empty" || type.find("symmetry") == 0 || has("sym") || has("front") || has("back"))
        return Symmetry;
    if (has("noslip") || has("no_slip"))
        return NoSlip;
    if (has("slip"))
        return Slip;
    if (type == "wall" || has("wall") || has("wedge") || has("bottom"))
        return noslip ? NoSlip : Slip;
    if (has("inlet") || has("inflow") || has("top") || has("left"))
        return Inflow;
    if (has("outlet") || has("outflow") || has("right"))
        return Outflow;
    return -1;
}
// 未命名面按外法向主分量判别，左和上为入口，右为出口，下为壁面，展向对称。
inline int by_normal(Vec n, bool noslip) {
    if (fabs(n.z) > std::max(fabs(n.y), fabs(n.x)))
        return Symmetry;
    if (fabs(n.x) > fabs(n.y))
        return n.x < 0 ? Inflow : Outflow;
    return n.y > 0 ? Inflow : (noslip ? NoSlip : Slip);
}

// Nearest point on a triangulated wall. Hierarchical bounds keep imported
// meshes from requiring a full boundary scan per cell.
// 以壁面三角形为基本单元，计算给定点到其最近点的距离。
struct Triangle {
    Vec a, b, c;
    double distance2(Vec p) const {
        Vec n = cross(b - a, c - a);
        double best = 1e300;
        bool inside = true;
        auto edge = [&](Vec u, Vec v) {
            Vec e = v - u, d = p - u;
            if (dot(cross(e, d), n) < 0)
                inside = false;
            Vec r = d - e * std::clamp(dot(e, d) / dot(e, e), 0., 1.);
            best = std::min(best, dot(r, r));
        };
        edge(a, b);
        edge(b, c);
        edge(c, a);
        double h = dot(p - a, n);
        return inside ? h * h / dot(n, n) : best;
    }
};
// 用包围盒树排除不可能更近的壁面，供 SST 查询壁距。
struct Walls {
    // 每个节点保存空间范围和子树或三角形区间。
    struct Box {
        double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
        int begin, end, left = -1, right = -1;
        double distance2(Vec p) const {
            double d = 0;
            for (int i = 0; i < 3; ++i) {
                double r = p.axis(i) - std::clamp(p.axis(i), lo[i], hi[i]);
                d += r * r;
            }
            return d;
        }
    };
    vector<Triangle> tri;
    vector<Box> tree;
    int build(int l, int r) {
        Box b;
        b.begin = l;
        b.end = r;
        for (int i = l; i < r; ++i)
            for (Vec p : {tri[i].a, tri[i].b, tri[i].c})
                for (int k = 0; k < 3; ++k) {
                    b.lo[k] = std::min(b.lo[k], p.axis(k));
                    b.hi[k] = std::max(b.hi[k], p.axis(k));
                }
        if (r - l > 8) {
            int axis = 0, mid = l + (r - l) / 2;
            for (int k = 1; k < 3; ++k)
                if (b.hi[k] - b.lo[k] > b.hi[axis] - b.lo[axis])
                    axis = k;
            std::nth_element(tri.begin() + l, tri.begin() + mid, tri.begin() + r,
                             [=](const Triangle& a, const Triangle& b) {
                                 return (a.a + a.b + a.c).axis(axis) < (b.a + b.b + b.c).axis(axis);
                             });
            b.left = build(l, mid);
            b.right = build(mid, r);
        }
        tree.push_back(b);
        return size32(tree.size()) - 1;
    }
    double query(int id, Vec p, double best) const {
        const auto& b = tree[id];
        if (b.distance2(p) >= best)
            return best;
        if (b.left < 0) {
            for (int i = b.begin; i < b.end; ++i)
                best = std::min(best, tri[i].distance2(p));
            return best;
        }
        int l = b.left, r = b.right;
        if (tree[l].distance2(p) > tree[r].distance2(p))
            std::swap(l, r);
        return query(r, p, query(l, p, best));
    }
};

// 不同网格来源共用面登记、几何积分和拓扑检查。
struct Builder {
    Mesh3D m;
    vector<Polygon> faces;
    std::map<Polygon, int> ids;
    std::map<string, int> patches;
    int patch(const string& name) {
        auto entry = patches.emplace(name, size32(m.patch_names.size()));
        if (entry.second) m.patch_names.push_back(name);
        return entry.first->second;
    }
    bool noslip;
    explicit Builder(bool wall) : noslip(wall) {}
    Vec point(int i) const { return m.points.at(i); }
    // 共享面的两次登记分别确定 owner 和 neighbour。
    void add_face(Polygon v, int cell) {
        Polygon key = v;
        std::sort(key.begin(), key.end());
        auto it = ids.emplace(std::move(key), size32(faces.size()));
        if (it.second) {
            faces.push_back(std::move(v));
            m.owner.push_back(cell);
            m.neighbour.push_back(-1);
            m.bc_type.push_back(-1);
            m.patch.push_back(-1);
        } else {
            int f = it.first->second;
            require(m.neighbour[f] < 0 && m.owner[f] != cell, "non-manifold face");
            m.neighbour[f] = cell;
            m.bc_type[f] = Internal;
        }
    }
    // Gmsh first-order volume element numbering, outward cyclic face order.
    // 按单元类型拆成朝外的有向面，节点绕序决定面积矢量方向。
    void add_cell(int kind, Polygon v, bool strict = false) {
        static const vector<Polygon> templates[] = {
            {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}},
            {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}},
            {{0, 2, 1}, {3, 4, 5}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}},
            {{0, 3, 2, 1}, {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}}};
        static const int vtk[] = {10, 12, 13, 14};
        int j = (kind == 4 || kind == 6) ? 2 : 3;
        Vec a = point(v[0]);
        double det = dot(cross(point(v[1]) - a, point(v[j]) - a), point(v[j + 1]) - a);
        if (strict) require(det > 0, "non-positive volume or inverted element in cell " + std::to_string(m.ncells));
        require(det != 0, "degenerate volume element");
        if (det < 0) {
            std::swap(v[1], v[j]);
            if (kind == 5)
                std::swap(v[5], v[7]);
            if (kind == 6)
                std::swap(v[4], v[5]);
        }
        for (auto face : templates[kind - 4]) {
            for (int& id : face)
                id = v[id];
            add_face(std::move(face), m.ncells);
        }
        // VTK_WEDGE uses the opposite triangle winding from Gmsh prisms.
        // Only reorder the output connectivity, after constructing the faces.
        if (kind == 6) {
            std::swap(v[1], v[2]);
            std::swap(v[4], v[5]);
        }
        m.vtk_cell_types.push_back(vtk[kind - 4]);
        m.vtk_conn.insert(m.vtk_conn.end(), v.begin(), v.end());
        m.vtk_off.push_back(size32(m.vtk_conn.size()));
        ++m.ncells;
    }

    // 汇总面几何，构造单元到面的压缩邻接表，再计算体积和形心。
    Mesh3D finish(bool poly = false, Walls* physical_walls = nullptr, const Overrides& overrides = {}) {
        ids.clear();
        const int n = m.ncells, nf = m.nfaces = size32(faces.size());
        require(n > 0 && nf > 0 && nf < INT_MAX / 2, "invalid mesh size");
        m.cell_face_off.assign(n + 1, 0);
        Walls walls;
        for (int f = 0; f < nf; ++f) {
            const auto& v = faces[f];
            m.face_nodes.insert(m.face_nodes.end(), v.begin(), v.end());
            m.face_off.push_back(size32(m.face_nodes.size()));
            int l = m.owner[f], r = m.neighbour[f];
            require(l >= 0 && l < n && r >= -1 && r < n && l != r && v.size() >= 3, "invalid face");
            ++m.cell_face_off[l + 1];
            if (r >= 0)
                ++m.cell_face_off[r + 1];
            Vec a = point(v[0]), s{}, moment{};
            // Signed projected triangle areas handle concave planar polygons.
            for (size_t i = 2; i < v.size(); ++i)
                s = s + cross(point(v[i - 1]) - a, point(v[i]) - a) * 0.5;
            double area = norm(s);
            require(area > 0 && std::isfinite(area), "degenerate face");
            if (r < 0) {
                if (m.bc_type[f] < 0) m.bc_type[f] = by_normal(s, noslip);
                if (m.patch[f] < 0) {
                    int bc = m.bc_type[f];
                    m.patch[f] = patch(bc == Inflow ? (s.y > fabs(s.x) ? "top" : "inlet")
                                       : bc == Outflow ? "outlet" : bc == Symmetry ? "sym" : "wall");
                } else m.named = true;
                auto it = overrides.find(m.patch_names[m.patch[f]]);
                if (it != overrides.end()) m.bc_type[f] = it->second;
            }
            for (size_t i = 2; i < v.size(); ++i) {
                Vec b = point(v[i - 1]), c = point(v[i]), t = cross(b - a, c - a);
                moment = moment + (a + b + c) * (dot(s, t) / (6 * area * area));
                if ((m.bc_type[f] == Slip || m.bc_type[f] == NoSlip) && dot(t, t) > 0)
                    walls.tri.push_back({a, b, c});
            }
            m.Sfx.push_back(s.x);
            m.Sfy.push_back(s.y);
            m.Sfz.push_back(s.z);
            m.Sf.push_back(area);
            m.xf.push_back(moment.x);
            m.yf.push_back(moment.y);
            m.zf.push_back(moment.z);
        }
        for (const auto& entry : overrides)
            require(patches.count(entry.first), "unknown boundary patch " + entry.first);
        std::partial_sum(m.cell_face_off.begin(), m.cell_face_off.end(), m.cell_face_off.begin());
        auto cursor = m.cell_face_off;
        m.cell_face_idx.resize(cursor.back());
        m.cell_face_sign.resize(cursor.back());
        for (int f = 0; f < nf; ++f)
            // 同一内面对 owner 取正号，对 neighbour 取负号。
            for (int sign : {1, -1}) {
                int c = sign == 1 ? m.owner[f] : m.neighbour[f];
                if (c < 0)
                    continue;
                int k = cursor[c]++;
                m.cell_face_idx[k] = f;
                m.cell_face_sign[k] = sign;
            }
        int root = walls.tri.empty() ? -1 : walls.build(0, size32(walls.tri.size()));
        for (int c = 0; c < n; ++c) {
            int start = m.cell_face_off[c], stop = m.cell_face_off[c + 1];
            require(stop - start >= 4, "incomplete cell " + std::to_string(c));
            Vec ref = point(faces[m.cell_face_idx[start]][0]), moment{}, closure{};
            double vol = 0, surface = 0, largest = 0;
            // VTK_POLYHEDRON stores nFaces followed by outward face streams.
            if (poly) {
                m.vtk_cell_types.push_back(42);
                m.vtk_conn.push_back(stop - start);
            }
            for (int k = start; k < stop; ++k) {
                int f = m.cell_face_idx[k], sign = m.cell_face_sign[k];
                const auto& v = faces[f];
                Vec a = point(v[0]) - ref;
                closure = closure + Vec{m.Sfx[f], m.Sfy[f], m.Sfz[f]} * sign;
                surface += m.Sf[f];
                largest = std::max(largest, m.Sf[f]);
                for (size_t j = 2; j < v.size(); ++j) {
                    Vec b = point(v[j - 1]) - ref, d = point(v[j]) - ref;
                    double dv = sign * dot(a, cross(b, d)) / 6.;
                    vol += dv;
                    moment = moment + (a + b + d) * (dv / 4.);
                }
                if (poly) {
                    m.vtk_conn.push_back(size32(v.size()));
                    if (sign > 0)
                        m.vtk_conn.insert(m.vtk_conn.end(), v.begin(), v.end());
                    else
                        m.vtk_conn.insert(m.vtk_conn.end(), v.rbegin(), v.rend());
                }
            }
            if (poly)
                m.vtk_off.push_back(size32(m.vtk_conn.size()));
            // 正体积和封闭面矢量和是后续有限体积计算的几何前提。
            require(vol > 0 && std::isfinite(vol) && norm(closure) < 1e-9 * surface,
                    "open cell or non-positive cell volume " + std::to_string(c));
            Vec center = ref + moment * (1. / vol);
            m.xc.push_back(center.x);
            m.yc.push_back(center.y);
            m.zc.push_back(center.z);
            m.V.push_back(vol);
            m.h_min.push_back(vol / largest);
            m.y_wall.push_back(root < 0 ? 1e15 : sqrt(walls.query(root, center, 1e300)));
        }
        if (physical_walls)
            *physical_walls = std::move(walls);
        return std::move(m);
    }
};
} // namespace mesh_detail

// 先生成六面体分块，四面体模式再将每块剖分为五个单元。
inline Mesh3D make_mesh_3d(int nx, int ny, int nz, double Lx, double Ly, double Lz, bool tet,
                           bool noslip, mesh_detail::Walls* walls = nullptr,
                           const mesh_detail::Overrides& overrides = {}) {
    using namespace mesh_detail;
    require(nx > 0 && ny > 0 && nz > 0 && Lx > 0 && Ly > 0 && Lz > 0 &&
                (nx + 1.) * (ny + 1.) * (nz + 1.) < INT_MAX &&
                double(nx) * ny * nz * (tet ? 20 : 8) < INT_MAX,
            "invalid dimensions");
    Builder b(noslip);
    auto id = [=](int i, int j, int k) { return i + (nx + 1) * (j + (ny + 1) * k); };
    for (int k = 0; k <= nz; ++k)
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i)
                b.m.points.push_back({Lx * i / nx, Ly * j / ny, Lz * k / nz});
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                int v[8];
                for (int a = 0; a < 8; ++a)
                    v[a] = id(i + (a & 1), j + ((a >> 1) & 1), k + (a >> 2));
                if (!tet)
                    b.add_cell(5, {v[0], v[1], v[3], v[2], v[4], v[5], v[7], v[6]});
                else {
                    // 用全局顶点奇偶性选择对角线，确保相邻块的公共面剖分一致。
                    // The central tet always uses globally even vertices. Every shared
                    // square therefore has the same even-to-even diagonal on both sides.
                    int flip = (i + j + k) & 1;
                    b.add_cell(4, {v[flip], v[3 ^ flip], v[5 ^ flip], v[6 ^ flip]});
                    for (int a : {1, 2, 4, 7}) {
                        int p = a ^ flip;
                        b.add_cell(4, {v[p], v[p ^ 1], v[p ^ 2], v[p ^ 4]});
                    }
                }
            }
    Mesh3D m = b.finish(false, walls, overrides);
    int expected = (tet ? 4 : 2) * (nx * ny + nx * nz + ny * nz);
    require(std::count(m.neighbour.begin(), m.neighbour.end(), -1) == expected,
            "nonconformal subdivision");
    return m;
}

// 从 Gmsh 读取一阶体单元，用物理组名称为边界面赋值。
inline Mesh3D read_gmsh_3d(const string& path, bool noslip,
                           mesh_detail::Walls* walls = nullptr,
                           const mesh_detail::Overrides& overrides = {}) {
    using namespace mesh_detail;
    std::ifstream in(path);
    require(in.good(), "cannot open " + path);
    Builder b(noslip);
    std::unordered_map<int, int> nodes;
    std::unordered_map<int, string> groups;
    std::map<Polygon, int> surfaces;
    string s;
    auto expect = [&](const string& token) {
        require(bool(in >> s) && s == token, "expected " + token);
    };
    expect("$MeshFormat");
    expect("2.2");
    expect("0");
    expect("8");
    expect("$EndMeshFormat");
    while (in >> s) {
        int n = 0;
        if (s == "$PhysicalNames") {
            in >> n;
            for (int i = 0; i < n; ++i) {
                int dim, tag;
                string label;
                require(bool(in >> dim >> tag >> std::quoted(label)), "bad physical group");
                if (dim == 2)
                    groups[tag] = label;
            }
            expect("$EndPhysicalNames");
        } else if (s == "$Nodes") {
            in >> n;
            for (int i = 0; i < n; ++i) {
                int tag;
                Vec p;
                require(bool(in >> tag >> p.x >> p.y >> p.z) && nodes.emplace(tag, i).second,
                        "bad node");
                b.m.points.push_back(p);
            }
            expect("$EndNodes");
        } else if (s == "$Elements") {
            in >> n;
            for (int i = 0; i < n; ++i) {
                int tag, kind, nt, group = -1;
                require(bool(in >> tag >> kind >> nt) && nt >= 0, "bad element");
                for (int j = 0; j < nt; ++j) {
                    int t;
                    require(bool(in >> t), "missing tag");
                    if (j == 0)
                        group = t;
                }
                if (kind == 1 || kind == 15) {
                    std::getline(in, s);
                    continue;
                }
                require(kind >= 2 && kind <= 7, "unsupported Gmsh element " + std::to_string(kind));
                const int count[] = {0, 0, 3, 4, 4, 8, 6, 5};
                Polygon v(count[kind]);
                for (int& j : v) {
                    int id;
                    require(bool(in >> id) && nodes.count(id), "missing node");
                    j = nodes.at(id);
                }
                if (kind >= 4)
                    b.add_cell(kind, v);
                else if (groups.count(group)) {
                    std::sort(v.begin(), v.end());
                    surfaces[v] = group;
                }
            }
            expect("$EndElements");
        } else {
            require(s.size() > 1 && s[0] == '$', "unexpected Gmsh section");
            string end = "$End" + s.substr(1);
            while (in >> s && s != end) {
            }
            require(s == end, "truncated section");
        }
    }
    for (const auto& kv : surfaces) {
        auto it = b.ids.find(kv.first);
        require(it != b.ids.end(), "surface does not match a volume face");
        if (b.m.neighbour[it->second] < 0) {
            const auto& name = groups.at(kv.second);
            b.m.patch[it->second] = b.patch(name);
            b.m.bc_type[it->second] = classify(name, "", noslip);
        }
    }
    return b.finish(false, walls, overrides);
}

namespace mesh_detail {
// Tokenize ASCII OpenFOAM lists, including compact forms like 4(0 1 2 3).
// 逐项读取 OpenFOAM 文本列表，兼容无空格的紧凑面定义。
class FoamList {
    std::ifstream in;
    string path;
    static bool delim(int c) { return c == '(' || c == ')' || c == '{' || c == '}' || c == ';'; }

  public:
    int count;
    string token() {
        char c;
        while (in >> c) {
            if (c == '/' && in.peek() == '/') {
                string line;
                std::getline(in, line);
                continue;
            }
            if (c == '/' && in.peek() == '*') {
                in.get();
                while (in.get(c))
                    if (c == '*' && in.peek() == '/') {
                        in.get();
                        break;
                    }
                continue;
            }
            if (c == '"') {
                string s;
                std::getline(in, s, '"');
                return s;
            }
            string s(1, c);
            if (!delim(c))
                while (in.peek() != EOF && !delim(in.peek()) && !std::isspace(in.peek()))
                    s += char(in.get());
            return s;
        }
        throw std::runtime_error("unexpected end of " + path);
    }
    void expect(const string& s) { require(token() == s, "expected " + s + " in " + path); }
    int number() {
        string s = token();
        size_t used = 0;
        int i = std::stoi(s, &used);
        require(i >= 0 && used == s.size(), "invalid label in " + path);
        return i;
    }
    explicit FoamList(const string& file) : in(file), path(file) {
        require(in.good(), "cannot read " + file);
        expect("FoamFile");
        expect("{");
        for (string key = token(); key != "}"; key = token())
            if (key == "format")
                expect("ascii");
        count = number();
        expect("(");
    }
};
} // namespace mesh_detail

// 按 points、faces、owner、neighbour 和 boundary 还原多面体网格。
inline Mesh3D read_polymesh_3d(const string& dir, bool noslip,
                               mesh_detail::Walls* walls = nullptr,
                           const mesh_detail::Overrides& overrides = {}) {
    using namespace mesh_detail;
    Builder b(noslip);
    Mesh3D& m = b.m;
    FoamList pts(dir + "/points"), fs(dir + "/faces"), own(dir + "/owner"), nbr(dir + "/neighbour"),
        bc(dir + "/boundary");
    require(own.count == fs.count && nbr.count <= fs.count, "inconsistent owner/neighbour lists");
    for (int i = 0; i < pts.count; ++i) {
        pts.expect("(");
        m.points.push_back({std::stod(pts.token()), std::stod(pts.token()), std::stod(pts.token())});
        pts.expect(")");
    }
    pts.expect(")");
    for (int f = 0; f < fs.count; ++f) {
        int count = fs.number();
        require(count >= 3 && count <= pts.count, "invalid polygon size");
        Polygon v(count);
        fs.expect("(");
        for (int& id : v)
            id = fs.number();
        fs.expect(")");
        b.faces.push_back(std::move(v));
        int l = own.number(), r = f < nbr.count ? nbr.number() : -1;
        require(std::max(l, r) < fs.count, "invalid cell index");
        m.ncells = std::max(m.ncells, 1 + std::max(l, r));
        m.owner.push_back(l);
        m.neighbour.push_back(r);
        m.bc_type.push_back(r < 0 ? -2 : Internal);
        m.patch.push_back(-1);
    }
    fs.expect(")");
    own.expect(")");
    nbr.expect(")");
    for (int i = 0; i < bc.count; ++i) {
        string name = bc.token(), type;
        bc.expect("{");
        int start = -1, n = -1;
        for (string key = bc.token(); key != "}"; key = bc.token()) {
            if (key == "type")
                type = bc.token();
            else if (key == "startFace")
                start = bc.number();
            else if (key == "nFaces")
                n = bc.number();
            while (bc.token() != ";") {
            }
        }
        require(start >= nbr.count && n >= 0 && start <= fs.count - n, "invalid patch " + name);
        require(type != "processor" && type.find("cyclic") != 0, "unsupported coupled patch " + name);
        // 按面号范围套用边界分组，并检查边界面是否遗漏或重复归属。
        int tag = classify(name, type, noslip);
        for (int f = start; f < start + n; ++f) {
            require(m.bc_type[f] == -2, "overlapping boundary patches");
            m.bc_type[f] = tag;
            m.patch[f] = b.patch(name);
        }
    }
    bc.expect(")");
    require(std::count(m.bc_type.begin(), m.bc_type.end(), -2) == 0, "unassigned boundary faces");
    return b.finish(true, walls, overrides);
}

// 写出节点、连接关系和单元场，网格沿 y 方向的位移只加到输出坐标上。
inline void write_vtk_unstructured_3d(const string& path, const Mesh3D& m,
                                      const odw2d::output::Data& data, double dy) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << std::setprecision(17) << "# vtk DataFile Version 3.0\nODW 3D\nASCII\n"
        << "DATASET UNSTRUCTURED_GRID\nPOINTS " << m.points.size() << " double\n";
    for (Vec p : m.points)
        out << p.x << ' ' << p.y + dy << ' ' << p.z << '\n';
    out << "CELLS " << m.ncells << ' ' << m.ncells + m.vtk_conn.size() << '\n';
    for (int i = 0; i < m.ncells; ++i) {
        out << m.vtk_off[i + 1] - m.vtk_off[i];
        for (int j = m.vtk_off[i]; j < m.vtk_off[i + 1]; ++j)
            out << ' ' << m.vtk_conn[j];
        out << '\n';
    }
    out << "CELL_TYPES " << m.ncells << '\n';
    for (int t : m.vtk_cell_types)
        out << t << '\n';
    out << "CELL_DATA " << m.ncells << '\n';
    for (int i = 0; i < data.count; ++i) {
        out << "SCALARS " << odw2d::output::names[i] << " double 1\nLOOKUP_TABLE default\n";
        for (size_t j = 0; j < data.rows.size(); ++j)
            out << data.rows[j][i] << '\n';
    }
    if (!data.heat.empty()) {
        out << "SCALARS " << odw2d::output::Data::heat_name << " double 1\nLOOKUP_TABLE default\n";
        for (double q : data.heat) out << q << '\n';
    }
    if (data.mask) {
        out << "SCALARS iblank int 1\nLOOKUP_TABLE default\n";
        for (int flag : *data.mask)
            out << flag << '\n';
    }
    out.close();
}
} // namespace odw3d
