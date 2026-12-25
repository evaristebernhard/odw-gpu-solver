// 把三维非结构网格转换为 Tecplot 有限元区域的连接表。
// 输入为原始节点、VTK 连接表、单元类型、形心和体积。
// 纯四面体区域用四节点连接，混合区域用退化的八节点单元。
// 一般多面体先尝试恢复标准单元，否则按面三角形和形心剖分。
// 每个输出单元保留源单元号，便于正确写出单元场和网格标记。
#pragma once
#include "unstruct_mesh_3d.hpp"

namespace odw3d {
// Tecplot uses one element type per zone. Keep the original source index
// when a general polyhedron needs more than one output element.
// 转换只作用于输出网格，不影响求解器中的面拓扑和单元编号。
struct TecplotMesh {
    // source 索引原始场值，nodes 保存绘图单元的节点号。
    struct Element {
        int source;
        std::array<int, 8> nodes;
    };
    vector<Vec> points;
    vector<Element> cells;
    bool tets = true;

    // 重复部分节点以统一八节点连接格式，纯四面体在最后单独整理。
    void add(int source, const vector<int>& v) {
        switch (v.size()) {
        case 4:
            cells.push_back({source, {v[0], v[1], v[2], v[2], v[3], v[3], v[3], v[3]}});
            break;
        case 5:
            cells.push_back({source, {v[0], v[1], v[2], v[3], v[4], v[4], v[4], v[4]}});
            break;
        case 6:
            cells.push_back({source, {v[0], v[1], v[2], v[2], v[3], v[4], v[5], v[5]}});
            break;
        case 8:
            cells.push_back({source, {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]}});
            break;
        default:
            throw std::runtime_error("Unsupported Tecplot element");
        }
        if (v.size() != 4) tets = false;
    }

    // VTK polyhedron faces wind outwards. Reverse the base and follow the
    // upward edges to associate the top vertices with their base vertices.
    // 按三角面和四边形面的数量识别标准单元，再沿侧棱寻找对应顶点。
    bool standard(int c, const vector<vector<int>>& faces) {
        int triangles = 0, quads = 0;
        for (const auto& f : faces) {
            triangles += f.size() == 3;
            quads += f.size() == 4;
        }
        if (triangles + quads != int(faces.size())) return false;
        bool apex = (triangles == 4 && quads <= 1);
        bool prism = (triangles == 2 && quads == 3);
        if (!apex && !prism && !(triangles == 0 && quads == 6)) return false;
        size_t width = (prism || !quads) ? 3 : 4;
        vector<int> base;
        for (const auto& f : faces)
            if (f.size() == width) {
                base.assign(f.rbegin(), f.rend());
                break;
            }
        vector<int> v = base;
        for (int b : base) {
            int top = -1;
            for (const auto& f : faces)
                for (size_t j = 0; j < f.size(); ++j) {
                    if (f[j] != b) continue;
                    int a = f[(j + 1) % f.size()];
                    if (std::find(base.begin(), base.end(), a) == base.end()) top = a;
                }
            if (top < 0) return false;
            if (apex && v.size() > width) {
                if (v.back() != top) return false;
            } else
                v.push_back(top);
        }
        add(c, v);
        return true;
    }

    // 常规 VTK 单元直接转换，多面体则先解包各面的节点列表。
    explicit TecplotMesh(const Mesh3D& m) : points(m.points) {
        cells.reserve(m.ncells);
        for (int c = 0; c < m.ncells; ++c) {
            const int* p = m.vtk_conn.data() + m.vtk_off[c];
            if (m.vtk_cell_types[c] != 42) {
                vector<int> v(p, p + m.vtk_off[c + 1] - m.vtk_off[c]);
                if (m.vtk_cell_types[c] == 13) { // undo VTK wedge winding
                    std::swap(v[1], v[2]);
                    std::swap(v[4], v[5]);
                }
                add(c, v);
                continue;
            }
            vector<vector<int>> faces(*p++);
            for (auto& f : faces) {
                int n = *p++;
                f.assign(p, p + n);
                p += n;
            }
            if (standard(c, faces)) continue;
            tets = false;
            Vec center{m.xc[c], m.yc[c], m.zc[c]};
            int id = mesh_detail::size32(points.size());
            points.push_back(center);
            // 以形心为公共顶点剖分，按相同对角线处理相邻单元的公共面。
            double volume = 0;
            for (auto& f : faces) {
                // Use the same diagonal on both sides of a shared polygon.
                std::rotate(f.begin(), std::min_element(f.begin(), f.end()), f.end());
                for (size_t j = 2; j < f.size(); ++j) {
                    Vec a = points[f[0]] - center, b = points[f[j - 1]] - center,
                        d = points[f[j]] - center;
                    double dv = dot(a, cross(b, d)) / 6.;
                    if (dv == 0) continue;
                    if (dv < 0)
                        throw std::runtime_error("Invalid Tecplot subdivision in cell " +
                                                 std::to_string(c));
                    volume += dv;
                    add(c, {id, f[0], f[j - 1], f[j]});
                }
            }
            // 核对剖分后的体积总和，避免写出几何不一致的区域。
            if (std::abs(volume - m.V[c]) > 1e-8 * m.V[c])
                throw std::runtime_error("Tecplot volume mismatch in cell " + std::to_string(c));
        }
        if (tets)
            for (auto& cell : cells)
                cell.nodes[3] = cell.nodes[4];
    }
};
} // namespace odw3d
