#pragma once
#include "unstruct_mesh_3d.hpp"
#include <iostream>
#include <type_traits>
#include <utility>

namespace odw3d {
// Pair the complete z caps before creating any device connectivity. Keep
// the VTK cell vertices in their physical positions. Face-based operators
// then see one internal flux and opposite gather signs for each pair.
inline void join_span(Mesh3D& m, const mesh_detail::Overrides& overrides, const char* grid) {
    using mesh_detail::require;
    require(!m.span.enabled() && !m.points.empty(), "invalid --periodic_z mesh");
    const auto bounds = std::minmax_element(m.points.begin(), m.points.end(),
        [](Vec a, Vec b) { return a.z < b.z; });
    const double low = bounds.first->z, high = bounds.second->z;
    require(high > low && std::isfinite(high-low), "--periodic_z requires positive span");

    // A translation must preserve every projected vertex and the cyclic
    // order, up to reversing one outward polygon. Never join nearest faces
    // by centre alone. Crossed diagonals and nonmatching tessellations fail.
    using Key = vector<std::array<double, 2>>;
    struct Pair { int lower = -1, upper = -1; };
    std::map<Key, Pair> pairs;
    vector<int> order, remap(m.nfaces);
    order.reserve(m.nfaces);
    for (int f = 0; f < m.nfaces; ++f) {
        bool lower = false, upper = false;
        if (m.neighbour[f] < 0) {
            lower = upper = true;
            for (int j = m.face_off[f]; j < m.face_off[f+1]; ++j) {
                double z = m.points[m.face_nodes[j]].z;
                lower &= z == low;
                upper &= z == high;
            }
        }
        if (!lower && !upper) {
            remap[f] = int(order.size());
            order.push_back(f);
            continue;
        }
        const auto& patch = m.patch_names.at(m.patch[f]);
        require(m.bc_type[f] == Symmetry && !overrides.count(patch),
                "--periodic_z requires unmodified symmetry faces at both ends, conflict on " + patch);
        require(lower ? m.Sfz[f] < 0 : m.Sfz[f] > 0, "--periodic_z face orientation mismatch");
        Key vertices;
        for (int j = m.face_off[f]; j < m.face_off[f+1]; ++j) {
            const auto p = m.points[m.face_nodes[j]];
            vertices.push_back({p.x, p.y});
        }
        if (lower) std::reverse(vertices.begin(), vertices.end());
        std::rotate(vertices.begin(), std::min_element(vertices.begin(), vertices.end()), vertices.end());
        auto& pair = pairs[std::move(vertices)];
        int& slot = lower ? pair.lower : pair.upper;
        require(slot < 0, "duplicate --periodic_z face");
        slot = f;
    }
    require(!pairs.empty(), "--periodic_z found no planar end faces");
    m.span = {int(order.size()), low, high};
    for (const auto& item : pairs) {
        const int a = item.second.upper, b = item.second.lower;
        require(a >= 0 && b >= 0, "--periodic_z requires matching face vertices on the two z planes");
        require(std::abs(m.Sf[a]-m.Sf[b]) <= 1.e-10*m.Sf[a], "--periodic_z area mismatch");
        require(m.span.dz(m.span.first, m.zc[m.owner[a]], m.zc[m.owner[b]]) > 0.,
                "--periodic_z nonpositive normal distance");
        remap[a] = int(order.size());
        remap[b] = -remap[a]-1;
        order.push_back(a);
        m.neighbour[a] = m.owner[b];
        m.bc_type[a] = Internal;
        m.patch[a] = -1;
    }

    // Preserve the order of each cell's face loop and use the original
    // sign for all ordinary faces. A single-layer hex has two entries for
    // its own periodic flux, with opposite signs.
    for (size_t j = 0; j < m.cell_face_idx.size(); ++j) {
        const int mapped = remap[m.cell_face_idx[j]];
        if (mapped < 0) m.cell_face_sign[j] = -1;
        m.cell_face_idx[j] = mapped < 0 ? -mapped-1 : mapped;
    }
    vector<int> nodes, offsets{0};
    nodes.reserve(m.face_nodes.size());
    offsets.reserve(order.size()+1);
    for (int f : order) {
        nodes.insert(nodes.end(), m.face_nodes.begin()+m.face_off[f], m.face_nodes.begin()+m.face_off[f+1]);
        offsets.push_back(int(nodes.size()));
    }
    m.face_nodes.swap(nodes);
    m.face_off.swap(offsets);
    auto permute = [&](auto& values) {
        using Value = typename std::decay_t<decltype(values)>::value_type;
        vector<Value> target;
        target.reserve(order.size());
        for (int f : order) target.push_back(values[f]);
        values.swap(target);
    };
    permute(m.owner); permute(m.neighbour); permute(m.bc_type); permute(m.patch);
    permute(m.Sfx); permute(m.Sfy); permute(m.Sfz); permute(m.Sf);
    permute(m.xf); permute(m.yf); permute(m.zf);
    m.nfaces = int(order.size());
    std::cout << "periodic_z grid=" << grid << " pairs=" << pairs.size()
              << " z_min_m=" << low << " z_max_m=" << high << '\n';
}
} // namespace odw3d
