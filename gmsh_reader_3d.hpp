#pragma once
#include "unstruct_mesh_3d.hpp"
#include <set>

namespace odw3d::mesh_detail {
// Gmsh 4.1 uses sparse size_t node and element tags. Only the compact
// indices stored in Mesh3D need to fit in a signed 32-bit integer.
class Gmsh41 {
    using Tag = long long;
    std::ifstream in;
    Builder builder;
    std::map<int, string> names;
    std::map<int, vector<int>> groups;
    std::unordered_map<Tag, int> nodes;
    std::map<Polygon, int> surfaces;

    template<class T> T read() {
        T x;
        require(bool(in >> x), "invalid or truncated Gmsh 4.1 data");
        return x;
    }
    int count() {
        int n = read<int>();
        require(n >= 0, "negative Gmsh count");
        return n;
    }
    void expect(const string& token) {
        require(read<string>() == token, "expected " + token);
    }
    void physical_names() {
        for (int i = count(); i; --i) {
            int dim = count(), id = count();
            string name;
            require(bool(in >> std::quoted(name)) && !name.empty(), "invalid physical name");
            if (dim == 2)
                require(names.emplace(id, name).second, "duplicate surface physical tag");
        }
    }
    void entities() {
        int sizes[] = {count(), count(), count(), count()};
        for (int dim = 0; dim <= 3; ++dim) {
            for (int i = 0; i < sizes[dim]; ++i) {
                int id = count();
                for (int k = 0; k < (dim ? 6 : 3); ++k) read<double>();
                vector<int> tags;
                for (int k = count(); k; --k) tags.push_back(count());
                if (dim == 2)
                    require(groups.emplace(id, std::move(tags)).second, "duplicate surface entity");
                if (dim)
                    for (int k = count(); k; --k) read<int>(); // signed bounding entities
            }
        }
    }
    void read_nodes() {
        int blocks = count(), total = count();
        read<Tag>(); read<Tag>(); // min, max
        for (int i = 0; i < blocks; ++i) {
            int dim = count();
            count(); // entity tag
            int parametric = count(), n = count();
            require(dim <= 3 && parametric <= 1 && n <= total - size32(nodes.size()), "bad node block");
            for (int j = 0; j < n; ++j) {
                Tag id = read<Tag>();
                require(id > 0 && nodes.emplace(id, size32(nodes.size())).second, "invalid or duplicate node tag");
            }
            for (int j = 0; j < n; ++j) {
                Vec x{read<double>(), read<double>(), read<double>()};
                require(std::isfinite(norm(x)), "nonfinite node coordinates");
                builder.m.points.push_back(x);
                for (int k = 0; k < parametric * dim; ++k) read<double>();
            }
        }
        require(size32(nodes.size()) == total, "incorrect Gmsh node count");
    }
    void elements() {
        int blocks = count(), remaining = count();
        read<Tag>(); read<Tag>();
        const int widths[] = {0, 2, 3, 4, 4, 8, 6, 5};
        for (int i = 0; i < blocks; ++i) {
            int dim = count(), entity = count(), kind = count(), n = count();
            require((dim == 0 && kind == 15) || (dim == 1 && kind == 1) ||
                    (dim == 2 && (kind == 2 || kind == 3)) || (dim == 3 && kind >= 4 && kind <= 7),
                    "unsupported Gmsh element " + std::to_string(kind));
            require(n <= remaining, "invalid element block size");
            remaining -= n;
            for (int j = 0; j < n; ++j) {
                require(read<Tag>() > 0, "invalid element tag");
                Polygon v(kind == 15 ? 1 : widths[kind]);
                for (int& index : v) {
                    auto it = nodes.find(read<Tag>());
                    require(it != nodes.end(), "element references missing node");
                    index = it->second;
                }
                if (dim == 3) builder.add_cell(kind, std::move(v), true);
                if (dim == 2) {
                    std::sort(v.begin(), v.end());
                    require(surfaces.emplace(std::move(v), entity).second, "duplicate surface element");
                }
            }
        }
        require(remaining == 0, "incorrect Gmsh element count");
    }

  public:
    Gmsh41(const string& path, bool noslip) : in(path), builder(noslip) {
        require(in.good(), "cannot open " + path);
    }
    Mesh3D load(Walls* walls, const Overrides& overrides) {
        expect("$MeshFormat");
        require(read<string>() == "4.1" && count() == 0 && count() == 8,
                "unsupported Gmsh format, expected version 4.1 ASCII");
        expect("$EndMeshFormat");
        std::set<string> seen;
        for (string section; in >> section;) {
            require(section.size() > 1 && section[0] == '$', "invalid section header");
            string end = "$End" + section.substr(1);
            if (section == "$PhysicalNames") physical_names();
            else if (section == "$Entities") entities();
            else if (section == "$Nodes") read_nodes();
            else if (section == "$Elements") elements();
            else {
                while (read<string>() != end) {}
                continue;
            }
            require(seen.insert(section).second, "duplicate " + section);
            expect(end);
        }
        require(seen.size() == 4, "expected $PhysicalNames, $Entities, $Nodes and $Elements");
        auto& m = builder.m;
        for (const auto& surface : surfaces) {
            auto it = builder.ids.find(surface.first);
            require(it != builder.ids.end(), "surface does not match a volume face");
            int f = it->second;
            if (m.neighbour[f] >= 0) continue;
            const auto& tags = groups[surface.second];
            require(tags.size() == 1 && names.count(tags.front()),
                    "unmapped or ambiguous boundary surface entity " + std::to_string(surface.second));
            const auto& name = names.at(tags.front());
            m.patch[f] = builder.patch(name);
            m.bc_type[f] = classify(name, "", builder.noslip);
        }
        for (size_t f = 0; f < m.patch.size(); ++f)
            require(m.neighbour[f] >= 0 || m.patch[f] >= 0, "unmapped boundary face " + std::to_string(f));
        return builder.finish(false, walls, overrides);
    }
};
} // namespace odw3d::mesh_detail
