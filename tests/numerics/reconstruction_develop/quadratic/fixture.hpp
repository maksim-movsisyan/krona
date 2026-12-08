#pragma once

#include <krona/mesh/host/faces.hpp>
#include <krona/mesh/host/geometry.hpp>
#include <krona/numerics/reconstruction_develop/geometry.hpp>

#include <algorithm>
#include <array>
#include <map>

namespace krona::test::quadratic {
namespace rec = numerics::reconstruction_develop;

/// @brief Applies a fixed shear to a regular grid. The determinant is one.
inline rec::Vector<double> shear(double x, double y, double z) {
    return {x + 0.25 * y, y + 0.125 * z, z};
}

/// @brief Builds a small skewed volume mesh, optionally dividing each brick into six tetrahedra.
inline mesh::host::MeshPart box_mesh(int width, bool tetrahedra) {
    mesh::host::MeshPart part;
    const auto node = [n = width + 1](int i, int j, int k) {
        return static_cast<LocalIndex>((k * n + j) * n + i);
    };
    for (int k = 0; k <= width; ++k) {
        for (int j = 0; j <= width; ++j) {
            for (int i = 0; i <= width; ++i) {
                const double h = 1.0 / width;
                const auto point = shear(i * h, j * h, k * h);
                part.node_x.push_back(static_cast<GeometryReal>(point.x));
                part.node_y.push_back(static_cast<GeometryReal>(point.y));
                part.node_z.push_back(static_cast<GeometryReal>(point.z));
            }
        }
    }
    const auto add_cell = [&](mesh::CellType type, auto nodes) {
        part.cell_gid.push_back(static_cast<GlobalIndex>(part.cell_type.size()));
        part.cell_type.push_back(type);
        part.cell_nodes.insert(part.cell_nodes.end(), nodes.begin(), nodes.end());
        part.cell_nodes_offsets.push_back(part.cell_nodes.size());
    };
    for (int k = 0; k < width; ++k) {
        for (int j = 0; j < width; ++j) {
            for (int i = 0; i < width; ++i) {
                std::array<LocalIndex, 8> corners{};
                for (std::size_t v = 0; v < corners.size(); ++v)
                    corners[v] = node(i + static_cast<int>(v & 1), j + static_cast<int>((v >> 1) & 1),
                                      k + static_cast<int>((v >> 2) & 1));
                if (!tetrahedra) {
                    add_cell(mesh::CellType::HEXA, std::array{
                        corners[0], corners[1], corners[3], corners[2],
                        corners[4], corners[5], corners[7], corners[6]});
                    continue;
                }

                // All permutations share the same diagonal, yielding a conforming tetrahedral split.
                std::array<int, 3> axes{0, 1, 2};
                do {
                    const auto a = std::size_t{1} << axes[0];
                    const auto b = a | (std::size_t{1} << axes[1]);
                    std::array tet{corners[0], corners[a], corners[b], corners[7]};
                    const int inversions = (axes[0] > axes[1]) + (axes[0] > axes[2]) + (axes[1] > axes[2]);
                    if (inversions % 2 != 0)
                        std::swap(tet[1], tet[2]);
                    add_cell(mesh::CellType::TET, tet);
                } while (std::next_permutation(axes.begin(), axes.end()));
            }
        }
    }
    part.n_cells = part.n_own = static_cast<LocalIndex>(part.cell_type.size());
    part.n_nodes = part.n_nodes_own = static_cast<LocalIndex>(part.node_x.size());

    // Match faces by node IDs while preserving the owner cell's oriented node loop.
    std::map<mesh::host::FaceKey, std::size_t> faces;
    for (std::size_t cell = 0; cell < part.cell_type.size(); ++cell) {
        const auto type = static_cast<std::size_t>(part.cell_type[cell]);
        const auto begin = part.cell_nodes_offsets[cell];
        for (int facet = 0; facet < mesh::faces_per_type[type]; ++facet) {
            const auto count = static_cast<std::size_t>(mesh::face_nodes[type][facet]);
            std::array<GlobalIndex, 4> nodes{};
            for (std::size_t j = 0; j < count; ++j)
                nodes[j] = part.cell_nodes[begin + static_cast<std::size_t>(mesh::face_table[type][facet][j])];
            const auto key = mesh::host::make_face_key(std::span(nodes).first(count));
            const auto [it, inserted] = faces.emplace(key, part.face_owner.size());
            if (inserted) {
                part.face_owner.push_back(static_cast<LocalIndex>(cell));
                part.face_neigh.push_back(LocalIndex{-1});
                for (std::size_t j = 0; j < count; ++j)
                    part.face_nodes.push_back(static_cast<LocalIndex>(nodes[j]));
                part.face_nodes_offsets.push_back(part.face_nodes.size());
            } else {
                part.face_neigh[it->second] = static_cast<LocalIndex>(cell);
            }
        }
    }
    part.n_faces = static_cast<LocalIndex>(part.face_owner.size());
    (void)mesh::host::compute_mesh_geometry(part);
    return part;
}

} // namespace krona::test::quadratic
