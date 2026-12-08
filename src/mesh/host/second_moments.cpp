#include "detail/aux_detail.hpp"
#include "detail/cell_integration.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace krona::mesh::host::aux_detail {
namespace {

using geometry_detail::for_each_cell_triangle;
using geometry_detail::point;
using geometry_detail::tetrahedron_volume;
using geometry_detail::Vec3;

/// @brief Computes the volume average of r*r^T, where r is measured from the stored cell centroid.
[[nodiscard]] CellSecondMoment second_moment(CellType type, std::span<const Vec3> points) {
    double volume = 0;
    double xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
    for_each_cell_triangle(type, points, [&](Vec3 a, Vec3 b, Vec3 c) {
        const double v = tetrahedron_volume(a, b, c);
        volume += v;
        const auto sum = a + b + c;
        // The tetrahedron integral uses the product of the vertex sums
        // plus the sum of vertex products. The fourth vertex is the origin.
        const double w = v / 20.0;
        xx += w * (sum.x * sum.x + a.x * a.x + b.x * b.x + c.x * c.x);
        yy += w * (sum.y * sum.y + a.y * a.y + b.y * b.y + c.y * c.y);
        zz += w * (sum.z * sum.z + a.z * a.z + b.z * b.z + c.z * c.z);
        xy += w * (sum.x * sum.y + a.x * a.y + b.x * b.y + c.x * c.y);
        xz += w * (sum.x * sum.z + a.x * a.z + b.x * b.z + c.x * c.z);
        yz += w * (sum.y * sum.z + a.y * a.z + b.y * b.z + c.y * c.z);
    });
    mpi::require(geometry_detail::positive(volume), "Cell second moments require finite positive cell volume");
    return {stored(xx / volume), stored(yy / volume), stored(zz / volume),
            stored(xy / volume), stored(xz / volume), stored(yz / volume)};
}

} // namespace

std::vector<CellSecondMoment> build_cell_second_moments(const MeshPart& mesh) {
    mpi::require(mesh.n_own >= 0 && mesh.n_cells >= mesh.n_own && mesh.n_nodes >= 0 && mesh.n_faces >= 0,
                 "Cell second moments: invalid mesh counts");
    const auto cells = static_cast<std::size_t>(mesh.n_cells);
    const auto nodes = static_cast<std::size_t>(mesh.n_nodes);
    mpi::require(mesh.cell_type.size() == cells &&
                     mesh.cell_centroid_x.size() == cells && mesh.cell_centroid_y.size() == cells &&
                     mesh.cell_centroid_z.size() == cells && mesh.node_x.size() == nodes &&
                     mesh.node_y.size() == nodes && mesh.node_z.size() == nodes,
                 "Cell second moments require cell centroids and node coordinates");
    mpi::require_csr<decltype(mesh.cell_nodes_offsets), decltype(mesh.cell_nodes), true>(
        mesh.cell_nodes_offsets, mesh.cell_nodes, cells, "Cell second moments: invalid cell-to-node CSR");

    std::vector<CellSecondMoment> moments(cells);
    for (std::size_t cell = 0; cell < cells; ++cell) {
        const auto type = mesh.cell_type[cell];
        const auto begin = mesh.cell_nodes_offsets[cell], end = mesh.cell_nodes_offsets[cell + 1];
        mpi::require(static_cast<std::size_t>(type) < dimension_per_type.size() && dimension(type) == 3 &&
                         end - begin == static_cast<std::size_t>(nodes_per_element(type)),
                     "Cell second moments: invalid cell type or node count");
        const auto [x, y, z] = cell_center(mesh, cell);
        const Vec3 centroid{x, y, z};
        std::array<Vec3, 8> vertices;
        for (std::size_t i = begin; i < end; ++i) {
            const auto node = mesh.cell_nodes[i];
            mpi::require(node >= 0 && node < mesh.n_nodes, "Cell second moments: invalid node index");
            vertices[i - begin] = point(mesh, node) - centroid;
        }
        moments[cell] = second_moment(type, std::span{vertices}.first(end - begin));
    }
    return moments;
}

} // namespace krona::mesh::host::aux_detail
