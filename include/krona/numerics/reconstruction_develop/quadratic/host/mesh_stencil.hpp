#pragma once

#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/aux_geometry.hpp>
#include <krona/mesh/host/mesh_part.hpp>
#include <krona/numerics/reconstruction_develop/quadratic/host/stencil.hpp>

namespace krona::numerics::reconstruction_develop {
namespace detail {

/// @brief Reads cell geometry from the mesh caches in the existing local order.
struct MeshPolynomialGeometry {
    const mesh::host::MeshPart& mesh;
    const mesh::host::MeshAuxGeometry& auxiliary;

    std::size_t size() const noexcept { return auxiliary.cell_second_moments.size(); }

    CellVolumeMoments operator[](std::size_t cell) const noexcept {
        const auto& m = auxiliary.cell_second_moments[cell];
        return {{mesh.cell_centroid_x[cell], mesh.cell_centroid_y[cell], mesh.cell_centroid_z[cell]},
                {m.xx, m.yy, m.zz, m.xy, m.xz, m.yz}};
    }
};

} // namespace detail

/// @brief Builds fits on a complete single-rank mesh from its CellCellsByFace adjacency.
/// @param mesh Mesh with volume centroids in local cell order.
/// @param adjacency Face-neighbour connectivity for the same mesh snapshot.
/// @param auxiliary Geometry with CellSecondMoments for the same mesh snapshot.
/// @param options Limits the stencil search and sets the rank tolerance.
/// @details Physical faces leave the search one-sided. Distributed callers can use
/// build_quadratic_stencil with expanded adjacency and geometry in one local index space.
[[nodiscard]] inline QuadraticStencil build_mesh_quadratic_stencil(
    const mesh::host::MeshPart& mesh, const mesh::host::MeshAuxConnectivity& adjacency,
    const mesh::host::MeshAuxGeometry& auxiliary, QuadraticStencilOptions options = {}) {
    mpi::require(mesh.nprocs == 1 && mesh.n_own >= 0 && mesh.n_own == mesh.n_cells,
                 "Polynomial mesh stencil: use a complete single-rank mesh or supply expanded adjacency");
    mpi::require(adjacency.has_cell_cells_face() && adjacency.n_cells_own == mesh.n_own &&
                     adjacency.n_faces == mesh.n_faces,
                 "Polynomial mesh stencil: missing or mismatched CellCellsByFace");
    const auto cells = static_cast<std::size_t>(mesh.n_own);
    mpi::require(auxiliary.has_cell_second_moments() && auxiliary.n_cells == mesh.n_cells &&
                     auxiliary.cell_second_moments.size() == cells && mesh.cell_centroid_x.size() == cells &&
                     mesh.cell_centroid_y.size() == cells && mesh.cell_centroid_z.size() == cells,
                 "Polynomial mesh stencil: missing or mismatched cell geometry");
    return build_quadratic_stencil(detail::MeshPolynomialGeometry{mesh, auxiliary},
                                   {adjacency.cell_cells_face_offsets, adjacency.cell_cells_face}, cells, options);
}

} // namespace krona::numerics::reconstruction_develop
