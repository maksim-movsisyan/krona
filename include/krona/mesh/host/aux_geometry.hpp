#pragma once

#include <krona/mesh/aux_types.hpp>

#include "krona/config.hpp"
#include <krona/mesh/types.hpp>
#include <span>
#include <vector>
#include <krona/mpi/communicator.hpp>

namespace krona::mesh::host {

struct MeshPart;
struct MeshAuxConnectivity;

/// @brief Selects the available local graph used for wall-distance propagation.
enum class WallDistStencil : std::uint8_t {
    FaceNeighbors,
    NodeNeighbors // Uses only vertex neighbours present in the current local halo.
};

/// @brief Controls approximate shortest-path relaxation from wall-adjacent cells.
struct WallDistanceOptions {
    WallDistStencil stencil = WallDistStencil::FaceNeighbors;
    int max_sweeps = 100;
    double relative_tolerance = 1.0e-4;
};

/// @brief Replicated wall-distance convergence information; unreachable cells retain infinity.
struct WallDistanceStats {
    int sweeps = 0;
    double relative_change = 0;
    bool converged = false;
    std::uint64_t unreachable_owned = 0; // Global owned-cell count, excluding ghost copies.
};

/// @brief Optional host metrics stored in GeometryReal and computed with double intermediates.
struct MeshAuxGeometry {
    AuxGeomType active_mask = AuxGeomType::None;
    LocalIndex n_faces = 0, n_cells = 0; // Snapshot counts, including ghost cells.

    // Interior d=C_neighbour-C_owner; boundary d=(F-C_owner) distance to face center.
    std::vector<GeometryReal> face_cell_dist;
    std::vector<GeometryReal> face_cell_dist_x, face_cell_dist_y, face_cell_dist_z;
    std::vector<GeometryReal> face_cell_dist_inv;

    // Interior dn=dot(C_neighbour-C_owner, normal); boundary dn=dot(F-C_owner, normal).
    std::vector<GeometryReal> face_normal_dist;
    std::vector<GeometryReal> face_normal_dist_inv;
    std::vector<GeometryReal> face_area_over_normal_dist;

    // Interior d=C_neighbour-C_owner; boundary d=F-C_owner.
    // phi_face=w*phi_owner+(1-w)*phi_other; boundary weight is 0.
    std::vector<GeometryReal> face_interp_weight;
    // Over-relaxed correction T: S=Delta+T, with Delta parallel to d and T dot S=0.
    std::vector<GeometryReal> face_non_ortho_x, face_non_ortho_y, face_non_ortho_z;

    // Owned+ghost cells; approximate graph distance.
    std::vector<GeometryReal> cell_wall_dist;

    /// @brief Central second moments in local cell order, including available ghost cells.
    std::vector<CellSecondMoment> cell_second_moments;

    /// @brief Computes missing local face metrics and cell moments, allocating only requested groups.
    /// WallDistance is handled only by the separate collective call and is never marked ready here.
    void add_geometry(const MeshPart& mesh, AuxGeomType requested);

    /// @brief Computes or recomputes graph wall distance collectively and refreshes final ghost values.
    /// wall_patch is a replicated byte mask; nonzero entries identify physical wall patches.
    [[nodiscard]] WallDistanceStats add_wall_distance(const MeshPart& mesh, MeshAuxConnectivity& connectivity,
                                                      mpi::CommView comm,
                                                      std::span<const std::uint8_t> wall_patch,
                                                      WallDistanceOptions options = {});

    /// @brief Reports whether every requested data group is ready.
    [[nodiscard]] bool has(AuxGeomType flag) const noexcept { return has_flag(active_mask, flag); }
    /// @brief Reports availability of centre-separation magnitudes.
    [[nodiscard]] bool has_face_cell_dist() const noexcept { return has(AuxGeomType::FaceCellDistance); }
    /// @brief Reports availability of centre-displacement components.
    [[nodiscard]] bool has_face_cell_dist_vector() const noexcept {
        return has(AuxGeomType::FaceCellDistanceVector);
    }
    /// @brief Reports availability of reciprocal centre separations.
    [[nodiscard]] bool has_face_cell_dist_inv() const noexcept {
        return has(AuxGeomType::FaceCellDistanceInv);
    }
    /// @brief Reports availability of owner-side interpolation weights.
    [[nodiscard]] bool has_face_interp_weights() const noexcept {
        return has(AuxGeomType::FaceInterpolationWeights);
    }
    /// @brief Reports availability of nonorthogonal area corrections.
    [[nodiscard]] bool has_face_non_ortho() const noexcept {
        return has(AuxGeomType::FaceNonOrthogonalityVector);
    }
    /// @brief Reports availability of normal centre separations.
    [[nodiscard]] bool has_face_normal_dist() const noexcept { return has(AuxGeomType::FaceNormalDistance); }
    /// @brief Reports availability of reciprocal normal separations.
    [[nodiscard]] bool has_face_normal_dist_inv() const noexcept {
        return has(AuxGeomType::FaceNormalDistanceInv);
    }
    /// @brief Reports availability of area divided by normal separation.
    [[nodiscard]] bool has_face_area_over_normal_dist() const noexcept {
        return has(AuxGeomType::FaceAreaOverNormalDistance);
    }
    /// @brief Reports availability of the collective graph wall-distance field.
    [[nodiscard]] bool has_wall_dist() const noexcept { return has(AuxGeomType::WallDistance); }
    /// @brief Reports availability of volume moments about the stored centroids.
    [[nodiscard]] bool has_cell_second_moments() const noexcept { return has(AuxGeomType::CellSecondMoments); }

    /// @brief Releases cached metrics before recomputation after motion or topology changes.
    void clear() noexcept {
        // Replacing with an empty object releases retained vector capacities.
        *this = MeshAuxGeometry{};
    }
};

/// @brief Builds requested local face and cell metrics. Wall distance uses its collective call.
[[nodiscard]] MeshAuxGeometry build_aux_geometry(const MeshPart& mesh, AuxGeomType mask);

// Face metrics require grouped faces and synchronized geometry.
// Cell moments require complete node coordinates, cell nodes and centroids for the stored cells.
// Add calls cache an unchanged snapshot: clear after motion, geometry changes or reordering.
// Wall distance is a graph-path approximation seeded by owner-to-wall-face-centroid distance,
// not an exact nearest-surface query. NodeNeighbors is incomplete without an expanded node halo.
// All ranks call add_wall_distance, including empty or disconnected ranks, with identical options.
// A converged relaxation may still have unreachable cells; inspect the returned global count.

} // namespace krona::mesh::host
