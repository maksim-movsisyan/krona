#pragma once

#include <krona/numerics/face_quadrature/rule.hpp>

#include <vector>

namespace krona::mesh::host { struct MeshPart; }

namespace krona::numerics::face_quadrature {

/// @brief Prepared points in CSR order, with one nonempty row per local face.
struct FaceQuadratureData {
    std::vector<std::size_t> offsets{0};
    std::vector<Sample> points;
};

/// @brief Prepares an area rule from the host face vertices and centroids.
/// @details Uses four tensor Gauss points for a parallelogram, nine for other convex
/// quads, and six for triangles. Three points per axis on the bilinear quad mapping
/// integrate quartic polynomials on planar faces. Quad weights use the area projected
/// onto the plane normal to the polygon area vector, consistent with the mesh flux area.
/// The face ordering matches the mesh. Global node IDs give shared faces matching point slots.
[[nodiscard]] FaceQuadratureData build_face_quadrature(const mesh::host::MeshPart& mesh);

} // namespace krona::numerics::face_quadrature
