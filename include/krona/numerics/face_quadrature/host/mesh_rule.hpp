#pragma once

#include <krona/numerics/face_quadrature/rule.hpp>

#include <vector>

namespace krona::mesh::host { struct MeshPart; }

namespace krona::numerics::face_quadrature {

/// @brief Prepared points in CSR order, with one nonempty row per local face.
struct FaceQuadratureData {
    std::vector<std::size_t> offsets{0};
    std::vector<Point> points;
};

/// @brief Prepares an area rule from the host face vertices, centroids and owner normals.
/// @details Uses four tensor Gauss points for a parallelogram and six points per triangle.
/// Other quads use the same vertex-mean fan as the mesh geometry. Weights integrate cubics
/// exactly on planar faces. Each triangle in a warped quad has its own normal and area.
/// The face ordering matches the mesh. Global node IDs give shared faces matching point slots.
[[nodiscard]] FaceQuadratureData build_face_quadrature(const mesh::host::MeshPart& mesh);

} // namespace krona::numerics::face_quadrature
