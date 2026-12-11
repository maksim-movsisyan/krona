#pragma once

#include <krona/config.hpp>
#include <krona/math/vector3.hpp>

namespace krona::numerics::face_quadrature {

/// @brief Stored quadrature coordinates and weight, shared with the host builder.
struct Sample {
    math::Vector3<GeometryReal> offset;  ///< Displacement from the stored face centroid.
    GeometryReal weight = 0;             ///< Area weight, including the surface Jacobian.
};

/// @brief One quadrature sample with the common mesh normal for its face.
struct Point {
    math::Vector3<GeometryReal> offset;  ///< Displacement from the stored face centroid.
    math::Vector3<GeometryReal> normal;  ///< Unit normal oriented out of the face owner.
    GeometryReal weight = 0;             ///< Area weight, including the surface Jacobian.
};

/// @brief Samples the stored face centroid with the mesh's face area and normal.
/// @tparam Geometry Face geometry, such as MeshView::geometry.
template<class Geometry>
struct CentroidRule {
    Geometry geometry;

    KOKKOS_INLINE_FUNCTION std::size_t size() const { return geometry.face_area.extent(0); }
    KOKKOS_INLINE_FUNCTION std::size_t point_count(std::size_t) const { return 1; }

    KOKKOS_INLINE_FUNCTION Point point(std::size_t face, std::size_t slot) const {
        KOKKOS_ASSERT(face < size() && slot == 0);
        (void)slot;
        return {{}, {geometry.face_normal_x(face), geometry.face_normal_y(face), geometry.face_normal_z(face)},
                geometry.face_area(face)};
    }
};

} // namespace krona::numerics::face_quadrature
