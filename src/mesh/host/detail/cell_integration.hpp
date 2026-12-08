#pragma once

#include <krona/mesh/host/mesh_part.hpp>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>

namespace krona::mesh::host::geometry_detail {

/// @brief Stores temporary geometry in double precision independently of mesh storage.
struct Vec3 {
    double x = 0, y = 0, z = 0;
};

/// @brief Adds local vectors or centroid moments componentwise.
[[nodiscard]] inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

/// @brief Forms a displacement before geometric integration.
[[nodiscard]] inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

/// @brief Scales a local vector or geometric moment.
[[nodiscard]] inline Vec3 operator*(Vec3 a, double scale) noexcept {
    return {a.x * scale, a.y * scale, a.z * scale};
}

/// @brief Projects a displacement onto an oriented normal or area vector.
[[nodiscard]] inline double dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

/// @brief Computes an oriented cross product from local edge vectors.
[[nodiscard]] inline Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

/// @brief Accepts positive finite measures without a unit-dependent cutoff.
[[nodiscard]] inline bool positive(double value) noexcept { return value > 0 && std::isfinite(value); }

/// @brief Reads one coordinate triple into double arithmetic.
[[nodiscard]] inline Vec3 point(const MeshPart& mesh, LocalIndex node) noexcept {
    assert(node >= 0 && node < mesh.n_nodes);
    const auto index = static_cast<std::size_t>(node);
    return {static_cast<double>(mesh.node_x[index]), static_cast<double>(mesh.node_y[index]),
            static_cast<double>(mesh.node_z[index])};
}

/// @brief Visits the oriented triangles defining the volume of a cell.
template <class Visit>
void for_each_cell_triangle(CellType type, std::span<const Vec3> points, const Visit& visit) {
    const auto ti = static_cast<std::size_t>(type);
    for (int facet = 0; facet < faces_per_type[ti]; ++facet) {
        const int count = face_nodes[ti][facet];
        std::array<Vec3, 4> face;
        for (int i = 0; i < count; ++i)
            face[static_cast<std::size_t>(i)] = points[static_cast<std::size_t>(face_table[ti][facet][i])];

        if (count == 3) {
            visit(face[0], face[1], face[2]);
        } else {
            // The same vertex-mean fan defines quad surfaces in face_metrics().
            const auto centre = (face[0] + face[1] + face[2] + face[3]) * 0.25;
            for (std::size_t i = 0; i < 4; ++i)
                visit(centre, face[i], face[(i + 1) % 4]);
        }
    }
}

/// @brief Computes the signed volume of the tetrahedron (0, a, b, c).
[[nodiscard]] inline double tetrahedron_volume(Vec3 a, Vec3 b, Vec3 c) noexcept {
    return dot(cross(b - a, c - a) * 0.5, a) / 3.0;
}

} // namespace krona::mesh::host::geometry_detail
