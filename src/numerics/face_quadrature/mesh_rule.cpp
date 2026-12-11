#include <krona/numerics/face_quadrature/host/mesh_rule.hpp>

#include <krona/mesh/host/mesh_part.hpp>
#include <krona/mpi/error.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>

namespace krona::numerics::face_quadrature {
namespace {

using Vector = math::Vector3<double>;

Vector vertex(const mesh::host::MeshPart& mesh, LocalIndex node) {
    const auto i = static_cast<std::size_t>(node);
    return {mesh.node_x[i], mesh.node_y[i], mesh.node_z[i]};
}

/// @brief Finds the vertex with the smallest global ID after validating the row indices.
std::size_t canonical_start(const mesh::host::MeshPart& mesh, std::span<const LocalIndex> nodes) {
    for (auto node : nodes)
        mpi::require(node >= 0 && node < mesh.n_nodes, "Face quadrature: face node index is out of range");
    const auto smallest = std::min_element(nodes.begin(), nodes.end(), [&](LocalIndex a, LocalIndex b) {
        return mesh.node_gid[static_cast<std::size_t>(a)] < mesh.node_gid[static_cast<std::size_t>(b)];
    });
    return static_cast<std::size_t>(smallest - nodes.begin());
}

void add_point(std::vector<Point>& points, Vector offset, Vector normal, double weight) {
    const Point point{math::cast<GeometryReal>(offset), math::cast<GeometryReal>(normal),
                      static_cast<GeometryReal>(weight)};
    mpi::require(math::isfinite(point.offset) && math::isfinite(point.normal) &&
                 std::isfinite(point.weight) && point.weight > 0, "Face quadrature: invalid sample geometry");
    points.push_back(point);
}

void add_triangle(std::vector<Point>& points, Vector a, Vector b, Vector c, Vector origin_offset, double sign) {
    const auto ab = b - a, ac = c - a;
    const auto area_vector = math::cross(ab, ac) * 0.5;
    const double area = area_vector.norm();
    mpi::require(std::isfinite(area), "Face quadrature: invalid triangle area");
    if (area == 0) return;
    const auto normal = area_vector / area * sign;

    // Dunavant's degree-four rule has two symmetric orbits of three points.
    const auto orbit = [&](double repeated, double weight) {
        const double distinct = 1 - 2 * repeated;
        add_point(points, origin_offset + a + ab * repeated + ac * repeated, normal, area * weight);
        add_point(points, origin_offset + a + ab * distinct + ac * repeated, normal, area * weight);
        add_point(points, origin_offset + a + ab * repeated + ac * distinct, normal, area * weight);
    };
    constexpr double first_weight = 0.109951743655322;
    orbit(0.091576213509771, first_weight);
    orbit(0.445948490915965, 1.0 / 3.0 - first_weight);
}

/// @brief Applies the two-point Gauss rule in each direction of the unit square.
void add_parallelogram(std::vector<Point>& points, Vector u, Vector v, Vector mixed, Vector offset, double sign) {
    const double half_span = 0.5 / std::sqrt(3.0);
    const std::array gauss{0.5 - half_span, 0.5 + half_span};
    for (double s : gauss) {
        for (double t : gauss) {
            const auto area_vector = math::cross(u + mixed * t, v + mixed * s);
            const double area = area_vector.norm();
            mpi::require(std::isfinite(area) && area > 0, "Face quadrature: invalid square mapping");
            add_point(points, offset + u * s + v * t + mixed * (s * t), area_vector / area * sign, area * 0.25);
        }
    }
}

void add_face(std::vector<Point>& points, const mesh::host::MeshPart& mesh, std::size_t face,
              std::span<const LocalIndex> nodes) {
    const std::size_t count = nodes.size();
    const std::size_t start = canonical_start(mesh, nodes);
    const std::size_t step = mesh.node_gid[static_cast<std::size_t>(nodes[(start + 1) % count])] <
                             mesh.node_gid[static_cast<std::size_t>(nodes[(start + count - 1) % count])]
                             ? 1 : count - 1;

    const auto origin = vertex(mesh, nodes[start]);
    std::array<Vector, 4> local{};
    for (std::size_t k = 1; k < count; ++k)
        local[k] = vertex(mesh, nodes[(start + k * step) % count]) - origin;

    const Vector centroid{mesh.face_centroid_x[face], mesh.face_centroid_y[face], mesh.face_centroid_z[face]};
    const Vector outward{mesh.face_normal_x[face], mesh.face_normal_y[face], mesh.face_normal_z[face]};
    const auto origin_offset = origin - centroid;
    const auto area_direction = count == 3 ? math::cross(local[1], local[2]) :
                                            math::cross(local[2], local[3] - local[1]);
    const double orientation = math::dot(area_direction, outward);
    mpi::require(std::isfinite(orientation) && orientation != 0 && math::isfinite(origin_offset),
                 "Face quadrature: invalid face geometry or owner normal");
    const double sign = orientation > 0 ? 1 : -1;
    if (count == 3) {
        add_triangle(points, {}, local[1], local[2], origin_offset, sign);
        return;
    }

    const auto mixed = (local[2] - local[1]) - local[3];
    const double scale = std::max(local[1].norm(), local[3].norm());
    if (mixed.norm() <= 64 * std::numeric_limits<double>::epsilon() * scale) {
        add_parallelogram(points, local[1], local[3], mixed, origin_offset, sign);
        return;
    }

    // Match the vertex-mean fan used by the face and cell geometry builders.
    const auto anchor = (local[1] + local[2] + local[3]) * 0.25;
    for (std::size_t k = 0; k < count; ++k)
        add_triangle(points, anchor, local[k], local[(k + 1) % count], origin_offset, sign);
}

} // namespace

FaceQuadratureData build_face_quadrature(const mesh::host::MeshPart& mesh) {
    mpi::require(mesh.n_faces >= 0 && mesh.n_nodes >= 0, "Face quadrature: negative mesh size");
    const auto faces = static_cast<std::size_t>(mesh.n_faces);
    const auto nodes = static_cast<std::size_t>(mesh.n_nodes);
    mpi::require(mesh.node_gid.size() == nodes && mesh.node_x.size() == nodes && mesh.node_y.size() == nodes &&
                 mesh.node_z.size() == nodes, "Face quadrature: missing mesh nodes or global IDs");
    mpi::require(mesh.face_type.size() == faces && mesh.face_centroid_x.size() == faces &&
                 mesh.face_centroid_y.size() == faces && mesh.face_centroid_z.size() == faces &&
                 mesh.face_normal_x.size() == faces && mesh.face_normal_y.size() == faces &&
                 mesh.face_normal_z.size() == faces, "Face quadrature: missing face types or geometry");
    mpi::require(mesh.face_nodes_offsets.size() == faces + 1 && mesh.face_nodes_offsets.front() == 0 &&
                 mesh.face_nodes_offsets.back() == mesh.face_nodes.size(), "Face quadrature: invalid face offsets");

    FaceQuadratureData result;
    result.offsets.reserve(faces + 1);
    for (std::size_t face = 0; face < faces; ++face) {
        const auto begin = mesh.face_nodes_offsets[face], end = mesh.face_nodes_offsets[face + 1];
        mpi::require(begin <= end && end <= mesh.face_nodes.size(), "Face quadrature: invalid face node row");
        const auto type = mesh.face_type[face];
        mpi::require((type == mesh::CellType::TRI && end - begin == 3) ||
                     (type == mesh::CellType::QUAD && end - begin == 4), "Face quadrature: expected a triangle or quad");
        add_face(result.points, mesh, face, std::span(mesh.face_nodes).subspan(begin, end - begin));
        mpi::require(result.offsets.back() < result.points.size(), "Face quadrature: empty face rule");
        result.offsets.push_back(result.points.size());
    }
    return result;
}

} // namespace krona::numerics::face_quadrature
