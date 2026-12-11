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

void add_point(std::vector<Sample>& points, Vector offset, double weight) {
    const Sample point{math::cast<GeometryReal>(offset), static_cast<GeometryReal>(weight)};
    mpi::require(math::isfinite(point.offset) && std::isfinite(point.weight) && point.weight > 0,
                 "Face quadrature: invalid sample geometry");
    points.push_back(point);
}

void add_triangle(std::vector<Sample>& points, Vector ab, Vector ac, Vector origin_offset) {
    const double area = math::cross(ab, ac).norm() * 0.5;

    // Dunavant's degree-four rule has two symmetric orbits of three points.
    const auto orbit = [&](double repeated, double weight) {
        const double distinct = 1 - 2 * repeated;
        add_point(points, origin_offset + ab * repeated + ac * repeated, area * weight);
        add_point(points, origin_offset + ab * distinct + ac * repeated, area * weight);
        add_point(points, origin_offset + ab * repeated + ac * distinct, area * weight);
    };
    constexpr double first_weight = 0.109951743655322;
    orbit(0.091576213509771, first_weight);
    orbit(0.445948490915965, 1.0 / 3.0 - first_weight);
}

struct GaussNode {
    double coordinate, weight;
};

/// @brief Maps a tensor rule from the unit square onto a quad in canonical vertex order.
void add_quad(std::vector<Sample>& points, const std::array<Vector, 4>& local, Vector offset) {
    const auto u = local[1], v = local[3];
    const auto mixed = (local[2] - u) - v;
    const auto area_vector = math::cross(local[2], v - u) * 0.5;
    const double area = area_vector.norm();
    mpi::require(std::isfinite(area) && area > 0, "Face quadrature: invalid quad area");

    // Project the bilinear area vector onto the canonical face normal. This gives
    // the ordinary surface Jacobian on planar faces and preserves the mesh flux area.
    const auto normal = area_vector / area;
    const double j0 = math::dot(math::cross(u, v), normal);
    const double js = math::dot(math::cross(u, mixed), normal);
    const double jt = math::dot(math::cross(mixed, v), normal);
    const double epsilon = 64 * std::numeric_limits<double>::epsilon();
    const double minimum = j0 + std::min(0.0, js) + std::min(0.0, jt);
    mpi::require(minimum >= -epsilon * area, "Face quadrature: folded quadrilateral mapping");

    const auto append = [&](auto gauss) {
        for (const auto [s, ws] : gauss) {
            for (const auto [t, wt] : gauss)
                add_point(points, offset + u * s + v * t + mixed * (s * t), (j0 + js * s + jt * t) * ws * wt);
        }
    };
    if (mixed.norm() <= epsilon * std::max(u.norm(), v.norm())) {
        const double half_span = 0.5 / std::sqrt(3.0);
        append(std::array{GaussNode{0.5 - half_span, 0.5}, GaussNode{0.5 + half_span, 0.5}});
        return;
    }
    const double half_span = 0.5 * std::sqrt(3.0 / 5.0);
    append(std::array{GaussNode{0.5 - half_span, 5.0 / 18.0}, GaussNode{0.5, 4.0 / 9.0},
                      GaussNode{0.5 + half_span, 5.0 / 18.0}});
}

void add_face(std::vector<Sample>& points, const mesh::host::MeshPart& mesh, std::size_t face,
              std::span<const LocalIndex> nodes) {
    const std::size_t count = nodes.size();
    const std::size_t start = canonical_start(mesh, nodes); // local index of node with smallest gid
    const std::size_t step = mesh.node_gid[static_cast<std::size_t>(nodes[(start + 1) % count])] <
                             mesh.node_gid[static_cast<std::size_t>(nodes[(start + count - 1) % count])]
                             ? 1 : count - 1;

    const auto origin = vertex(mesh, nodes[start]);
    std::array<Vector, 4> local{};
    for (std::size_t k = 1; k < count; ++k)
        local[k] = vertex(mesh, nodes[(start + k * step) % count]) - origin;

    const Vector centroid{mesh.face_centroid_x[face], mesh.face_centroid_y[face], mesh.face_centroid_z[face]};
    const auto origin_offset = origin - centroid;
    if (count == 3)
        add_triangle(points, local[1], local[2], origin_offset);
    else
        add_quad(points, local, origin_offset);
}

} // namespace

FaceQuadratureData build_face_quadrature(const mesh::host::MeshPart& mesh) {
    mpi::require(mesh.n_faces >= 0 && mesh.n_nodes >= 0, "Face quadrature: negative mesh size");
    const std::size_t faces = static_cast<std::size_t>(mesh.n_faces);
    const std::size_t nodes = static_cast<std::size_t>(mesh.n_nodes);
    mpi::require(mesh.node_gid.size() == nodes && mesh.node_x.size() == nodes && mesh.node_y.size() == nodes &&
                 mesh.node_z.size() == nodes, "Face quadrature: missing mesh nodes or global IDs");
    mpi::require(mesh.face_type.size() == faces && mesh.face_centroid_x.size() == faces &&
                 mesh.face_centroid_y.size() == faces && mesh.face_centroid_z.size() == faces,
                 "Face quadrature: missing face types or centroids");
    mpi::require(mesh.face_nodes_offsets.size() == faces + 1 && mesh.face_nodes_offsets.front() == 0 &&
                 mesh.face_nodes_offsets.back() == mesh.face_nodes.size(), "Face quadrature: invalid face offsets");

    FaceQuadratureData result;
    result.offsets.reserve(faces + 1);
    result.points.reserve(4 * faces);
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
