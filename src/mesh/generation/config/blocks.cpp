#include "input.hpp"
#include <krona/mesh/generation/sweep.hpp>

namespace krona::mesh::generation::input {
namespace {

/// @brief Reads a quad or hexahedron using the array sizes of the destination block.
/// @tparam Block QuadBlock2D or MacroBlock.
/// @param section One entry in [[blocks]].
/// @param index Position in the input array.
/// @return Vertex order, cell counts and grading for the block.
template<class Block>
Block read_block(Section& section, std::size_t index) {
    Block block;
    constexpr auto axes = std::tuple_size_v<decltype(block.cells)>;
    constexpr auto corners = std::tuple_size_v<decltype(block.vertices)>;
    block.name = section.read_or("name", "block_" + std::to_string(index));
    block.vertices = indices<corners>(section.get("vertices"));
    block.cells = indices<axes>(section.get("cells"));
    if (auto types = section.find("grading_type")) {
        if (types->size() != axes) types->fail("expected one grading type per axis");
        for (std::size_t i = 0; i < axes; ++i) block.grading_type[i] = grading(types->at(i));
    }
    if (auto values = section.find("grading")) block.grading = components<axes>(*values);
    if (auto shifts = section.find("grading_shift")) block.grading_shift = components<axes>(*shifts);
    return block;
}

/// @brief Reads an edge in a profile or a three-dimensional mesh.
/// @param section Edge settings.
/// @param scale Length multiplier.
/// @param planar Whether points may omit z.
/// @return Edge with scaled control points and an unscaled normal.
EdgeCurve read_edge(Section& section, Real scale, bool planar) {
    EdgeCurve edge;
    edge.vertices = indices<2>(section.get("vertices"));
    edge.type = section.get("type").choice<CurveType>({
        {"line", CurveType::LINE}, {"arc", CurveType::ARC},
        {"polyline", CurveType::POLYLINE}, {"spline", CurveType::SPLINE}});
    if (auto point = section.find("point")) edge.point = vector(*point, scale, planar);
    if (auto center = section.find("center")) edge.center = vector(*center, scale, planar);
    if (auto normal = section.find("normal")) edge.normal = vector(*normal);
    if (auto points = section.find("points")) {
        edge.points.reserve(points->size());
        for (std::size_t i = 0; i < points->size(); ++i)
            edge.points.push_back(vector(points->at(i), scale, planar));
    }
    return edge;
}

/// @brief Reads the vertices, blocks and optional curves common to both input dimensions.
/// @tparam Mesh Profile2D or GeneratorConfig.
/// @param root Document root.
/// @param mesh Destination with the appropriate block type.
template<class Mesh>
void read_blocks(Section& root, Mesh& mesh) {
    constexpr bool planar = std::same_as<Mesh, Profile2D>;
    using Block = typename decltype(mesh.blocks)::value_type;
    auto settings = root.section("mesh");
    metadata(settings, mesh.name, mesh.scale);
    const auto vertices = settings.get("vertices");
    mesh.vertices.reserve(vertices.size());
    for (std::size_t i = 0; i < vertices.size(); ++i)
        mesh.vertices.push_back(vector(vertices.at(i), mesh.scale, planar));
    settings.require_all_read();

    const auto entries = root.get("blocks");
    mesh.blocks.reserve(entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        auto section = entries.at(i).section();
        mesh.blocks.push_back(read_block<Block>(section, i));
        section.require_all_read();
    }
    if (auto edges = root.find("edges")) {
        mesh.edges.reserve(edges->size());
        for (std::size_t i = 0; i < edges->size(); ++i) {
            auto section = edges->at(i).section();
            mesh.edges.push_back(read_edge(section, mesh.scale, planar));
            section.require_all_read();
        }
    }
}

/// @brief Reads a surface attached to one block face.
/// @param section One entry in [[faces]].
/// @param scale Length multiplier.
/// @return Analytic or interpolated surface.
FaceSurface read_surface(Section& section, Real scale) {
    FaceSurface surface;
    surface.vertices = indices<4>(section.get("vertices"));
    surface.type = section.get("type").choice<SurfaceType>({
        {"coons", SurfaceType::COONS}, {"sphere", SurfaceType::SPHERE},
        {"cylinder", SurfaceType::CYLINDER}, {"cone", SurfaceType::CONE}});
    if (surface.type == SurfaceType::COONS) return surface;

    const auto key = surface.type == SurfaceType::SPHERE ? "center" : "origin";
    surface.origin = vector(section.get(key), scale);
    surface.radius = number(section.get("radius"), scale);
    if (surface.type == SurfaceType::CYLINDER) surface.axis = vector(section.get("axis"));
    if (surface.type == SurfaceType::CONE) {
        surface.end_point = vector(section.get("end_point"), scale);
        surface.end_radius = number(section.get("end_radius"), scale);
    }
    return surface;
}

} // namespace

GeneratorConfig blocks(Section& root) {
    GeneratorConfig mesh;
    read_blocks(root, mesh);
    if (auto faces = root.find("faces")) {
        mesh.faces.reserve(faces->size());
        for (std::size_t i = 0; i < faces->size(); ++i) {
            auto section = faces->at(i).section();
            mesh.faces.push_back(read_surface(section, mesh.scale));
            section.require_all_read();
        }
    }
    if (auto patches = root.find("boundaries")) {
        mesh.boundaries.reserve(patches->size());
        for (std::size_t i = 0; i < patches->size(); ++i) {
            auto section = patches->at(i).section();
            auto& patch = mesh.boundaries.emplace_back();
            patch.name = section.read_or("name", "patch_" + std::to_string(i));
            const auto faces = section.get("faces");
            patch.faces.reserve(faces.size());
            for (std::size_t j = 0; j < faces.size(); ++j)
                patch.faces.push_back({indices<4>(faces.at(j))});
            section.require_all_read();
        }
    }
    return mesh;
}

Profile2D profile(Section& root) {
    Profile2D result;
    read_blocks(root, result);
    if (auto patches = root.find("boundaries")) {
        result.boundaries.reserve(patches->size());
        for (std::size_t i = 0; i < patches->size(); ++i) {
            auto section = patches->at(i).section();
            auto& patch = result.boundaries.emplace_back();
            patch.name = section.read_or("name", "patch_" + std::to_string(i));
            const auto edges = section.get("edges");
            patch.edges.reserve(edges.size());
            for (std::size_t j = 0; j < edges.size(); ++j)
                patch.edges.push_back(indices<2>(edges.at(j)));
            section.require_all_read();
        }
    }
    return result;
}

} // namespace krona::mesh::generation::input
