#include "input.hpp"
#include <krona/mesh/generation/primitives.hpp>

namespace krona::mesh::generation::input {
namespace {

/// @brief Reads the dimensions and position of one primitive.
/// @param section Primitive settings.
/// @param scale Length multiplier.
/// @param spec Parameters used to build the blocks.
void read_dimensions(Section& section, Real scale, PrimitiveSpec& spec) {
    if (section.contains("origin") && section.contains("center"))
        section.fail("specify at most one of origin or center");
    if (auto origin = section.find("origin")) spec.origin = vector(*origin, scale);
    if (auto center = section.find("center")) spec.origin = vector(*center, scale);
    if (auto axis = section.find("axis")) spec.axis = vector(*axis);
    if (auto length = section.find("length")) spec.length = number(*length, scale);
    else spec.length *= scale;
    if (auto radius = section.find("radius")) spec.radius = number(*radius, scale);
    if (auto start = section.find("radius_start")) spec.radius_start = number(*start, scale);
    if (auto end = section.find("radius_end")) spec.radius_end = number(*end, scale);
    if (auto inner = section.find("inner_radius")) spec.inner_radius = number(*inner, scale);
    if (auto outer = section.find("outer_radius")) spec.outer_radius = number(*outer, scale);
    if (auto size = section.find("outer_size")) {
        if (spec.type == PrimitiveType::ANNULUS) spec.outer_rect = components<2>(*size, scale);
        else if (spec.type == PrimitiveType::SPHERICAL_SHELL) spec.outer_box = components<3>(*size, scale);
        else size->fail("outer_size is valid only for annulus or spherical_shell");
    }
}

/// @brief Reads one primitive and its radial and axial distributions.
/// @param section One entry in [[primitives]].
/// @param index Position in the array.
/// @param scale Length multiplier.
/// @return Geometry, cell distribution and patch names.
PrimitiveSpec read_primitive(Section& section, std::size_t index, Real scale) {
    PrimitiveSpec spec;
    spec.name = section.read_or("name", "prim_" + std::to_string(index));
    spec.type = section.get("type").choice<PrimitiveType>({
        {"cylinder", PrimitiveType::CYLINDER}, {"annulus", PrimitiveType::ANNULUS},
        {"sphere", PrimitiveType::SPHERE}, {"spherical_shell", PrimitiveType::SPHERICAL_SHELL}});
    read_dimensions(section, scale, spec);

    if (auto value = section.find("core_fraction")) spec.core_fraction = number(*value);
    spec.cells_core = cells(section, "cells_core", spec.cells_core);
    spec.cells_radial = cells(section, "cells_radial", spec.cells_radial);
    spec.cells_axial = cells(section, "cells_axial", spec.cells_axial);
    if (auto type = section.find("radial_grading_type")) spec.radial_grading_type = grading(*type);
    if (auto value = section.find("radial_grading")) spec.radial_grading = number(*value);
    if (auto shift = section.find("radial_grading_shift")) spec.radial_grading_shift = number(*shift);
    if (auto type = section.find("axial_grading_type")) spec.axial_grading_type = grading(*type);
    if (auto value = section.find("axial_grading")) spec.axial_grading = number(*value);
    if (auto shift = section.find("axial_grading_shift")) spec.axial_grading_shift = number(*shift);

    spec.start_patch = section.read_or("start_patch", spec.start_patch);
    spec.end_patch = section.read_or("end_patch", spec.end_patch);
    spec.wall_patch = section.read_or("wall_patch", spec.wall_patch);
    spec.inner_patch = section.read_or("inner_patch", spec.inner_patch);
    spec.outer_patch = section.read_or("outer_patch", spec.outer_patch);
    return spec;
}

} // namespace

GeneratorConfig primitives(Section& root) {
    GeneratorConfig mesh;
    root.read_section("mesh", metadata, mesh.name, mesh.scale);
    const auto entries = root.get("primitives");
    std::vector<PrimitiveSpec> specs;
    specs.reserve(entries.size());
    for (std::size_t i = 0; i < entries.size(); ++i) {
        auto section = entries.at(i).section();
        specs.push_back(read_primitive(section, i, mesh.scale));
        section.require_all_read();
    }
    root.require_all_read();
    return build_primitives(mesh.name, mesh.scale, specs);
}

} // namespace krona::mesh::generation::input
