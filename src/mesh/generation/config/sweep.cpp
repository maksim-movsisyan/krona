#include "input.hpp"
#include <krona/mesh/generation/sweep.hpp>

namespace krona::mesh::generation::input {
namespace {

/// @brief Reads the distribution of layers and the names of the two caps.
/// @tparam Options ExtrudeOptions or RevolveOptions.
/// @param section Sweep settings.
/// @param options Layer and cap defaults to update.
template<class Options>
void read_layers(Section& section, Options& options) {
    options.cells = cells(section, "cells", options.cells);
    if (auto type = section.find("grading_type")) options.grading_type = grading(*type);
    if (auto value = section.find("grading")) options.grading = number(*value);
    if (auto shift = section.find("grading_shift")) options.grading_shift = number(*shift);
    options.start_patch = section.read_or("start_patch", options.start_patch);
    options.end_patch = section.read_or("end_patch", options.end_patch);
    section.require_all_read();
}

} // namespace

GeneratorConfig sweep(Section& root) {
    if (root.contains("faces")) root.fail("a swept profile uses edges instead of faces");
    const auto base = profile(root);
    if (auto extrude = root.find("extrude")) {
        auto section = extrude->section();
        ExtrudeOptions options;
        options.vector = vector(section.get("vector"), base.scale);
        read_layers(section, options);
        return extrude_2d(base, options);
    }

    auto section = root.section("revolve");
    RevolveOptions options;
    if (auto origin = section.find("origin")) options.origin = vector(*origin, base.scale);
    options.axis = vector(section.get("axis"));
    if (auto angle = section.find("angle_deg")) options.angle_deg = number(*angle);
    read_layers(section, options);
    return revolve_2d(base, options);
}

} // namespace krona::mesh::generation::input
