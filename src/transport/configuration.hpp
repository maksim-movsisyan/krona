#pragma once

#include <krona/configuration/components/gradient.hpp>
#include <krona/configuration/components/linear_solver.hpp>
#include <krona/configuration/components/output.hpp>
#include <krona/configuration/components/quadrature.hpp>
#include <krona/configuration/components/reconstruction.hpp>
#include <krona/configuration/components/time.hpp>
#include <krona/configuration/file.hpp>
#include <krona/transport/output_options.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>

namespace krona::transport::input {

using configuration::Table;

/// @brief Controls exposed by applications with a single linear system.
inline constexpr configuration::LinearCapabilities single_system{.side = false, .zero_iterations = false};

/// @brief Reads an optional restart path and rejects conflicting uniform initial values.
/// @param table Initial conditions shared by the participating equations.
/// @param fields Uniform fields owned by this reader.
/// @return Restart path, or an empty path for a uniform start.
[[nodiscard]] inline std::filesystem::path read_snapshot(const Table& table,
                                                         std::initializer_list<std::string_view> fields) {
    const auto path = configuration::read_nonempty_string(table, "snapshot");
    if (!path) return {};
    for (auto field : fields)
        table.require(field, !table.contains(field), "mutually exclusive with snapshot");
    return *path;
}

/// @brief Reads the common spatial choices from a numerics table.
/// @param table Numerical discretization settings.
/// @param gradient Gradient options supplied by the solver.
/// @param reconstruction Face reconstruction options supplied by the solver.
/// @param support Limiters available for this equation.
inline void read_spatial(const Table& table, numerics::gradient::Options& gradient,
                         numerics::reconstruction::Options& reconstruction,
                         configuration::CellLimiterSupport support = configuration::CellLimiterSupport::BarthJespersenAndVenkatakrishnan) {
    if (const auto child = table.optional_table("gradient")) 
        configuration::read_gradient(*child, gradient);
    if (const auto child = table.optional_table("reconstruction"))
        configuration::read_reconstruction(*child, reconstruction, support);
}

/// @brief Reads geometry controls shared by scalar and momentum diffusion.
/// @param table Diffusion settings.
/// @param correction Whether to apply the explicit nonorthogonal correction.
/// @param geometry Geometry checks for the selected approximation.
inline void read_diffusion(const Table& table, bool& correction, scalar::diffusion::DiffusionOptions& geometry) {
    correction = table.value_or("nonorthogonal_correction", correction);
    geometry.require_orthogonal = table.value_or("require_orthogonal", !correction);
    geometry.orthogonality_tolerance = table.value_or("orthogonality_tolerance", geometry.orthogonality_tolerance);
    table.require("orthogonality_tolerance", geometry.orthogonality_tolerance >= 0 &&
                  geometry.orthogonality_tolerance < 1, "expected a value in [0, 1)");
}

/// @brief Checks the high-order controls that need an active convection operator.
/// @param table Numerical discretization settings.
/// @param enabled Whether this equation assembles convection.
/// @param reconstruction Selected reconstruction.
/// @param quadrature Face integration rule.
inline void check_convection(const Table& table, bool enabled, 
                             const numerics::reconstruction::Options& reconstruction,
                             numerics::face_quadrature::Scheme quadrature) {
    if (enabled) return;
    table.require("reconstruction", !reconstruction.reconstructs(), "reconstruction requires enabled convection");
    table.require("convection", quadrature != numerics::face_quadrature::Scheme::Gauss,
                  "Gauss quadrature requires enabled convection");
}

/// @brief Reads the application's optional snapshot schedule.
/// @param section Section that owns the output table.
/// @param output Application output controls.
inline void read_output(const Table& section, OutputOptions& output) {
    if (const auto table = section.optional_table("output"))
        configuration::read_output(*table, output.directory, output.every, output.gradients);
}

} // namespace krona::transport::input
