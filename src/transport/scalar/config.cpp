#include <krona/transport/scalar/config.hpp>
#include <krona/configuration/components/iteration.hpp>

#include "../configuration.hpp"

namespace krona::transport::scalar {
namespace {

using configuration::Table;

/// @brief Reads the uniform material properties and active transport operators.
/// @param table Physics settings.
/// @param config Application coefficients and solver controls.
void read_physics(const Table& table, Configuration& config) {
    config.density = table.value_or("density", config.density);
    config.diffusion = table.value_or("diffusion_coefficient", config.diffusion);
    config.solver.convection = table.value_or("convection", config.solver.convection);
    config.solver.diffusion = table.value_or("diffusion", config.solver.diffusion);
    table.require("density", config.density > 0, "expected a positive density");
    table.require("diffusion_coefficient", config.diffusion >= 0 && (!config.solver.diffusion || config.diffusion > 0),
                  "expected a nonnegative coefficient, positive when diffusion is enabled");
}

/// @brief Reads the prescribed advection velocity and patches with no through-flow.
/// @param table Velocity settings.
/// @param velocity Application data used to build the mass flux.
void read_velocity(const Table& table, VelocityOptions& velocity) {
    velocity.value = table.value_or("value", velocity.value);
    if (auto names = table.optional<std::vector<std::string>>("impermeable_patches"))
        velocity.impermeable_patches = std::move(*names);
    for (const auto& name : velocity.impermeable_patches)
        table.require("impermeable_patches", !name.empty(), "expected nonempty patch names");
}

/// @brief Checks the selected schemes against the active transport operators.
/// @param table Numerical settings for this scalar.
/// @param solver Options with the physics switches already resolved.
void read_numerics(const Table& table, solvers::scalar::Options& solver) {
    input::read_spatial(table, solver.gradient, solver.reconstruction);
    if (const auto convection = table.optional_table("convection"))
        configuration::read_quadrature(*convection, solver.convection_quadrature);
    input::check_convection(table, solver.convection, solver.reconstruction, solver.convection_quadrature);
    if (const auto diffusion = table.optional_table("diffusion")) {
        input::read_diffusion(*diffusion, solver.nonorthogonal_correction, solver.diffusion_geometry);
        diffusion->require("nonorthogonal_correction", solver.diffusion || !solver.nonorthogonal_correction,
                           "diffusion correction requires enabled diffusion");
    }
}

} // namespace

Configuration parse_config(const Table& root, std::string_view field) {
    root.require("scalars", !field.empty(), "field name must not be empty");
    const auto section = root.table("scalars").table(field);
    Configuration config;
    config.field = field;
    auto& solver = config.solver;
    if (const auto physics = section.optional_table("physics")) read_physics(*physics, config);
    if (const auto initial = section.optional_table("initial")) {
        config.initial.snapshot = input::read_snapshot(*initial, {"value"});
        config.initial.value = initial->optional<StorageReal>("value");
    }
    if (const auto velocity = section.optional_table("velocity")) read_velocity(*velocity, config.velocity);
    if (const auto source = section.optional_table("source")) {
        source->require("type", source->value_or("type", "constant") == "constant", "expected a constant source");
        config.source = source->value_or("value", config.source);
    }
    if (const auto numerics = section.optional_table("numerics")) read_numerics(*numerics, solver);
    if (const auto time = section.optional_table("time"))
        configuration::read_time(*time, solver.time_scheme, solver.time_step, config.steps);
    if (const auto outer = section.optional_table("outer_iteration"))
        configuration::read_outer_iteration(*outer, solver.outer);
    if (const auto linear = section.optional_table("linear_solver"))
        configuration::read_linear_solver(*linear, solver.linear, input::single_system);
    input::read_output(section, config.output);
    section.require("physics", solver.time_scheme != numerics::time::Scheme::Steady || solver.convection || solver.diffusion,
                    "steady transport requires convection or diffusion");
    section.finish();
    return config;
}

Configuration parse_config(std::string_view text, std::string_view field) {
    return mpi::guarded([&] { return parse_config(configuration::Document::parse(text).root(), field); });
}

Configuration read_config(const std::filesystem::path& file, std::string_view field, mpi::CommView comm) {
    return mpi::guarded([&] { return parse_config(configuration::read_document(file, comm).root(), field); });
}

} // namespace krona::transport::scalar
