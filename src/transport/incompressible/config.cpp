#include <krona/transport/incompressible/config.hpp>

#include "equations.hpp"

#include <limits>

namespace krona::transport::incompressible {
namespace {

using configuration::Table;
using solvers::incompressible::Options;

/// @brief Reads flow material properties and force coefficients.
/// @param flow Flow section.
/// @param config Physical inputs and solver options.
void read_properties(const Table& flow, Configuration& config) {
    auto& solver = config.solver;
    if (const auto physics = flow.optional_table("physics")) {
        solver.density = physics->value_or("density", solver.density);
        config.body_force = physics->value_or("body_force", config.body_force);
        physics->require("density", solver.density > 0, "expected a positive density");
    }
    if (const auto transport = flow.optional_table("transport")) {
        config.dynamic_viscosity = transport->value_or("dynamic_viscosity", config.dynamic_viscosity);
        solver.bulk_viscosity = transport->value_or("bulk_viscosity", solver.bulk_viscosity);
        solver.transpose_viscous = transport->value_or("transpose_viscous", solver.transpose_viscous);
        transport->require("dynamic_viscosity", config.dynamic_viscosity >= 0, "expected a nonnegative viscosity");
        transport->require("bulk_viscosity", solver.bulk_viscosity >= 0, "expected a nonnegative viscosity");
    }
}

/// @brief Reads the momentum and pressure discretizations and validates extra Poisson passes.
/// @param table Numerical settings.
/// @param solver SIMPLE options.
void read_numerics(const Table& table, Options& solver) {
    input::read_spatial(table, solver.gradient, solver.reconstruction);
    if (const auto convection = table.optional_table("convection")) {
        solver.convection = convection->value_or("enabled", solver.convection);
        configuration::read_quadrature(*convection, solver.convection_quadrature,
                                       configuration::QuadratureSupport::CentroidOnly);
    }
    input::check_convection(table, solver.convection, solver.reconstruction, solver.convection_quadrature);
    if (const auto diffusion = table.optional_table("diffusion")) {
        input::read_diffusion(*diffusion, solver.nonorthogonal_correction, solver.diffusion_geometry);
        auto& count = solver.nonorthogonal_correctors;
        count = diffusion->value_or("nonorthogonal_correctors", count);
        diffusion->require("nonorthogonal_correctors", count >= 0 && count < std::numeric_limits<int>::max(),
                           "expected a nonnegative count leaving room for the initial Poisson pass");
        diffusion->require("nonorthogonal_correctors", count == 0 || solver.nonorthogonal_correction,
                           "requires nonorthogonal_correction");
    }
}

/// @brief Reads the SIMPLE iteration and checks each residual against its shared absolute floor.
/// @param table SIMPLE controls.
/// @param solver SIMPLE options.
void read_simple(const Table& table, Options& solver) {
    solver.velocity_relaxation = configuration::read_relaxation(table, "velocity_relaxation", solver.velocity_relaxation);
    solver.pressure_relaxation = configuration::read_relaxation(table, "pressure_relaxation", solver.pressure_relaxation);
    solver.max_iterations = configuration::read_positive_integer(table, "maximum_iterations", solver.max_iterations);
    solver.extrapolate_inlet_pressure = table.value_or("extrapolate_inlet_pressure", solver.extrapolate_inlet_pressure);
    solver.absolute_tolerance = table.value_or("absolute_tolerance", solver.absolute_tolerance);
    table.require("absolute_tolerance", solver.absolute_tolerance >= 0, "expected a nonnegative tolerance");
    const auto residual = [&](std::string_view key, double fallback) {
        const auto value = table.value_or(key, fallback);
        table.require(key, value >= 0 && (value > 0 || solver.absolute_tolerance > 0),
                      "expected a nonnegative tolerance and at least one positive target for this residual");
        return value;
    };
    solver.momentum_tolerance = residual("momentum_tolerance", solver.momentum_tolerance);
    solver.continuity_tolerance = residual("continuity_tolerance", solver.continuity_tolerance);
}

/// @brief Reads the global mass imbalance check for pure-Neumann pressure corrections.
/// @param table Compatibility settings.
/// @param options Tolerances and failure policy.
void read_compatibility(const Table& table, CompatibilityOptions& options) {
    options.relative_tolerance = table.value_or("relative_tolerance", options.relative_tolerance);
    options.absolute_tolerance = table.value_or("absolute_tolerance", options.absolute_tolerance);
    options.fail_on_incompatible = table.value_or("fail_on_incompatible", options.fail_on_incompatible);
    table.require("relative_tolerance", options.relative_tolerance >= 0, "expected a nonnegative tolerance");
    table.require("absolute_tolerance", options.absolute_tolerance >= 0, "expected a nonnegative tolerance");
}

} // namespace

Configuration parse_config(const Table& root) {
    const auto flow = root.table("flow");
    Configuration config;
    auto& solver = config.solver;
    read_properties(flow, config);
    if (const auto table = flow.optional_table("initial")) {
        auto& initial = config.initial;
        initial.snapshot = input::read_snapshot(*table, {"pressure", "velocity"});
        if (initial.snapshot.empty()) {
            initial.pressure = table->value_or("pressure", initial.pressure);
            initial.velocity = table->value_or("velocity", initial.velocity);
        }
    }
    if (const auto numerics = flow.optional_table("numerics")) read_numerics(*numerics, solver);
    if (const auto time = flow.optional_table("time")) {
        configuration::read_time(*time, solver.time_scheme, solver.time_step, config.steps);
        solver.transient_rhie_chow_lag = time->value_or("transient_rhie_chow_lag", solver.transient_rhie_chow_lag);
    }
    if (const auto simple = flow.optional_table("simple")) read_simple(*simple, solver);
    if (const auto linear = flow.optional_table("linear_solver")) {
        if (const auto momentum = linear->optional_table("momentum"))
            configuration::read_linear_solver(*momentum, solver.momentum_linear);
        if (const auto pressure = linear->optional_table("pressure"))
            configuration::read_linear_solver(*pressure, solver.pressure_linear);
    }
    if (const auto table = flow.optional_table("compatibility")) read_compatibility(*table, solver.compatibility);
    equations::read_thermal(flow, config);
    equations::read_turbulence(flow, config);
    input::read_output(flow, config.output);
    flow.finish();
    return config;
}

Configuration parse_config(std::string_view text) {
    return mpi::guarded([&] { return parse_config(configuration::Document::parse(text).root()); });
}

Configuration read_config(const std::filesystem::path& file, mpi::CommView comm) {
    return mpi::guarded([&] { return parse_config(configuration::read_document(file, comm).root()); });
}

} // namespace krona::transport::incompressible
