#pragma once

#include <krona/configuration/components/iteration.hpp>
#include <krona/transport/incompressible/config.hpp>

#include "../configuration.hpp"

namespace krona::transport::incompressible::equations {

using configuration::Table;

/// @brief Finds an optional equation and checks ownership of its initial and linear settings.
/// @param flow Flow table shared by the equations.
/// @param section Name of the equation's settings table.
/// @param field Field name in the initial and linear solver tables.
/// @return Settings when this equation is active.
[[nodiscard]] inline std::optional<Table> equation_table(const Table& flow, std::string_view section,
                                                         std::string_view field) {
    const auto equation = flow.optional_table(section);
    const auto initial = flow.optional_table("initial");
    if (!equation) {
        const auto linear = flow.optional_table("linear_solver");
        const auto reason = std::string{field} + " settings require [flow." + std::string{section} + "]";
        if (initial) initial->require(field, !initial->contains(field), reason);
        if (linear) linear->require(field, !linear->contains(field), reason);
    } else if (initial && initial->contains("snapshot")) {
        initial->require(field, !initial->contains(field), "mutually exclusive with snapshot");
    }
    return equation;
}

/// @brief Inherits the discretizations shared with SIMPLE and reads the independent field controls.
/// @param flow Parent flow table.
/// @param table Equation settings.
/// @param field Name of the linear system.
/// @param momentum Resolved SIMPLE options.
/// @param equation Solver controls owned by this equation.
inline void read_coupled_scalar(const Table& flow, const Table& table, std::string_view field,
                                const solvers::incompressible::Options& momentum,
                                solvers::scalar::Options& equation) {
    equation.time_scheme = momentum.time_scheme;
    equation.time_step = momentum.time_step;
    equation.gradient = momentum.gradient;
    equation.diffusion_geometry = momentum.diffusion_geometry;
    equation.nonorthogonal_correction = momentum.nonorthogonal_correction;
    if (const auto reconstruction = table.optional_table("reconstruction"))
        configuration::read_reconstruction(*reconstruction, equation.reconstruction);
    if (const auto systems = flow.optional_table("linear_solver")) {
        if (const auto linear = systems->optional_table(field))
            configuration::read_linear_solver(*linear, equation.linear);
    }
}

/// @brief Reads the temperature equation and checks whether deferred updates can be used.
/// @param flow Shared flow settings.
/// @param config Flow configuration after reading the time scheme and diffusion geometry.
inline void read_thermal(const Table& flow, Configuration& config) {
    const auto table = equation_table(flow, "thermal", "temperature");
    if (!table) return;
    auto& thermal = config.thermal.emplace();
    thermal.solver.heat_capacity = table->required<ComputeReal>("heat_capacity");
    thermal.conductivity = table->required<ComputeReal>("conductivity");
    thermal.source = table->value_or("source", thermal.source);
    table->require("heat_capacity", thermal.solver.heat_capacity > 0, "expected a positive heat capacity");
    table->require("conductivity", thermal.conductivity > 0, "expected a positive conductivity");
    if (const auto initial = flow.optional_table("initial"); initial && config.initial.snapshot.empty()) {
        auto& temperature = config.initial.temperature;
        temperature = initial->value_or("temperature", temperature);
        initial->require("temperature", temperature > 0, "expected a positive temperature");
    }

    auto& equation = thermal.solver.scalar;
    read_coupled_scalar(flow, *table, "temperature", config.solver, equation);
    configuration::read_outer_iteration(*table, equation.outer);
    if (!equation.deferred()) {
        constexpr auto reason = "deferred updates require higher-order convection or nonorthogonal correction";
        table->require("iterations", equation.outer.iterations == 1, reason);
        table->require("relaxation", equation.outer.relaxation == 1, reason);
    }
}

/// @brief Reads SA-neg initialization, incoming values and solver controls.
/// @param flow Shared flow settings.
/// @param config Flow configuration after reading the molecular viscosity and the start mode.
inline void read_turbulence(const Table& flow, Configuration& config) {
    const auto table = equation_table(flow, "turbulence", "nu_tilde");
    if (!table) return;
    table->require("model", table->required<std::string>("model") == "sa_neg", "model must be sa_neg");
    if (!(config.dynamic_viscosity > 0))
        flow.table("transport").error("dynamic_viscosity", "SA-neg requires positive flow.transport.dynamic_viscosity");

    using Method = mesh::host::WallDistanceMethod;
    auto& sa = config.turbulence.emplace();
    sa.wall_distance = table->choice("wall_distance", sa.wall_distance,
        {{"geometric", Method::Geometric}, {"graph", Method::Graph}});
    if (config.initial.snapshot.empty())
        config.initial.nu_tilde = flow.table("initial").required<StorageReal>("nu_tilde");
    sa.inlet = table->optional<ComputeReal>("inlet");
    sa.backflow = table->optional<ComputeReal>("backflow");

    auto& equation = sa.solver.scalar;
    read_coupled_scalar(flow, *table, "nu_tilde", config.solver, equation);
    equation.outer.relaxation = configuration::read_relaxation(*table, "relaxation", equation.outer.relaxation);
    configuration::read_tolerances(*table, sa.solver.relative_tolerance, sa.solver.absolute_tolerance,
                                   configuration::TolerancePolicy::AllowBothZero);
}

} // namespace krona::transport::incompressible::equations
