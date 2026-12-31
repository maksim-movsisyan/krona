#include <krona/transport/compressible/config.hpp>
#include <krona/configuration/components/iteration.hpp>

#include "../configuration.hpp"

namespace krona::transport::compressible {
namespace {

using configuration::Table;

/// @brief Reads the molecular transport correlations and the solver's viscous stress settings.
/// @param table Transport settings.
/// @param config Application coefficients and solver controls.
void read_transport(const Table& table, Configuration& config) {
    using properties::ConductivityModel;
    using properties::ViscosityModel;
    auto& solver = config.solver;
    solver.viscous_enabled = table.value_or("enabled", solver.viscous_enabled);
    solver.bulk_viscosity = table.value_or("bulk_viscosity", solver.bulk_viscosity);
    table.require("bulk_viscosity", solver.bulk_viscosity >= 0, "expected a nonnegative viscosity");

    auto& gas = config.molecular;
    gas.viscosity = table.choice("viscosity", gas.viscosity,
        {{"constant", ViscosityModel::Constant}, {"sutherland", ViscosityModel::Sutherland}});
    gas.conductivity = table.choice("conductivity", gas.conductivity,
        {{"constant", ConductivityModel::Constant}, {"constant_prandtl", ConductivityModel::ConstantPrandtl}});
    gas.dynamic_viscosity = table.value_or("dynamic_viscosity", gas.dynamic_viscosity);
    gas.thermal_conductivity = table.value_or("thermal_conductivity", gas.thermal_conductivity);
    gas.prandtl = table.value_or("prandtl", gas.prandtl);
    gas.reference_viscosity = table.value_or("reference_viscosity", gas.reference_viscosity);
    gas.reference_temperature = table.value_or("reference_temperature", gas.reference_temperature);
    gas.sutherland_temperature = table.value_or("sutherland_temperature", gas.sutherland_temperature);
    table.require("dynamic_viscosity", gas.dynamic_viscosity >= 0, "expected a nonnegative viscosity");
    table.require("thermal_conductivity", gas.thermal_conductivity >= 0, "expected a nonnegative conductivity");
    table.require("prandtl", gas.prandtl > 0, "expected a positive Prandtl number");
    table.require("reference_viscosity", gas.reference_viscosity > 0, "expected a positive viscosity");
    table.require("reference_temperature", gas.reference_temperature > 0, "expected a positive temperature");
    table.require("sutherland_temperature", gas.sutherland_temperature >= 0, "expected a nonnegative temperature");
}

/// @brief Reads a complete primitive state or a restart path.
/// @param table Initial conditions.
/// @param initial Application data for initialization.
void read_initial(const Table& table, InitialOptions& initial) {
    initial.snapshot = input::read_snapshot(table, {"pressure", "temperature", "velocity"});
    if (!initial.snapshot.empty()) return;
    initial.pressure = table.required<ComputeReal>("pressure");
    initial.temperature = table.required<ComputeReal>("temperature");
    initial.velocity = table.value_or("velocity", initial.velocity);
    table.require("pressure", initial.pressure > 0, "expected a positive pressure");
    table.require("temperature", initial.temperature > 0, "expected a positive temperature");
}

/// @brief Combines the Riemann flux with the discretizations available for primitive variables.
/// @param table Numerical settings.
/// @param solver Solver controls.
void read_numerics(const Table& table, solvers::compressible::Options& solver) {
    input::read_spatial(table, solver.gradient, solver.reconstruction,
                        configuration::CellLimiterSupport::BarthJespersenOnly);
    if (const auto convection = table.optional_table("convection")) {
        using Flux = numerics::riemann::Method;
        solver.flux = convection->choice("flux", solver.flux,
            {{"hllc", Flux::Hllc}, {"hll", Flux::Hll}, {"rusanov", Flux::Rusanov}, {"roe", Flux::Roe}});
        configuration::read_quadrature(*convection, solver.quadrature);
    }
}

/// @brief Maps a steady scheme to an absent physical time integrator.
/// @param table Physical time settings.
/// @param config Physical integrator and application step count.
void read_physical_time(const Table& table, Configuration& config) {
    using numerics::time::Scheme;
    auto& time = config.solver.time;
    auto physical = time.value_or(solvers::compressible::TimeOptions{});
    if (!time) physical.scheme = Scheme::Steady;
    configuration::read_time(table, physical.scheme, physical.dt, config.steps);
    if (physical.scheme == Scheme::Steady) time.reset();
    else time = physical;
}

} // namespace

Configuration parse_config(const Table& root) {
    const auto flow = root.table("flow");
    Configuration config;
    auto& solver = config.solver;
    if (const auto physics = flow.optional_table("physics")) {
        config.gamma = physics->value_or("gamma", config.gamma);
        config.gas_constant = physics->value_or("gas_constant", config.gas_constant);
        physics->require("gamma", config.gamma > 1, "expected a ratio greater than one");
        physics->require("gas_constant", config.gas_constant > 0, "expected a positive gas constant");
    }
    read_initial(flow.table("initial"), config.initial);
    if (const auto transport = flow.optional_table("transport")) read_transport(*transport, config);
    if (const auto numerics = flow.optional_table("numerics")) read_numerics(*numerics, solver);
    if (const auto time = flow.optional_table("time")) read_physical_time(*time, config);
    if (const auto pseudo = flow.optional_table("pseudo_time"))
        configuration::read_pseudo_time(*pseudo, solver.pseudo_time);
    if (const auto linear = flow.optional_table("linear_solver"))
        configuration::read_linear_solver(*linear, solver.linear, input::single_system);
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

} // namespace krona::transport::compressible
