#include <krona/transport/compressible/config.hpp>
#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>
#include <krona/transport/config/gradient.hpp>
#include <krona/transport/config/linear_solver.hpp>
#include <krona/transport/config/output.hpp>
#include <krona/transport/config/quadrature.hpp>
#include <krona/transport/config/reconstruction.hpp>
#include <krona/transport/config/snapshot.hpp>
#include <krona/transport/config/time.hpp>

namespace krona::transport::compressible {
namespace {

using configuration::Section;

/// @brief Reads the stress and heat transfer models.
/// @param section Molecular transport settings.
/// @param result Gas properties and viscous operator settings.
void read_transport(Section& section, Configuration& result) {
    using properties::ViscosityModel;
    using properties::ConductivityModel;
    auto& solver = result.solver;
    auto& gas = result.molecular;
    solver.viscous_enabled = section.read_or("enabled", solver.viscous_enabled);
    solver.bulk_viscosity = section.read_or("bulk_viscosity", solver.bulk_viscosity);
    gas.viscosity = section.choice_or("viscosity", gas.viscosity, {
        {"constant", ViscosityModel::Constant}, {"sutherland", ViscosityModel::Sutherland}});
    gas.conductivity = section.choice_or("conductivity", gas.conductivity, {
        {"constant", ConductivityModel::Constant}, {"constant_prandtl", ConductivityModel::ConstantPrandtl}});
    gas.dynamic_viscosity = section.read_or("dynamic_viscosity", gas.dynamic_viscosity);
    gas.thermal_conductivity = section.read_or("thermal_conductivity", gas.thermal_conductivity);
    gas.prandtl = section.read_or("prandtl", gas.prandtl);
    gas.reference_viscosity = section.read_or("reference_viscosity", gas.reference_viscosity);
    gas.reference_temperature = section.read_or("reference_temperature", gas.reference_temperature);
    gas.sutherland_temperature = section.read_or("sutherland_temperature", gas.sutherland_temperature);
    if (gas.dynamic_viscosity < 0 || solver.bulk_viscosity < 0 || gas.thermal_conductivity < 0 ||
        gas.prandtl <= 0 || gas.reference_viscosity <= 0 || gas.reference_temperature <= 0 ||
        gas.sutherland_temperature < 0)
        section.fail("invalid molecular coefficient or reference state");
}

/// @brief Reads the spatial schemes supported by the compressible solver.
/// @param section Numerical settings.
/// @param solver Solver options.
void read_numerics(Section& section, solvers::compressible::Options& solver) {
    section.read_section("convection", [&](Section& convection) {
        using Flux = numerics::riemann::Method;
        solver.flux = convection.choice_or("flux", solver.flux, {
            {"hllc", Flux::Hllc}, {"hll", Flux::Hll}, {"rusanov", Flux::Rusanov}, {"roe", Flux::Roe}});
        config::read_quadrature(convection, solver.quadrature);
    });
    section.read_section("gradient", config::read_gradient, solver.gradient);
    section.read_section("reconstruction", [&](Section& reconstruction) {
        config::read_reconstruction(reconstruction, solver.reconstruction);
        if (solver.reconstruction.cell_limiter == numerics::reconstruction::CellLimiter::Venkatakrishnan)
            reconstruction.fail("compressible flow does not support cell_limiter = 'venkatakrishnan'");
    });
}

/// @brief Reads the nonlinear iterations for a steady solve or one physical step.
/// @param section Pseudo-time controls.
/// @param step Update and stopping criteria.
void read_pseudo_time(Section& section, solvers::compressible::PseudoTimeOptions& step) {
    step.cfl = section.read_or("cfl", step.cfl);
    step.relaxation = section.read_or("relaxation", step.relaxation);
    step.absolute_tolerance = section.read_or("absolute_tolerance", step.absolute_tolerance);
    step.relative_tolerance = section.read_or("relative_tolerance", step.relative_tolerance);
    step.maximum_iterations = section.read_or("iterations", step.maximum_iterations);
    if (step.maximum_iterations <= 0) section.fail("iterations must be positive");
    if (step.cfl <= 0 || step.relaxation <= 0 || step.relaxation > 1)
        section.fail("requires cfl > 0 and relaxation in (0, 1]");
    if (step.absolute_tolerance < 0 || step.relative_tolerance < 0 || step.relative_tolerance >= 1 ||
        (step.absolute_tolerance == 0 && step.relative_tolerance == 0))
        section.fail("requires absolute_tolerance >= 0, relative_tolerance in [0, 1) and a positive tolerance");
}

} // namespace

Configuration decode_config(const configuration::Document& input) {
    auto flow = input.root().section("flow");
    Configuration result;
    auto& solver = result.solver;
    flow.read_section("transport", read_transport, result);
    flow.read_section("physics", [&](Section& physics) {
        result.gamma = physics.read_or("gamma", result.gamma);
        result.gas_constant = physics.read_or("gas_constant", result.gas_constant);
        if (result.gamma <= 1 || result.gas_constant <= 0)
            physics.fail("requires gamma > 1 and gas_constant > 0");
    });

    auto initial = flow.section("initial");
    auto& state = result.initial;
    if (!config::read_snapshot(initial, state.snapshot)) {
        state.pressure = initial.read<std::double_t>("pressure");
        state.temperature = initial.read<std::double_t>("temperature");
        if (auto velocity = initial.find("velocity")) state.velocity = velocity->array<std::double_t, 3>();
        if (state.pressure <= 0 || state.temperature <= 0)
            initial.fail("pressure and temperature must be positive");
    }
    initial.require_all_read();

    flow.read_section("numerics", read_numerics, solver);
    flow.read_section("time", [&](Section& time) {
        using numerics::time::Scheme;
        auto physical = solver.time.value_or(solvers::compressible::TimeOptions{});
        if (!solver.time) physical.scheme = Scheme::Steady;
        config::read_time(time, physical.scheme, physical.dt, result.steps);
        if (physical.scheme == Scheme::Steady) solver.time.reset();
        else solver.time = physical;
    });
    flow.read_section("pseudo_time", read_pseudo_time, solver.pseudo_time);
    flow.read_section("linear_solver", config::read_linear_solver, solver.linear);
    if (solver.linear.maximum_iterations == 0) flow.fail("linear_solver.maximum_iterations must be positive");
    flow.read_section("output", config::read_output, result.output);
    flow.require_all_read();
    return result;
}

Configuration parse_config(std::string_view text) {
    return decode_config(configuration::Document::parse(text));
}

Configuration read_config(const std::filesystem::path& file, mpi::CommView comm) {
    return mpi::guarded([&] {
        return decode_config(configuration::read_file(file, comm));
    });
}

} // namespace krona::transport::compressible
