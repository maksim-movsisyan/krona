#include <krona/transport/incompressible/config.hpp>
#include <krona/configuration/file.hpp>
#include <krona/mpi/error.hpp>
#include <krona/transport/config/diffusion.hpp>
#include <krona/transport/config/gradient.hpp>
#include <krona/transport/config/linear_solver.hpp>
#include <krona/transport/config/output.hpp>
#include <krona/transport/config/quadrature.hpp>
#include <krona/transport/config/reconstruction.hpp>
#include <krona/transport/config/snapshot.hpp>
#include <krona/transport/config/time.hpp>
#include "equations.hpp"
#include <algorithm>
#include <limits>
#include <vector>

namespace krona::transport::incompressible {
namespace {

using configuration::Section;

/// @brief Reads SIMPLE spatial schemes and checks the number of extra Poisson solves.
/// @param section Numerical settings.
/// @param options Momentum and pressure solver controls.
void read_numerics(Section& section, solvers::incompressible::Options& options) {
    section.read_section("convection", [&](Section& convection) {
        options.convection = convection.read_or("enabled", options.convection);
        config::read_quadrature(convection, options.convection_quadrature);
        if (options.convection_quadrature != numerics::face_quadrature::Scheme::Centroid)
            convection.fail("SIMPLE requires centroid quadrature");
    });
    section.read_section("diffusion", [&](Section& diffusion) {
        config::read_diffusion(diffusion, options.nonorthogonal_correction, options.diffusion_geometry);
        auto& passes = options.nonorthogonal_correctors;
        passes = diffusion.read_or("nonorthogonal_correctors", passes);
        if (passes < 0 || passes == std::numeric_limits<decltype(options.nonorthogonal_correctors)>::max())
            diffusion.fail("nonorthogonal_correctors must be nonnegative and leave room for the initial Poisson pass");
        if (passes > 0 && !options.nonorthogonal_correction)
            diffusion.fail("nonorthogonal_correctors requires nonorthogonal_correction");
    });
    section.read_section("gradient", config::read_gradient, options.gradient);
    section.read_section("reconstruction", config::read_reconstruction, options.reconstruction);
    if (!options.convection && options.reconstruction.reconstructs())
        section.fail("reconstruction requires enabled momentum convection");
}

/// @brief Reads relaxation factors and stopping criteria for SIMPLE.
/// @param section Outer iteration settings.
/// @param options Flow solver controls.
void read_simple(Section& section, solvers::incompressible::Options& options) {
    options.velocity_relaxation = section.read_or("velocity_relaxation", options.velocity_relaxation);
    options.pressure_relaxation = section.read_or("pressure_relaxation", options.pressure_relaxation);
    options.momentum_tolerance = section.read_or("momentum_tolerance", options.momentum_tolerance);
    options.continuity_tolerance = section.read_or("continuity_tolerance", options.continuity_tolerance);
    options.absolute_tolerance = section.read_or("absolute_tolerance", options.absolute_tolerance);
    options.extrapolate_inlet_pressure = section.read_or("extrapolate_inlet_pressure", options.extrapolate_inlet_pressure);
    options.max_iterations = section.read_or("maximum_iterations", options.max_iterations);
    if (options.max_iterations <= 0) section.fail("maximum_iterations must be positive");
    if (options.velocity_relaxation <= 0 || options.velocity_relaxation > 1 ||
        options.pressure_relaxation <= 0 || options.pressure_relaxation > 1)
        section.fail("velocity_relaxation and pressure_relaxation must be in (0, 1]");
    if (options.momentum_tolerance < 0 || options.continuity_tolerance < 0 || options.absolute_tolerance < 0 ||
        (options.absolute_tolerance == 0 && (options.momentum_tolerance == 0 || options.continuity_tolerance == 0)))
        section.fail("requires nonnegative tolerances and a positive tolerance for each residual");
}

/// @brief Reads the compatibility check for pure-Neumann pressure corrections.
/// @param section Mass balance settings.
/// @param options Tolerances and failure policy.
void read_compatibility(Section& section, CompatibilityOptions& options) {
    options.relative_tolerance = section.read_or("relative_tolerance", options.relative_tolerance);
    options.absolute_tolerance = section.read_or("absolute_tolerance", options.absolute_tolerance);
    options.fail_on_incompatible = section.read_or("fail_on_incompatible", options.fail_on_incompatible);
    if (options.relative_tolerance < 0 || options.absolute_tolerance < 0)
        section.fail("tolerances must be nonnegative");
}

/// @brief Reads halo tags for the flow variables.
/// @param section MPI settings.
/// @param options Flow solver controls.
void read_mpi(Section& section, solvers::incompressible::Options& options) {
    options.velocity_tag = section.read_or("velocity_tag", options.velocity_tag);
    options.pressure_tag = section.read_or("pressure_tag", options.pressure_tag);
    options.pressure_correction_tag = section.read_or("pressure_correction_tag", options.pressure_correction_tag);
    options.diffusivity_tag = section.read_or("diffusivity_tag", options.diffusivity_tag);
    options.pressure_gradient_tag = section.read_or("pressure_gradient_tag", options.pressure_gradient_tag);
    options.pressure_correction_gradient_tag = section.read_or("pressure_correction_gradient_tag", options.pressure_correction_gradient_tag);
    options.velocity_derivative_tag = section.read_or("velocity_derivative_tag", options.velocity_derivative_tag);
    options.pressure_pin_tag = section.read_or("pressure_pin_tag", options.pressure_pin_tag);
}

/// @brief Checks all tags together, including defaults when [flow.mpi] is absent.
/// @param flow Parent section for diagnostics.
/// @param result Flow and active scalar equations.
void check_tags(const Section& flow, const Configuration& result) {
    const auto flow_tags = result.solver.mpi_tags();
    std::vector tags(flow_tags.begin(), flow_tags.end());
    const auto add = [&](const auto& equation) {
        if (!equation) return;
        tags.push_back(equation->solver.scalar.field_tag);
        tags.push_back(equation->solver.scalar.gradient_tag);
    };
    add(result.thermal);
    add(result.turbulence);
    std::sort(tags.begin(), tags.end());
    if (tags.front() < 0) flow.fail("MPI tags must be nonnegative");
    if (const auto duplicate = std::adjacent_find(tags.begin(), tags.end()); duplicate != tags.end())
        flow.fail("MPI tags must not overlap, repeated tag " + std::to_string(*duplicate));
}

/// @brief Checks the initial fields against the equations enabled in this run.
/// @param section Uniform fields or a restart path.
/// @param result Flow configuration with the active equations selected.
void read_initial(Section& section, Configuration& result) {
    auto& state = result.initial;
    if (config::read_snapshot(section, state.snapshot)) return;
    state.pressure = section.read_or("pressure", state.pressure);
    if (auto value = section.find("velocity")) state.velocity = value->array<StorageReal, 3>();
    if (auto value = section.find("temperature")) {
        if (!result.thermal) value->fail("temperature settings require [flow.thermal]");
        state.temperature = value->as<StorageReal>();
        if (state.temperature <= 0) value->fail("temperature must be positive");
    }
    if (result.turbulence) state.nu_tilde = section.read<StorageReal>("nu_tilde");
    else if (section.contains("nu_tilde")) section.fail("nu_tilde settings require [flow.turbulence]");
}

} // namespace

Configuration decode_config(const configuration::Document& input) {
    auto flow = input.root().section("flow");
    Configuration result;
    auto& solver = result.solver;
    flow.read_section("physics", [&](Section& physics) {
        solver.density = physics.read_or("density", solver.density);
        if (auto force = physics.find("body_force")) result.body_force = force->array<ComputeReal, 3>();
        if (solver.density <= 0) physics.fail("density must be positive");
    });
    flow.read_section("transport", [&](Section& transport) {
        result.dynamic_viscosity = transport.read_or("dynamic_viscosity", result.dynamic_viscosity);
        solver.bulk_viscosity = transport.read_or("bulk_viscosity", solver.bulk_viscosity);
        solver.transpose_viscous = transport.read_or("transpose_viscous", solver.transpose_viscous);
        if (result.dynamic_viscosity < 0 || solver.bulk_viscosity < 0)
            transport.fail("viscosities must be nonnegative");
    });
    flow.read_section("numerics", read_numerics, solver);
    flow.read_section("time", [&](Section& time) {
        config::read_time(time, solver.time_scheme, solver.time_step, result.steps);
        solver.transient_rhie_chow_lag = time.read_or("transient_rhie_chow_lag", solver.transient_rhie_chow_lag);
    });
    flow.read_section("simple", read_simple, solver);
    flow.read_section("compatibility", read_compatibility, solver.compatibility);
    flow.read_section("linear_solver", [&](Section& linear) {
        linear.read_section("momentum", config::read_linear_solver, solver.momentum_linear);
        linear.read_section("pressure", config::read_linear_solver, solver.pressure_linear);
    });

    detail::read_equations(flow, result);
    if (result.turbulence && !flow.contains("initial"))
        flow.fail("SA-neg requires flow.initial.nu_tilde or flow.initial.snapshot");
    flow.read_section("initial", read_initial, result);
    flow.read_section("mpi", read_mpi, solver);
    check_tags(flow, result);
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

} // namespace krona::transport::incompressible
