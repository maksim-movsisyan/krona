#include "equations.hpp"
#include <krona/transport/config/linear_solver.hpp>
#include <krona/transport/config/reconstruction.hpp>

namespace krona::transport::incompressible::detail {
namespace {

using configuration::Section;

/// @brief Uses the same time levels, gradient and diffusion stencil as the flow.
/// @param equation Coupled field.
/// @param flow Flow solver settings.
void inherit_flow(solvers::scalar::Options& equation, const solvers::incompressible::Options& flow) {
    equation.time_scheme = flow.time_scheme;
    equation.time_step = flow.time_step;
    equation.gradient = flow.gradient;
    equation.diffusion_geometry = flow.diffusion_geometry;
    equation.nonorthogonal_correction = flow.nonorthogonal_correction;
}

/// @brief Reads settings that each coupled field can choose independently.
/// @param section Settings for one equation.
/// @param equation Scalar solve for that field.
void read_equation(Section& section, solvers::scalar::Options& equation) {
    section.read_section("reconstruction", config::read_reconstruction, equation.reconstruction);
    section.read_section("linear_solver", config::read_linear_solver, equation.linear);
    equation.field_tag = section.read_or("field_tag", equation.field_tag);
    equation.gradient_tag = section.read_or("gradient_tag", equation.gradient_tag);
    equation.outer.relaxation = section.read_or("relaxation", equation.outer.relaxation);
    if (equation.outer.relaxation <= 0 || equation.outer.relaxation > 1)
        section.fail("relaxation must be in (0, 1]");
}

/// @brief Reads the constant-property temperature equation.
/// @param section Thermal properties and temperature solver settings.
/// @param result Flow configuration.
void read_thermal(Section& section, Configuration& result) {
    auto& thermal = result.thermal.emplace();
    thermal.solver.heat_capacity = section.read<ComputeReal>("heat_capacity");
    thermal.conductivity = section.read<ComputeReal>("conductivity");
    thermal.source = section.read_or("source", thermal.source);
    if (thermal.solver.heat_capacity <= 0 || thermal.conductivity <= 0)
        section.fail("heat_capacity and conductivity must be positive");

    auto& equation = thermal.solver.scalar;
    inherit_flow(equation, result.solver);
    read_equation(section, equation);
    equation.outer.iterations = section.read_or("iterations", equation.outer.iterations);
    if (equation.outer.iterations <= 0) section.fail("iterations must be positive");
    if (!equation.deferred() && (equation.outer.iterations != 1 || equation.outer.relaxation != 1))
        section.fail("deferred updates require higher-order convection or nonorthogonal correction");
}

/// @brief Reads one turbulence equation and its nonlinear stopping criteria.
/// @param section Settings for the transported variable.
/// @param options Turbulence solver settings.
void read_turbulence_equation(Section& section, solvers::turbulence::Options& options) {
    read_equation(section, options.scalar);
    options.relative_tolerance = section.read_or("relative_tolerance", options.relative_tolerance);
    options.absolute_tolerance = section.read_or("absolute_tolerance", options.absolute_tolerance);
    if (options.relative_tolerance < 0 || options.relative_tolerance >= 1 || options.absolute_tolerance < 0)
        section.fail("requires relative_tolerance in [0, 1) and nonnegative absolute_tolerance");
}

/// @brief Selects the turbulence closure and reads its transported variables.
/// @param section Model and wall distance settings.
/// @param result Flow configuration.
void read_turbulence(Section& section, Configuration& result) {
    if (section.read<std::string>("model") != "sa_neg") section.fail("model must be sa_neg");
    if (result.dynamic_viscosity <= 0) section.fail("SA-neg requires positive flow.transport.dynamic_viscosity");

    using Method = mesh::host::WallDistanceMethod;
    auto& sa = result.turbulence.emplace();
    sa.wall_distance = section.choice_or("wall_distance", sa.wall_distance, {
        {"geometric", Method::Geometric}, {"graph", Method::Graph}});
    inherit_flow(sa.solver.scalar, result.solver);
    section.read_section("nu_tilde", read_turbulence_equation, sa.solver);
}

} // namespace

void read_equations(Section& flow, Configuration& result) {
    flow.read_section("thermal", read_thermal, result);
    flow.read_section("turbulence", read_turbulence, result);
}

} // namespace krona::transport::incompressible::detail
