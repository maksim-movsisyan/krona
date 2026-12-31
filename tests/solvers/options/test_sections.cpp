#include <harness/assertions.hpp>
#include <krona/configuration/document.hpp>
#include <krona/transport/compressible/config.hpp>
#include <krona/transport/incompressible/config.hpp>
#include <krona/transport/scalar/config.hpp>

#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace krona;
using configuration::Document;
using configuration::Table;

/// @brief Checks a result without requiring the MPI test runner.
/// @param condition Expected property.
/// @param message Diagnostic for a failed check.
/// @param where Call site.
void check(bool condition, std::string_view message,
           std::source_location where = std::source_location::current()) {
    test::detail::check_with(condition, message, where, test::detail::ThrowFailure{});
}

/// @brief Checks the location produced by the local reader on invalid input.
/// @tparam Read Callable taking the root table.
/// @param text Input to reject.
/// @param path Expected qualified key.
/// @param read Application reader.
template<class Read>
void reject(std::string_view text, std::string_view path, Read read) {
    const auto root = Document::parse(text, "input.toml").root();
    try {
        read(root);
    } catch (const configuration::Error& error) {
        const std::string_view message = error.what();
        check(message.starts_with("input.toml:") && message.find(" " + std::string{path} + ":") != message.npos,
              message);
        return;
    }
    throw std::runtime_error("invalid input accepted for " + std::string{path});
}

/// @brief Reads two scalars and a flow from one tree, including a literal dotted field name.
void shared() {
    const auto root = Document::parse(R"(
[scalars."a.b".initial]
value = 0.5
[scalars.dye.velocity]
value = [1, 2, 3]
impermeable_patches = ["wall"]
[scalars.dye.output]
directory = "dye"
gradients = true
every = 2
[flow.initial]
snapshot = "saved.h5"
[flow.output]
directory = "flow"
gradients = true
every = 4
)").root();
    const auto dye = transport::scalar::parse_config(root, "dye");
    const auto gas = transport::compressible::parse_config(root);
    const auto other = transport::scalar::parse_config(root, "a.b");
    root.finish();
    check(other.initial.value == 0.5 && !dye.initial.value, "separate initial fields");
    check(dye.velocity.value[2] == 3 && dye.velocity.impermeable_patches.at(0) == "wall", "advection input");
    check(dye.output.every == 2 && dye.output.gradients && dye.output.directory == "dye", "scalar output");
    check(gas.output.every == 4 && gas.output.gradients && gas.output.directory == "flow", "gas output");
    check(gas.initial.snapshot == "saved.h5" && !gas.solver.time, "steady restart");
}

/// @brief Exercises interactions of scalar schemes with the enabled physical operators.
void scalar() {
    const auto read = [](const Table& root) { (void)transport::scalar::parse_config(root, "phi"); };
    reject("[scalars.phi.initial]\nvalue=0\nsnapshot='x'", "scalars.phi.initial.value", read);
    reject("[scalars.phi.physics]\nconvection=false\n[scalars.phi.numerics.reconstruction]\nmethod='linear'",
           "scalars.phi.numerics.reconstruction", read);
    reject("[scalars.phi.physics]\nconvection=false\n[scalars.phi.numerics.convection]\nquadrature='gauss'",
           "scalars.phi.numerics.convection", read);
    reject("[scalars.phi.physics]\ndiffusion=false\n[scalars.phi.numerics.diffusion]\nnonorthogonal_correction=true",
           "scalars.phi.numerics.diffusion.nonorthogonal_correction", read);
    reject("[scalars.phi.physics]\nconvection=false\ndiffusion=false\n[scalars.phi.time]\nscheme='steady'",
           "scalars.phi.physics", read);
    reject("[scalars.phi.linear_solver]\nmaximum_iterations=0", "scalars.phi.linear_solver.maximum_iterations", read);
    reject("[scalars.phi.linear_solver.trilinos]\ntypo=1", "scalars.phi.linear_solver.trilinos.typo", read);
}

/// @brief Checks the compressible solver's physical time and single-system restrictions.
void gas() {
    const auto read = [](const Table& root) { (void)transport::compressible::parse_config(root); };
    const std::string start = "[flow.initial]\nsnapshot='gas.h5'\n";
    reject(start + "velocity=[1,0,0]", "flow.initial.velocity", read);
    reject(start + "[flow.time]\ndt=1", "flow.time.dt", read);
    reject(start + "[flow.pseudo_time]\nmaximum_iterations=3", "flow.pseudo_time.maximum_iterations", read);
    reject(start + "[flow.linear_solver]\nside='left'", "flow.linear_solver.side", read);
    reject(start + "[flow.transport]\nprandtl=0", "flow.transport.prandtl", read);
    const auto root = Document::parse(start + "[flow.time]\nscheme='backward_euler'\n"
        "[flow.pseudo_time]\niterations=7\n[flow.numerics.convection]\nflux='roe'\nquadrature='gauss'").root();
    const auto config = transport::compressible::parse_config(root);
    check(config.solver.time && config.solver.time->dt == solvers::compressible::TimeOptions{}.dt &&
          config.solver.pseudo_time.maximum_iterations == 7, "time defaults and pseudo-time overrides");
    check(config.solver.flux == numerics::riemann::Method::Roe &&
          config.solver.quadrature == numerics::face_quadrature::Scheme::Gauss, "shared convection table");
}

/// @brief Verifies the dedicated pressure defaults and SIMPLE compatibility checks.
void flow() {
    const auto read = [](const Table& root) { (void)transport::incompressible::parse_config(root); };
    reject("[flow.numerics.convection]\nquadrature='gauss'", "flow.numerics.convection.quadrature", read);
    reject("[flow.numerics.diffusion]\nnonorthogonal_correctors=1",
           "flow.numerics.diffusion.nonorthogonal_correctors", read);
    reject("[flow.simple]\ncontinuity_tolerance=0", "flow.simple.continuity_tolerance", read);
    reject("[flow.linear_solver.unknown]", "flow.linear_solver.unknown", read);
    const auto root = Document::parse(R"(
[flow.linear_solver.pressure]
maximum_iterations = 0
side = "left"
[flow.numerics.diffusion]
nonorthogonal_correction = true
nonorthogonal_correctors = 2
[flow.compatibility]
relative_tolerance = 0
absolute_tolerance = 0
)").root();
    const auto config = transport::incompressible::parse_config(root);
    const auto& pressure = config.solver.pressure_linear;
    check(pressure.method == "CG" && pressure.preconditioner == "AMG" && pressure.maximum_iterations == 0 &&
          pressure.side == linalg::PreconditioningSide::Left, "pressure solver policy");
    check(config.solver.poisson_passes() == 3 && !config.solver.diffusion_geometry.require_orthogonal,
          "nonorthogonal Poisson passes");
}

/// @brief Checks ownership of initial values and linear settings on optional equations.
void equations() {
    const auto read = [](const Table& root) { (void)transport::incompressible::parse_config(root); };
    const std::string thermal = "[flow.thermal]\nheat_capacity=2\nconductivity=3\n";
    reject("[flow.initial]\ntemperature=300", "flow.initial.temperature", read);
    reject("[flow.linear_solver.temperature]", "flow.linear_solver.temperature", read);
    reject("[flow.linear_solver.nu_tilde]", "flow.linear_solver.nu_tilde", read);
    reject(thermal + "iterations=2", "flow.thermal.iterations", read);
    reject(thermal + "[flow.initial]\nsnapshot='x'\ntemperature=300", "flow.initial.temperature", read);
    reject(thermal + "[flow.linear_solver.temperature.trilinos]\nunknown=0",
           "flow.linear_solver.temperature.trilinos.unknown", read);
    const auto root = Document::parse(thermal + R"(
[flow.initial]
snapshot = "start.h5"
[flow.turbulence]
model = "sa_neg"
relative_tolerance = 0
absolute_tolerance = 0
[flow.linear_solver.temperature]
restart_length = 12
[flow.linear_solver.nu_tilde]
restart_length = 24
[flow.output]
every = 3
)").root();
    const auto config = transport::incompressible::parse_config(root);
    root.finish();
    check(config.thermal && config.turbulence && config.thermal->solver.scalar.linear.restart_length == 12 &&
          config.turbulence->solver.scalar.linear.restart_length == 24 && config.output.every == 3,
          "shared restart with distinct systems");
}

/// @brief Checks storage and compute precision independently, including indexed array diagnostics.
void precision() {
    const auto scalar_input = "[scalars.phi.initial]\nvalue=1e-60";
    const auto gas_input = "[flow.initial]\npressure=1\ntemperature=2\nvelocity=[1,1e40,3]";
    if constexpr (std::is_same_v<StorageReal, float>) {
        reject(scalar_input, "scalars.phi.initial.value", [](const Table& t) {
            (void)transport::scalar::parse_config(t, "phi");
        });
    } else {
        const auto c = transport::scalar::parse_config(Document::parse(scalar_input).root(), "phi");
        check(c.initial.value && *c.initial.value > 0, "double storage");
    }
    if constexpr (std::is_same_v<ComputeReal, float>) {
        reject(gas_input, "flow.initial.velocity[1]", [](const Table& t) {
            (void)transport::compressible::parse_config(t);
        });
    } else {
        const auto c = transport::compressible::parse_config(Document::parse(gas_input).root());
        check(c.initial.velocity[1] > 1e39, "double computation");
    }
}
} // namespace

/// @brief Runs a local transport configuration test.
/// @param argc,argv Command-line arguments.
/// @return Zero for success and a nonzero result for failure.
int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected a case name");
        const std::string_view name = argv[1];
        if (name == "shared") shared();
        else if (name == "scalar") scalar();
        else if (name == "gas") gas();
        else if (name == "flow") flow();
        else if (name == "equations") equations();
        else if (name == "precision") precision();
        else throw std::runtime_error("unknown test name");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
