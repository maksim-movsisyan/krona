#include <harness/host_runner.hpp>
#include <krona/transport/compressible/config.hpp>
#include <krona/transport/incompressible/config.hpp>
#include <krona/transport/scalar/config.hpp>

#include <array>

namespace {
using namespace krona;
using test::host::check;
using numerics::time::Scheme;

/// @brief Checks that omitted linear settings preserve the C++ options.
/// @param actual Parsed settings.
/// @param expected Settings from the owning solver.
void check_linear(const linalg::SolverOptions& actual, const linalg::SolverOptions& expected) {
    check(actual.method == expected.method && actual.preconditioner == expected.preconditioner, "method");
    check(actual.maximum_iterations == expected.maximum_iterations && actual.restart_length == expected.restart_length,
          "iteration limits");
    check(actual.relative_tolerance == expected.relative_tolerance &&
          actual.absolute_tolerance == expected.absolute_tolerance, "tolerances");
    check(actual.side == expected.side && actual.verify_residual == expected.verify_residual, "linear policy");
}

/// @brief Reads minimal inputs for each application.
void defaults(mpi::CommView) {
    const auto scalar = transport::scalar::parse_config("[scalars.phi]", "phi");
    const auto gas = transport::compressible::parse_config("[flow.initial]\npressure=1\ntemperature=300");
    const auto flow = transport::incompressible::parse_config("[flow]");
    check_linear(scalar.solver.linear, solvers::scalar::Options{}.linear);
    check_linear(gas.solver.linear, solvers::compressible::Options{}.linear);
    check_linear(flow.solver.momentum_linear, solvers::incompressible::Options{}.momentum_linear);
    check_linear(flow.solver.pressure_linear, solvers::incompressible::Options{}.pressure_linear);
    check(scalar.solver.time_scheme == Scheme::BackwardEuler && !gas.solver.time &&
          flow.solver.time_scheme == Scheme::Steady, "default time schemes");
}

/// @brief Checks that explicit input survives parsing, including a zero relative tolerance.
void overrides(mpi::CommView) {
    const auto gas = transport::compressible::parse_config(R"(
[flow.initial]
snapshot="initial.h5"
[flow.time]
scheme="bdf2"
dt=0.125
steps=4
[flow.transport]
enabled=true
bulk_viscosity=0.5
[flow.linear_solver]
method="GMRES"
preconditioner="NONE"
relative_tolerance=0
absolute_tolerance=0.25
maximum_iterations=100
restart_length=30
[flow.linear_solver.trilinos]
orthogonalization="IMGS"
)");
    const auto& linear = gas.solver.linear;
    check(linear.method == "GMRES" && linear.preconditioner == "NONE", "explicit solver");
    check(linear.maximum_iterations == 100 && linear.restart_length == 30, "explicit limits");
    check(linear.relative_tolerance == 0 && linear.absolute_tolerance == 0.25, "absolute-only convergence");
    check(linear.trilinos.orthogonalization == "IMGS", "Trilinos override");
    check(gas.solver.time && gas.solver.time->scheme == Scheme::Bdf2 &&
          gas.solver.time->dt == 0.125 && gas.steps == 4, "physical time");
    check(gas.solver.viscous_enabled && gas.solver.bulk_viscosity == 0.5, "viscous stress");
}

/// @brief Checks shared geometry and independent solver controls of coupled equations.
void coupled(mpi::CommView) {
    const auto config = transport::incompressible::parse_config(R"(
[flow.time]
scheme="backward_euler"
dt=0.25
[flow.initial]
nu_tilde=0
[flow.numerics.gradient]
method="green_gauss_cell"
[flow.numerics.diffusion]
nonorthogonal_correction=true
[flow.thermal]
heat_capacity=2
conductivity=1
[flow.turbulence]
model="sa_neg"
[flow.thermal.linear_solver]
restart_length=13
)");
    check(config.thermal && config.turbulence, "optional equations");
    const auto& temperature = config.thermal->solver.scalar;
    const auto& sa = config.turbulence->solver.scalar;
    for (const auto* equation : {&temperature, &sa}) {
        check(equation->time_scheme == Scheme::BackwardEuler && equation->time_step == 0.25, "flow time");
        check(equation->gradient.scheme == numerics::gradient::Scheme::GreenGaussCell, "gradient");
        check(equation->nonorthogonal_correction && !equation->diffusion_geometry.require_orthogonal, "geometry");
    }
    check(temperature.linear.restart_length == 13 && temperature.field_tag == 101 && sa.field_tag == 111,
          "per-equation controls");
    check_linear(sa.linear, solvers::turbulence::Options{}.scalar.linear);
}

/// @brief Reads two consumers from the same document, leaving unrelated tables alone.
void selection(mpi::CommView) {
    const auto input = configuration::Document::parse(R"(
[scalars.other.time]
scheme = false
[scalars."dye.red".numerics.reconstruction]
method = "linear"
cell_limiter = "venkatakrishnan"
regularization = 0.25
[scalars."dye.red".linear_solver]
side = "left"
[scalars."dye.red".output]
directory = "out"
gradients = true
every = 4
[flow.time]
scheme = "bdf2"
transient_rhie_chow_lag = false
[flow.numerics.diffusion]
nonorthogonal_correction = true
nonorthogonal_correctors = 2
[flow.linear_solver.pressure]
restart_length = 17
)", "case.toml");
    const auto dye = transport::scalar::decode_config(input, "dye.red");
    check(dye.solver.reconstruction.regularization == 0.25, "literal field name");
    check(dye.solver.linear.side == linalg::PreconditioningSide::Left, "preconditioning side");
    check(dye.output.gradients && dye.output.every == 4 && dye.output.directory == "out", "snapshot settings");

    const auto flow = transport::incompressible::decode_config(input);
    check(flow.solver.time_scheme == Scheme::Bdf2 && !flow.solver.transient_rhie_chow_lag, "extended time table");
    check(flow.solver.nonorthogonal_correctors == 2, "extended diffusion table");
    auto expected = solvers::incompressible::Options{}.pressure_linear;
    expected.restart_length = 17;
    check_linear(flow.solver.pressure_linear, expected);
    check_linear(flow.solver.momentum_linear, solvers::incompressible::Options{}.momentum_linear);

    try {
        (void)transport::scalar::decode_config(input, "other");
        check(false, "invalid scheme accepted");
    } catch (const configuration::Error& error) {
        check(error.source == "case.toml" && error.line == 3 && error.path == "scalars.other.time.scheme",
              "source location and selected field");
    }
}

/// @brief Checks that a bad setting fails at its own path.
/// @tparam Decode Function that reads the selected solver.
/// @param decode Call expected to throw.
/// @param path Key or table that must report the error.
template<class Decode>
void reject(Decode decode, std::string_view path) {
    try {
        decode();
        check(false, "invalid configuration accepted");
    } catch (const configuration::Error& error) {
        check(error.path == path, error.what());
    }
}

/// @brief Rejects misplaced controls, typos and incompatible solver settings.
void validation(mpi::CommView) {
    const auto simple = [](std::string_view text, std::string_view path) {
        reject([&] { (void)transport::incompressible::parse_config(text); }, path);
    };
    simple("[flow.thermal]\nheat_capacity=1\nconductivity=1\n[flow.linear_solver.temperature]",
           "flow.linear_solver.temperature");
    simple("[flow.turbulence]\nmodel='sa_neg'\nrelaxation=0.7", "flow.turbulence.relaxation");
    simple("[flow.turbulence]\nmodel='sa_neg'\n[flow.turbulence.nu_tilde.linear_solver.trilinos]\nswep=2",
           "flow.turbulence.nu_tilde.linear_solver.trilinos.swep");
    simple("[flow.initial]\npressure=0\n[flow.turbulence]\nmodel='sa_neg'", "flow.initial.nu_tilde");
    simple("[flow.numerics.convection]\nquadrature='gauss'", "flow.numerics.convection");
    simple("[flow.time]\nscheme='steady'\ndt=1", "flow.time");
    simple("[flow.linear_solver.pressure]\nrestart_length=0", "flow.linear_solver.pressure");
    simple("[flow.linear_solver.pressure.trilinos]\nrelaxation_damping=0",
           "flow.linear_solver.pressure.trilinos.relaxation_damping");
    reject([] { (void)transport::scalar::parse_config("[scalars.phi.numerics.reconstruction]\nkappa=0", "phi"); },
           "scalars.phi.numerics.reconstruction.kappa");
    reject([] { (void)transport::scalar::parse_config("[scalars.phi.initial]\nsnapshot='a'\nvalue=1", "phi"); },
           "scalars.phi.initial.snapshot");
    reject([] { (void)transport::compressible::parse_config(
        "[flow.initial]\nsnapshot='a'\n[flow.pseudo_time]\nmaximum_iterations=3"); },
        "flow.pseudo_time.maximum_iterations");
}

/// @brief Rejects two explicit zero tolerances.
void zero_tolerances(mpi::CommView) {
    (void)transport::scalar::parse_config("[scalars.phi.linear_solver]\nrelative_tolerance=0", "phi");
}

/// @brief Rejects a limiter unsupported by the compressible solver.
void unsupported_limiter(mpi::CommView) {
    (void)transport::compressible::parse_config("[flow.initial]\nsnapshot='saved.h5'\n"
        "[flow.numerics.reconstruction]\nmethod='linear'\ncell_limiter='venkatakrishnan'");
}

/// @brief Rejects a misspelled scheme even when a typed fallback exists.
void unknown_scheme(mpi::CommView) {
    (void)transport::incompressible::parse_config("[flow.time]\nscheme='unknown'");
}
} // namespace

/// @brief Runs the configuration suite.
/// @param argc,argv Command-line arguments.
/// @return Test runner status.
int main(int argc, char** argv) {
    using krona::test::host::Case;
    const std::array cases{Case{"defaults", defaults}, Case{"overrides", overrides}, Case{"coupled", coupled},
                           Case{"selection", selection}, Case{"validation", validation},
                           Case{"zero_tolerances", zero_tolerances}, Case{"unsupported_limiter", unsupported_limiter},
                           Case{"unknown_scheme", unknown_scheme}};
    return krona::test::host::run(argc, argv, "solvers.options.config", cases);
}
