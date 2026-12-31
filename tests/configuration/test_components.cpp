#include <harness/assertions.hpp>
#include <krona/configuration/components/gradient.hpp>
#include <krona/configuration/components/iteration.hpp>
#include <krona/configuration/components/linear_solver.hpp>
#include <krona/configuration/components/output.hpp>
#include <krona/configuration/components/quadrature.hpp>
#include <krona/configuration/components/reconstruction.hpp>
#include <krona/configuration/components/time.hpp>
#include <krona/configuration/document.hpp>

#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string_view>

namespace {
using namespace krona;
using namespace krona::configuration;

/// @brief Checks a component result even in release builds.
/// @param condition Expected invariant.
/// @param message Diagnostic on failure.
/// @param where Call site.
void check(bool condition, std::string_view message,
           std::source_location where = std::source_location::current()) {
    test::detail::check_with(condition, message, where, test::detail::ThrowFailure{});
}

/// @brief Exercises one reader inside a named scope with strict validation.
/// @tparam Reader Callable taking a Table.
/// @param text TOML entries for the component.
/// @param read Reader under test.
template<class Reader>
void decode(std::string_view text, Reader read) {
    const auto root = Document::parse("[component]\n" + std::string{text}, "case.toml").root();
    read(root.table("component"));
    root.finish();
}

/// @brief Requires the failing key and source to survive component validation.
/// @tparam Reader Callable taking a Table.
/// @param text Invalid settings.
/// @param key Expected relative path.
/// @param read Reader under test.
template<class Reader>
void reject(std::string_view text, std::string_view key, Reader read) {
    try {
        decode(text, read);
    } catch (const Error& error) {
        const std::string_view message = error.what();
        check(message.starts_with("case.toml:") &&
              message.find("component." + std::string{key} + ":") != std::string_view::npos, message);
        return;
    }
    throw std::runtime_error("accepted invalid input " + std::string{text});
}

/// @brief Checks gradient overrides and preservation of a caller's default.
void gradient() {
    using namespace numerics::gradient;
    Options options;
    options.pivot_tolerance = 0.125;
    const auto read = [&](const Table& t) { read_gradient(t, options); };
    decode("method='green_gauss_face'\ninterpolation='auxiliary_weights'", read);
    check(options.scheme == Scheme::GreenGaussFace && options.interpolation == Interpolation::AuxiliaryWeights &&
          options.pivot_tolerance == 0.125, "gradient overrides");
    decode("method='green_gauss_cell'\npivot_tolerance=0.25", read);
    check(options.scheme == Scheme::GreenGaussCell && options.pivot_tolerance == 0.25, "cell gradient");
    reject("method='bad'", "method", read);
    reject("pivot_tolerance=0", "pivot_tolerance", read);
    reject("pivot_tolerance=1", "pivot_tolerance", read);
    reject("interpolation='bad'", "interpolation", read);
}

/// @brief Checks the reconstruction controls that depend on a method.
void reconstruction() {
    using namespace numerics::reconstruction;
    Options options;
    const auto read = [&](const Table& t) { read_reconstruction(t, options); };
    decode("method='muscl_kappa'\nkappa=-1\nskew_correction=false", read);
    check(options.method == Method::MusclKappa && options.kappa == -1 && !options.skew_correction, "MUSCL");
    reject("kappa=1.01", "kappa", read);
    reject("method='first_order'\ncell_limiter='barth_jespersen'", "cell_limiter", read);
    reject("method='tvd'\nkappa=0", "kappa", read);
    reject("method='quadratic'\nskew_correction=false", "skew_correction", read);
    reject("method='linear'\ntvd_limiter='minmod'", "tvd_limiter", read);
    reject("method='unknown'", "method", read);
    check(options.method == Method::MusclKappa && options.kappa == -1, "invalid input changed options");
}

/// @brief Tests cell and slope-ratio limiters and restrictions on supported defaults.
void limiters() {
    using namespace numerics::reconstruction;
    Options options;
    const auto read = [&](const Table& t) { read_reconstruction(t, options); };
    const auto restricted = [&](const Table& t) {
        read_reconstruction(t, options, CellLimiterSupport::BarthJespersenOnly);
    };
    decode("method='tvd'\ntvd_limiter='monotonized_central'\ncell_limiter='barth_jespersen'", restricted);
    check(options.tvd_limiter == RatioLimiter::MonotonizedCentral && options.cell_limiter == CellLimiter::BarthJespersen,
          "TVD with a cell limiter");
    reject("tvd_limiter='bad'", "tvd_limiter", read);
    reject("regularization=0", "regularization", read);
    reject("cell_limiter='venkatakrishnan'", "cell_limiter", restricted);
    decode("method='quadratic'\ncell_limiter='venkatakrishnan'\nregularization=0.25", read);
    check(options.method == Method::Quadratic && options.cell_limiter == CellLimiter::Venkatakrishnan &&
          options.regularization == 0.25, "quadratic with a regularized limiter");
    reject("regularization=-1", "regularization", read);
    reject("", "cell_limiter", restricted);
}

/// @brief Checks explicit and inherited quadrature rules.
void quadrature() {
    using numerics::face_quadrature::Scheme;
    Scheme rule = Scheme::Centroid;
    const auto restricted = [&](const Table& t) { read_quadrature(t, rule, QuadratureSupport::CentroidOnly); };
    reject("quadrature='gauss'", "quadrature", restricted);
    decode("quadrature='gauss'", [&](const Table& t) { read_quadrature(t, rule); });
    check(rule == Scheme::Gauss, "Gauss quadrature");
    reject("", "quadrature", restricted);
    decode("quadrature='centroid'", restricted);
    check(rule == Scheme::Centroid, "centroid quadrature");
}

/// @brief Checks caller-selected default schemes and steady/transient restrictions.
void physical_time() {
    using numerics::time::Scheme;
    auto scheme = Scheme::Steady;
    double dt = 0.25;
    int steps = 3;
    const auto read = [&](const Table& t) { read_time(t, scheme, dt, steps); };
    reject("dt=0.25", "dt", read);
    reject("steps=3", "steps", read);
    decode("scheme='backward_euler'", read);
    check(scheme == Scheme::BackwardEuler && dt == 0.25 && steps == 3, "transient defaults");
    reject("dt=0", "dt", read);
    reject("steps=-1", "steps", read);
    decode("scheme='bdf2'\ndt=0.125\nsteps=8", read);
    check(scheme == Scheme::Bdf2 && dt == 0.125 && steps == 8, "BDF2 controls");
    decode("scheme='steady'", read);
    check(scheme == Scheme::Steady, "explicit steady scheme");
}

/// @brief Checks which controls outer and pseudo-time iterations share.
void iteration() {
    solvers::scalar::IterationOptions outer;
    solvers::compressible::PseudoTimeOptions pseudo;
    const auto updates = [&](const Table& t) { read_outer_iteration(t, outer); };
    const auto step = [&](const Table& t) { read_pseudo_time(t, pseudo); };
    decode("iterations=4\nrelaxation=0.5", updates);
    check(outer.iterations == 4 && outer.relaxation == 0.5, "outer controls");
    reject("iterations=0", "iterations", updates);
    reject("relaxation=0", "relaxation", updates);
    reject("relaxation=1.1", "relaxation", step);
    reject("cfl=0", "cfl", step);
    reject("maximum_iterations=3", "maximum_iterations", step);
    decode("cfl=8\niterations=12\nabsolute_tolerance=0.25\nrelative_tolerance=0", step);
    check(pseudo.cfl == 8 && pseudo.maximum_iterations == 12 && pseudo.absolute_tolerance == 0.25 &&
          pseudo.relative_tolerance == 0, "pseudo-time controls");
}

/// @brief Exercises the two residual policies and conversion to the destination precision.
void tolerances() {
    float rel = 0.25F;
    float abs = 0;
    const auto read = [&](const Table& t) { read_tolerances(t, rel, abs); };
    reject("relative_tolerance=0", "relative_tolerance", read);
    reject("relative_tolerance=1", "relative_tolerance", read);
    reject("absolute_tolerance=-1", "absolute_tolerance", read);
    reject("absolute_tolerance=1e-60", "absolute_tolerance", read);
    decode("relative_tolerance=0", [&](const Table& t) {
        read_tolerances(t, rel, abs, TolerancePolicy::AllowBothZero);
    });
    check(rel == 0 && abs == 0, "disabled targets");
}

/// @brief Keeps backend defaults lazy and enforces per-application linear solver restrictions.
void linear() {
    linalg::SolverOptions options;
    options.method = "CG";
    options.preconditioner = "AMG";
    const auto read = [&](const Table& t) { read_linear_solver(t, options); };
    const auto restricted = [&](const Table& t) {
        read_linear_solver(t, options, {.side = false, .zero_iterations = false, .trilinos = false});
    };
    decode("", read);
    check(options.method == "CG" && options.preconditioner == "AMG" && !options.relative_tolerance &&
          options.effective_relative_tolerance<float>() == 1e-5 &&
          options.effective_relative_tolerance<double>() == 1e-10, "precision-dependent defaults");
    reject("method=''", "method", read);
    reject("maximum_iterations=-1", "maximum_iterations", read);
    reject("maximum_iterations=0", "maximum_iterations", restricted);
    reject("side='automatic'", "side", restricted);
    reject("trilinos={}", "trilinos", restricted);
    reject("restart_length=0", "restart_length", read);
    reject("relative_tolerance=0", "relative_tolerance", read);
    decode("method='GMRES'\npreconditioner='NONE'\nside='right'\nverify_residual=true\n"
           "maximum_iterations=0\nrestart_length=12\nrelative_tolerance=0\nabsolute_tolerance=0.125", read);
    check(options.method == "GMRES" && options.preconditioner == "NONE" && options.maximum_iterations == 0 &&
          options.restart_length == 12 && options.side == linalg::PreconditioningSide::Right &&
          options.verify_residual && options.relative_tolerance == 0 && options.absolute_tolerance == 0.125,
          "explicit linear controls");
}

/// @brief Checks every backend override and propagation through a nested solver table.
void trilinos() {
    linalg::TrilinosOptions options;
    const auto read = [&](const Table& t) { read_trilinos(t, options); };
    decode("orthogonalization='IMGS'\nrelaxation_type='Jacobi'\nrelaxation_sweeps=2\n"
           "relaxation_damping=1.25\nrbiluk_level_of_fill=0\npreconditioner_update_every=3", read);
    decode("relaxation_sweeps=4", read);
    check(options.orthogonalization == "IMGS" && options.relaxation_type == "Jacobi" &&
          options.relaxation_sweeps == 4 && options.relaxation_damping == 1.25 &&
          options.rbiluk_level_of_fill == 0 && options.preconditioner_update_every == 3, "backend overrides");
    reject("orthogonalization=''", "orthogonalization", read);
    reject("relaxation_sweeps=0", "relaxation_sweeps", read);
    reject("relaxation_damping=0", "relaxation_damping", read);
    reject("rbiluk_level_of_fill=-1", "rbiluk_level_of_fill", read);
    reject("preconditioner_update_every=0", "preconditioner_update_every", read);
    linalg::SolverOptions solver;
    const auto nested = [&](const Table& t) { read_linear_solver(t, solver); };
    reject("trilinos.relaxation_sweeps=0", "trilinos.relaxation_sweeps", nested);
    reject("trilinos.typo=1", "trilinos.typo", nested);
    decode("trilinos.orthogonalization='DGKS'", nested);
    check(solver.trilinos.orthogonalization == "DGKS" && !solver.trilinos.relaxation_type, "nested overrides");
}

/// @brief Verifies explicit output paths and the final-only interval.
void output() {
    std::filesystem::path directory;
    int every = 5;
    bool gradients = false;
    const auto read = [&](const Table& t) { read_output(t, directory, every, gradients); };
    decode("", read);
    check(directory.empty() && every == 5 && !gradients, "disabled output");
    reject("directory=''", "directory", read);
    reject(R"(directory="a\u0000b")", "directory", read);
    reject("every=-1", "every", read);
    decode("directory='results'\nevery=0\ngradients=true", read);
    check(directory == "results" && every == 0 && gradients, "snapshot settings");
}

/// @brief Reads independent controls from shared tables before the caller checks the scope.
void composition() {
    decode(R"(
        convection.flux = "roe"
        convection.quadrature = "gauss"
        time.scheme = "bdf2"
        time.transient_rhie_chow_lag = true
        thermal.heat_capacity = 2
        thermal.iterations = 3
        thermal.reconstruction.method = "linear"
    )", [](const Table& component) {
        const auto convection = component.table("convection");
        auto rule = numerics::face_quadrature::Scheme::Centroid;
        read_quadrature(convection, rule);
        check(convection.required<std::string>("flux") == "roe", "flux shares the convection table");
        const auto time = component.table("time");
        auto scheme = numerics::time::Scheme::Steady;
        double dt = 0.01;
        int steps = 1;
        read_time(time, scheme, dt, steps);
        check(time.required<bool>("transient_rhie_chow_lag"), "time extension");
        const auto thermal = component.table("thermal");
        solvers::scalar::IterationOptions outer;
        numerics::reconstruction::Options reconstruction;
        read_outer_iteration(thermal, outer);
        read_reconstruction(thermal.table("reconstruction"), reconstruction);
        check(thermal.required<double>("heat_capacity") == 2 && outer.iterations == 3 &&
              reconstruction.reconstructs(), "coupled equation settings");
    });
}
} // namespace

/// @brief Runs one configuration component test without initializing MPI or Kokkos.
/// @param argc,argv Command-line arguments.
/// @return Zero on success and a nonzero value on failure.
int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected one case name");
        const std::string_view name = argv[1];
        if (name == "gradient") gradient();
        else if (name == "reconstruction") reconstruction();
        else if (name == "limiters") limiters();
        else if (name == "quadrature") quadrature();
        else if (name == "time") physical_time();
        else if (name == "iteration") iteration();
        else if (name == "tolerances") tolerances();
        else if (name == "linear") linear();
        else if (name == "trilinos") trilinos();
        else if (name == "output") output();
        else if (name == "composition") composition();
        else throw std::runtime_error("unknown test name");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
