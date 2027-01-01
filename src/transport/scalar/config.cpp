#include <krona/transport/scalar/config.hpp>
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

namespace krona::transport::scalar {
namespace {

using configuration::Section;

/// @brief Checks spatial schemes against the enabled transport terms.
/// @param section Numerical settings for the selected field.
/// @param solver Scalar solver settings.
void read_numerics(Section& section, solvers::scalar::Options& solver) {
    section.read_section("gradient", config::read_gradient, solver.gradient);
    section.read_section("reconstruction", config::read_reconstruction, solver.reconstruction);
    section.read_section("convection", config::read_quadrature, solver.convection_quadrature);
    section.read_section("diffusion", config::read_diffusion, solver.nonorthogonal_correction, solver.diffusion_geometry);
    if (!solver.convection && solver.convection_quadrature == numerics::face_quadrature::Scheme::Gauss)
        section.fail("Gauss quadrature requires enabled convection");
    if (!solver.convection && solver.reconstruction.reconstructs())
        section.fail("reconstruction requires enabled convection");
    if (!solver.diffusion && solver.nonorthogonal_correction)
        section.fail("diffusion correction requires enabled diffusion");
}

/// @brief Reads the prescribed velocity and patches with zero mass flux.
/// @param section Velocity settings.
/// @param velocity Uniform velocity and patch names.
void read_velocity(Section& section, VelocityOptions& velocity) {
    if (auto value = section.find("value")) velocity.value = value->array<std::double_t, 3>();
    if (auto patches = section.find("impermeable_patches")) {
        for (std::size_t i = 0; i < patches->size(); ++i) {
            const auto entry = patches->at(i);
            auto name = entry.as<std::string>();
            if (name.empty()) entry.fail("patch name must not be empty");
            velocity.impermeable_patches.push_back(std::move(name));
        }
    }
}

} // namespace

Configuration decode_config(const configuration::Document& input, std::string_view field) {
    auto scalars = input.root().section("scalars");
    if (field.empty()) scalars.fail("field name must not be empty");
    auto selected = scalars.section(field);
    Configuration result;
    result.field = field;
    auto& solver = result.solver;

    selected.read_section("physics", [&](Section& physics) {
        result.density = physics.read_or("density", result.density);
        result.diffusion = physics.read_or("diffusion_coefficient", result.diffusion);
        solver.convection = physics.read_or("convection", solver.convection);
        solver.diffusion = physics.read_or("diffusion", solver.diffusion);
        if (result.density <= 0 || result.diffusion < 0 || (solver.diffusion && result.diffusion == 0))
            physics.fail("density and enabled diffusion coefficient must be positive");
    });
    selected.read_section("initial", [&](Section& initial) {
        if (config::read_snapshot(initial, result.initial.snapshot)) return;
        if (auto value = initial.find("value")) result.initial.value = value->as<std::double_t>();
    });
    selected.read_section("velocity", read_velocity, result.velocity);
    selected.read_section("source", [&](Section& source) {
        if (auto type = source.find("type"); type && type->as<std::string>() != "constant")
            type->fail("source type must be constant");
        result.source = source.read_or("value", result.source);
    });
    selected.read_section("numerics", read_numerics, solver);
    selected.read_section("time", config::read_time, solver.time_scheme, solver.time_step, result.steps);
    if (solver.time_scheme == numerics::time::Scheme::Steady && !solver.convection && !solver.diffusion)
        selected.fail("steady transport requires convection or diffusion");
    selected.read_section("outer_iteration", [&](Section& outer) {
        auto& options = solver.outer;
        options.iterations = outer.read_or("iterations", options.iterations);
        options.relaxation = outer.read_or("relaxation", options.relaxation);
        if (options.iterations <= 0) outer.fail("iterations must be positive");
        if (options.relaxation <= 0 || options.relaxation > 1) outer.fail("relaxation must be in (0, 1]");
    });
    selected.read_section("linear_solver", config::read_linear_solver, solver.linear);
    if (solver.linear.maximum_iterations == 0) selected.fail("linear_solver.maximum_iterations must be positive");
    selected.read_section("output", config::read_output, result.output);
    selected.require_all_read();
    return result;
}

Configuration parse_config(std::string_view text, std::string_view field) {
    return decode_config(configuration::Document::parse(text), field);
}

Configuration read_config(const std::filesystem::path& file, std::string_view field, mpi::CommView comm) {
    return mpi::guarded([&] {
        return decode_config(configuration::read_file(file, comm), field);
    });
}

} // namespace krona::transport::scalar
