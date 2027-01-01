#include <krona/transport/config/linear_solver.hpp>

namespace krona::transport::config {
namespace {

/// @brief Checks a solver or backend name.
/// @param value Input string.
/// @return Nonempty name.
std::string nonempty(const configuration::Value& value) {
    auto name = value.as<std::string>();
    if (name.empty()) value.fail("must not be empty");
    return name;
}

/// @brief Keeps backend defaults for omitted parameters.
/// @param section Trilinos overrides for one equation.
/// @param options Linear solver backend settings.
void read_trilinos(configuration::Section& section, linalg::TrilinosOptions& options) {
    if (auto value = section.find("orthogonalization")) options.orthogonalization = nonempty(*value);
    if (auto value = section.find("relaxation_type")) options.relaxation_type = nonempty(*value);
    if (auto value = section.find("relaxation_sweeps")) {
        options.relaxation_sweeps = value->as<std::int32_t>();
        if (*options.relaxation_sweeps <= 0) value->fail("must be positive");
    }
    if (auto value = section.find("relaxation_damping")) {
        options.relaxation_damping = value->as<std::double_t>();
        if (*options.relaxation_damping <= 0) value->fail("must be positive");
    }
    if (auto value = section.find("rbiluk_level_of_fill")) {
        options.rbiluk_level_of_fill = value->as<std::int32_t>();
        if (*options.rbiluk_level_of_fill < 0) value->fail("must be nonnegative");
    }
    options.preconditioner_update_every =
        section.read_or("preconditioner_update_every", options.preconditioner_update_every);
    if (options.preconditioner_update_every <= 0) section.fail("preconditioner_update_every must be positive");
}

} // namespace

void read_linear_solver(configuration::Section& section, linalg::SolverOptions& options) {
    using Side = linalg::PreconditioningSide;
    if (auto value = section.find("method")) options.method = nonempty(*value);
    if (auto value = section.find("preconditioner")) options.preconditioner = nonempty(*value);
    options.side = section.choice_or("side", options.side, {
        {"automatic", Side::Automatic}, {"left", Side::Left}, {"right", Side::Right}});
    options.maximum_iterations = section.read_or("maximum_iterations", options.maximum_iterations);
    options.restart_length = section.read_or("restart_length", options.restart_length);
    options.verify_residual = section.read_or("verify_residual", options.verify_residual);
    if (options.maximum_iterations < 0) section.fail("maximum_iterations must be nonnegative");
    if (options.restart_length <= 0) section.fail("restart_length must be positive");

    if (auto value = section.find("relative_tolerance"))
        options.relative_tolerance = value->as<std::double_t>();
    options.absolute_tolerance = section.read_or("absolute_tolerance", options.absolute_tolerance);
    const auto relative = options.relative_tolerance;
    if (options.absolute_tolerance < 0 || (relative && (*relative < 0 || *relative >= 1)))
        section.fail("absolute_tolerance must be nonnegative and relative_tolerance must be in [0, 1)");
    if (relative == 0 && options.absolute_tolerance == 0)
        section.fail("tolerances require at least one nonzero value");

    section.read_section("trilinos", read_trilinos, options.trilinos);
}

} // namespace krona::transport::config
