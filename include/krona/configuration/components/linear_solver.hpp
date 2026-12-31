#pragma once

#include <krona/configuration/components/trilinos.hpp>

namespace krona::configuration {

/// @brief Selects which linear solver controls the calling application exposes in its input.
struct LinearCapabilities {
    bool side = true;             ///< Allow an explicit preconditioning side.
    bool zero_iterations = true;  ///< Permit a check of the initial residual without Krylov iterations.
    bool trilinos = true;         ///< Allow the nested Trilinos settings table.
};

/// @brief Reads one linear solve and its optional backend overrides.
/// @details The backend interprets method and preconditioner names. Leaving the relative tolerance
///          unset preserves the precision-dependent default in SolverOptions.
/// @param table Settings for one linear system.
/// @param options Initial defaults and destination for the validated settings.
/// @param capabilities Controls accepted by the calling application.
inline void read_linear_solver(const Table& table, linalg::SolverOptions& options,
                               LinearCapabilities capabilities = {}) {
    using Side = linalg::PreconditioningSide;
    auto result = options;
    if (auto method = read_nonempty_string(table, "method")) result.method = std::move(*method);
    if (auto name = read_nonempty_string(table, "preconditioner")) result.preconditioner = std::move(*name);
    if (const auto relative = table.optional<double>("relative_tolerance")) result.relative_tolerance = relative;
    result.absolute_tolerance = table.value_or("absolute_tolerance", options.absolute_tolerance);
    check_tolerances(table, result.relative_tolerance, result.absolute_tolerance);

    result.maximum_iterations = table.value_or("maximum_iterations", options.maximum_iterations);
    table.require("maximum_iterations", result.maximum_iterations >= (capabilities.zero_iterations ? 0 : 1),
                  capabilities.zero_iterations ? "expected a nonnegative count" : "expected a positive count");
    result.restart_length = read_positive_integer(table, "restart_length", options.restart_length);
    result.verify_residual = table.value_or("verify_residual", options.verify_residual);
    table.require("side", capabilities.side || !table.contains("side"), "preconditioning side is fixed by the caller");
    result.side = table.choice("side", options.side, {
        {"automatic", Side::Automatic}, {"left", Side::Left}, {"right", Side::Right}});

    table.require("trilinos", capabilities.trilinos || !table.contains("trilinos"), "Trilinos overrides are disabled");
    if (const auto backend = table.optional_table("trilinos")) read_trilinos(*backend, result.trilinos);
    options = std::move(result);
}

} // namespace krona::configuration
