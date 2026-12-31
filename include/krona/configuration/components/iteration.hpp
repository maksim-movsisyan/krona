#pragma once

#include <krona/configuration/components/controls.hpp>
#include <krona/solvers/compressible/pseudo_time_options.hpp>
#include <krona/solvers/scalar/iteration_options.hpp>

namespace krona::configuration {

/// @brief Reads the update count and relaxation for an outer iteration.
/// @param table Settings for the equation or its outer iteration.
/// @param options Initial defaults and destination for the validated settings.
inline void read_outer_iteration(const Table& table, solvers::scalar::IterationOptions& options) {
    options = {read_positive_integer(table, "iterations", options.iterations),
               read_relaxation(table, "relaxation", options.relaxation)};
}

/// @brief Reads local pseudo-time stepping and residual stopping controls.
/// @param table Pseudo-time settings.
/// @param options Initial defaults and destination for the validated settings.
inline void read_pseudo_time(const Table& table, solvers::compressible::PseudoTimeOptions& options) {
    auto result = options;
    result.cfl = table.value_or("cfl", options.cfl);
    table.require("cfl", result.cfl > 0, "expected a positive CFL number");
    result.maximum_iterations = read_positive_integer(table, "iterations", options.maximum_iterations);
    result.relaxation = read_relaxation(table, "relaxation", options.relaxation);
    read_tolerances(table, result.relative_tolerance, result.absolute_tolerance);
    options = result;
}

} // namespace krona::configuration
