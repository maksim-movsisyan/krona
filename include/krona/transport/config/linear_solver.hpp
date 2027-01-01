#pragma once

#include <krona/configuration/section.hpp>
#include <krona/linalg/solver_options.hpp>

namespace krona::transport::config {

/// @brief Reads one linear solve and its optional backend settings.
/// @param section Linear solver settings for one equation.
/// @param options Defaults for the selected equation.
void read_linear_solver(configuration::Section& section, linalg::SolverOptions& options);

} // namespace krona::transport::config
