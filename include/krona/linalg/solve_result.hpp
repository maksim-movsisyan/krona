#pragma once

#include <limits>

namespace krona::linalg {

/// @brief Reports the solver status and any independently measured residual.
struct SolveResult {
    bool converged = false;         ///< Outcome under the requested stopping and verification policy.
    bool residual_checked = false;  ///< Whether a true residual is available for the returned iterate.
    bool krylov_converged = false;  ///< Convergence reported by the iterative solver.
    bool iterations_started = false;
    int iterations = 0;
    double residual_norm = std::numeric_limits<double>::quiet_NaN();
    double initial_residual_norm = 0;
    double rhs_norm = 0;
    double relative_residual = std::numeric_limits<double>::quiet_NaN();
    double residual_threshold = 0;
};

} // namespace krona::linalg
