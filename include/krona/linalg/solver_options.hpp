#pragma once

#include <optional>
#include <string>

namespace krona::linalg {

/// @brief Selects left preconditioning (M^-1 A) or right preconditioning (A M^-1).
enum class PreconditioningSide { Automatic, Left, Right };

/// @brief Selects the linear method and controls stopping for a distributed solve.
/// Method and preconditioner names are interpreted by the selected backend.
struct SolverOptions {
    std::string method = "GMRES";
    std::string preconditioner = "AMG";
    std::optional<double> relative_tolerance; ///< Default depends on the solver scalar.
    double absolute_tolerance = 0;
    bool verify_residual = false;             ///< Recompute b - A*x and use its norm to determine convergence.
    int maximum_iterations = 500;
    int restart_length = 50;
    PreconditioningSide side = PreconditioningSide::Automatic;
};

} // namespace krona::linalg
