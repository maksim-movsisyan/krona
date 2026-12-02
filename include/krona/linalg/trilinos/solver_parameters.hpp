#pragma once

#include <Teuchos_ParameterList.hpp>

namespace krona::linalg::trilinos {

/// @brief Optional native parameters for the Trilinos implementation of Solver.
struct SolverParameters {
    Teuchos::ParameterList solver;         ///< Belos solver manager parameters.
    Teuchos::ParameterList preconditioner; ///< Ifpack2 or MueLu parameters.
};

} // namespace krona::linalg::trilinos
