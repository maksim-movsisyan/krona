#pragma once

#include <krona/linalg/amgx/detail/matrix.hpp>

namespace krona::linalg {

/// @brief AmgX matrix with one scalar coefficient per graph entry.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class CsrMatrix : public amgx::MatrixStorage<Scalar, Exec, CsrPattern<Exec>> {
public:
    explicit CsrMatrix(const CsrPattern<Exec>& pattern)
        : amgx::MatrixStorage<Scalar, Exec, CsrPattern<Exec>>(pattern) {}
};

} // namespace krona::linalg
