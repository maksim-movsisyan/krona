#pragma once

#include <krona/linalg/amgx/detail/matrix.hpp>

namespace krona::linalg {

/// @brief AmgX matrix with one square dense block per graph entry.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class BsrMatrix : public amgx::MatrixStorage<Scalar, Exec, BsrPattern<Exec>> {
public:
    explicit BsrMatrix(const BsrPattern<Exec>& pattern)
        : amgx::MatrixStorage<Scalar, Exec, BsrPattern<Exec>>(pattern) {}

    BsrMatrix(const CsrPattern<Exec>& graph, LocalOrdinal block_size)
        : BsrMatrix(BsrPattern<Exec>(graph, block_size)) {}
};

} // namespace krona::linalg
