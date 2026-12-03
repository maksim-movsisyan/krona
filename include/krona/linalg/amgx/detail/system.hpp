#pragma once

#include <krona/linalg/solver_options.hpp>
#include <krona/mpi/communicator.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace krona::linalg::amgx {

/// @brief Owns the uploaded graph, coefficient storage and native vector workspace.
class System {
public:
    System(mpi::CommView comm, bool single_precision, int global_rows, int local_rows, int width,
           std::span<const int> offsets, std::span<const std::int64_t> columns,
           std::span<const std::int64_t> partition, const void* coefficients);
    ~System();

    void replace_coefficients(const void* coefficients);
    void multiply(const void* x, void* y);
    [[nodiscard]] bool active() const noexcept;

private:
    friend class NativeSolver;
    struct State;
    std::unique_ptr<State> state_;
};

/// @brief Builds the native configuration and validates the selected methods.
std::string solver_configuration(const SolverOptions& options);

struct NativeResult {
    int iterations = 0;
    bool converged = true;
};

/// @brief Owns one solver setup for the matrix in System, which must outlive this solver.
class NativeSolver {
public:
    NativeSolver(System& system, const std::string& configuration);
    ~NativeSolver();

    void prepare();
    [[nodiscard]] NativeResult solve(const void* rhs, void* solution, double tolerance, bool zero_guess);

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace krona::linalg::amgx
