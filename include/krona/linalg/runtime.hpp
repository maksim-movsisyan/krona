#pragma once

#include <krona/mpi/communicator.hpp>

#include <memory>

namespace krona::linalg {

/// @brief Owns the selected linear algebra runtime for an application or test.
/// @details Construct after MPI initialization and before any algebra objects. Keep the
/// communicator alive and destroy the algebra objects before destroying this guard.
/// The guard borrows an active Kokkos runtime or starts and owns one through the backend.
class Runtime {
public:
    /// @param comm Active communicator used for backend initialization.
    explicit Runtime(mpi::CommView comm);
    ~Runtime();

    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;

private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace krona::linalg
