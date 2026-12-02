#include <krona/linalg/runtime.hpp>
#include <krona/mpi/context.hpp>
#include <krona/mpi/error.hpp>

#include <Kokkos_Core.hpp>
#include <Tpetra_Core.hpp>

namespace krona::linalg {

struct Runtime::State {
    explicit State(mpi::CommView comm) : owns_kokkos(!Kokkos::is_initialized()) {
        mpi::require(!Kokkos::is_finalized(), "Linalg: Kokkos has already been finalized");
        Tpetra::initialize(nullptr, nullptr, comm.native());
    }

    ~State() noexcept {
        mpi::guarded([&] {
            Tpetra::finalize();
            // Trilinos 17.2.1 leaves its Kokkos shutdown to a process exit hook.
            // Release the runtime here while the caller's MPI communicator is still live.
            if (owns_kokkos && Kokkos::is_initialized()) Kokkos::finalize();
        });
    }

    bool owns_kokkos;
};

Runtime::Runtime(mpi::CommView comm) : state_(mpi::guarded([&] {
    mpi::require(mpi::is_active(), "Linalg: initialize MPI before the algebra runtime");
    mpi::require(!comm.is_null(), "Linalg: null runtime communicator");
    return std::make_unique<State>(comm);
})) {}

Runtime::~Runtime() = default;

} // namespace krona::linalg
