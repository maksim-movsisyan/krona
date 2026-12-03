#include <krona/linalg/runtime.hpp>
#include <krona/mpi/context.hpp>

#include "error.hpp"
#include "resources.hpp"

#include <Kokkos_Core.hpp>

namespace krona::linalg {

struct Runtime::State {
    State() : owns_kokkos(!Kokkos::is_initialized()) {
        mpi::require(!Kokkos::is_finalized(), "Linalg: Kokkos has already been finalized");
        if (owns_kokkos) Kokkos::initialize();
        amgx::check(AMGX_initialize(), "initialize");
    }

    ~State() {
        amgx::release_resources();
        amgx::check(AMGX_finalize(), "finalize");
        if (owns_kokkos) Kokkos::finalize();
    }

    bool owns_kokkos;
};

Runtime::Runtime(mpi::CommView comm) : state_(mpi::guarded([&] {
    mpi::require(mpi::is_active(), "Linalg: initialize MPI before the algebra runtime");
    mpi::require(!comm.is_null(), "Linalg: null runtime communicator");
    return std::make_unique<State>();
})) {}

Runtime::~Runtime() = default;

} // namespace krona::linalg
