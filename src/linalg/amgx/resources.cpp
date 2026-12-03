#include "resources.hpp"

#include "error.hpp"

#include <Kokkos_Core.hpp>

#include <memory>
#include <utility>
#include <vector>

namespace krona::linalg::amgx {

namespace {

// AmgX 2.5 destroys process-wide memory pools when any resource handle is freed.
// Keep these handles live until every matrix, vector and solver has been destroyed.
std::vector<std::unique_ptr<Resources>> runtime_resources;

} // namespace

Resources::Resources(mpi::Comm active) : comm(std::move(active)), native_comm(comm.native()) {
    const int device = Kokkos::device_id();
    mpi::require(device >= 0, "AmgX: Kokkos did not select a CUDA device");
    check(AMGX_config_create(&config, "config_version=2,communicator=MPI,block_format=ROW_MAJOR"),
          "create resources configuration");
    check(AMGX_resources_create(&native, config, comm.size() == 1 ? nullptr : &native_comm, 1, &device),
          "create resources");
}

Resources::~Resources() {
    check(AMGX_resources_destroy(native), "destroy resources");
    check(AMGX_config_destroy(config), "destroy resources configuration");
}

/// @brief Collectively gets or creates AmgX resources for ranks with locally owned matrix rows.
/// @details All ranks in parent must participate. Ranks with no owned rows return nullptr.
/// The active communicator preserves the relative rank order in parent.
const Resources* acquire_resources(mpi::CommView parent, bool owns_rows) {
    auto active = mpi::Comm::split(parent, owns_rows ? 0 : MPI_UNDEFINED, parent.rank());
    if (active.is_null()) return nullptr;
    for (const auto& resources : runtime_resources)
        if (active.view().congruent_to(resources->comm.view())) return resources.get();

    runtime_resources.push_back(std::make_unique<Resources>(std::move(active)));
    return runtime_resources.back().get();
}

void release_resources() noexcept {
    runtime_resources.clear();
}

} // namespace krona::linalg::amgx
