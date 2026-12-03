#pragma once

#include <krona/mpi/communicator.hpp>

#include <amgx_c.h>

namespace krona::linalg::amgx {

struct Resources {
    explicit Resources(mpi::Comm active);
    ~Resources();
    Resources(const Resources&) = delete;
    Resources& operator=(const Resources&) = delete;

    mpi::Comm comm;
    MPI_Comm native_comm;
    AMGX_config_handle config{};
    AMGX_resources_handle native{};
};

/// @brief Collectively obtains the resources for the ranks that own rows.
const Resources* acquire_resources(mpi::CommView parent, bool owns_rows);

/// @brief Destroys native resources after all systems and before finalizing AmgX.
void release_resources() noexcept;

} // namespace krona::linalg::amgx
