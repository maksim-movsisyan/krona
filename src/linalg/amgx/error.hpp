#pragma once

#include <krona/mpi/error.hpp>

#include <amgx_c.h>

#include <string>

namespace krona::linalg::amgx {

inline void check(AMGX_RC status, const char* operation) {
    if (status == AMGX_RC_OK) return;
    char message[4096]{};
    AMGX_get_error_string(status, message, sizeof(message));
    mpi::fatal(std::string("AmgX: ") + operation + ": " + message);
}

} // namespace krona::linalg::amgx
