#pragma once

#include <krona/config.hpp>

#if defined(KRONA_LINALG_BACKEND_TRILINOS)
#include <krona/linalg/trilinos/csr_pattern.hpp>
#elif defined(KRONA_LINALG_BACKEND_AMGX)
#include <krona/linalg/amgx/csr_pattern.hpp>
#else
#error "This header requires a KRONA linear algebra backend"
#endif
