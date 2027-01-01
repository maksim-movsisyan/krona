#pragma once

#include <krona/transport/incompressible/config.hpp>

namespace krona::transport::incompressible::detail {

/// @brief Reads the active equations after the flow schemes and material properties are known.
/// @param flow Parent section containing the optional equations.
/// @param result SIMPLE configuration to extend.
void read_equations(configuration::Section& flow, Configuration& result);

} // namespace krona::transport::incompressible::detail
