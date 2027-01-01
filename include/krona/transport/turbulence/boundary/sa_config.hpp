#pragma once

#include <krona/boundary/configuration.hpp>
#include <krona/boundary/physical/configuration.hpp>
#include <krona/transport/turbulence/boundary/inflow.hpp>

namespace krona::transport::turbulence::sa {

/// @brief Prescribed nu_tilde for each physical patch.
using Configuration = boundary::PatchConditions<Inflow>;

/// @brief Reads turbulence.nu_tilde only for an active SA equation.
/// @param input Shared boundary document.
/// @param flow Physical conditions decoded from input in file order.
/// @return Signed constants and CSV paths. No profile files are opened here.
[[nodiscard]] Configuration decode_config(const boundary::Configuration& input,
                                          const boundary::physical::Configuration& flow);

} // namespace krona::transport::turbulence::sa
