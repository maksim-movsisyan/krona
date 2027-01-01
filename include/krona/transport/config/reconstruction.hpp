#pragma once

#include <krona/configuration/section.hpp>
#include <krona/numerics/reconstruction/options.hpp>

namespace krona::transport::config {

/// @brief Checks that each explicit setting applies to the chosen reconstruction.
/// @param section Face reconstruction settings.
/// @param options Reconstruction defaults to update.
void read_reconstruction(configuration::Section& section, numerics::reconstruction::Options& options);

} // namespace krona::transport::config
