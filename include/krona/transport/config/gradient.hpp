#pragma once

#include <krona/configuration/section.hpp>
#include <krona/numerics/gradient/options.hpp>

namespace krona::transport::config {

/// @brief Reads the gradient scheme and checks the pivot tolerance.
/// @param section Gradient method and numerical controls.
/// @param options Gradient defaults to update.
void read_gradient(configuration::Section& section, numerics::gradient::Options& options);

} // namespace krona::transport::config
