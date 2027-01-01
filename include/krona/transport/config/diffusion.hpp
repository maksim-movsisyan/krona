#pragma once

#include <krona/configuration/section.hpp>
#include <krona/transport/scalar/diffusion/types.hpp>

namespace krona::transport::config {

/// @brief Reads the diffusion correction and its mesh checks.
/// @param section Diffusion settings for one field.
/// @param correction Whether to correct nonorthogonal faces.
/// @param geometry Mesh checks for the diffusion stencil.
void read_diffusion(configuration::Section& section, bool& correction, scalar::diffusion::DiffusionOptions& geometry);

} // namespace krona::transport::config
