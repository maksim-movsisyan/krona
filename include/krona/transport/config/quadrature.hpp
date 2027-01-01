#pragma once

#include <krona/configuration/section.hpp>
#include <krona/numerics/face_quadrature/scheme.hpp>

namespace krona::transport::config {

/// @brief Reads the face integration rule from a convection section.
/// @param section Convection settings containing the quadrature key.
/// @param scheme Default quadrature to update.
void read_quadrature(configuration::Section& section, numerics::face_quadrature::Scheme& scheme);

} // namespace krona::transport::config
