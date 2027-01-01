#pragma once

#include <krona/configuration/section.hpp>
#include <krona/numerics/time/scheme.hpp>
#include <cmath>
#include <cstdint>

namespace krona::transport::config {

/// @brief Reads the physical time scheme, step size and step count.
/// @param section Physical time settings.
/// @param scheme Time scheme selected by the solver.
/// @param dt Physical step size.
/// @param steps Number of physical steps.
void read_time(configuration::Section& section, numerics::time::Scheme& scheme, std::double_t& dt, std::int32_t& steps);

} // namespace krona::transport::config
