#pragma once

#include <krona/configuration/section.hpp>
#include <krona/transport/output_options.hpp>

namespace krona::transport::config {

/// @brief Reads the snapshot schedule and destination.
/// @param section Snapshot settings.
/// @param options Output defaults to update.
void read_output(configuration::Section& section, OutputOptions& options);

} // namespace krona::transport::config
