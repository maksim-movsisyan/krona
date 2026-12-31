#pragma once

#include <krona/boundary/physical/configuration.hpp>
#include <krona/mpi/communicator.hpp>

#include <filesystem>
#include <functional>
#include <string_view>

namespace krona::configuration { class Table; }
namespace krona::boundary { class PatchDocument; }

namespace krona::boundary::physical {

/// @brief Invoked after reading the flow condition, before checking the patch for unused settings.
/// @details The ID is -1 for unlabelled faces. The reader may consume model tables on the patch or its backflow.
using AdditionalReader = std::function<void(std::int64_t, const configuration::Table&, const ConfigCondition&)>;

/// @brief Reads physical and optional model data together, leaving independent scalar tables to their readers.
/// @param document Shared patch identities and settings.
/// @param additional Optional reader for the active model.
/// @return Flow conditions in file order.
[[nodiscard]] Configuration parse_config(const PatchDocument& document, const AdditionalReader& additional = {});


/// @brief Parses the physical boundary configuration on the calling rank.
/// @param text TOML text containing patch definitions.
/// @return Parsed Configuration.
[[nodiscard]] Configuration parse_config(std::string_view text);

/// @brief Reads TOML on rank 0, broadcasts the text and parses on every rank.
/// @param file Path opened by rank 0 of comm.
/// @param comm Communicator whose ranks all participate in the read.
/// @return Parsed Configuration on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, mpi::CommView comm);

} // namespace krona::boundary::physical
