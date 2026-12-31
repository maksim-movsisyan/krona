#pragma once

#include <krona/boundary/scalar/configuration.hpp>
#include <krona/mpi/communicator.hpp>

#include <filesystem>
#include <string_view>

namespace krona::configuration { class Table; }

namespace krona::boundary { class PatchDocument; }

namespace krona::boundary::scalar {

/// @brief Reads one field from a shared patch catalog.
/// @param document Checked patch identities and settings.
/// @param field Literal scalar name.
/// @return Conditions for the selected scalar only.
[[nodiscard]] Configuration parse_config(const PatchDocument& document, std::string_view field);

/// @brief Reads one scalar from an already parsed boundary document.
/// @details Checks only the selected field on each patch. Local errors throw configuration::Error.
/// @param root Boundary document root, shared with other field readers.
/// @param field Literal name of the scalar to select.
/// @return Owning conditions for the selected field.
[[nodiscard]] Configuration parse_config(const configuration::Table& root, std::string_view field);

/// @brief Parses one scalar field's conditions from TOML text on the calling rank.
/// @param text Contents of the configuration file.
/// @param field Name to select under each patch's scalar table.
/// @return Parsed Configuration for field.
[[nodiscard]] Configuration parse_config(std::string_view text, std::string_view field);

/// @brief Reads TOML on rank 0, broadcasts the text and parses one field on every rank.
/// @param file Path opened by rank 0 of comm.
/// @param field Name to select under each patch's scalar table.
/// @param comm Communicator whose ranks all take part in the read.
/// @return Parsed Configuration for field on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, std::string_view field,
                                        mpi::CommView comm);

} // namespace krona::boundary::scalar
