#pragma once

#include <krona/configuration/broadcast.hpp>
#include <krona/toml_config/toml.hpp>

namespace krona::toml_config {

/// @brief Runs a table decoder under the application's MPI error policy.
/// @tparam Decode Function accepting the root table and a TomlReader.
/// @param text TOML input for this rank.
/// @param context Component name for schema errors.
/// @param decode Component decoder returning an owning configuration.
/// @param source File name for parse and conversion errors.
/// @return Decoded application settings.
template<class Decode>
[[nodiscard]] auto decode_text(std::string_view text, std::string_view context, Decode decode,
                               std::string_view source = {}) {
    return mpi::guarded([&] {
        std::string label{context};
        if (!source.empty()) label.append(" (").append(source).append(")");
        const TomlReader reader{std::move(label)};
        return decode(reader.parse_text(text, source), reader);
    });
}

/// @brief Reads on rank zero and supplies the file name to the local decoder on every rank.
/// @tparam Decode Function accepting the root table and a TomlReader.
/// @param file Input path.
/// @param comm Participating communicator.
/// @param context Component name for schema errors.
/// @param decode Component decoder returning an owning configuration.
/// @return Decoded application settings.
template<class Decode>
[[nodiscard]] auto decode_file(const std::filesystem::path& file, mpi::CommView comm,
                               std::string_view context, Decode decode) {
    return mpi::guarded([&] {
        const auto text = configuration::read_broadcast(file, comm);
        return decode_text(text, context, decode, file.string());
    });
}

} // namespace krona::toml_config
