#pragma once

#include <krona/configuration/document.hpp>
#include <krona/configuration/broadcast.hpp>

namespace krona::configuration {

/// @brief Reads text on one rank, broadcasts its bytes and parses once per rank.
/// @details All ranks must call with the same path, communicator and root. Parse errors end the MPI job.
/// @param file TOML path opened only on the reader rank.
/// @param comm Participating communicator.
/// @param master Rank that reads the file.
/// @return Local document for all component readers on this rank.
[[nodiscard]] inline Document read_document(const std::filesystem::path& file, mpi::CommView comm, int master = 0) noexcept {
    return mpi::guarded([&] {
        const auto text = read_broadcast(file, comm, master);
        return Document::parse(text, file.string());
    });
}

} // namespace krona::configuration
