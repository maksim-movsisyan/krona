#pragma once

#include <krona/configuration/table.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace krona::boundary {

/// @brief One labelled patch with a handle to its full settings in the shared TOML tree.
struct PatchTable {
    std::int64_t id;             ///< Mesh catalog index, independent of the order in the file.
    std::string name;            ///< Exact patch name in the mesh checked again when binding to the mesh.
    configuration::Table table;  ///< Settings shared by physical and transported field readers.
};

/// @brief Checks the patch catalog once and keeps its tables alive for independent readers.
class PatchDocument {
public:
    /// @brief Reads patch identities and optional mesh metadata without reading conditions.
    /// @param root Root of a parsed boundary file.
    explicit PatchDocument(const configuration::Table& root) : root_(root) {
        const auto entries = root.tables("boundary_condition");
        std::unordered_set<std::int64_t> ids;
        patches_.reserve(entries.size());
        for (const auto& table : entries) {
            const auto id = table.required<std::int64_t>("patch_id");
            table.require("patch_id", id >= 0, "patch_id must be a nonnegative integer");
            if (!ids.insert(id).second) table.error("patch_id", "duplicate patch_id " + std::to_string(id));
            auto name = table.required<std::string>("name");
            table.require("name", !name.empty() && name.find('\0') == std::string::npos,
                          "expected a nonempty patch name without embedded NULs");
            read_metadata(table);
            patches_.push_back({id, std::move(name), table});
        }
        unlabelled_ = root.optional_table("unlabelled");
        if (unlabelled_) read_metadata(*unlabelled_);
    }

    /// @brief Accesses the document root for application-level checks.
    /// @return Shared root table.
    [[nodiscard]] const configuration::Table& root() const { return root_; }

    /// @brief Accesses all labelled patches, including patches empty on the calling rank.
    /// @return Entries in input order.
    [[nodiscard]] const std::vector<PatchTable>& patches() const { return patches_; }

    /// @brief Accesses settings for boundary faces with no mesh patch.
    /// @return Optional unlabelled group.
    [[nodiscard]] const std::optional<configuration::Table>& unlabelled() const { return unlabelled_; }

private:
    /// @brief Consumes import metadata. Actual face counts and assignments come from the mesh.
    /// @param table Labelled patch or unlabelled group.
    static void read_metadata(const configuration::Table& table) {
        (void)table.optional<std::string>("family");
        (void)table.optional<std::string>("source_type");
        (void)table.optional<std::uint64_t>("global_face_count");
    }

    configuration::Table root_;                         ///< Parsed input shared with the caller.
    std::vector<PatchTable> patches_;                   ///< Unique labelled entries.
    std::optional<configuration::Table> unlabelled_;    ///< Common settings for unlabelled faces.
};

} // namespace krona::boundary
