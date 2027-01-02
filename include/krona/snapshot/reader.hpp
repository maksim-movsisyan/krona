#pragma once

#include <krona/fields/field_storage.hpp>
#include <krona/snapshot/detail/read_transfers.hpp>
#include <krona/snapshot/options.hpp>

#include <filesystem>
#include <map>
#include <optional>
#include <vector>

namespace krona::snapshot {

/// @brief Restores selected solver fields from one or more snapshots on a fixed mesh.
/// @details The first read closes registration. Keep the communicator and the destination
/// allocations alive at stable addresses. Use disjoint writable ranges for all components.
/// @tparam Exec Execution space shared with the solver.
template<class Exec = execution::ExecutionSpace>
class Reader {
    using Location = io::solver_fields::Location;
    using Info = io::solver_fields::FieldInfo;
    using Transfer = detail::ReadTransfer<Exec>;
    using Scratch = typename Transfer::Scratch;
    using Factory = std::function<Transfer(std::string_view, const Info&, std::size_t, std::size_t)>;
    using ValueType = io::solver_fields::ValueType;

public:
    /// @brief Binds a reader to one mesh and execution instance.
    /// @param exec Instance ordering the uploads and any preceding solver work.
    /// @param block Local layout returned by the mesh reader.
    /// @param comm Borrowed mesh communicator.
    /// @param options Per-rank device workspace limit.
    Reader(const Exec& exec, const io::solver_mesh::BlockLayout& block, mpi::CommView comm, Options options = {})
        : exec_(exec), block_(block), comm_(comm), options_(options) {
        execution::require_kokkos();
        detail::validate_layout(block);
    }

    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    /// @brief Registers one or more named fields in order. Cell fields restore only owned rows.
    /// @tparam Fields Writable storage types with independent locations, layouts and component counts.
    /// @param fields Persistent destinations, one per requested dataset.
    template<class... Fields> requires (sizeof...(Fields) > 0)
    void add(Fields&... fields) {
        (add_one(fields), ...);
    }

    /// @brief Reads owned_cells, falling back to the local owned prefix of cells.
    /// @tparam Output Writable field view, rank-one Kokkos view or component pack.
    /// @param name Dataset name.
    /// @param output Owned, local cell or extended array. Only the owned prefix changes.
    template<class Output>
    void add_owned(std::string_view name, const Output& output) {
        const auto size = fields::pack(output).size();
        if (size != block_.owned_cells.count && size != block_.cells.count && size != extended_size())
            detail::read_error(name, "has an invalid owned destination length");
        bind(name, output, size, Location::OwnedCells);
    }

    /// @brief Restores saved local cell rows, including the ghost copies.
    /// @tparam Output Writable field view, rank-one Kokkos view or component pack.
    /// @param name Dataset name in cells.
    /// @param output Local array with one row per owned or ghost cell.
    template<class Output>
    void add_cells(std::string_view name, const Output& output) {
        bind(name, output, block_.cells.count, Location::Cells);
    }

    /// @brief Restores boundary rows into a separate array starting at index zero.
    /// @tparam Output Writable field view, rank-one Kokkos view or component pack.
    /// @param name Dataset name in boundary_faces.
    /// @param output One row per boundary face in mesh order.
    template<class Output>
    void add_boundary(std::string_view name, const Output& output) {
        bind(name, output, block_.boundary_faces.count, Location::BoundaryFaces);
    }

    /// @brief Restores owned and boundary rows from two datasets. Ghost rows remain unchanged.
    /// @tparam Output Writable field view, rank-one Kokkos view or component pack.
    /// @param name Dataset name shared by the two groups.
    /// @param output Extended array with boundary values after the last ghost.
    template<class Output>
    void add_extended(std::string_view name, const Output& output) {
        bind(name, output, extended_size(), Location::OwnedCells);
        bind(name, output, extended_size(), Location::BoundaryFaces, block_.cells.count);
    }

    /// @brief Reads and validates all selected host data before updating any local solver field.
    /// @param path Shared path to a complete snapshot for this decomposition.
    /// @return Step index, physical time and time increment from the loaded file.
    [[nodiscard]] io::solver_fields::Step read(const std::filesystem::path& path) {
        mpi::require(!requests_.empty(), "Snapshot: no input fields registered");
        return mpi::guarded([&] {
            prepare(io::solver_fields::inspect_fields_hdf5(path, block_, comm_));
            const auto step = io::solver_fields::import_fields_hdf5(path, block_, comm_, fields_);
            for (const auto& request : requests_)
                if (!request.transfer.valid())
                    detail::read_error(request.name, "contains nonfinite or out-of-range values");
            for (const auto& request : requests_)
                if (request.transfer.upload) request.transfer.upload(exec_, scratch_);
            exec_.fence("snapshot: restored fields ready");
            return step;
        });
    }

private:
    /// @brief Describes one destination and caches the transfer for its latest file representation.
    struct Request {
        std::string name;               ///< Owned name, stable once reading begins.
        Location location;              ///< Preferred group for this destination.
        std::size_t width;              ///< Required number of components.
        Factory make;                   ///< Binds the destination to the selected file type.
        std::optional<ValueType> type;  ///< Last file scalar type, empty before first use.
        Transfer transfer;              ///< File descriptor, checks and upload.
    };

    Exec exec_;                                        ///< Solver execution instance.
    io::solver_mesh::BlockLayout block_;               ///< Local slices and mesh identity.
    mpi::CommView comm_;                               ///< Borrowed mesh communicator.
    Options options_;                                  ///< Device workspace limit.
    std::vector<Request> requests_;                    ///< Destinations in registration order.
    std::vector<io::solver_fields::ReadField> fields_; ///< Host spans for the current file.
    Scratch scratch_;                                  ///< Shared by all unpacking kernels.

    /// @brief Registers a named field for restart. Cell fields restore only owned rows.
    /// @tparam Field Writable FieldStorage with a mesh location.
    /// @param field Persistent solver storage. BoundaryFace fields read boundary data.
    template<class Field>
    void add_one(Field& field) {
        using enum fields::FieldLocation;
        switch (field.location()) {
        case OwnCell: return bind(field.name(), field.view(), block_.owned_cells.count, Location::OwnedCells);
        case Cell: return bind(field.name(), field.view(), block_.cells.count, Location::OwnedCells);
        case CellExtnd: return bind(field.name(), field.view(), extended_size(), Location::OwnedCells);
        case BoundaryFace: return add_boundary(field.name(), field.view());
        default: detail::read_error(field.name(), "has an unsupported automatic location");
        }
    }

    /// @brief Returns the checked extent of an extended array.
    /// @return Local cells plus boundary faces.
    [[nodiscard]] std::uint64_t extended_size() const {
        return block_.cells.count + block_.boundary_faces.count;
    }

    /// @brief Registers one borrowed destination without reading or allocating field data.
    /// @tparam Output Writable field view, rank-one view or component pack.
    /// @param name Dataset name copied into the request.
    /// @param output Whole destination array.
    /// @param expected Required length of the destination array.
    /// @param location Preferred file group.
    /// @param first First row to overwrite in the destination.
    template<class Output>
    void bind(std::string_view name, const Output& output, std::uint64_t expected,
              Location location, std::uint64_t first = 0) {
        mpi::require(fields_.empty(), "Snapshot: reader registration is closed");
        const auto pack = fields::pack(output);
        using Pack = std::remove_cvref_t<decltype(pack)>;
        using T = typename Pack::value_type;
        static_assert(!std::is_const_v<T>, "Snapshot: every destination component must be writable");
        static_assert(std::is_same_v<typename Pack::memory_space, typename Exec::memory_space>,
                      "Snapshot: destination must live in the reader's memory space");
        if (pack.size() != expected) detail::read_error(name, "has an incorrect destination length");
        T* direct = nullptr;
        if constexpr (Pack::homogeneous) direct = detail::contiguous_data<T>(output, pack);
        const auto range = detail::local_rows(block_, location, first);
        requests_.push_back({std::string{name}, location, Pack::components,
                             detail::Destination<Exec, Pack>{pack, direct, range}, {}, {}});
    }

    /// @brief Resolves each field for this file. Only changes in type or location require new buffers.
    /// @param info Metadata inspected on the current mesh communicator.
    void prepare(const io::solver_fields::SnapshotInfo& info) {
        std::map<std::pair<Location, std::string_view>, const Info*> index;
        for (const auto& entry : info.fields)
            index.emplace(std::pair{entry.location, std::string_view{entry.name}}, &entry);
        fields_.clear();
        fields_.reserve(requests_.size());
        std::size_t bytes = 0;
        for (auto& request : requests_) {
            auto it = index.find({request.location, request.name});
            if (it == index.end() && request.location == Location::OwnedCells)
                it = index.find({Location::Cells, request.name});
            if (it == index.end()) detail::read_error(request.name, "is missing from the requested location");
            const auto& entry = *it->second;
            if (entry.components != request.width) detail::read_error(request.name, "has an unexpected component count");
            if (request.type != entry.type || request.transfer.field.location != entry.location) {
                const auto count = detail::local_rows(block_, entry.location).count;
                // Release the old host buffer before allocating a replacement for a large field.
                request.transfer = {};
                request.transfer = request.make(request.name, entry, count, options_.max_scratch_bytes);
                request.type = entry.type;
            }
            fields_.push_back(request.transfer.field);
            bytes = std::max(bytes, request.transfer.bytes);
        }
        if (scratch_.extent(0) < bytes) {
            scratch_ = Scratch{};
            scratch_ = Scratch(Kokkos::view_alloc(exec_, Kokkos::WithoutInitializing, "snapshot/unpack"), bytes);
        }
    }
};

} // namespace krona::snapshot
