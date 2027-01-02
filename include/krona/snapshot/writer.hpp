#pragma once

#include <krona/fields/field_storage.hpp>
#include <krona/snapshot/detail/transfers.hpp>
#include <krona/snapshot/outputs.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <list>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace krona::snapshot {

/// @brief Storage limits for one writer on one rank.
struct Options {
    std::size_t max_scratch_bytes = 0; ///< Zero uses the largest packed device slice. A limit must fit one row.
};

/// @brief Binds solver fields once and saves their current values at each selected step.
/// @details All ranks register the same ordered datasets, including ranks with no local rows.
/// Keep the communicator and source allocations alive and at fixed addresses through the last write.
/// @tparam Exec Execution space shared with the solver and its boundary updates.
template<class Exec = execution::ExecutionSpace>
class Writer {
    using Location = io::solver_fields::Location;
    using Transfers = detail::Transfers<Exec>;

public:
    /// @brief Sets the block ordering and execution instance for this series of snapshots.
    /// @param exec Instance ordering solver updates, packing and copies.
    /// @param block Local layout returned by the mesh reader.
    /// @param comm Borrowed mesh communicator.
    /// @param options Per-rank device memory limit.
    Writer(const Exec& exec, const io::solver_mesh::BlockLayout& block, mpi::CommView comm, Options options = {})
        : exec_(exec), block_(block), comm_(comm), transfers_(options.max_scratch_bytes) {
        execution::require_kokkos();
        constexpr auto limit = std::numeric_limits<std::size_t>::max();
        mpi::require(block.owned_cells.count <= block.cells.count && block.cells.count <= limit &&
                     block.boundary_faces.count <= limit - block.cells.count, "Snapshot: invalid local row counts");
    }

    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    /// @brief Uses a field's name and location. Cell fields omit ghosts. Extended fields also save boundary values.
    /// @tparam T File scalar type, independent of the field's storage precision.
    /// @tparam Field Named FieldStorage with a mesh location.
    /// @param field Persistent source storage, mutable or read-only.
    template<class T = StorageReal, class Field>
    void add(Field& field) {
        using enum fields::FieldLocation;
        switch (field.location()) {
        case OwnCell: return add_owned<T>(field.name(), field.view());
        case Cell: return bind<T>(field.name(), field.view(), block_.cells.count, Location::OwnedCells);
        case CellExtnd: return add_extended<T>(field.name(), field.view());
        case BoundaryFace: return add_boundary<T>(field.name(), field.view());
        default: mpi::fatal("Snapshot: unsupported automatic field location, select an explicit source range");
        }
    }

    /// @brief Saves the owned prefix and boundary suffix under the same name, skipping ghosts.
    /// @tparam T File scalar type.
    /// @tparam Input Field view, rank-one view, component pack or device evaluator.
    /// @tparam Name Dataset name or group returned by outputs().
    /// @param name Dataset names copied by the writer.
    /// @param input One row per local cell followed by one row per boundary face.
    template<class T = StorageReal, class Input, class Name>
    void add_extended(const Name& name, const Input& input) {
        const auto size = block_.cells.count + block_.boundary_faces.count;
        bind<T>(name, input, size, Location::OwnedCells);
        bind<T>(name, input, size, Location::BoundaryFaces, block_.cells.count);
    }

    /// @brief Saves a field with exactly one row per owned cell.
    /// @tparam T File scalar type.
    /// @tparam Input Field view, rank-one view, component pack or device evaluator.
    /// @tparam Name Dataset name or group returned by outputs().
    /// @param name Dataset names copied by the writer.
    /// @param input Owned rows in mesh order.
    template<class T = StorageReal, class Input, class Name>
    void add_owned(const Name& name, const Input& input) {
        bind<T>(name, input, block_.owned_cells.count, Location::OwnedCells);
    }

    /// @brief Saves all local cells, including ghost copies.
    /// @tparam T File scalar type.
    /// @tparam Input Field view, rank-one view, component pack or device evaluator.
    /// @tparam Name Dataset name or group returned by outputs().
    /// @param name Dataset names copied by the writer.
    /// @param input Owned rows followed by ghost rows.
    template<class T = StorageReal, class Input, class Name>
    void add_cells(const Name& name, const Input& input) {
        bind<T>(name, input, block_.cells.count, Location::Cells);
    }

    /// @brief Saves a boundary-only field.
    /// @tparam T File scalar type.
    /// @tparam Input Field view, rank-one view, component pack or device evaluator.
    /// @tparam Name Dataset name or group returned by outputs().
    /// @param name Dataset names copied by the writer.
    /// @param input Boundary rows in mesh order starting at zero.
    template<class T = StorageReal, class Input, class Name>
    void add_boundary(const Name& name, const Input& input) {
        bind<T>(name, input, block_.boundary_faces.count, Location::BoundaryFaces);
    }

    /// @brief Collectively prepares the buffers and checks the ordered schema without reading field values.
    void finalize() {
        mpi::require(!ready_, "Snapshot: writer already finalized");
        mpi::require(!pending_.empty(), "Snapshot: no fields registered");
        mpi::guarded([&] {
            for (const auto& prepare : pending_) prepare(transfers_);
            pending_.clear();
            io::solver_fields::validate_write_fields(block_, comm_, transfers_.fields());
            transfers_.allocate(exec_);
            ready_ = true;
        });
    }

    /// @brief Refreshes the bound host buffers and writes a complete snapshot collectively.
    /// @param path Shared destination for the accepted solution.
    /// @param step Step index, physical time and time increment.
    void write(const std::filesystem::path& path, io::solver_fields::Step step) const {
        mpi::require(ready_, "Snapshot: finalize before writing");
        mpi::guarded([&] {
            transfers_.refresh(exec_);
            io::solver_fields::export_fields_hdf5(path, block_, comm_, step, transfers_.fields());
        });
    }

private:
    Exec exec_;                                             ///< Instance shared by all transfers.
    io::solver_mesh::BlockLayout block_;                    ///< Ordering and decomposition identity.
    mpi::CommView comm_;                                    ///< Borrowed mesh communicator.
    std::list<std::string> names_;                          ///< Stable storage for descriptor names.
    std::vector<std::function<void(Transfers&)>> pending_;  ///< Operations to prepare once at finalization.
    Transfers transfers_;                                   ///< Persistent host data and shared device workspace.
    bool ready_ = false;                                    ///< True after collective setup succeeds.

    /// @brief Maps one file location to its local input indices.
    /// @param location Destination group.
    /// @param first Offset of the source in the original mesh ordering.
    /// @return Source row range for this dataset.
    [[nodiscard]] detail::Rows rows(io::solver_fields::Location location, std::uint64_t first) const {
        const auto count = location == Location::OwnedCells ? block_.owned_cells.count :
                           location == Location::Cells ? block_.cells.count : block_.boundary_faces.count;
        return {static_cast<std::size_t>(first), static_cast<std::size_t>(count)};
    }

    /// @brief Selects a stored field, a single return value or a group evaluator.
    /// @tparam T File scalar type.
    /// @tparam Input Source accepted by fields::pack or a device evaluator.
    /// @tparam Name Dataset name or group of named outputs.
    /// @param name Name within the destination group.
    /// @param input Source covering the requested range.
    /// @param expected Required size for a stored field.
    /// @param location Destination group.
    /// @param first First source row of this dataset.
    template<class T, class Name, class Input>
    void bind(const Name& name, const Input& input, std::uint64_t expected,
              Location location, std::uint64_t first = 0) {
        mpi::require(!ready_, "Snapshot: registration is closed");
        const auto range = rows(location, first);
        if constexpr (!std::is_convertible_v<const Name&, std::string_view>) {
            compute<T>(name, input, location, range);
        } else if constexpr (Kokkos::is_view<Input>::value || requires { input.component(0); } ||
                             requires { input.template component<0>(); }) {
            const auto pack = fields::pack(input);
            mpi::require(pack.size() == expected, "Snapshot: source length does not match field location");
            const auto* direct = detail::contiguous_data<T>(input, pack);
            const std::string_view key = names_.emplace_back(name);
            pending_.emplace_back([key, location, pack, direct, range](Transfers& transfers) {
                transfers.bind(key, location, pack, direct, range);
            });
        } else {
            using Result = std::invoke_result_t<const Input&, std::size_t>;
            using Values = std::remove_cvref_t<decltype(detail::components(std::declval<Result>()))>;
            compute<T>(outputs(field<Values::size()>(name)), detail::Single<Input>{input}, location, range);
        }
    }

    /// @brief Records one evaluator for a group without evaluating or allocating field data.
    /// @tparam T Common file scalar type.
    /// @tparam Widths Component counts in descriptor order.
    /// @tparam Function Callable taking a mesh row and a writable output object.
    /// @param group Dataset descriptions.
    /// @param function Device evaluator copied by value.
    /// @param location Destination group.
    /// @param range Source rows for this location.
    template<class T, std::size_t... Widths, class Function>
    void compute(const Outputs<Widths...>& group, const Function& function, Location location, detail::Rows range) {
        std::array<std::string_view, sizeof...(Widths)> keys;
        for (std::size_t i = 0; i < keys.size(); ++i) keys[i] = names_.emplace_back(group.names[i]);
        pending_.emplace_back(detail::Registration<T, Function, Widths...>{keys, location, range, function});
    }
};

} // namespace krona::snapshot
