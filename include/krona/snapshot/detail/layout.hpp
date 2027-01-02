#pragma once

#include <krona/fields/pack.hpp>
#include <krona/io/solver_fields/hdf5.hpp>

#include <algorithm>
#include <limits>
#include <type_traits>
#include <utility>

namespace krona::snapshot::detail {

/// @brief One contiguous range of local rows in a source.
struct Rows {
    std::size_t first;  ///< Source index of the first row.
    std::size_t count;  ///< Number of rows in the file slice.
};

/// @brief Checks that each local row index and the extended size fit in memory.
/// @param block Local slices returned by the mesh reader.
inline void validate_layout(const io::solver_mesh::BlockLayout& block) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    mpi::require(block.owned_cells.count <= block.cells.count && block.cells.count <= limit &&
                 block.boundary_faces.count <= limit - block.cells.count, "Snapshot: invalid local row counts");
}

/// @brief Maps a file group to the corresponding local rows.
/// @param block Validated layout of the current rank.
/// @param location File group.
/// @param first Offset in the solver array, including skipped ghosts for extended boundary data.
/// @return Local row range in the solver field.
inline Rows local_rows(const io::solver_mesh::BlockLayout& block, io::solver_fields::Location location,
                       std::uint64_t first = 0) {
    using enum io::solver_fields::Location;
    const auto count = location == OwnedCells ? block.owned_cells.count :
                       location == Cells ? block.cells.count : block.boundary_faces.count;
    return {static_cast<std::size_t>(first), static_cast<std::size_t>(count)};
}

/// @brief Computes a bounded workspace size rounded down to whole rows.
/// @param bytes Full size of a nonempty slice.
/// @param row_bytes Bytes needed for one complete row.
/// @param limit Maximum workspace in bytes, or zero for the entire slice.
/// @return Required bytes for the largest chunk.
inline std::size_t workspace_bytes(std::size_t bytes, std::size_t row_bytes, std::size_t limit) {
    const auto capacity = (limit ? std::min(limit, bytes) : bytes) / row_bytes;
    mpi::require(capacity > 0, "Snapshot: scratch limit cannot hold one row");
    return capacity * row_bytes;
}

/// @brief Finds data already in file order. Separate pack components may belong to different allocations.
/// @tparam T Scalar type used in the file.
/// @tparam Input Field view, rank-one view or component pack.
/// @tparam Pack Flattened descriptors of the input.
/// @param input Original view, used to prove that all components share one allocation.
/// @param pack Borrowed components in file order.
/// @return Base address for a direct transfer, or null when packing is needed.
template<class T, class Input, class Pack>
std::conditional_t<Pack::writable, T, const T>* contiguous_data(const Input& input, const Pack& pack) {
    if constexpr (Pack::homogeneous && std::is_same_v<std::remove_const_t<typename Pack::value_type>, T>) {
        if constexpr (Pack::components == 1) {
            const auto view = pack.template component<0>();
            if (view.stride(0) == 1) return view.data();
        } else if constexpr (requires { input.kokkos_view(); }) {
            const auto view = input.kokkos_view();
            if (view.stride(0) == Pack::components && view.stride(1) == 1) return view.data();
        }
    }
    return nullptr;
}

/// @brief Borrows the same range from each component without changing its stride.
/// @tparam Pack Field component descriptors.
/// @tparam I Component indices in file order.
/// @param pack Whole solver field.
/// @param rows Selected local rows.
/// @param indices Compile-time component indices.
/// @return Borrowed component pack for the requested range.
template<class Pack, std::size_t... I>
auto slice(const Pack& pack, Rows rows, std::index_sequence<I...> /*indices*/) {
    const auto range = std::pair{rows.first, rows.first + rows.count};
    return fields::pack(Kokkos::subview(pack.template component<I>(), range)...);
}

} // namespace krona::snapshot::detail
