#pragma once

#include <krona/fields/transfer.hpp>
#include <krona/snapshot/detail/layout.hpp>
#include <krona/snapshot/detail/values.hpp>

#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace krona::snapshot::detail {

/// @brief Reports a registration or input error with the requested dataset name.
/// @param name Field being read.
/// @param reason Description of the failure.
[[noreturn]] inline void read_error(std::string_view name, std::string_view reason) {
    mpi::fatal("Snapshot: field '" + std::string{name} + "' " + std::string{reason});
}

/// @brief Scalar type of one destination, before any common type promotion.
/// @tparam Pack Writable component descriptors.
/// @tparam I Component index in file order.
template<class Pack, std::size_t I>
using ComponentValue = std::remove_cvref_t<decltype(std::declval<Pack>().template get<I>(0))>;

/// @brief Checks each component against its own destination type before starting any upload.
/// @tparam Pack Writable component descriptors.
/// @tparam T Scalar type in the file.
/// @tparam I Indices of all components in file order.
/// @param data Beginning of the local file slice.
/// @param count Selected rows, excluding any unused ghost tail.
/// @param indices Compile-time component indices.
/// @return True if all selected values can be stored.
template<class Pack, class T, std::size_t... I>
bool valid_rows(const T* data, std::size_t count, std::index_sequence<I...> /*indices*/) {
    static_assert(((std::is_floating_point_v<T> == std::is_floating_point_v<ComponentValue<Pack, I>>) && ...),
                  "Snapshot: destination components must all be floating point or all be integral");
    for (std::size_t i = 0; i < count; ++i) {
        const auto* row = data + i * Pack::components;
        if (!(in_range<ComponentValue<Pack, I>>(row[I]) && ...)) return false;
    }
    return true;
}

/// @brief Uploads whole rows in file order and unpacks them before overwriting the shared workspace.
/// @tparam Exec Solver execution space.
/// @tparam Host Flat host buffer in file precision.
/// @tparam Buffer Typed workspace in the solver memory space.
/// @tparam Pack Writable destination components.
/// @param exec Instance ordering all copies and kernels.
/// @param host Local file data, with selected rows first.
/// @param buffer Reusable scratch for at least one row.
/// @param pack Solver field in mesh order.
/// @param rows Destination range, possibly after the ghost cells.
template<class Exec, class Host, class Buffer, class Pack>
void unpack_chunks_async(const Exec& exec, Host host, Buffer buffer, const Pack& pack, Rows rows) {
    constexpr auto width = Pack::components;
    const auto capacity = buffer.extent(0) / width;
    mpi::require(capacity > 0, "Snapshot: scratch limit cannot hold one input row");
    for (std::size_t offset = 0; offset < rows.count;) {
        const auto count = std::min(capacity, rows.count - offset);
        const auto source = Kokkos::subview(host, std::pair{offset * width, (offset + count) * width});
        const auto chunk = Kokkos::subview(buffer, std::pair{std::size_t{0}, count * width});
        Kokkos::deep_copy(exec, chunk, source);
        const auto target = slice(pack, {rows.first + offset, count}, std::make_index_sequence<width>{});
        fields::copy_from_dofs_async(exec, chunk, target);
        offset += count;
    }
}

/// @brief Owns the host data and operations for one selected dataset.
/// @tparam Exec Solver execution space.
template<class Exec>
struct ReadTransfer {
    using Scratch = Kokkos::View<unsigned char*, typename Exec::memory_space>;

    io::solver_fields::ReadField field;                        ///< Host span used by collective I/O.
    std::size_t bytes = 0;                                     ///< Required shared workspace in bytes.
    std::function<bool()> valid;                               ///< Checks the selected rows in file precision.
    std::function<void(const Exec&, const Scratch&)> upload;   ///< Keeps the typed host view alive.
};

/// @brief Borrows the solver destination independently of the source file precision.
/// @tparam Exec Execution space used to unpack fields.
/// @tparam Pack Writable destination pack.
template<class Exec, class Pack>
struct Destination {
    using Scalar = typename Pack::value_type;
    using Space = typename Exec::memory_space;
    using Scratch = typename ReadTransfer<Exec>::Scratch;
    using Indices = std::make_index_sequence<Pack::components>;

    Pack pack;         ///< Destination components, including any rows to preserve.
    Scalar* direct;    ///< Base address if the entire destination is in file order.
    Rows rows;         ///< Range to update in the destination.

    /// @brief Chooses the exact source type without converting integer IDs through floating point.
    /// @param name Stable name owned by the reader.
    /// @param info Metadata for the selected file group.
    /// @param count Number of file rows on this block, including ghosts for a cells dataset.
    /// @param limit Maximum workspace in bytes, zero for the full transfer.
    /// @return Typed host storage and operations for this file layout.
    ReadTransfer<Exec> operator()(std::string_view name, const io::solver_fields::FieldInfo& info,
                                  std::size_t count, std::size_t limit) const {
        using enum io::solver_fields::ValueType;
        if constexpr (std::is_floating_point_v<Scalar>) {
            if (info.type == Float32) return prepare<float>(name, info.location, count, limit);
            if (info.type == Float64) return prepare<double>(name, info.location, count, limit);
            read_error(name, "must be floating point");
        } else {
            if (info.type == Int32) return prepare<std::int32_t>(name, info.location, count, limit);
            if (info.type == UInt32) return prepare<std::uint32_t>(name, info.location, count, limit);
            if (info.type == Int64) return prepare<std::int64_t>(name, info.location, count, limit);
            if (info.type == UInt64) return prepare<std::uint64_t>(name, info.location, count, limit);
            read_error(name, "must be integral");
        }
    }

private:
    /// @brief Allocates one file-precision buffer and binds its selected prefix to the destination.
    /// @tparam T Scalar type stored in the file.
    /// @param name Stable name owned by the reader.
    /// @param location Selected file group.
    /// @param count Total local rows in this dataset.
    /// @param limit Device workspace limit in bytes.
    /// @return Reusable transfer for this dataset.
    template<class T>
    ReadTransfer<Exec> prepare(std::string_view name, io::solver_fields::Location location,
                               std::size_t count, std::size_t limit) const {
        constexpr auto width = Pack::components;
        const auto size = mpi::checked_product(count, width);
        const auto bytes = mpi::checked_product(size, sizeof(T));
        mpi::require(rows.count <= count, "Snapshot: input has too few local rows");
        using Host = Kokkos::View<T*, Kokkos::HostSpace>;
        Host host;
        if (bytes != 0) host = Host(Kokkos::view_alloc(Kokkos::WithoutInitializing, "snapshot/read"), size);
        ReadTransfer<Exec> result;
        result.field = {name, location, width, std::span<T>{host.data(), size}};
        result.valid = [host, selected = rows.count] { return valid_rows<Pack>(host.data(), selected, Indices{}); };
        if (rows.count == 0) return result;

        const auto selected = rows.count * width;
        const auto source = Kokkos::subview(host, std::pair{std::size_t{0}, selected});
        if constexpr (std::is_same_v<Scalar, T>) {
            if (direct) {
                using Target = Kokkos::View<T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                const Target target(direct + mpi::checked_product(rows.first, width), selected);
                result.upload = [source, target](const Exec& exec, const Scratch&) {
                    Kokkos::deep_copy(exec, target, source);
                };
                return result;
            }
        }
        if constexpr (std::is_same_v<Space, Kokkos::HostSpace>) {
            const auto target = slice(pack, rows, Indices{});
            result.upload = [source, target](const Exec& exec, const Scratch&) {
                fields::copy_from_dofs_async(exec, source, target);
            };
        } else {
            result.bytes = workspace_bytes(selected * sizeof(T), width * sizeof(T), limit);
            result.upload = [source, target = pack, range = rows](const Exec& exec, const Scratch& scratch) {
                using Buffer = Kokkos::View<T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                const Buffer buffer(reinterpret_cast<T*>(scratch.data()), scratch.extent(0) / sizeof(T));
                unpack_chunks_async(exec, source, buffer, target, range);
            };
        }
        return result;
    }
};

} // namespace krona::snapshot::detail
