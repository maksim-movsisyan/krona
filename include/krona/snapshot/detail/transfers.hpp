#pragma once

#include <krona/fields/transfer.hpp>
#include <krona/io/solver_fields/hdf5.hpp>

#include <algorithm>
#include <functional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace krona::snapshot::detail {

/// @brief One contiguous range of local rows in a borrowed source.
struct Rows {
    std::size_t first;  ///< Source index of the first row.
    std::size_t count;  ///< Number of rows in the file slice.
};

/// @brief Finds data already in file order. Separate pack components may belong to different allocations.
/// @tparam T Output scalar type.
/// @tparam Input Field view, rank-one view or component pack.
/// @tparam Pack Flattened descriptors of the input.
/// @param input Original view, used to prove that all components share one allocation.
/// @param pack Borrowed components in file order.
/// @return Base address for a direct transfer, or null when packing is needed.
template<class T, class Input, class Pack>
const T* contiguous_data(const Input& input, const Pack& pack) {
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

/// @brief Packs a range without copying or converting any rows outside it.
/// @tparam Exec Execution space used for the transfer.
/// @tparam Pack Source component descriptors.
/// @tparam Buffer Flat destination view in row-major order.
/// @tparam I Component indices in file order.
/// @param exec Instance shared with the producer.
/// @param pack Complete local input.
/// @param rows Source range.
/// @param buffer Destination with exactly enough space for this range.
/// @param indices Compile-time list of components.
template<class Exec, class Pack, class Buffer, std::size_t... I>
void pack_async(const Exec& exec, const Pack& pack, Rows rows, Buffer buffer, std::index_sequence<I...> /*indices*/) {
    const auto range = std::pair{rows.first, rows.first + rows.count};
    const auto slice = fields::pack(Kokkos::subview(pack.template component<I>(), range)...);
    fields::copy_to_dofs_async(exec, slice, buffer);
}

/// @brief Packs whole rows into a shared workspace, copying each chunk before reusing it.
/// @tparam Exec Instance type for all kernels and transfers.
/// @tparam Pack Borrowed component descriptors.
/// @tparam Host Contiguous output view in host memory.
/// @tparam Buffer Typed workspace in the execution space, large enough for at least one row.
/// @param exec Instance shared with the solver.
/// @param pack Full local source.
/// @param rows Range to pack, starting at an arbitrary source row.
/// @param host Destination starting at row zero.
/// @param buffer Temporary storage reused from the beginning on every pass.
template<class Exec, class Pack, class Host, class Buffer>
void copy_chunks_async(const Exec& exec, const Pack& pack, Rows rows, Host host, Buffer buffer) {
    constexpr auto width = Pack::components;
    const auto capacity = buffer.extent(0) / width;
    mpi::require(capacity > 0, "Snapshot: scratch limit cannot hold one output row");
    for (std::size_t offset = 0; offset < rows.count;) {
        const auto count = std::min(capacity, rows.count - offset);
        const auto chunk = Kokkos::subview(buffer, std::pair{std::size_t{0}, count * width});
        const auto target = Kokkos::subview(host, std::pair{offset * width, (offset + count) * width});
        pack_async(exec, pack, {rows.first + offset, count}, chunk, std::make_index_sequence<width>{});
        Kokkos::deep_copy(exec, target, chunk);
        offset += count;
    }
}

/// @brief Owns reusable host buffers and schedules transfers in registration order.
/// @tparam Exec Execution space of the source fields.
template<class Exec>
class Transfers {
    using Space = typename Exec::memory_space;
    using Scratch = Kokkos::View<unsigned char*, Space>;
    using Operation = std::function<void(const Exec&, const Scratch&)>;
    static constexpr bool on_host = std::is_same_v<Space, Kokkos::HostSpace>;

public:
    /// @brief Sets the maximum number of bytes shared by packed device transfers.
    /// @param limit Maximum scratch size. Zero lets the largest slice determine the size.
    explicit Transfers(std::size_t limit) : limit_(limit) {}

    /// @brief Binds one dataset to a borrowed host range or a persistent staging buffer.
    /// @tparam T File scalar type supported by the host I/O layer.
    /// @tparam Pack Source descriptors in file order.
    /// @param name Stable dataset name.
    /// @param location Destination group.
    /// @param pack Full local source.
    /// @param direct Contiguous base address or null for packed transfers.
    /// @param rows Range to read from the source.
    template<class T, class Pack>
    void bind(std::string_view name, io::solver_fields::Location location, const Pack& pack,
              const T* direct, Rows rows) {
        static_assert(std::is_constructible_v<decltype(io::solver_fields::WriteField::values), std::span<const T>>,
                      "Snapshot: unsupported file scalar type");
        static_assert(!std::is_integral_v<T> || std::is_integral_v<typename Pack::value_type>,
                      "Snapshot: convert floating-point data to integers explicitly before registration");
        static_assert(std::is_same_v<typename Pack::memory_space, Space>,
                      "Snapshot: source must live in the writer's memory space");
        constexpr auto width = Pack::components;
        const auto size = mpi::checked_product(rows.count, width);
        const auto bytes = mpi::checked_product(size, sizeof(T));
        const T* data = nullptr;
        if (size != 0) {
            if (direct) direct += mpi::checked_product(rows.first, width);
            if (on_host && direct) data = direct;
            else data = stage(pack, direct, rows, size, bytes);
        }
        // Empty ranks must still submit the same typed dataset as their peers.
        fields_.push_back({name, location, width, std::span<const T>{data, size}});
    }

    /// @brief Allocates the shared workspace once all requirements are known.
    /// @param exec Instance used for the allocation.
    void allocate(const Exec& exec) {
        if (scratch_bytes_ != 0)
            scratch_ = Scratch(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "snapshot/packed"), scratch_bytes_);
    }

    /// @brief Queues all refreshes. The same instance orders each copy before the next scratch use.
    /// @param exec Instance shared with the solver.
    void refresh_async(const Exec& exec) const {
        for (const auto& operation : operations_) operation(exec, scratch_);
    }

    /// @brief Returns the file descriptors in registration order.
    /// @return Borrowed host buffers ready to read after the execution instance completes.
    [[nodiscard]] std::span<const io::solver_fields::WriteField> fields() const { return fields_; }

private:
    std::size_t limit_;                                   ///< Optional device workspace cap in bytes.
    std::size_t scratch_bytes_ = 0;                       ///< Largest workspace needed by a single operation.
    Scratch scratch_;                                     ///< Reused from offset zero for every packed chunk.
    std::vector<Operation> operations_;                   ///< Each queued operation owns its host view.
    std::vector<io::solver_fields::WriteField> fields_;   ///< File descriptors borrowing names and data.

    /// @brief Builds a refresh operation for nonempty data that cannot be borrowed by HDF5.
    /// @tparam T Output scalar type.
    /// @tparam Pack Borrowed source components.
    /// @param pack Full local source.
    /// @param direct First scalar of this slice, or null when packing is needed.
    /// @param rows Range within the source.
    /// @param size Number of output scalars.
    /// @param bytes Size of the output in bytes.
    /// @return Stable host address owned by the stored operation.
    template<class T, class Pack>
    const T* stage(const Pack& pack, const T* direct, Rows rows, std::size_t size, std::size_t bytes) {
        using Host = Kokkos::View<T*, Kokkos::HostSpace>;
        Host host(Kokkos::view_alloc(Kokkos::WithoutInitializing, "snapshot/host"), size);
        if constexpr (on_host) {
            operations_.emplace_back([host, pack, rows](const Exec& exec, const Scratch&) {
                pack_async(exec, pack, rows, host, std::make_index_sequence<Pack::components>{});
            });
        } else if (direct) {
            using Source = Kokkos::View<const T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            operations_.emplace_back([host, source = Source(direct, size)](const Exec& exec, const Scratch&) {
                Kokkos::deep_copy(exec, host, source);
            });
        } else {
            constexpr auto row_bytes = Pack::components * sizeof(T);
            const auto capacity = (limit_ ? std::min(limit_, bytes) : bytes) / row_bytes;
            mpi::require(capacity > 0, "Snapshot: scratch limit cannot hold one output row");
            scratch_bytes_ = std::max(scratch_bytes_, capacity * row_bytes);
            operations_.emplace_back([host, pack, rows, capacity](const Exec& exec, const Scratch& scratch) {
                using Buffer = Kokkos::View<T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
                // The Kokkos allocation base is aligned for every supported scalar type.
                const Buffer buffer(reinterpret_cast<T*>(scratch.data()), capacity * Pack::components);
                copy_chunks_async(exec, pack, rows, host, buffer);
            });
        }
        return host.data();
    }
};

} // namespace krona::snapshot::detail
