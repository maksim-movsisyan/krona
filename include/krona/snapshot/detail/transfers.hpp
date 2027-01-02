#pragma once

#include <krona/fields/transfer.hpp>
#include <krona/snapshot/detail/computed.hpp>

#include <algorithm>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace krona::snapshot::detail {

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
/// @param buffer Destination with exactly enough space for this range (slice of scratch buffer).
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
    using Status = diagnostics::Status<Exec, Errors>;
    using Operation = std::function<void(const Exec&, const Scratch&, Flags)>;
    static constexpr bool on_host = std::is_same_v<Space, Kokkos::HostSpace>;

public:
    /// @brief Sets the maximum number of bytes shared by packed device transfers.
    /// @param limit Maximum scratch size (in bytes). Zero lets the largest slice determine the size.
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

    /// @brief Adds one group of computed datasets backed by a single host allocation.
    /// @tparam T File scalar type.
    /// @tparam Widths Component counts of the group.
    /// @tparam Function Device evaluator writing every output for one source row.
    /// @param names Stable dataset names in evaluation order.
    /// @param location File group receiving all results.
    /// @param rows Source indices for this location.
    /// @param function Evaluator copied into the persistent operation.
    template<class T, std::size_t... Widths, class Function>
    void compute(const std::array<std::string_view, sizeof...(Widths)>& names,
                 io::solver_fields::Location location, Rows rows, const Function& function) {
        static_assert(std::is_constructible_v<decltype(io::solver_fields::WriteField::values), std::span<const T>>,
                      "Snapshot: unsupported file scalar type");
        using Group = Computed<Widths...>;
        using Host = Kokkos::View<T*, Kokkos::HostSpace>;
        
        const auto base = fields_.size();
        const auto size = mpi::checked_product(rows.count, Group::width);
        const auto bytes = mpi::checked_product(size, sizeof(T));
        Host host;
        if (size != 0) {
            needs_status_ = true;
            host = Host(Kokkos::view_alloc(Kokkos::WithoutInitializing, "snapshot/computed"), size);
            if constexpr (!on_host) reserve(bytes, Group::width * sizeof(T));
            operations_.emplace_back(ComputeOperation<T, Function, Widths...>{host, function, rows, base});
        }
        std::span<const T> remaining{host.data(), size};
        for (std::size_t i = 0; i < names.size(); ++i) {
            const auto width = Group::widths[i];
            const auto count = rows.count * width;
            fields_.push_back({names[i], location, width, remaining.first(count)});
            remaining = remaining.subspan(count);
        }
    }

    /// @brief Allocates the shared workspace once all requirements are known.
    /// @param exec Instance used for the allocation.
    void allocate(const Exec& exec) {
        if (needs_status_) status_.emplace(exec);
        if (scratch_bytes_ != 0)
            scratch_ = Scratch(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "snapshot/packed"), scratch_bytes_);
    }

    /// @brief Refreshes all host buffers and waits once for the data and any evaluator errors.
    /// @param exec Instance shared with the solver.
    void refresh(const Exec& exec) const {
        Flags flags{};
        if (status_) {
            status_->begin_async();
            flags = status_->device_flags(exec);
        }
        for (const auto& operation : operations_) operation(exec, scratch_, flags);
        if (status_) check_results(status_->check(), fields_);
        else exec.fence("snapshot: host fields ready");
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

    bool needs_status_ = false;                           ///< At least one evaluator has local rows.
    mutable std::optional<Status> status_;                ///< One reusable diagnostic batch per writer.

    /// @brief Reserves a share of the common workspace, rounded down to whole rows.
    /// @param bytes Total size of this local slice.
    /// @param row_bytes Bytes in one row of all outputs produced together.
    /// @return Maximum number of rows to process per kernel.
    std::size_t reserve(std::size_t bytes, std::size_t row_bytes) {
        const auto capacity = (limit_ ? std::min(limit_, bytes) : bytes) / row_bytes;
        mpi::require(capacity > 0, "Snapshot: scratch limit cannot hold one output row");
        scratch_bytes_ = std::max(scratch_bytes_, capacity * row_bytes);
        return capacity;
    }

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
            operations_.emplace_back([host, pack, rows](const Exec& exec, const Scratch&, Flags) {
                pack_async(exec, pack, rows, host, std::make_index_sequence<Pack::components>{});
            });
        } else if (direct) {
            using Source = Kokkos::View<const T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            operations_.emplace_back([host, source = Source(direct, size)](const Exec& exec, const Scratch&, Flags) {
                Kokkos::deep_copy(exec, host, source);
            });
        } else {
            const auto capacity = reserve(bytes, Pack::components * sizeof(T));
            operations_.emplace_back([host, pack, rows, capacity](const Exec& exec, const Scratch& scratch, Flags) {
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
