#pragma once

#include <krona/io/solver_fields/hdf5.hpp>
#include <krona/snapshot/detail/kernels.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <string>
#include <utility>

namespace krona::snapshot::detail {

/// @brief One contiguous range of local rows in a source.
struct Rows {
    std::size_t first;  ///< Source index of the first row.
    std::size_t count;  ///< Number of rows in the file slice.
};

/// @brief Checks failed datasets after the single batch synchronization.
/// @param report Completed diagnostics for the current write.
/// @param fields Ordered list used to resolve the one-based indices.
inline void check_results(const diagnostics::Report<Errors>& report,
                          std::span<const io::solver_fields::WriteField> fields) {
    const auto check = [&](Error error, const char* reason) {
        const auto index = report.get<Errors>(error);
        if (index != 0)
            mpi::fatal("Snapshot: " + std::string{reason} + " for '" + std::string{fields[index - 1].name} + "'");
    };
    check(Error::Invalid, "evaluator reported an invalid result");
    check(Error::Range, "nonfinite or out-of-range result");
    check(Error::Missing, "missing result");
    check(Error::Duplicate, "duplicate result");
}

/// @brief Schedules one evaluator over a local slice, splitting device work at whole rows.
/// @tparam Widths Component counts of the packed results.
template<std::size_t... Widths>
struct Computed {
    static constexpr std::array widths{Widths...};          ///< Components of individual results.
    static constexpr std::size_t width = (Widths + ...);    ///< Total scalars produced per source row.
    static_assert([] {
        std::size_t total = 0;
        for (auto n : widths) {
            if (n == 0 || n > std::numeric_limits<std::size_t>::max() - total) return false;
            total += n;
        }
        return true;
    }(), "Snapshot: invalid group width");

    /// @brief Launches one kernel that writes contiguous blocks for all datasets.
    /// @tparam Exec Execution space of the source and destination.
    /// @tparam Function Device evaluator.
    /// @tparam T Destination scalar type.
    /// @param exec Instance ordering the write.
    /// @param function User computation.
    /// @param rows Source range for this kernel.
    /// @param data Output buffer for the current slice.
    /// @param errors Shared batch diagnostics.
    /// @param base Index of the first dataset.
    template<class Exec, class Function, class T>
    static void submit(const Exec& exec, const Function& function, Rows rows, T* data, Flags errors, std::size_t base) {
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        Kokkos::parallel_for("snapshot/evaluate", Policy(exec, 0, rows.count),
                             Evaluate<Function, T, Widths...>{function, data, rows.first, rows.count, errors, base});
    }

    /// @brief Evaluates into shared scratch and copies each result to its final host range.
    /// @tparam Exec Execution space used by the solver.
    /// @tparam Function Device evaluator.
    /// @tparam Host Flat host buffer containing all results in dataset order.
    /// @tparam Buffer Shared scratch view of the file scalar type.
    /// @param exec Instance shared by the kernels and copies.
    /// @param function User computation.
    /// @param rows Source range for all chunks.
    /// @param host Persistent output buffer.
    /// @param buffer Workspace for at least one whole row.
    /// @param errors Shared batch diagnostics.
    /// @param base Index of the first dataset.
    template<class Exec, class Function, class Host, class Buffer>
    static void chunks(const Exec& exec, const Function& function, Rows rows, Host host, Buffer buffer,
                       Flags errors, std::size_t base) {
        const auto capacity = buffer.extent(0) / width;
        mpi::require(capacity > 0, "Snapshot: scratch limit cannot hold one output row");
        for (std::size_t offset = 0; offset < rows.count;) {
            const auto count = std::min(capacity, rows.count - offset);
            submit(exec, function, {rows.first + offset, count}, buffer.data(), errors, base);
            if (count == rows.count) {
                Kokkos::deep_copy(exec, host, Kokkos::subview(buffer, std::pair{std::size_t{0}, count * width}));
                return;
            }
            // Each field occupies count rows in scratch and rows.count rows on the host.
            std::size_t preceding = 0;
            for (const auto components : widths) {
                const auto source = preceding * count;
                const auto target = preceding * rows.count + offset * components;
                const auto size = count * components;
                Kokkos::deep_copy(exec, Kokkos::subview(host, std::pair{target, target + size}),
                                  Kokkos::subview(buffer, std::pair{source, source + size}));
                preceding += components;
            }
            offset += count;
        }
    }
};

/// @brief Holds an evaluator until finalization binds its destination buffers.
/// @tparam T File scalar type.
/// @tparam Function Device evaluator copied by value.
/// @tparam Widths Field widths in registration order.
template<class T, class Function, std::size_t... Widths>
struct Registration {
    std::array<std::string_view, sizeof...(Widths)> names; ///< Names owned by the writer.
    io::solver_fields::Location location;                  ///< File group for all outputs.
    Rows rows;                                             ///< Source range in mesh order.
    Function function;                                     ///< Evaluator to install at finalization.

    /// @brief Registers the output slices and a single refresh operation.
    /// @tparam Transfers Transfer plan for the execution space.
    /// @param transfers Writer's persistent storage.
    template<class Transfers>
    void operator()(Transfers& transfers) const {
        transfers.template compute<T, Widths...>(names, location, rows, function);
    }
};

/// @brief Owns the host output and refreshes it on each save.
/// @tparam T File scalar type.
/// @tparam Function Device evaluator.
/// @tparam Widths Field widths in registration order.
template<class T, class Function, std::size_t... Widths>
struct ComputeOperation {
    Kokkos::View<T*, Kokkos::HostSpace> host; ///< Contiguous host slices in dataset order.
    Function function;                        ///< Evaluator shared by all outputs.
    Rows rows;                                ///< Source range in mesh order.
    std::size_t base;                         ///< First dataset in the writer.

    /// @brief Submits the evaluation and copies on a single execution instance.
    /// @tparam Exec Execution space for the source fields.
    /// @tparam Scratch Shared byte workspace for all operations.
    /// @param exec Solver instance.
    /// @param scratch Reusable workspace on a separate device.
    /// @param flags Diagnostic slots for the current write.
    template<class Exec, class Scratch>
    void operator()(const Exec& exec, const Scratch& scratch, Flags flags) const {
        using Group = Computed<Widths...>;
        using Space = typename Exec::memory_space;
        if constexpr (std::is_same_v<Space, Kokkos::HostSpace>) {
            Group::submit(exec, function, rows, host.data(), flags, base);
        } else {
            using Buffer = Kokkos::View<T*, Space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
            const Buffer buffer(reinterpret_cast<T*>(scratch.data()), scratch.extent(0) / sizeof(T));
            Group::chunks(exec, function, rows, host, buffer, flags, base);
        }
    }
};

} // namespace krona::snapshot::detail
