#pragma once

#include <krona/diagnostics/status.hpp>
#include <krona/snapshot/detail/values.hpp>

namespace krona::snapshot::detail {

/// @brief One slot per failure reason. Each nonzero slot identifies a failed dataset.
enum class Error { Invalid, Range, Missing, Duplicate, Count };
using Errors = diagnostics::Layout<Error::Count, std::size_t>;
using Flags = diagnostics::DeviceFlags<Errors>;

/// @brief Collects related results for one row. Copies refer to the same local assignment flags.
/// @tparam T File scalar type shared by the group.
/// @tparam Widths Component counts of the results.
template<class T, std::size_t... Widths>
class Output {
    static constexpr auto count = sizeof...(Widths);

public:
    /// @brief Connects a thread to its row in each contiguous dataset.
    /// @param data First value in the first dataset.
    /// @param rows Number of rows in each output slice.
    /// @param row Local output row in the current chunk.
    /// @param assigned Thread-local flags shared by all copies of this object.
    /// @param errors Diagnostic slots for the current write.
    /// @param base Index of the first dataset in the writer.
    KOKKOS_INLINE_FUNCTION
    Output(T* data, std::size_t rows, std::size_t row, bool* assigned, Flags errors, std::size_t base)
        : data_(data), rows_(rows), row_(row), assigned_(assigned), errors_(errors), base_(base) {}

    /// @brief Marks this row as physically invalid. The writer rejects the entire snapshot.
    /// @tparam I Index of the result to name in the diagnostic.
    template<std::size_t I = 0>
    KOKKOS_INLINE_FUNCTION void fail() const {
        static_assert(I < count);
        record(Error::Invalid, I);
    }

    /// @brief Stores one result in its final component order, checking every conversion.
    /// @tparam I Zero-based dataset index within this group.
    /// @tparam Value Scalar, fixed array or KRONA math type with the declared width.
    /// @param value Result for this row.
    template<std::size_t I, class Value>
    KOKKOS_INLINE_FUNCTION void set(const Value& value) const {
        static_assert(I < count, "Snapshot: result index exceeds the group size");
        constexpr std::size_t widths[]{Widths...};
        constexpr auto width = widths[I];
        const auto& values = components(value);
        static_assert(std::remove_cvref_t<decltype(values)>::size() == width, "Snapshot: result width mismatch");
        if (assigned_[I]) {
            record(Error::Duplicate, I);
            return;
        }
        assigned_[I] = true;
        std::size_t preceding = 0;
        for (std::size_t j = I; j != 0; --j) preceding += widths[j - 1];
        auto* target = data_ + preceding * rows_ + row_ * width;
        for (std::size_t c = 0; c < width; ++c) {
            if (!in_range<T>(values[c])) {
                record(Error::Range, I);
                return;
            }
            target[c] = static_cast<T>(values[c]);
        }
    }

    /// @brief Detects omitted outputs before the next row can reuse the buffer.
    KOKKOS_INLINE_FUNCTION void finish() const {
        for (std::size_t i = 0; i < count; ++i)
            if (!assigned_[i]) record(Error::Missing, i);
    }

private:
    T* data_;             ///< Dataset-major output storage for this chunk.
    std::size_t rows_;    ///< Number of rows per dataset.
    std::size_t row_;     ///< Row within this chunk.
    bool* assigned_;      ///< One local flag per result.
    Flags errors_;        ///< Shared diagnostics for this write.
    std::size_t base_;    ///< First dataset index in the host list.

    /// @brief Stores a one-based dataset index so zero always means success.
    /// @param error Failure category.
    /// @param i Index within this group.
    KOKKOS_INLINE_FUNCTION void record(Error error, std::size_t i) const {
        Kokkos::atomic_max(errors_.values + static_cast<std::size_t>(error), base_ + i + 1);
    }
};

/// @brief Adapts a single return value to the same checked path as grouped results.
/// @tparam Function Device function returning one result for a source row.
template<class Function>
struct Single {
    Function evaluate; ///< Borrowed field views and constants copied with the evaluator.

    /// @brief Evaluates the single result once.
    /// @tparam Out Output with one named dataset.
    /// @param i Source row in mesh order.
    /// @param out Result destination.
    template<class Out>
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, Out out) const {
        out.template set<0>(evaluate(i));
    }
};

/// @brief Evaluates every requested result in one pass over a mesh range.
/// @tparam Function Device function accepting the source index and the output object.
/// @tparam T File scalar type.
/// @tparam Widths Components of each dataset, in registration order.
template<class Function, class T, std::size_t... Widths>
struct Evaluate {
    Function function;  ///< User evaluator shared by all outputs.
    T* data;            ///< Start of the current output chunk.
    std::size_t first;  ///< First source index, including any skipped ghosts.
    std::size_t rows;   ///< Number of rows in the current chunk.
    Flags errors;       ///< Diagnostic slots for this write.
    std::size_t base;   ///< First output descriptor in the writer.

    /// @brief Writes one row of every dataset.
    /// @param row Local index within the output chunk.
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t row) const {
        bool assigned[sizeof...(Widths)]{};
        const Output<T, Widths...> out(data, rows, row, assigned, errors, base);
        function(first + row, out);
        out.finish();
    }
};

} // namespace krona::snapshot::detail
