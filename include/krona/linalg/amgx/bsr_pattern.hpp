#pragma once

#include <krona/linalg/amgx/csr_pattern.hpp>

namespace krona::linalg {

/// @brief Interprets a CSR graph as a graph of fixed-size dense blocks.
/// @tparam Exec Kokkos execution space used by both the block and scalar maps.
/// @details A graph entry stands for one dense block. The expanded map gives every component
/// its own scalar ID for vectors and solvers. Copies share the graph, entry map, and maps.
template<class Exec = execution::ExecutionSpace>
class BsrPattern {
public:
    using execution_space = Exec;
    using memory_space = typename CsrPattern<Exec>::memory_space;

    /// @brief Builds a block pattern and collectively expands its owned distribution.
    /// @param block_graph One row and column ID per block row or column.
    /// @param block_size Number of rows and columns in each dense block, equal on every rank.
    BsrPattern(const CsrPattern<Exec>& block_graph, LocalOrdinal block_size)
        : graph_(block_graph), distribution_(block_graph.distribution().expanded(checked_size(block_size))), block_size_(block_size) {
        const std::size_t per_block = static_cast<std::size_t>(block_size_)*static_cast<std::size_t>(block_size_);
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<LocalOrdinal>::max());
        mpi::require(graph_.local_nonzeros() < limit / per_block &&
                     block_distribution().global_size() <= limit / static_cast<std::size_t>(block_size_),
                     "Linalg: BSR dimensions exceed AmgX int limits");
    }

    [[nodiscard]] const CsrPattern<Exec>& block_graph() const noexcept { return graph_; }

    /// @brief Returns the owned map with one local position per block row.
    [[nodiscard]] const Distribution<Exec>& block_distribution() const noexcept { return graph_.distribution(); }
    /// @brief Returns the owned map used by vectors, with all components of each block row together.
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return distribution_; }

    [[nodiscard]] LocalOrdinal block_size() const noexcept { return block_size_; }
    /// @brief Counts stored dense blocks, including any whose coefficients are zero.
    [[nodiscard]] std::size_t local_nonzeros() const noexcept { return graph_.local_nonzeros(); }
    [[nodiscard]] std::size_t local_values() const noexcept
    { return local_nonzeros()*static_cast<std::size_t>(block_size_)*static_cast<std::size_t>(block_size_); }

    /// @brief Checks whether a scalar graph identifies the same block entry slots.
    [[nodiscard]] bool shares_graph(const CsrPattern<Exec>& other) const noexcept {
        return graph_.shares_graph(other);
    }
    [[nodiscard]] bool has_input_mapping() const noexcept { return graph_.has_input_mapping(); }
    [[nodiscard]] auto input_to_entry() const { return graph_.input_to_entry(); }
    [[nodiscard]] std::span<const std::size_t> host_input_to_entry() const { return graph_.host_input_to_entry(); }

private:
    static LocalOrdinal checked_size(LocalOrdinal size) {
        mpi::require(size > 0, "Linalg: nonpositive component count");
        mpi::require(size <= std::numeric_limits<LocalOrdinal>::max()/size,
                     "Linalg: squared block size exceeds AmgX int limits");
        return size;
    }
    CsrPattern<Exec> graph_;
    Distribution<Exec> distribution_;
    LocalOrdinal block_size_;
};

} // namespace krona::linalg