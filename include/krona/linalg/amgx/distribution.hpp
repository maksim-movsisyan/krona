#pragma once

#include <krona/execution/types.hpp>
#include <krona/linalg/indices.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/mpi/error.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace krona::linalg {
namespace amgx {

/// @brief Stores the original global row IDs and maps them to dense AmgX row numbers.
class RowDistribution {
public:
    /// @brief Collectively builds the row mapping, preserving the order of owned_gids on each rank.
    RowDistribution(std::span<const GlobalOrdinal> owned_gids, mpi::CommView comm);

    mpi::CommView comm() const noexcept { return comm_; }
    std::span<const GlobalOrdinal> owned_gids() const noexcept { return owned_gids_; }
    std::int64_t global_size() const noexcept { return offsets_.back(); }
    std::int64_t first_row() const noexcept { return offsets_[static_cast<std::size_t>(comm_.rank())]; }

    /// @brief Returns the row offsets for the AmgX communicator, excluding ranks with no rows.
    [[nodiscard]] std::vector<std::int64_t> partition_offsets() const;

    /// @brief Collectively maps column GIDs to dense AmgX row numbers in input order.
    [[nodiscard]] std::vector<std::int64_t> resolve(std::span<const GlobalOrdinal> columns) const;

private:
    mpi::CommView comm_;                         ///< Borrowed communicator, including ranks with no owned rows.
    std::vector<GlobalOrdinal> owned_gids_;      ///< Original GIDs of this rank's rows, in local row order.
    std::vector<std::int64_t> offsets_;          ///< Prefix sums of row counts in communicator rank order (MPI_Exscan(row_count)).
    
    // Distributed lookup from original GIDs to AmgX row numbers.
    // Built only when the input GIDs differ from the AmgX numbering.
    // The entry for gid is stored on rank gid % comm_.size().
    std::vector<GlobalOrdinal> directory_gids_;  ///< Sorted lookup keys, including GIDs of rows owned by other ranks.
    std::vector<std::int64_t> directory_rows_;   ///< AmgX row number for directory_gids_[i] at the same index i.

    bool contiguous_ = false;                    ///< True if all original GIDs already match their dense row numbers.
};

} // namespace amgx

/// @brief Shares the ownership and local row ordering of a distributed system.
template<class Exec = execution::ExecutionSpace>
class Distribution {
public:
    using execution_space = Exec;
    using memory_space = typename Exec::memory_space;

    Distribution(std::span<const GlobalOrdinal> owned_gids, mpi::CommView comm)
        : data_(mpi::guarded([&] { return std::make_shared<amgx::RowDistribution>(owned_gids, comm); })) {}

    [[nodiscard]] std::size_t local_size() const noexcept { return data_->owned_gids().size(); }
    [[nodiscard]] std::uint64_t global_size() const noexcept { return static_cast<std::uint64_t>(data_->global_size()); }
    [[nodiscard]] mpi::CommView communicator() const noexcept { return data_->comm(); }

    [[nodiscard]] GlobalOrdinal global_id(LocalOrdinal row) const {
        mpi::require(row >= 0 && static_cast<std::size_t>(row) < local_size(), "Linalg: invalid owned row");
        return data_->owned_gids()[static_cast<std::size_t>(row)];
    }

    [[nodiscard]] bool shares_map(const Distribution& other) const noexcept { return data_ == other.data_; }
    [[nodiscard]] const amgx::RowDistribution& rows() const noexcept { return *data_; }

    /// @brief Expands each row into contiguous component DOFs, in local cell order.
    [[nodiscard]] Distribution expanded(LocalOrdinal components) const;

private:
    std::shared_ptr<const amgx::RowDistribution> data_;
};

} // namespace krona::linalg

#include <krona/linalg/amgx/detail/expanded_distribution.hpp>
