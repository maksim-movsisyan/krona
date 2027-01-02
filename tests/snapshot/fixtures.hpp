#pragma once

#include <krona/snapshot/writer.hpp>

namespace krona::test::snapshots {

using Block = io::solver_mesh::BlockLayout;

/// @brief Reverses block order and gives only block zero a boundary.
/// @param comm Test communicator.
/// @return Layout with three owned cells and two ghosts per rank.
inline Block layout(mpi::CommView comm) {
    Block block;
    block.decomposition_id[0] = 1;
    block.blocks = comm.size();
    block.rank = comm.rank();
    block.block = block.blocks - 1 - block.rank;
    const auto b = static_cast<std::uint64_t>(block.block);
    const auto n = static_cast<std::uint64_t>(block.blocks);
    block.owned_cells = {3 * b, 3, 3 * n};
    block.cells = {5 * b, 5, 5 * n};
    block.boundary_faces = {b ? 2u : 0u, b ? 0u : 2u, 2};
    return block;
}

inline std::size_t allocations = 0; ///< Number of writer buffer allocations.

/// @brief Counts named staging allocations on the host and device.
inline void count_buffers(Kokkos::Tools::SpaceHandle, const char* name, const void*, std::uint64_t) {
    if (name && (std::string_view{name}.starts_with("snapshot/") ||
                 std::string_view{name}.starts_with("diagnostics/status"))) ++allocations;
}

/// @brief Installs the counter only while this test owns the execution instance.
struct AllocationCounter {
    Kokkos::Tools::allocateDataFunction previous = Kokkos::Tools::Experimental::get_callbacks().allocate_data; ///< Saved hook.

    /// @brief Starts counting writer allocations.
    AllocationCounter() {
        allocations = 0;
        Kokkos::Tools::Experimental::set_allocate_data_callback(count_buffers);
    }

    /// @brief Restores the profiling hook.
    ~AllocationCounter() { Kokkos::Tools::Experimental::set_allocate_data_callback(previous); }
};

} // namespace krona::test::snapshots
