#pragma once

#include <krona/linalg/csr_pattern.hpp>
#include <krona/linalg/face_assembly_map.hpp>
#include <krona/linalg/mesh_adapter.hpp>

#include <cstddef>
#include <utility>

namespace krona::linalg {

/// @brief Builds the sparse cell-neighbour graph and direct lookup arrays used by assembly kernels.
/// @tparam Exec Kokkos execution space used to build the pattern and upload the lookup arrays.
/// @details Construction is collective and waits for the upload. Copies share all prepared allocations.
/// The plan retains the prepared data and borrows the communicator. Rebuild after changes to
/// connectivity, the halo plan, or local cell and face indices.
template<class Exec = execution::ExecutionSpace>
class FaceAssemblyPlan {
public:
    using execution_space = Exec;
    using memory_space = typename Exec::memory_space;
    using pattern_type = CsrPattern<Exec>;
    using entry_map_type = FaceAssemblyMap<memory_space>;

    /// @brief Prepares a plan for a host partition with grouped internal, interface, and boundary faces.
    /// @param mesh Source partition. The plan does not retain it after construction.
    /// @param comm Communicator matching the mesh partition. Keep it alive while the plan is in use.
    /// @param exec Execution instance used to upload the lookup arrays.
    FaceAssemblyPlan(const mesh::host::MeshPart& mesh, mpi::CommView comm, const Exec& exec = {})
        : prepared_(prepare(mesh, comm, exec)), comm_(comm) {}

    [[nodiscard]] const pattern_type& pattern() const noexcept { return prepared_.pattern; }
    [[nodiscard]] entry_map_type entry_map() const noexcept { return prepared_.entries; }
    [[nodiscard]] mpi::CommView communicator() const noexcept { return comm_; }

private:
    struct Prepared {
        pattern_type pattern;
        entry_map_type entries;
    };
    Prepared prepared_;
    mpi::CommView comm_;

    static Prepared prepare(const mesh::host::MeshPart& mesh, mpi::CommView comm, const Exec& exec) {
        return mpi::guarded([&] {
            execution::require_kokkos();
            mpi::require(mesh.faces_grouped && mesh.n_internal_faces >= 0 &&
                mesh.n_internal_faces <= mesh.n_inner_faces && mesh.n_inner_faces <= mesh.n_faces,
                "Linalg: face assembly requires grouped face intervals");
            const auto numbering = build_cell_numbering(mesh, comm);
            const auto input = make_face_csr(mesh, numbering);
            Distribution<Exec> distribution(numbering.owned_gids(), comm);
            // Matrix assembly uses native slots directly, without an input-to-native permutation.
            pattern_type pattern(distribution, input, exec, false);
            const auto find_entry = pattern.host_entry_lookup();
            auto entries = make_face_assembly_map(mesh, [&](std::size_t row, std::size_t column) {
                return find_entry(row, numbering.cell_to_global[column]);
            }, exec);
            return Prepared{std::move(pattern), std::move(entries)};
        });
    }
};

} // namespace krona::linalg