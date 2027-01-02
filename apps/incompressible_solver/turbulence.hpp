#pragma once

#include <krona/boundary/physical/config.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/snapshot/writer.hpp>
#include <krona/transport/incompressible/config.hpp>

#include <cstdint>
#include <vector>

namespace krona::apps::incompressible_solver {

/// @brief Uses the same no-slip patches for wall distance and wall output.
struct WallPatches {
    std::vector<std::uint8_t> labelled; ///< One flag per patch in mesh order.
    bool unlabelled = false;            ///< Common condition for faces without a label.

    /// @brief Selects walls from the physical conditions and computes cell distances.
    /// @param host,connectivity,geometry Host mesh and its auxiliary data.
    /// @param bc Physical patches, including any CSV overrides.
    /// @param method Method for computing wall distance.
    /// @param comm Mesh communicator.
    void prepare(const mesh::host::MeshPart& host, mesh::host::MeshAuxConnectivity& connectivity,
                 mesh::host::MeshAuxGeometry& geometry, const boundary::physical::Configuration& bc,
                 mesh::host::WallDistanceMethod method, mpi::CommView comm);

    /// @brief Uploads the no-slip selection once for a series of snapshots.
    /// @param host Grouped mesh used to prepare the wall distance.
    /// @param exec Writer execution instance.
    /// @return Managed mask in boundary order. The wall evaluator retains its allocation.
    [[nodiscard]] Kokkos::View<const std::uint8_t*, execution::MemorySpace>
    mask(const mesh::host::MeshPart& host, const execution::ExecutionSpace& exec) const;
};

/// @brief Registers viscosity and wall quantities evaluated only when saving an accepted state.
/// @param writer Writer borrowing the solver fields and mesh views.
/// @param mesh,geometry Grouped mesh and normal owner heights.
/// @param wall No-slip mask in boundary face order.
/// @param gradient Extended velocity derivatives.
/// @param eddy Current dynamic eddy viscosity.
/// @param rho,mu Constant density and molecular dynamic viscosity.
void add_turbulence_output(snapshot::Writer<>& writer, mesh::device::MeshView<> mesh,
                           mesh::device::AuxGeometryView<> geometry,
                           Kokkos::View<const std::uint8_t*, execution::MemorySpace> wall,
                           fields::FieldStorage<StorageReal, 9>::view_type gradient,
                           fields::FieldStorage<ComputeReal, 1>::const_view_type eddy, ComputeReal rho, ComputeReal mu);

} // namespace krona::apps::incompressible_solver
