#pragma once

#include "../snapshot_writer.hpp"
#include <krona/boundary/patches.hpp>
#include <krona/boundary/physical/config.hpp>
#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/aux_view.hpp>
#include <krona/mesh/device/mesh_view.hpp>
#include <krona/transport/incompressible/config.hpp>

namespace krona::apps::incompressible_solver {

/// @brief Uses the same no-slip patches for wall distance and wall output.
struct WallPatches {
    std::vector<std::uint8_t> labelled; ///< One flag per patch in mesh order.
    bool unlabelled = false;            ///< Common condition for faces without a label.

    /// @brief Selects no-slip patches from the replicated mesh catalog and flow conditions.
    /// @param catalog Mesh patch IDs and names.
    /// @param bc Physical conditions, including CSV-backed patches.
    void classify(const boundary::PatchCatalog& catalog, const boundary::physical::Configuration& bc);

    /// @brief Computes cell distances from the selected wall patches.
    /// @param host,connectivity,geometry Host mesh and its auxiliary data.
    /// @param method Wall distance algorithm.
    /// @param comm Mesh communicator.
    void prepare(const mesh::host::MeshPart& host, mesh::host::MeshAuxConnectivity& connectivity,
                 mesh::host::MeshAuxGeometry& geometry, mesh::host::WallDistanceMethod method, mpi::CommView comm) const;
};

/// @brief Owns reusable output buffers for quantities derived from the accepted fields.
class TurbulenceOutput {
    using Exec = execution::ExecutionSpace;
    using Space = Exec::memory_space;
    using Scalar = fields::FieldStorage<StorageReal, 1, Exec>;

public:
    /// @brief Registers cell and boundary quantities with the snapshot writer.
    /// @param exec Instance used by the flow solver.
    /// @param host Local mesh with grouped faces.
    /// @param walls Patch flags used for wall distance.
    /// @param writer Writer borrowing the fields until the final snapshot.
    TurbulenceOutput(const Exec& exec, const mesh::host::MeshPart& host, const WallPatches& walls,
                     SnapshotWriter<Exec>& writer);

    /// @brief Computes viscosity and wall data only when a snapshot is due.
    /// @param mesh,geometry Mesh normals and wall-normal cell heights.
    /// @param gradient Velocity derivatives including boundary samples.
    /// @param eddy Current dynamic eddy viscosity.
    /// @param rho,mu Constant density and molecular dynamic viscosity.
    void refresh(mesh::device::MeshView<Space> mesh, mesh::device::AuxGeometryView<Space> geometry,
                 fields::FieldStorage<StorageReal, 9, Exec>::view_type gradient,
                 fields::FieldStorage<ComputeReal, 1, Exec>::const_view_type eddy, ComputeReal rho, ComputeReal mu);

private:
    Exec exec_;                                        ///< Same instance as the snapshot transfers.
    Kokkos::View<std::uint8_t*, Space> wall_;          ///< One flag per boundary face.
    Scalar viscosity_;                                 ///< Dynamic eddy viscosity in output precision.
    Scalar ratio_;                                     ///< Eddy viscosity divided by molecular viscosity.
    fields::FieldStorage<StorageReal, 3, Exec> shear_; ///< Tangential force per area exerted on the wall.
    Scalar friction_;                                  ///< Friction velocity.
    Scalar y_plus_;                                    ///< Owner height in wall units.
};

} // namespace krona::apps::incompressible_solver
