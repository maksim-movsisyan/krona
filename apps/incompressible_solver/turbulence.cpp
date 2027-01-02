#include "turbulence.hpp"
#include "turbulence_kernels.hpp"

#include <krona/mesh/host/aux_connectivity.hpp>
#include <krona/mesh/host/mesh_part.hpp>

namespace krona::apps::incompressible_solver {

void WallPatches::prepare(const mesh::host::MeshPart& host, mesh::host::MeshAuxConnectivity& connectivity,
                          mesh::host::MeshAuxGeometry& geometry, const boundary::physical::Configuration& bc,
                          mesh::host::WallDistanceMethod method, mpi::CommView comm) {
    namespace ph = boundary::physical;
    // Use the replicated catalog even on ranks with no local wall faces.
    const auto is_wall = [](const ph::ConfigCondition& condition) {
        return std::visit([](const auto& data) {
            return ph::is_no_slip_wall<std::remove_cvref_t<decltype(data)>, ph::InputParameter>;
        }, condition);
    };
    labelled.assign(host.patches.size(), 0);
    for (const auto& patch : bc.patches) {
        const auto id = static_cast<std::size_t>(patch.patch_id);
        mpi::require(id < host.patches.size() && host.patches[id].name == patch.name,
                     "SA-neg: boundary patch ID or name does not match the mesh");
        labelled[id] = static_cast<std::uint8_t>(is_wall(patch.condition));
    }
    unlabelled = bc.unlabelled && is_wall(*bc.unlabelled);
    const auto stats = geometry.add_wall_distance(host, connectivity, comm, labelled,
        {.method = method, .include_unlabelled = unlabelled});
    mpi::require(stats.converged, "SA-neg: wall distance did not converge");
    mpi::require(!stats.unreachable_owned, "SA-neg: every cell needs a reachable no-slip wall");
}

Kokkos::View<const std::uint8_t*, execution::MemorySpace>
WallPatches::mask(const mesh::host::MeshPart& host, const execution::ExecutionSpace& exec) const {
    const auto first = static_cast<std::size_t>(host.n_inner_faces);
    const auto count = static_cast<std::size_t>(host.n_faces) - first;
    Kokkos::View<std::uint8_t*, execution::MemorySpace> wall(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "no_slip"), count);
    auto flags = Kokkos::create_mirror_view(Kokkos::WithoutInitializing, wall);
    for (std::size_t b = 0; b < count; ++b) {
        const auto patch = host.face_patch[first + b];
        flags(b) = patch == mesh::invalid_patch_id ? static_cast<std::uint8_t>(unlabelled)
                                                  : labelled[static_cast<std::size_t>(patch)];
    }
    Kokkos::deep_copy(exec, wall, flags);
    exec.fence("SA-neg: uploaded wall mask");
    return wall;
}

void add_turbulence_output(snapshot::Writer<>& writer, mesh::device::MeshView<> mesh,
                           mesh::device::AuxGeometryView<> geometry,
                           Kokkos::View<const std::uint8_t*, execution::MemorySpace> wall,
                           fields::FieldStorage<StorageReal, 9>::view_type gradient,
                           fields::FieldStorage<ComputeReal, 1>::const_view_type eddy, ComputeReal rho, ComputeReal mu) {
    using snapshot::field;
    using snapshot::outputs;
    writer.add_extended(outputs(field("turbulent_viscosity"), field("turbulent_viscosity_ratio")),
                        detail::ViscosityOutput{eddy, mu});
    const auto& g = mesh.geometry;
    writer.add_boundary(outputs(field<3>("wall_shear_stress"), field("friction_velocity"), field("y_plus")),
                        detail::WallOutput{wall, gradient, g.face_normal_x, g.face_normal_y, g.face_normal_z,
                                           geometry.face_normal_dist, static_cast<std::size_t>(mesh.sizes.n_cells),
                                           static_cast<std::size_t>(mesh.sizes.n_inner_faces), rho, mu});
}

} // namespace krona::apps::incompressible_solver
