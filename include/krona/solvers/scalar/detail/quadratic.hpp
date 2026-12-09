#pragma once

#include <krona/fields/field_storage.hpp>
#include <krona/mesh/device/aux_storage.hpp>
#include <krona/numerics/reconstruction/quadratic.hpp>
#include <krona/numerics/reconstruction/quadratic/host/mesh_stencil.hpp>

#include <array>

namespace krona::solvers::scalar::detail {

namespace rec = numerics::reconstruction;

/// @brief Owns one scalar's quadratic stencil, derivatives and their scalar halo representation.
template<class Exec, class Storage>
class QuadraticWorkspace {
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    using Counts = std::array<std::size_t, 3>;

    mesh::host::MeshAuxGeometry host_moments_; // HostSpace storage borrows these arrays.
    mesh::device::AuxGeometryStorage<Exec> moments_;
    Counts counts_{};
    rec::QuadraticPlan<Exec> plan_;
    rec::QuadraticCoefficients<Exec, 1, Storage> coefficients_;
    fields::FieldStorage<Storage, 9, Exec> exchange_field_;

    static auto make_plan(const mesh::host::MeshPart& host, const mesh::host::MeshAuxGeometry& moments,
                          const Exec& exec, Counts& counts) {
        const auto neighbours = mesh::host::build_aux_connectivity(host, mesh::AuxConnType::CellCellsByFace);
        const auto stencil = rec::build_mesh_quadratic_stencil(host, neighbours, moments);
        for (auto degree : stencil.degree)
            ++counts[static_cast<std::size_t>(degree)];
        return rec::QuadraticPlan<Exec>(stencil, exec);
    }

public:
    QuadraticWorkspace(const mesh::host::MeshPart& host, const Exec& exec)
        : host_moments_(mesh::host::build_aux_geometry(host, mesh::AuxGeomType::CellSecondMoments)),
          moments_(host_moments_, exec), plan_(make_plan(host, host_moments_, exec, counts_)),
          coefficients_(exec, static_cast<std::size_t>(host.n_cells)),
          exchange_field_("scalar_solver/quadratic_derivatives", coefficients_.size(), fields::FieldLocation::Cell, exec) {}

    [[nodiscard]] auto formula() const { return coefficients_.formula(moments_.view().cell_second_moments); }
    [[nodiscard]] auto exchange_field() { return exchange_field_.view(); }
    [[nodiscard]] Counts degree_counts() const noexcept { return counts_; }

    /// @brief Fits owned cells and packs their derivatives for the scalar halo exchanger.
    template<class Values>
    void fit_async(const Exec& exec, Values values) {
        rec::compute_quadratic_coefficients_async(exec, plan_, values, coefficients_);
        const auto packed = exchange_field_.view();
        const auto gradients = coefficients_.gradients();
        const auto hessians = coefficients_.hessians();
        Kokkos::parallel_for("scalar_solver/pack_quadratic", Policy(exec, 0, plan_.owned_cells()),
            KOKKOS_LAMBDA(std::size_t cell) {
                const auto g = gradients(cell, 0);
                const auto h = hessians(cell, 0);
                const Storage entries[]{g.x, g.y, g.z, h.xx, h.yy, h.zz, h.xy, h.xz, h.yz};
                for (int c = 0; c < 9; ++c) packed(cell, c) = entries[c];
            });
    }

    /// @brief Restores the received derivatives after the halo exchange completes.
    void unpack_ghosts_async(const Exec& exec) {
        const auto packed = exchange_field_.view().as_const();
        const auto gradients = coefficients_.gradients();
        const auto hessians = coefficients_.hessians();
        Kokkos::parallel_for("scalar_solver/unpack_quadratic", Policy(exec, plan_.owned_cells(), coefficients_.size()),
            KOKKOS_LAMBDA(std::size_t cell) {
                gradients(cell, 0) = {packed(cell, 0), packed(cell, 1), packed(cell, 2)};
                hessians(cell, 0) = {packed(cell, 3), packed(cell, 4), packed(cell, 5),
                                     packed(cell, 6), packed(cell, 7), packed(cell, 8)};
            });
    }
};

} // namespace krona::solvers::scalar::detail
