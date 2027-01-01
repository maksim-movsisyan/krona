#pragma once

#include <krona/boundary/detail/tabulated_values.hpp>
#include <krona/boundary/patch_conditions.hpp>
#include <krona/transport/turbulence/boundary/inflow.hpp>

#include <optional>
#include <variant>
#include <vector>

namespace krona::transport::turbulence {

/// @brief Owns one turbulence variable's inlet and backflow data for a mesh.
/// @tparam Exec Execution space used by the flow manager.
/// @tparam Real Arithmetic type of the turbulence equation.
template<class Exec, class Real>
class InflowValues {
    using Values = boundary::detail::TabulatedPatchValues<Real, typename Exec::memory_space>;

public:
    /// @brief Collectively loads each prescribed profile once, including on ranks with empty patches.
    /// @param input Conditions in file order.
    /// @param catalog Patch ranges shared with the flow manager.
    /// @param host Mesh supplying local face centroids.
    /// @param comm Mesh communicator.
    /// @param exec Execution instance for profile uploads.
    InflowValues(const boundary::PatchConditions<Inflow>& input, const boundary::PatchCatalog& catalog,
                 const mesh::host::MeshPart& host, mpi::CommView comm, const Exec& exec)
        : labelled_(catalog.patches().size()) {
        mpi::require(!comm.is_null() && host.rank == comm.rank() && host.nprocs == comm.size(),
                     "Turbulence boundary: profiles require the mesh communicator");
        const auto load = [&](const Inflow& inflow, boundary::PatchRange range) -> std::optional<Values> {
            if (!inflow.value) return std::nullopt;
            return boundary::detail::bind_parameter<Real>(*inflow.value, range, host, comm, exec, [](Real) {});
        };
        boundary::detail::bind_configured_patches(catalog, input.patches, [&](const auto& patch, auto range) {
            labelled_[static_cast<std::size_t>(patch.patch_id)] = load(patch.condition, range);
        });
        if (input.unlabelled) unlabelled_ = load(*input.unlabelled, catalog.unlabelled());
    }

    /// @brief Selects the local provider on the host. An omitted value leaves backflow disabled.
    /// @tparam Emit Callback from the turbulence boundary view.
    /// @param range Local face range of a physical patch.
    /// @param emit Receives a provider or a missing value.
    template<class Emit>
    void operator()(boundary::PatchRange range, const Emit& emit) const {
        const auto& values = range.patch_id == mesh::invalid_patch_id
            ? unlabelled_ : labelled_.at(static_cast<std::size_t>(range.patch_id));
        if (values) emit(*values);
        else emit(std::monostate{});
    }

private:
    std::vector<std::optional<Values>> labelled_; ///< Profile or constant indexed by mesh patch ID.
    std::optional<Values> unlabelled_;            ///< Incoming value for faces without a label.
};

} // namespace krona::transport::turbulence
