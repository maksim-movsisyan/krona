#pragma once

#include <krona/boundary/detail/config_binding.hpp>
#include <krona/boundary/detail/tabulated_values.hpp>
#include <krona/transport/turbulence/boundary/config.hpp>

namespace krona::transport::turbulence {

/// @brief Owns the samples of one transported variable for the lifetime of a calculation.
/// @tparam Real Arithmetic used by the scalar projection.
/// @tparam Exec Execution space reading the samples.
template<class Real, class Exec>
class IncomingProfiles {
    using Values = boundary::detail::TabulatedPatchValues<Real, typename Exec::memory_space>;

    /// @brief Device provider that defers missing backflow data until a face actually admits fluid.
    struct Provider {
        Values values;           ///< Constant or samples owned by this patch.
        bool prescribed = false; ///< False when the outlet has no incoming value.

        /// @brief Samples only the incoming faces selected by the projection.
        /// @tparam Context Face context used by the scalar operator.
        /// @param face Current incoming face.
        /// @return Signed value or the nonfinite marker handled by convection diagnostics.
        template<class Context>
        KOKKOS_INLINE_FUNCTION Real operator()(const Context& face) const {
            return prescribed ? values(face) : Kokkos::quiet_NaN_v<Real>;
        }

        /// @brief Validates supplied data without requiring unused backflow values.
        /// @tparam ExecutionSpace Space used to evaluate this patch.
        /// @param range Local patch range.
        template<class ExecutionSpace>
        void validate(boundary::PatchRange range) const {
            if (prescribed) values.template validate<ExecutionSpace>(range);
        }
    };

public:
    /// @brief Samples the replicated configuration in patch ID order, including locally empty ranges.
    /// @param field Values from the model reader.
    /// @param catalog,host Patch intervals and the mesh supplying their centroids.
    /// @param comm Mesh communicator.
    /// @param exec Instance used for uploading the samples.
    IncomingProfiles(const IncomingField& field, const boundary::PatchCatalog& catalog,
                     const mesh::host::MeshPart& host, mpi::CommView comm, const Exec& exec)
        : labelled_(catalog.patches().size()) {
        const auto convert = [](double x) {
            return boundary::detail::checked_parameter<Real>(x, "Turbulence boundary");
        };
        for (const auto& [id, input] : field) {
            mpi::require(id == -1 || (id >= 0 && static_cast<std::uint64_t>(id) < labelled_.size()),
                         "Turbulence boundary: invalid patch ID");
            const auto range = id == -1 ? catalog.unlabelled() : catalog.patches()[static_cast<std::size_t>(id)].range;
            auto& provider = id == -1 ? unlabelled_ : labelled_[static_cast<std::size_t>(id)];
            if (const auto* number = std::get_if<double>(&input))
                provider.values.constant = convert(*number);
            else
                provider.values = boundary::detail::load_patch_values<Real>(
                    std::get<std::filesystem::path>(input), range, host, comm, exec, convert);
            provider.prescribed = true;
        }
    }

    /// @brief Selects the device provider on the host without performing file access.
    /// @tparam Emit Projection callback receiving one patch provider.
    /// @param range Patch being projected by the physical manager.
    /// @param emit Synchronous callback binding the selected data.
    template<class Emit>
    void operator()(boundary::PatchRange range, const Emit& emit) const {
        emit(range.patch_id == -1 ? unlabelled_ : labelled_.at(static_cast<std::size_t>(range.patch_id)));
    }

private:
    std::vector<Provider> labelled_; ///< One provider per label, independent of local patch size.
    Provider unlabelled_;            ///< Shared treatment for faces without a label.
};

} // namespace krona::transport::turbulence
