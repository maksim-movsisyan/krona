#pragma once

#include <krona/numerics/reconstruction_develop/detail/factors_kernel.hpp>
#include <krona/numerics/reconstruction_develop/limiter_points.hpp>
#include <krona/numerics/reconstruction_develop/limiters.hpp>

namespace krona::numerics::reconstruction_develop {

/// @brief Enqueues limiter preparation for a range of owned cells on exec.
/// @tparam Real Arithmetic type of the bounds, increments and working factors.
/// @tparam Values Readable field with owned, ghost and any boundary values addressed by the stencil.
/// @tparam Stencil Reports owned_cells(), required_value_entries(), and separate sample and point rows.
/// Each row provides sample_count(cell), sample(cell,slot), point_count(cell) and point(cell,slot).
/// @tparam Checks PointChecks for a single formula or FaceChecks for the bound interior and boundary traces.
/// @tparam Output Writable field or pack with one factor per variable, or a shared factor with SharedMinimum.
/// @tparam Limiter Maps a point's proposed increment and sampled bounds to a factor in [0,1].
/// @tparam Coupling Controls whether the factors are stored separately or reduced across variables.
/// @param exec Execution instance on which to enqueue the kernel.
/// @param values Current sample values. Complete any remote updates before they are read.
/// @param stencil Sample indices for the bounds and descriptors of the points that must respect them.
/// @param checks Selects the unlimited formula at each point and provides its inputs.
/// @param output Factor field written only in range. It must be disjoint from all inputs.
/// @param limiter Limiter policy, such as BarthJespersen or Venkatakrishnan.
/// @param coupling Componentwise or SharedMinimum.
/// @param range Half-open interval selecting the owned cells to compute.
/// @details There is no fence. Keep the backing arrays alive until the work completes.
/// Exchange the resulting factors before evaluating traces based in MPI ghost cells.
template <class Real = ComputeReal, class Exec, class Values, class Stencil, class Checks, class Output,
          class Limiter = BarthJespersen, class Coupling = Componentwise>
void compute_limiters_async(const Exec& exec, Values values, Stencil stencil, Checks checks, Output output,
                            Limiter limiter = {}, Coupling coupling = {}, CellRange range = {}) {
    static_assert(std::is_floating_point_v<Real> && Values::components > 0);
    static_assert(std::is_same_v<Coupling, Componentwise> || std::is_same_v<Coupling, SharedMinimum>);
    static_assert(Output::components == Values::components || (std::is_same_v<Coupling, SharedMinimum> && Output::components == 1));
    (void)coupling;
    detail::require_accessible<Exec, Stencil>();
    detail::require_accessible<Exec, Output>();
    mpi::require(Kokkos::is_initialized() && !Kokkos::is_finalized(), "Reconstruction develop: inactive Kokkos");

    const auto owned = stencil.owned_cells();
    if (range.end == std::numeric_limits<std::size_t>::max())
        range.end = owned;
    mpi::require(range.begin <= range.end && range.end <= owned, "Reconstruction develop: invalid cell range");
    if (range.begin == range.end)
        return;

    mpi::require(output.size() >= range.end, "Reconstruction develop: output extent is too short");
    detail::validate_values<Exec>(values, Kokkos::max(range.end, stencil.required_value_entries()));
    checks.template validate<Exec>(values, range.end);

    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    using Kernel = detail::PrepareFactors<Real, Values, Stencil, Checks, Output, Limiter, Coupling>;
    mpi::guarded([&] {
        Kokkos::parallel_for("reconstruction_develop/factors", Policy(exec, range.begin, range.end),
                             Kernel{values, stencil, checks, output, limiter});
    });
}

} // namespace krona::numerics::reconstruction_develop
