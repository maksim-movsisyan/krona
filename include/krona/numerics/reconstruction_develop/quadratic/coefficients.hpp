#pragma once

#include <krona/numerics/reconstruction_develop/detail/validation.hpp>
#include <krona/numerics/reconstruction_develop/limiter_types.hpp>
#include <krona/numerics/reconstruction_develop/quadratic/plan.hpp>
#include <krona/numerics/reconstruction_develop/schemes/polynomial.hpp>

namespace krona::numerics::reconstruction_develop {

/// @brief Cell/component access to fitted derivatives.
/// @tparam Value A Cartesian gradient or a symmetric Hessian.
/// @tparam Components Number of reconstructed variables in field order.
template <class Value, std::size_t Components, class Space>
struct DerivativeFieldView {
    using memory_space = Space;
    static constexpr std::size_t components = Components;
    Kokkos::View<Value**, Kokkos::LayoutRight, Space> entries;

    KOKKOS_INLINE_FUNCTION std::size_t size() const { return entries.extent(0); }
    KOKKOS_INLINE_FUNCTION Value& operator()(std::size_t cell, std::size_t component) const {
        return entries(cell, component);
    }
};

/// @brief Holds the fitted first and second derivatives for each reconstructed variable.
/// @tparam Exec Execution space that owns the destination memory.
/// @tparam Components Number of variables in the input field.
/// @tparam Real Precision used to store the computed derivatives.
template <class Exec, std::size_t Components, class Real = ComputeReal>
class QuadraticCoefficients {
    static_assert(Components > 0 && std::is_floating_point_v<Real>);
    using Space = typename Exec::memory_space;
    using Gradients = DerivativeFieldView<Vector<Real>, Components, Space>;
    using Hessians = DerivativeFieldView<SymmetricTensor<Real>, Components, Space>;
    Gradients gradients_;
    Hessians hessians_;

public:
    /// @brief Allocates one gradient and Hessian per owned cell and variable.
    QuadraticCoefficients(const Exec& exec, std::size_t owned)
        : gradients_{decltype(gradients_.entries)(
              Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "polynomial/gradients"), owned, Components)},
          hessians_{decltype(hessians_.entries)(
              Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "polynomial/hessians"), owned, Components)} {}

    std::size_t size() const { return gradients_.size(); }
    Gradients gradients() const { return gradients_; }
    Hessians hessians() const { return hessians_; }

    /// @brief Binds fitted coefficients to the existing mean-preserving evaluation formula.
    /// @param moments Cell moment provider from the same geometry snapshot used to fit.
    template <class Moments>
    auto formula(Moments moments) const {
        detail::require_accessible<Exec, Moments>();
        if constexpr (requires { moments.size(); })
            mpi::require(moments.size() >= size(), "Polynomial coefficients: moment extent is too short");
        return Quadratic{gradients_, hessians_, moments};
    }
};

namespace detail {

/// @brief Applies stored geometry to the cell-average differences for one owned cell.
template <class Arithmetic, class Stencil, class Values, class Gradients, class Hessians>
struct FitCellPolynomial {
    Stencil stencil;
    Values values;
    Gradients gradients;
    Hessians hessians;

    KOKKOS_INLINE_FUNCTION void operator()(std::size_t cell) const {
        const auto begin = stencil.offsets(cell);
        const auto end = stencil.offsets(cell + 1);
        for (std::size_t component = 0; component < Values::components; ++component) {
            Kokkos::Array<Arithmetic, 9> fit{};
            const auto base = static_cast<Arithmetic>(values(cell, component));
            for (std::size_t slot = begin; slot < end; ++slot) {
                const auto sample = static_cast<std::size_t>(stencil.samples(slot));
                const auto difference = static_cast<Arithmetic>(values(sample, component)) - base;
                const auto& weights = stencil.weights(slot);
                for (std::size_t i = 0; i < 9; ++i)
                    fit[i] += static_cast<Arithmetic>(weights[i]) * difference;
            }
            using Stored = typename std::remove_cvref_t<decltype(gradients(cell, component))>::value_type;
            gradients(cell, component) = {static_cast<Stored>(fit[0]), static_cast<Stored>(fit[1]),
                                          static_cast<Stored>(fit[2])};
            hessians(cell, component) = {static_cast<Stored>(fit[3]), static_cast<Stored>(fit[4]),
                                         static_cast<Stored>(fit[5]), static_cast<Stored>(fit[6]),
                                         static_cast<Stored>(fit[7]), static_cast<Stored>(fit[8])};
        }
    }
};

} // namespace detail

/// @brief Queues the fit of a mean-preserving polynomial from current cell averages.
/// @tparam Arithmetic Accumulation type for the dot products against the prepared weights.
/// @param exec Execution instance ordering the work with field updates and consumers.
/// @param plan Fixed geometry and indices for the reconstruction.
/// @param values Owned and imported cell averages in the plan's local ordering.
/// @param output Fitted derivatives of the owned cells in range.
/// @param range Half-open owned cell interval to fit. The default covers all owned cells.
/// @details There is no fence. Complete any input halo updates before the kernel reads those
/// entries and keep the backing arrays alive through completion. Linear and constant fallbacks
/// store zero Hessians; the constant fallback also stores a zero gradient.
template <class Arithmetic = AccumulationReal, class Exec, class Values, std::size_t Components, class Real>
void compute_quadratic_coefficients_async(const Exec& exec, const QuadraticPlan<Exec>& plan, Values values,
                                          const QuadraticCoefficients<Exec, Components, Real>& output,
                                          CellRange range = {}) {
    static_assert(std::is_floating_point_v<Arithmetic> && Values::components == Components);
    mpi::require(Kokkos::is_initialized() && !Kokkos::is_finalized(), "Polynomial fit: inactive Kokkos");
    if (range.end == std::numeric_limits<std::size_t>::max())
        range.end = plan.owned_cells();
    mpi::require(range.begin <= range.end && range.end <= plan.owned_cells(), "Polynomial fit: invalid cell range");
    if (range.begin == range.end)
        return;
    detail::validate_values<Exec>(values, plan.required_value_entries());
    mpi::require(output.size() >= range.end, "Polynomial fit: coefficient extent is too short");

    const auto stencil = plan.view();
    const auto gradients = output.gradients();
    const auto hessians = output.hessians();
    using Kernel = detail::FitCellPolynomial<Arithmetic, decltype(stencil), Values, decltype(gradients), decltype(hessians)>;
    using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
    mpi::guarded([&] {
        Kokkos::parallel_for("reconstruction_develop/fit_quadratic", Policy(exec, range.begin, range.end),
                             Kernel{stencil, values, gradients, hessians});
    });
}

} // namespace krona::numerics::reconstruction_develop
