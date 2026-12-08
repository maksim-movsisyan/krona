#pragma once

#include <krona/execution/utils.hpp>
#include <krona/numerics/reconstruction_develop/quadratic/stencil.hpp>

#include <algorithm>
#include <limits>
#include <string>

namespace krona::numerics::reconstruction_develop {

/// @brief Borrowable kernel inputs of a fixed polynomial fit, in local cell order.
template <class Space>
struct QuadraticStencilView {
    using memory_space = Space;
    Kokkos::View<const std::size_t*, Space> offsets;
    Kokkos::View<const LocalIndex*, Space> samples;
    Kokkos::View<const Kokkos::Array<double, 9>*, Space> weights;
};

/// @brief Stores prepared sample indices and weights for use by the reconstruction kernels.
/// @tparam Exec Kokkos execution space used for uploads and coefficient fitting.
/// @details Construct once per geometry and local cell ordering. Each upload completes before
/// construction returns, so the host stencil can be released afterwards.
template <class Exec>
class QuadraticPlan {
    using Space = typename Exec::memory_space;
    Kokkos::View<std::size_t*, Space> offsets_;
    Kokkos::View<LocalIndex*, Space> samples_;
    Kokkos::View<Kokkos::Array<double, 9>*, Space> weights_;
    std::size_t value_entries_ = 0;

    template <class View, class Input>
    static auto setup(View& view, const Input& input, const Exec& exec, const char* label) {
        view = View(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, std::string(label)), input.size());
        auto mirror = Kokkos::create_mirror(Kokkos::WithoutInitializing, view);
        for (std::size_t i = 0; i < input.size(); ++i)
            mirror(i) = input[i];
        return mirror;
    }

public:
    /// @brief Validates and uploads weights from build_quadratic_stencil.
    QuadraticPlan(const QuadraticStencil& stencil, const Exec& exec)
        : value_entries_(stencil.owned_cells()) {
        mpi::require_csr<decltype(stencil.offsets), decltype(stencil.samples), true>(
            stencil.offsets, stencil.samples, stencil.owned_cells(), "Polynomial plan: invalid stencil CSR");
        mpi::require(stencil.samples.size() == stencil.weights.size(),
                     "Polynomial plan: inconsistent stencil storage");
        for (const auto sample : stencil.samples) {
            mpi::require(sample >= 0, "Polynomial plan: negative sample index");
            const auto row = static_cast<std::size_t>(sample);
            mpi::require(row < std::numeric_limits<std::size_t>::max(), "Polynomial plan: sample index overflow");
            value_entries_ = std::max(value_entries_, row + 1);
        }

        const auto offsets = setup(offsets_, stencil.offsets, exec, "polynomial/offsets");
        const auto samples = setup(samples_, stencil.samples, exec, "polynomial/samples");
        const auto weights = setup(weights_, stencil.weights, exec, "polynomial/weights");
        execution::complete(exec, [&] {
            Kokkos::deep_copy(exec, offsets_, offsets);
            Kokkos::deep_copy(exec, samples_, samples);
            Kokkos::deep_copy(exec, weights_, weights);
        });
    }

    std::size_t owned_cells() const { return offsets_.extent(0) - 1; }
    std::size_t required_value_entries() const { return value_entries_; }

    QuadraticStencilView<Space> view() const { return QuadraticStencilView<Space>{offsets_, samples_, weights_}; }
};

} // namespace krona::numerics::reconstruction_develop
