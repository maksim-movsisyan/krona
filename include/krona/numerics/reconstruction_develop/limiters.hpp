#pragma once

#include <krona/execution/types.hpp>
#include <krona/numerics/reconstruction_develop/limiter_types.hpp>

namespace krona::numerics::reconstruction_develop {

// The ratio functions scale the line increment while evaluating a TVD trace.
namespace tvd {

/// @brief Limits the line slope by the smaller of the two adjacent slopes.
struct Minmod {
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(R r) const {
        return Kokkos::max(R{0}, Kokkos::min(R{1}, r));
    }
};

/// @brief Uses the more compressive of the two minmod combinations.
struct Superbee {
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(R r) const {
        return Kokkos::max(R{0}, Kokkos::max(Kokkos::min(R{2} * r, R{1}), Kokkos::min(r, R{2})));
    }
};

/// @brief Limits the centered slope using both one-sided slopes.
struct MonotonizedCentral {
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(R r) const {
        return Kokkos::max(R{0}, Kokkos::min(R{2}, Kokkos::min(R{2} * r, (R{1} + r) / R{2})));
    }
};

/// @brief Uses the harmonic mean of positive one-sided slopes.
struct VanLeer {
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(R r) const {
        if (!(r > R{0}))
            return R{0};
        return r <= R{1} ? R{2} * r / (R{1} + r) : R{2} / (R{1} + R{1} / r);
    }
};

/// @brief Blends positive one-sided slopes with a smooth ratio law.
struct VanAlbada {
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(R r) const {
        if (!(r > R{0}))
            return R{0};
        if (r > R{1}) {
            const R inv = R{1} / r;
            return (R{1} + inv) / (R{1} + inv * inv);
        }
        return r * (r + R{1}) / (r * r + R{1});
    }
};

/// @brief Limits the biased third-order ratio law on a uniform line.
struct Koren {
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(R r) const {
        return Kokkos::max(R{0}, Kokkos::min(R{2}, Kokkos::min(R{2} * r, (R{1} + R{2} * r) / R{3})));
    }
};

} // namespace tvd

/// @brief Scales an increment to stay within the sampled bounds at the requested point.
struct BarthJespersen {
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(const LimiterContext<R>& c) const {
        if (c.increment == R{0})
            return R{1};
        const R allowed = c.increment > R{0} ? c.maximum - c.value : c.minimum - c.value;
        return Kokkos::max(R{0}, Kokkos::min(R{1}, allowed / c.increment));
    }
};

/// @brief Uses zero regularization in the Venkatakrishnan formula.
struct ZeroRegularization {
    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(const LimiterContext<R>&) const {
        return R{0};
    }
};

/// @brief Uses the same smoothing scale for each cell and variable.
/// @tparam Real Type storing epsilon, in the reconstructed variable's units.
template <class Real = ComputeReal>
struct ConstantRegularization {
    Real epsilon = 0;

    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(const LimiterContext<R>&) const {
        return static_cast<R>(epsilon);
    }
};

/// @brief Smoothly reduces the increment near a sampled bound.
/// @tparam Regularization Policy returning a nonnegative smoothing scale for the current point.
/// Even at epsilon=0 it may reduce an already bounded increment (allowed/increment=1 gives 3/4).
/// A custom regularization(context) can supply cell/component-dependent epsilon without new arrays.
template <class Regularization = ZeroRegularization>
struct Venkatakrishnan {
    Regularization regularization{};

    template <class R>
    KOKKOS_INLINE_FUNCTION R operator()(const LimiterContext<R>& c) const {
        if (c.increment == R{0})
            return R{1};
        const R a = Kokkos::abs(c.increment);
        const R b = Kokkos::max(R{0}, c.increment > R{0} ? c.maximum - c.value : c.value - c.minimum);
        const R epsilon = static_cast<R>(regularization(c));
        KOKKOS_ASSERT(epsilon >= R{0} && Kokkos::isfinite(epsilon));
        // Normalize before squaring to keep large but finite magnitudes representable.
        const R scale = Kokkos::max(a, Kokkos::max(b, epsilon));
        const R x = a / scale, y = b / scale, e = epsilon / scale;
        return Kokkos::min(R{1}, (y * y + R{2} * x * y + e * e) / (y * y + x * y + R{2} * x * x + e * e));
    }
};
template <class R>
Venkatakrishnan(R) -> Venkatakrishnan<R>;

} // namespace krona::numerics::reconstruction_develop
