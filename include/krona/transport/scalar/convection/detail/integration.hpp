#pragma once

#include <krona/transport/scalar/convection/detail/face_flux.hpp>

namespace krona::transport::scalar::convection::detail {

/// @brief Moves the provider's context to a sample and assigns its area weight.
template<class Context, class Point>
KOKKOS_INLINE_FUNCTION auto point_context(Context c, const Point& p) {
    using R = decltype(c.area);
    const auto r = math::cast<R>(p.offset);
    const auto n = math::cast<R>(p.normal);
    c.x += r.x;
    c.y += r.y;
    c.z += r.z;
    c.nx = n.x;
    c.ny = n.y;
    c.nz = n.z;
    c.area = static_cast<R>(p.weight);
    if constexpr (requires { c.distance; c.tx; }) {
        const R distance = math::dot(r, n);
        const auto tangent = r - n * distance;
        c.distance += distance;
        c.tx += tangent.x;
        c.ty += tangent.y;
        c.tz += tangent.z;
    }
    return c;
}

/// @brief Visits each sample with its signed mass rate, positive out of the face owner.
/// @tparam Rule CentroidIntegration or a rule providing point_count(face) and point(face, slot).
/// @tparam Flux Device-callable provider of a face-integrated mass rate, optionally
/// providing at_point(context, slot) for quadrature.
/// @tparam Context InteriorFaceContext or boundary::FaceContext.
/// @tparam Flags Device view holding the batch's error flags.
/// @tparam Visit Device-callable visitor accepting a context, a mass rate, and either
/// a CentroidIntegration tag or a FacePoint for reconstruction.
/// @param rule Integration rule used to select the samples.
/// @param flux Mass-rate provider for the face.
/// @param centroid Context at the face centroid, with the full face area.
/// @param flags Batch to mark if a mass rate is nonfinite.
/// @param visit Callback invoked once at the centroid or for each quadrature sample.
/// @details at_point receives a context whose area is the sample's quadrature weight.
/// It returns a mass rate that already includes that weight. Without at_point, each
/// sample receives the face-integrated rate multiplied by its weight over the face area.
template<class Rule, class Flux, class Context, class Flags, class Visit>
KOKKOS_INLINE_FUNCTION void for_each_flux_point(const Rule& rule, const Flux& flux, const Context& centroid,
                                                const Flags& flags, const Visit& visit) {
    using R = decltype(centroid.area);
    if constexpr (std::is_same_v<Rule, CentroidIntegration>) {
        visit(centroid, mass_flux<R>(flux, centroid, flags), rule);
    } else {
        constexpr bool point_flux = requires { flux.at_point(centroid, std::size_t{}); };
        R rate = 0;
        if constexpr (!point_flux) {
            rate = mass_flux<R>(flux, centroid, flags);
            if (rate == R{0}) return;
        }
        const auto face = static_cast<std::size_t>(centroid.face);
        const auto count = rule.point_count(face);
        for (std::size_t slot = 0; slot < count; ++slot) {
            const auto point = rule.point(face, slot);
            const auto c = point_context(centroid, point);
            const R m = [&] {
                if constexpr (point_flux)
                    return static_cast<R>(flux.at_point(c, slot));
                else
                    return rate * (c.area / centroid.area);
            }();
            if (Kokkos::isfinite(m))
                visit(c, m, numerics::reconstruction::FacePoint<>{face, point.offset, slot});
            else
                flag(flags, BadMassFlux);
        }
    }
}

} // namespace krona::transport::scalar::convection::detail
