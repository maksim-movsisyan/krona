#pragma once

#include <krona/execution/utils.hpp>
#include <krona/numerics/face_quadrature/host/mesh_rule.hpp>

namespace krona::numerics::face_quadrature {

/// @brief Reads prepared points by local face and slot on the execution space.
template<class Space>
struct PreparedRule {
    using memory_space = Space;
    Kokkos::View<const std::size_t*, Space> offsets;
    Kokkos::View<const Point*, Space> points;

    KOKKOS_INLINE_FUNCTION std::size_t size() const {
        return offsets.extent(0) == 0 ? 0 : offsets.extent(0) - 1;
    }

    KOKKOS_INLINE_FUNCTION std::size_t point_count(std::size_t face) const {
        KOKKOS_ASSERT(face < size());
        return offsets(face + 1) - offsets(face);
    }

    KOKKOS_INLINE_FUNCTION Point point(std::size_t face, std::size_t slot) const {
        KOKKOS_ASSERT(face < size() && slot < point_count(face));
        return points(offsets(face) + slot);
    }
};

/// @brief Uploads rules once for a fixed geometry and face ordering.
template<class Exec>
class FaceQuadratureStorage {
    using Space = typename Exec::memory_space;
    Kokkos::View<std::size_t*, Space> offsets_;
    Kokkos::View<Point*, Space> points_;

    template<class View, class Input>
    static void upload(const Exec& exec, View view, const Input& input) {
        using Value = typename View::value_type;
        using HostView = Kokkos::View<const Value*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
        Kokkos::deep_copy(exec, view, HostView(input.data(), input.size()));
    }

public:
    /// @brief Copies the supplied data. The host arrays can be released once this returns.
    FaceQuadratureStorage(const FaceQuadratureData& data, const Exec& exec) {
        execution::require_kokkos();
        mpi::require(!data.offsets.empty() && data.offsets.front() == 0 &&
                     data.offsets.back() == data.points.size(), "Face quadrature: invalid point offsets");
        for (std::size_t f = 1; f < data.offsets.size(); ++f)
            mpi::require(data.offsets[f - 1] < data.offsets[f], "Face quadrature: invalid face row");

        execution::complete(exec, [&] {
            offsets_ = decltype(offsets_)(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                        "face_quadrature/offsets"), data.offsets.size());
            points_ = decltype(points_)(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                      "face_quadrature/points"), data.points.size());
            upload(exec, offsets_, data.offsets);
            upload(exec, points_, data.points);
        });
    }

    [[nodiscard]] PreparedRule<Space> view() const { return {offsets_, points_}; }
};

} // namespace krona::numerics::face_quadrature
