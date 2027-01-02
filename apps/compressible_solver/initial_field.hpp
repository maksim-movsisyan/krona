#pragma once

#include <krona/flow/initial_state.hpp>
#include <krona/snapshot/reader.hpp>

namespace krona::apps::compressible_solver {

/// @brief Samples primitive data in the precision used by the equation of state.
/// @tparam Real Computation precision.
/// @tparam Views Borrowed pressure, velocity and temperature components.
template<class Real, class Views>
struct InitialPrimitives {
    Views input; ///< Loaded primitive fields.

    /// @brief Reads a complete row before either destination is updated.
    /// @param cell Owned cell index.
    /// @return Primitive state for initialization.
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t cell) const { return input.template read<Real>(cell); }
};

/// @brief Loads owned primitives and reconstructs both state packs with the current EOS.
/// @tparam Exec Solver execution space.
/// @tparam Conserved Writable owned conservative pack in computation precision.
/// @tparam Scalar,Vector Named extended primitive fields.
/// @tparam EOS Equation of state shared with the solver.
/// @param exec Execution instance ordering the transfers and initialization.
/// @param path,block,comm Snapshot path, mesh layout and communicator.
/// @param conserved Owned density, momentum and energy density.
/// @param pressure,velocity,temperature Extended primitive destinations.
/// @param eos Equation of state for the initial pressure and temperature.
/// @return Metadata of the loaded snapshot.
template<class Exec, class Conserved, class Scalar, class Vector, class EOS>
io::solver_fields::Step initialize_from_snapshot(const Exec& exec, const std::filesystem::path& path,
                                                 const io::solver_mesh::BlockLayout& block, mpi::CommView comm,
                                                 Conserved conserved, Scalar& pressure, Vector& velocity,
                                                 Scalar& temperature, EOS eos) {
    using Real = typename Conserved::value_type;
    const auto primitives = fields::pack(pressure.view(), velocity.view(), temperature.view());
    const auto load = [&](auto& p, auto& u, auto& t) {
        snapshot::Reader reader(exec, block, comm);
        reader.add(p, u, t);
        const auto step = reader.read(path);
        const auto input = flow::primitive_views(p.view(), u.view(), t.view());
        flow::initialize_from_primitive(exec, conserved, primitives, eos,
            InitialPrimitives<Real, decltype(input)>{input});
        return step;
    };

    return load(pressure, velocity, temperature);
}

} // namespace krona::apps::compressible_solver
