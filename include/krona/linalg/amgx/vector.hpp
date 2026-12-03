#pragma once

#include <krona/linalg/amgx/distribution.hpp>
#include <krona/fields/transfer.hpp>


namespace krona::linalg {

namespace amgx {
template<class, class, class> class MatrixStorage;
}

/// @brief Owns the locally assembled values in component order, one column per vector.
template<class Scalar = SolverReal, class Exec = execution::ExecutionSpace>
class Vector {
public:
    using scalar_type = Scalar;
    using execution_space = Exec;
    using memory_space = typename Exec::memory_space;
    using view_type = Kokkos::View<Scalar**, Kokkos::LayoutLeft, memory_space>;
    
    explicit Vector(const Distribution<Exec>& distribution) : distribution_(distribution),
        values_(mpi::guarded([&] { return view_type("linalg/vector", distribution.local_size(), 1); })) {}
    Vector(const Vector&) = delete;
    Vector& operator=(const Vector&) = delete;
    ~Vector() { commit(); }

    [[nodiscard]] std::size_t local_size() const noexcept { return distribution_.local_size(); }
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return distribution_; }

    /// @brief Gets writable device values.
    /// Submit kernels on exec. End the batch with commit() before using a different
    /// execution instance or passing the vector to a blocking algebra operation.
    [[nodiscard]] auto edit(const Exec& exec = {}) {
        begin_access(exec);
        return values_;
    }
    /// @brief Gets a read-only device view in the access batch on exec.
    [[nodiscard]] auto read(const Exec& exec = {}) const {
        begin_access(exec);
        return typename view_type::const_type(values_);
    }
    /// @brief Gets a view for full overwrite.
    [[nodiscard]] auto overwrite(const Exec& exec = {}) {
        return edit(exec);
    }
    /// @brief Waits for kernels in the access batch on its execution instance.
    void commit() const {
        if (pending_) { mpi::guarded([&] { pending_exec_.fence("Linalg: vector accesses committed"); }); pending_ = false; }
    }
    void require_committed() const
    { mpi::require(!pending_, "Linalg: vector has pending reads or writes; call commit()"); }


    void fill_async(Scalar value, const Exec& exec = {})
    { mpi::guarded([&] { Kokkos::deep_copy(exec, overwrite(exec), value); }); }

    /// @brief Blocking fill; waits only for the selected execution instance.
    void fill(Scalar value, const Exec& exec = {})
    { fill_async(value, exec); commit(); }

    /// @brief Copies an owned prefix asynchronously; component strides are respected.
    template<class Component>
    void copy_from_component_async(Component component, const Exec& exec = {}) {
        static_assert(Kokkos::is_view<Component>::value && Component::rank == 1,
                      "Linalg: a component must be a rank-one Kokkos view");
        const auto target = overwrite(exec);
        fields::copy_to_dofs_async(exec, component, Kokkos::subview(target, Kokkos::ALL(), 0));
    }

    /// @brief Copies to an owned prefix asynchronously; ghost/boundary tails are untouched.
    template<class Component>
    void copy_to_component_async(Component component, const Exec& exec = {}) const {
        static_assert(Kokkos::is_view<Component>::value && Component::rank == 1,
                      "Linalg: a component must be a rank-one Kokkos view");
        const auto source = read(exec);
        fields::copy_from_dofs_async(exec, Kokkos::subview(source, Kokkos::ALL(), 0), component);
    }

    /// @brief Blocking copy; commits this vector's access batch on exec before returning.
    template<class Component>
    void copy_from_component(Component component, const Exec& exec = {})
    { copy_from_component_async(component, exec); commit(); }

    template<class Component>
    void copy_to_component(Component component, const Exec& exec = {}) const
    { copy_to_component_async(component, exec); commit(); }

private:
    template<class, class, class> friend class amgx::MatrixStorage;
    template<class> friend class Solver;

    Scalar* data() noexcept { return values_.data(); }
    const Scalar* data() const noexcept { return values_.data(); }

    Distribution<Exec> distribution_;
    view_type values_;
    mutable Exec pending_exec_{};
    mutable bool pending_ = false;

    void begin_access(const Exec& exec) const {
        mpi::require(!pending_ || pending_exec_ == exec,
                     "Linalg: commit before switching execution instances");
        pending_exec_ = exec;
        pending_ = true;
    }
};

} // namespace krona::linalg
