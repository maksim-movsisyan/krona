#pragma once

#include <krona/linalg/amgx/bsr_pattern.hpp>
#include <krona/linalg/amgx/detail/system.hpp>
#include <krona/linalg/amgx/vector.hpp>
#include <krona/mpi/collectives.hpp>

#include <type_traits>

namespace krona::linalg {
template<class> class Solver;
}

namespace krona::linalg::amgx {

template<class Input, class Output>
struct SetMatrixValues {
    Input input;
    Output output;
    std::size_t width;

    KOKKOS_INLINE_FUNCTION
    void operator()(std::size_t i) const {
        using Scalar = typename Output::non_const_value_type;
        if constexpr (Input::rank == 1) {
            output(i) = static_cast<Scalar>(input(i));
        } else {
            const auto entry = i / (width * width);
            const auto row = (i / width) % width;
            const auto column = i % width;
            output(i) = static_cast<Scalar>(input(entry, row, column));
        }
    }
};

/// @brief Coefficient storage in assembly order with a lazily synchronized AmgX representation.
template<class Scalar, class Exec, class Pattern>
class MatrixStorage {
public:
    using scalar_type = Scalar;
    using execution_space = Exec;
    using memory_space = typename Exec::memory_space;
    using values_type = Kokkos::View<Scalar*, memory_space>;
    static constexpr bool block_storage = std::is_same_v<Pattern, BsrPattern<Exec>>;

    static_assert(std::is_same_v<Scalar, float> || std::is_same_v<Scalar, double>);

    explicit MatrixStorage(const Pattern& pattern) : pattern_(pattern),
        values_(mpi::guarded([&] { return values_type("linalg/matrix_values", local_values()); })) {}
    MatrixStorage(const MatrixStorage&) = delete;
    MatrixStorage& operator=(const MatrixStorage&) = delete;
    ~MatrixStorage() { commit(); }

    [[nodiscard]] const Pattern& pattern() const noexcept { return pattern_; }
    [[nodiscard]] const Distribution<Exec>& distribution() const noexcept { return pattern_.distribution(); }
    [[nodiscard]] std::uint64_t revision() const noexcept { return revision_; }

    [[nodiscard]] LocalOrdinal block_size() const noexcept {
        if constexpr (block_storage) return pattern_.block_size();
        else return 1;
    }

    [[nodiscard]] std::size_t local_values() const noexcept {
        if constexpr (block_storage) return pattern_.local_values();
        else return pattern_.local_nonzeros();
    }

    [[nodiscard]] auto edit_values(const Exec& exec = {}) {
        begin_access(exec);
        ++revision_;
        return values_;
    }
    [[nodiscard]] auto overwrite_values(const Exec& exec = {}) { return edit_values(exec); }
    [[nodiscard]] auto read_values(const Exec& exec = {}) const {
        begin_access(exec);
        return typename values_type::const_type(values_);
    }

    [[nodiscard]] auto edit_blocks(const Exec& exec = {}) requires block_storage { return blocks(edit_values(exec)); }
    [[nodiscard]] auto overwrite_blocks(const Exec& exec = {}) requires block_storage { return edit_blocks(exec); }
    [[nodiscard]] auto read_blocks(const Exec& exec = {}) const requires block_storage { return blocks(read_values(exec)); }

    /// @brief Waits for coefficient access on the selected execution instance.
    void commit() const {
        if (pending_) {
            mpi::guarded([&] { pending_exec_.fence("Linalg: matrix accesses committed"); });
            pending_ = false;
        }
    }
    void require_committed() const {
        mpi::require(!pending_, "Linalg: matrix has pending reads or writes; call commit()");
    }
    void mark_modified() { require_committed(); ++revision_; }

    /// @brief Copies coefficients in original CSR order, with dense blocks in row-major order.
    void set_values(std::span<const Scalar> input) {
        require_committed();
        require_input_mapping();
        mpi::require(input.size() == local_values(), "Linalg: wrong matrix coefficient count");
        using Host = Kokkos::View<const Scalar*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        mpi::guarded([&] { Kokkos::deep_copy(values_, Host(input.data(), input.size())); });
        ++revision_;
    }

    template<class Input>
    void set_values_async(Input input, const Exec& exec = {}) {
        static_assert(Input::rank == 1 || (block_storage && Input::rank == 3));
        static_assert(Kokkos::SpaceAccessibility<Exec, typename Input::memory_space>::accessible);
        require_input_mapping();
        const auto width = static_cast<std::size_t>(block_size());
        const auto entries = graph().local_nonzeros();
        if constexpr (Input::rank == 1)
            mpi::require(input.extent(0) == local_values(), "Linalg: wrong matrix coefficient count");
        else
            mpi::require(input.extent(0) == entries && input.extent(1) == width && input.extent(2) == width,
                         "Linalg: wrong BSR block extents");
        const auto values = overwrite_values(exec);
        using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
        Kokkos::parallel_for("linalg/set_values", Policy(exec, 0, local_values()),
            SetMatrixValues<Input, values_type>{input, values, width});
    }

    /// @brief Collectively computes y = alpha*A*x + beta*y, including remote columns.
    void apply(const Vector<Scalar, Exec>& x, Vector<Scalar, Exec>& y,
               Scalar alpha = Scalar{1}, Scalar beta = Scalar{0}) const {
        check_vectors(x, y);
        auto& system = sync();
        if (distribution().local_size() == 0) return;
        if (alpha == Scalar{1} && beta == Scalar{0}) {
            system.multiply(x.data(), y.data());
            return;
        }

        mpi::guarded([&] {
            using Policy = Kokkos::RangePolicy<Exec, Kokkos::IndexType<std::size_t>>;
            if (product_.extent(0) != y.local_size())
                product_ = values_type(Kokkos::view_alloc(Kokkos::WithoutInitializing, "linalg/apply"), y.local_size());
            const auto product = product_;
            auto* const output = y.data();
            system.multiply(x.data(), product.data());
            const Exec exec{};
            Kokkos::parallel_for("linalg/apply_scale", Policy(exec, 0, y.local_size()), KOKKOS_LAMBDA(std::size_t i) {
                output[i] = beta == Scalar{0} ? alpha * product(i) : alpha * product(i) + beta * output[i];
            });
            exec.fence("Linalg: apply complete");
        });
    }

private:
    template<class> friend class ::krona::linalg::Solver;

    void check_vectors(const Vector<Scalar, Exec>& x, const Vector<Scalar, Exec>& y) const {
        require_committed();
        x.require_committed();
        y.require_committed();
        mpi::require(distribution().shares_map(x.distribution()) && distribution().shares_map(y.distribution()),
                     "Linalg: vectors must share the matrix distribution");
        mpi::require(&x != &y, "Linalg: input and output vectors alias");
    }

    const CsrPattern<Exec>& graph() const noexcept {
        if constexpr (block_storage) return pattern_.block_graph();
        else return pattern_;
    }

    void require_input_mapping() const {
        mpi::require(pattern_.has_input_mapping(), "Linalg: original CSR input mapping was disabled");
    }

    template<class Values>
    auto blocks(Values values) const {
        const auto width = static_cast<std::size_t>(block_size());
        using BlockView = Kokkos::View<typename Values::value_type***, Kokkos::LayoutRight, memory_space,
                                      Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
        return BlockView(values.data(), graph().local_nonzeros(), width, width);
    }

    void begin_access(const Exec& exec) const {
        mpi::require(!pending_ || pending_exec_ == exec, "Linalg: commit before switching execution instances");
        pending_exec_ = exec;
        pending_ = true;
    }

    /// The distribution check is collective. A write on one rank invalidates every solver setup.
    System& sync() const {
        require_committed();
        if (!system_) {
            const auto& csr = graph();
            const auto& rows = csr.distribution();
            system_ = mpi::guarded([&] {
                return std::make_unique<System>(rows.communicator(), std::is_same_v<Scalar, float>,
                    static_cast<int>(rows.global_size()), static_cast<int>(rows.local_size()), block_size(),
                    csr.row_offsets(), csr.dense_columns(), csr.partition_offsets(), values_.data());
            });
        } else if (mpi::allreduce<mpi::Reduction::max>(distribution().communicator(),
                       static_cast<int>(uploaded_revision_ != revision_))) {
            system_->replace_coefficients(values_.data());
        } else {
            return *system_;
        }
        uploaded_revision_ = revision_;
        ++generation_;
        return *system_;
    }

    Pattern pattern_;
    values_type values_;
    mutable values_type product_;
    mutable std::unique_ptr<System> system_;
    mutable std::uint64_t generation_ = 0;
    mutable std::uint64_t uploaded_revision_ = 0;
    std::uint64_t revision_ = 0;
    mutable Exec pending_exec_{};
    mutable bool pending_ = false;
};

} // namespace krona::linalg::amgx