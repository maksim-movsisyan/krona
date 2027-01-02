#include <harness/runner.hpp>
#include <krona/mpi/collectives.hpp>
#include "fixtures.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <vector>

namespace {

using namespace krona::test;
using namespace krona::test::snapshots;
namespace io = krona::io::solver_fields;
namespace mpi = krona::mpi;
namespace math = krona::math;
namespace snapshot = krona::snapshot;
using Space = Exec::memory_space;
using io::Location;

/// @brief Computes three related results and counts evaluations by original source index.
struct Quantities {
    Kokkos::View<Real*, Space> source;      ///< Values changed between writes.
    Kokkos::View<unsigned*, Space> calls;   ///< One counter per extended input row.

    /// @brief Sets the outputs out of order so result ordering is checked independently.
    /// @tparam Output Three datasets with widths 3, 1 and 2.
    /// @param i Index in the extended field.
    /// @param out Result destination.
    template<class Output>
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t i, Output out) const {
        Kokkos::atomic_add(&calls(i), 1u);
        const auto x = source(i) + static_cast<Real>(i);
        out.template set<1>(x);
        out.template set<2>(Kokkos::Array<Real, 2>{x + 4, x + 5});
        out.template set<0>(math::Vector3<Real>{x + 1, x + 2, x + 3});
    }
};

/// @brief Verifies extended, boundary-only, owned and all-cell indexing through the host reader.
/// @param path Completed file.
/// @param block Local test layout.
/// @param comm Mesh communicator.
/// @param base Input value for this rank and step.
void verify(const std::filesystem::path& path, const Block& block, mpi::CommView comm, Real base) {
    const auto n = static_cast<std::size_t>(block.boundary_faces.count);
    std::vector<Real> v(9), vb(3 * n), a(3), ab(n), p(6), pb(2 * n), face(n), square(3), square_b(n);
    std::vector<Real> raw(3), matrix(27), tensor(18), small(6);
    std::vector<std::int64_t> ids(5);
    const std::array fields{
        io::ReadField{"raw", Location::OwnedCells, 1, std::span{raw}},
        io::ReadField{"v", Location::OwnedCells, 3, std::span{v}},
        io::ReadField{"v", Location::BoundaryFaces, 3, std::span{vb}},
        io::ReadField{"a", Location::OwnedCells, 1, std::span{a}},
        io::ReadField{"a", Location::BoundaryFaces, 1, std::span{ab}},
        io::ReadField{"pair", Location::OwnedCells, 2, std::span{p}},
        io::ReadField{"pair", Location::BoundaryFaces, 2, std::span{pb}},
        io::ReadField{"face", Location::BoundaryFaces, 1, std::span{face}},
        io::ReadField{"square", Location::OwnedCells, 1, std::span{square}},
        io::ReadField{"square", Location::BoundaryFaces, 1, std::span{square_b}},
        io::ReadField{"matrix", Location::OwnedCells, 9, std::span{matrix}},
        io::ReadField{"tensor", Location::OwnedCells, 6, std::span{tensor}},
        io::ReadField{"small", Location::OwnedCells, 2, std::span{small}},
        io::ReadField{"ids", Location::Cells, 1, std::span{ids}}};
    (void)io::import_fields_hdf5(path, block, comm, fields);
    for (std::size_t i = 0; i < 3 + n; ++i) {
        const auto b = i >= 3;
        const auto row = b ? i - 3 : i;
        const auto x = base + static_cast<Real>(b ? 5 + row : row);
        equal((b ? ab : a)[row], x, "Extended source skips ghosts");
        equal((b ? square_b : square)[row], x * x, "Single result uses current inputs");
        for (std::size_t c = 0; c < 3; ++c)
            equal((b ? vb : v)[3 * row + c], x + static_cast<Real>(1 + c), "Cartesian vector order");
        for (std::size_t c = 0; c < 2; ++c)
            equal((b ? pb : p)[2 * row + c], x + static_cast<Real>(4 + c), "Fixed array order");
    }
    for (std::size_t i = 0; i < n; ++i)
        equal(face[i], static_cast<Real>(i), "Boundary index starts at zero");
    for (std::size_t i = 0; i < 3; ++i) {
        equal(raw[i], base, "Stored and computed outputs coexist");
        for (std::size_t j = 0; j < 9; ++j)
            equal(matrix[9 * i + j], static_cast<Real>(10 * i + j), "Matrix row order");
        for (std::size_t j = 0; j < 6; ++j)
            equal(tensor[6 * i + j], static_cast<Real>(j + 1), "Symmetric tensor order");
        equal(small[2 * i], Real{7}, "Static matrix first column");
        equal(small[2 * i + 1], Real{8}, "Static matrix second column");
    }
    for (std::size_t i = 0; i < ids.size(); ++i)
        equal(ids[i], 9007199254740993LL + static_cast<std::int64_t>(i), "Exact 64-bit computed ID");
}

/// @brief Checks deferred evaluation, buffer reuse and two collective saves.
/// @param exec Execution instance shared by the input and writer.
void roundtrip(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto block = layout(comm);
    const auto n = 5 + block.boundary_faces.count;
    Kokkos::View<Real*, Space> source("source", n);
    Kokkos::View<unsigned*, Space> calls("calls", n);
    AllocationCounter counter;
    snapshot::Writer writer(exec, block, comm, {.max_scratch_bytes = 9 * sizeof(Real)});
    writer.add_owned("raw", Kokkos::subview(source, std::pair{0, 3}));
    writer.add_extended(snapshot::outputs(snapshot::field<3>("v"), snapshot::field("a"),
                                          snapshot::field<2>("pair")), Quantities{source, calls});
    writer.add_extended("square", KOKKOS_LAMBDA(std::size_t i) {
        const auto x = source(i) + static_cast<Real>(i);
        return x * x;
    });
    writer.add_boundary("face", KOKKOS_LAMBDA(std::size_t b) { return static_cast<Real>(b); });
    writer.add_owned("matrix", KOKKOS_LAMBDA(std::size_t i) {
        math::Matrix3<Real> m;
        for (std::size_t j = 0; j < 9; ++j) m(j / 3, j % 3) = static_cast<Real>(10 * i + j);
        return m;
    });
    writer.add_owned("tensor", KOKKOS_LAMBDA(std::size_t) {
        return math::SymmetricTensor3<Real>{1, 2, 3, 4, 5, 6};
    });
    writer.add_owned("small", KOKKOS_LAMBDA(std::size_t) {
        return math::StaticMatrix<Real, 1, 2>{{7, 8}};
    });
    writer.add_cells<std::int64_t>("ids", KOKKOS_LAMBDA(std::size_t i) {
        return 9007199254740993LL + static_cast<std::int64_t>(i);
    });
    equal(allocations, std::size_t{0}, "No output allocation during registration");
    writer.finalize();
    const auto initial = allocations;
    check(initial > 0, "Host buffers allocated in finalize");
    std::string stem;
    if (comm.rank() == 0)
        stem = "computed_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    mpi::broadcast(comm, stem);
    for (unsigned step = 1; step <= 2; ++step) {
        const auto base = static_cast<Real>(100 * block.block + static_cast<int>(step) * 10);
        Kokkos::deep_copy(exec, source, base);
        const auto path = std::filesystem::path{stem + std::to_string(step) + ".h5"};
        writer.write(path, {step, 0, 0});
        equal(allocations, initial, "No new field or status buffers");
        const auto counts = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, calls);
        for (std::size_t i = 0; i < n; ++i)
            equal(counts(i), i == 3 || i == 4 ? 0u : step, "One evaluation per saved row per step");
        verify(path, block, comm, base);
        mpi::barrier(comm);
        if (comm.rank() == 0) std::filesystem::remove(path);
    }
}

/// @brief Exercises the same grouped chunk loop on CPU and GPU with a short final chunk.
/// @param exec Execution instance for the kernels and transfers.
void chunks(const Exec& exec) {
    using namespace snapshot::detail;
    Kokkos::View<Real*, Space> source("source", 7), scratch("scratch", 12);
    Kokkos::View<unsigned*, Space> calls("calls", 7);
    Kokkos::View<Real*, Kokkos::HostSpace> host("host", 30);
    krona::diagnostics::Status<Exec, Errors> status(exec);
    status.begin_async();
    Computed<3, 1, 2>::chunks(exec, Quantities{source, calls}, {2, 5}, host, scratch, status.device_flags(exec), 0);
    const auto report = status.check();
    equal(report.get<Errors>(Error::Missing), std::size_t{0}, "All components written");
    for (std::size_t i = 0; i < 5; ++i) {
        for (std::size_t c = 0; c < 3; ++c)
            equal(host(3 * i + c), static_cast<Real>(i + 3 + c), "Vector through shared workspace");
        equal(host(15 + i), static_cast<Real>(i + 2), "Scalar through shared workspace");
        for (std::size_t c = 0; c < 2; ++c)
            equal(host(20 + 2 * i + c), static_cast<Real>(i + 6 + c), "Array through shared workspace");
    }
}

enum class Fault { Invalid, Missing, Duplicate, Overflow, Nan, Integer, Collision };

/// @brief Supplies an erroneous result on just one rank.
struct Broken {
    Fault fault; ///< Deliberate failure to trigger.

    /// @brief Omits, duplicates or rejects one result.
    /// @tparam Out Two scalar outputs.
    /// @param out Destination for the boundary row.
    template<class Out>
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t, Out out) const {
        out.template set<0>(1);
        if (fault == Fault::Invalid) return out.template fail<1>();
        if (fault == Fault::Duplicate) out.template set<0>(1);
        if (fault != Fault::Missing) out.template set<1>(2);
    }
};

/// @brief Requires a diagnostic before HDF5 opens the destination.
/// @tparam fault Contract violation under test.
/// @param exec Execution instance of the writer.
template<Fault fault>
void reject(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    snapshot::Writer<Exec> writer(exec, layout(comm), comm);
    if constexpr (fault == Fault::Overflow)
        writer.add_owned<float>("overflow", KOKKOS_LAMBDA(std::size_t) { return Kokkos::finite_max_v<double>; });
    else if constexpr (fault == Fault::Nan)
        writer.add_owned("nan", KOKKOS_LAMBDA(std::size_t) { return Kokkos::quiet_NaN_v<Real>; });
    else if constexpr (fault == Fault::Integer)
        writer.add_owned<std::uint32_t>("integer", KOKKOS_LAMBDA(std::size_t) { return -1; });
    else {
        auto group = snapshot::outputs(snapshot::field("first"), snapshot::field("second"));
        writer.add_boundary(group, Broken{fault});
        if constexpr (fault == Fault::Collision)
            writer.add_boundary("first", KOKKOS_LAMBDA(std::size_t) { return 0; });
    }
    writer.finalize();
    writer.write("rejected_computed.h5", {});
}

} // namespace

/// @brief Runs one selected dynamic or contract case.
/// @param argc Argument count.
/// @param argv Program and selected case.
/// @return Test status.
int main(int argc, char** argv) {
    constexpr std::array cases{
        Case{"roundtrip", roundtrip}, Case{"chunks", chunks}, Case{"invalid", reject<Fault::Invalid>},
        Case{"missing", reject<Fault::Missing>}, Case{"duplicate", reject<Fault::Duplicate>},
        Case{"overflow", reject<Fault::Overflow>}, Case{"nan", reject<Fault::Nan>},
        Case{"integer", reject<Fault::Integer>}, Case{"collision", reject<Fault::Collision>}};
    return krona::test::run(argc, argv, "snapshot.computed", cases);
}
