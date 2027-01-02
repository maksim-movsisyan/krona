#include <krona/snapshot/reader.hpp>

#include "fixtures.hpp"
#include <harness/runner.hpp>
#include <harness/snapshot.hpp>
#include <krona/mpi/collectives.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace krona::test;
using namespace krona::test::snapshots;
namespace f = krona::fields;
namespace io = krona::io::solver_fields;
namespace mpi = krona::mpi;
namespace snap = krona::snapshot;
using Space = Exec::memory_space;
using io::Location;
using f::FieldLocation;

/// @brief Checks stored and computed fields, both memory layouts, ghost preservation and buffer reuse.
/// @param exec Instance shared by both ends of the transfer.
void roundtrip(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto block = layout(comm);
    const auto boundary = static_cast<std::size_t>(block.boundary_faces.count);
    const auto size = 5 + boundary;
    using Scalar = f::FieldStorage<Real, 1, Exec>;
    Scalar source("pressure", size, FieldLocation::CellExtnd, exec);
    Scalar pressure("pressure", size, FieldLocation::CellExtnd, exec);
    Scalar wall("wall", boundary, FieldLocation::BoundaryFace, exec);
    Scalar local("local", 5, FieldLocation::Cell, exec);
    Scalar owned("owned", 3, FieldLocation::OwnCell, exec);
    f::FieldStorage<Real, 3, Exec> velocity("velocity", size, FieldLocation::CellExtnd, exec);
    f::FieldStorage<Real, 3, Exec, Kokkos::LayoutRight> aos("aos", size, FieldLocation::CellExtnd, exec);
    Kokkos::View<std::int64_t*, Space> ids("ids", 5);
    Kokkos::View<float*[3], Kokkos::LayoutRight, Space> strided("strided", size);
    Kokkos::View<double*, Space> extra("extra", size);
    const auto q = source.view();

    snap::Writer writer(exec, block, comm);
    writer.add(source);
    writer.add_extended("velocity", KOKKOS_LAMBDA(std::size_t i) {
        return Kokkos::Array<Real, 3>{q(i), q(i) + 1, q(i) + 2};
    });
    writer.add_extended("aos", KOKKOS_LAMBDA(std::size_t i) {
        return Kokkos::Array<Real, 3>{q(i) + 3, q(i) + 4, q(i) + 5};
    });
    writer.add_owned<double>("mixed", KOKKOS_LAMBDA(std::size_t i) {
        return Kokkos::Array<double, 2>{q(i) + 6, q(i) + 7};
    });
    writer.add_owned("local", KOKKOS_LAMBDA(std::size_t i) { return q(i); });
    writer.add_owned("owned", KOKKOS_LAMBDA(std::size_t i) { return q(i); });
    writer.add_boundary("wall", KOKKOS_LAMBDA(std::size_t b) { return q(5 + b); });
    writer.add_cells<std::int64_t>("ids", KOKKOS_LAMBDA(std::size_t i) {
        return 9007199254740993LL + static_cast<std::int64_t>(i);
    });
    writer.finalize();

    AllocationCounter counter;
    snap::Reader reader(exec, block, comm, {.max_scratch_bytes = 24});
    reader.add(pressure);
    reader.add(wall);
    reader.add(local);
    reader.add(owned);
    reader.add_extended("velocity", velocity.view());
    reader.add_extended("aos", aos.view());
    reader.add_owned(std::string{"mixed"}, f::pack(Kokkos::subview(strided, Kokkos::ALL(), 1), extra));
    reader.add_cells("ids", ids);
    equal(allocations, std::size_t{0}, "Registration does not allocate input buffers");

    std::string stem;
    if (comm.rank() == 0)
        stem = "reader_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    mpi::broadcast(comm, stem);
    std::size_t first = 0;
    for (std::uint64_t step = 1; step <= 2; ++step) {
        const auto path = std::filesystem::path{stem + "_" + std::to_string(step) + ".h5"};
        const auto base = static_cast<Real>(block.block * 1000 + static_cast<int>(step) * 100);
        Kokkos::parallel_for("test/reader", Kokkos::RangePolicy<Exec>(exec, 0, size),
                             KOKKOS_LAMBDA(std::size_t i) { q(i) = base + static_cast<Real>(10 * i); });
        const io::Step expected{step, static_cast<double>(step) * 0.125, 0.125};
        writer.write(path, expected);
        pressure.fill_async(exec, -1);
        local.fill_async(exec, -1);
        velocity.fill_async(exec, -1);
        aos.fill_async(exec, -1);
        Kokkos::deep_copy(exec, strided, -1.0f);
        Kokkos::deep_copy(exec, extra, -1.0);
        const auto actual = reader.read(path);
        if (step == 1) first = allocations;
        check(first > 0 && allocations == first, "Repeated reads reuse the first set of field buffers");
        equal(actual.step, step, "Step index");
        equal(actual.time, expected.time, "Physical time");
        equal(actual.dt, expected.dt, "Physical step size");

        const auto p = host_snapshot(exec, pressure.view().kokkos_view());
        const auto w = host_snapshot(exec, wall.view().kokkos_view());
        const auto u = host_snapshot(exec, velocity.view().kokkos_view());
        const auto v = host_snapshot(exec, aos.view().kokkos_view());
        const auto l = host_snapshot(exec, local.view().kokkos_view());
        const auto o = host_snapshot(exec, owned.view().kokkos_view());
        const auto s = host_snapshot(exec, strided);
        const auto e = host_snapshot(exec, extra);
        const auto integers = host_snapshot(exec, ids);
        for (std::size_t i = 0; i < size; ++i) {
            const auto x = base + static_cast<Real>(10 * i);
            const bool saved = i < 3 || i >= 5;
            equal(p(i), i < 3 ? x : Real{-1}, "Restart preserves ghosts and boundary samples");
            if (i < 3) equal(o(i), x, "Owned-only storage");
            if (i < 5) {
                equal(l(i), i < 3 ? x : Real{-1}, "Local array preserves ghosts");
                equal(integers(i), 9007199254740993LL + static_cast<std::int64_t>(i), "Exact integer cell IDs");
            } else equal(w(i - 5), x, "Separate boundary array");
            for (int c = 0; c < 3; ++c) {
                const auto value = x + static_cast<Real>(c);
                equal(u(i, c), saved ? value : Real{-1}, "SoA extended values skip ghosts");
                equal(v(i, c), saved ? value + 3 : Real{-1}, "AoS direct transfer skips ghosts");
            }
            equal(s(i, 0), -1.0f, "Unselected component before the destination");
            equal(s(i, 1), i < 3 ? static_cast<float>(x + 6) : -1.0f, "Mixed pack, strided float component");
            equal(s(i, 2), -1.0f, "Unselected component after the destination");
            equal(e(i), i < 3 ? static_cast<double>(x + 7) : -1.0, "Mixed pack, double component");
        }
        mpi::barrier(comm);
        if (comm.rank() == 0) std::filesystem::remove(path);
    }
}

/// @brief Exercises changing groups and precisions. Unused ghost data can be invalid.
/// @param exec Instance shared by initialization and reading.
void fallback(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto block = layout(comm);
    Kokkos::View<double*, Space> dst("dst", 7);
    Kokkos::View<std::uint64_t*, Space> ids("ids", 3);
    Kokkos::deep_copy(exec, dst, -1.0);
    snap::Reader reader(exec, block, comm);
    reader.add_owned("p", dst);
    reader.add_owned("ids", ids);
    std::vector<double> owned{9, 8, 7};
    std::vector<double> cells64{4, 5, 6, 999, 999};
    std::vector<float> cells{1, 2, 3, std::numeric_limits<float>::quiet_NaN(), 999};
    std::vector<std::int32_t> signed_ids{0, 1, 2};
    std::vector<std::uint32_t> unsigned_ids{3, 4, 5};
    std::vector<double> ignored(3, std::numeric_limits<double>::infinity());
    for (int i = 0; i < 4; ++i) {
        const auto path = std::filesystem::path{"snapshot_fallback_" + std::to_string(i) + ".h5"};
        std::vector<io::WriteField> datasets{
            {"p", Location::Cells, 1, std::span{cells}},
            {"ignored", Location::OwnedCells, 1, std::span{ignored}}};
        if (i == 2) datasets.front() = {"p", Location::Cells, 1, std::span{cells64}};
        if (i == 0 || i == 3) {
            datasets.push_back({"p", Location::OwnedCells, 1, std::span{owned}});
            datasets.push_back({"ids", Location::OwnedCells, 1, std::span{signed_ids}});
        } else datasets.push_back({"ids", Location::OwnedCells, 1, std::span{unsigned_ids}});
        io::export_fields_hdf5(path, block, comm, {0, 0, 0}, datasets);
        const auto step = reader.read(path);
        equal(step.dt, 0.0, "Steady restart");
        const auto h = host_snapshot(exec, dst);
        const auto id = host_snapshot(exec, ids);
        for (std::size_t row = 0; row < 3; ++row) {
            const auto expected = i == 1 ? static_cast<double>(cells[row]) : i == 2 ? cells64[row] : owned[row];
            equal(h(row), expected, "Owned group takes priority");
            equal(id(row), static_cast<std::uint64_t>(row + (i == 1 || i == 2 ? 3 : 0)), "Checked integer conversion");
        }
        for (std::size_t row = 3; row < 7; ++row) equal(h(row), -1.0, "Ignored destination tail");
        std::filesystem::remove(path);
    }
}

/// @brief Runs the device unpack loop on every backend with an offset and a partial last chunk.
/// @param exec Execution instance for all copies and kernels.
void chunks(const Exec& exec) {
    Kokkos::View<float*, Kokkos::HostSpace> host("host", 10);
    for (std::size_t i = 0; i < 10; ++i) host(i) = static_cast<float>(i);
    Kokkos::View<float*, Space> scratch("scratch", 4);
    f::FieldStorage<Real, 2, Exec> vector("vector", 8, FieldLocation::Custom, exec);
    vector.fill_async(exec, -1);
    snap::detail::unpack_chunks_async(exec, host, scratch, f::pack(vector.view()), {2, 5});
    const auto result = host_snapshot(exec, vector.view().kokkos_view());
    for (std::size_t i = 0; i < 8; ++i)
        for (std::size_t c = 0; c < 2; ++c)
            equal(result(i, c), i >= 2 && i < 7 ? static_cast<Real>((i - 2) * 2 + c) : Real{-1}, "Chunk boundary");
}

/// @brief Runs one invalid read. CTest checks the diagnostic and removes the input file.
/// @param exec Execution instance of the reader.
/// @param fault Invalid request selected on the command line.
void reject(const Exec& exec, std::string_view fault) {
    const auto comm = mpi::CommView::world();
    auto block = layout(comm);
    const auto path = std::filesystem::path{"reject_" + std::string{fault} + ".h5"};
    std::vector<double> p{1, 2, 3};
    std::vector<std::int32_t> ids{0, -1, 2};
    if (fault == "overflow") p[1] = std::numeric_limits<double>::max();
    if (fault == "nonfinite") p[1] = std::numeric_limits<double>::quiet_NaN();
    const std::array datasets{io::WriteField{"p", Location::OwnedCells, 1, std::span{p}},
                              io::WriteField{"ids", Location::OwnedCells, 1, std::span{ids}}};
    io::export_fields_hdf5(path, block, comm, {}, datasets);
    if (fault == "mesh") block.decomposition_id[0] = 2;
    snap::Reader reader(exec, block, comm);
    Kokkos::View<float*, Space> values("values", 7), other("other", 7);
    Kokkos::View<std::uint32_t*, Space> integers("integers", 3);
    if (fault == "empty") (void)reader.read(path);
    if (fault == "length") reader.add_cells("p", values);
    else if (fault == "boundary") reader.add_extended("p", values);
    else if (fault == "missing") reader.add_owned("missing", values);
    else if (fault == "integer") reader.add_owned("p", integers);
    else if (fault == "floating") reader.add_owned("ids", values);
    else if (fault == "negative") reader.add_owned("ids", integers);
    else if (fault == "width") reader.add_owned("p", f::pack(values, other));
    else {
        reader.add_owned("p", values);
        if (fault == "duplicate") reader.add_owned("p", other);
    }
    (void)reader.read(path);
    if (fault == "late") reader.add_owned("p", other);
}

} // namespace

/// @brief Selects a normal or diagnostic case.
/// @param argc Argument count.
/// @param argv Program and selected case.
/// @return Test result.
int main(int argc, char** argv) {
    const std::array cases{Case{"roundtrip", roundtrip}, Case{"fallback", fallback}, Case{"chunks", chunks},
        Case{"empty", [](const Exec& e) { reject(e, "empty"); }},
        Case{"length", [](const Exec& e) { reject(e, "length"); }},
        Case{"late", [](const Exec& e) { reject(e, "late"); }},
        Case{"missing", [](const Exec& e) { reject(e, "missing"); }},
        Case{"boundary", [](const Exec& e) { reject(e, "boundary"); }},
        Case{"width", [](const Exec& e) { reject(e, "width"); }},
        Case{"integer", [](const Exec& e) { reject(e, "integer"); }},
        Case{"floating", [](const Exec& e) { reject(e, "floating"); }},
        Case{"negative", [](const Exec& e) { reject(e, "negative"); }},
        Case{"overflow", [](const Exec& e) { reject(e, "overflow"); }},
        Case{"nonfinite", [](const Exec& e) { reject(e, "nonfinite"); }},
        Case{"mesh", [](const Exec& e) { reject(e, "mesh"); }},
        Case{"duplicate", [](const Exec& e) { reject(e, "duplicate"); }}};
    return krona::test::run(argc, argv, "snapshot.reader", cases);
}
