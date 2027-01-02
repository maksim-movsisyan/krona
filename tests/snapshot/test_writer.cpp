#include <harness/runner.hpp>
#include <krona/mpi/collectives.hpp>
#include <krona/snapshot/writer.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace krona::test;
namespace f = krona::fields;
namespace io = krona::io::solver_fields;
namespace mpi = krona::mpi;
namespace snapshot = krona::snapshot;
using Block = krona::io::solver_mesh::BlockLayout;
using Space = Exec::memory_space;
using io::Location;

/// @brief Reverses block order and gives only block zero a boundary.
/// @param comm Test communicator.
/// @return Layout with three owned cells and two ghosts per rank.
Block layout(mpi::CommView comm) {
    Block block;
    block.decomposition_id[0] = 1;
    block.blocks = comm.size();
    block.rank = comm.rank();
    block.block = block.blocks - 1 - block.rank;
    const auto b = static_cast<std::uint64_t>(block.block);
    const auto n = static_cast<std::uint64_t>(block.blocks);
    block.owned_cells = {3 * b, 3, 3 * n};
    block.cells = {5 * b, 5, 5 * n};
    block.boundary_faces = {b ? 2u : 0u, b ? 0u : 2u, 2};
    return block;
}

std::size_t allocations = 0;

/// @brief Counts named staging allocations on the host and device.
void count_buffers(Kokkos::Tools::SpaceHandle, const char* name, const void*, std::uint64_t) {
    if (name && std::string_view{name}.starts_with("snapshot/")) ++allocations;
}

/// @brief Installs the counter only while this test owns the execution instance.
struct AllocationCounter {
    Kokkos::Tools::allocateDataFunction previous = Kokkos::Tools::Experimental::get_callbacks().allocate_data; ///< Saved hook.

    /// @brief Starts counting writer allocations.
    AllocationCounter() {
        allocations = 0;
        Kokkos::Tools::Experimental::set_allocate_data_callback(count_buffers);
    }

    /// @brief Restores the profiling hook.
    ~AllocationCounter() { Kokkos::Tools::Experimental::set_allocate_data_callback(previous); }
};

/// @brief Reads a saved step through the independent host API and checks every row and component.
/// @param path Saved file.
/// @param block Local test layout.
/// @param comm Mesh communicator.
/// @param expected Metadata from the corresponding write.
void verify(const std::filesystem::path& path, const Block& block, mpi::CommView comm, io::Step expected) {
    const auto n = static_cast<std::size_t>(block.boundary_faces.count);
    const auto info = io::inspect_fields_hdf5(path, block, comm);
    equal(info.fields.size(), std::size_t{13}, "Dataset count including empty boundary slices");
    std::vector<Real> u(9), ub(3 * n), aos(9), aos_b(3 * n), scalar(3), scalar_b(n), prefix(3), wall(n);
    std::vector<float> mixed(6), mixed_b(2 * n);
    std::vector<std::int64_t> ids(5), owned_ids(3);
    std::vector<Real> separate(n);
    const std::array fields{
        io::ReadField{"u", Location::OwnedCells, 3, std::span{u}},
        io::ReadField{"u", Location::BoundaryFaces, 3, std::span{ub}},
        io::ReadField{"aos", Location::OwnedCells, 3, std::span{aos}},
        io::ReadField{"aos", Location::BoundaryFaces, 3, std::span{aos_b}},
        io::ReadField{"p", Location::OwnedCells, 1, std::span{scalar}},
        io::ReadField{"p", Location::BoundaryFaces, 1, std::span{scalar_b}},
        io::ReadField{"prefix", Location::OwnedCells, 1, std::span{prefix}},
        io::ReadField{"wall", Location::BoundaryFaces, 1, std::span{wall}},
        io::ReadField{"mixed", Location::OwnedCells, 2, std::span{mixed}},
        io::ReadField{"mixed", Location::BoundaryFaces, 2, std::span{mixed_b}},
        io::ReadField{"separate", Location::OwnedCells, 1, std::span{owned_ids}},
        io::ReadField{"separate", Location::BoundaryFaces, 1, std::span{separate}},
        io::ReadField{"ids", Location::Cells, 1, std::span{ids}}};
    const auto saved = io::import_fields_hdf5(path, block, comm, fields);
    equal(saved.step, expected.step, "Saved index");
    equal(saved.time, expected.time, "Saved time");
    equal(saved.dt, expected.dt, "Saved increment");
    const auto base = 1000 * static_cast<int>(expected.step) + 100 * block.block;
    for (std::size_t i = 0; i < prefix.size(); ++i)
        equal(prefix[i], static_cast<Real>(base + static_cast<int>(i)), "Cell field omits ghosts");
    for (std::size_t i = 0; i < ids.size(); ++i) {
        equal(ids[i], 9007199254740993LL + base + static_cast<int>(i), "Exact integers, including ghosts");
    }
    for (std::size_t i = 0; i < owned_ids.size(); ++i)
        equal(owned_ids[i], ids[i], "Borrowed owned prefix keeps integer precision");
    for (std::size_t i = 0; i < 3 + n; ++i) {
        const bool boundary = i >= 3;
        const auto row = boundary ? i - 3 : i;
        const auto value = base + 10 * static_cast<int>(boundary ? 5 + row : row);
        equal((boundary ? scalar_b : scalar)[row], static_cast<Real>(value), "Scalar source row");
        if (boundary) {
            equal(wall[row], static_cast<Real>(value + 9), "Boundary field starts at zero");
            equal(separate[row], wall[row], "Explicit boundary-only registration");
        }
        for (std::size_t c = 0; c < 3; ++c) {
            const auto x = value + static_cast<int>(c);
            equal((boundary ? ub : u)[3 * row + c], static_cast<Real>(x), "SoA component order");
            equal((boundary ? aos_b : aos)[3 * row + c], static_cast<Real>(x + 4), "AoS component order");
        }
        const auto& pair = boundary ? mixed_b : mixed;
        equal(pair[2 * row], static_cast<float>(value + 6), "Strided component");
        equal(pair[2 * row + 1], static_cast<float>(value + 7), "Converted component");
    }
}

/// @brief Writes two distinct solutions through one finalized writer and counts staging allocations.
/// @param exec Instance shared by field updates and output.
void roundtrip(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    const auto block = layout(comm);
    const auto n = static_cast<std::size_t>(block.boundary_faces.count);
    const auto size = 5 + n;
    using enum f::FieldLocation;
    f::FieldStorage<Real, 3, Exec> u("u", size, CellExtnd, exec);
    f::FieldStorage<Real, 3, Exec, Kokkos::LayoutRight> aos("aos", size, CellExtnd, exec);
    f::FieldStorage<Real, 1, Exec> p("p", size, CellExtnd, exec), prefix("prefix", 5, Cell, exec);
    f::FieldStorage<Real, 1, Exec> wall("wall", n, BoundaryFace, exec);
    Kokkos::View<std::int64_t*, Space> ids("ids", 5);
    Kokkos::View<std::int32_t*, Space> extra("extra", size);
    const auto velocity = u.view();
    const auto interleaved = aos.view();
    const auto pressure = p.view();
    const auto cells = prefix.view();
    const auto boundary = wall.view();
    AllocationCounter counter;
    // Enough device workspace for just one three-component row.
    snapshot::Writer writer(exec, block, comm, {.max_scratch_bytes = 3 * sizeof(Real)});
    writer.add(std::as_const(u));
    writer.add(aos);
    writer.add(p);
    writer.add(prefix);
    writer.add(wall);
    writer.add_cells<std::int64_t>(std::string{"ids"}, ids);
    writer.add_owned<std::int64_t>("separate", Kokkos::subview(ids, std::pair{0, 3}));
    writer.add_boundary("separate", boundary);
    writer.add_extended<float>("mixed", f::pack(interleaved.component(2), extra));
    equal(allocations, std::size_t{0}, "Registration defers buffer allocation");
    writer.finalize();
    const auto initial = allocations;
    check(initial > 0, "Packing allocated persistent buffers");
    std::string stem;
    if (comm.rank() == 0)
        stem = "snapshot_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    mpi::broadcast(comm, stem);
    for (int step = 1; step <= 2; ++step) {
        const auto base = 1000 * step + 100 * block.block;
        Kokkos::parallel_for("test/update", Kokkos::RangePolicy<Exec>(exec, 0, size), KOKKOS_LAMBDA(int i) {
            const auto value = base + 10 * i;
            pressure(i) = static_cast<Real>(value);
            for (int c = 0; c < 3; ++c) {
                velocity(i, c) = static_cast<Real>(value + c);
                interleaved(i, c) = static_cast<Real>(value + c + 4);
            }
            extra(i) = value + 7;
            if (i < 5) {
                cells(i) = static_cast<Real>(base + i);
                ids(i) = 9007199254740993LL + base + i;
            } else boundary(i - 5) = static_cast<Real>(value + 9);
        });
        const auto path = std::filesystem::path{stem + "_" + std::to_string(step) + ".h5"};
        const io::Step metadata{static_cast<std::uint64_t>(step), step * 0.25, 0.25};
        writer.write(path, metadata);
        equal(allocations, initial, "No new staging allocations during write");
        verify(path, block, comm, metadata);
        mpi::barrier(comm);
        if (comm.rank() == 0) std::filesystem::remove(path);
    }
}

/// @brief Exercises the device packing loop even on a host-only build, including a partial last chunk.
/// @param exec Instance for the packing kernel and copies.
void chunks(const Exec& exec) {
    Kokkos::View<Real*, Space> source("source", 8), scratch("scratch", 4);
    Kokkos::View<Real*, Kokkos::HostSpace> host("host", 10);
    Kokkos::parallel_for("test/chunks", Kokkos::RangePolicy<Exec>(exec, 0, 8),
                         KOKKOS_LAMBDA(int i) { source(i) = static_cast<Real>(i); });
    snapshot::detail::copy_chunks_async(exec, f::pack(source, source), {2, 5}, host, scratch);
    exec.fence();
    for (std::size_t i = 0; i < 10; ++i)
        equal(host(i), static_cast<Real>(2 + i / 2), "Whole rows from a nonzero offset through shared scratch");
}

enum class Error { EarlyWrite, LateAdd, Twice, Empty, Duplicate, Length, Unsupported, Schema };

/// @brief Exercises one contract violation per process. CTest checks the diagnostic.
/// @tparam error Invalid operation under test.
/// @param exec Instance used by the test writer.
template<Error error>
void reject(const Exec& exec) {
    const auto comm = mpi::CommView::world();
    snapshot::Writer writer(exec, layout(comm), comm);
    f::FieldStorage<Real, 1, Exec> p("p", 3, f::FieldLocation::OwnCell, exec);
    if constexpr (error == Error::EarlyWrite) writer.write("early.h5", {});
    if constexpr (error == Error::Empty) writer.finalize();
    if constexpr (error == Error::Unsupported) {
        f::FieldStorage<Real, 1, Exec> nodes("nodes", 3, f::FieldLocation::Node, exec);
        writer.add(nodes);
    }
    if constexpr (error == Error::Length) writer.add_extended("p", p.view());
    if constexpr (error == Error::Duplicate) writer.add_owned("p", p.view());
    if constexpr (error == Error::Schema) writer.add_owned(comm.rank() ? "q" : "p", p.view());
    else writer.add(p);
    writer.finalize();
    if constexpr (error == Error::Twice) writer.finalize();
    if constexpr (error == Error::LateAdd) writer.add(p);
}

} // namespace

/// @brief Runs a writer test by name.
/// @param argc Argument count.
/// @param argv Program and selected case.
/// @return Test result.
int main(int argc, char** argv) {
    constexpr std::array cases{Case{"chunks", chunks}, Case{"roundtrip", roundtrip}, Case{"early_write", reject<Error::EarlyWrite>},
        Case{"late_add", reject<Error::LateAdd>}, Case{"twice", reject<Error::Twice>},
        Case{"empty", reject<Error::Empty>}, Case{"duplicate", reject<Error::Duplicate>},
        Case{"length", reject<Error::Length>}, Case{"unsupported", reject<Error::Unsupported>},
        Case{"schema", reject<Error::Schema>}};
    return krona::test::run(argc, argv, "snapshot.writer", cases);
}
