#include <krona/snapshot/schedule.hpp>
#include <harness/runner.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <limits>
#include <string>

namespace {

using namespace krona::test;
namespace mpi = krona::mpi;
namespace snap = krona::snapshot;
namespace fs = std::filesystem;

/// @brief Gives each collective test a separate directory.
/// @param comm Test communicator.
/// @return Path shared by all ranks.
fs::path directory(mpi::CommView comm) {
    std::string name;
    if (comm.rank() == 0)
        name = "output_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    mpi::broadcast(comm, name);
    return name;
}

/// @brief Checks steady, transient and disabled output and both kinds of restart.
/// @param exec Test execution instance.
void schedule(const Exec& /*exec*/) {
    const auto comm = mpi::CommView::world();
    const auto dir = directory(comm);
    const auto off = snap::Schedule::prepare(comm, {}, "flow.h5", 2);
    check(!off.enabled() && off.path({2, 1, 0.5}, true).empty(), "Disabled output");
    constexpr auto last_index = std::numeric_limits<std::uint64_t>::max();
    equal(snap::restart_offset({last_index - 1, 1, 1}, 1), last_index - 1, "Last representable index");
    const auto periodic = snap::Schedule::prepare(comm, dir, "flow.h5", 4);
    check(periodic.enabled() && fs::is_directory(dir), "Shared output directory");
    const auto offset = snap::restart_offset({6, 3, 0.5}, 4);
    equal(offset, std::uint64_t{6}, "Physical restart");
    equal(snap::restart_offset({85, 0, 0}, 4), std::uint64_t{0}, "Steady iteration count");
    check(periodic.path({offset + 1, 3.5, 0.5}, false).empty(), "Skip intermediate step");
    equal(periodic.path({offset + 2, 4, 0.5}, false), dir / "step_8.h5", "Absolute index");
    equal(periodic.path({8, 4, 0.5}, true), dir / "step_8.h5", "Final step on interval");
    equal(periodic.path({10, 5, 0.5}, true), dir / "step_10.h5", "Final step between intervals");
    equal(periodic.path({85, 0, 0}, true), dir / "flow.h5", "Steady output");
    check(periodic.path({84, 0, 0}, false).empty(), "Steady iterations are not time steps");
    const auto last = snap::Schedule::prepare(comm, dir, "scalar.h5");
    check(last.path({8, 4, 0.5}, false).empty(), "Final-only schedule");
    equal(last.path({10, 5, 0.5}, true), dir / "scalar.h5", "Final-only filename");
    mpi::barrier(comm);
    if (comm.rank() == 0) fs::remove(dir);
}

} // namespace

/// @brief Runs the selected schedule case.
/// @param argc Argument count.
/// @param argv Program and selected case.
/// @return Test status.
int main(int argc, char** argv) {
    constexpr std::array cases{
        Case{"paths", schedule},
        Case{"filename", [](const Exec&) {
            (void)snap::Schedule::prepare(mpi::CommView::world(), ".", "nested/flow.h5");
        }},
        Case{"overflow", [](const Exec&) {
            (void)snap::restart_offset({std::numeric_limits<std::uint64_t>::max(), 1, 1}, 1);
        }},
        Case{"mismatch", [](const Exec&) {
            const auto comm = mpi::CommView::world();
            (void)snap::Schedule::prepare(comm, ".", "flow.h5", comm.rank() == 0 ? 2 : 3);
            mpi::barrier(comm);
        }}};
    return krona::test::run(argc, argv, "snapshot.schedule", cases);
}
