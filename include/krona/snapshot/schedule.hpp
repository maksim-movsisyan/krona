#pragma once

#include <krona/io/solver_fields/hdf5.hpp>
#include <krona/mpi/collectives.hpp>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>

namespace krona::snapshot {

/// @brief Checks the range of a transient continuation before the first time step.
/// @param initial Metadata returned by the reader, or a default step for a fresh start.
/// @param steps Number of additional physical steps.
/// @return Last accepted physical index. A steady iteration count contributes zero.
[[nodiscard]] inline std::uint64_t restart_offset(io::solver_fields::Step initial, std::uint64_t steps) {
    const auto offset = initial.dt > 0 ? initial.step : std::uint64_t{0};
    mpi::require(steps <= std::numeric_limits<std::uint64_t>::max() - offset,
                 "Snapshot: physical step index overflow");
    return offset;
}

/// @brief Selects files for accepted states without owning any fields or a writer.
class Schedule {
public:
    /// @brief Collectively checks the output policy and creates the shared directory once.
    /// @param comm Mesh communicator. All ranks participate even when output is disabled.
    /// @param directory Empty disables output.
    /// @param final_name Filename for steady and final-only output, for example flow.h5.
    /// @param every Interval in absolute physical steps. Zero selects final-only output.
    /// @return A schedule that needs no further communication to select a path.
    [[nodiscard]] static Schedule prepare(mpi::CommView comm, std::filesystem::path directory,
                                          std::filesystem::path final_name, std::uint64_t every = 0) {
        return mpi::guarded([&] {
            auto root_directory = directory.string();
            auto root_name = final_name.string();
            auto root_every = every;
            mpi::broadcast(comm, root_directory);
            mpi::broadcast(comm, root_name);
            mpi::broadcast(comm, root_every);
            mpi::require(root_directory == directory.string() && root_name == final_name.string() &&
                         root_every == every, "Snapshot: schedule differs across ranks");
            if (!directory.empty()) {
                mpi::require(final_name.has_filename() && !final_name.has_parent_path() &&
                             final_name != "." && final_name != "..", "Snapshot: expected a final filename");
                if (comm.rank() == 0) std::filesystem::create_directories(directory);
                mpi::barrier(comm);
            }
            return Schedule(std::move(directory), std::move(final_name), every);
        });
    }

    /// @brief Indicates whether the caller needs to register fields and finalize a writer.
    /// @return True when a destination directory was supplied.
    [[nodiscard]] bool enabled() const noexcept { return !directory_.empty(); }

    /// @brief Selects at most one file for a step, including a final step between intervals.
    /// @param step Metadata to pass to Writer::write, with an absolute index for transient runs.
    /// @param final True for the last accepted state of this run.
    /// @return Empty path when no output is due. A steady solve uses the final filename.
    [[nodiscard]] std::filesystem::path path(io::solver_fields::Step step, bool final) const {
        if (!enabled()) return {};
        if (step.dt == 0 || every_ == 0) {
            if (!final) return {};
            return directory_ / final_name_;
        }
        if (!final && step.step % every_ != 0) return {};
        return directory_ / ("step_" + std::to_string(step.step) + ".h5");
    }

private:
    std::filesystem::path directory_;  ///< Shared directory, empty when disabled.
    std::filesystem::path final_name_; ///< Filename for runs without numbered snapshots.
    std::uint64_t every_;              ///< Interval between numbered snapshots.

    /// @brief Stores the policy after collective setup.
    /// @param directory,final_name Verified directory and file name.
    /// @param every Interval in accepted physical steps.
    Schedule(std::filesystem::path directory, std::filesystem::path final_name, std::uint64_t every)
        : directory_(std::move(directory)), final_name_(std::move(final_name)), every_(every) {}
};

} // namespace krona::snapshot
