#include <krona/linalg/amgx/distribution.hpp>
#include <krona/linalg/detail/local_count.hpp>
#include <krona/mpi/collectives.hpp>

#include <algorithm>
#include <limits>
#include <numeric>

namespace krona::linalg::amgx {
namespace {

struct Entry {
    GlobalOrdinal gid;
    std::int64_t row;
};

/// @brief Groups the supplied IDs by directory rank while retaining their input positions.
std::vector<std::size_t> bucket_ids(mpi::CommView comm, std::span<const GlobalOrdinal> ids,
                                    std::vector<int>& counts) {
    counts.assign(static_cast<std::size_t>(comm.size()), 0);
    const auto bucket = [&](GlobalOrdinal gid) { return static_cast<std::size_t>(gid % comm.size()); };
    detail::local_count(ids.size());
    for (const auto id : ids) {
        mpi::require(id >= 0 && id < std::numeric_limits<GlobalOrdinal>::max(), "Linalg: invalid global ID");
        ++counts[bucket(id)];
    }
    std::vector<int> next(counts.size());
    std::exclusive_scan(counts.begin(), counts.end(), next.begin(), 0);
    std::vector<std::size_t> permutation(ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i)
        permutation[static_cast<std::size_t>(next[bucket(ids[i])]++)] = i;
    return permutation;
}

} // namespace

RowDistribution::RowDistribution(std::span<const GlobalOrdinal> owned_gids, mpi::CommView comm)
        : comm_(comm), owned_gids_(owned_gids.begin(), owned_gids.end()) {
    mpi::require(!comm.is_null(), "Linalg: null communicator");
    const std::size_t rank_count = static_cast<std::size_t>(comm.size());
    const std::size_t rank = static_cast<std::size_t>(comm.rank());
    const auto local = detail::local_count(owned_gids.size());
    std::vector<int> sizes(rank_count);
    mpi::allgather(comm, std::span{&local, 1}, std::span{sizes});
    offsets_.resize(rank_count + 1);
    for (std::size_t i = 0; i < rank_count; ++i)
        offsets_[i + 1] = offsets_[i] + sizes[i];

    const auto first = offsets_[rank];
    bool different = false;
    for (std::size_t i = 0; i < owned_gids.size(); ++i)
        different |= owned_gids[i] != first + static_cast<std::int64_t>(i);
    contiguous_ = mpi::allreduce<mpi::Reduction::max>(comm, static_cast<int>(different)) == 0;
    if (contiguous_) return;

    // Each directory rank stores only its assigned IDs, including IDs owned remotely.
    std::vector<int> counts;
    const auto order = bucket_ids(comm, owned_gids, counts);

    std::vector<Entry> send;
    send.reserve(order.size());
    for (auto i : order) send.push_back({owned_gids[i], first + static_cast<std::int64_t>(i)});

    std::vector<Entry> directory;
    mpi::AlltoallvWorkspace workspace;
    const mpi::RecordDatatype<Entry> type;
    mpi::alltoallv_packed(comm, std::span<const int>{counts}, std::span{send}, directory, workspace, type);

    std::sort(directory.begin(), directory.end(), [](Entry left, Entry right) { return left.gid < right.gid; });
    directory_gids_.reserve(directory.size());
    directory_rows_.reserve(directory.size());
    for (const auto& entry : directory) {
        mpi::require(directory_gids_.empty() || directory_gids_.back() != entry.gid,
                     "Linalg: owned GIDs overlap between ranks or within a rank");
        directory_gids_.push_back(entry.gid);
        directory_rows_.push_back(entry.row);
    }
}

std::vector<std::int64_t> RowDistribution::partition_offsets() const {
    std::vector<std::int64_t> active;
    active.reserve(offsets_.size());
    active.push_back(offsets_.front());
    // Native communication omits ranks with no rows.
    for (auto offset : offsets_)
        if (offset != active.back()) active.push_back(offset);
    return active;
}

std::vector<std::int64_t> RowDistribution::resolve(std::span<const GlobalOrdinal> columns) const {
    std::vector<std::int64_t> result(columns.size());
    if (contiguous_) {
        for (std::size_t i = 0; i < columns.size(); ++i) {
            mpi::require(columns[i] >= 0 && columns[i] < global_size(), "Linalg: column has no owner");
            result[i] = static_cast<std::int64_t>(columns[i]);
        }
        return result;
    }

    // Send one request per distinct ID, then return dense row numbers in the same packed order.
    std::vector<GlobalOrdinal> unique(columns.begin(), columns.end());
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    
    std::vector<int> counts;
    const auto order = bucket_ids(comm_, unique, counts);
    std::vector<GlobalOrdinal> send;
    send.reserve(order.size());
    for (auto i : order) send.push_back(unique[i]);

    mpi::AlltoallvWorkspace workspace;
    std::vector<GlobalOrdinal> requests;
    mpi::alltoallv_packed(comm_, std::span<const int>{counts}, std::span{send}, requests, workspace);
    std::vector<std::int64_t> responses;
    responses.reserve(requests.size());
    for (const auto gid : requests) {
        const auto it = std::lower_bound(directory_gids_.begin(), directory_gids_.end(), gid);
        mpi::require(it != directory_gids_.end() && *it == gid, "Linalg: column has no owner");
        responses.push_back(directory_rows_[static_cast<std::size_t>(it - directory_gids_.begin())]);
    }

    std::vector<std::int64_t> packed(order.size()), resolved(order.size());
    mpi::alltoallv(comm_, std::span{responses}, std::span<const int>{workspace.recv_counts},
        std::span<const int>{workspace.recv_displacements}, std::span{packed},
        std::span<const int>{workspace.send_counts}, std::span<const int>{workspace.send_displacements});
    for (std::size_t i = 0; i < order.size(); ++i) resolved[order[i]] = packed[i];
    for (std::size_t i = 0; i < columns.size(); ++i) {
        const auto it = std::lower_bound(unique.begin(), unique.end(), columns[i]);
        result[i] = resolved[static_cast<std::size_t>(it - unique.begin())];
    }
    return result;
}

} // namespace krona::linalg::amgx
