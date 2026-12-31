#include <harness/host_runner.hpp>
#include <krona/boundary/scalar/config.hpp>
#include <krona/configuration/file.hpp>

#include <array>
#include <filesystem>
#include <variant>

namespace {
using namespace krona;
using test::host::check;

/// @brief Reads two fields from the same parse tree with the last rank as the file reader.
/// @param comm Participating test ranks.
void shared(mpi::CommView comm) {
    const int master = comm.size() - 1;
    const auto input = configuration::read_document("patches.toml", comm, master);
    const auto temperature = boundary::scalar::parse_config(input.root(), "temperature");
    const auto dye = boundary::scalar::parse_config(input.root(), "dye");
    check(temperature.patches.size() == 2 && dye.patches.size() == 2, "both fields on all ranks");
    check(std::get<double>(temperature.patches[0].condition.parameter) == 300, "uniform temperature");
    check(std::get<std::filesystem::path>(dye.patches[0].condition.parameter) == "inlet.csv", "profile path");
    check(std::get<double>(dye.patches[1].condition.parameter) == 0.25, "normal gradient");
    check(!temperature.unlabelled && dye.unlabelled, "optional field on unlabelled faces");
}

/// @brief Checks that a local field conversion error reaches the MPI failure handler.
/// @param comm Participating test ranks.
void reject_value(mpi::CommView comm) {
    (void)boundary::scalar::read_config("patches.toml", "invalid", comm);
}
} // namespace

/// @brief Runs a collective document test.
/// @param argc,argv Command-line arguments.
/// @return Test runner status.
int main(int argc, char** argv) {
    using krona::test::host::Case;
    const std::array cases{Case{"shared", shared}, Case{"reject_value", reject_value}};
    return krona::test::host::run(argc, argv, "configuration.file", cases);
}
