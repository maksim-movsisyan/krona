#pragma once

#include <krona/config.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/solvers/compressible/options.hpp>
#include <krona/transport/output_options.hpp>
#include <krona/transport/properties/options.hpp>
#include <array>
#include <filesystem>
#include <string_view>

namespace krona::configuration { class Table; }

namespace krona::transport::compressible {

/// @brief Initial primitive state or field snapshot used by the application.
struct InitialOptions {
    ComputeReal pressure = 0;                                               ///< Initial static pressure.
    ComputeReal temperature = 0;                                            ///< Initial absolute temperature.
    std::array<ComputeReal, 3> velocity{};                                  ///< Initial Cartesian velocity.
    std::filesystem::path snapshot;                                         ///< HDF5 restart file, exclusive with uniform fields.
};

/// @brief Host settings selected by [flow] in the solver TOML.
struct Configuration {
    ComputeReal gamma = static_cast<ComputeReal>(1.4);                      ///< Ratio of specific heats.
    ComputeReal gas_constant = static_cast<ComputeReal>(287.05);            ///< Specific gas constant.
    InitialOptions initial;                                                 ///< Uniform state or restart file.
    solvers::compressible::Options solver;                                  ///< Discretization, time integration and solver controls.
    properties::MolecularOptions molecular;                                 ///< Molecular transport correlations.
    int steps = 1;                                                          ///< Number of physical steps to take in this run.
    OutputOptions output;                                                   ///< Snapshot directory, interval and gradients.
};

/// @brief Reads and validates the flow section in a shared document.
/// @details Other sections remain available to independent readers. Local errors throw configuration::Error.
/// @param root Root of a parsed configuration document.
/// @return Owning application settings and typed solver options.
[[nodiscard]] Configuration parse_config(const configuration::Table& root);

/// @brief Parses the [flow] table and validates the settings locally.
/// @param text Whole TOML input containing [flow.initial].
/// @return Validated flow settings.
[[nodiscard]] Configuration parse_config(std::string_view text);

/// @brief Reads on rank zero, broadcasts the text and parses on every rank.
/// @param file TOML file read by rank zero of comm.
/// @param comm Communicator shared by all callers.
/// @return Validated flow settings on each rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, mpi::CommView comm);

} // namespace krona::transport::compressible
