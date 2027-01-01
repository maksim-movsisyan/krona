#pragma once

#include <krona/configuration/document.hpp>
#include <krona/mpi/communicator.hpp>
#include <krona/solvers/compressible/options.hpp>
#include <krona/transport/output_options.hpp>
#include <krona/transport/properties/options.hpp>
#include <array>
#include <filesystem>
#include <string_view>

namespace krona::transport::compressible {

/// @brief Initial primitive state or field snapshot used by the application.
struct InitialOptions {
    double pressure = 0;               ///< Uniform initial pressure.
    double temperature = 0;            ///< Uniform initial temperature.
    std::array<double, 3> velocity{};  ///< Uniform Cartesian velocity.
    std::filesystem::path snapshot;    ///< Snapshot path for a restart.
};

/// @brief Host settings selected by [flow] in the solver TOML.
struct Configuration {
    double gamma = 1.4;                                                    ///< Ratio of specific heats.
    double gas_constant = 287.05;                                          ///< Specific gas constant.
    InitialOptions initial;                                                ///< Initial gas state or restart path.
    solvers::compressible::Options solver;                                 ///< Discretization, time integration and solver controls.
    properties::MolecularOptions molecular;                                ///< Molecular transport correlations.
    int steps = 1;                                                         ///< Number of physical steps to take in this run.
    OutputOptions output;                                                  ///< Snapshot directory and interval.
};

/// @brief Reads the flow settings from an existing document.
/// @param input Parsed solver input.
/// @return Validated settings for this solver.
[[nodiscard]] Configuration decode_config(const configuration::Document& input);

/// @brief Parses the [flow] table and validates the settings locally.
/// @param text Whole TOML input containing [flow.initial].
/// @return Validated flow settings.
[[nodiscard]] Configuration parse_config(std::string_view text);

/// @brief Reads on rank zero, broadcasts the text and parses on every rank.
/// @param file TOML file read by rank zero of comm.
/// @param comm Communicator shared by all callers.
/// @return Validated flow settings on every rank.
[[nodiscard]] Configuration read_config(const std::filesystem::path& file, mpi::CommView comm);

} // namespace krona::transport::compressible
