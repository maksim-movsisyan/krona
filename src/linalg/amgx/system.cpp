#include <krona/linalg/amgx/detail/system.hpp>
#include <krona/linalg/detail/name.hpp>

#include "error.hpp"
#include "resources.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <string_view>
#include <vector>

namespace krona::linalg::amgx {
    
namespace {

void wait_for_device() {
    const auto result = cudaDeviceSynchronize();
    if (result != cudaSuccess) mpi::fatal(cudaGetErrorString(result));
}

std::string absolute_tolerance(double tolerance) {
    const auto next = std::nextafter(tolerance, std::numeric_limits<double>::infinity());
    const auto bound = std::isfinite(next) ? next : tolerance;
    char buffer[64];
    const auto [end, error] = std::to_chars(buffer, buffer + sizeof(buffer), bound);
    mpi::require(error == std::errc{}, "AmgX: cannot format the solve tolerance");
    return "config_version=2,main:tolerance=" + std::string(buffer, end);
}

std::string aggregation_parameters(std::string_view scope) {
    const std::string prefix = "," + std::string(scope) + ":";
    return prefix + "algorithm=AGGREGATION" + prefix + "selector=SIZE_2" + prefix + "cycle=V" +
        prefix + "presweeps=1" + prefix + "postsweeps=1" +
        prefix + "smoother(smooth)=BLOCK_JACOBI,smooth:relaxation_factor=0.8" + prefix + "coarse_solver=NOSOLVER";
}

} // namespace

struct System::State {
    State(mpi::CommView parent, bool single_precision, int local_rows, int block_width, int entries)
        : resources(acquire_resources(parent, local_rows > 0)),
          mode(single_precision ? AMGX_mode_dFFI : AMGX_mode_dDDI),
          rows(local_rows), width(block_width), nonzeros(entries) {}

    ~State() {
        if (product) check(AMGX_vector_destroy(product), "destroy product");
        if (rhs) check(AMGX_vector_destroy(rhs), "destroy RHS");
        if (solution) check(AMGX_vector_destroy(solution), "destroy solution");
        if (matrix) check(AMGX_matrix_destroy(matrix), "destroy matrix");
    }

    void make_vector(AMGX_vector_handle& vector) const {
        check(AMGX_vector_create(&vector, resources->native, mode), "create vector");
        if (resources->comm.size() > 1) check(AMGX_vector_bind(vector, matrix), "bind distributed vector");
    }

    const Resources* resources;
    AMGX_Mode mode;
    int rows;
    int width;
    int nonzeros;
    AMGX_matrix_handle matrix{};
    AMGX_vector_handle solution{};
    AMGX_vector_handle rhs{};
    AMGX_vector_handle product{};
};

System::System(mpi::CommView comm, bool single_precision, int global_rows, int local_rows, int width,
               std::span<const int> offsets, std::span<const std::int64_t> columns,
               std::span<const std::int64_t> partition, const void* coefficients)
    : state_(std::make_unique<State>(comm, single_precision, local_rows, width, static_cast<int>(columns.size()))) {
    if (!active()) return;
    auto& s = *state_;
    check(AMGX_matrix_create(&s.matrix, s.resources->native, s.mode), "create matrix");

    if (s.resources->comm.size() == 1) {
        const std::vector<int> local_columns(columns.begin(), columns.end());
        check(AMGX_matrix_upload_all(s.matrix, s.rows, s.nonzeros, width, width, offsets.data(),
              local_columns.data(), coefficients, nullptr), "upload matrix");
    } else {
        AMGX_distribution_handle distribution{};
        check(AMGX_distribution_create(&distribution, nullptr), "create distribution");
        check(AMGX_distribution_set_32bit_colindices(distribution, 0), "set global index width");
        check(AMGX_distribution_set_partition_data(distribution, AMGX_DIST_PARTITION_OFFSETS, partition.data()),
              "set partition offsets");
        check(AMGX_matrix_upload_distributed(s.matrix, global_rows, s.rows, s.nonzeros, width, width,
              offsets.data(), columns.data(), coefficients, nullptr, distribution), "upload distributed matrix");
        check(AMGX_distribution_destroy(distribution), "destroy distribution");
    }
    wait_for_device();
    s.make_vector(s.solution);
    s.make_vector(s.rhs);
}

System::~System() = default;

bool System::active() const noexcept { return state_->resources != nullptr; }

void System::replace_coefficients(const void* coefficients) {
    if (!active()) return;
    const auto& s = *state_;
    check(AMGX_matrix_replace_coefficients(s.matrix, s.rows, s.nonzeros, coefficients, nullptr),
          "replace matrix coefficients");
    wait_for_device();
}

void System::multiply(const void* input, void* output) {
    auto& s = *state_;
    check(AMGX_vector_upload(s.solution, s.rows, s.width, input), "upload multiply input");
    if (!s.product) {
        s.make_vector(s.product);
        // A distributed product must use the matrix's internal row permutation on download.
        check(AMGX_vector_upload(s.product, s.rows, s.width, input), "initialize multiply output");
    }
    check(AMGX_matrix_vector_multiply(s.matrix, s.solution, s.product), "multiply matrix and vector");
    check(AMGX_vector_download(s.product, output), "download multiply output");
    wait_for_device();
}

std::string solver_configuration(const SolverOptions& options) {
    auto method = detail::upper_name(options.method);
    if (method == "FLEXIBLE GMRES") method = "FGMRES";
    if (method == "CG") method = "PCG";
    if (method == "BICGSTAB") method = "PBICGSTAB";
    const bool gmres = method == "GMRES" || method == "FGMRES";
    mpi::require(gmres || method == "PCG" || method == "PBICGSTAB" || method == "AMG",
                 "AmgX: unsupported linear solver " + options.method);

    std::string config = "config_version=2,solver(main)=" + method + ",main:norm=L2,main:use_scalar_norm=1"
        ",main:convergence=ABSOLUTE,main:monitor_residual=1,main:max_iters=" +
        std::to_string(std::max(1, options.maximum_iterations));
    if (gmres) config += ",main:gmres_n_restart=" + std::to_string(options.restart_length);

    auto preconditioner = detail::upper_name(options.preconditioner);
    const bool unpreconditioned = preconditioner.empty() || preconditioner == "NONE" || preconditioner == "NOSOLVER";
    if (method == "AMG") {
        mpi::require(unpreconditioned, "AmgX: standalone AMG requires preconditioner = NONE");
        return config + aggregation_parameters("main");
    }
    if (unpreconditioned) return config + ",main:preconditioner=NOSOLVER";
    if (preconditioner == "RELAXATION") preconditioner = "BLOCK_JACOBI";
    const auto supported_side = method == "PCG" ? PreconditioningSide::Left : PreconditioningSide::Right;
    mpi::require(options.side == PreconditioningSide::Automatic || options.side == supported_side,
                 "AmgX: the requested preconditioning side is unavailable for " + options.method);

    std::string parameters;
    if (preconditioner == "AMG") {
        parameters = aggregation_parameters("prec");
    } else if (preconditioner == "BLOCK_JACOBI") {
        parameters = ",prec:relaxation_factor=1";
    } else if (preconditioner == "MULTICOLOR_SGS") {
        preconditioner = "MULTICOLOR_GS";
        parameters = ",prec:symmetric_GS=1";
    } else {
        mpi::require(preconditioner == "MULTICOLOR_GS" || preconditioner == "MULTICOLOR_DILU",
                     "AmgX: unsupported preconditioner " + options.preconditioner);
    }
    return config + ",main:preconditioner(prec)=" + preconditioner +
        ",prec:max_iters=1,prec:monitor_residual=0" + parameters;
}

struct NativeSolver::State {
    explicit State(System::State& owner) : system(owner) {}
    ~State() {
        if (solver) check(AMGX_solver_destroy(solver), "destroy solver");
        if (config) check(AMGX_config_destroy(config), "destroy solver configuration");
    }

    System::State& system;
    AMGX_config_handle config{};
    AMGX_solver_handle solver{};
};

NativeSolver::NativeSolver(System& system, const std::string& configuration)
    : state_(std::make_unique<State>(*system.state_)) {
    if (!system.active()) return;
    const auto& s = *system.state_;
    check(AMGX_config_create(&state_->config, configuration.c_str()), "create solver configuration");
    check(AMGX_solver_create(&state_->solver, s.resources->native, s.mode, state_->config), "create solver");
}

NativeSolver::~NativeSolver() = default;

void NativeSolver::prepare() {
    if (state_->solver)
        check(AMGX_solver_setup(state_->solver, state_->system.matrix), "set up solver");
}

NativeResult NativeSolver::solve(const void* rhs, void* solution, double tolerance, bool zero_guess) {
    if (!state_->solver) return {};
    const auto& s = state_->system;
    check(AMGX_config_add_parameters(&state_->config, absolute_tolerance(tolerance).c_str()), "set absolute tolerance");
    check(AMGX_vector_upload(s.rhs, s.rows, s.width, rhs), "upload RHS");
    check(AMGX_vector_upload(s.solution, s.rows, s.width, solution), "upload initial solution");
    if (zero_guess)
        check(AMGX_solver_solve_with_0_initial_guess(state_->solver, s.rhs, s.solution), "solve from zero");
    else
        check(AMGX_solver_solve(state_->solver, s.rhs, s.solution), "solve");
    NativeResult result;
    AMGX_SOLVE_STATUS status{};
    check(AMGX_solver_get_iterations_number(state_->solver, &result.iterations), "get iteration count");
    check(AMGX_solver_get_status(state_->solver, &status), "get solve status");
    result.converged = status == AMGX_SOLVE_SUCCESS;
    check(AMGX_vector_download(s.solution, solution), "download solution");
    wait_for_device();
    return result;
}

} // namespace krona::linalg::amgx