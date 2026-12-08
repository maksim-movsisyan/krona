#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

namespace krona::numerics::reconstruction_develop::detail {

/// @brief One row in the order gx, gy, gz, Hxx, Hyy, Hzz, Hxy, Hxz, Hyz.
using PolynomialRow = std::array<double, 9>;

/// @brief Solves a small least-squares geometry matrix using column-pivoted Householder QR.
/// @param rows One row of the scaled basis per sample, overwritten by the QR factorization.
/// @param width Number of fitted coefficients.
/// @param tolerance Relative pivot threshold measured against the first pivot.
/// @param weights Reusable storage for one row of fitting weights per sample on success.
/// @return Whether the fit succeeded.
/// @details The weights act on the differences between the sample and base cell averages.
inline bool fit_weights(std::vector<PolynomialRow>& rows, std::size_t width, double tolerance,
                        std::vector<PolynomialRow>& weights) {
    if (rows.size() < width)
        return false;
    std::array<std::size_t, 9> columns;
    std::iota(columns.begin(), columns.end(), std::size_t{0});
    PolynomialRow tau{};
    double first_norm = 0;

    for (std::size_t k = 0; k < width; ++k) {
        // Pivot on the largest remaining column norm to expose rank-deficient stencils.
        double best = 0;
        std::size_t pivot = k;
        for (std::size_t j = k; j < width; ++j) {
            double norm = 0;
            for (std::size_t i = k; i < rows.size(); ++i)
                norm = std::hypot(norm, rows[i][j]);
            if (!std::isfinite(norm))
                return false;
            if (norm > best) {
                best = norm;
                pivot = j;
            }
        }
        if (k == 0)
            first_norm = best;
        if (!(best > tolerance * first_norm))
            return false;
        if (pivot != k) {
            std::swap(columns[k], columns[pivot]);
            for (auto& row : rows)
                std::swap(row[k], row[pivot]);
        }

        // Keep R in the upper triangle and the Householder vectors below it.
        const double leading = rows[k][k];
        const double diagonal = -std::copysign(best, leading);
        tau[k] = (diagonal - leading) / diagonal;
        rows[k][k] = diagonal;
        for (std::size_t i = k + 1; i < rows.size(); ++i)
            rows[i][k] /= leading - diagonal;

        for (std::size_t j = k + 1; j < width; ++j) {
            double projection = rows[k][j];
            for (std::size_t i = k + 1; i < rows.size(); ++i)
                projection += rows[i][k] * rows[i][j];
            projection *= tau[k];
            rows[k][j] -= projection;
            for (std::size_t i = k + 1; i < rows.size(); ++i)
                rows[i][j] -= rows[i][k] * projection;
        }
    }

    // Form the first width columns of Q in the output buffer.
    weights.assign(rows.size(), PolynomialRow{});
    auto& q = weights;
    for (std::size_t j = 0; j < width; ++j)
        q[j][j] = 1;
    for (std::size_t k = width; k-- > 0;) {
        for (std::size_t j = 0; j < width; ++j) {
            double projection = q[k][j];
            for (std::size_t i = k + 1; i < rows.size(); ++i)
                projection += rows[i][k] * q[i][j];
            projection *= tau[k];
            q[k][j] -= projection;
            for (std::size_t i = k + 1; i < rows.size(); ++i)
                q[i][j] -= rows[i][k] * projection;
        }
    }

    // Each row of Q supplies one right-hand side of R*x = Q^T*e_i.
    // Solve into a local row to keep the right-hand side intact until the row is done.
    for (std::size_t i = 0; i < rows.size(); ++i) {
        PolynomialRow solution{};
        for (std::size_t k = width; k-- > 0;) {
            double rhs = q[i][k];
            for (std::size_t j = k + 1; j < width; ++j)
                rhs -= rows[k][j] * solution[columns[j]];
            const double weight = rhs / rows[k][k];
            if (!std::isfinite(weight))
                return false;
            solution[columns[k]] = weight;
        }
        weights[i] = solution;
    }
    return true;
}

} // namespace krona::numerics::reconstruction_develop::detail
