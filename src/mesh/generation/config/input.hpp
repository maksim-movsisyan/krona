#pragma once

#include <krona/configuration/section.hpp>
#include <krona/mesh/generation/sweep.hpp>

#include <cmath>
#include <limits>

namespace krona::mesh::generation::input {

using configuration::Section;
using configuration::Value;
using Real = decltype(Vec3::x);

/// @brief Reads a mesh number without rounding large integer literals.
/// @param value Numeric input.
/// @param scale Multiplier for lengths. Leave it at one for directions and ratios.
/// @return Finite number in mesh units.
[[nodiscard]] inline Real number(const Value& value, Real scale = 1) {
    if (value.kind() == configuration::Kind::Integer) {
        constexpr auto limit = std::int64_t{1} << std::numeric_limits<Real>::digits;
        const auto integer = value.as<std::int64_t>();
        if (integer < -limit || integer > limit)
            value.fail("expected a finite number within the exact integer range of mesh coordinates");
    }
    const auto result = value.as<Real>() * scale;
    if (!std::isfinite(result)) value.fail("scaled value must be a finite number");
    return result;
}

/// @brief Reads an optional positive count.
/// @param section Block, sweep or primitive settings.
/// @param key Count to read.
/// @param fallback Count used when the key is absent.
/// @return Number of cells.
[[nodiscard]] inline std::size_t cells(Section& section, std::string_view key, std::size_t fallback) {
    const auto value = section.find(key);
    if (!value) return fallback;
    const auto count = value->as<std::size_t>();
    if (count == 0) value->fail("cell count must be positive");
    return count;
}

/// @brief Reads a fixed number of vertex indices or cell counts.
/// @tparam N Number of entries.
/// @param value Array of nonnegative integers.
/// @return Indices in input order.
template<std::size_t N>
[[nodiscard]] std::array<std::size_t, N> indices(const Value& value) {
    if (value.size() != N) value.fail("expected " + std::to_string(N) + " indices");
    std::array<std::size_t, N> result{};
    for (std::size_t i = 0; i < N; ++i) {
        const auto item = value.at(i);
        if (item.kind() != configuration::Kind::Integer) item.fail("expected a nonnegative integer");
        result[i] = item.as<std::size_t>();
    }
    return result;
}

/// @brief Reads lengths or dimensionless parameters for each axis.
/// @tparam N Number of axes.
/// @param value Input array.
/// @param scale Multiplier for each entry.
/// @return Parameters in axis order.
template<std::size_t N>
[[nodiscard]] std::array<Real, N> components(const Value& value, Real scale = 1) {
    if (value.kind() != configuration::Kind::Array) value.fail("must be an array");
    if (value.size() != N) value.fail("expected " + std::to_string(N) + " numbers");
    std::array<Real, N> result{};
    for (std::size_t i = 0; i < N; ++i) result[i] = number(value.at(i), scale);
    return result;
}

/// @brief Reads a point or direction. A planar point may omit its zero z component.
/// @param value Coordinate array.
/// @param scale Multiplier applied to coordinates.
/// @param planar Whether two coordinates are allowed.
/// @return Cartesian vector.
[[nodiscard]] Vec3 vector(const Value& value, Real scale = 1, bool planar = false);

/// @brief Reads the distribution along one axis.
/// @param value Grading name.
/// @return Selected distribution.
[[nodiscard]] GradingType grading(const Value& value);

/// @brief Reads the common mesh name and length scale.
/// @param mesh Mesh settings.
/// @param name Destination for the mesh name.
/// @param scale Destination for the length multiplier.
void metadata(Section& mesh, std::string& name, Real& scale);

/// @brief Reads a three-dimensional mesh from explicit blocks.
/// @param root Document root.
/// @return Physical mesh before topology validation.
[[nodiscard]] GeneratorConfig blocks(Section& root);

/// @brief Reads planar blocks and their boundary edges.
/// @param root Document root.
/// @return Profile with physical coordinates.
[[nodiscard]] Profile2D profile(Section& root);

/// @brief Reads a planar profile and expands its extrusion or revolution.
/// @param root Document root.
/// @return Three-dimensional mesh.
[[nodiscard]] GeneratorConfig sweep(Section& root);

/// @brief Expands the specified geometric primitives.
/// @param root Document root.
/// @return Three-dimensional mesh.
[[nodiscard]] GeneratorConfig primitives(Section& root);

} // namespace krona::mesh::generation::input
