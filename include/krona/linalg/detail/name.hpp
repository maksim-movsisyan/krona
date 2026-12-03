#pragma once

#include <cctype>
#include <string>

namespace krona::linalg::detail {

inline std::string upper_name(std::string name) {
    for (auto& c : name) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return name;
}

} // namespace krona::linalg::detail
