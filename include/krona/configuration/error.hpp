#pragma once

#include <stdexcept>

namespace krona::configuration {

/// @brief Local input failure. The message identifies the source and the offending parameter.
class Error final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

} // namespace krona::configuration
