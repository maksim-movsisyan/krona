#pragma once

#include <krona/solvers/detail/quadratic.hpp>

namespace krona::solvers::scalar::detail {

template<class Exec, class Storage>
using QuadraticWorkspace = solvers::detail::QuadraticWorkspace<Exec, 1, Storage>;

} // namespace krona::solvers::scalar::detail