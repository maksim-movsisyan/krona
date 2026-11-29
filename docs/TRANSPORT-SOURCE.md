# Scalar volume source operator

`krona::transport::scalar::SourceOperator` adds a scalar source to an existing finite-volume RHS or residual. For each owned cell $i$ it adds $s_i V_i$, where the provider returns the source density $s_i$ per unit volume and the operator reads the cell volume $V_i$ from the mesh. A positive value adds to the scalar equation and a negative value removes from it. Pass the density directly. The operator accounts for volume once.

Include `<krona/transport/scalar/source.hpp>` and link `krona::transport_scalar`. The source kernel works with Kokkos views in builds with or without Trilinos.

## Contents

- [1. Inputs and submission](#1-inputs-and-submission)
- [2. Choose a source provider](#2-choose-a-source-provider)
- [3. Add the source to a system or solver](#3-add-the-source-to-a-system-or-solver)

## 1. Inputs and submission

Construct `SourceOperator<Exec, Real>` with a device mesh view that has `MeshData::CellGeometry` and with the execution instance used by the other contributions. The operator borrows the volume view. The output is a writable rank-one floating-point Kokkos view accessible from `Exec`, with at least `n_own` entries in local cell order. Strided views are supported. The operator updates the owned prefix. Its built-in providers need only owned values, so this operation needs no halo exchange or boundary samples.

```cpp
#include <krona/transport/scalar/source.hpp>

namespace ts = krona::transport::scalar;
using Exec = krona::execution::ExecutionSpace;
using Real = krona::ComputeReal;
using Space = typename Exec::memory_space;

// m is the prepared mesh view, and exec is the execution instance.
ts::SourceOperator<Exec, Real> sources(m, exec);
ts::AssemblyStatus<Exec> status(exec);
Kokkos::View<Real*, Space> residual("residual", static_cast<std::size_t>(m.sizes.n_own));
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
sources.add_async(residual, status, ts::UniformSource<Real>{Real{3}});
(void)status.check();
```

Initialize a fresh target once, then add each contribution in the same diagnostic batch. `begin_async()` resets the flags. `add_async()` queues the kernel and adds to the current output. `check()` waits for the local batch and checks the flags. It reports nonfinite source values, invalid volumes, and nonfinite or unrepresentable output contributions through `mpi::require`. Keep the mesh, provider data and output alive until completion. Order work on `exec` or complete work on other execution instances before this kernel reads their data.

## 2. Choose a source provider

Choose one of these providers for the `add_async()` call in the batch above.

| Provider | What it returns |
| --- | --- |
| `UniformSource<Real>{s}` | The same density `s` for each owned cell. Omitting the provider selects zero. |
| `CellSource{values}` | The density in `values(cell)`. Use an accessible rank-one Kokkos view with at least `n_own` entries. |
| Custom functor | The density returned by a device-callable `operator()(std::size_t cell) const`. The caller ensures the functor's inputs and storage are valid on the selected execution space. |

### Source from an existing field

Pass the component view of the field containing the source density. Submit it inside an open batch with an initialized target.

```cpp
const auto from_field = ts::CellSource{source_field.view().component(0)};
sources.add_async(residual, status, from_field);
```

### Source from coordinates and time

The provider receives the local owned cell index. Include any data it needs, such as cell coordinates and evaluation time, in the functor. Define the type at namespace scope.

```cpp
template<class XView, class Real>
struct SourceAtTime {
    XView x;
    Real time;
    Real amplitude;

    KOKKOS_INLINE_FUNCTION Real operator()(std::size_t cell) const {
        return amplitude * (Real{1} + static_cast<Real>(x(cell))) * Kokkos::exp(-time);
    }
};
```

Construct a provider for the time at which the equation is being assembled. For example, `time` below can be the value from `solver.next_time()`.

```cpp
const auto source = SourceAtTime{m.geometry.cell_centroid_x, time, Real{0.1}};
sources.add_async(residual, status, source);
```

## 3. Add the source to a system or solver

For a native CSR system or a component of a BSR system, pass the rank-one `target.rhs` returned by `transport::scalar::make_system_view()`. For BSR, the adapter selects the RHS entries of one equation. The source adds only to the RHS. Any implicit source coefficient or Jacobian belongs in the caller's separate matrix assembly.

```cpp
// target is an initialized system slice for the selected scalar.
status.begin_async();
diffusion.add_system_async(target, boundary, status, law);
sources.add_async(target.rhs, status, source);
(void)status.check();
matrix.commit();
rhs.commit();
```

With the [scalar solver](SOLVER-SCALAR.md), pass your provider as the last argument to `solve_steady(boundary, flux, law, source)` or `advance(boundary, flux, law, mass, source)`. The solver evaluates the source when it assembles the base RHS. It reuses that contribution across the outer correction passes for the current solve or time step.

For the command-line app, set `[scalars.<field>.source].value` for a uniform source. For a spatial or time-dependent source in `--case custom`, edit `source_density()` in [apps/scalar_transport/source.hpp](../apps/scalar_transport/source.hpp) and rebuild. See [TRANSPORT-SCALAR.md](TRANSPORT-SCALAR.md) for app setup.