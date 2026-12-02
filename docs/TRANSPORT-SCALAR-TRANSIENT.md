# Scalar transient term

`krona::transport::scalar::transient::TransientOperator` adds an implicit time derivative to a scalar system or residual on owned cells. The caller supplies
the time coefficients, new-time mass and accepted history.

The `krona::transport_scalar_transient` target depends only on execution/Kokkos and MPI support. Native linear algebra is optional and enters through the separate assembly adapter.

## Contents

- [1. Discretized quantity and signs](#1-discretized-quantity-and-signs)
- [2. Inputs: mass, history and coefficients](#2-inputs-mass-history-and-coefficients)
- [3. Assemble, solve and accept steps](#3-assemble-solve-and-accept-steps)
- [4. Matrix-free temporal residual](#4-matrix-free-temporal-residual)
- [5. Assemble a correction equation](#5-assemble-a-correction-equation)
- [6. Storage contracts and custom integration](#6-storage-contracts-and-custom-integration)
- [7. Ownership, errors and asynchrony](#7-ownership-errors-and-asynchrony)

## 1. Discretized quantity and signs

The operator discretizes the **integrated conservative quantity**

$$\frac{d(M_i\phi_i)}{dt},\qquad M_i=\rho_iV_i,$$

not `M_current * d(phi)/dt` when mass changes. For a unit-density scalar, supply the cell volume as its mass.

With derivative weights `w[0 ... N]`:

$$\frac{d(M\phi)}{dt}\approx w_0M^{n+1}\phi^{n+1}+\sum_{j=1}^{N}w_jM^{n+1-j}\phi^{n+1-j}.$$

Assembly adds

$$A_{ii}\mathrel{+}=w_0M_i^{n+1},\qquad b_i\mathrel{+}=-\sum_{j=1}^{N}w_jM_i^{n+1-j}\phi_i^{n+1-j}.$$

The residual uses the shared convention `r = b - A*phi`, so this module adds **minus the integrated time derivative**. It does not multiply by volume or divide by the time step again: mass already includes volume, and the weights already include inverse time.

Current mass is frozen during assembly. No derivatives of a mass/density model with respect to the unknown are included.

## 2. Inputs: mass, history and coefficients

### Mass providers

Every provider returns a finite, strictly positive **integrated cell mass** for each accessed owned cell.

| Provider | Meaning |
| --- | --- |
| `UniformMass<Real>{value}` | Same integrated mass for every cell; default `1`. This is not a uniform density unless volumes are also accounted for. |
| `CellMass{view}` | Reads an existing rank-one mass array; at least `owned` entries. `CellMass{cell_volumes}` also represents unit density. |
| `DensityVolumeMass{volumes, density}` | Evaluates `rho * V` without an intermediate mass array. Density is an arithmetic scalar or a rank-one view; all arrays cover at least `owned` cells. |
| Custom callable | Device-copyable `mass(cell)` returning the integrated coefficient. Custom storage extents/accessibility and parameter validation are caller contracts. |

`DensityVolumeMass` converts **both density and volume to the transient operator's `Real` before multiplying**, for current and historical masses. Float inputs can therefore be used with a double operator without first overflowing, underflowing or rounding their product in float. Each factor and the resulting mass must be finite and strictly positive in that computation type. A standalone `mass(cell)` call uses `ComputeReal`; `mass.template operator()<R>(cell)` explicitly selects another floating-point type. Construction and ordinary application call signatures are unchanged.

`UniformMass` and `CellMass` values are converted to the operator's `Real` when read. Custom `mass(cell)` providers keep their existing interface and control the precision of their internal calculations.

For an equation with a different positive storage coefficient, a custom provider can supply its cell integral; spatial/source units must agree. For example, define at namespace scope:

```cpp
template<class Volumes>
struct CapacityMass {
    Volumes volumes;
    ComputeReal capacity;
    KOKKOS_INLINE_FUNCTION auto operator()(std::size_t cell) const
    { return capacity * volumes(cell); }
};
```

### History from caller-owned fields

`TimeLevel{mass, field}` pairs an accepted scalar field with the mass from that same time. `field` can be a strided rank-one component. The following indices describe a step while it is being solved.

| Time | Meaning | How it reaches the operator |
| --- | --- | --- |
| `t_(n+1)` | New step being solved | Pass its mass separately. A residual evaluation also takes a candidate scalar at this time. |
| `t_n` | Last accepted step | First argument to `time_history()`. |
| `t_(n-1)` | Accepted step before `t_n` | Second argument to `time_history()` for BDF2. |

```cpp
const auto history = tt::time_history(
    tt::TimeLevel{mass_n, q_n},       // Accepted state at t_n.
    tt::TimeLevel{mass_nm1, q_nm1});  // Accepted state at t_(n-1).
```

With changing density, use independent density or mass snapshots, for example `DensityVolumeMass{volumes, rho_n}` and `DensityVolumeMass{volumes, rho_nm1}`. Binding both layers to an array later overwritten with the new density loses the old masses.

**`time_history()` makes no snapshots or array copies.** It stores the supplied descriptors by value. Keep accepted layers unchanged throughout assembly, the solve and any nonlinear/reconstruction outer iterations. Rotate them only when the full time step is accepted. All layers must use the same owned-cell ordering; changed numbering requires external history remapping.

### History stored by `AcceptedHistory`

Include `<krona/transport/scalar/transient/accepted_history.hpp>`. The helper
owns two buffers for the accepted scalar and, optionally, two buffers for
the accepted integrated mass. Record the initial state before the first
solve. After each successful step, `accept_step_async()` copies the owned
prefix into the other slot and marks it as the latest layer. The former
latest layer stays in its existing buffer and becomes the older layer.

| Mass across time levels | Declare the helper | Record a layer | Read `N` layers, newest first |
| --- | --- | --- | --- |
| Same mass provider at both levels | `AcceptedHistory<Storage, Exec>` | `accept_step_async(field)` | `history<N>(mass)` |
| Separate mass at each level | `AcceptedHistory<Storage, Exec, MassScalar>` | `accept_step_async(field, mass_values)` | `history<N>()` |

Pass accessible rank-one views to `accept_step_async()`. Their value
types must match the snapshot types. With separate masses,
`mass_values` contains $M_i=\rho_i V_i$ for the same step as `field`.
`size()` reports how many accepted layers are available. Request one
layer for Backward Euler and two for BDF2.

The returned history describes reusable buffers. Submit its consumers
before accepting another step, which can overwrite a slot. Order the
copies and consumers on the same execution instance, or synchronize
before handing the data to another instance. The scalar solver uses the
separate-mass form even when a particular run supplies constant density.

### `numerics/time` coefficients

| Factory | History required | Weights |
| --- | --- | --- |
| `BackwardEuler{}.coefficients(dt)` | One layer: `n` | `[1, -1] / dt` |
| `Bdf2{}.coefficients(dt)` | Two layers: `n`, `n-1` | `[3/2, -2, 1/2] / dt`; equal adjacent steps only. |
| `Bdf2{}.coefficients(dt, previous_dt)` | Two layers: `n`, `n-1` | Variable-step BDF2; `previous_dt = t_n - t_(n-1)`. |

`weights[0]` multiplies `(M*phi)_(n+1)` at the time being solved. `weights[1]` multiplies the first accepted history entry `(M*phi)_n`, and so on. Here `dt = t_(n+1) - t_n`. Steps must be finite and positive, with representable coefficients and step ratio.

BDF2 has no automatic startup: use Backward Euler for the first step, then BDF2 once two accepted layers are available. Step selection, admissible step ratios, error control and acceptance are application decisions.

A custom `numerics::time::Derivative<C, N>` requires floating-point `C`
and `N > 0`. It contains `N+1` weights and requires exactly `N` history
layers at compile time. Assembly with RHS and residual evaluation check
that all weights are finite in the operator's `Real` and that
`w[0] > 0`. They read every history layer, including those with zero
weight. The caller chooses weights with the required accuracy and
stability. See [NUMERICS-TIME.md](NUMERICS-TIME.md) for the formulas.

## 3. Assemble, solve and accept steps

This example advances `phi = 2` initially, with unit density and a
constant [volume source](TRANSPORT-SOURCE.md) of `1`. The equation is
`d(V*phi)/dt = V`. It uses Backward Euler at startup and BDF2 afterwards.
It assumes active MPI/Kokkos/Tpetra, a prepared host mesh `host`, its
device view `m`, the matching communicator `comm` and execution
instance `exec`.

```cpp
#include <krona/transport/scalar/transient/accepted_history.hpp>
#include <krona/transport/scalar/transient/operator.hpp>
#include <krona/linalg/face_assembly.hpp>
#include <krona/transport/scalar/assembly.hpp>
#include <krona/transport/scalar/source.hpp>
#include <krona/linalg/solver.hpp>

using namespace krona;
namespace ts = transport::scalar;
namespace tt = transport::scalar::transient;
namespace nt = numerics::time;
using Exec = execution::ExecutionSpace;
using Real = ComputeReal;
using Space = typename Exec::memory_space;

const auto owned = static_cast<std::size_t>(m.sizes.n_own);
tt::TransientOperator<Exec, Real> temporal(owned, exec);
ts::SourceOperator<Exec, Real> sources(m, exec);
ts::AssemblyStatus<Exec> status(exec);
const auto mass = tt::CellMass{m.geometry.cell_volume}; // rho = 1; static volumes.

Kokkos::View<StorageReal*, Space> q_new("candidate", owned);
Kokkos::deep_copy(exec, q_new, StorageReal{2});
tt::AcceptedHistory<StorageReal, Exec> accepted(owned, exec);
accepted.accept_step_async(q_new);

linalg::FaceAssemblyPlan<Exec> assembly(host, comm, exec);
linalg::CsrMatrix<SolverReal, Exec> matrix(assembly.pattern());
linalg::Vector<SolverReal, Exec> rhs(matrix.distribution()), x(matrix.distribution());
linalg::SolverOptions linear_options;
linear_options.preconditioner = "RELAXATION";
linalg::Solver<decltype(matrix)> linear(matrix, linear_options);
Real time = 0, previous_dt = 0;

for (int step = 0; step < 10; ++step) {
    const Real dt = static_cast<Real>(0.01);
    const auto target = ts::make_system_view(matrix, rhs, assembly, exec);
    Kokkos::deep_copy(exec, target.values, SolverReal{0});
    Kokkos::deep_copy(exec, target.rhs, SolverReal{0});
    status.begin_async();

    if (accepted.size() == 1)
        temporal.add_system_async(target, status, nt::BackwardEuler{}.coefficients(dt),
            mass, accepted.history<1>(mass));
    else
        temporal.add_system_async(target, status, nt::Bdf2{}.coefficients(dt, previous_dt),
            mass, accepted.history<2>(mass));
    sources.add_async(target.rhs, status, ts::UniformSource<Real>{1});
    // Add any spatial contributions for this equation here.
    (void)status.check();
    matrix.commit();
    rhs.commit();

    x.copy_from_component(q_new, exec);
    const auto result = linear.solve(rhs, x);
    if (!result.converged) break;
    x.copy_to_component(q_new, exec);

    accepted.accept_step_async(q_new);
    previous_dt = dt;
    time += dt;
}
exec.fence("accepted time layers ready");
```

The time term uses only `target.entries.diagonal` from the system's entry map. This example builds the map with `FaceAssemblyPlan` so spatial operators can contribute to the same matrix. For a diagonal system, you can supply your own diagonal entry map.

Keep the accepted layers fixed through any outer iterations. Publish
the scalar, mass and step size together when the step is accepted. A
retry with a different `dt` requires new weights and reassembly.
Changing the new-time mass also changes the temporal diagonal. The
example retains `previous_dt` for the variable-step overload. The
ready-made scalar solver currently uses a fixed `dt`.

The example uses owned-only fields because this module reads no ghosts. Spatial reconstruction/residuals may require larger current-field storage, halo publication, gradients and boundary data. Those operations remain external. No boundary manager is needed by the temporal term itself.

## 4. Matrix-free temporal residual

Given a candidate `q_new` and **unchanged accepted input layers for that step**, evaluate the time residual before history rotation:

```cpp
const Real dt = static_cast<Real>(0.01);
const auto derivative = nt::BackwardEuler{}.coefficients(dt);
const auto history = accepted.history<1>(mass);
Kokkos::View<Real*, Space> residual("time residual", owned);
Kokkos::deep_copy(exec, residual, Real{0});

status.begin_async();
temporal.add_residual_async(q_new, residual, status, derivative, mass, history);
(void)status.check();
```

For Backward Euler, the time contribution is

$$r_i^{\mathrm{time}}=\frac{M_i^n\phi_i^n-M_i^{n+1}\phi_i^{n+1}}{\Delta t}.$$

Add diffusion, convection and source residuals into the same initialized output to assess the full equation. Use identical weights, mass snapshots and accepted history when comparing against `b - A*phi` from assembly. This path needs no matrix or algebra graph.

## 5. Assemble a correction equation

For `phi^(n+1) = phi_iterate + delta_phi`, the time term adds `w[0]*M^(n+1)` to the correction matrix diagonal. Its RHS contribution is the time residual at `phi_iterate`. With an initialized system and an open assembly batch, use:

```cpp
temporal.add_system_async(target, status, derivative, mass, history, /*add_rhs=*/false);
temporal.add_residual_async(phi_iterate, target.rhs, status, derivative, mass, history);
```

With `add_rhs=false`, the matrix pass validates and uses the leading
weight and the new-time mass. The history type still needs the prescribed
number of layers. The residual pass reads those layers and writes the
time contribution into the correction RHS. With `add_rhs=true`, assembly
adds both the diagonal and the accepted history term for a solve in the
field itself.

## 6. Storage contracts and custom integration

`TransientOperator<Exec, Real>(owned, exec)` retains only the owned count and execution instance. `local_size()` returns that count; `execution_space_instance()` returns the instance. There is no plan or communicator attachment.

| Input/output | Contract |
| --- | --- |
| Current/historical scalar views | Accessible rank-one Kokkos views, each with at least `owned` entries; strided components work. Accessed values must remain finite after conversion to computation `Real`. |
| Mass arrays | Accessible rank-one views with at least `owned` entries; current and historical returned masses must remain finite and strictly positive in `Real`. |
| Residual output | Writable floating-point rank-one view with at least `owned` entries. Only the owned prefix is modified. |
| `target.values` | Writable floating-point rank-one native coefficient slice, including strided BSR component slices. |
| `target.rhs` | Writable floating-point rank-one view with exactly `owned` entries when `add_system_async()` assembles the RHS. The matrix-only pass skips RHS access and validation. |
| `target.entries.diagonal` | Accessible rank-one index view with **exactly** `owned` entries. Each entry must identify the true diagonal for that owned row, be in bounds and be distinct from other rows' entries. |

Only `entries.diagonal` is used; owner/neighbour entry maps are unnecessary. The kernel checks entry bounds but does not establish uniqueness, row identity or matching cell ordering. Different rows writing the same diagonal position would race.

Current/history inputs and mass-provider storage must not overlap written coefficients/RHS/residuals. In-place residual evaluation is unsupported; equal starting pointers are rejected, while partial/strided aliases are a caller contract. All arrays must remain stable until queued work completes.

The standard `make_system_view(matrix, rhs, assembly, exec, component)` supports CSR and a selected diagonal BSR equation/variable slice. For BSR it targets `(block, component, component)` and RHS DOFs `cell * block_size + component`. It requires the matrix's exact shared assembly graph and the RHS's exact matrix distribution. Other block components are untouched. Initialize the whole intended equation/system and assemble other components before solving a full block system.

For another backend, construct `SystemView{values, rhs, entries}` directly; the operator imposes no native matrix type. Assembly is additive and only changes diagonals/RHS, preserving off-diagonal coefficients. It does not clear targets or check solvability of the completed system. Positive temporal diagonals do not set `AssemblyReport::has_local_diffusion_anchor`; that flag describes diffusion boundary contributions only.

Coefficients are calculated in computation `Real`, then converted to the output scalar. The added temporal diagonal must remain positive/finite in coefficient storage. Nonfinite or unrepresentable contributions and accumulated targets are rejected through assembly diagnostics.

## 7. Ownership, errors and asynchrony

| Operation | Behaviour |
| --- | --- |
| `coefficients()` | Local synchronous host calculation; no array allocation, kernel launch or MPI. |
| `TimeLevel`, `time_history()`, mass-provider construction | Small descriptor/value construction; no snapshots, array copies, launches or history rotation. |
| `TransientOperator` construction | Local setup requiring active Kokkos; stores no arrays and launches no work. |
| `AssemblyStatus::begin_async()` | Queues diagnostic flag reset; does not clear equation outputs. |
| `add_system_async()`, `add_residual_async()` | Queue owned-cell kernels on the operator's instance; no allocation, fence, halo exchange, MPI, commit or history update. |
| `AssemblyStatus::check()` | Copies the local flags to host, fences the execution instance and checks the flags. |
| Matrix/vector `commit()` | Completes pending native access and closes its batch; no MPI collective. |
| `AcceptedHistory::accept_step_async()` | Queues the owned snapshot copies and changes the latest slot on the host. Order consumers on the same instance or fence before use elsewhere. |

Use one `begin_async()` → contributions → `check()` batch on the same execution instance. Each rank checks its own flags. An error detected by any rank aborts the MPI job through `mpi::require`. All ranks, including empty ranks, call the collective solve in the same order. Host validation catches incompatible views or invalid coefficient conversion. Kernel flags report invalid masses, nonfinite time-layer values, invalid diagonal positions and nonfinite or unrepresentable additions. Flags persist across contributions, and some entries may already have been updated when an error is detected. Call `check()` explicitly to validate a batch. The destructor only waits for pending work.

`AssemblyStatus` owns a small device flag array and host mirror.
`TimeLevel` and the mass providers store their supplied members by value.
Managed views retain allocations and unmanaged views borrow them.
Use `AcceptedHistory` or preserve your own snapshots to keep the data
from each accepted step. The caller controls acceptance and field
publication when using the low-level operator.

Keep producers and consumers ordered on the operator's execution instance; synchronize other execution instances/external MPI before use. Reuse the operator across steps while the owned count and ordering stay compatible. Any mesh/history remapping, time-step acceptance, nonlinear iterations and field publication belong to the application.