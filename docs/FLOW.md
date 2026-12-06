# Flow states and fluxes

Link `krona::flow` in CMake and include the header for the type or conversion you use.

| Type | Header | Values |
|---|---|---|
| `flow::Primitive<Real, false>` | `<krona/flow/primitive.hpp>` | Pressure and Cartesian velocity |
| `flow::Primitive<Real, true>` | `<krona/flow/primitive.hpp>` | Pressure, Cartesian velocity and absolute temperature |
| `flow::Conservative<Real>` | `<krona/flow/conservative.hpp>` | Mass, momentum and total energy per unit volume |
| `flow::InternalEnergyState<Real>` | `<krona/flow/conservative.hpp>` | Mass density, velocity and internal energy per unit mass |
| `flow::Flux<Real>` | `<krona/flow/flux.hpp>` | Mass, momentum and total energy flux through a face |

`Primitive` stores values at one location. The flow model defines the pressure convention and the EOS domain. Physical boundary conditions and transport operators use the same type for cell values and face traces. Velocity and momentum use `math::Vector3<Real>`.

## Contents

- [1. From specific quantities to conservative densities](#1-from-specific-quantities-to-conservative-densities)
- [2. From conservative densities to thermodynamic inputs](#2-from-conservative-densities-to-thermodynamic-inputs)
- [3. State transformation Jacobians](#3-state-transformation-jacobians)

## 1. From specific quantities to conservative densities

Use `flow::to_conservative(rho, velocity, e)`. The caller supplies finite inputs, positive mass density and a consistent energy reference. The conversion
computes momentum density as `rho * velocity` and energy density as `rho * (e + |velocity|^2 / 2)`. The caller checks output representability as required by its algorithm.

## 2. From conservative densities to thermodynamic inputs

`flow::try_split_conservative(U, local)` recovers velocity and subtracts its kinetic energy from total energy per unit mass. It returns false for invalid
density, nonfinite input, or a nonfinite intermediate or recovered value that prevents the conversion. On failure, it leaves `local` unchanged. The internal energy keeps the original material's reference and can be negative.

```cpp
namespace flow = krona::flow;
namespace thermo = krona::thermodynamics;

flow::InternalEnergyState<double> local;
thermo::AcousticState<double> acoustic;
// gas is a validated thermo::IdealGas<double> and U is a flow::Conservative<double>.
if (flow::try_split_conservative(U, local) &&
    gas.try_acoustic_from_rhoe(local.density, local.internal_energy, acoustic)) {
    // Use local.velocity, acoustic.pressure and acoustic.temperature.
}
```

Include `<krona/thermodynamics/ideal_gas.hpp>` for the ideal-gas calls in the example. A different material can use the same first conversion and pass `local.density` and `local.internal_energy` to its own EOS. Each function computes one state in the calling host or device context.

## 3. State transformation Jacobians

Include `<krona/flow/state_jacobian.hpp>` and pass an `InternalEnergyState<Real>` with positive density and an admissible specific internal energy. The EOS supplies `rhoe_derivatives(density, internal_energy)`, which returns the partial derivatives of pressure and temperature.

- `primitive_from_conservative_jacobian(state, eos)` returns the derivative of   `(p, u, v, w, T)` with respect to `(rho, rho*u, rho*v, rho*w, rho*E)`.
- `conservative_from_primitive_jacobian(state, eos)` returns the reverse derivative. The EOS map from `(rho, e)` to `(p, T)` must have an invertible
  derivative at the supplied state.

Both functions return a host/device `math::Matrix5<Real>` with one row per output and one column per input.