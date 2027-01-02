# Snapshot reader

Use `krona::snapshot::Reader` to restore selected [solver fields](../io/solver-fields.md) into Kokkos arrays. Link `krona::snapshot` and include `<krona/snapshot/reader.hpp>`.

## Restart a solver

Pass the solver execution instance, the block layout returned by `import_mesh_hdf5` and the mesh communicator. Register the [FieldStorage](../fields/fields.md) objects that hold the initial state.

```cpp
krona::snapshot::Reader reader(exec, block, comm);
reader.add(pressure, velocity);
const auto step = reader.read(path);
```

Each `add` call accepts one or more writable fields. They can have different locations, layouts and scalar types. The reader registers each field in order and resolves its file precision separately.

For cell fields, `add` restores **only owned cells**, even when the [writer](writer.md) saved boundary values too. This lets the solver rebuild ghosts and evaluate the current boundary conditions at `step.time`. The caller handles halo exchange, boundary conditions and physical checks such as positive temperature. The returned `io::solver_fields::Step` also provides the saved index `step.step` and time increment `step.dt`.

For transient continuation, [restart_offset](schedule.md) checks the range of physical indices before the time loop.

Call `read(path)` collectively on a completed snapshot. All ranks use the same path and register the same ordered datasets, including ranks with no local boundary faces. Register at least one dataset. The first read closes registration. Call `read` again to load another file into the same arrays.

## Select rows

Automatic registration uses the field name and checks its length against its location. `OwnCell`, `Cell` and `CellExtnd` select owned rows. `BoundaryFace` selects boundary rows. For other locations, select a supported range explicitly.

Explicit methods accept a writable field view, a rank-one Kokkos view or a component pack. Let O be the number of owned cells, C the number of local cells including ghosts, and B the number of boundary faces.

| Method | Destination length | Rows updated | Source |
| --- | --- | --- | --- |
| `add_owned` | O, C or C + B | [0, O) | `owned_cells` or the owned prefix of `cells` |
| `add_cells` | C | [0, C) | `cells`, including ghosts |
| `add_boundary` | B | [0, B) | `boundary_faces` |
| `add_extended` | C + B | [0, O) and [C, C + B) | Both the owned and boundary selections |

```cpp
krona::snapshot::Reader reader(exec, block, comm);
reader.add_extended("velocity", krona::fields::pack(ux, uy, uz));
reader.add_boundary("wall_shear_stress", shear.view());
reader.add_cells("cell_id", ids);
const auto step = reader.read(path);
```

Here the velocity components keep their ghost entries. The first saved boundary value goes to index C in each array. A separate boundary field starts at index zero. Both use grouped mesh face order.

Owned reads prefer `owned_cells`. They use `cells` only if the requested name is absent from `owned_cells`. The reader ignores the unused ghost values in that case. Each resolved dataset can appear once per read. An extended read requires boundary data with the same name and width as the cell field.

## Validation and storage

The file must match the mesh decomposition. The reader checks component counts and validates all selected local values before updating any local field. Floating-point values must be finite and within range. Rounding is allowed. Integer values must fit their destination type. Conversions between integers and floating-point values are rejected. Components of a pack can have different precisions within the same numeric family. A pack uses its shortest component length.

Registration copies names and borrows writable ranges in `Exec::memory_space`. Keep those ranges disjoint and their addresses stable. Keep the allocations and communicator alive until the last read. The reader orders transfers on `exec` and fences it before returning. Synchronize work on other execution instances explicitly.

The first read allocates a host buffer for each selected dataset in file precision. Reading from `cells` stages the full local slice even for an owned read. Each buffer is reused until its source group or scalar type changes. File inspection and HDF5 may allocate metadata on every call.

Contiguous scalars and tightly packed row-major fields of the same type use a direct copy from the host buffer. Other fields unpack from that buffer on the CPU. On a separate device they share a workspace that grows to fit the largest unpacked slice. To limit that workspace to 64 MiB per rank, use

```cpp
krona::snapshot::Reader reader(exec, block, comm, {.max_scratch_bytes = 64u * 1024u * 1024u});
```

The limit must fit one complete row in file precision for each transfer that needs unpacking. Larger transfers run in whole-row chunks. The limit applies only to the device workspace.
