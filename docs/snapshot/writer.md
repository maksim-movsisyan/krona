# Snapshot writer

Use `krona::snapshot::Writer` to save the current values of Kokkos fields on a decomposed mesh. Link `krona::snapshot` and include `<krona/snapshot/writer.hpp>`. The writer prepares host data for the [solver field format](../io/solver-fields.md).

## Write a series

Pass the execution instance that updates the fields, the block layout returned by `import_mesh_hdf5`, and the mesh communicator. Register the fields once before the time loop.

```cpp
krona::snapshot::Writer writer(exec, block, comm);
writer.add(pressure);
writer.add(velocity);
if (save_gradients) writer.add(velocity_gradient);
writer.finalize();

for (const auto& step : steps) {
    advance(step);
    if (save(step)) writer.write(path_for(step), step);
}
```

Here the fields are named [FieldStorage](../fields/fields.md) objects tagged `CellExtnd`. Each `step` is an `io::solver_fields::Step` with the accepted index, time and time increment. Supply a fresh path for each snapshot. The caller chooses the output directory and frequency.

- Registration copies names and borrows the source addresses. It leaves field values untouched.
- Call `finalize()` once on all ranks. It prepares host spans, validates the ordered schema across ranks   and allocates the shared packing buffer if needed. Register at least one field.
- Update the source allocations in place. Complete boundary values for the accepted step before saving.   The writer uses the actual boundary face samples. It performs no interpolation or halo exchange.
- Call `write(path, step)` collectively with the same arguments on all ranks. Work queued on `exec` before the call runs before packing. Order work from other instances explicitly. The caller can update the fields again when the call returns.
- Keep all source allocations and the communicator alive through the last write. A view or pack may be temporary if its backing storage stays alive. Rebuild the writer if addresses, mesh order, or the selection of fields change.

## Select rows

`add(field)` uses the name and location on the field. Rows refer to the local block. Let `O` be the owned count, `C` the cell count including ghosts, and `B` the boundary face count.

| Field location | Input rows | Rows in `owned_cells` | Rows in `boundary_faces` |
| --- | --- | --- | --- |
| `OwnCell` | O | [0, O) | — |
| `Cell` | C | [0, O) | — |
| `CellExtnd` | C + B | [0, O) | [C, C + B) |
| `BoundaryFace` | B | — | [0, B) |

An extended field produces two datasets with the same name and component order. Boundary row zero corresponds to face `n_inner_faces` in the grouped mesh. Every rank registers both datasets, even when it owns no boundary faces. Names must be unique within each group. Automatic registration rejects `Face`, `Node` and `Custom`. For example, pass the boundary suffix of a face array to `add_boundary` explicitly.

For a [field view or component pack](../fields/fields.md) or a rank-one Kokkos view, give the name and select the range explicitly. Sources must live in `Exec::memory_space`.

```cpp
writer.add_extended("velocity", krona::fields::pack(ux, uy, uz)); // C + B rows
writer.add_owned("density", density.view());                    // O rows
writer.add_boundary("wall_shear_stress", shear.view());         // B rows
writer.add_cells<std::int64_t>("cell_id", ids);                 // C rows, including ghosts
```

The input length must match the selected range exactly. A pack uses the shortest input length. The writer preserves component order and converts each component directly to the file type. The default is `StorageReal`. Use `writer.add<T>(field)` or the corresponding explicit overload to choose a supported floating-point or integer type. For exact integer IDs choose the matching integer type. Integer output requires integer inputs. Choose a type that can represent the values.

## Memory and synchronization

`finalize()` allocates the field buffers. Every `write()` reuses them. Contiguous scalars and tightly packed row-major field views with the requested type use a direct host span on the CPU or a direct copy to the host on a separate device. Strided fields, structure-of-arrays fields, type conversions and multi-component packs use the field transfer kernels. They pack directly into host output on the CPU.

On a separate device, all packed transfers share one workspace. By default its size is the largest packed local slice in bytes. To limit it to 64 MiB per rank, construct the writer with

```cpp
krona::snapshot::Writer writer(exec, block, comm, {.max_scratch_bytes = 64u * 1024u * 1024u});
```

The workspace must fit one complete row of every packed output. Large slices use multiple whole-row transfers. Each copy runs on the same instance before the next chunk reuses the memory. The writer fences that instance once before handing the host spans to collective I/O. The limit applies only to device packing. All host spans remain available together for the file write. File creation, metadata validation and HDF5 can allocate memory on each call.
