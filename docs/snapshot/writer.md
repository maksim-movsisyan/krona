# Snapshot writer

Use `krona::snapshot::Writer` to save the current values of Kokkos fields on a decomposed mesh. Link `krona::snapshot` and include `<krona/snapshot/writer.hpp>`. The writer prepares host data for the [solver field format](../io/solver-fields.md).

## Write a series

Pass the execution instance that updates the fields, the block layout returned by `import_mesh_hdf5`, and the mesh communicator. Register the fields once before the time loop.

```cpp
krona::snapshot::Writer writer(exec, block, comm);
writer.add(pressure, velocity);
if (save_gradients) writer.add(velocity_gradient);
writer.finalize();

for (const auto& step : steps) {
    advance(step);
    if (save(step)) writer.write(path_for(step), step);
}
```

Here the fields are named [FieldStorage](../fields/fields.md) objects tagged `CellExtnd`. Each `step` is an `io::solver_fields::Step` with the accepted index, time and time increment. Supply a fresh path for each snapshot. The caller can supply paths directly or use a [schedule](schedule.md).

- Registration copies names and borrows the source addresses. It leaves field values untouched.
- Call `finalize()` once on all ranks. It prepares host spans, validates the ordered schema across ranks   and allocates the shared packing buffer if needed. Register at least one field.
- Update the source allocations in place. Complete boundary values for the accepted step before saving.   The writer uses the actual boundary face samples. It performs no interpolation or halo exchange.
- Call `write(path, step)` collectively with the same arguments on all ranks. Work queued on `exec` before the call runs before packing. Order work from other instances explicitly. The caller can update the fields again when the call returns.
- Keep all source allocations and the communicator alive through the last write. A view or pack may be temporary if its backing storage stays alive. Rebuild the writer if addresses, mesh order, or the selection of fields change.

## Select rows

`add(pressure, velocity, ...)` registers one or more named fields in argument order. Each field supplies its own name and location. The fields can have different layouts, component counts and storage types. An explicit file type applies to the whole call, as in `writer.add<float>(pressure, velocity)`. Use separate calls for different file types. Rows refer to the local block. Let `O` be the owned count, `C` the cell count including ghosts, and `B` the boundary face count.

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

## Compute fields when saving

A device evaluator can replace the input view in `add_owned`, `add_cells`, `add_boundary` or `add_extended`. The writer copies the evaluator during registration and invokes it only during `write()`. Store current inputs in views. Scalars captured by value keep their registration-time values.

For a single field, return the result from a const device function. The writer infers the number of components.

```cpp
const auto u = velocity.view();
writer.add_extended("speed", KOKKOS_LAMBDA(std::size_t i) {
    const auto x = u(i, 0);
    const auto y = u(i, 1);
    const auto z = u(i, 2);
    return Kokkos::sqrt(x*x + y*y + z*z);
});
```

| Method | Input index passed to the evaluator |
| --- | --- |
| `add_owned` | Owned cell in [0, O) |
| `add_cells` | Local cell in [0, C), including ghosts |
| `add_boundary` | Boundary face in [0, B) |
| `add_extended` | Owned cell in [0, O) or boundary entry in [C, C + B) |

For example, the first boundary input to `speed` is `u(C, ...)`. The evaluator never reads a ghost row. It must be safe to call on every selected index, including boundary entries. The writer cannot check the lengths of views inside a functor.

Supported results are arithmetic scalars, `Kokkos::Array<T, N>`, `math::Vector3`, `math::Matrix3`, `math::StaticMatrix` and `math::SymmetricTensor3`. Arrays keep their element order. Matrices use row-major order. A symmetric tensor stores six entries in xx, yy, zz, xy, xz, yz order.

### Return several fields in one pass

For turbulence fields, see the [viscosity and wall outputs](../transport/turbulence/transport-turbulence.md#snapshot-output).

Use `outputs(...)` when several fields share a calculation. Each `field<N>` gives a dataset name and its component count. The default width is one. Here `sample(b)` returns a vector and two scalars for a boundary face.

```cpp
template<class Sample>
struct WallOutput {
    Sample sample;

    template<class Output>
    KOKKOS_INLINE_FUNCTION void operator()(std::size_t b, Output out) const {
        const auto wall = sample(b);
        if (!wall.valid) return out.fail();
        out.template set<0>(wall.shear);
        out.template set<1>(wall.friction_velocity);
        out.template set<2>(wall.y_plus);
    }
};
```

Register the group before `finalize()`. The sample function supplies valid zeros on faces that are not walls if those rows should contain zeros.

```cpp
namespace snap = krona::snapshot;
writer.add_boundary(
    snap::outputs(snap::field<3>("wall_shear_stress"),
                  snap::field("friction_velocity"),
                  snap::field("y_plus")),
    WallOutput{sample});
```

The writer invokes the evaluator once per selected row. Each `set<I>(value)` fills one field in declaration order, starting with index zero. Calls can appear in any order. Set every result exactly once per row. The compiler checks widths and indices. All fields in a group share the output scalar type. For example, `add_boundary<float>(...)` selects 32-bit floats for the group.

### Report invalid results

Call `out.fail()` and return when an input cannot produce a valid row. Use `out.template fail<I>()` to identify a specific result. A group with one field also supports this interface. An omitted or repeated assignment, a nonfinite component, or a value outside the output range rejects the write. Integer outputs require integer values. Floating-point rounding is allowed.

Computed fields share one [diagnostic batch](../diagnostics/diagnostics.md) per write. The host checks it before entering collective file I/O. A failure reports the dataset name and stops the MPI job. Stored fields keep their direct transfer rules.

## Memory and synchronization

`finalize()` allocates the field buffers. Every `write()` reuses them. Contiguous scalars and tightly packed row-major field views with the requested type use a direct host span on the CPU or a direct copy to the host on a separate device. Strided fields, structure-of-arrays fields, type conversions and multi-component packs use the field transfer kernels. They pack directly into host output on the CPU.

On a separate device, all packed transfers share one workspace. By default its size is the largest packed local slice in bytes. To limit it to 64 MiB per rank, construct the writer with

```cpp
krona::snapshot::Writer writer(exec, block, comm, {.max_scratch_bytes = 64u * 1024u * 1024u});
```

Computed groups write directly to persistent host buffers on the CPU. On a separate device, they use the same workspace as packed fields. Each result occupies a contiguous range within a chunk, so the host receives its values in file order without a second packing kernel.

The workspace must fit one complete row of every packed output. For a group, add the component counts and multiply by the output scalar size. The wall example requires five scalars per row. Large slices use multiple whole-row transfers. Each copy runs on the same instance before the next chunk reuses the memory. The writer fences that instance once before handing the host spans to collective I/O. The limit applies only to device packing. All host spans remain available together for the file write. File creation, metadata validation and HDF5 can allocate memory on each call.
