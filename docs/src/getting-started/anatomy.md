# Anatomy of a driver

```@meta
CurrentModule = Oblique
```

Every driver has the five parts of [A first run](first-run.md), in this order:

1. a **problem**, the physics and its discretisation in space;
2. a **grid**, with a boundary condition on each of its boundary groups;
3. a **run**, built by `init` from the problem, a marching scheme and the grid;
4. an **initial condition**, written into the run's state and finished by
   `sync!`;
5. a **solve**, `solve!` or `step!`, with callbacks acting between steps.

This page says what each part holds, and the few rules every driver follows.

## The problem

```julia
problem = Oblique.Problem(physics, space)
```

The **physics** says what is solved: the equations, the gas or the material,
and models such as a viscosity law or a reaction. The **space** says how it is
discretised in space: on a finite-volume space, the face flux, the
reconstruction, the gradients and how a boundary cell reconstructs. Each
physics takes its own kind of space:

| physics | space |
|---|---|
| `Euler(; dim, thermo, ...)`, `NavierStokes(; dim, thermo, transport, ...)` | `FiniteVolume(; flux, reconstruction, gradient, ...)`, or `PointValueFD(; order, flux, ...)` on a box |
| `IncompressibleNavierStokes(; dim, density, viscosity, ...)` | `PressureVelocityFV(; convection, gradient, ...)` |
| `Diffusion(model)` | `DiffusionFV(; faceGradient)` |
| `Burgers(; direction)`, `VectorBurgers(; dim)` | `FiniteVolume(; flux, reconstruction, gradient, ...)` |

A problem is an immutable value. It holds no state, storage or time step, so
one problem can serve several runs, on different grids.

## The grid

A grid is built by one of the mesh builders: `CartesianGrid` for a box,
`UnstructGrid` for an unstructured mesh, `readPolyMesh` for OpenFOAM's mesh,
`OctreeGrid` for a quadtree or octree. Its boundary faces are in named groups,
`grid.boundaryGroup`: a box's sides are `:left`, `:right`, `:bottom`, `:top`,
`:front` and `:back`, and an imported mesh's groups are its patches. Every group
gets a condition:

```julia
Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [100.0, 0.0]))
```

A condition is a value. To change one, attach a new value; changing a field of
the attached one is not seen. A periodic box is built periodic,
`CartesianGrid(N, x0, x1; periodic = (true, false))`, and its paired sides then
hold the `Periodic()` condition, which they keep.

A grid holds ghost cells beyond its boundary, which the conditions fill, so
`grid.nCells` counts more cells than the domain has. Read a cell's geometry
through the accessors, such as `cellCentroid(grid, c)` and `cellVolume(grid,
c)`, and ask `isOwned(grid, c)` whether a cell belongs to the domain.

## The run

```julia
integ = Oblique.init(problem, scheme, grid;
                 ws, control, exec = Oblique.SerialExec(), callbacks = ())
```

[`init`](@ref) checks that the parts fit together, builds the state and
whatever the scheme keeps between steps, and returns an integrator, which owns
the run from then on. A pairing that cannot run is refused here, with a
message that names it: a viscous physics with an uncorrected face gradient, a
WENO reconstruction on an octree, a linear solver a device cannot run.

- **The marching scheme** advances the state by a step: `MUSCLHancock()`,
  `SSPRK3()` and the other explicit schemes for flow, `ImplicitEuler(solver)`
  for heat conduction, `PISO()` for incompressible flow.
- **`ws`, the workspace**, is an arena from which the run takes the state and
  every temporary array of a step. Its size is a count of numbers, and it
  decides two more things: the float type, `Workspace(n; T = Float32)`, and
  where the arrays live, on the host or on a device. The examples give a
  second-order flow run `65 * max(grid.nCells, grid.nFaces)`; a run that needs
  more raises an error naming what it asked for.
- **`control`**, a `StepControl`, chooses each step: `cfl`, the fraction of the
  stability limit a step takes (`fo` for heat conduction), what to do at the end
  time, and an optional largest step.
- **`exec`** is where the loops run: serially, on threads, or on a device. A
  threaded run gives the serial answer bit for bit, and a device run to a few
  units in the last place, where its compiler fuses a multiply and an add.
- **`callbacks`** act between steps, in the order given: output, diagnostics,
  adaptation, restart files.

## The initial condition

The state is two matrices with one row per cell, ghost cells included:
`integ.U`, the variables the scheme advances, and `integ.V`, the derived
variables. For compressible flow `U` holds the conserved variables (density,
momentum, total energy per unit volume and the scalars) and `V` the primitive
ones (temperature, velocity, pressure and more). `layout(physics)` names the
columns, `L.irho`, `L.irhou`, `L.iP` and so on, so a driver never counts them.

A driver writes `U` and then calls `sync!(integ)`, which derives `V`, fills the
halo of a decomposed grid and applies the boundary conditions:

```julia
L = Oblique.layout(physics)
for c = 1:grid.nCells
  x = Oblique.cellCentroid(grid, c)
  integ.U[c, L.irho] = ...
end
Oblique.sync!(integ)
```

A finite-volume cell holds the average of the state over the cell, not its
value at the centroid. The two differ by the curvature of the field times the
square of the cell size. That is below the error of a second-order scheme, so
the centroid's value serves. A third-order run, and a precise convergence
study, start from the averages.

## The solve

```julia
Oblique.solve!(integ, tEnd)
```

[`solve!`](@ref) steps until `tEnd`, calling the callbacks after each step, and
returns the time reached. It can be called again to go on. [`step!`](@ref)
takes a single step. The run holds the state and the clock: `integ.U`,
`integ.V`, `integ.t`, `integ.dt`, `integ.step` and `integ.grid`.

A callback is a trigger and an action:

```julia
output(integ, n) = Oblique.outputVTK(integ.grid, n, "out",
                                 [(var = view(integ.V, 1:integ.grid.nCells, L.iP), name = "Pressure[Pa]")])
callbacks = (Oblique.Callback(Oblique.EveryTime(1.0e-4), output),)
```

The action is called with the run and `n`, the number of times it has acted
before, which numbers the output files. The triggers are `EveryTime(dt)`,
`EveryStep(n)` and `AtEnd()`. `Regrid(adaptation)` and `Restart(dir;
interval)` are callbacks too.

## Rules every driver follows

1. **Finish the initial condition with `sync!`.** The scheme reads `V`, the
   halo and the ghost cells, and nothing else derives them from `U` before the
   first step.
2. **A callback sees `U` and `V` at the same time.** During a step `U` is
   advanced while `V` still describes the step's start. A callback is synced
   before it acts, unless built with `sync = false`, and `solve!` syncs before
   it returns.
3. **Build output lists inside the action.** A regrid replaces the state's
   arrays, so a view taken at setup would point at the old ones. The same holds
   for anything else kept across a `solve!`.
4. **Attach conditions with `setBC!`**, and change one by attaching a new value.

A decomposed run, every rank running the same driver on its own piece of the
grid, has a few rules of its own, in [Threads, ranks and devices](../guide/parallel.md).
