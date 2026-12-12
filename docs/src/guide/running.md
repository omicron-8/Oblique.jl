# The run

```@meta
CurrentModule = Oblique
```

```julia
integ = Oblique.init(problem, scheme, grid; ws, control, exec = Oblique.SerialExec(),
                 callbacks = (), t0 = 0.0, startStep = 0)
```

[Anatomy of a driver](../getting-started/anatomy.md) says what `init` builds
and how a driver sets the initial condition and solves; this page lists the
run's parts.

## The workspace and the float type

`ws` is an arena: the state and every temporary array of a step are taken from
it, and handed back at the end of the phase that used them. Its size is a count
of numbers. The examples give a second-order flow run
`65 * max(grid.nCells, grid.nFaces)`; one that needs more raises
`Workspace exhausted`, naming the request and what was left.

**It decides the float type and where the state lives**: `Workspace(n; T =
Float64)` on the host, `Workspace(CUDA.zeros(Float64, n))` on a device. With
`T = Float32` the run computes in `Float32`. A driver still writes its numbers
as `Float64`: `init` converts the problem's, and the mesh and the conditions
are converted where they meet the state. Expect agreement with `Float64` to
about 1e-6 relative, and give `BiCGStab` a tolerance `Float32` can reach,
`tol = 1.0e-5`.

## What the run holds

`integ.U` and `integ.V`, the state; `integ.t`, `integ.dt` and `integ.step`, the
clock; `integ.grid` and `integ.physics`.

| call | what it does |
|---|---|
| `sync!(integ)` | derives `V` from `U`, fills the halo and applies the conditions |
| `solve!(integ, tEnd)` | steps to `tEnd`, syncs and returns the time reached; it can be called again to go on |
| `step!(integ, tEnd)` | takes one step toward `tEnd` |

`t0` and `startStep` start the clock elsewhere than at zero; a restart sets
them itself.

## Callbacks

Output, diagnostics, adaptation and restart files act between steps, in the
order given to `init`:

- `Callback(trigger, action; sync = true)` calls `action(integ, n)`, `n`
  counting its earlier actions, so it numbers output files. The trigger is
  `EveryTime(dt)`, at the start and then after the first step that reaches each
  multiple of `dt` (a step is not shortened to land on one); `EveryStep(n)`,
  every `n`-th step of the run's count, so a continued run keeps its steps; or
  `AtEnd()`. With `sync = true` the state is synced before the action.
- `Regrid(adaptation)` rebuilds an octree's mesh around the solution, in
  [Adaptive meshes](adaptation.md).
- `Restart(dir; interval, shared = false)` writes a restart file every
  `interval` steps and at the end, in [Output and restart](output.md). It keeps a
  count, so each run needs its own.

The callbacks are fixed when the run is built, before the initial condition
exists, so a diagnostic that compares with the initial state records it at its
first action, `n == 0`.

## Diagnostics

`stableTimeStep(integ)` is the step the next one would take, and
`solverIterations(integ)` what the last linear solve cost, zero for a direct
solve.

`reduceSum(grid, U, col)`, `reduceMax` and `reduceMin` reduce a column of the
state over the owned cells and across ranks; `globalSum(grid, x)` reduces a
number each rank formed. Every rank must call them. On a mesh with more than one
cell size a conserved total is weighted by `cellVolume`:

```julia
mass = Oblique.globalSum(grid, sum(integ.U[c, L.irho] * Oblique.cellVolume(grid, c)
                               for c = 1:grid.nCells if Oblique.isOwned(grid, c)))
```

`surfaceLoads(integ, :name)` returns `(force, heat)` for a named surface, per
unit span in 2D: the pressure and, with a transport model, the viscous stress
and the heat flux, the heat positive into the surface. A moving wall's work on
the flow is not counted as heat. It is a collective too.

## Statistics

A turbulent run's start, spectrum and averages are on their own page,
[Turbulence](turbulence.md).

## When a run is refused

`init` checks that the parts fit together and refuses a run that cannot work,
naming what is wrong and what would serve: a transport model with an
uncorrected face gradient, a reconstruction the mesh cannot hold, a condition
the physics does not take, a solver a device cannot run, a halo too shallow for
the scheme. A step that produces a non-physical state, a negative density or
pressure or a value that is not finite, stops the run with a message naming the
cell, on every rank at once.
