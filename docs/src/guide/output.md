# Output and restart

```@meta
CurrentModule = Oblique
```

Two formats, for two uses: VTK files for looking at a solution, which may be
decimated or in single precision, and restart files for continuing a run,
which hold exactly what a continuation needs.

## VTK output

The simplest way to plot a run is with [fields](fields.md):

```julia
output(integ, n) = Oblique.outputVTK(integ, n, "out",
  [Oblique.DensityField(), Oblique.PressureField(), Oblique.TemperatureField(),
   Oblique.VelocityField()])
```

This evaluates the fields into the run's arena on its execution backend and
copies only those columns once to the host before writing VTK XML.

The lower-level grid form takes host arrays directly:

```julia
Oblique.outputVTK(grid, n, dir, scalars, vectors; encoding = :binary, precision = :double,
              collection = nothing, timestep = n, decimate = nothing, single = nothing)
```

writes the owned cells of `grid` to `dir`, numbered `n`, in VTK's XML format:
a `.vtr` for a box, a `.vtu` for the unstructured grid and the octree. Each
list holds named fields, a scalar a vector of one value per cell and a vector
field a matrix of one row per cell:

```julia
nc = integ.grid.nCells
output(integ, n) = Oblique.outputVTK(integ.grid, n, "out",
    [(var = view(integ.V, 1:nc, L.iP), name = "Pressure[Pa]"),
     (var = view(integ.V, 1:nc, L.iT), name = "Temperature[K]")],
    [(var = view(integ.V, 1:nc, L.iu), name = "Velocity[m/s]")])
```

Build the lists inside the action, from the run it is handed: a regrid
replaces the state's arrays, and a view taken at setup would read the old ones.

- **`encoding`**: `:binary`, the default, raw binary appended to the XML;
  `:ascii`, for reading by eye; `:compressed`, VTK's zlib, 4 to 26 times slower
  to write.
- **`precision = :single`** writes every float as `Float32`. It is refused when
  a coordinate's `Float32` spacing would exceed 1% of the finest cell.
- **`collection = PVDCollection(dir, name)`**, with `timestep = integ.t`,
  writes a `.pvd` file naming each output with its physical time, which
  ParaView reads as a time series. Make one collection per run and pass it to
  every call.
- **`decimate`** writes a coarser picture: `LevelCap(level)` on an octree, each
  cell finer than `level` replaced by its average; `Stride(k)` on a box, every
  `k`-th cell along each axis; `Slice(axis, x)` on a box, the plane of cells
  through `x` along `axis`. Any other pairing, and any decimation of an
  unstructured grid, is refused by name.
- **`single`**: a decomposed run writes a piece per rank and a `.pvtr` or
  `.pvtu` naming them, or with `single = true` one file, the serial run's
  byte for byte. The default is one file when decimated and pieces otherwise.
  One file is gathered on rank 0 and refused above 1 GiB.

`outputVTK` is a collective on a decomposed grid: every rank calls it.

## Restart files

```julia
Oblique.writeRestart(integ, "out")                    # or the Restart callback
# ...later, in a new process
n     = Oblique.latestRestartStep("out")
grid  = Oblique.restartGrid("out", n)                 # an OctreeGrid; rebuild any other grid
# attach the conditions, embed the body if there is one, then
integ = Oblique.init(problem, scheme, grid; ws, control, callbacks)
Oblique.readRestart!(integ, "out", n)                 # sets integ.t and integ.step
Oblique.solve!(integ, tEnd)
```

`writeRestart(integ, dir)` writes `restart<step>.obq`, or one piece a rank,
`restart<step>_<rank>.obq`, from a decomposed run; `shared = true` writes one
file from every rank, the one-rank run's byte for byte. `Restart(dir; interval
= n)` as a callback writes after every `n`-th step and after the last, after
any regrid, so the file holds the mesh the next step uses.

`readRestart!(integ, dir, step)` fills the state, sets the clock and the step
count, and syncs. It reads one file or any number of pieces, whatever the rank
count that wrote them. A continued run is the uninterrupted run **bit for bit**,
across a change of rank count too, and its regrids fall on the same steps since
the step count carries on. A scheme that keeps state between steps writes it in
the file: `PISO` its face flux, and under `BDF2` the level before.

**What the file holds**: the state of the owned cells, keyed by each cell's
identity, the clock, and the scheme's state; for a box its extent and grading,
for an octree its leaves. **What it checks**: the dimension, the grid type, the
variable count, the float type, the equation and every strategy that selects
behaviour, the mesh and any body. A continuation that does not match is refused,
naming what differs. `restartGrid` rebuilds an octree, which the leaves fix; any
other grid is rebuilt by the driver and checked against the file.

A file written by an older version, whose problem is named differently, is read
with `readRestart!(integ, dir, n; checkEquation = false)`, which prints both
names and still checks the rest. The same continues a backward Euler run under
`BDF2`, whose first step is then backward Euler's.

`cylinder_incompressible_2D.jl` writes restart files during its shedding run
and continues from the last one.
