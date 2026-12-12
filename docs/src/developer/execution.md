# Execution and devices

```@meta
CurrentModule = Oblique
```

Three axes are independent: **distribution**, the communicator and the
partition, where data lives and who owns it; **execution**, the backend, how a
loop runs; and **storage**, the arrays' types, which the workspace decides. A rank
does not know whether its neighbour is threaded, a loop does not know whether
the grid is partitioned, and storage knows neither. The backend is an argument
of every routine, held by the run, never stored on the grid, since execution is
not a mesh property.

## The loop forms

A backend is three loop forms and nothing else:

- `forEachCell(exec, range) do c` for a body that writes its own cell or face;
- `forEachChunk(exec, n) do lo, hi, ichunk` for a body that needs scratch, which
  the caller allocates once and slices by chunk;
- `reduceChunks(kernel, combine, init, exec, n) do lo, hi, ichunk`, one partial a
  chunk, combined in a fixed order: in chunk order on a host, and on a device
  by each group of chunks and then the groups in order, so `combine` runs in a
  kernel too.

**A threaded run is the serial one bit for bit** at every thread count: every
threaded loop writes disjoint cells or faces, the gather included, and no sum is
threaded. A chunk count depends on the range's length alone, never on the
thread count, or a chunked reduction would regroup with it; under `SerialExec`
it is one, so a chunked loop is the plain loop. Only exact reductions are
chunked: the step's minimum and the failure merge. Diagnostic sums stay serial,
and a sum that steers a solver runs where `sumExec(exec)` says, the host for a
host backend.

**A device's reduction combines in its groups.** Each work item reduces its
chunk into the group's local memory, and a tree combines the group's chunks,
the lower index on the left at every level, so the order is fixed whatever
the threads' timing, and only the groups' results come back. A chunk is one
cell, to at most 2^22 chunks: a million cells take a work item each and
4 096 results come back. A value too large for a group's local memory, 16 kB,
as GMRES's batch of inner products is, comes back one a chunk, so its chunks
are 64 cells, to at most 65 536; so are the items of a reduction whose chunks
each hold scratch (`scratchReduceItems`), the box's fused gradient, each item
covering its share of the cells. The gradient's least squares and the time
step are such reductions, each cell's value its own: at 64 cells a work item,
as every reduction had until 2026-12-10, they were 0.77 of a 1.45 ms step on
a GH200 at 324 cells, six work items doing all of it, and 2.45 of 3.23 ms at
262 144; capped at 65 536 chunks, as they were until 2026-12-12, the eleven
reductions of a step on 733 320 cells took 52 ms where a quarter of the
cells took 8. The partials and their host copy are kept with the grid's device
copy, grown to the most a reduction has needed, so a reduction allocates
nothing. On the host nothing changes; on a device a sum's order is the
tree's, so a row that depends on one moves within its tolerance.

**A loop of costly cells is chunked, not reduced.** A reduction holding
scratch has at most 65 536 items and a chunked loop as many as the arena's
room allows, and a
loop that integrates each cell's chemistry over a step needs a chunk's scratch
for each: on a GH200 `reactCells!` as a reduction at 64 cells a work item ran
slower a cell than 72 host threads. It is a chunked loop, each failed cell's outcome written
negated into its substep, and a reduction over the cells gathers the failures
after it: at 8 cells a work item 4.0 to 6.8 times as fast, and at a million
hydrogen cells 538 ns a cell against the 72 threads' 589.

**A device spreads costly cells as the arena allows.** At 8 cells a work item
65 536 cells are 8 192 threads, which leave a GH200's 132 multiprocessors
mostly idle. So a chunked loop whose elements take scratch asks the backend
how many chunks to run (`scratchChunks`), giving the scratch a chunk takes and
the room free in the arena, and passes that count to `forEachChunk`. A host
answers with its threads' share, whatever the room. A device gives one element
a work item where the arena has the room, and otherwise the most work items
the room holds, never fewer than the 8 cells a work item any chunked loop has:
an arena too small even for that raises as it did. On a GH200 one cell a work
item was the fastest at every size measured, 1, 2, 4 and 8 compared: under
Li et al.'s hydrogen a call took 31 ms against 214 at 8 cells a work item on
65 536 cells, 207 against 584 on a million, and alpha-QSS 113 against 859 and
537 against 1 010; GRI-Mech 3.0 under Rodas5P 1.73 s against 10.9 on 65 536
cells. The arena is free between a step's phases, so a run whose workspace was
sized for its flow has most of it: the examples' `(200 + 40N)` numbers a cell
or face hold one cell a work item under Li et al.'s hydrogen and one and a half
under GRI-Mech 3.0 and Rodas5P. What a cell leaves in its work item's scratch
does not reach the next cell, so the count moves no result.

**A device's chunk scratch lies side by side, and its cells go by cost.** A
chunked loop's scratch is laid out by the backend (`scratchLayout`,
`chunkScratch!`, `chunkSlice`): each chunk's numbers together on a host, where
a thread keeps to its own cache lines, and the chunks' numbers interleaved on
a device, the chunk index fastest, so that the threads of a warp reading the
same entry of their Jacobians or LUs read one stretch of memory, where 53.6 kB
apart under GRI-Mech 3.0 each took a transaction of its own. And a device
visits the owned cells in order of their last substep (`ordersByCost`,
`costOrder`, a stable counting sort on the substep's binary exponent, the
shortest first), so a warp's threads integrate cells alike: a warp waits for
its slowest thread, and the cells' substeps spread 15 to 55 times. It does so
where the owned cells times the species reach ``2^{21}``, about two million
(`GPU_ORDER_WEIGHT`): at one cell a work item on a GH200, by
cost was 12% to 36% faster from 262 144 cells under Li et al.'s hydrogen and
GRI-Mech 3.0 alike, but on 65 536 cells by index was 4% to 13% faster under
hydrogen's 13 species and by cost 7% to 11% faster under GRI-Mech's 53, the
product parting the two; on 4 096 cells the two orders were within 3%.
Neither moves a result, each cell's integration being its own. The loop body builds a
`Reactor` and a `StiffWork` and hands both by reference to the integrator,
which is not inlined, so a device holds them in local memory, 4.8 to 5 kB a
thread on a GH200; `test/chembench.jl` measured each of the three apart,
the integrator inlined among them. On a GH200 at a million cells the order
and the layout made a call 9% to 24% faster, the device then past 72 host
threads on Li et al.'s hydrogen and level with them on GRI-Mech 3.0 under
Rodas5P; below a million cells the layout costs Rodas5P 8% to 20%, where the
threads are faster anyway; the integrator inlined was 6% faster to 6% slower,
so the copy is kept. Those calls started from no substeps, where the order is
the owned cells by index, so the order's own share was not measured there; the
bench now starts each call from the substeps a half step before left. The
order is a counting sort on the host's copy of the substeps, three passes over
the cells, 8.6 ms at a million. Its host arrays and the order's device copy
are kept with the grid's device copy (`keptFor`, which also keeps a
reduction's partials), so a half step allocates none of them.

**On threads a chunk is taken, not handed out** (`pullChunks`): each thread
takes the chunks of its own block in order, the block `Threads.@threads` would
hand it, and then the chunks still untaken in the others' blocks. So a chunk of
costlier cells holds up one thread, and a loop of even work keeps each thread on
the cells it had in the loop before. At four threads, `reactCells!` over a hot
kernel in a cold gas ran 2.31 and 2.55 times as fast as serially on 64² and
256² under `Threads.@threads`, the two threads holding the kernel doing most of
the work, and runs 3.80 and 3.88 times as fast this way. A step of even work,
MUSCL-Hancock's or a viscous SSPRK3's, keeps its time. Taking the next chunk
with no blocks cost the viscous step 9% to 11%, its threads no longer on the
cells of the loop before.

`alloc!` and `release!` are host control flow, the arena having one cursor.
`forEachCell` calls `@inline kernel(c)`, and the annotation is load-bearing: once
a body captured a hoisted view, Julia's cost model stopped inlining it, and the
step was 26% slower without it.

## What a loop body may do

The rules a device imposes, kept on every backend:

- **It captures what it reads, so it must read the small thing.** Bind a mask or
  a group's arrays above the loop; a body that calls `isOwned(grid, c)` on the
  domain or reads `group.gcell` captures a `Dict` or an abstractly typed
  condition.
- **A name it captures is assigned once.** A name assigned in two branches, or
  reassigned in a loop a closure then reads, is boxed: AUSM's split pressure,
  CENO's sums and CWENOZ's largest value each allocated per face or cell until
  they became functions returning values.
- **It allocates nothing**, and an error message in it does not interpolate,
  which a device cannot build. Stack matrices are `SmallMat`; a face frame is a
  value rebuilt per face.
- **It does not widen the state.** A `Float64` operand meets a `Float32` state by
  converting to it, `convert(T, faceArea(grid, f))`; a constant is `x / 2`,
  `T(0.5)` or `zero(T)`. A widened state is still right, at a consumer card's
  `Float64` rate, 1/32 to 1/64 of its `Float32`.
- **It does not index a tuple of the mesh at a run-time index.** A kernel
  argument cannot be addressed at a computed offset, so a device copies it whole
  to local memory, per thread: a kilobyte a Cartesian face. `pick(v, i)` reads
  every element at a constant index and selects; a Cartesian face's direction is
  counted, not searched.
- **A wide state's sum over a stencil is formed a few columns at a time.** A
  `SmallVec` of 58 numbers accumulated in a loop of a run-time length is held
  in a device's local memory and on the host's stack. The finite-difference
  space's transport face, which sums the cells' own fluxes along its line,
  takes eight columns at a time (`WIDE_TILE`) for a wider state; at 53 scalars
  in 3D a GH200's step was 21% faster for it and a serial step 12%, and the
  serial step compiled in 19.8 s against 24.5. A state of eight or fewer is
  summed whole, as before: in the tiled form a flow's five columns cost the
  GH200 3.5% more, the same arithmetic compiled differently.
- **A lambda inside a device accessor binds its fields first**: a host compiler
  inlines every one, a device compiler need not, and the Cartesian `stencil`'s
  lambda, capturing the mesh, made every cell copy it.

## One gradient for several variables

`grad!` on a matrix computes every column's gradient in one traversal of the
stencils, `G[cell, variable, direction]`. What fusing saves is geometry, so it
pays where a mesh computes its geometry and not where it reads it from arrays:
measured on 16 896 cells, four variables, the wide stencil, the octree spends
0.392 of 3.205 ms on geometry and fused is 1.6 times faster, the unstructured
grid 0.103 of 1.014 ms and fused is 0.8 times as fast, since the fused form reads
every column at each neighbour. So `computedGeometry(grid)` decides, false only
for the unstructured grid. Each chunk's right-hand sides go in one contiguous
arena block: accumulated straight into `G[c, v, d]`, which strides by the cell
count, the fused form took 38.1 ms against 13.2 ms for the per-variable calls on
66 560 octree cells; one block a chunk takes 7.3 ms. On a device the chunks'
blocks are interleaved instead, entry by entry (`scratchLayout`), so that the
work items of a warp, which hold neighbouring chunks, read and write one
stretch of memory. The slopes are the
per-variable form's bit for bit. The normal equations, a ``D \times D`` system
inverted in closed form, lose a squared condition number against a QR solve,
two to three on the example meshes, and agree with it to a few ulps.

Where the traversal is not fused, and for a scheme without a fused form, such
as the box's central differences, each chunk of cells takes the columns one
after another in one launch, each by the single-variable arithmetic
(`gradientAtCell`), so a serial host sweeps one column at a time; it reduces
only for a scheme that can fail (`gradientMayFail`). The limiters take every
variable in one launch too, each cell its variables in turn. No loop launches
a kernel a variable: on a device each launch costs a launch and allocates on
the host, and 53 species had doubled a step's launches. Serially the box's step
is 3% to 21% faster for it, its stencil found once a cell, and the
unstructured grid's 2% to 7% slower, its stencil a list read.

## Checking without a device

**`CheckedExec`** wraps a backend and records, per loop body, what it captures,
naming the first inadmissible field as a dotted path; unresolved calls in its
optimised IR; any computed `Symbol` or `String`; any float it widens, an `fpext`;
and its allocation. A capture is inadmissible if it is mutable, if its struct
names a container in its field type rather than as a parameter, or if it is a
struct of containers the launch does not convert, which each file registers
(`launchConverted!`). Its reach is one level: it reads the closure's own IR. A
device's launch rebuilds every registered struct from its fields by its type,
`T{P...}(fields...)`, which no host backend does, so a registered struct with
a constructor of its own states that one too: `CompositeTransport`, which had
only the constructor that finds its type, failed every device row of a
composite, and a unit test rebuilds each transport model so on the host
(`launchRebuild` in `test/unit/mixtureTransport.jl`).

**`MirrorExec`** with `mirrorArena(n)` runs on host memory wearing a type that is
not `Array`, so a body that captured host memory shows by its type.

**`deviceTransferable(T)`** holds for an `isbits` type, an array of `isbits`
elements, or a struct of those; `deviceFieldReads(f, argtypes)` reads an
accessor's optimised IR and returns every field it loads, transitively, so an
accessor that starts reading a `Dict` fails at the commit that adds it.
`test/scalaraudit.jl` lists where a solver phase indexes a solution array from
the host, every phase at zero. Its arrays are the run's storage, so a table the
run moves there is recorded too: `init` checks the problem on the host's tables
before it moves them, which its `init` phase holds at zero, where checking after
read 78 entries of a mechanism's fits from the host, a device's scalar index.
It also counts the copies between the host and the run's storage, and those of
a column of the state or more, each a transfer of the domain on a device: a
recycled inflow packs its plane's rows where the state is and copies only them
to the host, and copies back only its inflow faces' values, which
`unpackCells!` puts in their faces' rows, and a running average keeps its sums
in the run's storage, so both phases hold that count at zero.

## The device backend

`GPUExec` is the same three loop forms as KernelAbstractions kernels;
`@kernel` appears nowhere but `ext/ObliqueKAExt.jl`. The launch path is type-level:
`Adapt.adapt_structure` runs on every launch, so the parameter substitution is
the `@generated` `adaptedType`, tuples are rebuilt with `ntuple` over a `Val`,
since `map` over a tuple of more than 32 elements is neither inferred nor free,
and the group size is a type parameter.

**A device holds one copy of the mesh**, `grid.device`, a `DeviceMesh`: the
adapter, the host mesh it came from, the adapted copy, and its launch form, the
copy with every array already converted, since a launch converts each array a
kernel captures at about a microsecond each. `init` binds the backend to the
grid's copy (`bindDevice`), making one if the grid holds none; a hot routine's
`gridView(grid, exec)` remakes it when the domain's mesh changed
(`refreshDevice!`), so a regrid needs no call of its own. **The host waits where
the host reads**: only `reduceChunks` and the copies back synchronise, and the
direct MPI path waits for its own pack.

A solver that is host code is refused on a device by name (`deviceRefusal`), as
is `GhostCellWall`, whose stencil holds host arrays.

**A regrid is host code on a device too.** It reads a host copy of `U` and `V`
(`hostSolution`), and its exchanges, the halo's of the state and of the
decision's fields and a repartition's move of the new cells, pack on the host
with `SerialExec`. Their buffers cannot be the run's arena, which is the
device's, so they come from an arena of their own on the host (`hostArena`),
as large as the exchange's send and receive lists; where the run's arena is
the host's, as on KernelAbstractions' CPU backend, they come from it as
before. The new state goes back through `data.U`'s typed field, and the mesh's
copy follows the new mesh by itself, so a decomposed regrid on devices needs
nothing else.

## The float type

The workspace decides it, `Workspace(n; T)`, and `init` takes the problem in it
(`withFloatType`), converting the thermodynamics, the source and the diffusion
model, so a driver writes its numbers once and two runs of one problem differ
only in their workspace. What is not the problem's stays `Float64` and is
converted where it meets the state: the mesh's geometry, on which the uniform
tree's equality with the box rests; a condition and its relation, one grid
serving runs of two types; the cut geometry; the clock, a sum of steps that would
lose ``10^{-8}`` against 1 in `Float32`; the solvers' scalars; and the assembled
matrices, UMFPACK having no `Float32`. A `Float32` run agrees with `Float64` to
``10^{-7}`` to ``10^{-6}`` relative. What changes with the type: the singular
stencil test's threshold is the larger of ``10^{-10}`` and a hundred ulps, and
BiCGStab refuses a tolerance below an ulp of the state's type.
