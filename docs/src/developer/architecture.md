# Architecture

```@meta
CurrentModule = Oblique
```

## One module in layers

Everything is the module `Oblique`, in `src/Oblique.jl`, whose top section declares the
shared abstract types (`Grid`, `BoundaryCondition`, `Communicator`,
`ExecutionBackend`, `FluxScheme`, `MarchingScheme`, `LinearSolver`,
`GradientScheme`, `RefinementCriterion` and the rest). **A folder of `src` is a
layer**, and `Oblique.jl` includes the folders in this order:

| layer | holds |
|---|---|
| `utility` | `SmallVec`, `SmallMat`, the face frames; `CSRList`, Morton codes, box indexing; `SolverFailure` |
| `geometry` | the implicit bodies |
| `backends` | the arena; the loop forms and the host backends; the device checks; `GPUExec` |
| `parallel` | `CellType` and ownership; communicators, partitions, the halo, reductions; `MPIComm` |
| `solvers` | the linear solvers, GMRES, the multigrid, conjugate gradients |
| `meshes` | stencil kinds, masks, boundary groups; the domain; the box, the unstructured grid, meshes of blocks, OpenFOAM's meshes, the octree and their partitioners; classification, cut geometry and the embedding; mesh quality; `pictureToGrid` |
| `space` | the equation interface; limiters, gradients, conditions, reconstructions; the finite-volume, finite-difference, diffusion and pressure-velocity spaces; the incompressible operators |
| `physics` | compressible flow, its gases, transport models and conditions; diffusion; Burgers; incompressible flow and its conditions |
| `adaptation` | the regrid |
| `io` | VTK output, restart |
| `time` | the step control, the schemes, PISO, the integrator |

**Every dependency points down a layer**, and `test/unit/sourceTree.jl` checks
it: the first file to define a name owns it, and a reference to a name owned by
a later layer fails. A function a lower layer calls and a higher one implements
is declared in the lower one, so what a physics states, `nVars`, `primitives`,
`numericalFlux`, is declared in `space/equationInterface.jl` and implemented in
`physics`. A type sits where it is first needed; a property a lower layer asks of
a higher one's type is a trait declared low, as `deviceRefusal` is.

The layers are not submodules. One module keeps `Oblique.name` for every name and lets
any file add a method to any function, which is how a mesh, a physics or a
condition plugs in; measured, about 350 names would cross a module boundary and
the tests reach 371 internal names. `public.jl` marks the API with Julia's
`public` keyword, on Julia 1.11 or later; every public name has a docstring.

The three optional-package integrations live in package extensions under `ext/`:
`ObliqueKAExt.jl` (`KernelAbstractions`), `ObliqueMPIExt.jl` (`MPI`), and
`ObliquePNGExt.jl` (`PNGFiles`). They load automatically when a driver loads
the corresponding weak dependency, keeping the core package standard-library-only.

**Each file has a purpose that fits in a short phrase.** State redistribution,
a step's, is apart from the embedding that builds its neighbourhoods, the mesh's;
the ghost-cell wall is apart from the classification it reads.

## Strategies chosen by dispatch

Behaviour is selected by dispatch on types, never by symbols or switches:
`advance!(::MUSCLHancock, ...)` against `advance!(::EulerExplicit, ...)`,
`numericalFlux(::RoeFlux, ...)` against `numericalFlux(::AUSMFlux, ...)`. To add a
scheme, a flux, a limiter or a model, define a struct, usually a singleton,
subtyping the abstract type, and add methods. Code that branches on a
distinction dispatches on the abstract types, as on `ExplicitMarchingScheme` and
`ImplicitMarchingScheme`.

**A problem is the physics and its discretisation**, `Problem(physics, space)`,
immutable and `isbits`: what a loop body captures. It holds no backend and no run
control. A term on a physics is a model in the physics and its discretisation in
the space: the transport model says what the stress is, the space's face
gradient how it is formed. The parts are built with keywords, and `checkProblem`,
called by `init`, refuses a pairing that cannot run, naming it, as do
`checkGrid`, `checkBoundaries` and the device checks. A refusal is decided from
what every rank holds alike, so it needs no reduction and `init` stays free of
collectives.

**What a scheme must state has no default**: `haloDepth`, `computesGradient` and
`init` (its cache). A halo too shallow does not fail; it puts a seam in the
solution. So an undeclared scheme is refused by name rather than assumed safe.

## The run

One `Integrator` owns a run: the problem, the scheme, the step control, the grid,
the backend, the state (`U`, `V`, the arena and the scheme's cache), the
callbacks, the clock and the step count. A step is: sync; the stable step,
bounded by `maxStep` and shortened by the end policy; the scheme, through
`step!(scheme, integ)`, by default `advance!(scheme, data, grid, problem, exec,
dt, time)`; the state's bounds check; the clock; then the callbacks, on an empty
arena.

**A stage is one call of the residual**, `rhs!(F, S, U, V, t, dt, problem, grid,
ws, exec; fresh, order, slope, reuseSlope)`: exchange, primitives and conditions
(unless fresh), reconstruction, face flux, the hybrid, the positivity limiter,
the transport term, the gather and the source, whose members, a reaction and a
subgrid model's, read what the transport term took. `F` and `S` stay apart. Schemes
written against `rhs!` alone run every physics that has one; after each update a
scheme calls `stabilise!(space, ...)`, state redistribution for the finite
volumes, and `constrainU!`.

**What lives within a step comes from the arena; what lives between steps is in
the cache**. The `Workspace` is a bump allocator, one flat block, a
cursor and a depth: a caller takes a mark, allocates, and releases to the mark,
last taken first. Face states, slopes, stage arrays and Krylov vectors are arena
temporaries; only an implicit scheme's operator and solver state, PISO's face
flux and BDF2's previous level are kept. The arena costs the most live at once,
where one array per purpose costs the sum. `solve!` begins by releasing the arena
whole, so a failed run leaves its marks for `workspaceStat` and nothing else, and
a regrid, which resizes the arena, refuses a non-empty one. Nothing may hold a
view into the state across a `solve!`: a regrid replaces the arrays.

**Failures are records.** A per-cell loop records a `SolverFailure`, a value that
can leave a kernel, and keeps going; the host reduces the records with
`checkFailure` and every rank raises together. A lone `error()` in a loop, a
solve or a kernel is a hang under MPI. A time step that is not finite and
positive is raised at once: it is the result of a reduction, the same on every
rank. A Krylov solver decides a breakdown on the host from global inner
products, so it hands `checkFailure` the coefficient that broke and its value
as text, the same on every rank, and the error names them.

## Operators and solvers

An implicit step inverts an operator, and a global sparse matrix neither
distributes, no rank owning it, nor maps to a device. So an operator is applied,
not stored, and a solver knows nothing of meshes or physics. An operator states
`applyOperator!(y, x, op, ws)`, `y = Mx` on its own rows, refreshing `x`'s halo
first, so an apply is a synchronisation point; `operatorDiagonal`; `rowsOf`, the
ascending rows a solver may write or reduce over; `operatorGrid`, `operatorComm`
and `operatorExec`; and `recordSolve!`, where `solverIterations` reads. Optional
are a matrix-free `gaussSeidelSweep!`, `assembleOperator`, the two-point matrix
the factorising solvers and Gauss-Seidel read, and `assembleWideOperator`, the
whole one; an operator the multigrid serves states its terms
(`operatorTerms`, `operatorTermValues!`, `aggregationTermValues`,
`aggregationKeys`).

Solvers and preconditioners share `solve!(x, solver, cache, op, b, ws)`, so any
solver preconditions BiCGStab or stands alone. A caller that has just zeroed `x`
calls `solveFromZero!` instead, which is `solve!` but for a solver that can take
a zero start in closed form: `Jacobi`'s first sweep is `x = omega b / d`, with no
apply and no halo exchange. A solver is an immutable strategy;
its state is in its cache, from `init(solver)`, caches nesting as solvers do and
invalidated whole when the operator is rebuilt (`invalidate!`), which is how a
factorisation follows the step, the mesh and the conditions. Two predicates guard
the top-level solve: `appliesGivenOperator`, whether the answer is the system the
operator states, false by default so an undeclared solver is refused loudly, and
`assemblesWideSystem`, which `DeferredCorrection` refuses as its inner solver,
since `N` would be `M`. Every exit decision inside a solve reads a collective, and
a failure is recorded, not raised.

## Conventions

Functions are camelCase and types CamelCase; a function that modifies an
argument ends in `!`. Prefer readability over compactness, and do not extract
short methods unless they will be reused. Code comments are minimal, in the
present tense, and do not mention milestones. Every public
name has a docstring directly above its definition, in Markdown, citing a
method's source as `[Key](@cite)` from `docs/src/references.bib`; a new public
name gets a docstring and a line on an API page, or the documentation build
fails.
