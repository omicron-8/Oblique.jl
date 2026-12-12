# Adding a physics

```@meta
CurrentModule = Oblique
```

A finite-volume physics is a list of functions, not a supertype: a missing one
fails as a `MethodError` naming it, `no method matching rotation(::MyPhysics)`.
`src/physics/burgersEq.jl` is that list and nothing else, about a hundred lines,
and runs on every mesh, through a regrid, on a cut mesh, decomposed and on every
backend: it is the proof that the rest is generic, and the file to copy. A
physics needing a routine rewritten for it means the routine was not generic.

## What a physics states

Declared in `src/space/equationInterface.jl`, implemented in the physics's file:

| function | what it states |
|---|---|
| `nVars(physics)`, `nPrims(physics)` | the lengths of a cell's conserved and primitive vectors, constants of the type |
| `primitives(physics, u)` | the primitive vector from the conserved one, both `SmallVec`s |
| `rotation(physics)` | `RotatedFrame()` if the flux is rotationally invariant, so a one-dimensional flux along the face's normal serves; `GlobalFrame()` for a flux with a fixed direction, which then receives the normal as a last argument |
| `numericalFlux(flux, physics, uL, vL, uR, vR, aux)` | the flux through a face for each flux scheme it supports, in the face's frame |
| `physicalFlux(physics, u, v)` | one state's flux, which `RusanovFlux`, `CentralUpwindFlux`, `LaxFlux` and `Richtmyer` read |
| `waveSpeeds(physics, u, v)` | the smallest and largest eigenvalue of the flux's Jacobian, which the step and the central fluxes read |
| `getTimeStep(physics, U, V, grid, mask, cfl, exec)` | the CFL step, through `cellConvectiveStep`, the faces' sum of the wave speeds |
| `equationSignature(problem, scheme, T, dim)` | the name a restart records: the layout, the float type and every strategy, by name |

A `GlobalFrame` physics's `numericalFlux`, `physicalFlux` and `waveSpeeds` take
the face normal last. With `physicalFlux` and `waveSpeeds` stated, Rusanov's and
the central-upwind flux run with no more code.

**Optional, with safe defaults**: `sourceArray` and `sourceMembers` (no
source; a source member states `addSource!`, which adds its part to a stage's
source array the caller has zeroed, so members compose and one alone is what it
was), `admissibleState` (every face state usable), `constrainU!` (no bounds),
`characteristicProjection` and its basis (component by component),
`ductWallFlux` with `ductRefusal` (refused in a duct with a section),
`positivityStated` (the positivity limiter refused), `boundedPartials` (nothing
beside the density and the pressure kept non-negative), `velocityStated` (Ducros'
sensor refused), and a transport model's terms.

**Pointwise code is written for the physics type on `SmallVec` states**, whose
length is a compile-time constant, so nothing allocates and every index folds.
`loadState` and `storeState!` move one row of `U` for any physics. Build a state
from its parts with `vcat`, element by element, never by splatting a block of
scalars into a tuple: Julia's inference follows a splat of at most 32 elements,
and a wider state is then built on the heap at every face. Write the
flux in the state's float type: a `Float64` operand meets a `Float32` state by
converting to it, as Burgers' direction does with the face normal.

## What else a physics gives

- **A layout**, `layout(physics)`, naming the columns of `U` and `V`, so drivers
  and conditions never count them.
- **Conditions.** A linear condition states its `ghostRelation`, or the two-point
  `ghostCoefficients`, and every form, the explicit ghost, the matrix row and the
  matrix-free row, follows. A nonlinear one subtypes `GhostStateCondition` and
  states `ghostState(bd, physics, frame, uLocal, vLocal, t)`, the ghost in the
  boundary's frame, its first axis the inward normal. One that imposes its flux
  states `boundaryFlux`, and one that states what the transport term carries
  through its faces, as a slip wall and a modelled no-slip wall do,
  `evaluateTransportFlux!`. A condition that cannot serve the physics says so in
  `boundaryRefusal`, which `init` asks. `Zerograd` and `Periodic` serve every
  physics as they are.
- **Values each face's own.** A condition whose values differ from face to
  face and change between steps, as a recycled inflow's, holds them in an array
  with a row a face: a ghost-state condition answers `atFaceCondition(bd, grid,
  f)` with the plain condition it is at face f, from which the ghost is formed,
  and a linear one reads its row in its `ghostRelation` (`FaceValues` through
  `atFace`) and says `variesInTime(bd)`, so an operator that assembled its
  ghost rows' constants once takes them again each step. The array is in the
  run's storage, on a device the device's, so the host never reads it: where
  the host assembles a relation's form, its sources and weights, it evaluates
  `relationForm(bd)`, the same relation with values the host holds. The struct
  is registered with `launchConverted!` where it is defined, so a device's
  launch converts its array.
- **The float type.** `withFloatType(T, physics)` converts the physics's numbers
  to the run's type; a physics with none returns itself.
- **A refusal** for anything it cannot do, decided from its type and the mesh's,
  never from a rank's own cells.

## Adding the other parts

The same pattern serves every strategy:

- **A flux**: a singleton `<: FluxScheme` and a `numericalFlux` method for each
  physics it serves; a flux written from `physicalFlux` and `waveSpeeds` serves
  them all.
- **A reconstruction**: a type `<: Reconstruction` stating `buildsSlopes`, its
  reach (`stageReach`), and its stage; a refusal for the meshes it cannot run on.
- **An explicit scheme**: a type `<: ExplicitMarchingScheme` stating `haloDepth`,
  `computesGradient` and `init`, and an `advance!` written against `rhs!`, calling
  `stabilise!` and `constrainU!` after each update.
- **A gradient**: a type `<: GradientScheme` stating `gradientReach` and a
  `grad!` method; a least-squares variant can share `weightedOffset`.
- **A condition**: as above, immutable, its vectors `SmallVec`s whose lengths are
  type parameters, since the ghost loop is a kernel and a kernel argument may not
  name a `Vector` in its field type.
- **A mesh**: the device accessors on its mesh type, which the domain forwards,
  its boundary patches, and its partitioner; a face-based mesh shares the
  connectivity accessors written once for `FaceBasedGridView`.

## What to test

Each new part gets a testset in the file of its layer in `test/unit`, holding it
to a property rather than to a number: a uniform state exactly steady,
conservation to round-off, the design order on a smooth case, a threaded run bit
for bit (in `test/unit/execution.jl`, which holds every threaded run), a
decomposed run through `LoopbackComm` bit for bit, a restart that continues bit
for bit, and every loop body admissible under `CheckedExec`. A reference case in
`test/reference/cases.jl`, and an example with its measurements in its header,
complete it. [Testing](testing.md) describes the suites.
