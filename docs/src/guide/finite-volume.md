# The finite-volume space

```@meta
CurrentModule = Oblique
```

```julia
space = Oblique.FiniteVolume(; flux, reconstruction, gradient,
                         reconstructVars = Oblique.ConservedVars(), faceGradient = Oblique.Uncorrected(),
                         boundary = Oblique.FaceBoundary(), positivity = Oblique.NoPositivityLimit(),
                         hybrid = Oblique.NoHybrid(), faceQuadrature = Oblique.FaceCentroid(),
                         doubleFlux = Oblique.NoDoubleFlux())
```

The state is each cell's average. A stage reconstructs a state on each side of
every face from the cells' averages, takes a flux between the two, and sums
each cell's face fluxes into its rate of change. The keywords choose each part.
Compressible flow, Burgers' equation and Burgers turbulence run on it.

## The face flux

| `flux` | what it is |
|---|---|
| `RoeFlux()` | Roe's approximate Riemann solver, with Harten and Hyman's entropy fix |
| `HLLCFlux()` | Toro, Spruce and Speares' HLLC, with Einfeldt's signal speeds |
| `HLLCLMFlux(; machLimit = 0.1)` | HLLC with its acoustic dissipation scaled away below a normal Mach number of `machLimit` (Fleischmann, Adami and Adams); a turbulent flow whose stream is above 0.1 takes a limit above its Mach number |
| `AUSMFlux()`, `AUSMPlusFlux()` | Liou and Steffen's AUSM and Liou's AUSM+ |
| `SLAU2Flux()` | Kitamura and Shima's SLAU2, for every Mach number |
| `RusanovFlux()` | the local Lax-Friedrichs flux, for every physics |
| `CentralUpwindFlux()` | Kurganov, Noelle and Petrova's central-upwind flux, for every physics |
| `LaxFlux()` | the classical Lax-Friedrichs flux |
| `KEEPFlux()`, `RanochaFlux()` | split forms that add no dissipation, for a flow the mesh resolves |
| `GodunovFlux()` | the exact flux of Burgers' equation |

Which to use, as measured on the examples:

- **Roe's flux** is accurate on smooth and viscous flow and resolves a contact
  exactly, but forms a carbuncle at a strong bow shock, decouples in Quirk's
  test and lets a reacting gas's composition reach its bounds. **HLLC** has
  Roe's accuracy and stays positive where Roe's flux does not, through a strong
  rarefaction and a jump from rest; it forms no carbuncle at the bow shock, but
  decouples in Quirk's test as Roe's flux does.
- **AUSM and AUSM+** are exact at a contact and AUSM+ at a standing shock; they
  form no carbuncle and sustain a rotating detonation, which only they do. AUSM+
  fails a hot driver gas at first order.
- **SLAU2** runs all of these, and its pressure error scales with the flow's own
  pressure variation, so it is the choice at low Mach number. It carries a slow
  odd-even mode at a strong planar shock, and fails a Mach 6 stream started
  everywhere at once past a body, which opens a vacuum behind it; start such a
  flow from rest through its inlet. The detonations and the flat plate run it.
- **HLLC-LM** cures HLLC's decoupling, but at low Mach number the explicit
  schemes need a CFL number of 0.27 or less to hold its pressure.
- **The central-upwind flux** holds a strong bow shock steady and symmetric and
  is the flux of OpenFOAM's `rhoCentralFoam`, but it spreads a contact and a
  boundary layer. **Rusanov's flux** spreads them more, and from rest it holds the
  bow shock only at half the others' CFL number. Neither solves a Riemann
  problem, so both run on every physics that states its flux and wave speeds.
- **The split fluxes**, `KEEPFlux` (Kuya, Totani and Kawai) and `RanochaFlux`
  (Ranocha, an ideal gas only), move no kinetic energy through their
  convective terms and keep a pressure equilibrium; `RanochaFlux` conserves the
  entropy too. Run them with `reconstruction = CellStates()` under `SSPRK3`, for
  a flow the mesh resolves, such as turbulence; a shock makes them ring, and
  the hybrid below gives such faces another flux.
- **`LaxFlux`** is stable to a CFL number of `sqrt(D)` in a gas at rest and
  `1/sqrt(D)` in a fast stream along an axis, and diffuses most. It is there for
  teaching.

The AUSM fluxes, the two HLLC fluxes, Rusanov's and the central-upwind flux
carry every scalar with the mass flux from the upwind side, which at first
order keeps a scalar within its bounds. `bow_shock_2D.jl` runs every upwind and
central flux at a Mach 6 bow shock.

## The reconstruction

| `reconstruction` | on | what it is |
|---|---|---|
| a limiter, the table below | every mesh; a 1D limiter along a line the box and a duct | second order: each face state its cell's value and a limited slope's or gradient's increment to the face |
| `CellStates()` | every mesh | no slope: every face takes its two cells' own states, at every stage |
| `WENOJS()`, `WENOZ()`, `TENO()` | the box, not graded | fifth-order weighted essentially non-oscillatory reconstruction, dimension by dimension |
| `CENO()`, `CWENOZ()` | every mesh in 2D and 3D | a quadratic that keeps each cell's average, fitted to the neighbours' averages in least squares |

**The limiters**: what each limits a cell `c`'s increment to its faces by,
the cells a face's state from `c` reads, and the meshes it runs on.

| limiter | limited by | a face's state from its cell `c` reads | on |
|---|---|---|---|
| `Minmod()`, `Superbee()`, `MC()`, `VanAlbada()`, `VanLeer()`, `Ospre()`, `Osher()`, `GenMinmod(theta)`, `Unlimited()`, the ratio `AlongLine()` by default | `psi` of the ratio of `c`'s two one-sided differences along the axis across the face, one slope for both of `c`'s faces on that axis | `c` and its two neighbours along that axis | the box, graded or not, and a 1D duct |
| the same with `ratio = UpwindGradient()`, as `VanLeer(ratio = UpwindGradient())` | `psi` of each face's own ratio, `r = 2 d . G_c / (u_D - u_c) - 1`, `G_c`'s increment to the face's centroid scaled by `2 psi(r) / (1 + r)` | `c`, the cell `D` across the face, and `c`'s gradient `G_c` over the ratio's own stencil, `c`'s face neighbours by default | every mesh |
| `BarthJespersen()` | the largest factor of `c`'s gradient that keeps `c`'s values at its vertices, in 1D its neighbours' centres, within the range of `c` and its wide neighbours | `c`, its wide neighbours, and `c`'s gradient over the `gradient`'s stencil | every mesh |
| `Venkatakrishnan(K)` | a smooth factor at the same points within the same range, sparing a smooth extremum more as `K` grows | the same | every mesh |
| either with `points = FaceCentroids()` | the same, at the centroids of `c`'s faces | the same | every mesh |
| either with `coefficient = k` | the same, the range widened by `1/k - 1` times its width on each side | the same | every mesh |
| `MultiDirectional(BarthJespersen(...))` | at each of the limiter's points in turn whose value passes the range, only the excess along the point's offset from `c` removed | the same | every mesh |

A cell beside a condition reads, under `FaceBoundary`, the cells on its own
side: along a line the two differences there; from the upwind gradient the
condition's ghost as the cell across that face, its gradient fitted with the
ghosts across its faces among its samples, without its components along a
zero gradient's normals; under a multidimensional limiter a range that holds
the ghost of every condition but an opening that answers at its faces, the
point on a condition's face read against it as a vertex there is. A cell any of
whose face states would be unusable is first order on all its faces; under
`CellBoundary` a cell beside a condition is first order, and a cut cell is
first order under either. Under PISO the table holds for `LinearUpwind`, a
face's one value from the cell upwind of its flux, with a range that holds
each condition face's value and with a 1D limiter along a line refused
([Incompressible flow](incompressible.md)).

**The 1D limiters** limit by a function of a ratio of differences, and where
the ratio comes from is the driver's statement, `ratio`, never the mesh's:

- `ratio = AlongLine()`, the default, so `VanLeer()` is
  `VanLeer(ratio = AlongLine())`: a face's value reads its cell and the cell's
  two neighbours along the axis across the face, the cell's slope the limited
  pair of its two one-sided differences, the same at both its faces, and
  neither side upstream. It needs a neighbour on each side along an axis, which
  only the box and a duct have; on an octree or an unstructured grid in 2D or
  3D the run is refused when it is built, by name, the message naming
  `ratio = UpwindGradient()`.
- `ratio = UpwindGradient()`: a face's value reads the cell it is taken from,
  the cell across the face and the first cell's gradient, which stands for the
  cell behind it, so it runs on every mesh. The gradient is the ratio's own,
  `UpwindGradient(gradient = ...)`, the face neighbours' least squares by
  default, and not the space's `gradient` (below).
  In the compressible space each of a face's two states is taken from its own
  cell, whatever the flow's direction, and each face of a cell has its own
  factor, so a cell keeps no slope: run it under `SSPRK3`, `SSPRK2`,
  `MUSCLMidpoint`, `LSRK3` or `LSRK4`, since `MUSCLHancock`, whose corrector
  reuses its predictor's slope, refuses it. The factor scales the gradient's
  increment to the face's centroid, so a linear field is reconstructed
  exactly at every face of every mesh. On the box the face neighbours'
  gradient is the central difference, and a run is the along-line run to
  round-off under every limiter but `Osher()`, which
  takes each face's own difference as its reference; it differs on a graded
  box, where the gradient is the stencil's fit, and beside a wall, whose mirror
  ghost is the cell across the face. Under PISO a face's one value is taken
  from the cell upwind of its flux, as
  `LinearUpwind(VanLeer(ratio = UpwindGradient()))` takes it
  ([Incompressible flow](incompressible.md)).

A driver moved from a box to a tree therefore does not change its scheme
without saying so. On a graded box's or a duct's uneven spacing a linear field
keeps its slope under each limiter along a line, and only `Minmod()` keeps
every face value between its cell's neighbours. Along a line `Osher()` limits
against the right difference, so a mirrored field is not reconstructed as its
mirror; from the upwind gradient it is. `Unlimited()` is the central
difference, or from the upwind gradient the gradient's own increment. PISO's
`LinearUpwind` takes a 1D limiter with `ratio = UpwindGradient()` alone, and
`Unlimited()`, its gradient unlimited.

**The ratio's gradient is its own.** `2 d . grad(u)_c - (u_D - u_c)` stands
for the difference behind `c`, which on a line the face neighbours' gradient,
the central difference, gives exactly; so `UpwindGradient()` reads
`LeastSquares(FaceNeighbours())` whatever the space's `gradient`, which a
driver usually states wide for Barth and Jespersen's limiter. A wider stencil's
gradient also averages the rows beside the cell's line: where that line is flat
behind the cell and the rows beside it cross a front, the ratio grants an
increment the line does not, and the cell overshoots. Such a run converges at
the same order but is not bounded: on Woodward and Colella's forward step it
failed at the step's corner within t = 0.03, and a dye in the lid-driven cavity
left its bounds by 3% to 6% under PISO. To compare it, state it:
`VanLeer(ratio = UpwindGradient(gradient = LeastSquares(WideNeighbours())))`.

**The multidimensional limiters** run on every mesh, and are the ones a refined
tree, an unstructured grid and a cut mesh need. Barth and Jespersen's limits
hardest and keeps every value within its neighbours'; Venkatakrishnan's is
smooth, with `K` setting how much a smooth extremum is spared. Both take
`points`, where the values are bounded, and `coefficient`, as OpenFOAM's
`cellLimited` takes them:

- `points = Vertices()`, the default, the cell's vertices, in 1D its neighbours'
  centres; or `points = FaceCentroids()`, its faces' centroids, where a flux at
  each face's centroid reads its states. A face's centroid lies nearer the cell
  than a vertex, so the bound limits less: on the isentropic vortex Barth and
  Jespersen's error at the faces' centroids is 12% below the vertices' at 64
  cells a side on the box, a refined tree and skewed quadrilaterals, and its
  largest error a third to two fifths lower at 128.
- `coefficient = 1.0`, the default, bounds by the neighbours' range itself; a
  smaller one, down to zero exclusive, widens it on each side by
  `1/coefficient - 1` times its width, OpenFOAM's coefficient.

`MultiDirectional(BarthJespersen(...))`, OpenFOAM's `cellMDLimited`, limits the
gradient direction by direction: at each point in turn whose value passes the
range, only the excess along the point's offset from the cell is removed, and
the rest of the gradient kept. The points are taken in the cell's order of its
faces or vertices, the same on every rank count. On the box its corrections
commute and a blast keeps its mirror symmetry to round-off; across a refined
tree's coarse-fine faces they depend on that order, and a blast there kept it
to 2e-11. It takes Barth and Jespersen's bound alone: Venkatakrishnan's smooth
factor, taken point by point, does not commute even on a box, and is refused.
A linear field is reconstructed exactly under Barth and Jespersen's bound at
either set of points, by one factor or by direction, on every mesh. The faces'
centroids limit least, and a shock may need the more: at the Mach 6 bow shock
of `bow_shock_2D.jl` one factor there holds the central-upwind flux's shock
symmetric to 3e-8 only and loses SLAU2's, where the vertices hold both and
`MultiDirectional` at the faces' centroids holds them to 4e-13 and 1e-6. Beside
a condition each keeps `FaceBoundary`'s rules below, the point on a condition's
face read against the envelope that holds the ghost, as a vertex on that face
is.

**`CellStates()`** is the first-order reconstruction at every stage, what a
central flux needs under a scheme of higher order in time. `MUSCLHancock`,
whose corrector reuses its predictor's slope, refuses it.

**The WENO family** is fifth order in 1D and, with one flux at each face's
centroid, second order in 2D and 3D, but several times nearer than a limited
MUSCL reconstruction at practical meshes. Run it under `SSPRK3`, `SSPRK2` or
`MUSCLMidpoint`. Beside a condition its stencil narrows to what fits. It reads
three cells along each side of a face, so its halo is three cells, and on a
periodic box it needs the box built to reach across its sides through a halo
([Meshes](meshes.md)). `WENOZ()` keeps fifth order where a smooth field's derivative
vanishes, which `WENOJS()` does not. `TENO(; cutoff = 1e-5)` keeps each
candidate stencil at its linear weight or drops it (Fu, Hu and Adams): where
the flow is resolved it is the linear fifth-order scheme, and where the mesh is
coarse for the flow it dissipates less than WENO-Z.

`projection = Characteristic()`, given to any of the three, reconstructs the
characteristic variables at each face, in the conserved variables: the
oscillations a component-wise WENO leaves at a contact and behind a shock are
gone, for 1.15 to 1.3 times the step's cost, and under `HLLCLMFlux` at low Mach
number it is the form that keeps the pressure bounded. A physics that states
no eigenvectors, such as `Burgers`, is reconstructed component by component.

**CENO and CWENOZ** fit a quadratic in each cell. `CENO(; fallback =
BarthJespersen(), stencil = WideNeighbours(), cutoff = 4000)` takes it where a
smoothness indicator passes for every variable and the limited `fallback`
elsewhere. `CWENOZ(; fallback, stencil, centralWeight = 0.85, power = 1)`
blends it, variable by variable, with a linear fit on each quadrant (octant
in 3D) about the cell, by nonlinear weights: near the quadratic where the field
is smooth, and near the fits that do not cross a discontinuity where it is
not. Both keep the fallback beside a boundary and on a cut cell. With one flux
at each face's centroid they stay second order, and lower the error: CWENOZ by
a fifth to a quarter against the limited fallback on a vortex, more than CENO
at every spacing. CWENOZ holds a Mach 6 bow shock steady and symmetric to
round-off; above `centralWeight = 0.9` the quadratic leaks into the shock.
`power = 2` keeps a front sharper and a barely resolved smooth field further
from the quadratic. A step costs 3 to 5 times the fallback's for CENO, 4 to 9
for CWENOZ. Both run under `SSPRK3`, `SSPRK2` or `MUSCLMidpoint`, not
`MUSCLHancock`, and in 2D and 3D only.

**`reconstructVars`** is what is reconstructed: `ConservedVars()`, the
default, or `PrimitiveVars()`, density, velocity, pressure and the scalars.
The primitive variables keep a strong shock's states physical more often:
`forward_step_2D.jl` needs them, the conserved ones taking a cell to a negative
pressure under Roe's flux, SLAU2 and AUSM+.

## Beside a boundary

**`boundary`** is how a cell beside a boundary face reconstructs.
`FaceBoundary()`, the default, gives it a one-sided slope, bounded by the
ghost of a wall or a zero gradient, extrapolates its state to the face, and has
an open boundary's condition answer to that state there. `CellBoundary()`
leaves the cell at first order, its condition answering to the cell's own
state. A steady flow from a reservoir converges at second order under both,
with a smaller error under `FaceBoundary()`. A cut cell reconstructs at first
order under either, and a `GhostCellWall` takes `CellBoundary()` alone.

## Positivity

**`positivity = PositivityLimiter()`** pulls each face flux toward Rusanov's
first-order flux by the least that keeps every cell's density and pressure
positive (Hu, Adams and Shu), with any reconstruction and flux, on every mesh.
It is for flows that open a near vacuum or reach strong expansions, such as
WENO in the conserved variables or a Mach 3 step. A face that needs nothing
keeps its flux bit for bit, so a smooth flow and an ordinary shock tube are
unchanged, and a step costs 1.1 to 1.2 times as much. It holds at CFL numbers
up to about 0.5, under which Rusanov's flux itself keeps a cell positive, and
under the strong-stability-preserving schemes; under `LSRK3` and `LSRK4` it
guarantees nothing. `Richtmyer` refuses it.

## The hybrid

**`hybrid = Hybrid(central = KEEPFlux(), sensor = Ducros())`** gives every face
the sensors pass the central flux of its two cells' own states, and leaves the
space's flux and reconstruction at the others and beside every condition.
`Ducros(; threshold = 0.95)` passes a face whose cells' compression is small
beside their vorticity; `sensor = (Ducros(), TENOSensor())` also asks that TENO
keep every candidate on both sides, on the box. Where the sensors pass every
face it is the split flux's run bit for bit. On decaying compressible
turbulence it kept the energy and the spectrum far nearer a finer run than
TENO or WENO-Z. Its central part is second order, so a flow whose smooth part
the mesh does not resolve is better served by TENO alone, and an inviscid
flow with an under-resolved vortical wake, such as the Mach 6 bow shock, is not
held by it. A step costs 1.1 to 1.5 times TENO's. `Richtmyer` refuses it.

## The face quadrature

`faceQuadrature = FaceCentroid()`, the default, takes one flux at each face's
centroid, which keeps the scheme second order whatever it reconstructs.
`GaussPoints()` takes the mean of the fluxes at two points of each face in 2D
and four in 3D, each between the two cells' quadratics there. With `CENO()` or
`CWENOZ()`, cell averages for the initial state and `SSPRK3`, a smooth flow
then converges at third order: a wave carried across a periodic box at 3.0
where the centroid's falls to 2.5, the isentropic vortex at 2.8 to 3.0. A step
costs 1.2 to 1.5 times the centroid's. Faces beside a boundary or a cut cell,
and the viscous terms, keep the centroid's flux. It is refused with any other
reconstruction.

## The double flux

**`doubleFlux = DoubleFlux(; jump = 0.1)`** holds a contact between gases of
different heat capacities at its pressure and velocity, which a conservative
scheme disturbs: argon at 300 K against nitrogen at 1200 K moved the pressure
10% to 24% under every flux, and the double flux keeps it to round-off. Each
cell's gas is frozen over a step at its state at the step's start, every face
flux is formed in each side's frozen gas, and at the step's end each cell takes
its gas's own energy at the pressure its frozen gas gives. The total energy is
then not conserved: one crossing of such a contact lost 3.1% of the internal
energy at second order on 100 cells and 0.7% on 800, and a detonation of the
one-step gas lost 0.2% and ran 0.3% behind. A face whose pressure jumps by
more than `jump` of the lower, a shock, takes the gas's own flux for both its
cells, which keep their energy; with `jump = Inf` a strong shock in a
thermally perfect gas stands in the wrong place. A second-order stage needs
`reconstructVars = PrimitiveVars()`. On a gas of one heat capacity it is the
conservative scheme to round-off.

## The gradient

`gradient` is the cell gradient a multidimensional limiter and the viscous
terms read:

- `LeastSquares(kind)`, a least-squares fit over the neighbours `kind`:
  `FaceNeighbours()`, `CornerNeighbours()` or `WideNeighbours()`, both. It is
  exact for a linear field on any mesh, refined and cut ones included, and is
  what the examples use, with `WideNeighbours()`.
- `WeightedLeastSquares(kind)` weights each neighbour by the inverse square of
  its distance, which holds a long thin cell's derivative across its short side
  against the field's curvature along its long one.
- `GreenGauss()`, from the faces' values, is exact only where each face's
  centroid lies midway between its two cells; at a refinement boundary it is
  wrong at every resolution.

`faceGradient` is the gradient at a face, which the viscous terms read:
`Uncorrected()`, the difference across the face, or `Corrected()`, which adds
the part the difference misses where the line between the two cells is not
normal to the face. A transport model needs `Corrected()`. On a box,
`CentralFace(4)` and `CentralFace(6)` are of fourth and sixth order.

## Defaults for a first run

A robust start for a compressible flow on any mesh:

```julia
space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
```

marched by `MUSCLHancock()` or `SSPRK3()` at a CFL number of 0.5. Add
`faceGradient = Oblique.Corrected()` for a viscous flow, use `SLAU2Flux()` at low
Mach number, and `AUSMPlusFlux()` or `CentralUpwindFlux()` at a strong bow
shock.

[The finite-volume method](../methods/finite-volume.md), [Face fluxes](../methods/fluxes.md) and [Reconstruction](../methods/reconstruction.md) derive these choices and give their measurements.
