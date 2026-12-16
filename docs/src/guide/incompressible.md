# Incompressible flow

```@meta
CurrentModule = Oblique
```

```julia
physics = Oblique.IncompressibleNavierStokes(; dim, density, viscosity, passiveScalars = 0,
                                         diffusivity = 0.0, buoyancy = Oblique.NoBuoyancy(),
                                         subgrid = Oblique.NoSubgrid(), Sct = 0.7, Prt = 0.9,
                                         force = Oblique.NoForce())
space   = Oblique.PressureVelocityFV(; convection = Oblique.Upwind(), scalarConvection = convection,
                                 gradient, faceGradient = Oblique.Uncorrected(),
                                 velocityCorrection = Oblique.CellGradient(),
                                 courant = Oblique.IsotropicCourant())
scheme  = Oblique.PISO()
```

The physics is a fluid of constant density and dynamic viscosity, carrying
passive scalars with their diffusivities in m²/s, one value for all of them or
a vector. Its `U`, which `V` repeats, is the velocity `iu`, the pressure `iP` in
pascals and the scalars `iZ`. A driver sets the velocity and the pressure; the
face flux is built from them at the first step.

## The space

**The convection** of the momentum, and of the scalars by `scalarConvection`:

| convection | what it is |
|---|---|
| `Upwind(; form)` | first order, the upwind cell's value |
| `LinearUpwind(limiter; form)` | second order: upwind in the matrix and, explicitly, the difference to a face value from the cell upwind of the face's flux and its gradient, limited by `BarthJespersen()` or `Venkatakrishnan(K)`, at the cell's vertices or its faces' centroids, or direction by direction by `MultiDirectional(BarthJespersen(...))`, by a 1D limiter whose ratio is that gradient, as `VanLeer(ratio = UpwindGradient())`, or `Unlimited()` |
| `Central(; form)` | second order with no dissipation of its own, the two cells' mean in the matrix, for a flow the mesh resolves; its rows stay diagonally dominant while a cell's faces' Courant number is below 1.5 under BDF2 and 1 under backward Euler |
| `WENOUpwind(weno; form)` | on the box, a WENO's face value from the upwind cell's line; on any mesh in 2D and 3D, with `CWENOZ()`, the mean over the face of the upwind cell's CWENOZ reconstruction |

`form = Advective()`, the default, keeps a uniform flow exactly uniform and a
convected field within its bounds whatever the flux's divergence;
`form = Conservative()` keeps the continuity term, so the convective fluxes
cancel between cells and a total changes only through the boundary. With an
exact pressure solve the two agree to round-off, and otherwise to its
tolerance.

**The limiter of `LinearUpwind`** limits the increment of a face's value from
the cell `U` upwind of the face's flux, as the compressible space's limiters
limit a face's state: the table of [The finite-volume space](finite-volume.md)
under PISO, which reads no line and reads each condition face's value.

| limiter | limited by | a face's value from `U` reads | on |
|---|---|---|---|
| `Unlimited()` | nothing: `U`'s gradient's increment to the face's centroid | `U` and `U`'s gradient over the `gradient`'s stencil | every mesh |
| `Minmod`, `Superbee`, `MC`, `VanAlbada`, `VanLeer`, `Ospre`, `Osher` or `GenMinmod(theta)`, each with `ratio = UpwindGradient()` | `psi` of the face's own ratio, `r = 2 d . G_U / (u_D - u_U) - 1`, `G_U`'s increment to the face's centroid scaled by `2 psi(r) / (1 + r)` | `U`, the cell `D` across the face, and `U`'s gradient `G_U` over the ratio's own stencil, `U`'s face neighbours by default | every mesh |
| the same along a line, their default `ratio = AlongLine()` | refused by name: this convection reads no line | | |
| `BarthJespersen()` | the largest factor of `U`'s gradient that keeps `U`'s values at its vertices, in 1D its neighbours' centres, within the range of `U`, its wide neighbours and the value at each of its faces to a condition | `U`, its wide neighbours, its condition faces' values and `U`'s gradient over the `gradient`'s stencil | every mesh |
| `Venkatakrishnan(K)` | a smooth factor at the same points within the same range, sparing a smooth extremum more as `K` grows | the same | every mesh |
| either with `points = FaceCentroids()` | the same, at the centroids of `U`'s faces | the same | every mesh |
| either with `coefficient = k` | the same, the range widened by `1/k - 1` times its width on each side | the same | every mesh |
| `MultiDirectional(BarthJespersen(...))` | at each of the limiter's points in turn whose value passes the range, only the excess along the point's offset from `U` removed | the same | every mesh |

Every mesh is every mesh PISO runs on: the box, graded or not, a tree, cut
cells, quadrilaterals and polyhedra. Under the upwind gradient a linear field
is exact at every face of every mesh. The cell across a condition's face is
its ghost, holding the value the condition states, and a cell beside a
condition, but a cut cell, fits its gradient with the ghosts across its faces
among its samples: fitted to the cells with a state of their own alone, a wall
cell's ratio toward the cell across from the wall is one whatever the flow,
and a dye in the cavity left its bounds by a fifth.

A condition face's value, in the multidimensional limiters' range, is the mean
of the cell and its ghost, the value the condition states there: an inflow's,
a wall's, or under a zero gradient the cell's own. It is not the ghost's own
value, which past the face can lie outside a scalar's bounds, as an inflow's
`2 Z_in - Z` does where the cell differs from `Z_in`. A cut cell's range is its
cells'. With the faces' values Kovasznay's flow is 9% to 22% nearer on the box
and 1% to 12% on a skewed grid, and the lid-driven cavity at 64² and Re 1000
22% and 34% nearer Botella and Peyret's solution in `u` and `v` under
`BarthJespersen()`, a cell below the lid now reaching the lid's speed; a
refined tree's error, which its coarse-fine faces hold, hardly moves. A dye
entering through an inflow stays within its bounds under backward Euler, where
with the ghosts' values it left them by 1.4% to 2.2%.

The ratio reads a gradient of its own, the face neighbours' by default,
`UpwindGradient(gradient = LeastSquares(FaceNeighbours()))`, not the space's
`gradient`: on a line it is the central difference the ratio's
`2 d . grad(u)_U` stands for. With it, a dye carried through the cavity at a
Courant number of one stays within its bounds to the solves' tolerance under
`Minmod` and `VanAlbada`, as under `BarthJespersen()`, within 4e-6 and 3e-5
of them under `VanLeer` with backward Euler and BDF2, and within 3e-3 under
`Superbee` and `MC`, which take up to twice the difference; on the wide
stencil's smoothed gradient, stated as
`UpwindGradient(gradient = LeastSquares(WideNeighbours()))`, it left them by 2%
to 6% under each. Kovasznay's
flow converges at second order under `VanLeer` on the box, a refined tree and a
skewed grid, its error 1.02 to 1.14 times `BarthJespersen()`'s, and the
lid-driven cavity at 128² and Re 1000 is as near Botella and Peyret's solution
as under the unlimited gradient, at the same cost a step.

With `Central()` convection the convective term moves no kinetic energy, but
PISO's pressure-velocity coupling still takes some out: 1.2% of an inviscid
Taylor-Green vortex's in ten time units on 64², falling at third order with the
mesh, or with `velocityCorrection = SymmetryPreserving()` in proportion to the
step. For a scalar with sharp fronts, `WENOUpwind(WENOZ())` on the box stays
within a few tenths of a per cent of its bounds, and `WENOUpwind(CWENOZ(power =
2))` on any mesh within about 1e-4, third order on a smooth scalar, at 1.5 to
1.7 times a linear-upwind step; `LinearUpwind(BarthJespersen())` keeps it within
its bounds.

**The face gradient**: on a mesh whose faces are not normal to the line between
their cells, a refined tree or an unstructured grid, use
`faceGradient = Corrected()`. The viscous term and the pressure equation then
carry the non-orthogonal correction, without which a skewed grid does not
converge.

**The velocity's correction** by the pressure:

- `CellGradient(gradient)`, the default, the pressure's cell gradient,
  `CellGradient(WeightedLeastSquares(WideNeighbours()))`: unweighted least
  squares let the velocity grow without bound in cells 20 to 35 times as long
  as wide. Its fit takes the faces where a condition states the pressure, a
  `PressureOutlet`'s, at their centroids.
- `FaceReconstruction()` takes the correction from the faces.
- `SymmetryPreserving()` is Trias et al.'s coupling: the cell correction is the
  transpose of the face interpolation, and the face flux takes no transient
  correction, so a flow the mesh resolves loses kinetic energy to the coupling
  only in proportion to the step. With `Central()` convection it is the choice
  for a resolved flow. Its steady answer depends a little on the step, which
  Choi's transient correction otherwise prevents.

## PISO

```julia
Oblique.PISO(; momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), norm = Oblique.ScaledMaxNorm()),
         pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                norm = Oblique.ScaledMaxNorm()),
         timeDerivative = Oblique.BackwardEuler(), correctors = 2, nonOrthogonalCorrectors = 1,
         momentumPredictor = true, pressureReference = 0.0)
```

A step predicts each velocity component with `momentumSolver`, then makes
`correctors` pressure corrections, each solving the pressure equation with
`pressureSolver`.

- **The default solvers** are both preconditioned by an algebraic multigrid,
  each to 1e-10: they take a handful of iterations whatever the mesh, run on a
  host, decomposed and on a device, and are 1.7 to 4.6 times cheaper a step
  than a direct pressure solve beside BiCGStab with Jacobi. A step then holds
  continuity to the solve's tolerance, not to round-off.
- `pressureSolver = DirectLU()` solves the pressure exactly, which holds a step
  to the scheme's own properties, such as the flux's divergence at round-off.
  On a host `momentumSolver = GaussSeidel(nSweeps = 4, symmetric = true)` is
  cheaper still, as the examples use. `DirectLU` refuses a decomposed grid and
  a device.
- Under `faceGradient = Corrected()` each correction solves the pressure
  `1 + nonOrthogonalCorrectors` times, or once with
  `pressureSolver = DirectLU(wide = true)`, which puts the correction in the
  matrix; `nonOrthogonalCorrectors` is then 0.
- Where no condition fixes the pressure's level, one cell is held at
  `pressureReference`.
- `timeDerivative = BDF2()` makes a step second order in time, on steps of
  varying size. Its first step, a step after a regrid, and one more than
  1 + √2 times the step before, are backward Euler's. For a steady answer the
  default is as good and cheaper.
- The step is the Courant condition, by the space's `courant`: `IsotropicCourant()`,
  the default, a cell's narrowest width over the fastest speed it or a face
  neighbour holds, or `FaceCourant()`, its faces' sum of the normal speed, as
  the compressible step sums its waves. On cells much longer than they are
  thin, in a flow along them, as in a channel or a boundary layer, the second
  allows a step several times as long. PISO's corrections are a splitting, so
  keep `cfl` below about one. A flow at rest everywhere has no Courant limit and
  needs `StepControl(maxStep = ...)` to start, and under `FaceCourant` so does a
  cavity whose lid moves along its own face.

[Linear solvers](linear-solvers.md) describes the solvers.

## Conditions

Its conditions are `NoSlipWall`, `SlipWall`, `VelocityInlet`, `PressureOutlet`,
`ConvectiveOutlet`, `Periodic` and `Zerograd`; any other is refused by name when
a run is built. `ConvectiveOutlet` is an outflow a wave leaves through, its
faces' values carried between steps and kept in a restart file; attach it before
`init`, which sizes the operators for it.
`VelocityInlet(velocity = x -> (u, v))` takes a velocity that varies over the
boundary, read at each face's centroid. [Boundary conditions](boundaries.md)
lists them with every other.

## Passive scalars

A dye or a concentration per unit mass is carried by the step's final flux and
solved after the pressure, with the momentum solver and its own convection
scheme. `Upwind()` and `LinearUpwind(BarthJespersen())` keep a scalar within its
bounds under backward Euler, and under BDF2 one the flow carries about, as a
dye through the cavity; BDF2's time derivative is not monotone, and a front
entering through an inflow at a Courant number of one left them on a channel
of 32 by 16 cells by 6e-3 under `Upwind()` and by 10% to 19% under linear
upwind. With the ratio's default gradient, the face neighbours', so do
`LinearUpwind(Minmod(ratio = UpwindGradient()))` and van Albada's limiter, van
Leer's within about 1e-4 of them; Barth and Jespersen's bound at the faces'
centroids, `points = FaceCentroids()`, and `MultiDirectional` limit less and
let a dye out by up to 1e-3 at a Courant number of one and 5e-4 at 0.5, and
`MultiDirectional` at the vertices on a refined tree, whose corrections at a
coarse-fine face depend on their order, a dye entering through an inflow by
14%; `form = Conservative()` keeps its total to round-off. A
`VelocityInlet` states every scalar it carries in,
`VelocityInlet(velocity = ..., Z = [1.0])`; the other conditions give them a
zero gradient.

## Buoyancy

```julia
buoyancy = Oblique.Boussinesq(; beta, Tref, gravity, temperature = 1, cp = nothing)
```

makes scalar number `temperature`, whose diffusivity is the thermal one,
`k/(rho cp)`, a temperature whose variations drive the flow with the force
`-rho beta (T - Tref) g`. The space must then take the cell velocity's
correction from its faces, `velocityCorrection = FaceReconstruction()` or
`SymmetryPreserving()`, which is what holds a stratified fluid at rest; a run
with the cell gradient is refused. `layout(physics).iT` is the temperature's
column, and the pressure column holds `p_rgh = p + rho beta (T - Tref) (g . x)`.
`NoSlipWall(temperature = Tw)` holds a wall's temperature; a wall that states
none is adiabatic. A wall that conducts through a notional solid,
`NoSlipWall(temperature = ConjugateWall(...))`, needs the temperature's
conductivity, `rho cp` times its diffusivity, so the heat capacity `cp`, in
J/(kg K) ([A wall that conducts](boundaries.md#A-wall-that-conducts)).

## A body force

```julia
force = Oblique.UniformForce([f, 0.0, 0.0])
```

is a force per unit volume, the same in every cell, in N/m³: the mean pressure
gradient that drives a channel between periodic ends, where the periodic
pressure cannot. It enters where the cell velocity's correction reads it, in
the momentum's explicit part under `CellGradient()` and as a face flux under
`FaceReconstruction()` or `SymmetryPreserving()`, so a fluid at rest under it
stays at rest with the pressure `f . x`. A constant force fixes the walls'
shear, and so a channel's friction Reynolds number.

## Subgrid models

```julia
physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1 / 1600,
                                         subgrid = Oblique.WALE())
```

makes it a large-eddy simulation. The models are the compressible flow's,
`Smagorinsky`, `WALE`, `Vreman`, `Sigma`, `DynamicSmagorinsky`, `KEquation` and
`DynamicKEquation`,
each with its filter width ([Compressible flow](compressible.md) describes them).
`KEquation`'s subgrid energy is a scalar after the passive ones,
`layout(physics).iK`, which a `VelocityInlet` states as `K` and a `NoSlipWall`
holds at zero; its production is explicit and its dissipation on the
operator's diagonal, and the pressure column then holds `p + 2 rho k / 3`. The eddy viscosity
`nu_t` joins the viscosity, `mu + rho nu_t` at each face, and each scalar's
diffusivity as `nu_t / Sct`, its turbulent Schmidt number, one value for all
or a vector like `diffusivity`, or as `nu_t / Prt` for a buoyancy model's
temperature. The face of a `NoSlipWall` carries none, so a wall's shear is the
molecular one, and `surfaceLoads` reads it as before, unless the wall is
modelled ([Turbulence](turbulence.md)). `eddyViscosity(integ)`
returns the field, `rho nu_t` in Pa s, for an output's list.

It is evaluated once a step, from the step's start, and under `BDF2()`
extrapolated to the new level, which keeps the step second order in time. The
part of the stress a varying viscosity adds, `div(rho nu_t (grad u)^T)`, is
explicit, as the non-orthogonal correction is.

A model is measured on a coupling that adds little dissipation of its own,
`Central()` convection with `velocityCorrection = SymmetryPreserving()`; under
upwind convection or a limiter the scheme's dissipation is of the model's size.
On the Taylor-Green vortex at Re 1600 WALE and the dynamic model act least
on the laminar vortex and are the nearest models to the spectral dissipation
rate, though no model is nearer than the run without one, and no run, with a
model or without, reaches its peak at this second order (`taylor_green_3D.jl`'s
study). On decaying
isotropic turbulence the second-order gradient sees little of the shortest
waves, so a model of the strain acts too little and Smagorinsky's needs
`Cs = 0.17` to `0.2`; `KEquation`, whose eddy viscosity reads no strain, and
`DynamicSmagorinsky`, whose coefficient comes out at about that, are the
nearest ([Subgrid models](../methods/subgrid.md)). In a turbulent channel
at `Re_tau` 180 and 395 no model improves on the run without one on these
meshes, and Smagorinsky's model, which Oblique gives no wall damping, puts an eddy
viscosity of the molecular one's size against the wall and fails there.
On a skewed grid the explicit non-orthogonal correction bounds a cell's
diffusion number, its kinematic viscosity times the step over its size squared,
at about one, with or without a model. A pointwise model's eddy viscosity is
`(C Delta)^2` times a velocity gradient, so at a Courant number of one its
diffusion number is of the order of `C^2`, a few hundredths.

## On cut cells, adaptive and parallel

PISO runs on cut cells: embed a body with `redistribute = false`, put
`NoSlipWall` or `SlipWall` on it, and read its force with
`surfaceLoads(integ, :name).force`. The default solvers measure their
residuals in `ScaledMaxNorm()`, which a cut cell with very little fluid needs;
keep it when choosing another Krylov solver.
An octree regrids as for any physics: the face flux is built again on the new
mesh from the remapped velocity. It runs threaded, decomposed and on a device,
and with `Jacobi` for both solves a decomposed run gives the serial answer bit
for bit. A restart carries the face flux beside the solution, and under BDF2 the
previous level, and a `ConvectiveOutlet`'s faces' values.

`lid_cavity_2D.jl`, `cylinder_incompressible_2D.jl`, `backward_step_2D.jl`,
`heated_cavity_2D.jl` and the two spheres run it.

[Incompressible flow](../methods/incompressible.md) derives the scheme.
