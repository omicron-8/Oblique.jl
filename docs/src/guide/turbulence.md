# Turbulence

```@meta
CurrentModule = Oblique
```

A turbulent run is a large-eddy simulation, a subgrid model standing for the
scales the mesh does not hold, or a direct one, the mesh holding them all.
Either needs a start that is already turbulent and statistics to read the run
by. [Subgrid models](../methods/subgrid.md) gives the models' equations and what
they measured, and `isotropic_turbulence_3D.jl` and `channel_3D.jl` run the two
cases they are judged on.

## Choosing a model

A model is a parameter of the stress: `NewtonianFluid(...; subgrid = ...)` for
compressible flow ([Compressible flow](compressible.md)) and
`IncompressibleNavierStokes(...; subgrid = ...)` under PISO
([Incompressible flow](incompressible.md)), the same models for both.

- **Measure a model on a space that adds little dissipation of its own**: the
  finite-difference space at order 6 with `KEEPFlux()`, or under PISO
  `Central()` convection with `velocityCorrection = SymmetryPreserving()`.
  Under upwind convection or a limiter the scheme's dissipation is of the
  model's size.
- **Decaying isotropic turbulence needs one**: without a model the energy piles
  up at the cutoff, five to thirteen times Comte-Bellot and Corrsin's. Under
  PISO the k-equation and the dynamic Smagorinsky model are the nearest, a
  model of the strain needing `Cs = 0.17` to `0.2`; at order 6 Vreman's and the
  Sigma model on a coarse mesh and WALE and the dynamic model on a finer one.
- **At a wall a model must vanish**: `Smagorinsky` and `KEquation`, which Oblique
  gives no wall damping, put an eddy viscosity of the molecular one's size
  against a wall, and a channel's mean velocity is half its own there. WALE,
  Vreman's, the Sigma model and the dynamic ones vanish there. In the channel
  at Re_tau 180 and 395 none of them improved on the run without a model on the
  meshes measured, and each came nearer it as the mesh was refined.
- **The dynamic models need no constant**, at 1.2 to 1.4 times a pointwise
  model's cost a step. Their coefficient is clipped at zero, which in the
  channel acts in a third of the cells. `DynamicSmagorinsky(average =
  LagrangianAverage())` averages it along the pathlines, two scalars of the
  state that may start at zero; under PISO convect them upwind,
  `scalarConvection = Upwind()`, which holds 7% of the channel's cells at zero
  where central convection holds 18%. It cuts the clipping and moves the
  channel's statistics little, and is nearer the decaying turbulence on a
  coarse mesh; under PISO a step costs 1.3 times the filter's average.

## The start

```julia
spectrum(k) = ...                                     # the energy per unit mass and wavenumber
field = Oblique.TurbulentVelocity(spectrum; lengths = [2pi, 2pi, 2pi], kmax = 32, seed = 1)
for c = 1:grid.nCells
  integ.U[c, 1:3] .= field(Oblique.cellCentroid(grid, c))
end
for interval = 1:5                                    # develop the phases, hold the spectrum
  Oblique.sync!(integ)
  Oblique.solve!(integ, integ.t + 0.1)
  Oblique.rescaleSpectrum!(grid, view(integ.U, :, 1:3), spectrum; kmax = 32)
end
coarser = Oblique.FourierField(grid, view(integ.U, :, 1:4); kmax = 16)   # coarser(x), on 32^3
```

A random field's phases hold no structure, so a run from it first makes the
structure while its spectrum drifts. Run for a while and rescaled after each
interval, it keeps its spectrum and takes the flow's structure. A run whose
scheme keeps a state between steps, as PISO's face flux, is better started
again from the rescaled field each interval, as `isotropic_turbulence_3D.jl`
does. `FourierField` carries the developed field to a coarser mesh of the same
box, which `rescaleSpectrum!` then holds to the spectrum there.

## Driving a channel

```julia
physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1 / 180,
                                         subgrid = Oblique.WALE(), force = Oblique.UniformForce((1.0, 0.0, 0.0)))
space   = Oblique.PressureVelocityFV(convection = Oblique.Central(), velocityCorrection = Oblique.SymmetryPreserving(),
                                 gradient = Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                                 courant = Oblique.FaceCourant())
```

A uniform force is the mean pressure gradient a channel between periodic ends
needs, and the walls' shear balances it: a force of one in the half height's
units makes the friction velocity one and `Re_tau = 1/nu`. A box graded to the
walls, `CartesianGrid(N, x0, x1; grading = (1, g, 1))`, puts a first cell of a
wall unit there, and `courant = FaceCourant()` steps by the time the flow takes
to cross those cells along them, five to nine times the isotropic measure's
step. The bulk velocity settles over about ten units of `h/u_tau`, longer from
a start far from it, so read the walls' mean shear over an average: at one the
flow is stationary.

## A wall model

A resolved wall needs its first cell at a wall unit, and so a mesh whose cells
near the wall grow in number as the Reynolds number squared. A wall model
takes the wall's shear and heat flux from the law of the wall at the first
cell instead, which may then lie tens of wall units out:

```julia
Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(model = Oblique.WallFunction()))
Oblique.setBC!(grid, :top, Oblique.NoSlipWall(temperature = 300.0,
                                      model = Oblique.WallFunction(law = Oblique.Spalding(),
                                                               thermal = Oblique.Kader())))
```

At each face the friction velocity is the law's for the velocity parallel to
the wall at the cell beside it, at the cell's distance from the wall:
`Spalding()`, `Reichardt()`, `LogLaw()` or `MixingLength()`, an equilibrium
layer's law with Kawai and Larsson's damped mixing length, nearer Lee and
Moser's channel than Spalding's (1.3% against 3.0%), and for a wall holding a
temperature `Kader()`'s thermal law or `MixingLength()`'s. `EquilibriumWall()`
solves that layer between the wall and the cell with the density and
viscosity varying across it, so in the compressible spaces viscous heating and
a cooled or heated wall's density change its shear and heat flux; it costs
some tens of microseconds a face a stage, the mixing-length law a few and
Spalding's a fraction of one. In the compressible spaces the wall states its faces'
shear and heat flux; under PISO it states its faces' viscosity in the momentum
operators, so the law is implicit there, and a buoyancy model's temperature
diffuses across a wall holding one by the thermal law. Where the first cell
lies in the viscous sublayer both are the resolved wall's. `surfaceLoads`
reads the modelled shear. The model is the wall's own: it runs with any
subgrid model in the flow and with none, which is wall-modelled implicit LES.
Attach it before `init`: under PISO a run made without one has operators that
hold a single viscosity, and refuses a modelled wall attached later. The laws,
the equilibrium layer and what they measured are in
[Wall models](../methods/wall-models.md).

`channel_wallmodel_3D.jl` runs the channel with a wall model from Re_tau 395
to 5200 on a uniform box whose first cell's centre is near y+ 50, the mesh
the outer layer's alone, and the compressible channel at Mach 1.5 between
walls holding their temperature, driven by `source = UniformForce(f)`.

## A recycled inflow

A spatially developing boundary layer needs turbulence entering it. A
`Recycling` callback takes the plane of cells at `station`, rescales its mean
and fluctuations to the inflow's thickness by the inner and outer laws of the
boundary layer, and states them at the inflow each step, so the layer makes its
own inflow (`boundary_layer_3D.jl`):

```julia
Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [U_inf, 0.0, 0.0]))   # replaced at the first step
rec   = Oblique.Recycling(station = 8.0, thickness = 1.0, average = 10.0, dir = "out", interval = 1000)
integ = Oblique.init(problem, scheme, grid; ws, control, callbacks = (rec, Oblique.Restart("out"; interval = 1000)))
```

The box's flow runs along x from `:left` over the wall `:bottom`, z spanwise.
`thickness` is the inflow's `delta_99` and `average` the time scale its mean
is taken over, a few `delta / U_inf` while the layer settles. At its first
step it replaces the inflow's `Inlet` or `VelocityInlet` by one holding each
face's own state; start the run from a field with the layer in it, and place
the station some thicknesses downstream but short of the outflow. A
continuation takes its mean back with `readRecycling!` after `readRestart!`.
`freestream = U_inf` holds the inflow's free stream at that speed, the plane's
velocities taken relative to its own free stream; without it the plane's free
stream is recycled as it is, and a drift of it between the inflow and the
plane comes back in. On a device the plane's rows are copied to the host each
step and the inflow's values back, the plane and not the domain.

## Statistics

A turbulent run starts from a random velocity field and is measured by its
spectrum and its averages over time:

```julia
field = Oblique.TurbulentVelocity(k -> E(k); lengths = [2pi, 2pi, 2pi], kmax = 16, seed = 1)
for c = 1:grid.nCells
  integ.U[c, 1:3] .= field(Oblique.cellCentroid(grid, c))
end

spectrum = Oblique.energySpectrum(grid, view(integ.U, :, 1:3))   # (k, E), a collective
Oblique.rescaleSpectrum!(grid, view(integ.U, :, 1:3), E; kmax = 16)  # each shell to E(k) dk
start = Oblique.FourierField(grid, view(integ.U, :, 1:4); kmax = 8)  # start(x) on another mesh

avg = Oblique.RunningAverage([Oblique.VelocityField()];
                             products = [(Oblique.VelocityField(), Oblique.VelocityField())],
                             start = 20.0, every = 10, dir = "out", interval = 500)
# give avg to init beside the other callbacks; after the run
uMean = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.VelocityField()))
reynolds = Oblique.evaluateField(integ, Oblique.CovarianceField(avg, Oblique.VelocityField(),
                                                                Oblique.VelocityField()))
```

- `TurbulentVelocity(spectrum; lengths, kmax, seed)` is a field free of
  divergence on a periodic box of sides `lengths`, a sum of the box's Fourier
  modes up to `kmax`, whose energy spectrum is `spectrum(k)`, the energy per
  unit mass and wavenumber. It is a function of position from a fixed
  generator, so every rank count builds the same field. Its cost is the cells
  times the modes.
- `energySpectrum(grid, W)` is the energy spectrum of the velocity in `W`'s
  columns on a periodic box, by shells of the box's smallest wavenumber,
  exact for a field of the box's modes; on a decomposed box every rank calls it.
- `rescaleSpectrum!(grid, W, spectrum; kmax)` rescales that velocity shell by
  shell, so each shell to `kmax` holds `spectrum(k) dk` and every shell beyond
  none, the phases and the mean flow kept. A field from `TurbulentVelocity`
  run for a while and rescaled after each interval keeps its spectrum while its
  phases take the flow's own structure, which a random field's lack:
  `isotropic_turbulence_3D.jl` starts every run that way.
- `FourierField(grid, W; kmax)` is the box's field as the sum of its modes up
  to `kmax`, a function of position, so a field developed on one mesh starts a
  run on another of the same box; with `kmax` half a coarser box's cells, the
  modes that box holds. Both are collectives on a decomposed box.
- `RunningAverage(fields; products, start, every, dir, interval)` is a callback
  averaging fields (or column integers as shorthand for `ConservedField`) and
  their products over time by the trapezoidal rule, sampling every `every`-th
  step from the first state at or after `start`, in every owned cell.
  `MeanField`, `RMSField`, `CovarianceField` and `FavreMeanField` form
  statistics on the backend (see [Fields and statistics](fields.md)), and
  `average(avg)` returns the full host matrix. With `dir` it writes its own
  file recording its fields' names beside the restart's every `interval` steps;
  a continuation reads it back with `readAverage!(avg, integ, dir, step)` after
  `readRestart!`. A mesh that regrids under it is refused. Its sums are kept in
  `Float64` where the state is, on a device in its memory, and a loop over the
  owned cells advances them.

