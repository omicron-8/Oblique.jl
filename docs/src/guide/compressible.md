# Compressible flow

```@meta
CurrentModule = Oblique
```

## The physics

```julia
physics = Oblique.Euler(; dim, thermo, nScalars, passiveScalars = 0, source = Oblique.NoSource())
physics = Oblique.NavierStokes(; dim, thermo, transport, nScalars, passiveScalars = 0,
                           source = Oblique.NoSource())
```

[`NavierStokes`](@ref) is the compressible Navier-Stokes equations in 1D, 2D or
3D, and [`Euler`](@ref) the same physics with no transport model,
`transport = Inviscid()`. Both carry a block of transported scalars.

**The gas** is `thermo`:

- `IdealGas(; Cp, gamma)`, a calorically perfect gas: its heat capacity at
  constant pressure and its ratio of heat capacities.
- `OneStepReacIdealGas(; Cp_u, gamma_u, Cp_b, gamma_b, Q)`, a reacting gas that
  blends an unburnt and a burnt ideal gas through a progress variable `Y` from
  0, fresh, to 1, burnt, releasing the heat `Q` per kilogram. It needs one
  composition scalar, `nScalars = 1`, and a source,
  `source = OneStepReaction(; A, Ta)`, the rate `rho A exp(-Ta/T) (1 - Y)`.
- `IdealGasMixture(mech)`, the ideal mixture of a mechanism's species, each a
  thermally perfect gas of NASA's polynomials, read by `readCantera` or
  `readChemkin`. Its composition is every species' mass fraction, and its
  temperature is found from the energy by Newton's method. Frozen by itself, it
  reacts with `source = Kinetics(mech)`, the mechanism's reactions as Cantera
  computes their rates, explicit in each stage; the step is then limited by the
  fastest destruction a cell holds, which an explicit step's stability needs,
  and a reactor at rest, whose radicals are not yet there, is held to accuracy
  by `StepControl`'s `maxStep`. Split from the flow, the reaction sets no
  limit at all ([Reacting flow](chemistry.md)).

A channel between periodic ends is driven by a uniform force, the mean
pressure gradient its periodic pressure cannot hold, as the physics' source:
`source = UniformForce(f)`, `rho f` on the momentum and its work `rho f . u` on
the energy ([Turbulence](turbulence.md)). It takes the place of a reaction.

**The scalars** come in two kinds. `nScalars` is the composition, which the gas
reads: the reacting gas's progress variable or the mixture's species. A
mixture fixes it, its species' count by default and another refused; any other
gas has none unless stated. `passiveScalars` adds scalars after
it that only the flow carries, such as a tracer. The fluxes and the
reconstruction carry the whole block alike; the thermodynamics, the bounds on
the composition and the reaction read the composition alone. An inflow
condition states the passive scalars it carries in, `Z = [...]`.

**The transport model**, for `NavierStokes`, says what the stress and the heat
flux are:

- `NewtonianFluid(; law, Pr, bulk = 0.0, subgrid = NoSubgrid(), Prt = 0.9)`, a
  Newtonian fluid with Fourier's heat conduction, its conductivity
  `mu cp / Pr`. The viscosity law is `ConstantViscosity(mu)`,
  `Sutherland(; mu = 1.716e-5, Tref = 273.15, S = 110.4)` or
  `PowerLawViscosity(; mu, Tref, n = 0.7)`, `mu (T/Tref)^n`.
- `FickianDiffusion(; diffusivity, Sct = 0.7)`, Fick's law for every scalar,
  the composition carrying its enthalpy with it.
- `CompositeTransport(model, model, ...)`, several models added, such as
  viscosity beside species diffusion.

A mixture's own properties come from its species' molecular parameters, which
both mechanism readers take (a Chemkin transport file by `readChemkin(...;
transport = "tran.dat")`, a YAML species' `transport` entry), fitted as Cantera
fits them by `TransportFits(mech)`:

- `NewtonianFluid(; law = MixtureViscosity(fits), conduction =
  MixtureConductivity(fits))`, Wilke's viscosity and Mathur, Tondon and
  Saxena's conductivity of the mixture; a fluid states its conduction by `Pr`
  or by a law, one of the two.
- `MixtureAveraged(fits; Sct = 0.7)`, each species' diffusion at its
  mixture-averaged diffusivity, along its mole fraction's gradient with a
  correction velocity, each species carrying its enthalpy.
- `UnityLewis(fluid)` and `ConstantLewis(fluid, Le)`, every species at the
  fluid's thermal diffusivity, over its Lewis number `Le`, one for all or one
  a species.

```julia
mech  = Oblique.readCantera("h2o2.yaml")
fits  = Oblique.TransportFits(mech)
fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                           conduction = Oblique.MixtureConductivity(fits))
physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(mech),
                           transport = Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits)))
```

These take their values from each cell's state once a stage, a face taking its
two cells' mean; a law of the temperature alone is taken at the face.

A transport model needs a corrected face gradient, `faceGradient =
Corrected()` or on a box a `CentralFace`, and `init` refuses `Uncorrected()`.
Its viscous limit shortens the time step ([Time marching](marching.md)).

**A subgrid model**, for a large-eddy simulation, is the fluid's: it stands
for the scales the mesh does not hold by an eddy viscosity added to the
molecular one.

```julia
fluid = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72,
                           subgrid = Oblique.Smagorinsky(Cs = 0.17), Prt = 0.9)
```

- `Smagorinsky(; Cs = 0.17, filter = CubeRootVolume())`, the eddy viscosity
  `(Cs Delta)^2 sqrt(2 S:S)` from the strain rate. It acts in a laminar shear
  too, and does not fall to zero toward a wall.
- `WALE(; Cw = 0.325, filter)`, from the traceless symmetric part of the
  velocity gradient squared. It vanishes in a pure shear and falls as the cube
  of the distance to a wall.
- `Vreman(; c = 0.07, filter)`, algebraic in the first derivatives and the
  cheapest of the three that vanish in a pure shear; it falls with the
  distance to a wall.
- `Sigma(; Csigma = 1.35, filter)`, from the velocity gradient's singular
  values. It vanishes in a pure shear, in a rotation, in any flow of two
  dimensions and in an axisymmetric or isotropic expansion, such as the gas
  expanding behind a flame, and falls as the cube of the distance to a wall.
- `DynamicSmagorinsky(; CsMax = 0.5, filter, testFilter = FaceFilter(),
  average = FilterAverage())`, Smagorinsky's model with its coefficient
  `C = Cs^2` from the flow in each cell, by Germano's identity between the
  mesh and a test filter. It vanishes in a laminar parallel flow and needs no
  constant; the coefficient is clipped to `[0, CsMax^2]`.
- `KEquation(; Ck = 0.094, Ce = 1.048, sigmak = 1.0, filter)`, the eddy
  viscosity `Ck Delta sqrt(k)` from the subgrid kinetic energy `k`, a scalar of
  the state of its own, carried by the flow, produced by the resolved strain
  and dissipated as `Ce k^(3/2) / Delta`. Its isotropic stress `2 rho k / 3`
  acts beside the pressure, and what it takes from the resolved flow leaves the
  total energy, so `rho E + rho k` is conserved. It is kept non-negative.
- `DynamicKEquation(; CkMax = 0.5, CeMax = 5.0, sigmak, filter, testFilter)`,
  the k-equation with both coefficients from the flow in each cell by the test
  filter, with no average. `Ck` is clipped to `[0, CkMax]`, as the dynamic
  Smagorinsky coefficient is, so the subgrid energy hands none back to the
  resolved flow; `dynamicCoefficient(integ)` returns both before they are
  clipped, a column each.
- The filter width `Delta` is `CubeRootVolume()`, the root of the cell's
  volume, or `MaxSpacing()`, the cell's largest spacing, for cells much longer
  than wide.

Which is nearest depends on the mesh. On decaying isotropic turbulence at
order 6 Smagorinsky's best constant is 0.15 on `32^3` and 0.125 on `64^3`,
Vreman's and the Sigma model are the nearest on the coarser mesh, and WALE and
the dynamic model, which ease off as the flow is resolved, on the finer
([Subgrid models](../methods/subgrid.md)). [Turbulence](turbulence.md) says how to
start and measure a turbulent run.

Under `KEquation` the subgrid energy is the state's last column,
`layout(physics).irhoK` in `U` and `iK` in `V`, after the passive scalars. The
initial condition sets it with the rest, and every inflow condition states it,
as it states the passive scalars; a `NoSlipWall` holds it at zero:

```julia
fluid   = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72, subgrid = Oblique.KEquation())
physics = Oblique.NavierStokes(dim = 3, thermo = gas, transport = fluid)
Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, u, T, Float64[]; K = [k])
Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = p, density = rho, velocity = u, K = [k]))
```

Its source is the physics's second, beside a reaction, each adding its own
part.

The dynamic model's test filter is `FaceFilter(; ratio = nothing)`, a cell's
mean with its face neighbours, its width over `Delta` measured from its own
weights (2 in 2D and `sqrt(3)` in 3D on a box of cubes) unless `ratio` states
it. Its numerator and denominator are averaged over a cell and its neighbours
(`FilterAverage()`) or not (`NoAverage()`). `dynamicCoefficient(integ)` returns
each cell's coefficient before it is clipped, to see where and how often the
clipping acts:

```julia
C = Oblique.dynamicCoefficient(integ)
own = Oblique.ownedCells(integ.grid)
println("clipped at zero: ", count(<(0), C[own]) / length(own))
```

The eddy viscosity joins the viscosity in the stress, the conductivity over the
turbulent Prandtl number `Prt`, and, beside the fluid in a
`CompositeTransport`, the scalars' diffusion over `FickianDiffusion`'s turbulent
Schmidt number `Sct`. The face of a `NoSlipWall` carries none, so a wall's shear
is the molecular one and `surfaceLoads` reads it as before, unless the wall is
modelled ([Turbulence](turbulence.md)). The viscous limit of
the step counts it. `eddyViscosity(integ)` returns the field, for an output's
list:

```julia
output(integ, n) = Oblique.outputVTK(integ.grid, n, "out",
                                 [(var = Oblique.eddyViscosity(integ), name = "EddyViscosity[Pa s]")])
```

A model is measured on a scheme that adds little dissipation of its own, a split
flux under `CellStates()` or the finite-difference space; under an upwind flux
and a limiter the scheme's dissipation is of the model's size. It runs on every
mesh, decomposed and on a device, and a restart names it.

## The state

`layout(physics)` names the columns of the state:

| `U`, conserved | `V`, primitive |
|---|---|
| `irho`, the density | `iT`, the temperature |
| `irhou`, the momentum, a range of `dim` columns | `iu`, the velocity, a range |
| `irhoEt`, the total energy per unit volume | `iP`, the pressure |
| `irhoS`, the scalars times the density: | `iHt`, the total enthalpy |
| `irhoY`, the composition, then | `iu2`, the kinetic energy |
| `irhoZ`, the passive scalars, then | `iS`, `iY`, `iZ`, `iK`, the scalars |
| `irhoK`, a subgrid model's own | |

A driver sets `U`. For an ideal gas at rest at density `rho` and pressure `P`,
the total energy is `P / (gamma - 1)`; with a velocity `u`, add
`rho |u|^2 / 2`. `setConservedFromPrimitive!(physics, U, c, rho, u, T, Y)` sets
a cell from its density, velocity, temperature and composition for any gas, and
`composition(mech; X)` gives a mixture's mass fractions from its mole
fractions.

**A mixture's species sum to the density.** All of them are transported with
it, each on the mass flux, so the sum holds through every flux to round-off. A
reconstruction keeps neither the sum nor each partial density's sign at a face,
so a face's composition is normalised before its flux takes it, a negative
fraction taken as none, and a cell's partial density that goes negative is set
to none and the species rescaled to the density after each stage. A restart
names the gas by its species' count and a checksum of its tables.

## The spaces

A compressible flow is discretised by one of two spaces:

- [The finite-volume space](finite-volume.md), `FiniteVolume`, on every mesh: the state is
  the cells' averages, and each face takes a flux between states
  reconstructed on its two sides. It holds the face fluxes, the
  reconstructions, the gradients and the treatment at a boundary.
- [The finite-difference space](finite-difference.md), `PointValueFD`, on a box: the state is
  the values at the cell centres, differenced at order 2 to 8, for direct
  numerical simulation.

`shock_tube_1D.jl`, `blast_2D.jl` and `bow_shock_2D.jl` run inviscid flow;
`detonation_1D.jl` and `rotating_detonation_2D.jl` the reacting gas;
`flat_plate_2D.jl` and `cylinder_compressible_2D.jl` viscous flow;
`taylor_green_3D.jl` and `flame_turbulence_2D.jl` the finite-difference space.

[Face fluxes](../methods/fluxes.md) and [Transport terms](../methods/transport.md) derive the methods.
