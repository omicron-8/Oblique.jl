# Low-Mach flow

```@meta
CurrentModule = Oblique
```

```julia
physics = Oblique.LowMachNavierStokes(; dim, thermo, referencePressure = 101325.0,
                                        source = Oblique.NoSource(),
                                        transport = Oblique.Inviscid(),
                                        passiveScalars = 0, diffusivity = 0.0,
                                        Sct = 0.7, Prt = 0.9,
                                        force = Oblique.NoForce())
space   = Oblique.PressureVelocityFV(; convection = Oblique.Upwind(),
                                       scalarConvection = convection,
                                       gradient, faceGradient = Oblique.Uncorrected(),
                                       velocityCorrection = Oblique.CellGradient(),
                                       courant = Oblique.IsotropicCourant())
scheme  = Oblique.PIMPLE()
```

Low-Mach flow splits the pressure into a spatially uniform thermodynamic
pressure ``p_0(t)`` (starting at `referencePressure`, read back through
`thermodynamicPressure(integ)`) and a hydrodynamic pressure ``p`` that enforces
continuity without acoustic waves. The time step is limited by the fluid speed
rather than the sound speed, while density varies freely with temperature and
composition through `thermo` (`IdealGas`, `OneStepReacIdealGas` or
`IdealGasMixture`).

## State layout

`U` holds the primitive state `(u..., p, h, Y..., Z..., K...)`, where `h` is
the total enthalpy (`layout(physics).ih`, in J/kg), `Y` the composition mass
fractions (`L.iY`), `Z` any passive scalars (`L.iZ`) and `K` any subgrid model
scalars (`L.iK`). `V` repeats `U` and appends `rho` (`L.irho`) and `T`
(`L.iT`). A driver initializes velocity, hydrodynamic pressure, enthalpy
(`Oblique.enthalpy(thermo; T = ..., Y = ...)`), and any species or scalars,
then calls `Oblique.sync!(integ)`.

## Buoyancy and closed domains

- **Open domains** (carrying at least one `PressureOutlet`) keep ``p_0`` fixed
  at `referencePressure`.
- **Closed domains** (impermeable walls and/or periodic boundaries) update
  ``p_0(t)`` automatically each outer iteration from exact global mass
  conservation, and include ``dp_0/dt`` compression work in the enthalpy
  equation.
- **`Gravity(g)`** adds full variable-density buoyancy ``\rho g`` balanced face
  by face against the reduced pressure ``p_{\text{rgh}} = p - \rho (g \cdot x)``.
  Pair `Gravity` with `velocityCorrection = FaceReconstruction()` or
  `SymmetryPreserving()`; `CellGradient()` is refused at `init`.

## Boundaries

`LowMachNavierStokes` shares the pressure-velocity boundary conditions:

- `VelocityInlet(; velocity, temperature, Y = Float64[], Z = Float64[], K = Float64[], scalars = StatedValues())`:
  requires `temperature` (and `Y` for reacting gases). Pass
  `scalars = StatedFlux()` for Danckwerts total-flux inflow on premixed flames.
- `NoSlipWall(; velocity = nothing, temperature = nothing, model = ResolvedWall())`:
  adiabatic when `temperature === nothing`, isothermal at a number, and
  conducting through a notional solid at a `ConjugateWall`, its enthalpy taken
  again each step from the state ([A wall that conducts](boundaries.md#A-wall-that-conducts));
  supports `WallFunction()` for turbulent wall heat transfer and shear, at an
  adiabatic or an isothermal wall.
- `SlipWall()`, `PressureOutlet(; pressure = 0.0)`, `ConvectiveOutlet()`,
  `Periodic()`, `Zerograd()`.

## Continuity coupling and chemistry

`PIMPLE` runs up to `outerCorrectors` outer Picard passes coupling enthalpy,
species, equation-of-state density, momentum and `correctors` inner PISO
pressure-velocity corrections per step:

- `continuity = MassFluxContinuity()` (default): solves the pressure Poisson
  equation for conservative face mass fluxes ``\dot{m}_f = (\rho u)_f \cdot S_f``
  enforcing ``\partial\rho/\partial t + \nabla\cdot(\rho u) = 0`` directly.
- `continuity = DilatationContinuity(; clampFactor = 1.0)`: solves for
  volumetric face fluxes enforcing ``\nabla\cdot u = -(1/\rho) D\rho/Dt`` from
  the solved enthalpy and species material derivatives, eliminating velocity
  wiggles across sharp advected density contacts.
- **Reactions**: `OneStepReaction` is linearized point-implicitly in the
  species equation. Detailed `Kinetics` uses a forced constant-pressure
  reactor (`stiffIntegrator = Rodas5P()` by default) iterated inside the outer
  PIMPLE loop. Setting `chemistrySkipTolerance > 0` (for example `1e-6`) enables
  an explicit-rate fast path in cold or equilibrium cells.
