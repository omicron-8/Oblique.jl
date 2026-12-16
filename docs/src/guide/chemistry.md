# Reacting flow

```@meta
CurrentModule = Oblique
```

A reacting flow is compressible flow whose gas is a mechanism's mixture and
whose source is its reactions. This page goes through a run of one; the gas,
the transport models and the spaces are in [Compressible flow](compressible.md),
the methods and what they were checked against in
[Reacting mixtures](../methods/chemistry.md).

## The mechanism

```julia
mech = Oblique.readCantera("li2003.yaml")                       # Cantera's YAML
mech = Oblique.readChemkin("smooke.inp"; thermo = "thermo.dat", transport = "tran.dat")
```

A `Mechanism` holds the elements, the species with their NASA polynomials,
the reactions and the species' transport parameters where the file states
them. `thermo` and `transport` name files beside the input file, and an input
file with its thermodynamics inline needs no `thermo`. A file the mechanism
does not balance, or an unmarked duplicate, is refused by name.
`speciesIndex(mech, "OH")` is a species' place among them.

## The physics

```julia
gas     = Oblique.IdealGasMixture(mech)
physics = Oblique.Euler(dim = 2, thermo = gas, source = Oblique.Kinetics(mech))

fits    = Oblique.TransportFits(mech)
fluid   = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                             conduction = Oblique.MixtureConductivity(fits))
physics = Oblique.NavierStokes(dim = 1, thermo = gas, source = Oblique.Kinetics(mech),
                           transport = Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits)))
```

Every species is in the state with the density: the mixture's `nScalars` is
its species' count, which the physics takes from it. Without `source` the
mixture is frozen. A flame's transport is the fluid's viscosity and conduction
beside the species' diffusion, mixture-averaged, at unity Lewis numbers
(`UnityLewis(fluid)`) or at stated ones (`ConstantLewis(fluid, Le)`), with the
light species' Soret effect from `ThermalDiffusionRatios(mech)` as
`MixtureAveraged(fits; soret = ...)` or `ConstantLewis(fluid, Le; soret = ...)`.

## The state

```julia
Y = Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
L = Oblique.layout(physics)
for c = 1:grid.nCells
  T   = 1100.0
  rho = 101325.0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T)
  Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], T, Y)
end
Oblique.sync!(integ)
```

`composition(mech; X)` gives the mass fractions of a composition stated by
mole (`Y = ...` by mass), every species not named zero.
`setConservedFromPrimitive!` writes a cell from its density, velocity,
temperature and mass fractions, its energy the mixture's at that temperature.
The partial densities are `U[:, L.irhoY]`; after a sync `V[:, L.iT]` is the
temperature and `V[:, L.iY]` the mass fractions.

An inflow states the composition it carries in: `Inlet(...; Y)`,
`TotalPressure(...; Y)` and `NonReflectingInlet(...; Y)` impose it on inflow
and extrapolate it on outflow ([Boundary conditions](boundaries.md)). By
default each species' whole flux is stated, the face's mass flux times its
mass fraction, so a species diffusing upstream from a flame stays in the
domain however near the inlet stands (`StatedFlux`, the default; `StatedValues`
holds the values at the faces).

## The step

The reaction can be integrated in two ways.

**Explicit in each stage**: any explicit scheme, `SSPRK3()` or `MUSCLHancock()`,
takes the kinetics as the source of each stage, and the step is limited by
the chemistry, the least over the cells of each species' concentration over
its rate of destruction, joined with the flow's limit. A gas at rest whose
radicals are not yet there sets no chemical limit, so give it `maxStep`. Through
an ignition the chemical limit falls tens to hundreds of times below the flow's.

**Split from the flow**: Strang's splitting, half a step of each cell's
reaction, the inner scheme's step of the flow without it, and the other half.

```julia
scheme = Oblique.Strang(Oblique.SSPRK3())                                   # Rodas5P
scheme = Oblique.Strang(Oblique.SSPRK3(); integrator = Oblique.Rodas5P(rtol = 1e-8))
scheme = Oblique.Strang(Oblique.SSPRK3(); integrator = Oblique.AlphaQSS())
```

Each cell is integrated as a constant-volume adiabatic reactor by the stiff
`integrator`, its density and energy kept exactly, so the step is the flow's.
The integrators are `Rodas5P()`, the default, `Rodas4()`, `ROS34PW2()`,
`SEULEX()` and `LinearlyImplicitEuler()`, each with `rtol` (1e-6), `atol`
(1e-12 mol/m^3) and `maxSteps`; and `AlphaQSS()`, Mott, Oran and van Leer's
quasi-steady-state method, which needs no Jacobian, at `rtol = 1e-3`. On a host
Rodas5P is the cheapest accurate one; on a device alpha-QSS takes a quarter of
Rodas5P's flame step on GRI-Mech 3.0 ([Diffusion and linear
solvers](../methods/solvers.md)). Each cell's last substep starts its next half
step; a restart writes it and a regrid starts it afresh. A cell the integrator
cannot finish fails the step on every rank together.

## The space

The finite volumes and the finite-difference space both serve a mixture. The
examples reconstruct the primitive variables:

```julia
space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                         faceGradient = Oblique.Corrected(),
                         reconstructVars = Oblique.PrimitiveVars(),
                         positivity = Oblique.PositivityLimiter())
space = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())
```

`positivity = PositivityLimiter()` keeps every partial density non-negative,
as it keeps the density and the pressure; a negative one a stage leaves is
otherwise clamped. A contact between gases of unlike heat capacities, which
the conservative scheme smears into a pressure oscillation, is held by
`doubleFlux = DoubleFlux()` ([The finite-volume space](finite-volume.md)).

## On a device and decomposed

A reacting run is decomposed, threaded and run on a device as any other: the
mixture's and the kinetics' tables are moved into the workspace's storage by
`init`. On a device each cell's chemistry is a chunked loop, from eight cells a
thread to one as the workspace has room for each thread's work arrays, and
where the cells times the species reach about two million, its cells in order
of their last substep; at a million hydrogen cells a GH200 integrated a cell
in 198 ns under Rodas5P, against 524 on 72 of its host's threads. A workspace
sized as the examples size theirs, `(200 + 40N)` numbers a cell or face for
`N` species, has room for one cell a thread under Li et al.'s hydrogen and
under alpha-QSS, and for one and a half under GRI-Mech 3.0 and Rodas5P, whose
work arrays take 54 kB a cell. A restart names the mechanism by its tables'
checksum, so a file is read only by a run of the same mechanism.

Decomposed, the ranks share each half's reaction: a rank whose cells took the
most substeps in the same half a step before sends some of them to a rank whose
cells took the fewest, which integrates them and sends them back, while the
mesh keeps its partition. The answer is the same whichever rank integrates a
cell. It is the default; `sharing` chooses:

```julia
scheme = Oblique.Strang(Oblique.SSPRK3())                                          # ShareCells()
scheme = Oblique.Strang(Oblique.SSPRK3(); sharing = Oblique.ShareCells(tolerance = 0.1))
scheme = Oblique.Strang(Oblique.SSPRK3(); sharing = Oblique.KeepCells())           # each rank its own
```

The ranks share only where the largest predicted load exceeds the mean by more
than `tolerance`. On a cellular detonation on four ranks it shortened a step
by 18%, from 81% of a balanced one to within 1% of it; a flame whose every cell
takes a substep a half shares nothing. `PIMPLE` takes the same keyword for its isobaric reactor.

## Examples

- `premixed_flame_1D.jl`: hydrogen and methane flames against Cantera's.
- `thermodiffusive_2D.jl`: the thermodiffusive instability of a lean hydrogen
  flame, the species at constant Lewis numbers with the Soret effect.
- `detonation_hydrogen_1D.jl` and `detonation_cells_2D.jl`: a detonation of
  detailed chemistry and its cells, on Li et al.'s mechanism or Oran et al.'s.
