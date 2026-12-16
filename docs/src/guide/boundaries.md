# Boundary conditions

```@meta
CurrentModule = Oblique
```

```julia
Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [100.0, 0.0]))
```

A condition is a value attached to a boundary group by `setBC!(grid, name,
condition)`. Every group needs one: a group left without is refused, naming
it, when its ghosts are first filled. To change a condition, attach a new value;
a field changed on the attached one is not seen. A condition that does not
serve the run's physics is refused by name when the run is built.

## The conditions

| condition | physics | what it holds |
|---|---|---|
| `SlipWall()` | flow | no flow through the wall, imposed on the face flux; no shear and no heat with a transport model |
| `NoSlipWall(; velocity = nothing, temperature = nothing, model = ResolvedWall())` | viscous and incompressible flow | the fluid moves with the wall, at rest unless `velocity` is given; adiabatic unless `temperature` is, a number or a `ConjugateWall`; its shear and heat flux from the law of the wall with `model = WallFunction()`, or from an equilibrium layer with `model = EquilibriumWall()` ([Turbulence](turbulence.md)) |
| `Inlet(; pressure, density, velocity, Y, Z)` | compressible | an inflow of a known state |
| `Outlet(; pressure)` | compressible | an outflow; the pressure is held where the outflow is subsonic |
| `Pressure(; pressure, density, velocity, Y, Z)` | compressible | an opening whose direction of flow is part of the solution |
| `TotalPressure(; totalPressure, totalTemperature, velocity, Y, Z)` | compressible | an inflow from a reservoir, `velocity` its direction |
| `NonReflectingOutlet(; pressure, length, sigma = 0.25, beta = nothing)` | compressible | an outflow that lets waves leave, its pressure drawn to `pressure` |
| `NonReflectingInlet(; velocity, temperature, length, sigma = 0.25, Y, Z)` | compressible | an inflow that lets waves leave, its velocity, temperature and scalars drawn to these |
| `VelocityInlet(; velocity, Z)` | incompressible | an inflow at a known velocity, carrying the passive scalars `Z` |
| `PressureOutlet(; pressure)` | incompressible | an outflow at a known pressure |
| `ConvectiveOutlet(; pressure = nothing, speed = nothing)` | incompressible | an outflow a vortex or a wake leaves through, carried out at `speed` or each face's own; its pressure free and its outflow balanced, or held at `pressure` |
| `Zerograd()` | all | a copy of the cell beside the boundary; for heat, an insulated boundary |
| `Periodic()` | all | a periodic box's paired sides, which the box gives them |
| `FixedValue(value)` | one variable | a held value, such as a temperature |
| `FixedFlux(; qdot)` | heat | a heat flux into the domain, in W/m² |
| `HeatTranCoef(; h, T_ambient)` | heat | convective transfer to surroundings at `T_ambient`, the coefficient `h` in W/(m² K) |
| `ConjugateWall(; thickness, conductivity, temperature)` or `(; thickness, conductivity, h, farField)` | heat, and a flow's `NoSlipWall(temperature = ...)` | conduction through a notional solid of `thickness` in m and `conductivity` in W/(m K), its far side held at `temperature` or open to a far field at `farField` through `h` in W/(m² K) |

`Y` is an inflow's composition and `Z` its passive scalars; an inflow states
every passive scalar it carries in.

## A wall that conducts

`ConjugateWall` stands for a solid the mesh does not hold: a wall of a known
thickness and conductivity, on whose far side the temperature is held or a
far field takes the heat through a coefficient. The solid stores no heat, so
at each face the heat the fluid conducts to the wall is the heat the solid
passes on, and the wall's temperature settles between the cell's and the far
side's by the ratio of the two resistances
([Boundary conditions](../methods/boundaries.md#A-wall-that-conducts)). Thin or
conductive, it is the far side's temperature; thick or insulating, it is the
fluid's, nearly adiabatic.

```julia
# A 3 mm steel plate, its far side cooled by still air at 293 K.
steel = Oblique.ConjugateWall(thickness = 3e-3, conductivity = 16.0, h = 10.0, farField = 293.0)
Oblique.setBC!(grid, :outer, steel)                                  # heat conduction
Oblique.setBC!(grid, :wall, Oblique.NoSlipWall(temperature = steel)) # a flow
```

It serves heat conduction, compressible flow, under a resolved wall or either
wall model, low-Mach flow under a resolved wall, and an incompressible flow's
Boussinesq temperature, whose conductivity `rho cp` times its diffusivity
needs the heat capacity, `Boussinesq(; cp)`. A velocity is a vector, and
`VelocityInlet`'s may be a function of position, read at each face's centroid.

## Choosing an opening

A compressible boundary imposes the characteristic waves that enter the
domain, and takes the ones that leave from the inside.

- **`Inlet` and `Outlet` fix the branch in advance**: a supersonic or subsonic
  inflow, a subsonic or supersonic outflow. Tangential velocity is imposed
  where it enters and taken from the inside where it leaves.
- **`Pressure` decides each step**, from the sign of the normal velocity at
  each face, what to impose: nothing at a supersonic outflow, the pressure at a
  subsonic one, all but the normal velocity at a subsonic inflow, everything at
  a supersonic one. Use it where the flow direction at a plane is part of the
  solution.
- **`TotalPressure` where a wall starts at the inflow plane.** `Inlet` holds the
  velocity at every point of the plane, the one against the wall included, and
  drives gas into the leading edge: on the flat plate the drag was 28% high.
  A reservoir's total pressure and temperature leave the speed at the plane to
  the solution, and the drag fell within 1% of Imai's value.
- **`NonReflectingOutlet` and `NonReflectingInlet` where a wave must leave.**
  `Outlet` and `Inlet` hold their values at the boundary, and so reflect nine
  tenths of an acoustic pulse. The non-reflecting conditions, after Poinsot
  and Lele, hold them only on average: each entering wave is relaxed toward the
  target at the rate `sigma (1 - M^2) c / length`, `length` the domain's along
  the flow and `M` the normal Mach number. A pulse then leaves a hundredth of
  itself behind at the default `sigma`, two ten-thousandths at `sigma = 0`, where
  the mean is no longer held at all. The outlet carries the transverse terms of
  a vortex or a flame crossing it, a share `1 - beta` of them, `beta` the local
  normal Mach number unless given; `beta = 1` is Poinsot and Lele's LODI. Under
  a flux with no dissipation, the finite-difference space's split form above
  order 2, those terms grow a transverse disturbance at the outlet: there take
  `PointValueFD(...; closure = RiemannClosure(HLLCFlux()))` or `beta = 1`
  ([The finite-difference space](finite-difference.md)).
- **An inflow states the whole flux of the scalars it carries in.** `Inlet`,
  `Pressure` where the flow enters, `TotalPressure` and `NonReflectingInlet`
  take `scalars = StatedFlux()` by default: each composition and passive
  scalar's flux through a face the flow enters is the face's mass flux times
  its stated value, Danckwerts' condition, as Cantera's inlet states it, so a
  species diffusing upstream stays in the domain and the elements entering are
  the stream's wherever the inlet stands. `scalars = StatedValues()` holds the
  values at the faces instead, and a species diffusing upstream leaves through
  the inlet: a rich methane flame whose inlet stood 2 mm upstream, inside the
  tail of the hydrogen it makes, lost 0.7% of its hydrogen so and burnt 0.9%
  fast, where the stated flux holds it within 0.02% of the flame with its inlet
  6 mm away. With nothing diffusing the two are one.

```julia
Oblique.setBC!(grid, :left,  Oblique.NonReflectingInlet(velocity = [30.0, 0.0], temperature = 300.0, length = 1.0))
Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = 1.0))
```

An incompressible flow takes a `VelocityInlet` upstream and a `PressureOutlet`
or a `ConvectiveOutlet` downstream, and walls elsewhere. `PressureOutlet`
copies the velocity and the scalars from the cell beside it, a zero gradient,
which a wave crossing it does not have; `ConvectiveOutlet` carries them out at
a convective speed, `d(phi)/dt + U_c d(phi)/dn = 0` at each face, and a plane
wave of a dye or of the transverse velocity leaves with a thirtieth of the
reflection under central convection. `PressureOutlet` holds the pressure, which
flattens a vortex's pressure deficit at the plane; `ConvectiveOutlet` leaves it
free unless given one, its outflow scaled to balance what enters, and a vortex
leaving is a ninth to two fifths as far from its passage through a longer box.
The pressure's level is then the reference cell's, PISO's `pressureReference`.
Held, a steady flow reaches `PressureOutlet`'s answer.

```julia
Oblique.setBC!(grid, :right, Oblique.ConvectiveOutlet())                 # free, each face's own outflow speed
Oblique.setBC!(grid, :right, Oblique.ConvectiveOutlet(pressure = 0.0))   # the pressure held
```

## Periodic boundaries

A periodic box is built periodic, `CartesianGrid(N, x0, x1; periodic = (true,
false))`, which gives the two sides of each axis that wraps `Periodic()`; a
paired side of the box takes nothing else. A mesh read with
cyclic patches, a `BlockMesh` with periodic pairs and an `OctreeGrid` built with
`periodic` reach across their paired sides through the halo instead, as a
decomposed run reaches across its pieces: the paired groups are empty and say
`Periodic()`.

## Walls of a body

A body the mesh does not fit is a boundary group like any other once embedded,
and takes any of these conditions; [Bodies the mesh does not fit](bodies.md) shows
how. `GhostCellWall(group, grid, geom)`, the ghost-cell wall of a blocked box,
is built from the grid and attaches itself.

[Boundary conditions](../methods/boundaries.md) derives the conditions.
