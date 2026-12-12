# The finite-difference space

```@meta
CurrentModule = Oblique
```

```julia
space = Oblique.PointValueFD(; order, flux, shocks = Oblique.NoShockCapturing(),
                         positivity = Oblique.NoPositivityLimit(), closure = Oblique.SplitClosure())
```

`PointValueFD` is a space for compressible flow on a box, meant for direct
numerical simulation. Its state `U` holds the **values at the cell centres**,
not cell averages, so an initial condition set at `cellCentroid` is exact. The
residual is the conservative difference of fluxes at the faces, taken along the
box's lines, and a source is evaluated at the points. A total `sum U V` is
conserved exactly, but is the integral of the state only to second order.

## Its order

- At `order = 2` a face's flux is `flux` of its two cells' states: the
  finite-volume box under `reconstruction = CellStates()` bit for bit, under any
  flux.
- At `order = 4`, `6` or `8` the flux must be a split form's, `KEEPFlux()` or
  `RanochaFlux()`. The convective terms are then their central difference of
  that order, keeping the kinetic energy and a pressure equilibrium exactly and
  adding no dissipation, for a flow the mesh resolves.
- Beside a boundary condition the stencil narrows to what the box holds, down
  to the two-point flux at the boundary's face.
- A transport model, viscosity, heat conduction and species diffusion, runs at
  the space's order. Beside a wall or an opening it is second order, so a flow
  bounded by walls converges at about third order whatever the order.
- The step is shortened by the order, so a CFL number means the same at every
  order.

## Shocks

```julia
shocks = Oblique.ShockCapturing(; weno = Oblique.TENO(projection = Oblique.Characteristic()),
                            flux, sensor = Oblique.Ducros())
```

A face the sensor fails takes the Riemann flux `flux`, `HLLCFlux()` say,
between states a WENO interpolates from the point values along its line,
corrected to the flux function where the stencil is smooth; the rest keep the
split flux. Ducros' sensor sees a shock but not a contact, so
`sensor = (Ducros(), TENOSensor())`, central only where both pass, holds a
contact too, and `ShockEverywhere()` shock captures every face. `positivity =
PositivityLimiter()` keeps every density and pressure positive, as on the
finite-volume space; a strong expansion or a vacuum needs it, and so does
turbulence whose shocklets Ducros' sensor passes.

## Beside a condition

The split form's sum narrows toward a condition, down to the two-point flux at
the face between the last two cells, and adds no dissipation there. A
`NonReflectingOutlet` at its default `beta` lets its transverse terms enter
almost whole, and under a flux with no dissipation they grow a transverse
disturbance at the outlet, an e-fold a microsecond in a lean hydrogen flame's
burnt gas, at any order. `closure = RiemannClosure(HLLCFlux())` gives that one
face a Riemann flux between its two cells' states and holds it; the
condition's own face and every other face keep the split flux:

```julia
space = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), closure = Oblique.RiemannClosure(Oblique.HLLCFlux()))
```

Without it, a non-reflecting outlet at order 4 to 8 needs `beta = 1`, LODI
without the transverse terms, which holds but lets a flame's outlet ring by
about 90 Pa. 'flame_turbulence_2D.jl''s one-step flame, on a mesh five times
finer than the hydrogen strip's, runs through the outlet without it.

## What it needs

- Above order 2, or with shock capturing, the box must not be graded, and a
  periodic box must reach across its sides through a halo ([Meshes](meshes.md)).
- The halo is half the order, the order with a transport term, and with shock
  capturing at least three and at least half the order plus one;
  `haloDepth(problem, scheme)` computes it.
- It is marched by the explicit schemes written against the residual:
  `EulerExplicit`, `MUSCLMidpoint`, `SSPRK2`, `SSPRK3`, `LSRK3` and `LSRK4`. A
  blocked box, a `GhostCellWall`, `MUSCLHancock`, `Richtmyer` and the implicit
  schemes are refused by name.
- A restart names the space and its order, so a file of another space or order
  is refused.

```julia
space = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), positivity = Oblique.PositivityLimiter(),
                         shocks = Oblique.ShockCapturing(flux = Oblique.HLLCFlux(),
                                                     sensor = (Oblique.Ducros(), Oblique.TENOSensor())))
integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; ws, control)
```

`taylor_green_3D.jl` runs it on the Taylor-Green vortex at Re 1600, and
`flame_turbulence_2D.jl` on a one-step flame, laminar and in decaying
turbulence.

[The finite-difference space](../methods/finite-difference.md) derives the space.
