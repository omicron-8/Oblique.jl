# Heat conduction

```@meta
CurrentModule = Oblique
```

```julia
model   = Oblique.ConstantDiffusion(lambda = 60.0, rhoCapacity = 6000.0)
problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(; faceGradient = Oblique.Uncorrected()))
scheme  = Oblique.ImplicitEuler(Oblique.DirectLU())
control = Oblique.StepControl(fo = 20.0)
```

The physics is the heat equation `rho c dT/dt = div(lambda grad T)` with a
constant conductivity `lambda`, in W/(m K), and heat capacity per unit volume
`rhoCapacity`, in J/(m³ K); `thermalDiffusivity(model)` is their ratio. `U` has
one column, the temperature. The same physics is any diffusion equation of one
variable.

## The space

`DiffusionFV` takes the flux through each face from the face gradient:

- `Uncorrected()`, the default, the difference across the face over the
  distance between the two cells. It is second order where the line between
  the cells is normal to the face, which on a box and a uniform tree it is.
- `Corrected()` adds the part the difference misses where that line is not
  normal to the face, as at a refinement boundary, a cut cell or a skewed
  unstructured cell. It keeps the scheme second order there, but costs an
  implicit step many times as much, and on a mesh where every line is normal it
  is exactly zero.
- `CentralFace(4)` or `CentralFace(6)`, on a box that is not graded, is fourth
  or sixth order: the face's normal derivative from the cells along its normal.
  Beside a condition it narrows to the two-point difference, so a slab between
  held temperatures converges at third order. The explicit step is then 3/4 or
  45/68 of the two-point one. Any other mesh, and PISO, refuse it by name.

## Marching

- **Explicit**: `EulerExplicit()` at `fo` up to 1, the fraction of the Fourier
  limit, which shrinks as the square of the cell size. `MUSCLMidpoint`, `SSPRK2`
  and `SSPRK3` run too. `heat_rail_picture_2D.jl` marches so.
- **Implicit**: `ImplicitEuler(solver)`, backward Euler, first order in time and
  stable at any step, the scheme for few large steps, `fo` 20 or more.
  `CrankNicolson(solver)`, the trapezoidal rule, is second order in time, but a
  mode far faster than the step flips its sign each step rather than decaying,
  so it keeps the maximum principle only to twice the explicit step.

`DirectLU()`, the default solver, assembles the matrix, factorises it once and
substitutes every step until the step, the mesh or a condition changes. It
refuses a decomposed grid and a device. A Krylov method preconditioned by the
multigrid, `BiCGStab(preconditioner = AggregationAMG())`, runs everywhere and
at large meshes is far cheaper: a diffusion solve about 8 times cheaper than
`Jacobi` under `BiCGStab` at 250 000 cells. [Linear solvers](linear-solvers.md) lists the
rest.

With `Corrected()` or a `CentralFace` the operator carries a correction the
assembled matrix does not, so `DirectLU()` alone is refused: take
`DirectLU(wide = true)`, which puts the correction in the matrix, or a Krylov
method ([Linear solvers](linear-solvers.md), *What runs where*). The fourth-order Laplacian
is not diagonally dominant, so `Jacobi` alone wants `omega` below one there.

## Conditions

Its conditions are `Zerograd()`, an insulated boundary, `FixedValue(T)`, a held
temperature, `FixedFlux(; qdot)`, a heat flux in, `HeatTranCoef(; h,
T_ambient)`, convective transfer to surroundings, and `ConjugateWall`,
conduction through a notional solid to a held or a far-field temperature
([A wall that conducts](boundaries.md#A-wall-that-conducts)), beside
`Periodic()`.
[Boundary conditions](boundaries.md) lists them with every other.

## On cut cells

On a cut mesh the body's surface is a boundary group like any other, holding
any of these conditions. Embed it with `redistribute = false`: state
redistribution is for a flow's explicit step, and the implicit scheme is what
stabilises a cut cell with very little volume. Second order at an embedded
held temperature needs `faceGradient = Corrected()`, and then the heat load
through the wall converges at second order too. `heat_pipe_cut_2D.jl` measures
it against the exact answer and compares the solver routes:
`DirectLU(wide = true)` is the fastest at its size.

`heat_gaussian_2D.jl` is the plain case, `heat_rail_picture_2D.jl` a rail
section read from a picture.

[Diffusion and linear solvers](../methods/solvers.md) derives the operator and its solves.
