# Time marching

```@meta
CurrentModule = Oblique
```

## The schemes

| scheme | order in time | physics |
|---|---|---|
| `EulerExplicit()` | first | all but incompressible |
| `MUSCLHancock()` | second | the finite-volume space |
| `MUSCLMidpoint()` | second | all but incompressible |
| `SSPRK2()`, `SSPRK3()` | second, third | all but incompressible |
| `LSRK3()`, `LSRK4()` | third, fourth | all but incompressible |
| `Richtmyer()` | second | compressible flow on a serial 1D box, not graded |
| `Strang(inner; integrator)` | second, with a second-order `inner` | a reacting mixture, its reaction split from `inner`, an explicit scheme |
| `ImplicitEuler(solver)` | first, stable at any step | heat conduction |
| `CrankNicolson(solver)` | second, stable at any step | heat conduction |
| `PISO(; ...)` | first, or second with `timeDerivative = BDF2()` | incompressible flow |

- **`EulerExplicit()`** is the forward Euler step: compressible flow at first
  order, explicit heat conduction.
- **`MUSCLHancock()`** is a predictor-corrector: a half step from the cell's
  limited slope, then a full step from the face states at the half step, with
  the predictor's slope reused. It is the cheapest second-order scheme a step,
  and the examples' default for shocks. A reconstruction that builds no reusable
  slope, `CellStates`, CENO and CWENOZ, is refused under it.
- **`MUSCLMidpoint()`** is the midpoint rule, two evaluations of the residual.
- **`SSPRK2()` and `SSPRK3()`** are Shu and Osher's strong-stability-preserving
  Runge-Kutta schemes, so a bound a first-order step keeps the scheme keeps at
  the same CFL number. `SSPRK3()` is the scheme for the WENO family, CENO,
  CWENOZ, the split fluxes and the positivity limiter, and it holds a flux with
  little acoustic dissipation, HLLC-LM's at low Mach number, where the two-stage
  schemes do not.
- **`LSRK3()` and `LSRK4()`** are low-storage Runge-Kutta schemes, holding one
  register beside the state. On a resolved flow `LSRK4` takes a CFL number about
  a third larger than `SSPRK3`, so it buys fourth order for a little more work a
  unit of time. Neither keeps a bound a forward Euler step keeps, so under them
  the positivity limiter guarantees nothing.
- **`Richtmyer()`** is two-step Lax-Wendroff, for teaching.
- **`Strang(inner; integrator = Rodas5P())`** integrates each cell's reaction
  over half a step with a stiff integrator before and after `inner`'s step of
  the rest, so the step is the flow's ([Reacting flow](chemistry.md)).
- **`ImplicitEuler` and `CrankNicolson`** are in [Heat conduction](heat.md),
  `PISO` in [Incompressible flow](incompressible.md); each takes the linear
  solvers of [Linear solvers](linear-solvers.md).

## The step control

```julia
control = Oblique.StepControl(; cfl, endPolicy = Oblique.MayOvershoot(), maxStep = Inf)
control = Oblique.StepControl(; fo, endPolicy = Oblique.MayOvershoot(), maxStep = Inf)
```

**`cfl`** is the fraction of the stability limit a flow step takes. A
compressible or Burgers step is `cfl` times the least over the cells of
`2 V / sum_f A_f s_f`, `s_f` the fastest wave speed along each face's normal:
`dx / (|u| + c)` in 1D and the bound of first-order upwinding on the box, so
`cfl = 1` means the same in every dimension. Every mesh is stable at one at
first order; the examples run second order at 0.4 to 0.8. A transport model adds
its viscous limit, combined as `1/dt = 1/dt_conv + 1/dt_visc`. An
incompressible step is the Courant condition on the fastest speed, held below
about one. A cut cell's step is its uncut cell's, which state redistribution
makes stable.

**`fo`** is the same fraction of the Fourier limit for heat conduction: at most
1 for an explicit scheme, and as large as wanted for an implicit one.

**`endPolicy`** says what happens at the end time:

- `MayOvershoot()`: every step is whole, so the last may pass the end time;
- `LandOnEnd()`: the last step is shortened to land on it;
- `SingleStep()`: `solve!` takes one step and stops.

**`maxStep`** bounds every step. An incompressible flow at rest everywhere has
no Courant limit, and needs one to start.

[Time marching](../methods/time.md) states the schemes.
