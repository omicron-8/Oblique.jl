# Low-Mach flow

```@meta
CurrentModule = Oblique
```

## The low-Mach equations

In the zero-Mach asymptotic limit, the pressure splits into a spatially uniform
thermodynamic pressure ``p_0(t)`` and a small hydrodynamic perturbation
``p(x, t)`` that enforces continuity without acoustic waves. With velocity
``u``, density ``\rho(p_0, T, Y)``, total enthalpy ``h(T, Y) = \sum_k Y_k h_k(T)``,
species mass fractions ``Y_k``, dynamic viscosity ``\mu``, thermal conductivity
``\lambda`` and species diffusive fluxes ``J_k``:

```math
\frac{\partial \rho}{\partial t} + \nabla\cdot(\rho u) = 0,
```

```math
\frac{\partial(\rho u)}{\partial t} + \nabla\cdot(\rho u \otimes u)
  = -\nabla p + \nabla\cdot\Bigl(\mu\bigl(\nabla u + (\nabla u)^T\bigr)
    + \Bigl(\zeta - \tfrac23\mu\Bigr)(\nabla\cdot u)\,I\Bigr) + f,
```

```math
\frac{\partial(\rho h)}{\partial t} + \nabla\cdot(\rho u h)
  = \nabla\cdot\Bigl(\frac{\lambda}{c_p}\nabla h\Bigr)
    - \nabla\cdot\Bigl(\sum_k h_k\Bigl(\frac{\lambda}{c_p}\nabla Y_k + J_k\Bigr)\Bigr)
    + \frac{dp_0}{dt},
```

```math
\frac{\partial(\rho Y_k)}{\partial t} + \nabla\cdot(\rho u Y_k)
  = -\nabla\cdot J_k + \dot{\omega}_k.
```

Because ``h`` is the total (sensible plus chemical) enthalpy, the chemical heat
release enters through the equation of state ``T = T(h, Y)`` without an
explicit chemical source term in the enthalpy equation. Under
`SpeciesDiffusion` (`MixtureAveraged`, `ConstantLewis`, `UnityLewis`), ``J_k``
includes the Hirschfelder-Curtiss mole-fraction gradient, optional light-species
Soret thermal diffusion (`ThermalDiffusionRatios`), and the Coffee-Heimerl
correction velocity enforcing ``\sum_k J_k = 0``. The diagonal Fickian part
``-\rho D_k \nabla Y_k`` is treated implicitly in each species operator while
the remaining cross-diffusion flux and enthalpy differential diffusion enter
explicitly, with full non-orthogonal corrections under `Corrected()`.

## Hydrostatic gravity balance

With `force = Gravity(g)`, the solver advances the reduced pressure
``p_{\text{rgh}} = p - \rho (g \cdot x)``, turning the pressure gradient plus
body force into

```math
-\nabla p + \rho g = -\nabla p_{\text{rgh}} - (g \cdot x)\,\nabla \rho.
```

The term ``-(g \cdot x)\,\nabla\rho`` is evaluated as a face flux with the same
face gradient as the pressure operator and paired with `FaceReconstruction()`
or `SymmetryPreserving()`, so a stratified fluid at rest with an arbitrary
density ratio stays at rest to solver tolerance.

## Closed-domain thermodynamic pressure

In an open domain with a `PressureOutlet`, ``p_0`` remains fixed at
`referencePressure`. In a closed domain (detected collectively from the
pressure operator's reference pin), global mass conservation determines
``p_0(t)`` directly from the equation of state at every outer iteration:

```math
p_0^{n+1} = \frac{M^{n+1}}{\sum_c V_c / (R_{\text{mix}}(Y_c)\,T_c)},
```

where ``M^{n+1}`` follows the time derivative's balance of initial mass and any
imposed boundary mass inflow. This preserves total domain mass to machine
round-off regardless of density ratio or reaction heat release.

## PIMPLE outer loop and continuity forms

Each `PIMPLE` step marches in `BackwardEuler()` or `BDF2()` using up to
`outerCorrectors` Picard passes over enthalpy, species, chemistry, equation of
state, momentum, and `correctors` inner PISO pressure corrections, stopping
early once both the relative density change and relative ``p_0`` change fall
below `outerTolerance`.

Two pressure-velocity-density coupling strategies are provided:

- **`MassFluxContinuity()`** (default): keeps the face mass flux
  ``\dot{m}_f = (\rho u)_f \cdot S_f`` in the cache, sets the pressure operator
  face weight to ``\rho_f r_{AU,f}``, and solves

  ```math
  -\nabla\cdot(\rho\,r_{AU}\nabla p)
    = -\nabla\cdot \dot{m}^* - \frac{\partial\rho}{\partial t},
  ```

  enforcing cell-by-cell discrete mass conservation to linear-solver tolerance.
- **`DilatationContinuity()`**: sets the pressure operator face weight to
  ``r_{AU,f}`` and solves the velocity-divergence constraint
  ``\nabla\cdot u = S_{\text{dil}}`` where

  ```math
  S_{\text{dil}} = -\frac{1}{\rho}\frac{D\rho}{Dt}
    = \frac{1}{\rho c_p T}\Bigl(\rho\frac{Dh}{Dt} - \sum_k h_k \rho\frac{DY_k}{Dt}\Bigr)
    + \frac{1}{\rho R_{\text{mix}}}\sum_k \frac{\partial R_{\text{mix}}}{\partial Y_k}
      \Bigl(\rho\frac{DY_k}{Dt}\Bigr)
    - \frac{1}{p_0}\frac{dp_0}{dt}.
  ```

  The mass-weighted material derivatives ``\rho Dh/Dt`` and ``\rho DY_k/Dt``
  are formed directly from the solved enthalpy and species fields using the
  exact discrete time and convection operators of `PressureVelocityFV`, so on a
  sharp inviscid advected density contact ``S_{\text{dil}}`` vanishes to
  linear-solver tolerance without re-assembling diffusive or reactive fluxes. On
  closed domains a uniform shift enforces global Poisson compatibility.

## Detailed chemistry coupling

Under `OneStepReaction`, the reaction rate is linearized point-implicitly into
the species diagonal sink and right-hand side. Under detailed `Kinetics`, each
outer PIMPLE pass solves the species transport equations with the current
effective reaction rate ``I_{R,k}`` to obtain ``Y^*``, forms the constant
transport forcing ``(f_Y, f_h)``, integrates an isobaric reactor at ``p_0``
over ``\Delta t`` from ``(Y^n, T^n)`` using any stiff integrator from
[Solvers](solvers.md), and updates ``I_{R,k}`` from the difference between the
reacted and transported mass fractions. When `chemistrySkipTolerance > 0`,
cells whose explicit chemical species and temperature changes over ``\Delta t``
both lie below that tolerance take a single explicit step with exact transport
forcing instead of invoking the stiff ODE solver.
