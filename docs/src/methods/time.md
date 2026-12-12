# Time marching

```@meta
CurrentModule = Oblique
```

Write the spatial discretisation as ``dU/dt = L(U) + S(U)``, ``L`` the face
fluxes' residual and ``S`` the source. A stage is one evaluation of the
residual; the first of a step is fresh, its primitives, halo and ghosts made
when the step was chosen. After each stage's update a scheme applies state
redistribution, on a cut mesh, and then the physics's bounds.

## Explicit schemes

**Forward Euler**, `EulerExplicit`: ``U^{n+1} = U^n + \Delta t\,(L + S)(U^n)``.

**MUSCL-Hancock**, for the finite-volume space: a predictor to the half step
from the limited slopes, and a corrector from the face states there, which
reuses the predictor's slope rather than limiting again,

```math
U^* = U^n + \tfrac{\Delta t}{2} (L + S)(U^n), \qquad
U^{n+1} = U^n + \Delta t\, (L + S)(U^*)\big|_{\text{slopes of } U^n}.
```

**The midpoint rule**, `MUSCLMidpoint`: a first-order predictor to the half step
and a second-order corrector from it, its slopes rebuilt, for any problem with
a residual. Its update groups its sum as ``U + (\Delta t F + \Delta t S)`` and the
others as ``U + \Delta t F + \Delta t S``; they round differently, and each keeps
its own.

**Strong-stability-preserving Runge-Kutta**, Shu and Osher's
[ShuOsher1988](@cite):

```math
\begin{aligned}
\text{SSPRK2:}\quad & U^{(1)} = U^n + \Delta t L(U^n), &
U^{n+1} &= \tfrac12 U^n + \tfrac12 \bigl(U^{(1)} + \Delta t L(U^{(1)})\bigr), \\
\text{SSPRK3:}\quad & U^{(1)} = U^n + \Delta t L(U^n), &
U^{(2)} &= \tfrac34 U^n + \tfrac14 \bigl(U^{(1)} + \Delta t L(U^{(1)})\bigr), \\
& & U^{n+1} &= \tfrac13 U^n + \tfrac23 \bigl(U^{(2)} + \Delta t L(U^{(2)})\bigr).
\end{aligned}
```

Every stage is a forward Euler step and every update a convex combination of
them, so a bound a first-order step keeps under a CFL number, a positive density
or a bounded scalar, the scheme keeps under the same number. On a linear
problem the two-stage scheme is the midpoint rule's polynomial in the step, and
their errors on a diffusion mode agree to twelve figures. The three-stage
scheme's stability region holds a stretch of the imaginary axis, where a flux
with little acoustic dissipation puts its waves: on Gresho's vortex at Mach
0.01 under HLLC-LM its largest stable CFL number is 1.46, against 0.37 under
MUSCL-Hancock.

**Low-storage Runge-Kutta**, in Williamson's two-register form
[Williamson1980](@cite), each stage

```math
\Delta U \leftarrow a_k \Delta U + \Delta t\, L(U), \qquad U \leftarrow U + b_k \Delta U,
```

so a step keeps one register beside the state whatever its number of stages.
`LSRK3` is Williamson's three stages of third order,
``a = (0, -5/9, -153/128)``, ``b = (1/3, 15/16, 8/15)``; `LSRK4` Carpenter and
Kennedy's five of fourth [CarpenterKennedy1994](@cite), their third solution,
whose stability region reaches about 3.3 along the imaginary axis and 4.6 along
the real. Neither is strong-stability-preserving: a stage adds earlier stages'
residuals to the state. On the isentropic vortex under TENO every flux holds to
a CFL number of about 2.0 under `SSPRK3` and `LSRK3` and 2.75 under `LSRK4`, and
the split fluxes on the cells' own states to 2.7 and 4.0.

**Richtmyer's** two-step Lax-Wendroff scheme takes its half step on the faces,
on a 1D box: the staggered point between cells ``i`` and ``i+1`` is face ``i``, so
a flux condition reaches it, and a slip wall imposes its flux there; without it
the box drains, a mass drift of ``8.6 \times 10^{-5}`` in 80 steps. The source is
in both steps, the predictor adding ``\tfrac{\Delta t}{2}`` of the mean of the two
cells' sources and the corrector ``\Delta t`` of the mean of the staggered
points', so a uniform field is the explicit midpoint rule on the source, second
order against the exact ODE; it is evaluated on ghost rows too, since the two
edge points average across a ghost.

## The split step

`Strang(inner; integrator = Rodas5P())` splits a mechanism's reaction from
the rest of the step [Strang1968](@cite): half a step of the reaction, the
inner scheme's step on the problem without it, and the other half,

```math
U^{n+1} = R_{\Delta t/2} \, F_{\Delta t} \, R_{\Delta t/2} \, U^n .
```

Each half integrates every cell as a constant-volume adiabatic reactor with the
stiff `integrator`, its density and energy fixed, so the energy is conserved
exactly and the reaction sets no limit on the step: the step is the flow's.
Each cell's last substep is the scheme's state, which starts the next half at
the chemistry's scale where the last one found it; a restart writes it and a
regrid starts it afresh. Without a reaction the split step is its inner scheme
bit for bit.

Measured on Li et al.'s hydrogen and air: second order in time on a smooth
wave carried while it reacts, the error falling 4.6, 4.7 and 3.9 times each
halving of the step; mass, energy and each element conserved to round-off in a
closed box. Through a hot kernel's ignition on a 1 cm box it took the flow's
step, 7.5e-8 s, where the explicit route, the reaction in each stage at its
chemical limit, fell to 1.3e-9 s, 258 steps against 6567 and a quarter of the
time, the two agreeing to 5e-4 of the temperature; past ignition the explicit
route's step is 1.8e-10 s, 400 times below the flow's. Strang's splitting can
move a steady state with the step, a flame standing in a stream burning at a
speed that depends on it; measured on the stoichiometric hydrogen flame of
`premixed_flame_1D.jl`, its speed at CFL numbers 1, 0.5 and 0.25 is the same
to 5e-6 of itself, far below the mesh's error.

## Implicit schemes

Heat conduction's implicit schemes share one operator, ``\sigma I - \kappa A``,
``A`` the diffusion operator over the interior and ghost cells, the ghost rows
the conditions' relations:

```math
\begin{aligned}
\text{ImplicitEuler:}\quad & (I - \Delta t\, A)\, U^{n+1} = U^n, \\
\text{CrankNicolson:}\quad & \bigl(I - \tfrac{\Delta t}{2} A\bigr) U^{n+1}
   = U^n + \tfrac{\Delta t}{2} A U^n.
\end{aligned}
```

Backward Euler is first order and L-stable. The trapezoidal rule is second
order, measured 2.005 and 2.001 on a Fourier mode, and A-stable but not
L-stable: a mode decaying far faster than ``1/\Delta t`` is multiplied by nearly
``-1`` a step, so it flips its sign rather than dying out, and the scheme keeps
the maximum principle only to twice the explicit step. The ghost rows make the
system nonsymmetric, so the Krylov solver is BiCGStab rather than conjugate
gradients. A direct factorisation is kept until the step, the mesh or a
condition changes. PISO, the incompressible flow's implicit scheme, is in
[Incompressible flow](incompressible.md).
