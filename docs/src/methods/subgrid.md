# Subgrid models

```@meta
CurrentModule = Oblique
```

In a large-eddy simulation the mesh holds the large scales and a subgrid model
stands for the rest, here by an eddy viscosity ``\mu_t`` added to the molecular
one: the deviatoric stress takes ``\mu + \mu_t``, the conductivity gains
``\mu_t c_p / Pr_t`` and a scalar's diffusion ``\mu_t / Sc_t``. The isotropic part
of the subgrid stress is left out, as it may be at a small turbulent Mach
number. Smagorinsky's model [Smagorinsky1963](@cite) is

```math
\mu_t = \rho\, (C_s \Delta)^2 \sqrt{2\, S : S}, \qquad S = \tfrac12 \bigl(\nabla u + \nabla u^T\bigr),
```

with ``C_s = 0.17`` [Lilly1967](@cite) and ``\Delta`` the filter width, the cube
root of the cell's volume [Deardorff1970](@cite), a cut cell's the uncut one, or
the cell's largest spacing. A model is stated for the three-dimensional
gradient, and a flow in fewer dimensions is embedded in it.

Three more models are functions of the velocity gradient ``g_{ij} = \partial
u_i / \partial x_j`` alone, written ``\nu_t = \mu_t / \rho``:

```math
\begin{aligned}
\text{WALE:}\quad & \nu_t = (C_w \Delta)^2 \frac{(S^d : S^d)^{3/2}}{(S : S)^{5/2} + (S^d : S^d)^{5/4}},
  & S^d &= \tfrac12 \bigl(g^2 + (g^2)^T\bigr) - \tfrac13 \operatorname{tr}(g^2)\, I, \\
\text{Vreman:}\quad & \nu_t = c \sqrt{\frac{B_\beta}{g : g}},
  & B_\beta &= \tfrac12 \bigl((\operatorname{tr} \beta)^2 - \operatorname{tr} \beta^2\bigr),\ \beta = \Delta^2 g\, g^T, \\
\text{Sigma:}\quad & \nu_t = (C_\sigma \Delta)^2 \frac{\sigma_3 (\sigma_1 - \sigma_2)(\sigma_2 - \sigma_3)}{\sigma_1^2},
  & \sigma_1 &\ge \sigma_2 \ge \sigma_3 \text{ the singular values of } g,
\end{aligned}
```

WALE [NicoudDucros1999](@cite) with ``C_w = 0.325``, Vreman's model
[Vreman2004](@cite) with ``c = 0.07`` and the Sigma model [Nicoud2011](@cite)
with ``C_\sigma = 1.35``. Their powers are written with square roots, which
IEEE 754 pins. The Sigma model's two largest singular values are the roots of
the eigenvalues of ``g\, g^T`` in closed form, and the smallest is ``|\det g|``
over their product: taken from the closed form too it is a difference of the
others, wrong by the root of the round-off, where the determinant gives exactly
zero for a flow that does not vary along an axis and keeps its digits beside a
wall.

| | Smagorinsky | WALE | Vreman | Sigma |
|---|---|---|---|---|
| a pure shear | acts | zero | zero | zero |
| a solid-body rotation | zero | acts | acts | zero |
| a flow of two dimensions and two components | acts | acts | acts | zero |
| an isotropic expansion | acts | zero | acts | zero |
| an axisymmetric expansion | acts | acts | acts | zero |
| toward a wall, in the distance ``y`` | ``y^0`` | ``y^3`` | ``y^1`` | ``y^3`` |

Each entry is tested: the zeros exactly or to round-off, and the exponents on the
gradient of a velocity linear in ``y`` along the wall and quadratic toward it.

## The dynamic coefficient

Germano's procedure [Germano1991](@cite) takes Smagorinsky's coefficient
``C = C_s^2`` from the resolved flow. A test filter ``\widehat{\ }``, coarser
than the mesh's filter ``\Delta`` by a ratio ``\alpha``, resolves the stress

```math
L = \widehat{\rho u u} - \frac{\widehat{\rho u}\, \widehat{\rho u}}{\hat\rho},
```

which Germano's identity sets equal to the difference of the model's stresses
at the two widths, ``L^d = C M``, with, Favre-filtered for compressible flow
[Moin1991](@cite),

```math
M = 2 \Delta^2 \Bigl( \widehat{\rho |S| S^d} - \alpha^2 \hat\rho\, |\tilde S|\, \tilde S^d \Bigr),
\qquad \tilde S = \frac{\widehat{\rho S}}{\hat\rho}, \qquad |S| = \sqrt{2\, S : S},
```

``S^d`` the deviatoric part. Lilly's least squares [Lilly1992](@cite) gives
``C = L : M / M : M``, and the eddy viscosity is ``\mu_t = \rho\, C \Delta^2 |S|``.
Under incompressible flow the density is the constant one. ``L`` is formed from
each sample's velocity less the cell's, ``d``, as ``\widehat{\rho d d} -
\widehat{\rho d}\, \widehat{\rho d} / \hat\rho``, the same tensor without the
digits a mean velocity would cancel.

**The test filter** (`FaceFilter`) is the area-weighted mean of a cell's faces'
values, each face's the linear interpolation between its two cells, as
OpenFOAM's `simpleFilter` takes it, written as a correction about the cell,

```math
\hat\phi_c = \phi_c + \sum_f \frac{A_f w_f}{\sum_g A_g} (\phi_{n(f)} - \phi_c),
```

``w_f`` the neighbour's share of the interpolation to face ``f``. A uniform
field passes exactly on every mesh, and a linear one on the box, graded or not,
away from a condition. Its samples are the cells that hold a state of their
own, as the cell gradients' are: a periodic ghost stands for its image, and at a
condition's face the cell's own value stands. With a wall's ghost among them,
``L`` saw the wall's shear, which the cell gradients over cells with a state of
their own do not, and ``M`` did not: beside a cavity's lid the coefficient rose
to 13. On a box of cubes of side ``h`` a Fourier mode is multiplied by

```math
\hat G(k) = \frac12 + \frac{1}{2D} \sum_d \cos k_d h,
```

which along an axis falls only to ``1 - 1/D`` at the mesh's shortest wave: a
weak filter, the weaker the more dimensions.

**Its width** is measured from its weights [Lund1997](@cite): the samples'
variance per direction, ``\sigma^2``, the trace of their covariance over ``D``,
adds to the mesh filter's, a top hat's ``\Delta^2/12``, so

```math
\alpha^2 = 1 + \frac{12\, \sigma^2}{\Delta^2},
```

on a box of cubes ``1 + 6/D``, 4 in 2D and 3 in 3D, in each cell from its own
weights. A stated `ratio` replaces it, as OpenFOAM's 2.

**The average.** The local ratio changes sign from cell to cell, and an average
over homogeneous directions does not exist on a general mesh, while a global
average is a sum over ranks, which would make a decomposed run differ from the
serial one. `FilterAverage()`, the default, passes ``L:M`` and ``M:M`` through
the test filter once more before their ratio; `NoAverage()` takes each cell's
own.

**The Lagrangian average.** `LagrangianAverage(; theta = 1.5)` averages the
numerator and the denominator along the flow's pathlines instead
[Meneveau1996](@cite), each an exponentially weighted mean of the history the
flow carries to the cell:

```math
\frac{D \mathcal{I}_{LM}}{D t} = \frac{L:M - \mathcal{I}_{LM}}{T}, \qquad
\frac{D \mathcal{I}_{MM}}{D t} = \frac{M:M - \mathcal{I}_{MM}}{T}, \qquad
T = \theta \Delta \left(\mathcal{I}_{LM} \mathcal{I}_{MM}\right)^{-1/8},
\qquad C = \frac{\mathcal{I}_{LM}}{\mathcal{I}_{MM}},
```

the memory ``T`` about ``\theta / (C^{1/8} |S|)``, some ten strain times. The two
averages are scalars of the state of the model's own, after the passive ones
(`layout(physics).iK`), carried by the flow's convection and neither diffused
nor held at a wall: a no-slip wall's ghost copies them, and an inflow states
them. ``\mathcal{I}_{LM}`` is held at zero or more after every stage, as Meneveau,
Lund and Cabot hold it, so the coefficient is too, and the cap stays. Each
cell's contractions are taken over its density squared, so the averages and
their time scale are the velocity's whatever the density. At zero the rate
vanishes and a cell would never leave it, so the product is taken no smaller
than ``10^{-8} (M:M)^2``: a cell that holds no average yet, or whose
``\mathcal{I}_{LM}`` is held at zero, relaxes at a tenth of the rate its own
contraction would set, and the averages may start at zero. The coefficient's
denominator is taken no smaller than ``10^{-8} (\Delta^2 |S|^2)^2``, the cell's
own strain's scale for ``M:M``, so a cell whose averages are far below it, as
where a strain reaches averages of zero, takes almost no coefficient: the plain
ratio was one of two round-offs there, up to the cap, which moved a blast's flow
by 6.5% when an ulp of noise turned the zeros into denormals. The contractions
are the step's start's, computed once a step as the filter's average is. In a
compressible flow a stage's source is ``\rho (P - \mathcal{I}) / T`` at its own
averages; under PISO the gain ``\rho P / T`` is the scalars' explicit part and
the loss ``\rho / T`` sits on their operator's diagonal, at the averages the
step extrapolates to, so a memory far shorter than a step takes the averages
to the step's contractions and the coefficient to the unaveraged one. The
coefficient is then the state's, pointwise, so a halo cell computes its own
eddy viscosity and nothing is exchanged.

**The clipping.** The coefficient is clipped to ``[0, C_{s,\max}^2]``,
``C_{s,\max} = 0.5`` by default. Below zero the eddy viscosity would give energy
back to the resolved scales, and a floor at the molecular viscosity, the total
viscosity kept non-negative, would leave a scalar whose Schmidt number exceeds
the turbulent one diffusing backwards. Above, the ratio is unbounded where the
strain vanishes and the resolved stress does not: in a rotation ``L`` is
``\sigma^2 W W^T`` while ``M`` falls with the strain, so ``C`` grows as
``|W|^2 / |S|^2`` and ``\mu_t`` as ``1/|S|``; in a solid-body rotation, at a strain
of round-off, the eddy viscosity was ``10^{15}`` Pa s. `dynamicCoefficient(integ)`
returns the coefficient before it is clipped.

**Where it acts.** On a linear velocity field ``L = G\, \Sigma\, G^T``, ``G`` the
velocity gradient and ``\Sigma`` the covariance of the samples' positions, and
``M`` is ``2 \Delta^2 (1 - \alpha^2) |S| S^d``, both of the gradient squared, so the
coefficient is a ratio of the gradient's invariants that refining the mesh does
not remove: 0.012 in an axisymmetric contraction at the filter's own ratio in
3D. It vanishes in a parallel flow, a shear layer's or a channel's, exactly on
the box, and in any two-dimensional incompressible linear flow, where
``\operatorname{tr} S^3`` and ``\operatorname{tr} W^2 S`` vanish; a laminar
three-dimensional strain that stretches vortices has one.

**The reach.** A cell's contractions read its face neighbours' states and
strain rates, which the transport term's gradients cover; the average reads
the neighbours' contractions, and a face the eddy viscosity of both its cells.
Each is exchanged where a halo cell cannot compute it, the two contractions and
then the eddy viscosity, so the model needs no deeper halo than a pointwise
one.

**Once a step.** The coefficient is computed once a step, from the state the
step starts from, by the explicit step's viscous limit, which needs the eddy
viscosity there anyway; the scheme keeps it for its stages, and each stage
forms ``\rho\, C \Delta^2 |S|`` from its own density and strain. Under PISO the
eddy viscosity is the step's start's already. Evaluated in every stage as well,
the procedure was four evaluations of a step under SSPRK3, each 8% to 13% of
the step, and a step cost 1.7 to 1.8 times the fluid's without a model; once a
step it costs 1.29 to 1.34 times, against Smagorinsky's 1.11 to 1.15. The
coefficient lags the stages by a fraction of the step, which an explicit
compressible step, held to the sound speed, makes a small fraction of the
flow's own time: the Taylor-Green vortex's dissipation rate is the same to the
fourth digit either way.

The eddy viscosity is a field of the cells, computed in each stage from the
gradients the transport term has just taken, wherever those are, so it adds no
halo and nothing is kept between steps. A face takes the mean of its two cells';
at a condition's face the cell's, and on a wall the flow sticks to none, a
resolved wall's shear being the molecular one. Above second order the
finite-difference space gives each cell's own flux the cell's value. The
explicit step's viscous limit counts it, from a gradient of its own at the
step's start. The same models serve incompressible flow, where they act
through PISO's operators ([Incompressible flow](incompressible.md)).

| Case | Result |
|---|---|
| a linear velocity field | the closed form to ``10^{-9}`` in every cell of the box, a refined tree, a cut tree and skewed quadrilaterals |
| the Taylor-Green field's subgrid dissipation | second order: the errors fall by four from ``16^2`` to ``32^2`` to ``64^2`` |
| a uniform stream; a solid-body rotation | exactly steady; no eddy viscosity |
| a uniform shear with a linear temperature | each face's shear, conduction and work with ``\mu + \mu_t`` to ``10^{-10}``; each wall's shear ``\mu \gamma`` |
| a vortex on a periodic box; between no-slip walls | mass, momentum and total energy to round-off; mass and total energy |
| a step | 1.12 to 1.14 times the fluid's without a model, half of that the limit's gradient on the finite volumes |
| the Taylor-Green vortex at Re 1600, order 6 | no pointwise model improves on the run without one: each dissipates the vortex before it breaks down, the peak at ``t = 5.8`` to ``7.5`` on ``32^3`` and 4% to 8% low on ``64^3``, WALE the nearest |
| the test filter | a uniform field exactly on every mesh, a linear one on the box away from a condition; a Fourier mode multiplied by ``\hat G`` to ``10^{-14}`` |
| the test filter's width over the mesh's | 2 and ``\sqrt 3`` on boxes of squares and cubes; within 7% of them on refined trees; 1.46 to 1.83 on OpenFOAM's polyhedra |
| the dynamic coefficient of a linear velocity field | an axisymmetric contraction's stated coefficient to ``10^{-12}`` under both averages, compressible and incompressible; a general gradient's least squares to ``10^{-12}`` |
| a laminar shear layer; a solid-body rotation | no dynamic coefficient, exactly, on the box in 2D and 3D; an eddy viscosity of round-off, ``10^{15}`` Pa s without the cap |
| the dynamic coefficient on the Taylor-Green vortex, ``32^3`` | clipped at zero in a quarter to a third of the cells either way; at the cap in at most 0.2% with the average, up to 2.7% without |
| the Taylor-Green vortex with the dynamic model | its peak on ``64^3`` the nearest of every run, 0.9% low, but at ``t = 8.10``; on ``32^3`` acting on the laminar vortex at 2.3 times the run's rate without a model |
| the Lagrangian average: stated averages on a linear velocity field | the eddy viscosity ``\rho \min(\mathcal{I}_{LM}/\mathcal{I}_{MM}, C_{s,\max}^2) \Delta^2 \lvert S \rvert`` to ``10^{-12}``, none where ``\mathcal{I}_{LM}`` is negative |
| the Lagrangian average: the step's contractions | their ratio the unaveraged coefficient to ``10^{-12}``, the same at twice the density; a stage's source ``\rho (P - \mathcal{I})/T`` in each average's row and none in the flow's |
| the Lagrangian average: a laminar shear layer, a uniform stream | from averages of zero, no coefficient, exactly; under PISO a channel between periodic ends as without a model to ``10^{-12}`` |
| the Lagrangian average: a memory far shorter than a step, PISO | the coefficient after one step the unaveraged one clipped at zero, to ``10^{-6}`` of its largest |
| the Lagrangian average: a step | 1.06 times the filter's average at order 6; under PISO 1.27 to 1.33 times, its two averages solved as scalars are |

## The k-equation

`KEquation()` carries the subgrid kinetic energy ``k`` as a scalar of the state
of its own [Yoshizawa1986](@cite) [Deardorff1980](@cite):

```math
\frac{\partial \rho k}{\partial t} + \nabla\cdot(\rho u k)
  = \nabla\cdot\Bigl(\bigl(\mu + \tfrac{\mu_t}{\sigma_k}\bigr)\nabla k\Bigr) + \rho P - \rho\varepsilon,
\qquad \mu_t = \rho\, C_k \Delta \sqrt{k}, \qquad \rho\varepsilon = \rho\, C_e \frac{k^{3/2}}{\Delta},
```

with OpenFOAM's ``C_k = 0.094``, ``C_e = 1.048`` and ``\sigma_k = 1``. Its column is
the last of the state, after the passive scalars (`layout(physics).iK`): the
fluxes, Roe's averages and the reconstruction carry it as they carry any
scalar, and the gas does not see it. Without the model every layout and
restart signature is what it was.

**The stress** is the deviatoric eddy-viscosity stress of the algebraic models
and the isotropic ``-\tfrac23 \rho k I``, which acts as a pressure: a face's
momentum flux gains ``\tfrac23 \rho_f k_f\, n`` and its energy flux the work of
it, ``\rho_f`` and ``k_f`` the two cells' means, so the face of a no-slip wall,
which holds ``k`` at zero, carries none. The production is the work the
subgrid stress does on the resolved strain,
``\rho P = 2\mu_t\, S^d\!:\!S^d - \tfrac23 \rho k\, \nabla\cdot u``.

**The energy.** The total energy the state holds is the resolved one. Under an
algebraic model the kinetic energy the subgrid stress takes from the resolved
flow stays in it, as heat; under this one it goes to ``k`` first: the energy
equation takes the source ``-(\rho P - \rho\varepsilon)`` and the subgrid
energy's equation its negative, so ``\rho E + \rho k`` changes through the faces
alone and the dissipation heats the gas.

**A source of two members.** A physics's source is a list of members, each
adding its part to a stage's source array, which is zeroed once: a reaction
and the k-equation's production and dissipation beside it, the first alone
what it was bit for bit. The model's member reads the cell gradients the
transport term took in the same stage. The dissipation's time scale,
``\Delta / (C_e\sqrt k)``, is the resolved turnover time at the mesh's scale,
longer than the acoustic step, so it is explicit with no splitting.

**The floor.** ``k \ge 0`` after every stage, a bound that is not the gas's: the
state's constraint is a list of members too, the reacting gas's clamp of its
composition and the model's floor, each on its own columns. A central flux
carrying a step of ``k`` takes cells below zero within a step, which the floor
holds at zero; the eddy viscosity reads ``\sqrt{\max(k, 0)}`` beside it.

**The conditions.** A `NoSlipWall`'s ghost holds the cell's ``k`` negated, so the
face's value is zero; `Inlet`, `Pressure`, `TotalPressure` and
`NonReflectingInlet` state it, as `K`, where the flow enters, and every
outflow, and a slip wall, take the cell's.

The eddy viscosity is pointwise in the state, so the explicit step's viscous
limit takes no gradient for it, and its diffusivity counts ``\mu + \mu_t/\sigma_k``.
Under PISO the subgrid energy is a scalar after the passive ones
([Incompressible flow](incompressible.md)).

| Case | Result |
|---|---|
| a homogeneous shear of ``\gamma = 200`` s⁻¹ between walls moving apart, ``\Delta = 1/32``, ``k`` from 0.1 toward ``C_k \Delta^2 \gamma^2 / C_e = 3.50`` | the ordinary differential equation's solution to ``1.2 \times 10^{-6}`` at 1.54, away from the walls, which hold it lower |
| its decay from rest, ``k_0/(1 + t/\tau)^2``, ``\tau = 2\Delta/(C_e\sqrt{k_0})`` | to ``1.4 \times 10^{-8}`` at ``3\tau``, the velocity at rest |
| closed boxes over 20 steps | ``\rho E + \rho k`` and the mass to ``10^{-14}``: the split flux under SSPRK3, Roe's flux and Barth and Jespersen's limiter under MUSCL-Hancock, the finite-difference space at order 6; a reacting box with its reaction to ``10^{-13}`` |
| the resolved kinetic energy the subgrid stress takes, against the production | 17%, 4.0% and 0.99% apart at ``16^2``, ``32^2`` and ``64^2``, second order |
| a reacting gas with the model | the source the reaction's and the model's, each member's part what it is alone, exactly; the clamp and the floor each on its own columns |
| through a regrid | the total subgrid energy to ``10^{-13}``, within its bounds |
| threads, ranks, a restart, a device | bit for bit at 2 to 4 ranks on the box, a refined tree and the finite-difference space at order 6; a continuation the uninterrupted run; admissible and widening nothing in `Float32` |

## The dynamic k-equation

`DynamicKEquation()` takes both of the k-equation's coefficients from the flow
in each cell [KimMenon1995](@cite), through the test filter of the dynamic
Smagorinsky model, of width ``\hat\Delta = \alpha\Delta``. The stress the test
filter resolves, ``L``, Favre-filtered, has the energy
``K = \operatorname{tr} L / 2\hat\rho`` between the two filters, and the model
written at the test filter's scale,
``L^d = -2 C_k \hat\rho \hat\Delta \sqrt{K}\, \hat S^d``, gives ``C_k`` by least
squares, ``C_k = L\!:\!M / M\!:\!M`` with ``M = -2\hat\rho\hat\Delta\sqrt K \hat S^d``.
``K`` keeps the denominator away from zero where the flow varies, so no average
is taken. The dissipation at the test filter's scale,
``2(\nu + \nu_t)\bigl(\widehat{S\!:\!S} - \hat S\!:\!\hat S\bigr) = C_e K^{3/2} / \hat\Delta``,
gives ``C_e``, ``\nu_t`` the cell's own. Both are formed once a step, from the
step's start, and a halo cell's come from its owner.

**The clipping.** ``C_k`` is clipped to ``[0, C_{k,\max}]``, 0.5 by default, as
the dynamic Smagorinsky coefficient is and as OpenFOAM's `dynamicKEqn` clips
it, and ``C_e`` to ``[0, C_{e,\max}]``, 5 by default. Below zero the subgrid
energy would hand energy back to the resolved flow. Kim and Menon allow it,
the subgrid energy bounding it, and bounded so in each cell, by the rate the
cell's own energy turns over, ``-2\mu_t S^d\!:\!S^d \ge -\rho k^{3/2}/\Delta``, it
ran stably; but the dynamic ``C_e`` is a tenth to seven tenths of the
constant, the subgrid energy it leaves two to five times what the
experiment's spectrum puts above the cutoff, and the backscatter handed it
back. In Comte-Bellot and Corrsin's decaying turbulence under PISO on ``32^3``
the mean ``C_k`` fell below zero and the resolved energy rose between their
second and third stations while theirs halved; clipped, the same run is
within 8% of their resolved energy at both (below).

| Case | Result |
|---|---|
| an axisymmetric contraction in 3D, the strain uniform | ``C_k = \sqrt2 h / 12\hat\Delta``, 0.0680 at the measured ratio and the stated 0.094 at the matching one, to ``10^{-12}``, compressible and under PISO; no ``C_e`` |
| ``u = a y^2`` in 2D | ``C_e`` its closed form, ``2\nu Q\hat\Delta / K^{3/2}``, to ``10^{-10}`` |
| a uniform stream | no coefficients, and exactly steady |
| a vortex on a periodic box | ``\rho E + \rho k`` to ``10^{-14}``; the least squares negative in a fifth of the cells or more, the eddy viscosity there exactly zero and nowhere negative |
| Comte-Bellot and Corrsin's decaying turbulence | ``C_k``'s median 0.023 to 0.058 against the constant 0.094, ``C_e``'s 0.11 to 0.73 against 1.048, higher at order 6, whose gradient sees more of the strain's variance |

`surfaceLoads` sums ``(p\,n - \tau \cdot n)\, A`` over a group's faces, ``n`` out of
the flow, and the heat, positive into the surface, as the transport term's
energy flux less the work its stress does at the surface's velocity, so a moving
wall's work on the flow is not heat: between isothermal walls a Couette flow's
lid takes ``\mu U^2/2H``, as the floor does.

## Decaying isotropic turbulence

Every model, and none, is measured against the spectra Comte-Bellot and
Corrsin measured behind a grid of mesh ``M`` [ComteBellot1971](@cite), at
``tU_0/M = 42``, 98 and 171, in a periodic box of ``11M``. In the units of
``11M/2\pi`` and ``\sqrt{3/2}\,u'`` at the first station, the box is ``2\pi``,
``\nu = 6.18 \times 10^{-4}`` and the stations fall at ``t = 0``, 0.870 and
2.003. One start serves every run: a random field of the first station's
spectrum (`TurbulentVelocity`), developed on ``64^3`` under PISO without a
model for 0.5, every shell to ``k = 32`` held to the spectrum and the shells
beyond cleared, until its velocity derivative's skewness settles at -0.20;
``32^3`` takes its modes to ``k = 16``. The k-equations start from the energy
the spectrum puts above the cutoff. PISO runs `Central` convection with the
symmetry-preserving coupling under BDF2, the compressible flow the
finite-difference space at order 6 with KEEP's flux at Mach 0.1. The table
gives the mean of ``|\ln(E/E_{\exp})|`` over the shells from 4 to ``N/2`` at the
two later stations; the box's three largest shells differ from the
experiment's alike in every run.

| run | PISO, ``32^3`` | PISO, ``64^3`` | order 6, ``32^3`` | order 6, ``64^3`` |
|---|---|---|---|---|
| none | 0.80, 1.05 | 0.71, 0.93 | 0.87, 1.29 | 0.80, 1.01 |
| Smagorinsky, ``C_s = 0.125`` | 0.57, 0.66 | 0.37, 0.41 | 0.29, 0.26 | 0.05, 0.18 |
| Smagorinsky, ``C_s = 0.15`` | 0.48, 0.52 | 0.24, 0.23 | 0.11, 0.08 | 0.23, 0.34 |
| Smagorinsky, ``C_s = 0.17`` | 0.39, 0.55 | 0.13, 0.11 | 0.08, 0.23 | 0.39, 0.51 |
| Smagorinsky, ``C_s = 0.20`` | 0.26, 0.21 | 0.13, 0.24 | 0.30, 0.51 | 0.64, 0.76 |
| WALE | 0.58, 0.69 | 0.40, 0.45 | 0.37, 0.33 | 0.11, 0.10 |
| Vreman | 0.42, 0.42 | 0.17, 0.14 | 0.04, 0.16 | 0.31, 0.41 |
| Sigma | 0.42, 0.43 | 0.17, 0.14 | 0.04, 0.16 | 0.32, 0.41 |
| dynamic Smagorinsky | 0.25, 0.21 | 0.09, 0.08 | 0.39, 0.35 | 0.10, 0.12 |
| dynamic, Lagrangian | 0.20, 0.18 | 0.08, 0.09 | 0.31, 0.20 | 0.04, 0.17 |
| k-equation | 0.13, 0.16 | 0.22, 0.24 | 0.29, 0.50 | 0.51, 0.61 |
| dynamic k-equation | 0.17, 0.34 | 0.31, 0.42 | 0.36, 0.32 | 0.13, 0.12 |

Without a model the energy piles up at the cutoff, five to thirteen times the
experiment's. Under PISO the second-order least-squares gradient sees little
of the shortest waves, so a model of the strain acts too little there and
Smagorinsky's needs ``C_s = 0.2`` on ``32^3`` and 0.17 on ``64^3``; the
k-equation, whose eddy viscosity reads no strain, and the dynamic model, its
mean ``C_s`` 0.20 and 0.18, are the nearest. At order 6 Smagorinsky's best constant falls from 0.15 on ``32^3`` to
0.125 on ``64^3``, the mesh reaching the dissipation range at the last
station, and the nearest model with it: Vreman's and the Sigma model on
``32^3``, WALE and the dynamic model, which ease off as the flow is resolved,
on ``64^3``, the dynamic model's mean ``C_s`` 0.11. No model is the nearest on
every mesh and space. Averaged along the pathlines, its two averages convected
upwind under PISO, the dynamic model is nearer the experiment on ``32^3`` in
both spaces and alike on ``64^3``, its mean ``C_s`` 0.20 and 0.18 under PISO and
0.13 at order 6; convected centrally, 0.17 and 0.09 on ``32^3`` and 0.12 and
0.17 on ``64^3``. Serially on ``32^3`` a step costs 1.11 to 1.15 times the
run's without a model under a pointwise model, 1.22 to 1.25 under the dynamic
one, 1.25 to 1.33 under the k-equation and 1.39 to 1.43 under its dynamic
form.

## The turbulent channel

Every model, and none, under PISO in a channel between walls at ``y = \pm 1``,
periodic along the stream and across it, driven by a uniform force of one so
that ``u_\tau = 1`` and ``Re_\tau = 1/\nu``, against Moser, Kim and Mansour's
DNS [MoserKimMansour1999](@cite) at ``Re_\tau = 178`` and 392: a box of
``2\pi \times 2 \times \pi`` graded to a first cell of one wall unit on
``32 \times 48 \times 32`` (``\Delta x^+ = 35``, ``\Delta z^+ = 17.5``) and
``48^3``, and ``\pi \times 2 \times \pi/2`` on ``32 \times 64 \times 32`` at
392; `Central` convection, the symmetry-preserving coupling, BDF2 and the
faces' Courant measure. Every run starts from one state without a model, run
from a perturbed profile to ``t = 35`` in units of ``h/u_\tau``, takes 20 more for
its bulk velocity to settle, which takes about ten, and averages the next 15
over the planes and both halves (`channel_3D.jl`). The bulk velocity against the
DNS's:

| run | ``32 \times 48 \times 32`` | ``48^3`` | ``Re_\tau = 392`` |
|---|---|---|---|
| none | +3.4% | +0.4% | +1.7% |
| Smagorinsky, ``C_s = 0.17`` | -9.2% | | |
| Smagorinsky, ``C_s = 0.10`` | -2.6% | | |
| WALE | +7.3% | +2.7% | +4.3% |
| Vreman | +14.0% | | |
| Sigma | +9.6% | +4.4% | +6.0% |
| Sigma, `MaxSpacing` | +16.6% | | |
| dynamic Smagorinsky | +7.4% | | |
| dynamic, Lagrangian | +6.8% | | |
| k-equation | -9.3% | | |
| dynamic k-equation | +6.7% | | |

No model is nearer than the run without one, which on ``48^3`` is the DNS's to
within its average, its mean profile within 0.7% and its stresses' peaks within
7%: a coarse DNS at ``\Delta x^+ = 23`` and ``\Delta z^+ = 12``. Each model that
vanishes at a wall lowers the cross-stream fluctuations and the resolved shear
by more than its modelled shear gives back, so the mean profile steepens, and
each approaches the run without one as the mesh is refined. Smagorinsky's
model, without the wall damping Oblique does not build, fails as it must: its
eddy viscosity is the molecular one's at the first cell, and the mean velocity
is 47% low at ``y^+ = 10``, 30% at ``C_s = 0.10``; the constant k-equation,
whose eddy viscosity reads no strain, fails alike. Toward the wall the eddy
viscosity falls as ``y^{0.1}`` to ``y^{0.2}`` under Smagorinsky's model,
``y^{0.9}`` under Vreman's and ``y^{2.2}`` to ``y^{2.6}`` under WALE and the
Sigma model, steepening toward ``y^3`` further out, as their algebra says. The
dynamic coefficients are clipped at zero in a third of the samples under the
filter's average, 31% for Smagorinsky's coefficient and 35% for the
k-equation's ``C_k``. Averaged along the pathlines Smagorinsky's is held at
zero in 7.3% of them, its averages convected upwind, and in 17.8% convected
centrally, at the cap in 0.33%; and the statistics hardly move:

| average | ``U_b`` | ``U^+`` at ``y^+ = 10``, 30, 100 | ``u'``, ``v'``, ``w'`` | ``-u'v'`` | ``C`` clipped | ``C_s`` at ``y^+ = 10``, 100 |
|---|---|---|---|---|---|---|
| the filter's | +7.4% | +1.9%, +7.9%, +7.9% | 3.10, 0.69, 0.91 | 0.648 | 31.4% below zero | 0.014, 0.098 |
| Lagrangian, upwind | +6.8% | +2.3%, +6.6%, +7.2% | 3.07, 0.70, 0.94 | 0.664 | 7.3% at zero | 0.015, 0.100 |
| Lagrangian, central | +9.9% | +3.2%, +10.6%, +10.3% | 3.12, 0.71, 0.93 | 0.655 | 17.8% at zero | 0.017, 0.118 |

The clipping was not what held the dynamic model back here: the coefficient
by the wall is the filter's, about ``C_s = 0.015`` at ``y^+ = 10``, under any
average, and what the model takes from the fluctuations above the buffer layer
is what a pointwise model that vanishes at the wall takes.

## What a turbulent run needs

**A start.** `TurbulentVelocity` is a random field free of divergence whose
energy spectrum is a stated one [Rogallo1981](@cite): a sum of the box's modes,
each the cosine of a random phase along a random direction normal to its
wavevector, the modes of each shell sharing its energy equally. Its phases
hold no structure, the velocity derivative's skewness zero where a turbulent
flow's is about -0.4 to -0.5, so a run started from it spends its first eddy
turnovers making the structure, while its spectrum drifts. Developed under a
run and rescaled after each interval, `rescaleSpectrum!` holding every shell
to the stated spectrum and clearing the shells beyond the cutoff, it keeps the
spectrum while its phases take the flow's own structure: on ``64^3`` under
PISO for 0.5 of Comte-Bellot and Corrsin's units, rescaled every 0.1, the
skewness went from 0 to -0.24 and settled at -0.20. Rescaling only to the
cutoff of a coarser mesh, the box's corners filled and the field thermalised
there, so a coarser mesh takes the developed field's modes it holds,
`FourierField`, and is rescaled once.

**A spectrum and averages.** `energySpectrum` is the discrete Fourier
transform of the cells' values taken axis by axis, exact for a field of the
box's modes, the energy of each shell of the box's smallest wavenumber; on a
decomposed box each rank transforms its own cells and the sums are added.
`RunningAverage` averages columns of the state and their products over time by
the trapezoidal rule, in every owned cell, from which a Reynolds stress is the
mean product less the product of the means.

**A force.** A channel between periodic ends has no pressure difference to
drive it; `UniformForce` is the mean pressure gradient, and in a stationary
state the walls' shear balances it, so a force of one in the half height's
units makes ``u_\tau = 1``. The bulk velocity it settles at is the flow's to
find, over about ten units of ``h/u_\tau``, and a run's statistics wait for it.
