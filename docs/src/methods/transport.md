# Transport terms

```@meta
CurrentModule = Oblique
```

A transport model adds the viscous stress, the heat flux and the species'
diffusion to the compressible equations. The model is the physics's, what the
stress and the heat flux are; its discretisation is the space's, how the
gradient at a face is formed.

## The face flux

The term is a second contribution to each face's flux, added after the
numerical flux, so a flux a condition imposes is never overwritten and every
scheme built on the residual carries it in each stage. The cell gradients of the
temperature and the velocity are taken in one least-squares pass over the cells
holding a state of their own, real cells and periodic images: a box's corner
ghosts are filled by no condition, and reading them gave a Couette run 24 m/s of
vertical velocity. At each face, with the face's temperature and velocity the
two cells' means and ``\nabla u`` the face's gradient vector,

```math
\tau = \mu \bigl(\nabla u + \nabla u^T\bigr) + \bigl(\mu_b - \tfrac23 \mu\bigr) (\nabla \cdot u)\, I,
\qquad q = -k \nabla T, \quad k = \frac{\mu c_p}{Pr},
```

the momentum takes ``-\tau \cdot n`` and the energy ``-u \cdot (\tau \cdot n) + q
\cdot n``. The energy is total, so the dissipation ``\tau : \nabla u`` is in the
work's divergence and has no term of its own. The face's gradient vector is the
mean of the two cells' gradients with its normal component replaced by the
corrected normal derivative, ``\bar g + (\partial_n u - \bar g \cdot n)\, n``,
exact for a linear field wherever the face gradient is. At a condition's face
the interior cell's gradient stands for the mean, and the normal derivative is
the difference across the ghost, so the tangential part is first order there. A
periodic ghost holds its image's state and gradient, so its face is an interior
one: taken as a condition's face, it left an ``O(1)`` error in the cells beside a
periodic side.

Sutherland's viscosity, ``\mu_0 (T/T_0)^{3/2} (T_0 + S)/(T + S)``, writes its power
with a square root, which IEEE-754 pins where it does not pin a general power.

## Species diffusion

Fick's law moves every scalar with one diffusivity, ``J_k = -\rho D \nabla S_k``,
the face's density the gas's at the two cells' mean pressure, temperature and
composition. The scalars move through the gas without moving it, so the mass row
gains nothing, and the composition carries its partial enthalpy as energy,
``\sum_k (\partial h/\partial Y_k) J_k``: for the reacting gas
``(c_{p,b} - c_{p,u}) T - Q``. Measured: a Gaussian at rest diffuses as the heat
equation's, errors ``9.8 \times 10^{-4}``, ``1.6 \times 10^{-4}`` and
``1.8 \times 10^{-5}`` at 100, 200 and 400 cells, with the velocity and the
temperature exactly unchanged; a progress variable diffusing at a uniform
temperature leaves it uniform to ``3 \times 10^{-13}`` K, where without the
enthalpy flux it would move by about 140 K.

## A mixture's properties

A mechanism's species state their molecular parameters (`SpeciesTransport`):
the Lennard-Jones well depth ``\varepsilon_k`` and diameter ``\sigma_k``, the
dipole moment ``\mu_k``, the polarizability and the rotational relaxation
number ``Z_{rot,k}`` at 298 K. `TransportFits` turns them into each species'
viscosity and conductivity and each pair's binary diffusivity by Chapman and
Enskog's theory [Kee1986](@cite), at the reduced temperature
``T^* = k_B T / \varepsilon`` and the reduced dipole moment
``\delta^* = \mu^2 / (8 \pi \epsilon_0 \varepsilon \sigma^3)``:

```math
\mu_k = \frac{5}{16} \frac{\sqrt{\pi m_k k_B T}}{\pi \sigma_k^2 \Omega^{(2,2)*}},
\qquad
p \mathcal{D}_{kj} = \frac{3}{16} \sqrt{\frac{2 \pi}{m_{kj}}}
  \frac{(k_B T)^{3/2}}{\pi \sigma_{kj}^2 \Omega^{(1,1)*}},
```

``m_k`` the molecule's mass and ``m_{kj}`` the pair's reduced mass. The
collision integrals are Monchick and Mason's tables [MonchickMason1961](@cite),
interpolated in ``\ln T^*`` through three rows and in ``\delta^*`` by each row's
polynomial, and ``\Omega^{(1,1)*} = \Omega^{(2,2)*} / A^*``. A pair's diameter
and well depth are the means of its species', corrected where one is polar and
the other not. The conductivity adds the translational, rotational and
vibrational parts of the molecule's energy,
``\lambda_k = (\mu_k R / W_k)(\tfrac32 f_{tr} + f_{rot} c_{rot} + f_{vib} c_{vib})``,
the factors from the self-diffusion and from ``Z_{rot}`` scaled from 298 K by
Parker's expression [Kee2003](@cite). Each is fitted at 50 temperatures over the
range every species' thermodynamics covers, as Cantera fits them
[Cantera](@cite): `CanteraFits()`, of degree 4 in ``\ln T`` and weighted, of
``\sqrt{\mu / \sqrt T}``, ``\lambda / \sqrt T`` and ``p \mathcal{D} / T^{3/2}``,
or `ChemkinFits()`, of degree 3, of their logarithms.

A mixture's properties are Wilke's viscosity [Wilke1950](@cite), Mathur, Tondon
and Saxena's conductivity [Mathur1967](@cite) and each species'
mixture-averaged diffusivity,

```math
\mu = \sum_k \frac{X_k \mu_k}{\sum_j X_j \Phi_{kj}},
\quad
\Phi_{kj} = \frac{\left(1 + \sqrt{\mu_k/\mu_j} (W_j/W_k)^{1/4}\right)^2}{\sqrt{8 (1 + W_k/W_j)}},
\qquad
\lambda = \frac12 \left(\sum_k X_k \lambda_k + \frac{1}{\sum_k X_k/\lambda_k}\right),
\qquad
D_k = \frac{\sum_{j \ne k} X_j W_j / W}{\sum_{j \ne k} X_j / \mathcal{D}_{kj}},
```

the mole fractions held at no less than ``10^{-20}``, as Cantera holds them.
The numerator of ``D_k`` is the other species' share of the mass, ``1 - Y_k``,
summed: Cantera forms it as ``(W - X_k W_k)/W``, which in a species nearly pure
cancels to a round-off divided by the floor, 0.3 m²/s for pure carbon dioxide,
where the sum holds the species at its diffusivity in a trace of the rest.

Measured against Cantera 3.1 on Li et al.'s hydrogen, Cantera's hydrogen and
oxygen and GRI-Mech 3.0: the fits' values within ``1.1 \times 10^{-12}`` under
Cantera's fits and ``2.3 \times 10^{-11}`` under Chemkin's, two least-squares
solutions of one system; each species' viscosity, the mixture's viscosity and
conductivity and each species' diffusivity within ``2 \times 10^{-15}`` on
Cantera's own coefficients, each species' viscosity under its fits bit for bit,
and within ``3.4 \times 10^{-13}`` on these, at 299 states from 250 K to 3500 K
and 0.1 to 10 atm, pure species and binary mixtures among them.

## A mixture in the flow

`MixtureViscosity(fits)` and `MixtureConductivity(fits)` are a
`NewtonianFluid`'s laws, and `MixtureAveraged(fits)` its species' diffusion
beside it in a `CompositeTransport`. **Their coefficients are a field of the
stage**: each cell's viscosity, conductivity and diffusivities from its own
state, at every cell that holds a state of its own and at every condition's
ghost, and a face takes its two cells' mean. The mixture rules cost a square
of the species, and formed at the faces they would run once a face, two to
three times as often as once a cell. A
law of the temperature alone, Sutherland's or a constant, is still taken at
the face's mean temperature, and a fluid of a Prandtl number is what it was
bit for bit.

Species ``k``'s mass flux is Hirschfelder and Curtiss's approximation
[HirschfelderCurtiss1954](@cite) with a correction velocity
[CoffeeHeimerl1981](@cite),

```math
J_k = -\rho \frac{W_k}{W} D_k \nabla X_k + \rho Y_k V_c
    = -\rho D_k \left(\nabla Y_k - Y_k W \sum_j \frac{\nabla Y_j}{W_j}\right) + \rho Y_k V_c,
```

the mole fraction's gradient formed from the mass fractions' that the stage
takes, and ``V_c`` the velocity that makes the fluxes sum to zero, divided by
the face's sum of mass fractions so they sum to zero however near one it is.
The energy carries each species' enthalpy with its flux, ``\sum_k h_k J_k``.
`UnityLewis(fluid)` and `ConstantLewis(fluid, Le)` take every species'
diffusivity as the fluid's thermal diffusivity over its Lewis number,
``D_k = \lambda / (\rho c_p Le_k)`` [SmookeGiovangigli1991](@cite), with the
same flux. A subgrid model's eddy viscosity adds ``\mu_t / (\rho\,Sc_t)`` to
each species' diffusivity and ``\mu_t c_p / Pr_t`` to the conductivity. The
step's diffusive limit takes the largest diffusivity of any member: the
stress's, the conduction's ``\gamma \lambda / (\rho c_p)`` and the fastest
species'.

Measured on Cantera's hydrogen and oxygen: each cell's coefficients the
mixture rules' at its state bit for bit; the species' fluxes summing to zero at
every face within ``10^{-14}`` of the largest; a binary mixture of two species
alike but in name, whose density, temperature and pressure stay uniform,
diffusing a sine mode of its composition at second order against its exact
decay; a closed box of no-slip walls conserving its mass, energy and each
element to round-off under all three models. Serially on a box of ``64^2`` or
``20^3`` cells under SSPRK3, a step costs 1.12 to 1.29 times a fluid of
Sutherland's law beside Fick's diffusion at 10 and 16 species and 1.35 to 1.61
times at GRI-Mech 3.0's 53; the coefficients formed at the faces instead would
cost a stage 2.3 times the field's in 2D and 2.8 to 3.2 times in 3D. The field
evaluates each pair's binary diffusivity once, for both species' sums, and
Wilke's pairs take no division.

## The Soret effect

`MixtureAveraged(fits; soret = ThermalDiffusionRatios(mech))` adds the light
species' diffusion along the temperature's gradient as Chemkin forms it
[Kee1986](@cite): species below 5 g/mol, in Li et al.'s hydrogen H, H2 and He,
gain a velocity ``-(D_k \Theta_k / X_k) 
abla T / T`` inside the correction
velocity, so the fluxes still sum to zero, with the thermal diffusion ratio

```math
rac{\Theta_k}{X_k} = \sum_{j 
e k} 	heta_{kj} X_j,
\qquad
	heta_{kj} = rac{15}{2} rac{(2A^* + 5)(6C^* - 5)}{A^* (16A^* - 12B^* + 55)}
  rac{W_k - W_j}{W_k + W_j},
```

``A^*``, ``B^* = (5\Omega^{(1,2)*} - 4\Omega^{(1,3)*})/\Omega^{(1,1)*}`` and
``C^* = \Omega^{(1,2)*}/\Omega^{(1,1)*}`` at the pair's reduced temperature,
from Monchick and Mason's tables [MonchickMason1961](@cite) fitted in
``\ln T^*`` as Cantera fits them: of degree 8 over the rows the mechanism's
temperatures reach, each row at the pair's ``\delta^*`` by its polynomial,
or under `ChemkinFits()` of degree 6 over every row at no dipole. The ratio
over the mole fraction stays finite where the species is absent; it is a
coefficient of the stage's field beside the diffusivities, and the face's
temperature gradient the transport term's own, one more column.

Measured against Cantera 3.1 on Li et al.'s hydrogen and GRI-Mech 3.0, at
random states and through a lean hydrogen flame: each pair's fits within
``2 	imes 10^{-13}`` of Cantera's own under both forms, and the ratios within
``3.2 	imes 10^{-12}``. **Chemkin's ratio is an approximation**, which its
manual calls considerably less accurate than the multicomponent coefficients.
It does not depend on the composition beyond the sum, where the
multicomponent coefficient of Dixon-Lewis's formulation, which Cantera
computes, varies by a factor of 2.5 across a binary: in He-Ar and H2-N2 at
1000 K, Chemkin's is 1.58 and 1.64 times it with the light species in trace,
equal near 60% of it and 0.63 and 0.75 times it with the light species alone,
the monatomic pair alike, so the difference is not the molecules' internal
energy. Through the lean hydrogen flame, of 1% to 3% hydrogen, the
mixture-averaged coefficient ``ho Y_k D_k \Theta_k / X_k`` is 1.55 to 1.62
times Cantera's multicomponent one for H2 and 1.63 to 1.74 times for H.

In that flame, hydrogen in air at an equivalence ratio of 0.4 on Li et al.'s
mechanism, at order 6 on 40 µm: mixture-averaged, 0.23727 m/s against
Cantera's 0.23711, made on uniform grids and extrapolated; with the Soret
effect about 0.2209 m/s, 6.9% slower, where Cantera's multicomponent flame is
4.35% slower with the effect than without (0.23182 against 0.24235 m/s). The
effect by Chemkin's ratios is 1.6 times the multicomponent one, as its
coefficients are. Cantera's flames on its adaptive grid hold 0.2% less
hydrogen at the burnt end than at the inlet and burn 1.4% to 1.5% slow, which
is why the lean references are made on uniform grids.

## The step

The explicit diffusion limit is ``V/\sum_f (\nu A_f/d_f)``,
``\nu = \max(\tfrac43 \mu + \mu_b, \gamma\mu/Pr)/\rho``, every step since it
depends on the state, on the uncut scale on a cut mesh, and combined with the
convective step harmonically, ``1/\Delta t = 1/\Delta t_{conv} + 1/\Delta t_{visc}``:
the minimum of the two was unstable where they are alike, and the harmonic step
is stable to a fraction of 1.3. An embedded wall face is counted, with its own
area over its distance: skipped, the step was 1.5 to 1.7 times too long for the
wall's cells, and a cylinder at Re 20 lost its symmetry.

At an embedded wall the one-sided derivative's spacing is at least a fraction of
the cell's smallest uncut size: a cut cell on the volume floor made the wall
gradient unbounded, and such a cell holds its neighbourhood's value after
redistribution anyway.

## What was measured

| case | result |
|---|---|
| Couette flow | the linear profile to ``10^{-4}``, the wall shear to ``10^{-3}`` |
| heat between isothermal walls | the flux exact to ``10^{-12}`` |
| viscous heating in Couette flow | the parabola ``\mu U^2/(2k)\,(y/H)(1 - y/H)`` second order (``5.5 \times 10^{-2}``, ``1.4 \times 10^{-2}``, ``3.4 \times 10^{-3}`` K off a 3.5 K rise at 8, 16, 32 cells), each wall's heat ``\mu U^2/2H`` to ``10^{-6}`` |
| Stokes' first problem | second order: 2.3%, 0.54%, 0.11% at 40, 80, 160 cells |
| a periodic 2D field | the operator second order |
| a box of slip walls holding a vortex | its energy kept to round-off |
| the flat plate at ``Re_L = 10^4``, Mach 0.3 | skin friction within 0.3% of Blasius downstream from 50×80 on |

## Subgrid models

A subgrid model adds an eddy viscosity to the molecular one in this stress, the
conductivity and a scalar's diffusion. [Subgrid models](subgrid.md) gives the
models, their coefficients and what they measured.
