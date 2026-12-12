# Face fluxes

```@meta
CurrentModule = Oblique
```

Every face flux works in the face's frame: the two face states are rotated so
that the first axis is the face's normal, from the `L` cell toward the `R`
cell, the flux is taken as in one dimension, and the result is rotated back. A
physics with a fixed direction, Burgers' equation, takes the normal instead. In
the frame, with ``u`` the normal velocity, the Euler equations' flux is

```math
F(U) = \bigl(\rho u,\; \rho u^2 + p,\; \rho u v_t,\; (E + p)\,u,\; \rho u S_k\bigr),
```

``v_t`` the tangential velocity and ``S_k`` the scalars. The finite-volume
update of a cell is the sum of its faces' fluxes,
``dU_c/dt = -\frac{1}{V_c}\sum_f \pm A_f F_f``, gathered per cell.

## Riemann solvers

### Roe's flux

Roe's linearisation [Roe1981](@cite) at the Roe-averaged state ``\tilde U``:

```math
F = \tfrac12 (F_L + F_R) - \tfrac12 \sum_k |\tilde\lambda_k|\, \alpha_k\, \tilde r_k,
\qquad \alpha = \tilde R^{-1} (U_R - U_L),
```

the waves ordered ``u - c``, ``u``, ``u + c``, then the shear waves and the
scalars, which travel at ``u``. The acoustic waves take Harten and Hyman's
entropy fix [HartenHyman1983](@cite): with
``\delta = \min(c, \max(0, \tilde\lambda - \lambda_L, \lambda_R - \tilde\lambda))``
from the signed eigenvalues, ``|\lambda|`` below ``\delta`` is replaced by
``(\lambda^2 + \delta^2)/2\delta``. Written with absolute values the fix
switches itself off in the transonic rarefaction it exists for.

In the reacting gas each wave carries the gas's own energy: the entropy wave
the kinetic energy plus how ``\rho e`` moves with the density at fixed
pressure and composition, a composition wave how it moves with ``\rho Y`` at
fixed pressure and density. For one gas of two compositions these are ``-QY``
and ``-Q``, and the scheme is then the ideal gas's Roe flux in the energy
``E + QY``, term for term. Without them a contact's energy flux was 35% off and
a standing Mach 3 shock went to a negative pressure.

In a mixture of thermally perfect gases, ``\rho e = \sum_k \rho_k e_k(T)`` and
``p = \sum_k \rho_k R_k T``, the two derivatives are

```math
e_\rho = e - c_v T, \qquad e_{Y_k} = e_k(T) - c_v T \frac{R_k}{R},
```

``R`` and ``c_v`` the mixture's at the Roe-averaged temperature and
composition, and the frozen sound speed ``\kappa (h - e_\rho)``, with
``\kappa = R / c_v``, is ``\gamma R T``. The two-species mixture of the one-step
gas gives ``-QY`` and the difference of its two species' ``e_{Y_k}``, ``-Q`` where
the two gases are one, so the two runs agree to round-off where their
compositions are reconstructed alike. The characteristic basis takes the same
derivatives.

### HLLC

Toro, Spruce and Speares' three waves [ToroSpruceSpeares1994](@cite), with
Einfeldt's signal speeds [Einfeldt1988](@cite),
``S_L = \min(u_L - c_L, \tilde u - \tilde c)`` and
``S_R = \max(u_R + c_R, \tilde u + \tilde c)``, and Batten et al.'s contact
speed. Two ways of writing it, equal in exact arithmetic, decide what is exact
in floating point:

- **The contact speed about the mean normal velocity**,
  ```math
  S_* = \frac{u_L + u_R}{2} + \frac{p_R - p_L - \tfrac12 (m_L + m_R)(u_R - u_L)}{m_L - m_R},
  \qquad m_K = \rho_K (S_K - u_K),
  ```
  whose correction is exactly zero where the two normal velocities and
  pressures are equal. Batten's own form missed ``u`` by an ulp on 35 of 183
  contacts tried.
- **The star state as a jump from the side's**,
  ```math
  U_{*K} - U_K = \frac{S_* - u_K}{S_K - S_*}
  \bigl(\rho,\; \rho S_K,\; \rho v_t,\; E + \rho S_* (S_K - u_K) + p,\; \rho S_k\bigr)_K,
  ```
  so at a contact at rest the jump is exactly zero and nothing moves.

Every scalar and the tangential momentum ride the mass flux from the upwind
side, so a scalar stays within its bounds at first order. At a standing normal
shock the left signal speed is zero to round-off and the face takes the
upstream flux. ``S_L \le u_L - c_L`` bounds a rarefaction's fan, so it needs no
entropy fix: streams parting at eight times the sound speed keep a positive
density, where Roe's flux fails at twice it.

### HLLC-LM

Fleischmann, Adami and Adams' central form of HLLC on a subsonic face
[FleischmannAdamiAdams2020](@cite):

```math
F = \tfrac12 (F_L + F_R)
  + \tfrac12 \bigl(\phi S_L (U_{*L} - U_L) + |S_*| (U_{*L} - U_{*R}) + \phi S_R (U_{*R} - U_R)\bigr),
\qquad \phi = \sin\Bigl(\min\bigl(1, \tfrac{Ma}{Ma_{\text{limit}}}\bigr)\frac{\pi}{2}\Bigr),
```

``Ma`` the larger of the two normal Mach numbers and ``Ma_{\text{limit}}``
`machLimit`, 0.1 by default. Above the limit the flux is HLLC's, whose
dissipation of a jump of the normal velocity goes as the sound speed: a
boundary layer at Mach 0.3 under the default limit lost its resolved
turbulence on ten cells across it, its skin friction 28% low
(`boundary_layer_3D.jl`). A supersonic face takes
HLLC's upwind flux, so there it is HLLC's bit for bit. The sine is its Taylor
series, within two ulps of the library's, because a device's must be the
host's. The paper writes the Euler equations; carried by the central form a
scalar's two shares of the mass flux can differ in sign below the limit, and a
passive scalar on the 123 tube reached ``[-0.14, 1.14]``, so every scalar rides
the mass flux from the upwind side.

At low Mach number it is a different flux, not a more accurate one, under the
two-stage schemes: on Gresho's vortex it keeps more of the kinetic energy than
HLLC, as the paper reports, but with the acoustic dissipation gone the pressure
decouples from the velocity on the grid scale, and its stable CFL number at
Mach 0.01 falls to 0.23 to 0.45. Under `SSPRK3`, the paper's scheme, or with
the characteristic projection, it holds.

## The AUSM family

The advection upstream splitting methods split the mass flux and the pressure
between the two sides, and carry everything else from the upwind side.

### AUSM and AUSM+

Liou and Steffen's AUSM [LiouSteffen1993](@cite) splits the Mach number and the
pressure with the van Leer polynomials. Liou's AUSM+ [Liou1996](@cite) takes
both sides' Mach numbers on one interface sound speed ``c_{1/2}``, and splits

```math
\mathcal M^\pm(M) = \pm\tfrac14 (M \pm 1)^2 \pm \tfrac18 (M^2 - 1)^2, \qquad
\mathcal P^\pm(M) = \tfrac14 (M \pm 1)^2 (2 \mp M) \pm \tfrac{3}{16} M (M^2 - 1)^2
```

within ``|M| < 1`` and take the upwind values beyond. Three properties follow:
at a contact both Mach numbers are the same, so the face carries the upwind
flux; at rest no mass moves; and at a standing normal shock the interface
speed is the downstream velocity, so the face carries the upstream flux. Each
side's candidate for ``c_{1/2}`` is ``c_*^2 / \max(c_*, u_{in})``, ``u_{in}`` its
velocity into the face, and ``c_{1/2}`` the smaller. The sign matters: written
with ``|u|``, a side flowing out supersonically lowered it too, and on Sod's
tube a cell's pressure went negative on the third step. The critical speed
``c_*^2 = (2c^2 + (\gamma - 1) u^2)/(\gamma + 1)`` is taken from the side's own
sound speed, since the reacting gas's total enthalpy carries ``-QY``.

### SLAU2

Shima and Kitamura's SLAU mass flux with Kitamura and Shima's SLAU2 pressure
flux [KitamuraShima2013](@cite), both Mach numbers on the mean sound speed
``\bar c``:

```math
\dot m = \tfrac12 \Bigl(\rho_L (u_L + |\bar u|^+) + \rho_R (u_R - |\bar u|^-)
         - \frac{\chi}{\bar c} (p_R - p_L)\Bigr), \qquad \chi = (1 - \hat M)^2,
```

```math
p_{1/2} = \frac{p_L + p_R}{2} + \frac{\mathcal P^+_L - \mathcal P^-_R}{2} (p_L - p_R)
        + \sqrt{\tfrac12 (|u_L|^2 + |u_R|^2)}\; (\mathcal P^+_L + \mathcal P^-_R - 1)\, \bar\rho\, \bar c,
```

``\hat M`` the flow speed over the sound speed, at most one, and
``|\bar u|^\pm`` the density-weighted mean speed. The mass flux's pressure term
moves mass even from rest, which runs Toro's tests 3 and 4, a pressure ratio of
``10^5``, where AUSM and AUSM+ empty the low-pressure cell on the first step.
The pressure flux's dissipation scales with the flow speed, not the sound
speed: on Gresho's vortex its pressure error stays at about ``0.05 \rho u^2``
from Mach 0.1 to 0.01, where the others' grow four to five times, and it keeps
96% of the kinetic energy through a revolution at Mach 0.01 against Roe's 36%.

## Central fluxes

Rusanov's flux [Rusanov1961](@cite) and the central-upwind flux
[KurganovNoellePetrova2001](@cite) are written once for every physics, from
what it states of one state: its flux and its smallest and largest wave speed
along the normal.

```math
F_{\text{Rusanov}} = \tfrac12 (F_L + F_R) - \tfrac12 a (U_R - U_L), \qquad
F_{\text{CU}} = \frac{a^+ F_L - a^- F_R + a^+ a^- (U_R - U_L)}{a^+ - a^-},
```

``a`` the largest speed in magnitude of the two states, ``a^+`` the largest
speed over both states and zero, ``a^-`` the smallest and zero. The
central-upwind flux branches where a bound is zero: ``F_L`` where ``a^- = 0``,
``F_R`` where ``a^+ = 0``, the mean where both are, since ``a^+ F_L / a^+`` is
not ``F_L`` in floating point. So on a Burgers bump that does not change sign it
is Godunov's flux. Both weigh the two sides' scalars by non-negative masses,
which keeps a scalar within its bounds at first order.

**On the vector Burgers equation an upwind flux fails.** In the face frame the
flux is ``|u|^2/2`` along the normal and nothing along the tangents, so the
Jacobian's eigenvalues are ``u_n`` and zero, ``D - 1`` times: the tangential
components, which carry the curl, do not move. The HLL flux with zero among its
signal speeds, which the central-upwind flux is on this equation, leaves a
tangential jump alone unless a shock straddles the face, and the curl the
captured shocks deposit was never removed: on `burgulence_2D.jl`'s potential its
error against Hopf and Lax's solution fell at order 0.52 and then 0.15, its mean
curl growing from 3.13 to 5.70 with refinement, where Rusanov's held at 0.88 and
0.85. Before the first shock Rusanov's flux is second order.

Lax and Friedrichs' flux [Lax1954](@cite) is Rusanov's with ``a = \Delta x/(D
\Delta t)``, ``\Delta x`` the face's distance, which makes it the classical
scheme in ``D`` dimensions: stable to a CFL number of ``\sqrt D`` in a gas at
rest and ``1/\sqrt D`` in a fast stream along an axis.

## Split forms

A split form's flux adds no dissipation. `KEEPFlux` is Kuya, Totani and
Kawai's [KuyaTotaniKawai2018](@cite), with ``\{\cdot\}`` the mean of the two
sides:

```math
\dot m = \{\rho\}\{u\}, \quad
F_{\rho v} = \dot m\, \{v\} + \{p\}\, e_n, \quad
F_E = \dot m\, \tfrac12 v_L \cdot v_R + \tfrac12 (p_L u_R + p_R u_L) + \{\rho e\}\{u\},
\quad F_{\rho S} = \{\rho S\}\{u\}.
```

The momentum flux is the mass flux times the mean velocity plus the mean
pressure, so the convective terms move no kinetic energy: a residual's
kinetic-energy rate at a uniform pressure on a periodic mesh is round-off. The
internal energy and scalars carried as ``\{\rho e\}\{u\}`` and
``\{\rho S\}\{u\}`` keep a pressure equilibrium across a jump of composition
where the gases share their heat capacities. `RanochaFlux`
[Ranocha2020](@cite), for an ideal gas, takes the mass flux on the logarithmic
mean density and the energy on the logarithmic mean of ``\rho/p``, which makes
the convective terms produce no entropy too; its logarithmic means are written
as ``(a - b)/(2 \operatorname{atanh} f)``, symmetric exactly.

On a refined octree the two cells' states lower a split flux's order across a
coarse-fine face to 1.2 to 1.5. Where a flow has shocks, the hybrid or the
finite-difference space's shock capturing gives the faces beside them another
flux.

## The double flux

A contact moving at one pressure and velocity between gases of different heat
capacities is not held by a conservative scheme. A cell the contact crosses
mixes the two sides' conserved states, and the mix keeps their pressure only
where the energy per volume is linear in them at that pressure: in a gas of
constant heat capacity, or between two gases at one temperature. Argon at
300 K against nitrogen at 1200 K, moving at 100 m/s, had its pressure
disturbed by 10% to 24% and its velocity by 18% to 49% under every flux here,
at first order and second, and the disturbance did not fall with the mesh.

The double flux of Abgrall and Karni [AbgrallKarni2001](@cite) and Billet and
Abgrall [BilletAbgrall2003](@cite) freezes each cell's gas over a step. The
energy per volume of a gas of perfect-gas mixtures is homogeneous of degree one
in the scalars' densities and the pressure, so at the step's start its tangent
plane is

```math
\rho e \approx \rho A + \sum_k \rho Y_k B_k + \frac{p}{\gamma - 1},
```

with ``\gamma`` the cell's frozen ratio of heat capacities, ``B_k`` the energy
per volume's derivative at fixed density and pressure, ``e_{Y_k}`` above, and
``A`` the offset that puts the cell's own state on the plane. Under it the
pressure is linear in the conserved variables, as in a calorically perfect gas
with formation energies. Every face flux is formed twice, once with each side's
frozen gas and between the face states rebuilt in it from their density,
velocity, pressure and scalars, and each cell is updated by its own side's
flux. The stages of a step hold these energies, so every update and convex
combination is linear in them. At the step's end each cell takes its gas's own
energy at the pressure its frozen gas gives: the pressure is kept, the energy
is not. Under this scheme the contact above keeps its pressure and velocity to
round-off under every flux, a contact of the one-step gas's two heat
capacities likewise, and a bound that clamps a negative partial density acts at
the cell's frozen pressure. Ma, Lv and Ihme carry the same scheme to real
fluids, and the price they report is the one measured here.

**The energy.** One crossing of the contact on a periodic line loses 9.2%,
7.4%, 5.4% and 3.8% of the internal energy at first order on 100 to 800 cells,
and 3.1%, 1.9%, 1.2% and 0.7% at second. A detonation of the one-step gas,
its burnt gas of another heat capacity, loses 0.2% of its energy by 1.2 ms and
its front runs 0.3% behind the conservative scheme's, the lag falling with the
mesh. On a gas of one heat capacity the frozen gas is the gas, and the scheme
is the conservative one to round-off.

**Shocks.** Across a shock the two cells' frozen gases differ, and with them
the two fluxes, so the scheme is not conservative there: a Mach 4 shock in air
at 1500 K stood 0.6 to 0.8 cells from its place, its states 1% to 3% off.
After Wang, Deiterding and Liang, a face whose pressure jumps by more than
`jump` of the lower, 0.1 by default, takes the gas's own flux for both its
cells, and a cell beside such a face keeps its energy. The shock is then the
conservative scheme's, held in place at any jump from 0.02 to 0.5, and a
contact, which carries no pressure jump, keeps the double flux. Shock tubes of
hot air and of nitrogen driving hydrogen converge on the thermally perfect
exact solution as the conservative scheme does, a little nearer in the
velocity, and a nozzle of hot air is its flow to the third digit.

**At a fit's breakpoint.** Nitrogen's two NASA ranges overlap by 2e-4 K at
1000 K, so an energy taken back to a temperature there has two roots. A face
state with a trace of argon found the other one, and a cell whose temperature
sits within the overlap puts a pressure disturbance of 2e-7 in the flow: a
property of the fits, which a conservative scheme never meets, because it never
rebuilds an energy from a pressure.

A step costs 1.1 to 1.3 times the conservative scheme's, for 10 and 53
species: two fluxes a face, and a temperature from each face state's energy.
It is not the default. The combustion codes whose fronts are resolved run the
conservative scheme, and the double flux is for a contact the mesh leaves
under-resolved, behind a shock or in a jet.

## What each holds

| | contact | standing shock | carbuncle | from rest, strong jump | low Mach |
|---|---|---|---|---|---|
| Roe | exact | exact | forms | negative pressure | grows |
| HLLC | exact | exact | none, decouples in Quirk's test | positive | grows |
| HLLC-LM | exact | exact | none | positive | decouples under two-stage schemes |
| AUSM, AUSM+ | exact | AUSM+ exact | none | empties a cell | grows |
| SLAU2 | exact | | none | runs | holds |
| central-upwind | spreads | | none | runs | dissipative |
| Rusanov | spreads most | | none | runs at half the CFL | dissipative |

`bow_shock_2D.jl` runs every upwind and central flux at a Mach 6 bow shock,
against Billig's stand-off.
