# Reacting mixtures

```@meta
CurrentModule = Oblique
```

A reacting mixture is the compressible equations with a mechanism's species
in the state: every species' partial density beside the density, the gas a
mixture of thermally perfect gases, and the reactions a source
[Kee2003](@cite). This page gives the thermodynamics and the kinetics and
where each was checked against Cantera [Cantera](@cite); the mixture's
transport is in
[Transport terms](transport.md), the stiff integration of a cell's chemistry
in [Diffusion and linear solvers](solvers.md), the split step in
[Time marching](time.md), and the double flux, which holds a contact between
unlike gases, in [Face fluxes](fluxes.md).

## A mechanism

`readCantera(path)` reads Cantera's YAML, through a reader of the YAML Cantera
writes, and `readChemkin(path; thermo, transport)` Chemkin's input file with
its thermodynamic database and transport file [Kee1996](@cite). Both give one
`Mechanism`: its elements, its species with their atoms, molar masses and
NASA polynomials of seven or nine coefficients, its reactions in SI units,
and its species' transport parameters where the file states them. Both formats
take reversible and irreversible reactions, a stated reverse rate as a
reaction of its own, as Cantera makes it, third bodies with efficiencies,
falloff and chemically activated reactions by Lindemann's, Troe's and SRI's
forms, pressure-dependent Arrhenius rates (PLOG) and Chebyshev's, and
duplicates; a reaction whose elements do not balance and an unmarked duplicate
are refused by name.

Checked: the YAML reader's parse of every file of Cantera 3.1 against
Cantera's own library's, node for node; GRI-Mech 3.0's Chemkin files and the
YAML `ck2yaml` makes of them one mechanism bit for bit; every ideal-gas phase
of Cantera's files read with its species and every reaction as Cantera reads
it ('test/data/cantera').

## The thermodynamics

Each species' heat capacity, enthalpy and entropy are its NASA polynomials
[McBride1993](@cite) [McBride2002](@cite) of the temperature, seven
coefficients a range,

```math
\frac{c_{p,k}}{R} = a_1 + a_2 T + a_3 T^2 + a_4 T^3 + a_5 T^4, \qquad
\frac{h_k}{R T} = a_1 + \frac{a_2}{2} T + \frac{a_3}{3} T^2 + \frac{a_4}{4} T^3
  + \frac{a_5}{5} T^4 + \frac{a_6}{T}, \qquad
\frac{s_k}{R} = a_1 \ln T + a_2 T + \frac{a_3}{2} T^2 + \frac{a_4}{3} T^3
  + \frac{a_5}{4} T^4 + a_7,
```

or nine, with ``T^{-2}`` and ``T^{-1}`` terms before them. The species' ranges
are merged onto one set of intervals, so a mixture's polynomial on an interval
is its species' weighted sum, and beyond a fit's ends a species' heat capacity
is held at its end value, where Cantera extrapolates the polynomial: the fresh
gas of the detonations at 298 K, two below Li et al.'s fits' range, has
Cantera's enthalpy to 7e-8.

`IdealGasMixture(mech)` is the ideal mixture: its gas constant
``R \sum_k Y_k / W_k``, its heat capacities, enthalpy and internal energy the
mass-weighted sums of its species'. **Its temperature is found from the
energy by Newton's method**, within an interval, a step that would leave it
going to its breakpoint, from a guess of 1000 K, so the answer depends on the
state alone; it stops at a step of a few ulps. Every gas states its ratio of
heat capacities and sound speed at a temperature, which the fluxes, the open
conditions and the characteristic basis read; a mixture's isentrope is
integrated, ``dG = c_p\, dT / c`` for the Riemann invariant ``u - G(T)``.

Checked against Cantera's mixtures: cp, cv, h, e and the molar mass within
7.5e-16 relative; the temperature from the energy within the energy's own
rounding from 20 K to 25 000 K; each species' molar mass, cp, h and s to
round-off on every ideal-gas phase of Cantera's files.

**In the flow** every species is transported with the density, the scalar
block of the state its partial densities, so they sum to the density as the
fluxes carry them: a face's composition is normalised before the flux, and a
negative partial density from a stage is clamped. The positivity limiter on
the face fluxes, `PositivityLimiter()`, keeps each partial density
non-negative as it keeps the density, each linear in the state. A mixture's
tables are placed in the workspace's storage by `init`, so a device reads its
own copy, and a restart names the gas by its species' count and its tables'
CRC32.

## The kinetics

`Kinetics(mech)` is the mechanism's reactions as Cantera computes their
rates, in mol, m and s. Reaction ``j``'s net rate of progress is

```math
q_j = k_{f,j} \prod_k C_k^{\nu'_{kj}} - k_{r,j} \prod_k C_k^{\nu''_{kj}},
\qquad
\dot\omega_k = \sum_j (\nu''_{kj} - \nu'_{kj})\, q_j ,
```

``C_k`` the concentrations, a three-body reaction's rates times its third
body's concentration ``[M] = \sum_k \epsilon_k C_k``, its default efficiency
one and its stated ones over it. The forward constant is Arrhenius's,
``k = A T^b \exp(-T_a / T)``. A falloff reaction blends its low- and
high-pressure constants at the reduced pressure ``P_r = k_0 [M] / k_\infty``,

```math
k = k_\infty \frac{P_r}{1 + P_r} F, \qquad
k_{\mathrm{activated}} = k_0 \frac{1}{1 + P_r} F,
```

``F = 1`` in Lindemann's form [Lindemann1922](@cite), Troe's
``\log_{10} F = \log_{10} F_c / (1 + f_1^2)`` with
``F_c = (1 - a) e^{-T/T_3} + a e^{-T/T_1} + e^{-T_2/T}`` [Gilbert1983](@cite),
and SRI's ``F = d\, (a e^{-b/T} + e^{-T/c})^{X} T^e``,
``X = 1 / (1 + \log_{10}^2 P_r)`` [Stewart1989](@cite). A PLOG rate
interpolates ``\ln k`` linearly in ``\ln p`` between its stated pressures, the
sum of a pressure's expressions, held beyond its ends; a Chebyshev rate is
``\log_{10} k = \sum_{t,p} \alpha_{tp} T_t(\tilde T) T_p(\tilde P)``, the
reduced inverse temperature and log pressure [Venkatesh1997](@cite). The
reverse constant is ``k_r = k_f / K_c``,

```math
\ln K_{c,j} = -\sum_k (\nu''_{kj} - \nu'_{kj}) \frac{g_k^\circ}{R T}
  + \Delta\nu_j \ln \frac{p^\circ}{R T},
```

the species' standard Gibbs energies at the mechanism's standard pressure,
``1/K_c`` taken no larger than Cantera's ``10^{300}``. The reactions are
grouped by kind into tables of arrays, each reaction's species in four
reactant and four product slots, so the rate loops run one kind after another
and never branch on a reaction's kind, and a device reads plain arrays.

Checked against Cantera at 48 to 200 random states of four mechanisms, every
kind of reaction among them: the forward, reverse and equilibrium constants and
the net production rates to 1.1e-13 relative; the production rates' mass sum
and each element's zero to round-off; the net rates zero at Cantera's
equilibrium state, to the equilibrium constants' round-off.

**Explicit in each stage**, the kinetics is the source of every stage, and
the step is limited by the chemistry: over the owned cells, the least of each
present species' concentration over its rate of destruction, joined
harmonically with the flow's limits. A species made from nothing limits
nothing, so a reactor whose radicals are not yet there takes the run's
`maxStep`. Checked: a uniform box is Cantera's constant-volume reactor,
hydrogen's ignition delay within 2e-9 and its state within 2.6e-9 past it,
methane's within 2.1e-11 at half its delay; the one-step gas's tube run as a
mechanism of one reaction to 8e-15; a closed box conserving mass, energy and
each element to round-off. Through a hot kernel's ignition the chemical limit
falls to a fiftieth of the flow's step and past it to a four-hundredth, which
is what the split step removes ([Time marching](time.md)).

## A cell as a reactor

The split step integrates each cell's chemistry as a constant-volume
adiabatic reactor, its density and internal energy fixed, its unknowns the
concentrations and the temperature,

```math
\frac{dC_k}{dt} = \dot\omega_k, \qquad
\frac{dT}{dt} = -\frac{\sum_k u_k \dot\omega_k}{\sum_k C_k c_{v,k}},
```

``u_k`` and ``c_{v,k}`` molar. The concentrations' rates are mass action's own,
so their sums by mass and by element vanish exactly, and every method of
[Diffusion and linear solvers](solvers.md) keeps the density and each element
to round-off. The Jacobian's species columns are analytic, reaction by
reaction over the slots, a third body's derivative through its efficiencies
and a falloff's and a pressure-dependent constant's through a dual number; the
temperature column is a dual number's derivative through the whole rate code,
and the temperature row follows by the chain rule. Checked: the Jacobian
equals a dual number carried through the whole right-hand side to 9e-16 at
every state of the rate fixtures, and Cantera's reactors' ignition delays are
reproduced within 1.5e-8 in pieces of a thousandth of the delay.

## What the examples measure

- `premixed_flame_1D.jl`: freely propagating flames of hydrogen on Li et al.'s
  mechanism [Li2004](@cite) and of methane on GRI-Mech 3.0 [Smith1999](@cite)
  and Smooke's [SmookeGiovangigli1991](@cite), against Cantera's: the
  stoichiometric hydrogen flame within 0.006% at order 6 on 10 um, GRI-Mech
  3.0's within 0.09%, and the splitting's error below 5e-6 of the speed.
- `thermodiffusive_2D.jl`: the thermodiffusive instability of a lean
  hydrogen flame on Burke et al.'s mechanism [Burke2012](@cite) against Berger,
  Attili and Pitsch's dispersion relation [Berger2022](@cite), its shape
  theirs and 14% to 18% above it.
- `detonation_hydrogen_1D.jl`: a hydrogen-oxygen-argon detonation against
  Cantera's Chapman-Jouguet speed and ZND structure, within 0.03% at order 6.
- `detonation_cells_2D.jl`: its cells in Oran et al.'s configuration
  [Oran1998](@cite), on their own mechanism, Burks and Oran's
  [BurksOran1981](@cite), their 3.1 by 5.4 cm at 3.0 by 5.2 cm from about 310
  to 730 us; on Li et al.'s mechanism 2.0 by 3.9 cm.

The mechanisms are in 'test/data/mechanisms', each with the source and terms
its authors state.
