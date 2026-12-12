# Diffusion and linear solvers

```@meta
CurrentModule = Oblique
```

## The diffusion operator

Diffusion is the conservation law ``\partial U/\partial t + \nabla\cdot F = 0``,
``F = -\alpha \nabla U``, in face form: each face's flux is the face gradient
times ``-\alpha A_f``, gathered per cell, so the operator runs on any mesh that
answers its cells' faces, areas, distances and volumes, a cut mesh included,
where the volume is the fluid's and the area the aperture. Each face contributes
``w_f (U_n - U_c)``, the subtraction before the multiplication, so a uniform
field is exactly steady whatever the apertures, sharper than the flow's
freestream, whose residual multiplies by area first. The explicit operator, the
implicit matrix and the stable step share one weight, the face's conductance
``\alpha A_f/d_f``.

The explicit limit is ``V_c/\sum_f \alpha A_f/d_f``, which a sliver of a cut
cell takes three to four orders of magnitude below the mesh's. The implicit
scheme is to a parabolic sliver what state redistribution is to a hyperbolic
one: unconditionally stable, so its Fourier number is an accuracy target read
against the uncut mesh's scale, and a sliver costs it nothing.

**Second order at an embedded wall** needs the corrected face gradient. A cut
cell's value is an average living at its fluid centroid, while a two-point face
gradient divides by the separation of the box centroids, an ``O(1)`` relative
error per cut face that an elliptic problem spreads over the domain. On
concentric circles the solution's order goes from 1.0 to 1.5 uncorrected to 1.9
to 2.1 corrected, and the corrected annulus at level 5 beats the uncorrected one
at level 7 on wall flux, 0.38% against 1.53%, on 13 times fewer cells.

## The implicit system

An implicit step solves ``(\sigma I - \kappa A) x = b`` over the owned cells and
the ghosts whose interior cell is owned, a ghost's row its condition's relation
to the interior, so the system is nonsymmetric. The operator is applied, not
stored: its interior rows are the explicit operator, so an explicit and an
implicit run cannot describe different physics, and an apply is the solve's one
synchronisation point, a halo exchange.

**What an assembled matrix holds.** A corrected face gradient's correction reads
each cell's gradient, a linear functional over a stencil, which an assembly
written face by face over two cells cannot hold; the apply carries it for free.
So a solver that reads the operator only through its apply, a Krylov method or
Jacobi, solves the corrected system, and one that assembles it solves the
two-point system alone. Two routes put the assembled solvers back in service:

- **Deferred correction**: ``x \leftarrow x + N^{-1}(b - Mx)`` a fixed number of
  passes, ``M`` the operator's own apply and ``N`` the assembled solver, which
  sets the rate and not the answer. The outer loop and the time loop are the
  same iteration, so a steady state is exact at one pass: at a fixed point
  ``Mx = b``. Six inner solvers spanning fourteen orders of magnitude in progress
  a pass reach one steady state to ``1.4 \times 10^{-14}``. The count is fixed
  rather than a tolerance, since a tolerance branches on a reduction.
- **The wide row**: a least-squares gradient is a linear functional of its
  stencil, so the correction's weights go into the matrix, from the same normal
  equations that make the gradient. It widens only where a correction exists;
  on a boxed mesh it is the two-point row, entry for entry. A step costs
  however many corrected applies it takes: twice an iteration for BiCGStab, once
  a pass for deferred correction, never for the wide row, which instead pays in
  fill-in, 1.2 to 1.8 times the two-point LU in 2D but 2.9 to 3.7 times in 3D.

## Iterations

| solver | an iteration | reductions | reproducible on any rank count |
|---|---|---|---|
| Jacobi | an exchange | none | bit for bit |
| Chebyshev | an apply a degree | its bound, a maximum | bit for bit |
| Gauss-Seidel | an exchange a sweep | none | no: block Gauss-Seidel |
| BiCGStab | two applies | five | to the tolerance |
| conjugate gradients | one apply | two | to the tolerance |
| LU | a substitution | none | one rank |

Distributed, Gauss-Seidel holds the halo for a sweep, a different iteration from
the serial one. Its boundary rows are solved outright: over-relaxed with the
interior, SOR on a held wall diverged above ``\omega \approx 1.3``. A stopping
test in the 2-norm is a sum, and shifts the iteration where the tolerance is met
from one rank count to another; the maximum norm is exact. Every exit decision
inside a solve reads a collective, so every rank leaves at the same iteration.

**BiCGStab** [vanderVorst1992](@cite) steers by the inner products of its
residual with the initial one. Over a long solve the two can turn orthogonal to
the last bit: the 512² cavity's pressure under Jacobi met it after 880
iterations, an inner product of ``-3 \times 10^{-33}`` against terms of
``10^{-15}``, below what any order of summing 262 000 rows resolves, so the
answer is rounding, and was exactly zero in a device's order. Where one is
exactly zero it restarts from the current iterate with the current residual as
the initial one; a second before an iteration completes is raised.

**Chebyshev** applies the polynomial of its degree in ``D^{-1}M`` smallest over
``[\lambda_{\max}/r, \lambda_{\max}]`` [Saad2003](@cite), the upper bound
Gershgorin's, the largest of each row's absolute sum over its diagonal. It must
be a bound, for the polynomial grows outside the interval: one from power
iterations a hair short of it diverged. As a multigrid smoother the interval is
the upper three quarters of the spectrum, ``r = 4``, what aggregates of about four
cells do not represent; alone its degree grows as the root of the condition
number.

**Conjugate gradients** [HestenesStiefel1952](@cite) run on the system with its
ghost rows eliminated, symmetric once they are for the pressure operator: the
pinned reference row is solved first, so the iteration sees the symmetric system
of the rest, and the ghosts are recovered after. With the multigrid it takes 1.4
to 1.8 times BiCGStab's iterations for a pressure solve three to six times
cheaper. **The flexible methods**, flexible CG [Notay2000](@cite), GCR
[EisenstatElmanSchultz1983](@cite) and flexible GMRES [Saad1993](@cite), stay
correct when the preconditioner changes between iterations, as a K-cycle does.
**GMRES** [SaadSchultz1986](@cite) is right preconditioned, so the residual it
minimises is the system's own; it did not break down where BiCGStab did, though
with a restart of 30 and Jacobi it stagnated.

## Algebraic multigrid

The hierarchy is built once for an operator, on the host. The first level is
the operator with its ghost rows eliminated exactly; each next one is the
Galerkin product ``P^T A P`` over aggregates of pairwise matching applied twice
[Notay2010](@cite), in the order of the cells' identities and by strengths the
geometry decides, the pinned reference cell alone. Every level's values are
weighted sums of the operator's terms, so a new step re-weights the hierarchy by
gathers and allocates nothing.

A cycle smooths each level before and after its coarse correction, which is
scaled: a piecewise-constant correction falls short by about half for a
Laplacian [Braess1995](@cite), so the pressure's is 1.8, and 1.0 where a time
term weighs on the diagonal, measured best from 0.8 to 1.8 unless the time term
is slight on the coarse levels too. The coarsest level is factorised. A V- or
W-cycle is a fixed linear operator; the K-cycle [NotayVassilevski2008](@cite)
solves each coarse level by two flexible-CG iterations and is not, and keeps its
iterations as the mesh is refined, 11 to 13 on the cut cylinder to D/128 where
the unscaled V-cycle grows to 47.

Decomposed, an aggregate stays within its rank, and the coarsest level is
gathered and solved on every rank: a pressure solve takes 5 iterations at 1 to
64 ranks, where block LU's grow to 141. On a device the hierarchy is kept where
the backend reads it, the coarsest level's visit copying across to the host and
back, which beat a device-side sweep by the launch costs. As BiCGStab's
preconditioner it takes 3 to 9 iterations a pressure solve from 4096 to 262 144
cells, and makes a 3D PISO step 4.5 times cheaper than a direct solve at 48³;
on the momentum it makes a solve 2.8 to 7.3 times cheaper than Jacobi under
BiCGStab, and a diffusion solve about 8 times at 250 000 cells.

## Stiff integration of a cell's chemistry

A cell's chemistry over an interval is a constant-volume adiabatic reactor:
its state the species' concentrations ``c_k``, mol/m³, and the temperature,
its rates the kinetics' ``\dot\omega_k`` and

```math
\frac{dT}{dt} = -\frac{\sum_k u_k \dot\omega_k}{\sum_k c_k c_{v,k}},
```

``u_k`` and ``c_{v,k}`` molar. Its density and energy are fixed, so a split
step writes the partial densities and leaves the energy as it was. The
concentrations' rates sum to zero by mass and by element, which every method
here keeps to round-off as a linear invariant.

**The methods are linearly implicit**, one-step and restarted each interval
from the substep the last one ended with, which is all they keep. A Rosenbrock
method of ``s`` stages solves one matrix a substep,
``W = I/(h\gamma) - J``,

```math
u_i = y + \sum_{j<i} a_{ij} k_j, \qquad
W k_i = f(u_i) + \sum_{j<i} \frac{C_{ij}}{h} k_j,
```

the solution ``y + \sum_i b_i k_i`` and the error estimate
``\sum_i \tilde b_i k_i``: Hairer and Wanner's RODAS, `Rodas4`
[HairerWanner1996](@cite), of order 4 in six stages; Steinebach's `Rodas5P`
[Steinebach2023](@cite), of order 5 in eight; and Rang and Angermann's
`ROS34PW2` [RangAngermann2005](@cite), a W-method of order 3 in four, which
keeps its order with an approximate Jacobian. `LinearlyImplicitEuler` takes a
substep whole and in two halves, keeping the halves; `SEULEX` takes it in 1, 2,
3, 4, 6, ... pieces, one LU factorisation each, and extrapolates them, the
column chosen substep by substep by its work per unit of time. The parts are
shared: a dense LU with partial pivoting, a weighted root-mean-square norm of
`rtol` and `atol`, and Gustafsson's PI controller.

**The Jacobian is analytic.** Its species' columns are each reaction's
derivatives over its slots, a species in two slots counted in each, with the
third body's derivative in each species through its efficiencies, a falloff's
constant differentiated in its third body and a pressure-dependent one in the
pressure, each by a dual number of one partial. The temperature's column is the
dual's derivative through the rate code and the species' polynomials, and the
temperature's row follows by the chain rule. It equals a dual number carried
through the whole right-hand side to 9e-16 on every kind of reaction Cantera's
rate fixtures hold.

Measured on Cantera's reactors, Li et al.'s hydrogen and GRI-Mech 3.0's methane
through their ignition, in pieces of a thousandth of the delay: every method's
delay within 1.5e-8 of Cantera's, the floor the interpolation between pieces
sets, and Rodas5P's states within 1e-11. On the Bari test set's Robertson,
HIRES and van der Pol problems each method reaches its tolerance. Integrated
whole, SEULEX takes the fewest substeps and the least time, 54 ms for
GRI-Mech's ignition at `rtol = 1e-6` against Rodas5P's 125; restarted every
thousandth of the delay, as a split step restarts it, every interval is a
substep or two and the cheapest accurate substep wins: Rodas5P and Rodas4 266
and 262 ms, SEULEX 293, ROS34PW2 333 with errors of 1e-9 against 3e-11.
Rodas5P is the split step's default: the fewest substeps of the Rosenbrock
methods, the most accurate, and at `rtol = 1e-9` half Rodas4's time. A substep
on GRI-Mech 3.0 is 185 µs, its seven right-hand sides 42%, the Jacobian 35%
(5.9 right-hand sides) and the LU 17%; fast arithmetic made the LU slower.

In `Float32`, restarted every thousandth of the delay at Rodas5P's default
`rtol = 1e-6`, the hydrogen reactor ignites within 3.7e-6 of Cantera's delay
and the methane reactor within 8.7e-6, where `Float64` is within 1.5e-8 and
6.3e-9; at 1e-4 and 1e-5 within 1e-6 to 6e-6. A relative tolerance below an ulp
of the state's type is refused by name: at 1e-8 the methane reactor wandered
until its `maxSteps`.

**Alpha-QSS** (`AlphaQSS`, Mott, Oran and van Leer's [Mott2000](@cite)) needs
no Jacobian and no matrix. Each unknown is written ``dy/dt = q - p y``, its
creation rate ``q`` and its destruction rate over itself ``p``, and a substep
takes a predictor and a corrector,

```math
y^p = y_0 + h \frac{q_0 - p_0 y_0}{1 + \alpha_0 p_0 h}, \qquad
y^c = y_0 + h \frac{\tilde q - \bar p y_0}{1 + \bar\alpha \bar p h},
```

``\bar p = (p_0 + p^p)/2``, ``\tilde q = \bar\alpha q^p + (1 - \bar\alpha) q_0``,
with ``\alpha(x) = (180 + 60x + 11x^2 + x^3)/(360 + 60x + 12x^2 + x^3)`` at
``x = p h``, their Padé approximant, one half for an unknown that changes slowly
and one for one that relaxes within the substep. A positive start and creation
rate give a positive state. The substep is accepted where the two agree within
`rtol` of the larger and `atol`, and the next is scaled by the inverse root of
that ratio, the corrector being of second order (the error on a decay chain
falls by 4.0 a halving). It conserves no linear invariant: over Robertson's
problem to 10^11 its components' sum drifts 0.12 at `rtol = 1e-5`. So a
reactor closes itself after each stage, its concentrations scaled to its
density and its temperature taken from its energy by Newton's method, both
kept to round-off and each element only to the tolerance. On the same
ignitions at its default `rtol = 1e-3` the delays are within 4.1e-4
(hydrogen) and 5.0e-4 (methane) of Cantera's and the elements within 1.3e-4
and 8.1e-4, in 3197 and 21 042 substeps against Rodas5P's 1200 and 1534, and
at 1e-4 within 5.8e-5 and 2.3e-5. On a host it costs 2.9 to 3.5 times
Rodas5P's at a split step's half of a microsecond across a hot kernel; what it
saves is memory, a work item holding six of the system's vectors, a kilobyte
for hydrogen and 3.9 kB for GRI-Mech 3.0, where Rodas5P's stages, Jacobian and
LU hold 4.9 and 53.6 kB. On a GH200 (`test/chembench.jl`) it costs 2.5 to 3.9
times Rodas5P's call at a split step's half of a microsecond for hydrogen and
1.2 to 1.7 times for GRI-Mech 3.0, but 0.56 and 0.26 times Rodas5P's step of
a flame of each on a million cells, the flow's half step there being a
substep or two of either and Rodas5P's Jacobian and LU its cost.
