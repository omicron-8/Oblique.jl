# Linear solvers

```@meta
CurrentModule = Oblique
```

`ImplicitEuler`, `CrankNicolson` and `PISO` solve a linear system a step, by a
solver given to the scheme: `ImplicitEuler(Oblique.BiCGStab(preconditioner =
Oblique.AggregationAMG()))`. A solver is an immutable value, and anything it keeps
between steps, a factorisation say, the run keeps for it.

## The solvers

| solver | what it is |
|---|---|
| `DirectLU(; wide = false)` | an LU factorisation of the assembled matrix, kept until the step, the mesh or a condition changes |
| `BlockLU(; wide = false)` | the LU factorisation of each rank's own block, its halo held at zero: a preconditioner whose effect depends on the decomposition |
| `Jacobi(; nSweeps = 1, omega = 1.0)` | damped Jacobi sweeps, a fixed number |
| `GaussSeidel(; nSweeps = 1, omega = 1.0, symmetric = false)` | Gauss-Seidel sweeps, SOR with `omega > 1`, a backward sweep after each forward one if `symmetric` |
| `Chebyshev(; degree = 2, ratio = 4.0, upper = Gershgorin())` | a fixed polynomial in the diagonally scaled operator, smallest over `[upper/ratio, upper]` |
| `BiCGStab(; preconditioner = NoPreconditioner(), tol = 1e-10, maxIter = 500, norm = MaxNorm())` | the stabilised biconjugate gradient method, for any system |
| `GMRES(; preconditioner, restart = 30, tol, maxIter, norm, orthogonalisation = ModifiedGramSchmidt())` | restarted GMRES, for any system |
| `ConjugateGradient(; preconditioner, tol, maxIter, norm)` | conjugate gradients, for a system symmetric once its boundary rows are eliminated: PISO's pressure |
| `FlexibleCG(...)`, `GCR(; preconditioner, restart = 20, ...)`, `FlexibleGMRES(...)` | Krylov methods that accept a preconditioner that changes from one iteration to the next |
| `AggregationAMG(; smoother = Jacobi(nSweeps = 2, omega = 0.7), cycle = VCycle(), coarseCorrection = OperatorScaling(), cycles = 1, coarsest = 400)` | algebraic multigrid by aggregation |
| `DeferredCorrection(inner; passes = 2)` | a fixed number of corrections around an assembled solver, for an operator the matrix does not hold whole |

## Choosing one

- **The defaults** are where to start: `DirectLU()` for heat conduction, and
  for `PISO` the multigrid under `BiCGStab` and under `ConjugateGradient`.
  [Heat conduction](heat.md) and [Incompressible flow](incompressible.md) say
  when to choose otherwise.
- **The multigrid** is meant to precondition a Krylov method. Alone, give it
  `coarseCorrection = 1` or a `WCycle()`, since a scaled V-cycle can diverge as a
  stationary iteration. Its cycle is `VCycle()`, `WCycle()` or `KCycle()`; the
  K-cycle solves each coarse level by two flexible-CG iterations, so it changes
  from one application to the next and needs `FlexibleCG` or `GCR` around it.
  `smoother = Chebyshev()` is an alternative to damped Jacobi. The coarse
  correction's scale is the operator's by default, 1.8 for the pressure and 1.0
  for the others, and a number overrides it.
- **`ConjugateGradient`** takes a symmetric preconditioner only (`Jacobi`,
  `Chebyshev`, `GaussSeidel(symmetric = true)`, the multigrid with one of
  those) and an operator whose system is symmetric once its ghost rows are
  eliminated, and refuses others by name. With the multigrid it is several
  times cheaper a solve than `BiCGStab` with the same preconditioner.
- **`GMRES`** minimises the residual and does not break down, though a short
  restart can stagnate on a hard system.
  `orthogonalisation = ClassicalGramSchmidt2()` takes fewer reductions, though on
  a GH200 it was the slower of the two.
- **`Chebyshev`** has no inner product, so it is reproducible on any thread or
  rank count. As a solver on its own it needs `ratio` near the system's
  condition number and a degree near its square root.
- **`Jacobi` at a fixed sweep count** gives a decomposed run the serial answer
  bit for bit, which makes it the reference for verification rather than a
  fast solver.

**The stopping test** of the Krylov methods measures the residual in
`MaxNorm()`, `TwoNorm()` or `ScaledMaxNorm()`, each row's residual over its
diagonal, which a system whose rows differ greatly in scale needs, as one
beside a cut cell with very little fluid does. A `Float32` run needs a
tolerance `Float32` can reach, about `tol = 1.0e-5`.

## What runs where

- `DirectLU`, `BlockLU` and `GaussSeidel` are host code, refused on a device by
  name, and so is a Krylov method or a `DeferredCorrection` around one of them. `DirectLU`
  also refuses a decomposed grid, since no rank holds the whole matrix.
- An operator carrying a correction the assembled matrix does not, the
  diffusion operator under `Corrected()` or a `CentralFace`, takes as its
  top-level solver one that applies the operator itself: a Krylov method,
  `Jacobi`, `Chebyshev`, a `DeferredCorrection`, or a `wide = true` LU, which
  puts the correction in the matrix. `DirectLU()`, `BlockLU()` and
  `GaussSeidel` would solve the uncorrected system, and are refused; as
  preconditioners they serve.

`solverIterations(integ)` reports what the last solve cost.

[Diffusion and linear solvers](../methods/solvers.md) describes the methods.
