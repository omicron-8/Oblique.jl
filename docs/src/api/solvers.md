# Linear solvers

```@meta
CurrentModule = Oblique
```

## Direct and stationary

```@docs
DirectLU
BlockLU
Jacobi
GaussSeidel
Chebyshev
Gershgorin
DeferredCorrection
```

## Krylov methods

```@docs
BiCGStab
ConjugateGradient
GMRES
FlexibleGMRES
FlexibleCG
GCR
NoPreconditioner
ModifiedGramSchmidt
ClassicalGramSchmidt2
```

## Algebraic multigrid

```@docs
AggregationAMG
VCycle
WCycle
KCycle
OperatorScaling
```

## Stopping norms

```@docs
MaxNorm
TwoNorm
ScaledMaxNorm
```

## Stiff integration

A small stiff system, a cell's chemistry, integrated over an interval in
place on scratch the caller gives.

```@docs
StiffMethod
Rodas4
Rodas5P
ROS34PW2
SEULEX
LinearlyImplicitEuler
AlphaQSS
stiffIntegrate!
stiffWork
stiffScratch
```
