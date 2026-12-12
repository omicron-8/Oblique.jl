# The run

```@meta
CurrentModule = Oblique
```

```@docs
init
sync!
step!
solve!
Workspace
```

## Explicit schemes

```@docs
ExplicitMarchingScheme
EulerExplicit
MUSCLHancock
MUSCLMidpoint
SSPRK2
SSPRK3
LSRK3
LSRK4
Richtmyer
Strang
```

## Implicit schemes

```@docs
ImplicitEuler
CrankNicolson
PISO
PIMPLE
MassFluxContinuity
DilatationContinuity
BackwardEuler
BDF2
```

## The step control

```@docs
StepControl
MayOvershoot
LandOnEnd
SingleStep
```

## Callbacks

```@docs
Callback
EveryTime
EveryStep
AtEnd
```

`Regrid` and `Restart` are callbacks too, listed with what they do, in
[Adaptation](adaptation.md) and [Output and restart](output.md).

## Statistics

```@docs
RunningAverage
average
readAverage!
Recycling
readRecycling!
TurbulentVelocity
energySpectrum
rescaleSpectrum!
FourierField
```

## Diagnostics

```@docs
stableTimeStep
solverIterations
surfaceLoads
thermodynamicPressure
reduceSum
reduceMax
reduceMin
globalSum
```
