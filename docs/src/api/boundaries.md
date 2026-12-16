# Boundary conditions

```@meta
CurrentModule = Oblique
```

```@docs
setBC!
updateBoundary!
```

## Walls, copies and periodic sides

```@docs
SlipWall
NoSlipWall
Zerograd
Periodic
```

## Compressible openings

```@docs
Inlet
Outlet
Pressure
TotalPressure
NonReflectingOutlet
NonReflectingInlet
StatedFlux
StatedValues
```

## Incompressible openings

```@docs
VelocityInlet
PressureOutlet
ConvectiveOutlet
```

## Held values and heat transfer

```@docs
FixedValue
FixedFlux
HeatTranCoef
ConjugateWall
```

A body's surface takes these conditions too, once embedded: [Bodies](bodies.md).
