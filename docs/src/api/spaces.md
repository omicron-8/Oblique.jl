# The spaces

```@meta
CurrentModule = Oblique
```

## The finite-volume space

```@docs
FiniteVolume
```

### Face fluxes

For compressible flow:

```@docs
RoeFlux
HLLCFlux
HLLCLMFlux
AUSMFlux
AUSMPlusFlux
SLAU2Flux
LaxFlux
KEEPFlux
RanochaFlux
```

For every physics that states its flux and wave speeds:

```@docs
RusanovFlux
CentralUpwindFlux
```

For Burgers' equation:

```@docs
GodunovFlux
```

### Reconstructions

What is reconstructed:

```@docs
ConservedVars
PrimitiveVars
```

The 1D limiters, and where each takes its ratio from, along each axis of a box
or a duct or from the upwind cell's gradient:

```@docs
Minmod
Superbee
MC
VanAlbada
VanLeer
Ospre
Osher
GenMinmod
Unlimited
AlongLine
UpwindGradient
```

On every mesh:

```@docs
BarthJespersen
Venkatakrishnan
Vertices
FaceCentroids
MultiDirectional
CellStates
CENO
CWENOZ
```

On a box, fifth order along each axis:

```@docs
WENOJS
WENOZ
TENO
ComponentWise
Characteristic
```

### Beside a boundary

```@docs
FaceBoundary
CellBoundary
```

### Positivity

```@docs
PositivityLimiter
NoPositivityLimit
```

### The hybrid and its sensors

```@docs
Hybrid
NoHybrid
Ducros
TENOSensor
ShockEverywhere
```

### Face quadrature

```@docs
FaceCentroid
GaussPoints
```

### The double flux

```@docs
DoubleFlux
NoDoubleFlux
```

## The finite-difference space

```@docs
PointValueFD
ShockCapturing
NoShockCapturing
SplitClosure
RiemannClosure
```

## Incompressible flow's space

```@docs
PressureVelocityFV
Upwind
LinearUpwind
Central
WENOUpwind
Advective
Conservative
CellGradient
FaceReconstruction
SymmetryPreserving
IsotropicCourant
FaceCourant
```

## Heat conduction's space

```@docs
DiffusionFV
faceConductance
diffusionStableStep
```

## Gradients

The cell gradients, which the limiters, the transport terms and the velocity's
correction read, and their stencils:

```@docs
LeastSquares
WeightedLeastSquares
GreenGauss
CentralDifference
FaceNeighbours
CornerNeighbours
WideNeighbours
grad
grad!
```

The gradient at a face, which the transport terms, diffusion and the pressure
equation read:

```@docs
Uncorrected
Corrected
CentralFace
faceGradient
```
