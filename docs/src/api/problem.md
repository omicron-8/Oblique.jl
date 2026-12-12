# The problem

```@meta
CurrentModule = Oblique
```

A run's problem is its physics and the physics's discretisation in space;
[The spaces](spaces.md) lists the spaces.

```@docs
Problem
layout
```

## Compressible flow

```@docs
NavierStokes
Euler
setConservedFromPrimitive!
```

### Gases and sources

```@docs
IdealGas
OneStepReacIdealGas
OneStepReaction
NoSource
gammaEff
gasConstant
soundSpeed
```

### Mechanisms

A mechanism's elements, species, their thermodynamics and molecular
parameters, read from Chemkin's files or Cantera's YAML, and the ideal mixture
of its species.

```@docs
Mechanism
NASAPolynomials
SpeciesTransport
readChemkin
readCantera
readYAML
IdealGasMixture
speciesIndex
composition
Kinetics
reactCells!
```

### Transport models

```@docs
Inviscid
NewtonianFluid
ConstantViscosity
Sutherland
PowerLawViscosity
FickianDiffusion
CompositeTransport
```

A mixture's transport properties from its species' molecular parameters, and
the laws and the species' diffusion that put them in the flow.

```@docs
TransportFits
CanteraFits
ChemkinFits
ThermalDiffusionRatios
PrandtlConduction
MixtureViscosity
MixtureConductivity
MixtureAveraged
UnityLewis
ConstantLewis
```

### Subgrid models

```@docs
NoSubgrid
Smagorinsky
WALE
Vreman
Sigma
DynamicSmagorinsky
KEquation
DynamicKEquation
FaceFilter
FilterAverage
LagrangianAverage
NoAverage
CubeRootVolume
MaxSpacing
eddyViscosity
dynamicCoefficient
```

### Laws of the wall

```@docs
Spalding
Reichardt
LogLaw
MixingLength
Kader
WallFunction
EquilibriumWall
ResolvedWall
velocityPlus
distancePlus
frictionVelocity
temperaturePlus
```

## Incompressible flow

```@docs
IncompressibleNavierStokes
Boussinesq
NoBuoyancy
UniformForce
NoForce
```

## Low-Mach flow

```@docs
LowMachNavierStokes
Gravity
```

## Heat conduction

```@docs
Diffusion
ConstantDiffusion
thermalDiffusivity
```

## Burgers' equation

```@docs
Burgers
VectorBurgers
```
