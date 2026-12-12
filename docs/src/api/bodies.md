# Bodies

```@meta
CurrentModule = Oblique
```

## Implicit geometry

```@docs
signedDistance
Halfspace
Sphere
Box
Cylinder
CSGUnion
CSGIntersect
CSGDiff
CSGComplement
Tagged
Translated
Rotated
SampledGeometry
```

## Cut cells

```@docs
embedBoundary!
cutReport
redistributionReport
```

A decomposed grid that will hold a body is built with `embeddedHaloDepth`, in
[Threads, ranks and devices](parallel.md).

## The ghost-cell wall

```@docs
GhostCellWall
wallStencilReport
```
