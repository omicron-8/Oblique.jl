# Grids

```@meta
CurrentModule = Oblique
```

## Builders

```@docs
CartesianGrid
CartesianGridBlocked
pictureToGrid
UnstructGrid
OctreeGrid
```

### Cell orders

```@docs
CellOrdering
GivenOrder
MortonOrder
ReverseCuthillMcKee
```

### Meshes of blocks

```@docs
BlockMesh
MeshBlock
ArcEdge
PolyLineEdge
CurveEdge
```

### OpenFOAM's meshes

```@docs
readPolyMesh
readPolyMeshData
PolyMeshData
PolyPatch
```

### ANSYS Fluent meshes

```@docs
readFluentMesh
readFluentMeshData
FluentMeshData
FluentPatch
```

## Geometry

```@docs
cellCentroid
cellVolume
cellSize
nCellVerts
cellVertex
cellSecondMoment
nCellFaces
LCell
RCell
faceArea
faceCentroid
faceNormal
faceDistance
faceSecondMoment
valueLocation
cellCentroids
cellVertexes
```

## Cells and masks

```@docs
domainCellId
isOwned
isNotGhost
ownedCells
ownedFlags
notGhostCells
notGhostFlags
notGhostMask
realStateMask
cellNeedsGradient
isCutCell
isWallFace
```

## The box's indexing

```@docs
gridShape
indexOfIJK
```

## Checks and diagnostics

```@docs
meshQuality
checkBoundarySides
checkOctreeInvariants
levelHistogram
levelReport
```

## Small types

```@docs
SmallVec
CSRList
```
