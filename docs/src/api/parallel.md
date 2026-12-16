# Threads, ranks and devices

```@meta
CurrentModule = Oblique
```

## Backends

```@docs
SerialExec
ThreadedExec
GPUExec
```

## Communicators

```@docs
SerialComm
MPIComm
nRanks
myRank
allGather
```

## Decomposed grids

```@docs
haloDepth
embeddedHaloDepth
CartesianDecomposition
partitionedGrid
partitionedUnstructGrid
partitionedOctreeGrid
readDecomposedPolyMesh
partitionStat
```

### Owner lists

```@docs
blockPartition
bisectionPartition
mortonPartition
readPartition
readCellDecomposition
```

## The reaction across ranks

```@docs
ShareCells
KeepCells
```

The reductions over the owned cells of every rank, which serial drivers use
too, are in [The run](run.md).
