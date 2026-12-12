# Decomposition

```@meta
CurrentModule = Oblique
```

Each memory partition has one rank, and no solver routine has a parallel copy:
`solve!`, `advance!` and the conditions run unchanged on N ranks, and **a
decomposed run matches the serial one bit for bit on every owned cell**.

## Communicators

`SerialComm` is the complete one-rank implementation, in the core, so the
default build adds no dependency and a partitioned run can be checked against a
serial one. `LoopbackComm` runs N ranks in one process, each an `@async` task
with a real rendezvous: a step has synchronisation points inside it that a
sequential sweep cannot satisfy, the corrector's sync reading a neighbour's
predictor. Tasks on one thread are scheduled cooperatively, so reductions fold
in rank order, and two ranks reaching different collectives raise, naming both,
where MPI would hang. `MPIComm` adds only the wire. That separation is the
verification argument: loopback equal to serial and MPI equal to loopback check
the decomposition logic and the transport apart. Each communicator states the
reductions, `allGather`, the halo's `exchange!` and `allToAll`.

## The halo

`cellType` is `INTERIOR`, `HALO` or `GHOST`; a halo cell is another rank's, read
by stencils and gradients but not advanced, reduced or written. **Only `U` is
exchanged**: `V` is recomputed and slopes are covered by the halo's depth, since
a halo cell's slope copied from its owner would cost a second exchange a stage
and more traffic. **A gradient is not exchanged**, so it must be computable
locally wherever read, the owned cells and their face neighbours, which is the
`1` in `1 + gradientReach`.

`exchangeHalo!(grid, A, ws, exec)` is one implementation for every grid and
communicator, driven by index lists built at setup: pack the owned cells a
neighbour wants, move them, unpack into the halo. It allocates nothing and
returns at once on an undecomposed grid. The lists are the mesh's
(`mesh.halo`), so a device holds its own copy; under MPI the staging buffers are
the arena's, on the device in a device run, and a build that cannot take device
pointers stages through host copies (`stagesThroughHost`). MPI's `exchange!`
posts every receive before any send and waits on all at once. Underneath is
`exchangeCells!` over lists given explicitly, which the regrid's repartition
reuses; it does not return early on an empty list, since a rank with nothing to
move must still reach the collectives.

`haloDepth(problem, scheme)` comes from the scheme: one for a first-order step,
`1 + stencilReach` for a second-order one, more for the wide reconstructions and
the finite-difference space. It has no default.

## Cutting each mesh

| grid | cutter | owner per cell from |
|---|---|---|
| box | `CartesianDecomposition`, `partitionedGrid` | a closed form; no global mesh is built |
| unstructured | `partitionedUnstructGrid` | `blockPartition`, `bisectionPartition`, `readPartition`, `readCellDecomposition` |
| octree | `partitionedOctreeGrid` | `mortonPartition`, or any of the above through `siblingAligned` |

**A box** is one small immutable value from which every rank derives every
other's layout: rank A's receive list and rank B's send list are the same
intersection of two boxes in the same order, so they agree by construction. The
local grid is the ordinary constructor on the owned box grown by the halo, with
geometry at the global index; neighbours cover all ``3^D - 1`` offsets, a
gradient reaching the diagonals, and a periodic direction wraps. A side of the
piece is wholly a physical boundary or a seam; a named group with no faces on
this rank is left empty, not deleted.

**An unstructured mesh** has no closed form, so the halo is read off the
connectivity: lists are built by global cell identity, both ranks of a pair
enumerating the shared set in ascending identity, so send and receive line up
with no handshake (`globalIdHaloNeighbours`). Faces are kept where both
cells are local, so the outermost halo layer has an incomplete stencil, which
nothing reads. Cells and faces keep their relative global order, so sums run in
the serial order. Every rank holds the whole mesh while it cuts, the known
scaling limit, except for a case `decomposePar` cut, which
`readDecomposedPolyMesh` reads rank by rank: a piece renumbered in the whole
mesh's order by its addressing files, its halo's cells asked of their owners
through a home rank for each point on a processor patch.

**An octree** is built whole and cut along its Morton curve; each rank builds its
piece, owned leaves and their stencil closure, with the one builder, and the
local leaves are the global ones restricted, so faces and stencils keep their
serial order. A group of siblings must be on one rank, or that node never
coarsens on that rank count, silently; `siblingAligned` moves each cut to the
nearest sibling boundary, consecutive in Morton order.

## Collectives

The reductions, every caller of `exchangeHalo!`, `checkFailure`,
`checkOctreeInvariants`, the level diagnostics, `regrid!`, `embedBoundary!`,
`readRestart!`, a shared `writeRestart`, `outputVTK` on a decomposed grid,
`meshQuality`, `surfaceLoads` and `readDecomposedPolyMesh` are collectives:
every rank calls them at the same point. Minima and maxima are exact on any rank
count; sums are not. A failure inside a loop is recorded and reduced, so every
rank raises together. A diagnostic that selects cells rather than reducing
values does not survive decomposition, and a refinement indicator is normalised
by a global maximum, never a sum, or the mesh would depend on the rank count.
