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
reductions, `allGather`, the halo's `exchange!` and `allToAll`; `allToAll!`,
the same between buffers the caller holds, goes through `allToAll` but for
MPI's, which exchanges the buffers themselves.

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

## The reaction across ranks

A mesh is cut by cell count, which balances the flow, whose cost is the same in
every cell. A reaction's is not: a cell's integration takes as many substeps as
its chemistry needs, and on a cellular detonation a rank holding the reaction
zone takes three times what a rank of fresh gas does. A step synchronises after
each phase, the reaction's failure check and each stage's reductions being
collectives, so each phase waits for its slowest rank, and a partition weighted
by each cell's whole cost cannot help: it gives the ranks heavy with chemistry
fewer cells and unbalances the flow instead. It would also be a snapshot of a
cost that moves with the flow.

The reaction is pointwise, each cell's integration independent of its
neighbours', so its cells can be integrated on any rank while the mesh keeps
its partition. Under `ShareCells`, each pass of `reactCells!` (each half of
`Strang`'s step) and of the low-Mach scheme's isobaric reactor begins by
predicting each cell's cost from the substeps it took in the same pass a step
before, kept in the scheme's cache; a cell with none recorded counts one. The
ranks' sums are gathered (`allGather`) and every rank makes the same plan from
them (`sharingPlan`): nothing when the largest is within the tolerance of the
mean, else the ranks above the mean paired with those below in rank order, so
no rank both sends and receives. A sending rank sends the cells from the end of
its owned cells that bring each transfer nearest its amount (`shareCells`). The
cells' states and first substeps are written once, into a buffer of the arena,
a column a cell and each rank's cells together, and that buffer is what goes,
after the counts (`sendCells`, over `allToAll!`); the receiving rank receives
into another, integrates them after its own, and the results go back from the
arena the same way, each rank knowing the counts (`returnCells`). On a device
the columns are packed and unpacked by kernels and staged through the host,
the moved cells being few.

A cell's integration is the same arithmetic on any rank, so the answer is the
one each rank would compute alone, bit for bit, whatever moves; the strategy
is left out of a restart's signature for that reason, as the backend is.

On the cellular detonation's state at four ranks in equal blocks, a step took
13.1 s with each rank's own cells, 81% of a balanced step, and 10.7 s with the
reaction shared, within 1% of balanced, moving 4% of the cells in the first
half and 8% in the second. Replayed from each cell's measured cost, 64 ranks
keep 77% to 83% of a balanced step and share 99%. A flame whose every cell
takes one substep a pass moves nothing.

Nothing a share moves is copied on the heap, because the exchange is a
collective: a rank that stops to collect garbage inside it holds every other.
With each cell's values copied about seven times a way into new arrays, a
shared half allocated 13 to 21 MB a rank at 64 ranks of a cluster node, a
collection of up to 200 ms fell inside an exchange in most halves, and a shared
step took 0.85 s against 0.68 s kept, though its integration loops balanced.

## Collectives

The reductions, every caller of `exchangeHalo!`, `checkFailure`,
`checkOctreeInvariants`, the level diagnostics, `regrid!`, `embedBoundary!`,
`readRestart!`, a shared `writeRestart`, `outputVTK` on a decomposed grid,
`meshQuality`, `surfaceLoads`, `readDecomposedPolyMesh` and `reactCells!` under
`ShareCells` are collectives:
every rank calls them at the same point. Minima and maxima are exact on any rank
count; sums are not. A failure inside a loop is recorded and reduced, so every
rank raises together. A diagnostic that selects cells rather than reducing
values does not survive decomposition, and a refinement indicator is normalised
by a global maximum, never a sum, or the mesh would depend on the rank count.
