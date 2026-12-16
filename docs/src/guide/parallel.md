# Threads, ranks and devices

```@meta
CurrentModule = Oblique
```

Three choices are independent of each other and of the rest of the driver:
**where the loops run**, the backend given to `init` as `exec`; **how the grid
is distributed**, one piece per MPI rank; and **where the state lives**, the
workspace's storage. None changes the answer: a threaded or decomposed run
gives the serial one bit for bit on every owned cell, and a device run to a
few units in the last place.

## Threads

```julia
integ = Oblique.init(problem, scheme, grid; ws, control, exec = Oblique.ThreadedExec())
```

with Julia started as `julia -t 4`. Every threaded loop writes disjoint cells
or faces and no sum is threaded, so the result is bit for bit the serial one at
any thread count. On a 256² second-order step it is 1.86, 3.0 and 4.31 times as
fast at 2, 4 and 8 threads. Threads compose with ranks.

## Ranks

A decomposed run starts as many processes as ranks under `mpiexec`, each
building its own piece of the grid; the rest of the driver is unchanged.

```julia
using Oblique, MPI
comm = Oblique.MPIComm()
dec  = Oblique.CartesianDecomposition(N, x0, x1; nRanks = Oblique.nRanks(comm),
                                  haloDepth = Oblique.haloDepth(problem, scheme))
grid = Oblique.partitionedGrid(dec, Oblique.myRank(comm); comm = comm)
```

```sh
mpiexec -n 4 julia --project=. driver.jl
```

`haloDepth(problem, scheme)` is the halo the scheme needs, and a body needs
`embeddedHaloDepth(problem, scheme)`. A box is cut by a closed form, so no rank
builds the whole mesh. With `SerialComm()` in place of `MPIComm()`, the same
lines give the one-rank grid, which is the serial run.

**The other meshes** are built whole on every rank and then cut:

- an octree by `partitionedOctreeGrid(tree, mortonPartition(tree, nRanks),
  rank; haloDepth, comm)`, an equal cut of the leaves' Morton curve, which keeps
  siblings together so they can coarsen;
- an unstructured grid, imported or not, by `partitionedUnstructGrid(grid,
  owner, rank; haloDepth, comm)`, `owner` one rank from 0 per cell:
  `bisectionPartition(grid, nRanks)`, `blockPartition(grid, nRanks)`, a file of
  one rank a line (`readPartition(file, nCells)`), or the owner OpenFOAM's
  `decomposePar -cellDist` chose (`readCellDecomposition(case)`).

**A case `decomposePar` cut** is read rank by rank instead, each rank its own
`processor<N>` directory, so no rank holds the whole mesh:
`readDecomposedPolyMesh(case; haloDepth, comm)`, on as many ranks as the case
has pieces. The grid is the one `partitionedUnstructGrid` cuts by OpenFOAM's
owner, bit for bit. A periodic case is read whole.

**A driver that runs decomposed**:

- defines the initial condition from `cellCentroid`, never from cell indices,
  which differ between pieces;
- calls the collectives on every rank: the reductions, `outputVTK`,
  `writeRestart(...; shared = true)`, `readRestart!`, `regrid!`,
  `embedBoundary!`, `surfaceLoads` and `meshQuality`;
- prints on rank 0, `Oblique.myRank(comm) == 0`;
- writes VTK pieces per rank with a master file, or one file with
  `single = true`, and restart pieces any rank count reads.

A failure in a per-cell loop is gathered so every rank raises together, rather
than one raising while the others wait. Every mesh is cut by cell count, which
balances the flow; a reaction's cost varies by cell, so the ranks share its
cells apart from the mesh, each half step, by what each cell cost the step
before (`ShareCells`, [Reacting flow](chemistry.md)). `shock_tube_3D.jl` and
`blast_regrid_2D.jl` run under `mpiexec -n 4` once their two lines marked
`# <-- MPI` are uncommented.

## Devices

```julia
using Oblique, KernelAbstractions, CUDA
exec  = Oblique.GPUExec(CUDABackend())
ws    = Oblique.Workspace(CUDA.zeros(Float64, n))
integ = Oblique.init(problem, scheme, grid; ws, control, exec)
U     = Array(integ.U)                            # a host copy, to fill
# ... the initial condition into U ...
copyto!(integ.U, U)
Oblique.sync!(integ)
Oblique.solve!(integ, tEnd)
P = Array(integ.V)[:, L.iP]                       # results, copied back
```

Loading `KernelAbstractions` triggers `ObliqueKAExt`; the driver supplies the
vendor's backend, `CUDABackend()` here, or `KernelAbstractions.CPU()`, which runs the
device code on the host and gives the serial digits. The workspace on the
device puts the state and every temporary there. The mesh is copied once, and
again after a regrid. Build the initial condition in a host array and copy it
in; read results with `Array(...)`, which copies them back. `blast_2D.jl` has the
three lines, marked `# <-- device`.

- A host solver, `DirectLU`, `BlockLU` or `GaussSeidel`, is refused on a device
  by name, so an implicit scheme there solves with a Krylov method, `Jacobi`,
  `Chebyshev` or the multigrid. `PISO`'s default solvers run there.
- `GhostCellWall` is refused.
- A regrid is the host's, on one rank or several: each rank copies its state
  to the host, decides the new mesh, moves the cells the new partition gives
  another rank, and copies the new state back, after which the mesh is copied
  to the device again. A decomposed adaptive run on devices gives the mesh and
  the state of the same run on one device, bit for bit, at any rank count.
- `Recycling` and `RunningAverage` run beside a device run: a recycled inflow
  copies only its plane's rows to the host each step and only the inflow's
  values back, and a running average keeps its sums in the device's memory,
  copied back by `average` and for its file.
- A device's compiler fuses `a*b + c` into one operation where the host rounds
  twice, which is what moves its result a few units in the last place.
- On a GH200 the device passes a serial host at about 3000 cells and reaches
  160 times its speed at a million.

One rank per device: decompose as above, and give each rank its own device. A
cluster's scheduler binds them, as `srun --mpi=pmix -n 4 --gpus-per-task=1 julia
driver.jl`.
