# A first run

```@meta
CurrentModule = Oblique
```

This page runs a shock tube, a tube of gas at 10 bar beside gas at 1 bar, parted
at its middle at time zero. Then it changes the run one part at a time: a 2D
blast on a box, and the same blast on a refined octree.

## The shock tube

```julia
using Oblique

# 1. The problem: what is solved, and how it is discretised in space.
gas     = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
physics = Oblique.Euler(dim = 1, thermo = gas)
space   = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
problem = Oblique.Problem(physics, space)

# 2. The grid and its boundary conditions.
grid = Oblique.CartesianGrid([200], [0.0], [2.0])
Oblique.setBC!(grid, :left,  Oblique.Zerograd())
Oblique.setBC!(grid, :right, Oblique.Zerograd())

# 3. The run: the marching scheme, the storage, the step control, the callbacks.
L = Oblique.layout(physics)                     # which columns of the state hold what
report(integ, n) = println("t = ", integ.t, "   step ", integ.step,
                           "   mass ", Oblique.reduceSum(integ.grid, integ.U, L.irho) * 0.01)
integ = Oblique.init(problem, Oblique.MUSCLHancock(), grid;
                 ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                 control   = Oblique.StepControl(cfl = 0.8, endPolicy = Oblique.LandOnEnd()),
                 callbacks = (Oblique.Callback(Oblique.EveryTime(2.5e-4), report),))

# 4. The initial condition, in conserved variables.
for c = 1:grid.nCells
  x      = Oblique.cellCentroid(grid, c)[1]
  rho, P = x < 1.0 ? (6.125, 1.0e6) : (0.6125, 1.0e5)
  integ.U[c, L.irho]   = rho
  integ.U[c, L.irhou] .= 0.0
  integ.U[c, L.irhoEt] = P / (gas.gamma - 1)
end
Oblique.sync!(integ)

# 5. The solve.
Oblique.solve!(integ, 1.0e-3)
```

It prints the time, the step count and the gas's mass every quarter of a
millisecond, and takes a few seconds, most of them compiling.

**The problem** is the physics and its discretisation in space. The physics is
the Euler equations in one dimension for an ideal gas whose heat capacity at
constant pressure is 1000 J/(kg K) and whose ratio of heat capacities is 1.4.
The space is the finite-volume method: the state at each face is reconstructed
from the cells on either side with van Leer's limiter, and the flux through the
face is HLLC's. `gradient` is the cell gradient a multidimensional limiter or a
viscous term reads. This run has neither: a 1D limiter takes its slope from the
neighbours along the axis.

**The grid** is a box of 200 cells on [0, 2] m. Its two ends form the
boundary groups `:left` and `:right`, and each gets a condition: `Zerograd()`
copies the cell beside the boundary, so the gas flows freely in and out.

**The run** is built by [`init`](@ref) from the problem, a marching scheme and
the grid. `MUSCLHancock()` is a second-order predictor-corrector scheme. The
keywords give the run:

- `ws`, the workspace, an arena from which the run takes all its arrays. Its
  size is a count of numbers; 65 times the larger of the cell and face counts
  is enough for a second-order flow run.
- `control`, how a step is chosen: 0.8 of the stability limit, and the last step
  shortened so the run lands on the end time.
- `callbacks`, what to do between steps. `Callback(EveryTime(dt), action)`
  calls `action(integ, n)` at the start and then every `dt` of simulated time.

**The initial condition** is written into `integ.U`, the conserved variables,
one row per cell and one column per variable: density, momentum and total
energy per unit volume. [`layout`](@ref) names the columns, so the code never
counts them. The loop runs over every cell of the grid, the ghost cells beyond
the ends included; their values are replaced when the boundary conditions are
applied. [`sync!`](@ref) then computes the primitive variables `integ.V` from
`U` and applies the boundary conditions. Every driver ends its initial
condition with it.

**The solve**, [`solve!`](@ref), steps to the end time, 1 ms, before the shock
reaches the right end. The mass printed is the sum of the density over the
cells times their width, 0.01 m, and stays constant to round-off.

![The shock tube's density at 1 ms beside the exact solution](../assets/first-run.png)

The density at 1 ms against the exact solution of the Riemann problem
[Toro2009](@cite): from
left to right, the undisturbed high-pressure gas, the rarefaction, the contact
surface and the shock. The contact is spread over more cells than the shock,
since nothing steepens it. The script `docs/figures/firstRun.jl` makes the
figure, and `test/unit/exactRiemann.jl` holds the exact solution.

## Changing one part

Each part of the run is a value, and changing it changes nothing else. A
different face flux is one word, `flux = Oblique.AUSMPlusFlux()`. A different
reconstruction is another: `reconstruction = Oblique.Minmod()`.

**A 2D blast.** A disc of gas at 10 bar in a square box of air at 1 bar, walled
on every side:

```julia
physics = Oblique.Euler(dim = 2, thermo = gas)
space   = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
problem = Oblique.Problem(physics, space)
L       = Oblique.layout(physics)

grid = Oblique.CartesianGrid([80, 80], [0.0, 0.0], [1.0, 1.0])
for side in keys(grid.boundaryGroup)
  Oblique.setBC!(grid, side, Oblique.SlipWall())
end

integ = Oblique.init(problem, Oblique.MUSCLHancock(), grid;
                 ws      = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                 control = Oblique.StepControl(cfl = 0.5))
for c = 1:grid.nCells
  x = Oblique.cellCentroid(grid, c)
  P = hypot(x[1] - 0.5, x[2] - 0.5) < 0.15 ? 1.0e6 : 1.0e5
  integ.U[c, L.irho]   = 1.2
  integ.U[c, L.irhou] .= 0.0
  integ.U[c, L.irhoEt] = P / (gas.gamma - 1)
end
Oblique.sync!(integ)
Oblique.solve!(integ, 4.0e-4)
```

Three things changed. The physics has `dim = 2`, so the momentum takes two
columns, `L.irhou` a range of them. The reconstruction is Barth and
Jespersen's limiter, which limits a least-squares gradient over the cell's
face and corner neighbours: a 1D limiter needs a neighbour on each side along
an axis, and a circular blast moves along no axis. And the box's four sides,
`:left`, `:right`, `:bottom` and `:top`, are slip walls.

**The same blast on an octree.** Only the grid changes:

```julia
grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 6, maxLevel = 7,
                      refine = (x, level) -> abs(hypot(x[1] - 0.5, x[2] - 0.5) - 0.3) < 0.15)
```

The tree starts at 64 cells a side and refines once more where `refine` says,
in a ring around the blast. The cells now differ in size, so a total such as
the mass is a sum of each cell's value times [`cellVolume`](@ref). A tree can
also refine and coarsen as the solution moves; [Anatomy of a driver](anatomy.md) and
the guide show how.
