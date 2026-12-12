#
# What a cell order buys on an unstructured mesh: the same run on the same mesh
# numbered as given, along a Morton curve ('MortonOrder') and by reverse
# Cuthill-McKee ('ReverseCuthillMcKee'). A measurement, not a gate: the orders
# give the same answer bit for bit, which 'test/unit/importedMeshes.jl' holds.
#
#     julia --project=. test/orderbench.jl                       # a shuffled box, serially
#     julia --project=. -t 8 test/orderbench.jl                  # ...and at 8 threads
#     julia --project=. -t 72 test/orderbench.jl cuda            # ...and on a CUDA device
#     julia --project=. -t 72 test/orderbench.jl cuda <mesh>     # a case's polyMesh or a Fluent .msh
#     julia --project=. test/orderbench.jl --side=48             # the box's cells a side, 64 by default
#
# Without a mesh it measures a box of hexahedra from blocks, as built, in i, j,
# k order, and with its cells and internal faces shuffled, a mesher's worst
# order; the shuffled box is then reordered. Each row gives how far apart the
# two cells of an internal face are numbered, the median and the 90th
# percentile, and milliseconds a step and nanoseconds a cell on each backend.
#
# The run is 3D Euler, MUSCL-Hancock with Roe's flux, Barth and Jespersen's
# limiter and a least-squares gradient on the cells sharing a point, a blast
# around the given order's first cell, its walls slip walls. Each time is the
# fastest of up to three repeats of the same steps from the same state, after a
# warm-up that compiles them.
#

using Oblique, Printf, Random

const ARGV   = filter(a -> !startswith(a, "--"), ARGS)
const WANT   = isempty(ARGV) ? "cpu" : lowercase(ARGV[1])
const MESH   = length(ARGV) >= 2 ? ARGV[2] : nothing
const SIDEARG = findfirst(a -> startswith(a, "--side="), ARGS)
const SIDE   = SIDEARG === nothing ? 64 : parse(Int, ARGS[SIDEARG][length("--side=")+1:end])
const NT     = Threads.nthreads()
const STEPS  = 5

if WANT == "cuda"
  @eval using CUDA, KernelAbstractions
elseif WANT != "cpu"
  error("unknown backend ", WANT, ": expected cpu or cuda")
end
const DEVICE = WANT == "cuda"

say(args...) = (println(args...); flush(stdout))

const PROBLEM = Oblique.Problem(Oblique.Euler(dim = 3, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
                                Oblique.FiniteVolume(flux = Oblique.RoeFlux(),
                                                     reconstruction = Oblique.BarthJespersen(),
                                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# The arena: 80 numbers a cell or face, as 'gpubench.jl' has it.
function arenaFor(exec, g)
  n = 80 * max(g.nCells, g.nFaces)
  exec isa Oblique.GPUExec || return Oblique.Workspace(n)
  z = Base.invokelatest(() -> CUDA.zeros(Float64, n))
  return Oblique.Workspace(z)
end

devSync() = DEVICE && Base.invokelatest(() -> CUDA.synchronize())

# A blast of radius a fifth of the mesh's extent around 'centre'.
function blastOn!(integ, centre, radius)
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  U = zeros(Float64, size(integ.U)...)
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = sum((x[d] - centre[d])^2 for d = 1:3) < radius^2
    rho = hot ? 1.0   : 0.125
    P   = hot ? 1.0e6 : 1.0e5
    U[c, L.irho]   = rho
    U[c, L.irhoEt] = rho * th.Cv * P / (rho * th.R)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  return integ
end

function blastOf(g)
  own = Oblique.ownedCells(g)
  c1  = own[argmin([Oblique.domainCellId(g, c) for c in own])]
  x   = [Oblique.cellCentroid(g, c) for c in own]
  ext = maximum(d -> maximum(p -> p[d], x) - minimum(p -> p[d], x), 1:3)
  return Oblique.cellCentroid(g, c1), ext / 5
end

# Milliseconds a step on 'exec': the fastest of up to three repeats of STEPS
# steps from the blast, after a warm-up of as many.
function msPerStep(g, exec)
  ws = arenaFor(exec, g)
  centre, radius = blastOf(g)
  run() = blastOn!(Oblique.init(PROBLEM, Oblique.MUSCLHancock(), g; ws = ws, exec = exec,
                                control = Oblique.StepControl(cfl = 0.3)), centre, radius)
  warm = run()
  for _ = 1:STEPS
    Oblique.step!(warm, Inf)
  end
  best, spent, reps = Inf, 0.0, 0
  while reps < 3 && spent < 60.0
    integ = run()
    GC.gc()
    devSync()
    t0 = time_ns()
    for _ = 1:STEPS
      Oblique.step!(integ, Inf)
    end
    devSync()
    el = (time_ns() - t0) * 1.0e-9
    best, spent, reps = min(best, el), spent + el, reps + 1
  end
  return 1.0e3 * best / STEPS
end

# How far apart the two cells of each internal face are numbered: the median
# and the 90th percentile.
function spread(g)
  d = Int[]
  for f = 1 : g.nFaces
    l, r = Oblique.LCell(g, f), Oblique.RCell(g, f)
    (Oblique.isGhost(g, l) || Oblique.isGhost(g, r)) && continue
    push!(d, abs(l - r))
  end
  sort!(d)
  return d[(length(d) + 1) ÷ 2], d[clamp(round(Int, 0.9 * length(d)), 1, length(d))]
end

# The box's lists with its cells and internal faces shuffled: each face keeps
# its owner, so its points and its geometry are the box's.
function shuffledLists(l; seed = 1)
  rng = MersenneTwister(seed)
  nI  = length(l.neighbour)
  nC  = maximum(l.owner)
  p   = randperm(rng, nC)
  q   = vcat(randperm(rng, nI), nI+1 : length(l.owner))
  faces = Oblique.CSRList([collect(Oblique.entries(l.faces, f)) for f in q])
  return (points = l.points, faces = faces, owner = p[l.owner[q]], neighbour = p[l.neighbour[q[1:nI]]],
          patches = l.patches)
end

boxLists(n) = Oblique.blockMeshLists(Oblique.BlockMesh(
  [Float64(Oblique._cornerBits(Val(3), k)[d]) for k = 1:8, d = 1:3],
  [Oblique.MeshBlock(Tuple(1:8), (n, n, n))]))

const ORDERS = (Oblique.GivenOrder(), Oblique.MortonOrder(), Oblique.ReverseCuthillMcKee())

# The meshes, each a name and a builder taking the order.
meshes = if MESH === nothing
  l  = boxLists(SIDE)
  sl = shuffledLists(l)
  build(lists) = o -> Oblique.UnstructGrid(lists.points, lists.faces, lists.owner, lists.neighbour,
                                           lists.patches; cellOrder = o)
  [("a box of $(SIDE)^3 hexahedra, as built", build(l), (Oblique.GivenOrder(),));
   ("the box shuffled", build(sl), ORDERS)]
else
  read(o) = endswith(MESH, ".msh") || endswith(MESH, ".msh.gz") ?
            Oblique.readFluentMesh(MESH; cellOrder = o) : Oblique.readPolyMesh(MESH; cellOrder = o)
  [(basename(rstrip(MESH, ['/', '\\'])), read, ORDERS)]
end

backends = Any[("serial", Oblique.SerialExec())]
NT > 1 && push!(backends, ("$NT threads", Oblique.ThreadedExec()))
DEVICE && push!(backends, ("device", Base.invokelatest(() -> Oblique.GPUExec(CUDA.CUDABackend()))))

say("orderbench: Julia ", VERSION, ", ", NT, " thread(s), ", DEVICE ? "a CUDA device" : "no device",
    ", ", STEPS, " steps a repeat")
for (name, build, orders) in meshes
  say("\n", name)
  say(@sprintf("  %-20s %9s %9s %9s", "order", "cells", "|L-R| 50%", "90%"),
      join((@sprintf(" | %-26s", b * ": ms a step, ns a cell") for (b, _) in backends)))
  for o in orders
    t = @elapsed g = build(o)
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, Oblique.SlipWall())
    end
    m, p90 = spread(g)
    row = @sprintf("  %-20s %9d %9d %9d", nameof(typeof(o)), g.nInteriorCells, m, p90)
    for (_, exec) in backends
      ms = msPerStep(g, exec)
      row *= @sprintf(" | %12.2f %13.1f", ms, 1.0e6 * ms / g.nInteriorCells)
    end
    say(row, @sprintf("   (built in %.1f s)", t))
  end
end
