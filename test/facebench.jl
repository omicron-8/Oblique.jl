#
# What skipping the faces no owned cell reads buys. A measurement, not a gate,
# on the host and on a device:
#
#     julia test/facebench.jl            # serial, and decomposed ranks in one process
#     julia test/facebench.jl cuda       # ...on a device
#
# The gather reads a face only through an owned cell, so a face with no owned cell
# is computed and thrown away: one buried in a body, or one between two halo
# cells. The second kind's share falls as a rank's piece grows, so the decomposed
# cases run from a few hundred to a few hundred thousand cells a rank.
#
# A face-based mesh numbers the faces an owned cell reads first, and every face
# loop stops at 'nComputedFaces'. Each case runs that mesh twice: as built, and
# claiming every face as computed, which is what the loops did before. The two
# must agree bit for bit, and the time saved is what the skipping is worth.
#
# A Cartesian box numbers its faces by (i, j, k) and computes every face, so its
# rows count the faces and estimate from the face loops' share of a step.
#

using Oblique, Printf

const WANT   = isempty(ARGS) ? "host" : lowercase(ARGS[1])
const DEVICE = WANT != "host"

if DEVICE
  using KernelAbstractions
end

backend = if WANT == "host"
  nothing
elseif WANT == "cpu"
  KernelAbstractions.CPU()
elseif WANT == "cuda"
  @eval using CUDA
  Base.invokelatest(() -> CUDA.CUDABackend())
elseif WANT == "roc"
  @eval using AMDGPU
  Base.invokelatest(() -> AMDGPU.ROCBackend())
else
  error("unknown backend ", WANT, ": expected cpu, cuda or roc")
end

const ARENA  = 60            # doubles per the larger of the cell and face counts
const BUDGET = 0.4           # seconds a timed block aims at
const GAS    = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)

sync() = DEVICE && WANT != "cpu" && KernelAbstractions.synchronize(backend)
say(args...) = (println(args...); flush(stdout))

const START   = time_ns()
const CASES   = Ref(0)
const DIFFERS = Ref(0)         # cases whose two runs are not bit-identical

function devZeros(n)
  z = KernelAbstractions.allocate(backend, Float64, n)
  fill!(z, 0.0)
  return z
end

makeExec() = DEVICE ? Oblique.GPUExec(backend) : Oblique.SerialExec()
arenaFor(g) = (n = ARENA * max(g.nCells, g.nFaces, 8);
               DEVICE ? Oblique.Workspace(devZeros(n)) : Oblique.Workspace(n))

problem(D) = Oblique.Problem(Oblique.Euler(dim = D, thermo = GAS),
                         Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                          gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# --------------------------------------------------------------------------
# The mesh as it was: every face computed.
# --------------------------------------------------------------------------
everyFace(m) = Oblique.withFields(m; nComputedFaces = m.nFaces)

# --------------------------------------------------------------------------
# A set is the grids of one run, one per rank, and the world they share.
# --------------------------------------------------------------------------
struct RunSet
  grids  :: Vector{Any}
  world  :: Any
  integs :: Vector{Any}
end

function blast!(U, g, D)
  L = Oblique.layout(Oblique.Euler(dim = D, thermo = GAS))
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = sum(d -> (x[d] - 0.2)^2, 1:D) < 0.15^2
    rho = hot ? 1.0   : 0.125
    P   = hot ? 1.0e6 : 1.0e5
    U[c, L.irho]   = rho
    for k in L.irhou; U[c, k] = 0.0; end
    U[c, L.irhoEt] = rho * GAS.Cv * P / (rho * GAS.R)
  end
end

collectively(f, set::RunSet) =
  set.world === nothing ? f(1) : Oblique.lockstep(set.world) do r; f(r); end

function startRun(grids, world, D)
  for g in grids, k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
  integs = Any[Oblique.init(problem(D), Oblique.MUSCLHancock(), g; ws = arenaFor(g),
                        control = Oblique.StepControl(cfl = 0.3), exec = makeExec()) for g in grids]
  for (r, g) in enumerate(grids)
    U = zeros(Float64, size(integs[r].U)...)
    blast!(U, g, D)
    copyto!(integs[r].U, U)
  end
  set = RunSet(grids, world, integs)
  collectively(r -> Oblique.sync!(integs[r]), set)
  return set
end

function steps!(set, k)
  collectively(set) do r
    for _ = 1:k; Oblique.step!(set.integs[r]); end
  end
  sync()
end

function timed(set, k)
  t0 = time_ns()
  steps!(set, k)
  return (time_ns() - t0) * 1.0e-9
end

ownedRows(set) = [Array(set.integs[r].U)[[Oblique.isOwned(g, c) for c = 1:g.nCells], :]
                  for (r, g) in enumerate(set.grids)]

# --------------------------------------------------------------------------
# One case: the same mesh twice, one of them the trial, stepped alike.
# --------------------------------------------------------------------------
function compare(name, build, D)
  gb, wb = build()
  gt, wt = build()
  skipped, faces = 0, 0
  for g in gb
    faces   += g.nFaces
    skipped += g.nFaces - Oblique.nComputedFaces(g)
    g.mesh   = everyFace(g.mesh)
  end
  owned = sum(g -> count(c -> Oblique.isOwned(g, c), 1:g.nCells), gb)

  base  = startRun(gb, wb, D)
  trial = startRun(gt, wt, D)
  steps!(base, 2); steps!(trial, 2)                 # compiles, on a case's first size

  t1 = timed(base, 1); timed(trial, 1)
  k  = clamp(ceil(Int, BUDGET / t1), 1, 50)
  tb, tt = Inf, Inf
  for _ = 1:3
    GC.gc()
    tb = min(tb, timed(base, k))
    GC.gc()
    tt = min(tt, timed(trial, k))
  end
  same = ownedRows(base) == ownedRows(trial)
  CASES[] += 1
  same || (DIFFERS[] += 1)

  nsb = 1.0e9 * tb / (k * owned)
  nst = 1.0e9 * tt / (k * owned)
  say(@sprintf("  %-40s %9d %6.1f%% | %9.1f %9.1f %6.1f%%  %s", name, owned,
               100 * skipped / faces, nsb, nst, 100 * (1 - tt / tb),
               same ? "identical" : "DIFFERS"))
  return
end

serial(build) = () -> ([build()], nothing)

function decomposed(build, nR; partition = Oblique.mortonPartition)
  return () -> begin
    gg = build()
    grids, world = gg isa Oblique.OctreeGrid ?
      Oblique.loopbackOctreeGrids(gg, partition(gg, nR); haloDepth = 2) :
      Oblique.loopbackUnstructGrids(gg, partition(gg, nR); haloDepth = 2)
    return (collect(Any, grids), world)
  end
end

function cutOctree(D, level, radius; nR = 0)
  bare() = Oblique.OctreeGrid(zeros(D), ones(D); level = level)
  body   = Oblique.Sphere(fill(0.5, D), radius; tag = 1)
  names  = Dict(Int8(1) => :body)
  nR == 0 && return () -> begin
    g = bare()
    Oblique.embedBoundary!(g, body; names = names)
    return (Any[g], nothing)
  end
  return () -> begin
    gg = bare()
    grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = 2)
    Oblique.lockstep(world) do r
      Oblique.embedBoundary!(grids[r], body; names = names)
    end
    return (collect(Any, grids), world)
  end
end

function unstruct(n)
  vc = zeros(n + 1, n + 1, 2)
  for i in 1:n+1, j in 1:n+1
    vc[i, j, 1] = (i - 1) / n
    vc[i, j, 2] = (j - 1) / n
  end
  return Oblique.UnstructGrid(vc)
end

# --------------------------------------------------------------------------
# The box: counted, and estimated from the face loops' share of a step.
# --------------------------------------------------------------------------
function boxFaceShare(D, N)
  g = Oblique.CartesianGrid(fill(N, D), zeros(D), ones(D))
  set = startRun(Any[g], nothing, D)
  steps!(set, 2)
  integ   = set.integs[1]
  ws      = integ.data.ws
  physics = integ.physics
  nv      = size(integ.U, 2)
  Oblique.releaseAll!(ws)
  slope = Oblique.alloc!(ws, g.nCells, nv, D)
  UfL   = Oblique.alloc!(ws, g.nFaces, nv)
  UfR   = Oblique.alloc!(ws, g.nFaces, nv)
  Ff    = Oblique.alloc!(ws, g.nFaces, nv)
  ex    = integ.exec
  Oblique.reconstruct2nd!(UfL, UfR, g, slope, integ.U, integ.V, false, integ.problem, ws, ex)
  faces() = (Oblique.reconstructFaces!(UfL, UfR, g, slope, integ.U, physics, ex, integ.problem.space.boundary);
             Oblique.faceFlux!(Ff, g, UfL, UfR, 0.0, integ.problem, 1.0e-6, ex); sync())
  best(f) = (f(); minimum((t0 = time_ns(); f(); time_ns() - t0) for _ = 1:5))
  tf = best(faces)
  Oblique.releaseAll!(ws)
  ts = best(() -> (Oblique.step!(integ); sync()))
  return 2 * tf / ts                          # MUSCLHancock visits the faces twice
end

function boxRow(name, D, N, nR, share)
  dec = Oblique.CartesianDecomposition(fill(N, D), zeros(D), ones(D); nRanks = nR, haloDepth = 2)
  grids, _ = Oblique.loopbackGrids(dec)
  skipped, faces = 0, 0
  for g in grids
    m = g.mesh
    faces += g.nFaces
    skipped += count(f -> !Oblique.isOwned(m, Oblique.LCell(m, f)) && !Oblique.isOwned(m, Oblique.RCell(m, f)),
                     1:g.nFaces)
  end
  say(@sprintf("  %-40s %9d %6.1f%% | estimated %6.1f%% of a step", name, N^D,
               100 * skipped / faces, 100 * share * skipped / faces))
end

# --------------------------------------------------------------------------

say("=" ^ 108)
say("facebench -- the faces no owned cell reads: what skipping them saves")
say("  backend : ", DEVICE ? Oblique.GPUExec(backend) : Oblique.SerialExec(),
    ", decomposed ranks stepped in one process")
say("  case    : MUSCLHancock + Roe + BarthJespersen, walls, a blast")
say("=" ^ 108)
say("  times are ns per owned cell and step, each the fastest of three")
say(@sprintf("  %-40s %9s %7s | %9s %9s %7s", "", "owned", "skipped", "all faces", "skipping", "saved"))

say("\nA control, nothing to skip:")
compare("octree level 8, serial", serial(() -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 8)), 2)

say("\nFaces buried in a body, serial:")
for r in (0.2, 0.35), L in (8, 10)
  compare("cut octree level $L, radius $r", cutOctree(2, L, r), 2)
end
for L in (5, 6)
  compare("3D cut octree level $L, radius 0.3", cutOctree(3, L, 0.3), 3)
end

say("\nFaces between halo cells, 2D, 16 ranks:")
for L in (6, 8, 10)
  compare("octree level $L, 16 ranks ($(4^L ÷ 16) a rank)",
          decomposed(() -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = L), 16), 2)
end
compare("octree level 6 to 9, a refined ring, 16 ranks",
        decomposed(() -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 6, maxLevel = 9,
                                        refine = (x, l) -> abs(sqrt((x[1]-0.5)^2 + (x[2]-0.5)^2) - 0.3) < 0.05),
                   16), 2)
for n in (128, 512)
  compare("unstructured $(n)^2, 16 ranks ($(n^2 ÷ 16) a rank)",
          decomposed(() -> unstruct(n), 16; partition = Oblique.bisectionPartition), 2)
end
compare("cut octree level 9, radius 0.25, 16 ranks", cutOctree(2, 9, 0.25; nR = 16), 2)

say("\nFaces between halo cells, 3D, 8 ranks:")
for L in (4, 5, 6, 7)
  compare("octree level $L, 8 ranks ($(8^L ÷ 8) a rank)",
          decomposed(() -> Oblique.OctreeGrid(zeros(3), ones(3); level = L), 8), 3)
end

say("\nThe box, counted (it computes every face; the estimate is the share times its face loops'):")
share2 = boxFaceShare(2, 512)
share3 = boxFaceShare(3, 64)
say(@sprintf("  face loops' share of a step: %.0f%% in 2D, %.0f%% in 3D", 100 * share2, 100 * share3))
for (N, nR) in ((256, 16), (1024, 16), (4096, 16))
  boxRow("box $(N)^2, 16 ranks", 2, N, nR, share2)
end
for N in (32, 64, 128)
  boxRow("box $(N)^3, 8 ranks", 3, N, 8, share3)
end

say("")
say("=" ^ 108)
say(DIFFERS[] == 0 ? string("ALL ", CASES[], " CASES IDENTICAL") :
                     string(DIFFERS[], " OF ", CASES[], " CASES DIFFER"),
    @sprintf("   %.0f s", (time_ns() - START) * 1.0e-9))
say("=" ^ 108)
DIFFERS[] == 0 || exit(1)
