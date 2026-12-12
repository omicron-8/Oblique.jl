#
# What the device buys. A measurement, not a gate -- 'test/gputests.jl' is the
# gate, and this file assumes it passes.
#
#     julia test/gpubench.jl              # KernelAbstractions' CPU backend
#     julia -t 8 test/gpubench.jl         # ...and 'ThreadedExec' at 8 threads
#     julia -t 8 test/gpubench.jl cuda    # ...on a CUDA device
#
# Three numbers, and the third is why the file exists.
#
#   * MILLISECONDS PER STEP for one case on 'SerialExec', 'ThreadedExec' and
#     'GPUExec', swept over mesh size. A speedup at one size is not a result: a
#     device pays a fixed cost per launch, so what means something is where the
#     curves cross and what the throughput settles at.
#   * MEGA-CELL-STEPS PER SECOND, the size-independent unit and the only column
#     comparable between rows.
#   * LAUNCHES PER STEP, counted on the host by a backend that forwards to the
#     serial one. It is a property of the SOLVER's control flow rather than of
#     any backend, so it needs no device, and it is reported per loop FORM
#     because the three do not cost the same.
#   * WHAT ONE LAUNCH COSTS, measured on its own, submitted and drained
#     separately -- so the floor a step sits on is accounted for term by term
#     rather than divided by the launch count and hoped over.
#
# It does not ask for pedantic math. 'gputests.jl' does, because a bit-identity
# gate compares arithmetic and FMA contraction is arithmetic; a benchmark should
# measure the device a driver would actually run, which is the contracted one.
#
# Each row is the fastest of up to three timed repeats, which is what keeps a
# garbage collection out of a coarse mesh's number.
#
# The step count is measured rather than assumed. The warm-up run's own count is
# read from it -- and it compiles everything the timed run needs -- and each
# timed run repeats it from the same initial condition on the same mesh, so the
# two do identical work. A device's 'dt' may differ from the
# host's in the last bit, so each backend divides by its OWN count and a
# disagreement is reported rather than averaged away.
#

using Oblique, KernelAbstractions, Printf

const WANT = isempty(ARGS) ? "cpu" : lowercase(ARGS[1])

backend = if WANT == "cpu"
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

const DEVICE = WANT != "cpu"
const NT     = Threads.nthreads()

# The arena's high-water mark for MUSCLHancock is 47 times the larger of the cell and
# face counts, measured; 80 is that with room for a scheme that stores more.
const ARENA = 80

sync() = DEVICE && KernelAbstractions.synchronize(backend)

devZeros(n) = (z = KernelAbstractions.allocate(backend, Float64, n);
               fill!(z, 0.0); z)

say(args...) = (println(args...); flush(stdout))

# --------------------------------------------------------------------------
# A backend that counts what the solver launches.
#
# Each loop form adds one to a counter and forwards to the serial one, so what
# it reports is the solver's own control flow: how many kernels a step would
# launch on any backend. An empty range is not counted, because 'ObliqueKAExt'
# returns before launching one.
# --------------------------------------------------------------------------
struct CountExec{E<:Oblique.ExecutionBackend} <: Oblique.ExecutionBackend
  inner :: E
  n     :: Vector{Int64}       # forEachCell, forEachChunk, reduceChunks
end

CountExec(inner::Oblique.ExecutionBackend = Oblique.SerialExec()) =
  CountExec(inner, zeros(Int64, 3))

Oblique.nThreads(e::CountExec)            = Oblique.nThreads(e.inner)
Oblique.nChunks(e::CountExec, n::Integer) = Oblique.nChunks(e.inner, n)
Oblique.scratchChunks(e::CountExec, n::Integer, per::Integer, room::Integer) = Oblique.scratchChunks(e.inner, n, per, room)

# 'where {F}': Julia does not specialise on a function argument a method never
# calls, and these forward one.
function Oblique.forEachCell(kernel::F, e::CountExec, range) where {F}
  length(range) >= 1 && (e.n[1] += 1)
  Oblique.forEachCell(kernel, e.inner, range)
end

function Oblique.forEachChunk(kernel::F, e::CountExec, n::Integer, nch::Integer) where {F}
  n >= 1 && (e.n[2] += 1)
  Oblique.forEachChunk(kernel, e.inner, n, nch)
end

function Oblique.reduceChunks(kernel::F, combine, init, e::CountExec, n::Integer) where {F}
  n >= 1 && (e.n[3] += 1)
  return Oblique.reduceChunks(kernel, combine, init, e.inner, n)
end

# --------------------------------------------------------------------------
# The case, which is 'gputests.jl''s blast, so that a row here and a row there
# are the same arithmetic.
# --------------------------------------------------------------------------
makeExec(kind) = kind === :serial ? Oblique.SerialExec()   :
                 kind === :thread ? Oblique.ThreadedExec() :
                 kind === :count  ? CountExec()        :
                                    Oblique.GPUExec(backend)

const PROBLEM = Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
                            Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

arenaFor(exec, n) = exec isa Oblique.GPUExec ? Oblique.Workspace(devZeros(n)) : Oblique.Workspace(n)
arenaFor(exec, g::Oblique.Grid) = arenaFor(exec, ARENA * max(g.nCells, g.nFaces, 8))

# A run from the start on 'g', whose walls are attached. A repeat is a new run
# on the same arena.
newRun(g, exec; ws = arenaFor(exec, g), callbacks = ()) =
  Oblique.init(PROBLEM, Oblique.MUSCLHancock(), g; ws = ws, control = Oblique.StepControl(cfl = 0.3),
           exec = exec, callbacks = callbacks)

wallsOn!(g) = for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end

function blastOn!(integ; centre = (0.5, 0.5), radius = 0.2)
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  U  = zeros(Float64, size(integ.U)...)
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = (x[1]-centre[1])^2 + (x[2]-centre[2])^2 < radius^2
    rho = hot ? 1.0   : 0.125
    P   = hot ? 1.0e6 : 1.0e5
    U[c, L.irho]   = rho
    for k in L.irhou; U[c, k] = 0.0; end
    U[c, L.irhoEt] = rho * th.Cv * P / (rho * th.R)
  end
  copyto!(integ.U, U)
  return integ
end

# 'dt' is CFL times the finest spacing over the fastest wave, so this end time
# takes about twenty steps whatever the mesh -- which is what keeps the rows
# comparable and the coarse ones from being all start-up.
tEndFor(nFinest) = 0.005 / nFinest

function timeOne(build, kind, tEnd)
  g     = build()
  ex    = makeExec(kind)
  ws    = arenaFor(ex, g)
  warm  = blastOn!(newRun(g, ex; ws = ws))
  Oblique.solve!(warm, tEnd)                      # also the warm-up: this is what compiles it
  steps = warm.step

  # The fastest of up to three repeats, stopping once half a second has been
  # spent measuring. A coarse mesh's run is short enough that one garbage
  # collection doubles it, and the minimum is the only summary a pause cannot
  # move; a fine mesh is long enough that once is already the minimum.
  best  = Inf
  spent = 0.0
  reps  = 0
  while reps < 3 && spent < 0.5
    integ = blastOn!(newRun(g, ex; ws = ws))  # the same initial condition again
    GC.gc()
    sync()
    t0 = time_ns()
    Oblique.solve!(integ, tEnd)
    sync()
    el     = (time_ns() - t0) * 1.0e-9
    best   = min(best, el)
    spent += el
    reps  += 1
  end
  return (1.0e3 * best / steps, steps, g.nCells)
end

function launchesPerStep(build, tEnd)
  g     = build()
  e     = makeExec(:count)
  integ = blastOn!(newRun(g, e))
  fill!(e.n, 0)                               # the run's own launches, and no setup's
  Oblique.solve!(integ, tEnd)
  steps = integ.step
  return (e.n[1] / steps, e.n[2] / steps, e.n[3] / steps)
end

# --------------------------------------------------------------------------
# What one launch costs, on its own.
#
# The sweep measures a whole STEP, so it cannot say whether the floor is 48
# submissions at eighty microseconds or five reductions at seven hundred -- and
# those have opposite answers: fuse the loops, or fix 'reduceChunks', which is
# the one form that still synchronizes: its groups combine their chunks on the
# device, and their results are copied back and combined on the host.
#
# The clock stops BEFORE the queue is drained, so what a submitted row reports
# is the cost to the HOST of handing over a launch. The drained row adds one
# synchronize, and the difference between them is the wait a launch saves by not
# synchronizing, forty-three times a step. On a host backend the two are equal by
# construction, KernelAbstractions' CPU launch being synchronous already.
# --------------------------------------------------------------------------
const SINK = Ref{Any}(nothing)

function perCall(f, n)
  f(); sync()                                 # compile, and start from a quiet device
  best = Inf
  for _ = 1:5
    sync()
    t0 = time_ns()
    for _ = 1:n; SINK[] = f(); end
    el = time_ns() - t0                       # stopped before the drain below
    sync()
    best = min(best, el / n)
  end
  return best * 1.0e-3                        # microseconds
end

# 'nCell' and 'nFace' are the 16² row's own sizes, so that the accounting below
# adds up the same launches that row actually performs.
groupSize(::Oblique.GPUExec{B,R,GS}) where {B,R,GS} = GS

function launchCosts(nCell, nFace)
  # Bound to a grid, as a run's backend is, so a reduction reuses its buffers.
  gpu = Oblique.bindDevice(Oblique.GPUExec(backend), Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0]))
  z   = devZeros(max(nCell, nFace))
  zb  = devZeros(1_052_676)
  say("")
  say("What one launch costs on its own (a body that writes one array, so this is")
  say(@sprintf("the path and not the work), at the 16%s row's own %d cells and %d faces:",
               "^2", nCell, nFace))

  cell   = perCall(200) do
    Oblique.forEachCell(gpu, 1:nCell) do i; z[i] = 1.0; end
  end
  celled = perCall(200) do
    Oblique.forEachCell(gpu, 1:nCell) do i; z[i] = 1.0; end
    sync()
  end
  chunk  = perCall(200) do
    Oblique.forEachChunk(gpu, nFace) do lo, hi, ic; z[lo] = Float64(hi); end
  end
  red    = perCall(200) do
    Oblique.reduceChunks(min, Inf, gpu, nCell) do lo, hi, _
      m = Inf; for i = lo:hi; m = min(m, z[i]); end; m
    end
  end
  redBig = perCall(20) do
    Oblique.reduceChunks(min, Inf, gpu, length(zb)) do lo, hi, _
      m = Inf; for i = lo:hi; m = min(m, zb[i]); end; m
    end
  end
  alloc  = perCall(200) do
    KernelAbstractions.allocate(backend, Float64, 8)
  end

  # What a reduction is MADE of, because 'reduceChunks' is ten submissions on a
  # GH200 and the step's floor turns on which part that is. A reduction is a
  # launch and one copy back of a result for each group of chunks; it allocates
  # nothing, its buffers kept with the grid's device copy, which the
  # allocation's row says it saves.
  nch   = cld(Oblique.nReduceChunks(gpu, nCell, Float64), groupSize(gpu))
  part  = devZeros(nch)
  hostP = Vector{Float64}(undef, nch)
  copy1 = perCall(200) do
    copyto!(hostP, part)
  end

  # And what a QUEUE costs, which is the question the per-launch numbers cannot
  # answer: a step submits 48 launches and drains once, not 48 times. If a chain
  # costs the same per launch as one submission does, the queue is free and the
  # step's remainder is the bodies executing; if it costs more, the submission
  # RATE is the floor and fusing loops is the remedy.
  chain = perCall(20) do
    for _ = 1:48
      Oblique.forEachCell(gpu, 1:nCell) do i; z[i] = 1.0; end
    end
    sync()
  end

  for (label, us) in (("forEachCell, submitted", cell),
                      ("forEachCell, submitted and drained", celled),
                      ("forEachChunk, submitted", chunk),
                      ("reduceChunks", red),
                      ("reduceChunks, at 1052676 elements", redBig),
                      ("a device allocation on its own", alloc),
                      (string("a copy back of ", nch, nch == 1 ? " group's result" : " groups' results"), copy1),
                      ("48 submitted, drained once, per launch", chain / 48))
    say(@sprintf("  %-38s %9.2f us", label, us))
  end
  say(@sprintf("  %-38s %9.2f us", "so one synchronize costs", celled - cell))
  say(@sprintf("  %-38s %9.2f us", "...and a reduction beyond its launch",
               red - cell))
  return (cell, chunk, red)
end

const HEAD = @sprintf("  %-28s %9s %6s %11s %11s %11s %8s %9s",
                      "", "cells", "steps", "serial", "thrd(" * string(NT) * ")",
                      DEVICE ? "device" : "KA cpu", "dev/ser", "dev Mcs/s")

function row(label, build, tEnd)
  res = Dict{Symbol,Tuple{Float64,Int,Int}}()
  for k in (:serial, :thread, :device)
    res[k] = timeOne(build, k, tEnd)
    GC.gc()
  end
  ms   = Dict(k => res[k][1] for k in keys(res))
  st   = [res[k][2] for k in (:serial, :thread, :device)]
  n    = res[:serial][3]
  mcs  = n * 1.0e-6 / (ms[:device] * 1.0e-3)
  note = all(s -> s == st[1], st) ? "" : string("   step counts differ: ", st)
  say(@sprintf("  %-28s %9d %6d %8.2f ms %8.2f ms %8.2f ms %7.2fx %9.2f",
               label, n, st[1], ms[:serial], ms[:thread], ms[:device],
               ms[:serial] / ms[:device], mcs), note)
  return ms[:device]
end

# A case is a builder of its grid, walls attached; each backend gets its own.
cartCase(N) = () -> begin
  g = Oblique.CartesianGrid([N, N], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  return g
end

octCase(level; maxLevel = level, refine = nothing) = () -> begin
  g = refine === nothing ?
      Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level) :
      Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level, maxLevel = maxLevel,
                     refine = refine)
  wallsOn!(g)
  return g
end

unstructCase(N) = () -> begin
  vc = zeros(N + 1, N + 1, 2)
  for i = 1:N+1, j = 1:N+1
    vc[i, j, 1] = (i - 1) / N
    vc[i, j, 2] = (j - 1) / N
  end
  g = Oblique.UnstructGrid(vc)
  wallsOn!(g)
  return g
end

cutCase(level) = () -> begin
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level, maxLevel = level)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  wallsOn!(g)
  return g
end

# --------------------------------------------------------------------------

say("=" ^ 100)
say("gpubench -- what the device buys")
say("  backend : ", Oblique.GPUExec(backend))
say("  threads : ", NT,
    NT == 1 ? "  (so the threaded column is serial plus the backend's own overhead)" : "")
say("  arena   : ", ARENA, " x max(nCells, nFaces) doubles")
say("=" ^ 100)

# First, because it is what the sweep below has to be read against.
say("")
say("Launches per step, on the host -- the solver's control flow, not a backend's:")
say(@sprintf("  %-30s %11s %12s %12s %8s", "", "forEachCell", "forEachChunk",
             "reduceChunks", "total"))
launches = Dict{String,NTuple{3,Float64}}()
for (label, build, n) in (("CartesianGrid, MUSCLHancock + Roe", cartCase(32),     32),
                          ("OctreeGrid, uniform",               octCase(5),       32),
                          ("UnstructGrid",                      unstructCase(32), 32),
                          ("cut cells + redistribution",        cutCase(5),       32))
  c = launchesPerStep(build, tEndFor(n))
  launches[label] = c
  say(@sprintf("  %-30s %11.1f %12.1f %12.1f %8.1f", label, c[1], c[2], c[3], sum(c)))
end

# The 16² grid, built once so the costs above are measured at its own sizes.
costs = let g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  launchCosts(g.nCells, g.nFaces)
end

say("")
say("CartesianGrid, MUSCLHancock + Roe, swept over size:")
say(HEAD)
smallest = 0.0
for N in (16, 32, 64, 128, 256, 512, 1024)
  global smallest
  ms = row(string(N, "^2"), cartCase(N), tEndFor(N))
  if N == 16; smallest = ms; end
end

# The accounting, which is the point of the two sections above. The launch counts
# times the launch costs is the PATH; the rest of the step is the bodies doing
# their own work, which the probes above deliberately do not do. So on a host
# backend the remainder is large and that is correct -- MUSCLHancock and Roe cost real
# host time over 324 cells. What the split inside the path answers is the
# question the sweep cannot: whether the floor is the submissions or the
# reductions, which have opposite remedies.
let L = launches["CartesianGrid, MUSCLHancock + Roe"], (cell, chunk, red) = costs
  path  = L[1]*cell + L[2]*chunk + L[3]*red
  loops = L[1]*cell + L[2]*chunk
  say(@sprintf("  16^2 step: %.3f ms measured, of which %.3f ms is the launch PATH",
               smallest, 1.0e-3 * path))
  say(@sprintf("             %.1f x %.2f + %.1f x %.2f + %.1f x %.2f us",
               L[1], cell, L[2], chunk, L[3], red))
  say(@sprintf("             within it: submissions %.0f%%, reductions %.0f%%",
               100 * loops / path, 100 * (path - loops) / path))
  say("             the remainder of the step is the bodies' own work")
end

say("")
say("The other grid types, one size each:")
say(HEAD)
row("OctreeGrid, uniform level 8", octCase(8), tEndFor(256))
row("OctreeGrid, level 6 to 8", octCase(6; maxLevel = 8, refine = (p, l) -> p[1] < 0.5),
    tEndFor(256))
row("UnstructGrid, 128^2", unstructCase(128), tEndFor(128))
row("cut cells, octree level 7", cutCase(7), tEndFor(128))

# --------------------------------------------------------------------------
# What a regrid costs, which is what the adaptive row's remaining design
# question turns on.
#
# A regrid is host-side by design and does not get faster on a device,
# while a step does -- so its price is best read in STEPS, and on a device that
# is the host's ratio multiplied by the speed-up. The three terms are measured
# apart because they have different answers: the solution's ROUND TRIP to the
# host, the RESIDENCY rebuild (every connectivity array moved again, for the
# mesh the regrid just built) and what is left, which is the decision, the mesh
# build and the remap -- all of it host work that no design discussed so far
# would make faster.
# --------------------------------------------------------------------------
function regridCost(level, maxLevel)
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level, maxLevel = maxLevel)
  wallsOn!(g)
  ex = makeExec(:device)
  ws = arenaFor(ex, g)
  iP = Oblique.layout(PROBLEM.physics).iP
  ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, iP)),
                      interval = 1, refineAbove = 0.2, coarsenBelow = 0.05,
                      maxLevel = maxLevel)

  tEnd = tEndFor(1 << maxLevel)
  settle = blastOn!(newRun(g, ex; ws = ws, callbacks = (Oblique.Regrid(ad),)))
  Oblique.solve!(settle, tEnd)                    # warm, and settle

  # A step on the mesh the regrids left behind: one run from the state they
  # left to warm, and one from where that ended to time.
  from(run) = (integ = newRun(g, ex; ws = ws); copyto!(integ.U, run.U); integ)
  warm = from(settle)
  Oblique.solve!(warm, tEnd)
  d = from(warm)
  Oblique.releaseAll!(ws)
  sync(); t0 = time_ns()
  Oblique.solve!(d, tEnd)
  sync(); step = (time_ns() - t0) * 1.0e-9 / d.step

  # The two terms that repeat, which are the two a design could move.
  rebuild = perCall(3) do
    Oblique.refreshDevice!(g.device, g.mesh); nothing
  end
  trip = perCall(3) do
    Oblique.storeLike(d.V, Array(d.U))
  end

  # 'd' has no callbacks, so it is not the type of run the settling one compiled
  # the regrid for. Compile it on a throwaway grid of the same type first, or
  # the first row times the compiler.
  let gw = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level, maxLevel = maxLevel)
    wallsOn!(gw)
    w = blastOn!(newRun(gw, ex))
    Oblique.sync!(w)
    Oblique.regrid!(w, ad)
  end

  # One regrid, which cannot be repeated: it changes the mesh it is timed on.
  nBefore = g.nInteriorCells
  Oblique.releaseAll!(ws)
  sync(); t1 = time_ns()
  Oblique.regrid!(d, ad)
  sync(); reg = (time_ns() - t1) * 1.0e-9

  say(@sprintf("  level %d to %-2d %6d -> %-6d cells  step %8.3f ms  regrid %8.2f ms = %6.1f steps",
               level, maxLevel, nBefore, g.nInteriorCells, 1.0e3 * step,
               1.0e3 * reg, reg / step))
  say(@sprintf("  %-28s of the regrid: round trip %.2f ms, device copy %.2f ms, the rest %.2f ms",
               "", 1.0e-3 * trip, 1.0e-3 * rebuild,
               1.0e3 * reg - 1.0e-3 * (trip + rebuild)))
  return
end

say("")
say("What a regrid costs, against a step of the mesh it leaves behind:")
regridCost(6, 8)
regridCost(7, 9)

say("")
say("=" ^ 100)
