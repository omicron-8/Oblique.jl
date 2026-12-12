#
# What a uniform OctreeGrid costs against a CartesianGrid of the same cells:
# time per cell-step and memory per cell, in 2D and 3D. A measurement, not a gate.
#
#     julia -t 4 test/meshbench.jl          # serial and threaded
#     julia -t 4 test/meshbench.jl cpu      # ...and the device column on KernelAbstractions' CPU backend
#     julia -t 8 test/meshbench.jl cuda     # ...on a CUDA device
#
# A uniform tree at level L is the box of 2^L cells per axis, bit for bit, so the
# two grids do the same arithmetic on the same cells. What differs is the mesh:
# the box computes its connectivity from an index, the tree reads it from lists.
#
# The unit is nanoseconds per owned cell and step, the minimum over single steps
# of a run that continues, so a garbage collection cannot move it. The last
# section splits one step into its phases, serially, which is what says where a
# difference comes from.
#

using Oblique, Printf

const WANT   = isempty(ARGS) ? "host" : lowercase(ARGS[1])
const DEVICE = WANT != "host"
const NT     = Threads.nthreads()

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

# The arena, in doubles per the larger of the cell and face counts. The measured
# peak is reported beside it.
const ARENA  = 80
const BUDGET = 1.0            # seconds of timed steps per row, after at least three

sync() = DEVICE && WANT != "cpu" && KernelAbstractions.synchronize(backend)

say(args...) = (println(args...); flush(stdout))

function devZeros(n)
  z = KernelAbstractions.allocate(backend, Float64, n)
  fill!(z, 0.0)
  return z
end

makeExec(kind) = kind === :serial ? Oblique.SerialExec()   :
                 kind === :thread ? Oblique.ThreadedExec() :
                                    Oblique.GPUExec(backend)

arenaFor(exec, g) = (n = ARENA * max(g.nCells, g.nFaces, 8);
                     exec isa Oblique.SerialExec || exec isa Oblique.ThreadedExec ?
                       Oblique.Workspace(n) : Oblique.Workspace(devZeros(n)))

# --------------------------------------------------------------------------
# The cases. Each is a problem, a scheme, a step control, the boundary
# condition it attaches to every side and its initial condition.
# --------------------------------------------------------------------------
const GAS = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)

euler(D; reconstruction, gradient = Oblique.LeastSquares(Oblique.WideNeighbours())) =
  Oblique.Problem(Oblique.Euler(dim = D, thermo = GAS),
              Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = reconstruction, gradient = gradient))

diffusion() = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                          Oblique.DiffusionFV())

function blast!(U, g, physics)
  L = Oblique.layout(physics)
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = sum(d -> (x[d] - 0.5)^2, 1:length(x)) < 0.2^2
    rho = hot ? 1.0   : 0.125
    P   = hot ? 1.0e6 : 1.0e5
    U[c, L.irho]   = rho
    for k in L.irhou; U[c, k] = 0.0; end
    U[c, L.irhoEt] = rho * GAS.Cv * P / (rho * GAS.R)
  end
end

function blob!(U, g, physics)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    U[c, 1] = exp(-sum(d -> (x[d] - 0.5)^2, 1:length(x)) / 0.02)
  end
end

struct Case
  name     :: String
  problem  :: Function          # D -> Problem
  scheme   :: Oblique.MarchingScheme
  control  :: Oblique.StepControl
  bc       :: Oblique.BoundaryCondition
  initial! :: Function
  octree   :: Bool              # false where the octree refuses the case
end

const CASES = [
  Case("MUSCLHancock + Roe + BarthJespersen", D -> euler(D; reconstruction = Oblique.BarthJespersen()),
       Oblique.MUSCLHancock(), Oblique.StepControl(cfl = 0.3), Oblique.SlipWall(), blast!, true),
  Case("MUSCLHancock + Roe + Minmod",         D -> euler(D; reconstruction = Oblique.Minmod()),
       Oblique.MUSCLHancock(), Oblique.StepControl(cfl = 0.3), Oblique.SlipWall(), blast!, false),
  Case("EulerExplicit + Roe",                 D -> euler(D; reconstruction = Oblique.BarthJespersen()),
       Oblique.EulerExplicit(), Oblique.StepControl(cfl = 0.3), Oblique.SlipWall(), blast!, true),
  Case("explicit diffusion",                  D -> diffusion(),
       Oblique.EulerExplicit(), Oblique.StepControl(fo = 0.4), Oblique.Zerograd(), blob!, true),
]

function newRun(case, g, exec)
  for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, case.bc); end
  problem = case.problem(g.dim)
  integ   = Oblique.init(problem, case.scheme, g; ws = arenaFor(exec, g), control = case.control,
                     exec = exec)
  U = zeros(Float64, size(integ.U)...)
  case.initial!(U, g, problem.physics)
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  return integ
end

# Nanoseconds per owned cell and step, and the arena's peak in doubles.
function timeCase(case, g, kind, nOwned)
  integ = newRun(case, g, makeExec(kind))
  Oblique.step!(integ)                            # compiles, on the first row
  sync()
  GC.gc()
  best, spent, n = Inf, 0.0, 0
  while n < 3 || (spent < BUDGET && n < 50)
    sync()
    t0 = time_ns()
    Oblique.step!(integ)
    sync()
    el    = (time_ns() - t0) * 1.0e-9
    best  = min(best, el)
    spent += el
    n     += 1
  end
  return (1.0e9 * best / nOwned, integ.data.ws.peak)
end

# --------------------------------------------------------------------------
# The sweep.
# --------------------------------------------------------------------------
function built(f)
  t0 = time_ns()
  g  = f()
  return g, (time_ns() - t0) * 1.0e-9
end

const KINDS = filter(k -> k !== :thread || NT > 1, DEVICE ? [:serial, :thread, :device] :
                                                            [:serial, :thread])

label(k) = k === :serial ? "serial" : k === :thread ? string("threads(", NT, ")") :
           WANT == "cpu" ? "KA cpu" : "device"

fmtNs(x) = isnan(x) ? "        -" : @sprintf("%9.1f", x)
fmtR(x)  = isnan(x) ? "     -" : @sprintf("%6.2f", x)

function sweep(D, levels)
  say("")
  say("=" ^ 100)
  say(D, "D: ns per owned cell and step; 'oct/box' is the octree's time over the box's")
  say("=" ^ 100)
  memory = []
  times  = Dict{Tuple{String,Int,Symbol},NTuple{2,Float64}}()
  Oblique.CartesianGrid(fill(4, D), zeros(D), ones(D))       # so no build time is compilation
  Oblique.OctreeGrid(zeros(D), ones(D); level = 2)
  for L in levels
    N      = 1 << L
    nOwned = N^D
    box, tBox = built(() -> Oblique.CartesianGrid(fill(N, D), zeros(D), ones(D)))
    oct, tOct = built(() -> Oblique.OctreeGrid(zeros(D), ones(D); level = L))
    peaks  = Dict{Symbol,Int}()
    for case in CASES, k in KINDS
      tb, pb = timeCase(case, box, k, nOwned)
      to, po = case.octree ? timeCase(case, oct, k, nOwned) : (NaN, 0)
      times[(case.name, L, k)] = (tb, to)
      if case === CASES[1] && k === :serial
        peaks[:box], peaks[:oct] = pb, po
      end
    end
    push!(memory, (N, nOwned, box, oct, tBox, tOct, peaks))
  end

  for case in CASES
    say("")
    say(case.name)
    say(@sprintf("  %8s %9s", "N", "cells"),
        join([@sprintf(" | %-26s", label(k)) for k in KINDS]))
    say(@sprintf("  %8s %9s", "", ""),
        join([@sprintf(" | %9s %9s %6s", "box", "octree", "oct/box") for _ in KINDS]))
    for L in levels
      N = 1 << L
      s = @sprintf("  %8s %9d", string(N, "^", D), N^D)
      for k in KINDS
        tb, to = times[(case.name, L, k)]
        s *= string(" | ", fmtNs(tb), " ", fmtNs(to), " ", fmtR(to / tb))
      end
      say(s)
    end
  end

  say("")
  say("Memory per owned cell, in bytes, with the first case's arena peak; build time of the mesh")
  say(@sprintf("  %8s | %8s %8s %8s %8s | %8s %8s %8s %8s | %7s | %9s %9s",
               "N", "mesh", "U and V", "arena", "total", "mesh", "U and V", "arena", "total",
               "oct/box", "box build", "oct build"))
  for (N, n, box, oct, tBox, tOct, peaks) in memory
    nv   = Oblique.nVars(CASES[1].problem(D).physics) + Oblique.nPrims(CASES[1].problem(D).physics)
    mB   = Base.summarysize(box.mesh) / n
    mO   = Base.summarysize(oct.mesh) / n
    sB   = 8 * nv * box.nCells / n
    sO   = 8 * nv * oct.nCells / n
    aB   = 8 * peaks[:box] / n
    aO   = 8 * peaks[:oct] / n
    say(@sprintf("  %8s | %8.1f %8.1f %8.1f %8.1f | %8.1f %8.1f %8.1f %8.1f | %7.2f | %8.3fs %8.3fs",
                 string(N, "^", D), mB, sB, aB, mB + sB + aB, mO, sO, aO, mO + sO + aO,
                 (mO + sO + aO) / (mB + sB + aB), tBox, tOct))
  end
end

# --------------------------------------------------------------------------
# One step split into its phases, serially, on the first case: the sync at its
# start, the stable step, the slopes (the gradient, then the limiter), the face
# states, the face fluxes and the gather. MUSCLHancock runs the last four twice
# and builds the slopes once.
# --------------------------------------------------------------------------
function phaseTime(f, nOwned)
  f()
  best = Inf
  spent = 0.0
  n = 0
  while n < 3 || (spent < 0.5 && n < 50)
    t0 = time_ns()
    f()
    el    = (time_ns() - t0) * 1.0e-9
    best  = min(best, el)
    spent += el
    n     += 1
  end
  return 1.0e9 * best / nOwned
end

function phases(g, case, nOwned)
  integ   = newRun(case, g, Oblique.SerialExec())
  Oblique.step!(integ)
  Oblique.sync!(integ)
  problem = integ.problem
  physics = problem.physics
  exec    = integ.exec
  ws      = integ.data.ws
  U, V    = integ.U, integ.V
  nc, nf  = g.nCells, g.nFaces
  nv      = size(U, 2)
  Oblique.releaseAll!(ws)
  slope = Oblique.alloc!(ws, nc, nv, g.dim)
  U_fL  = Oblique.alloc!(ws, nf, nv)
  U_fR  = Oblique.alloc!(ws, nf, nv)
  F_f   = Oblique.alloc!(ws, nf, nv)
  F     = Oblique.alloc!(ws, nc, nv)
  dt    = Oblique.stableTimeStep(integ)
  mesh  = Oblique.gridView(g)
  gs    = problem.space.gradient
  lim   = problem.space.reconstruction

  out = Pair{String,Float64}[]
  push!(out, "sync"          => phaseTime(() -> Oblique.updateState!(g, U, V, 0.0, physics, ws, exec), nOwned))
  push!(out, "stable step"   => phaseTime(() -> Oblique.stableTimeStep(problem, integ), nOwned))
  if lim isa Oblique.MultiDLimiter
    push!(out, "gradient"  => phaseTime(nOwned) do
      m = Oblique.mark!(ws)
      Oblique.grad!(slope, gs, g, U, exec; cells = mesh.needsGradient, ws = ws)
      Oblique.release!(ws, m)
    end)
  end
  push!(out, "slopes"        => phaseTime(nOwned) do
    m = Oblique.mark!(ws)
    slope .= 0.0
    Oblique.buildSlopes!(lim, slope, g, U, V, problem, ws, exec)
    Oblique.release!(ws, m)
  end)
  push!(out, "face states"   => phaseTime(() -> Oblique.reconstructFaces!(U_fL, U_fR, g, slope, U, physics, exec,
                                                                  problem.space.boundary), nOwned))
  push!(out, "face fluxes"   => phaseTime(() -> Oblique.faceFlux!(F_f, g, U_fL, U_fR, 0.0, problem, dt, exec), nOwned))
  push!(out, "gather"        => phaseTime(() -> Oblique.fluxFaceToCell!(F, g, F_f, exec), nOwned))
  Oblique.releaseAll!(ws)
  push!(out, "the whole step" => phaseTime(() -> Oblique.step!(integ), nOwned))
  return out
end

function phaseTable(D, L)
  N      = 1 << L
  nOwned = N^D
  box    = Oblique.CartesianGrid(fill(N, D), zeros(D), ones(D))
  oct    = Oblique.OctreeGrid(zeros(D), ones(D); level = L)
  pb     = phases(box, CASES[1], nOwned)
  po     = phases(oct, CASES[1], nOwned)
  pm     = phases(box, CASES[2], nOwned)
  say("")
  say(D, "D, ", N, "^", D, ", serial, ns per owned cell: one call of each phase")
  say(@sprintf("  %-16s %9s %9s %7s | %12s", "", "box", "octree", "oct/box", "box, Minmod"))
  minmod = Dict(pm)
  for ((name, tb), (_, to)) in zip(pb, po)
    tm = get(minmod, name, NaN)
    say(@sprintf("  %-16s %9.1f %9.1f %7.2f | %12s", name, tb, to, to / tb,
                 isnan(tm) ? "-" : @sprintf("%.1f", tm)))
  end
end

# --------------------------------------------------------------------------

say("=" ^ 100)
say("meshbench -- a uniform octree against the box of the same cells")
say("  backends : ", join(label.(KINDS), ", "))
say("  arena    : ", ARENA, " x max(nCells, nFaces) doubles")
say("=" ^ 100)

sweep(2, (6, 8, 10))
sweep(3, (4, 5, 6, 7))

say("")
say("=" ^ 100)
say("Where a step's time goes")
say("=" ^ 100)
phaseTable(2, 9)
phaseTable(3, 6)
say("")
