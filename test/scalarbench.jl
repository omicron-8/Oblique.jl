#
# What a state of many scalars costs. A measurement, not a gate.
#
#     julia test/scalarbench.jl              # every row, serially
#     julia test/scalarbench.jl 2            # 2D only, or 3 for 3D
#     julia test/scalarbench.jl 3 cpu        # ...and a device column on KernelAbstractions' CPU backend
#     julia test/scalarbench.jl cuda         # ...on a CUDA device
#     julia test/scalarbench.jl quick        # small meshes, to check the file
#     OBLIQUE_SCALARS=53 julia test/scalarbench.jl 3   # one count
#     OBLIQUE_ROW=PointValueFD julia test/scalarbench.jl 3   # the rows whose name holds it
#
# Passive scalars stand in for a mechanism's species: 0, 9, 21 and 53 of them,
# the inert gas alone and the hydrogen, skeletal methane and GRI-Mech 3.0
# mechanisms' species counts. A state is a 'SmallVec' whose length is a type
# parameter, so each count is a type of its own, compiled afresh: a face state,
# a ghost and a flux of 58 numbers in 3D are built on the stack.
#
# Per row and count:
#
#   * COMPILE, the seconds to the end of the first step, 'init' and 'sync!'
#     included, and the share of them Julia reports as compilation. A run of
#     one scalar on a small mesh compiles what every count shares first, so a
#     row's figure is what its count costs.
#   * NS PER CELL-STEP, the minimum over single steps of a run that continues,
#     per owned cell, and the same over the state's width, 'nVars', which is
#     constant where the cost is linear in the width.
#   * BYTES a warm step allocates, which must not grow with the cells.
#   * PEAK, the arena's high-water mark in columns of the larger of the cell
#     and face counts.
#
# Every row is serial; a device column is added on request. The flux, the
# reconstruction and the space are those a reacting run would take: HLLC and
# AUSM+ under MUSCL-Hancock with a multidimensional limiter on the box and a
# refined tree, WENO-Z on the characteristics under SSPRK3, and the
# finite-difference space at order 6 with KEEP's flux, a viscosity and the
# scalars diffusing.
#

using Oblique, Printf

const WANTDIM = something(tryparse.(Int, filter(a -> a in ("2", "3"), ARGS))..., 0)
const WANT    = let dev = filter(a -> a in ("cpu", "cuda", "roc"), lowercase.(ARGS))
  isempty(dev) ? "host" : dev[1]
end
const DEVICE  = WANT != "host"
const QUICK   = "quick" in ARGS     # small meshes: checks the file, measures nothing
const COUNTS  = let only = tryparse(Int, get(ENV, "OBLIQUE_SCALARS", ""))
  only === nothing ? (0, 9, 21, 53) : (only,)
end
const BUDGET  = 1.0            # seconds of timed steps per row, after at least three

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
else
  @eval using AMDGPU
  Base.invokelatest(() -> AMDGPU.ROCBackend())
end

sync() = DEVICE && WANT != "cpu" && KernelAbstractions.synchronize(backend)

say(args...) = (println(args...); flush(stdout))

function devZeros(n)
  z = KernelAbstractions.allocate(backend, Float64, n)
  fill!(z, 0.0)
  return z
end

# The arena in columns of the larger of the cell and face counts: what the
# widest scheme here was measured to reach, with room.
arenaColumns(nv, D) = 40 + (8 + 3 * D) * nv

function arenaFor(exec, g, nv)
  n = arenaColumns(nv, g.dim) * max(g.nCells, g.nFaces, 8)
  return exec isa Oblique.SerialExec ? Oblique.Workspace(n) : Oblique.Workspace(devZeros(n))
end

# --------------------------------------------------------------------------
# The rows.
# --------------------------------------------------------------------------
const GAS   = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
const FLUID = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72)

euler(D, n) = Oblique.Euler(dim = D, thermo = GAS, passiveScalars = n)

# The scalars diffuse where there are some: 'FickianDiffusion' refuses an
# equation with none.
viscous(D, n) = Oblique.NavierStokes(dim = D, thermo = GAS, passiveScalars = n,
                                 transport = n == 0 ? FLUID :
                                   Oblique.CompositeTransport(FLUID, Oblique.FickianDiffusion(diffusivity = 2.0e-5)))

fv(flux, limiter) = Oblique.FiniteVolume(flux = flux, reconstruction = limiter,
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))

struct Row
  name    :: String
  physics :: Function             # (D, nScalars) -> physics
  space   :: Any
  scheme  :: Oblique.MarchingScheme
  wall    :: Oblique.BoundaryCondition
  tree    :: Bool
end

const ROWS = [
  Row("HLLC + BarthJespersen, box",         euler, fv(Oblique.HLLCFlux(), Oblique.BarthJespersen()),
      Oblique.MUSCLHancock(), Oblique.SlipWall(), false),
  Row("HLLC + BarthJespersen, tree",        euler, fv(Oblique.HLLCFlux(), Oblique.BarthJespersen()),
      Oblique.MUSCLHancock(), Oblique.SlipWall(), true),
  Row("AUSM+ + Venkatakrishnan, box",       euler, fv(Oblique.AUSMPlusFlux(), Oblique.Venkatakrishnan(0.3)),
      Oblique.MUSCLHancock(), Oblique.SlipWall(), false),
  Row("AUSM+ + Venkatakrishnan, tree",      euler, fv(Oblique.AUSMPlusFlux(), Oblique.Venkatakrishnan(0.3)),
      Oblique.MUSCLHancock(), Oblique.SlipWall(), true),
  Row("WENO-Z characteristic + HLLC, box",  euler,
      fv(Oblique.HLLCFlux(), Oblique.WENOZ(projection = Oblique.Characteristic())),
      Oblique.SSPRK3(), Oblique.SlipWall(), false),
  Row("PointValueFD 6 + KEEP, viscous, box", viscous,
      Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()),
      Oblique.SSPRK3(), Oblique.NoSlipWall(), false),
]

# The meshes: about sixteen thousand cells in 2D and thirty thousand in 3D, the
# tree a level finer inside a circle.
function mesh(D, tree; small = false)
  if tree
    level = D == 2 ? (small ? 3 : 6) : (small ? 2 : 4)
    return Oblique.OctreeGrid(zeros(D), ones(D); level = level, maxLevel = level + 1,
                          refine = (p, l) -> sum(d -> (p[d] - 0.5)^2, 1:D) < 0.3^2)
  end
  N = D == 2 ? (small ? 12 : 128) : (small ? 8 : 32)
  return Oblique.CartesianGrid(fill(N, D), zeros(D), ones(D))
end

# A smooth pulse of pressure and density, at rest, every scalar a smooth field
# of its own.
function initial!(U, g, physics)
  L = Oblique.layout(physics)
  D = g.dim
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    r2  = sum(d -> (x[d] - 0.5)^2, 1:D)
    bump = exp(-r2 / 0.02)
    rho = 1.0 + 0.5 * bump
    P   = 1.0e5 * (1.0 + 1.0 * bump)
    U[c, L.irho] = rho
    for k in L.irhou; U[c, k] = 0.0; end
    U[c, L.irhoEt] = rho * GAS.Cv * P / (rho * GAS.R)
    for (k, j) in enumerate(L.irhoS)
      U[c, j] = rho * (0.5 + 0.4 * sin(2pi * (x[1] + k * x[2] / 7) + k))
    end
  end
end

nOwned(g) = count(c -> Oblique.isOwned(g, c), 1:g.nCells)

function newRun(row, D, n, g, exec)
  for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, row.wall); end
  physics = row.physics(D, n)
  integ = Oblique.init(Oblique.Problem(physics, row.space), row.scheme, g;
                   ws = arenaFor(exec, g, Oblique.nVars(physics)),
                   control = Oblique.StepControl(cfl = 0.3), exec = exec)
  U = zeros(Float64, size(integ.U)...)
  initial!(U, g, physics)
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  return integ
end

stepAllocation(integ) = @allocated Oblique.step!(integ)

# Seconds to the first step's end and Julia's compile share of them; then the
# warm ns per owned cell and step, the bytes a warm step allocates and the
# arena's peak in columns.
function timeRow(row, D, n, g, exec)
  Base.cumulative_compile_timing(true)
  c0 = Base.cumulative_compile_time_ns()[1]
  t0 = time_ns()
  integ = newRun(row, D, n, g, exec)
  Oblique.step!(integ)
  sync()
  first = (time_ns() - t0) * 1.0e-9
  comp  = (Base.cumulative_compile_time_ns()[1] - c0) * 1.0e-9
  Base.cumulative_compile_timing(false)
  GC.gc()
  best, spent, k = Inf, 0.0, 0
  while k < 3 || (spent < BUDGET && k < 20)
    sync()
    t1 = time_ns()
    Oblique.step!(integ)
    sync()
    el    = (time_ns() - t1) * 1.0e-9
    best  = min(best, el)
    spent += el
    k     += 1
  end
  bytes = stepAllocation(integ)
  peak  = integ.data.ws.peak / max(g.nCells, g.nFaces, 8)
  return (first = first, compile = comp, ns = 1.0e9 * best / nOwned(g), bytes = bytes,
          peak = peak, nv = Oblique.nVars(integ.problem.physics))
end

# --------------------------------------------------------------------------
# The sweep.
# --------------------------------------------------------------------------
const KINDS = DEVICE ? (:serial, :device) : (:serial,)
makeExec(kind) = kind === :serial ? Oblique.SerialExec() : Oblique.GPUExec(backend)
label(kind)    = kind === :serial ? "serial" : WANT == "cpu" ? "KA cpu" : "device"

function sweep(D)
  say("")
  say("=" ^ 108)
  say(D, "D: the first step's seconds (compilation's share), then ns per owned cell and step, and over nVars")
  say("=" ^ 108)
  for row in ROWS
    occursin(get(ENV, "OBLIQUE_ROW", ""), row.name) || continue
    g = mesh(D, row.tree; small = QUICK)
    say("")
    say(row.name, ": ", nOwned(g), " cells", row.tree ? ", levels " *
        join(sort(unique(Oblique.gridView(g).cellLevel[[c for c = 1:g.nCells if Oblique.isOwned(g, c)]])), ",") : "")
    for kind in KINDS
      exec = makeExec(kind)
      timeRow(row, D, 1, mesh(D, row.tree; small = true), exec)     # what every count shares
      say(@sprintf("  %-8s %7s %5s | %16s | %10s %9s | %12s %7s", label(kind), "scalars", "nVars",
                   "first step (s)", "ns/cell", "ns/c/var", "bytes/step", "peak"))
      for n in COUNTS
        r = timeRow(row, D, n, g, exec)
        say(@sprintf("  %-8s %7d %5d | %7.1f (%5.1f)  | %10.1f %9.1f | %12d %7.1f", "", n, r.nv,
                     r.first, r.compile, r.ns, r.ns / r.nv, r.bytes, r.peak))
      end
    end
  end
end

say("scalarbench: ", Threads.nthreads(), " thread(s), Julia ", VERSION, DEVICE ? ", device " * WANT : "")
for D in (WANTDIM == 0 ? (2, 3) : (WANTDIM,))
  sweep(D)
end
