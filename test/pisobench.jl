#
# What a PISO step costs by each route for its two solves. A measurement, not a
# gate: 'test/gputests.jl' is the gate, and this file assumes it passes.
#
#     julia test/pisobench.jl             # the host, and KernelAbstractions' CPU backend
#     julia test/pisobench.jl cuda        # ...and a CUDA device
#     julia test/pisobench.jl cuda --callbacks  # its last section alone
#
# Each case is warmed on the host, with the direct pressure solve and a
# Gauss-Seidel predictor, and every row starts from that state: it is copied to
# the row's backend, the row takes two steps untimed, which compiles it and
# builds its hierarchies, and then a fixed number timed. A row reports the
# step, and for each of the two solves its time a step and its iterations a
# solve; a solve on a device is timed to its last kernel. The host rows hold
# the solvers only a host runs; the device rows the ones a device runs, the
# pressure routes beside a Krylov momentum solve and the momentum routes beside
# conjugate gradients and the multigrid for the pressure.
#
# On the CPU backend the device rows run small meshes, which checks the file
# rather than measuring anything: that backend runs every loop body on the
# host through KernelAbstractions.
#
# Last, what the callbacks between steps cost: a 3D boundary layer's step with
# none, with a running average of the velocity and its six products, and with
# a recycled inflow, each from the same state with the default solvers, and its
# difference from the step with none. The file uses only the public API, so a
# copy run on an earlier commit measures what a change to the callbacks saved.
#

using Oblique, KernelAbstractions, Printf, LinearAlgebra

const POSITIONAL = filter(a -> !startswith(a, "--"), ARGS)
const WANT       = isempty(POSITIONAL) ? "cpu" : lowercase(POSITIONAL[1])
const ROUTES     = !("--callbacks" in ARGS)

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
const HOST   = Oblique.SerialExec()
const GPU    = Oblique.GPUExec(backend)

BLAS.set_num_threads(1)

sync() = DEVICE && KernelAbstractions.synchronize(backend)

devZeros(n) = (z = KernelAbstractions.allocate(backend, Float64, n); fill!(z, 0.0); z)

say(args...) = (println(args...); flush(stdout))

# A solver that times its solves and counts their iterations.
mutable struct Tally
  t  :: Float64
  n  :: Int
  it :: Int
end
struct Timed{S<:Oblique.LinearSolver} <: Oblique.LinearSolver
  inner :: S
  tally :: Tally
end
Timed(s) = Timed(s, Tally(0.0, 0, 0))
Oblique.init(s::Timed) = Oblique.init(s.inner)
Oblique.deviceRefusal(s::Timed) = Oblique.deviceRefusal(s.inner)
Oblique.appliesGivenOperator(s::Timed) = Oblique.appliesGivenOperator(s.inner)
Oblique.assemblesWideSystem(s::Timed) = Oblique.assemblesWideSystem(s.inner)
function Oblique.solve!(x, s::Timed, cache, op::Oblique.LinearOperator, b, ws)
  s.tally.t  += @elapsed (Oblique.solve!(x, s.inner, cache, op, b, ws); sync())
  s.tally.n  += 1
  s.tally.it += Oblique.solverIterations(op)
  return
end
reset!(s::Timed) = (s.tally.t = 0.0; s.tally.n = 0; s.tally.it = 0; s)

# The routes. Every iterative solve is to 1e-8 in the scaled maximum norm.
krylov(pre; kw...) = Oblique.BiCGStab(; preconditioner = pre, tol = 1e-8, maxIter = 5000,
                                  norm = Oblique.ScaledMaxNorm(), kw...)
cg(pre)            = Oblique.ConjugateGradient(preconditioner = pre, tol = 1e-8, maxIter = 5000,
                                           norm = Oblique.ScaledMaxNorm())
gmres(pre, orth)   = Oblique.GMRES(preconditioner = pre, tol = 1e-8, maxIter = 5000,
                               norm = Oblique.ScaledMaxNorm(), orthogonalisation = orth)

const AMG      = Oblique.AggregationAMG()
const GS       = Oblique.GaussSeidel(nSweeps = 4, symmetric = true)
const PRESSURE = cg(AMG)

const HOST_ROWS = [
  ("DirectLU, Gauss-Seidel",                  Oblique.DirectLU(), GS),
  ("DirectLU, BiCGStab + Jacobi (former default)", Oblique.DirectLU(), krylov(Oblique.Jacobi())),
  ("CG + multigrid, Gauss-Seidel",            PRESSURE,       GS),
  ("CG + multigrid, BiCGStab + multigrid (default)", PRESSURE, krylov(AMG)),
]
const MOMENTUM = krylov(AMG)
const DEVICE_ROWS = [
  ("BiCGStab + Jacobi, momentum BiCGStab + multigrid", krylov(Oblique.Jacobi()), MOMENTUM),
  ("BiCGStab + multigrid V",                 krylov(AMG),                                         MOMENTUM),
  ("CG + multigrid V",                       PRESSURE,                                            MOMENTUM),
  ("CG + multigrid W",                       cg(Oblique.AggregationAMG(cycle = Oblique.WCycle())),        MOMENTUM),
  ("CG + multigrid V, Chebyshev 2",          cg(Oblique.AggregationAMG(smoother = Oblique.Chebyshev())),  MOMENTUM),
  ("CG + multigrid V, Chebyshev 3",          cg(Oblique.AggregationAMG(smoother = Oblique.Chebyshev(degree = 3))), MOMENTUM),
  ("flexible CG + K-cycle",                  Oblique.FlexibleCG(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                            tol = 1e-8, maxIter = 5000, norm = Oblique.ScaledMaxNorm()),
                                                                                                  MOMENTUM),
  ("momentum BiCGStab + Jacobi",             PRESSURE, krylov(Oblique.Jacobi())),
  ("momentum GMRES + Jacobi, MGS",           PRESSURE, gmres(Oblique.Jacobi(), Oblique.ModifiedGramSchmidt())),
  ("momentum GMRES + Jacobi, CGS2",          PRESSURE, gmres(Oblique.Jacobi(), Oblique.ClassicalGramSchmidt2())),
  ("momentum GMRES + multigrid, CGS2",       PRESSURE, gmres(AMG, Oblique.ClassicalGramSchmidt2())),
]

# The cases: the lid-driven cavity in 2D and 3D, and the cut cylinder.
function cavityGrid(D, n)
  g = D == 2 ? Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]) :
               Oblique.CartesianGrid([n, n, n], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
  lid = D == 2 ? [1.0, 0.0] : [1.0, 0.0, 0.0]
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = lid) : Oblique.NoSlipWall())
  end
  return g
end
cavityProblem(D) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = D, density = 1.0, viscosity = 1 / 400),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

function cylinderGrid(wallLevel; box = 64.0)
  c    = [box / 2, box / 2]
  geom = Oblique.Sphere(c, 0.5)
  h(l) = box / 2.0^l
  refine = function (x, l)
    abs(Oblique.signedDistance(geom, x, 0.0)) < 4 * h(l) && return true
    return l < wallLevel - 1 && c[1] - 1 < x[1] < c[1] + 4 && abs(x[2] - c[2]) < 1.5
  end
  g = Oblique.OctreeGrid([0.0, 0.0], [box, box]; level = wallLevel - 4, maxLevel = wallLevel,
                     refine = refine)
  Oblique.embedBoundary!(g, geom; names = :cylinder, redistribute = false)
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom); Oblique.setBC!(g, s, Oblique.SlipWall()); end
  Oblique.setBC!(g, :cylinder, Oblique.NoSlipWall())
  return g
end
cylinderProblem() =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / 40),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     faceGradient = Oblique.Corrected(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

function runOn(problem, pressure, momentum, g, cfl, exec)
  n  = 300 * max(g.nCells, g.nFaces)
  ws = exec isa Oblique.GPUExec ? Oblique.Workspace(devZeros(n)) : Oblique.Workspace(n)
  return Oblique.init(problem, Oblique.PISO(pressureSolver = pressure, momentumSolver = momentum), g;
                  ws = ws, exec = exec, control = Oblique.StepControl(cfl = cfl))
end

function timeRow(name, problem, makeGrid, cfl, U0, pressure, momentum, exec, nTimed)
  p, m = Timed(pressure), Timed(momentum)
  run  = runOn(problem, p, m, makeGrid(), cfl, exec)
  copyto!(run.U, U0)
  Oblique.sync!(run)
  for _ = 1:2; Oblique.step!(run); end
  reset!(p); reset!(m)
  GC.gc()
  t = @elapsed (for _ = 1:nTimed; Oblique.step!(run); end; sync())
  perSolve(s) = s.tally.n == 0 ? 0.0 : s.tally.it / s.tally.n
  @printf("  %-6s %-48s %9.1f ms | pressure %8.1f ms %6.1f it | momentum %8.1f ms %6.1f it\n",
          exec isa Oblique.GPUExec ? "device" : "host", name, 1e3 * t / nTimed,
          1e3 * p.tally.t / nTimed, perSolve(p), 1e3 * m.tally.t / nTimed, perSolve(m))
  flush(stdout)
end

function measure(label, makeGrid, problem, cfl, start!, nWarm, nTimed; host = true)
  g     = makeGrid()
  integ = runOn(problem, Oblique.DirectLU(), GS, g, cfl, HOST)
  start!(integ)
  Oblique.sync!(integ)
  for _ = 1:nWarm; Oblique.step!(integ); end
  U0 = copy(integ.U)
  say("\n", label, ": ", count(c -> Oblique.isOwned(g, c), 1:g.nCells), " cells, warmed ", nWarm,
      " steps on the host (t = ", round(integ.t, digits = 3), ")")
  rows = host ? [[(r..., HOST) for r in HOST_ROWS]; [(r..., GPU) for r in DEVICE_ROWS]] :
                [(r..., GPU) for r in DEVICE_ROWS]
  for (name, ps, ms, exec) in rows
    try
      timeRow(name, problem, makeGrid, cfl, U0, ps, ms, exec, nTimed)
    catch err
      @printf("  %-6s %-48s failed: %s
", exec isa Oblique.GPUExec ? "device" : "host", name,
              first(split(sprint(showerror, err), '
')))
    end
  end
end

atRest!(integ) = fill!(integ.U, 0.0)
stream!(integ) = (fill!(integ.U, 0.0); integ.U[:, 1] .= 1.0)

# A boundary layer of thickness one along x over the wall ':bottom', periodic
# across the span, its plane recycled at x = 8.
function layerGrid(nx, ny, nz)
  g = Oblique.CartesianGrid([nx, ny, nz], [0.0, 0.0, 0.0], [12.0, 3.0, 3.0]; grading = (1.0, 4.0, 1.0),
                        periodic = (false, false, true))
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(g, :top, Oblique.SlipWall())
  return g
end
layerProblem() =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1.0e-3),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
function layerState(g, integ)
  U = zeros(size(integ.U)...)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    U[c, 1] = tanh(2.6467 * x[2]) + 0.05 * sin(2pi * x[3] / 3) * x[2] * exp(-x[2])
    U[c, 2] = 0.02 * sin(2pi * x[1] / 3) * x[2] * exp(-x[2])
  end
  return U
end
const LAYER_CALLBACKS = [
  ("no callback",                     () -> ()),
  ("RunningAverage, 3 columns + 6 products",
   () -> (Oblique.RunningAverage(1:3; products = [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]),)),
  ("Recycling",                       () -> (Oblique.Recycling(station = 8.0, thickness = 1.0, average = 10.0),)),
]

function layerStep(n, exec, callbacks, nTimed)
  g  = layerGrid(n...)
  nw = 300 * max(g.nCells, g.nFaces)
  integ = Oblique.init(layerProblem(), Oblique.PISO(pressureSolver = PRESSURE, momentumSolver = MOMENTUM), g;
                   ws = exec isa Oblique.GPUExec ? Oblique.Workspace(devZeros(nw)) : Oblique.Workspace(nw),
                   exec = exec, control = Oblique.StepControl(cfl = 0.5), callbacks = callbacks)
  copyto!(integ.U, layerState(g, integ))
  Oblique.sync!(integ)
  for _ = 1:2; Oblique.step!(integ); end
  GC.gc()
  t = @elapsed begin
    for _ = 1:nTimed; Oblique.step!(integ); end
    sync()
  end
  return t / nTimed
end

function measureCallbacks(n, nTimed; host = true)
  say("\nthe callbacks on a 3D boundary layer, ", prod(n), " cells (", join(n, " x "), ")")
  for exec in (host ? (HOST, GPU) : (GPU,))
    base = NaN
    for (name, make) in LAYER_CALLBACKS
      where = exec isa Oblique.GPUExec ? "device" : "host"
      try
        t = layerStep(n, exec, make(), nTimed)
        isnan(base) && (base = t)
        @printf("  %-6s %-40s %9.2f ms a step, %+8.3f ms beside none\n", where, name, 1e3 * t, 1e3 * (t - base))
      catch err
        @printf("  %-6s %-40s failed: %s\n", where, name, first(split(sprint(showerror, err), '\n')))
      end
      flush(stdout)
    end
  end
end

ROUTES && say("PISO's routes, device rows on ", GPU)
if ROUTES && DEVICE
  for n in (256, 512, 1024)
    measure("2D cavity Re 400, $(n)^2", () -> cavityGrid(2, n), cavityProblem(2), 3.0, atRest!, 40, 5;
            host = n <= 512)
  end
  for n in (32, 64)
    measure("3D cavity Re 400, $(n)^3", () -> cavityGrid(3, n), cavityProblem(3), 3.0, atRest!, 20, 3;
            host = n <= 32)
  end
  for wl in (11, 12)
    measure("cut cylinder Re 40, D/$(2^(wl - 6))", () -> cylinderGrid(wl), cylinderProblem(), 1.0,
            stream!, 40, 5)
  end
elseif ROUTES
  measure("2D cavity Re 400, 64^2", () -> cavityGrid(2, 64), cavityProblem(2), 3.0, atRest!, 20, 2)
  measure("cut cylinder Re 40, D/16", () -> cylinderGrid(10), cylinderProblem(), 1.0, stream!, 10, 2)
end

if DEVICE
  measureCallbacks((64, 32, 32), 10)
  measureCallbacks((128, 64, 64), 5; host = false)
  measureCallbacks((256, 96, 96), 3; host = false)
else
  measureCallbacks((24, 12, 8), 2)
end
