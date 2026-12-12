#
# One rank of the multi-GPU suite, one rank per device. Launched by
# test/mpigputests.jl, or directly under whatever launcher the node has:
#
#     mpiexec -n 4 julia test/mpigpu_worker.jl
#     srun --mpi=pmix -n 4 --gpus-per-task=1 julia test/mpigpu_worker.jl cuda
#
# **No ''--project=.''**: this repository has no 'Project.toml', so that
# activates an empty environment and the deferred loads below fail with
# "Package MPI not found in current path". Run from the environment that has
# MPI.jl, KernelAbstractions.jl and the vendor package -- the default one,
# normally -- or point ''--project'' at it explicitly.
#
# What is new here and nowhere else is the wire between two DEVICES.
# 'test/mpitests.jl' runs this transport between two hosts; 'test/gputests.jl'
# runs the decomposition under 'LoopbackComm', where every rank lives in one
# process and a halo exchange is a copy between two arrays on the same device.
# Neither can send a device pointer to another process, and that is the whole
# of what a multi-GPU run adds.
#
# Three questions, in the order in which a failure would matter:
#
#   1. Did each rank get its OWN device? Reported by UUID, because a scheduler
#      handing out '--gpus-per-task' sets 'CUDA_VISIBLE_DEVICES' per rank and
#      then every rank calls its device 0.
#   2. Can MPI send from the ARENA, at the SIZE the halo is? 'exchange!' takes
#      its staging buffers from 'alloc!(ws, ...)', which on a device run is a
#      contiguous VIEW of a device array. A GPU-aware build is handed that
#      pointer directly; one that is not gets host copies instead
#      ('sendRecvStaged!'), at one extra transfer each way. The direct path is
#      probed before any solver runs, because a device pointer the library
#      cannot take does not raise, it segfaults, and then the last line printed
#      is the only diagnosis there is. **The size is part of the question and
#      the first forced run proved it**: MPICH sends a small message EAGERLY, by
#      copying it, and a large one by RENDEZVOUS, which for device memory means
#      mapping the peer's allocation with CUDA IPC -- a different mechanism with
#      its own requirements. Two-kilobyte probes passed and the first solver row
#      then died in 'MPIDI_GPU_ipc_handle_map'. So the probes bracket the
#      threshold, and each prints its size before it runs.
#   3. Does the answer still not depend on the rank count? That is the GATE,
#      and it is exact: against the same case run in ONE process on the same
#      backend, bit-identical, because a decomposition changes no arithmetic
#      (the only chunked reductions being the exact ones). The end
#      time is compared the same way and against the same run.
#
# The serial HOST is compared too and **reported rather than gated**. Device
# arithmetic against host arithmetic is 'gputests.jl''s question, on a device,
# and holding it to a second allowance here only gave this suite a way to fail
# for a reason it is not about: the first node trip came back with three FAILs,
# every one of them against the host, identical at 1, 2 and 4 ranks, while every
# decomposition column read 0. What is checked here is that the answer is not
# VISIBLY different -- a relative bound loose enough that only a wrong answer
# trips it -- and the ulps are printed so a regression is still readable.
#
# The backend is an argument, as in 'gputests.jl': 'cuda' (the default here),
# 'roc', or 'cpu'. **The 'cpu' rehearsal is what this file should be run with
# first**, and it needs no device at all -- it puts every row, every collective
# and every comparison through real MPI, so that a booked node is spent on the
# one question only a device can answer. What it cannot answer is questions 1
# and 2, and it says so rather than passing them.
#
# Every row reports its STEP COUNT, for this reason: a row whose end time is
# shorter than its own time step passes without having compared anything.
#
# There is no per-row guard, deliberately: catching on one rank and carrying on
# with the others turns a failure into a hang at the next collective. A row that
# dies takes the job with it, so the rows are ordered with the cheapest and most
# diagnostic first.
#

using Oblique
using Printf
using Test: detect_ambiguities

# The three optional packages live outside Oblique's core [deps], so a wrong
# environment is not found until here. Name the environment in the message:
# that is the one thing "Package MPI not found in current path" does not say.
function loadOrExplain(what, load)
  try
    load()
  catch
    println(stderr, "\n", what, " could not be loaded from the active ",
            "environment:\n    ", Base.active_project(),
            "\nRun with '--project=.' when MPI.jl, KernelAbstractions.jl and ",
            "the vendor package live in the global environment, or point ",
            "'--project' at an environment that has Oblique developed by path ",
            "alongside them.\n")
    rethrow()
  end
end

# MPI first, then KernelAbstractions: some MPI builds want MPI_Init before a
# CUDA context exists, and nothing above has made one.
loadOrExplain("MPI.jl", () -> @eval using MPI)
loadOrExplain("KernelAbstractions.jl", () -> @eval using KernelAbstractions)

const comm = Oblique.MPIComm()
const rank = Oblique.myRank(comm)
const nR   = Oblique.nRanks(comm)

say(args...) = rank == 0 && (println(args...); flush(stdout))

# --------------------------------------------------------------------------
# 0. One rank, one device.
# --------------------------------------------------------------------------
const WANT = !isempty(ARGS) ? lowercase(ARGS[1]) :
                              lowercase(get(ENV, "OBLIQUE_BACKEND", "cuda"))

# The driver loads the vendor package; 'Oblique' names none. Everything
# that touches it afterwards goes through 'Base.invokelatest', the bindings
# being newer than this world age.
if WANT == "cuda"
  loadOrExplain("CUDA.jl", () -> @eval using CUDA)
elseif WANT == "roc"
  loadOrExplain("AMDGPU.jl", () -> @eval using AMDGPU)
elseif WANT != "cpu"
  error("unknown backend ", WANT, ": expected cuda, roc or cpu")
end

const DEVICE = WANT != "cpu"

nDevices() = WANT == "cuda" ? Base.invokelatest(() -> CUDA.ndevices()) :
             WANT == "roc"  ? Base.invokelatest(() -> length(AMDGPU.devices())) : 1

takeDevice!(i) = WANT == "cuda" ? Base.invokelatest(() -> CUDA.device!(i)) :
                 WANT == "roc"  ? Base.invokelatest(() -> AMDGPU.device!(AMDGPU.devices()[i + 1])) :
                 nothing

deviceName() = WANT == "cuda" ? Base.invokelatest(() -> String(CUDA.name(CUDA.device()))) :
               WANT == "roc"  ? "AMDGPU device" :
                                "KernelAbstractions CPU"

# The device's identity as two Int64s, so it survives 'allGather''s float-free
# integer path. Only CUDA reports a UUID; everything else answers with zeros,
# and the rank-per-device check is then skipped rather than passed.
deviceKey() = if WANT == "cuda"
  u = Base.invokelatest(() -> CUDA.uuid(CUDA.device()).value)
  Int64[reinterpret(Int64, UInt64(u >> 64)), reinterpret(Int64, u % UInt64)]
else
  Int64[0, 0]
end

makeBackend() = WANT == "cuda" ? Base.invokelatest(() -> CUDA.CUDABackend()) :
                WANT == "roc"  ? Base.invokelatest(() -> AMDGPU.ROCBackend()) :
                                 KernelAbstractions.CPU()

const NDEV = nDevices()
NDEV >= 1 || error("no device is visible to rank ", rank)

# With 'CUDA_VISIBLE_DEVICES' set per rank this is always 0 and is still right;
# without it the ranks share the node's list and divide it themselves.
takeDevice!(rank % NDEV)
const backend = makeBackend()

# This does NOT stop the contraction -- ''--fmad=false'' is a flag to
# ptxas and LLVM has already put 'fma.rn.f64' in the PTX -- but it costs
# nothing, and the rows are held to ulps of the state either way.
const PEDANTIC = WANT != "cuda" ? false : try
  Base.invokelatest(() -> CUDA.math_mode!(CUDA.PEDANTIC_MATH))
  true
catch
  false
end

failures = 0

function check(name, ok::Bool, extra = "")
  allOk = Oblique.globalMin(comm, ok ? 1.0 : 0.0) > 0.5
  allOk || (global failures += 1)
  say("  ", rpad(name, 42), allOk ? "PASS" : "FAIL", isempty(extra) ? "" : "   " * extra)
  return allOk
end

skip(name, why) = say("  ", rpad(name, 42), "SKIP   ", why)

say("=" ^ 80)
say("Multi-GPU, ", nR, " rank", nR == 1 ? "" : "s", ", backend ", WANT,
    "   (", MPI.MPI_LIBRARY, " ", MPI.MPI_LIBRARY_VERSION, ")")
say("=" ^ 80)

# A launcher that starts N tasks while MPI reports ONE rank has started N
# SINGLETONS, each of which passes every row on its own and calls itself a
# one-rank run. OpenMPI 5 needs PMIx and 'srun' offering PMI1/2 does exactly
# that -- measured on a GH200 node as four independent runs interleaved in one
# log, every row PASS. Nothing else in the output says so, which is what makes
# it worth a row of its own and worth being the first one.
function launcherTasks()
  for k in ("SLURM_STEP_NUM_TASKS", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE",
            "PMI_SIZE")
    n = tryparse(Int, get(ENV, k, ""))
    n === nothing || return (k, n)
  end
  return ("", 0)
end

let (name, want) = launcherTasks()
  if want == 0
    skip("the launcher and MPI agree", "no launcher variable is set")
  else
    check("the launcher and MPI agree", want == nR,
          want == nR ? string(name, " = ", want) :
            string(name, " = ", want, " but MPI reports ", nR,
                   ": the tasks did not form one communicator, so this is ",
                   want, " SINGLETONS. OpenMPI 5 needs PMIx -- try ",
                   "'srun --mpi=pmix' ('srun --mpi=list' says what is built in)."))
  end
end

# Which transport the halo takes. 'ObliqueMPIExt.MPI_SENDS_FROM_DEVICE[]' is what
# 'exchange!' decides on, and 'OBLIQUE_MPI_DEVICE' is what overrides it -- '1' for
# a build that supports device pointers without advertising them, '0' to stage
# through the host whatever it says. Host memory is always sendable, so the CPU
# rehearsal takes the direct path either way.
# Asked of the storage the arena is actually made of, so the answer is the one
# 'exchange!' will give.
const STAGED = Oblique.stagesThroughHost(
                 KernelAbstractions.allocate(backend, Float64, 1))
const DIRECT = !STAGED

# Which library, because "MPICH" names both the bundled JLL and a system build
# and only one of them can be CUDA-aware. 'binary' is the decisive word: it is
# '"system"' exactly when 'MPIPreferences.use_system_binary()' took effect.
mpiLibrary() = try
  string(MPI.MPIPreferences.binary, "   ", MPI.libmpi)
catch
  "unknown"
end

let devKeys = Oblique.allGather(comm, deviceKey())
  distinct = length(unique([(v[1], v[2]) for v in devKeys]))
  say("  ", rpad("device", 42), deviceName(),
      "   (", NDEV, " visible per rank, ", distinct, " distinct over ", nR,
      " rank", nR == 1 ? "" : "s", ")")
  if DEVICE
    for r = 1:nR
      say(@sprintf("      rank %-3d  uuid %016x%016x", r - 1,
                   reinterpret(UInt64, devKeys[r][1]),
                   reinterpret(UInt64, devKeys[r][2])))
    end
  end

  # 'NDEV' is what THIS rank can see, and a scheduler handing out one device
  # per task makes that 1 on every rank while the ranks are on different GPUs
  # -- so the count of distinct UUIDs is the only thing that answers the
  # question. Fewer devices than ranks is a legal allocation and says so; every
  # rank on ONE device is what defeats the suite, and only that fails.
  if !DEVICE
    skip("one rank per device", "no device identity on this backend")
  elseif nR > 1 && distinct == 1
    check("one rank per device", false,
          "every rank is on the SAME device -- ask the scheduler for one each")
  else
    check("one rank per device", true,
          distinct == nR ? "one each" :
                           string(nR, " ranks share ", distinct, " devices"))
  end

  say("  ", rpad("pedantic math", 42), WANT == "cuda" ?
      (PEDANTIC ? "on" : "NOT AVAILABLE") : "n/a")
  say("  ", rpad("MPI library", 42), mpiLibrary())
  forced = get(ENV, "OBLIQUE_MPI_DEVICE", "")
  say("  ", rpad("halo leaves the arena", 42),
      STAGED  ? "STAGED through the host (one extra copy each way)" :
      !DEVICE ? "directly (host memory)" :
                "directly, from device memory",
      forced == "" ? "" :
        string("   (OBLIQUE_MPI_DEVICE=", forced, ", not what the library reports)"))
end

if STAGED && DEVICE
  say()
  say("  This MPI build does not report GPU support, so the halo is copied")
  say("  through the host. Every row below still runs, and slower than it")
  say("  should. To send from the device instead, point MPI.jl at the node's")
  say("  own CUDA-aware MPI -- 'MPIPreferences.use_system_binary(...)' with")
  say("  the library's directory in 'extra_paths' -- or, if you know the build")
  say("  supports it without saying so, re-run with OBLIQUE_MPI_DEVICE=1.")
end

# --------------------------------------------------------------------------
# 1. The transport, before any solver.
#
# A ring: every rank sends to the next and receives from the previous, so every
# rank runs the same code and a throw on one is a throw on all -- an asymmetric
# probe would leave its peer blocked in a receive that never completes. At one
# rank it is a self-send, which is legal because the receive is posted first,
# and it still answers the only question that matters on a single GPU.
#
# Two shapes, because they are two different questions of MPI.jl, and the one
# that decides the suite is the second: 'alloc!' returns 'view(ws.data, a:b)'.
# --------------------------------------------------------------------------
say()
say("The wire:")

function probe(name, makeBuf)
  if !DIRECT
    skip(name, "the halo is staged through the host on this build")
    return
  end
  say("  ...probing ", name)          # flushes, so a segfault names its probe
  src, dst = mod(rank - 1, nR), mod(rank + 1, nR)
  ok, why  = true, ""
  try
    sb = makeBuf(); fill!(sb, Float64(rank) + 0.5)
    rb = makeBuf(); fill!(rb, -1.0)
    reqs = MPI.Request[MPI.Irecv!(rb, src, 77, comm.comm),
                           MPI.Isend(sb, dst, 77, comm.comm)]
    MPI.Waitall(reqs)
    ok = all(==(Float64(src) + 0.5), Array(rb))
    ok || (why = "arrived wrong")
  catch e
    ok  = false
    why = first(replace(sprint(showerror, e), '\n' => ' '), 110)
  end
  check(name, ok, why)
  return
end

devVec(n) = KernelAbstractions.allocate(backend, Float64, n)

probe("a backend array over the wire", () -> devVec(256))

# A view of a larger allocation, which is the arena's own shape, at sizes that
# bracket the eager/rendezvous boundary. The largest is bigger than any halo
# this suite sends and comparable with the scaling row's.
for n in (256, 16384, 262144)
  probe(@sprintf("a VIEW of one (the arena), %6.0f kB", n * 8 / 1024),
        () -> view(devVec(4 * n), n + 1 : 2 * n))
end

# --------------------------------------------------------------------------
# 2. The halo itself, isolated from the solver.
#
# Fill every owned cell with a function of its GLOBAL id, zero the halo,
# exchange once, and require that every halo cell now holds the owner's answer.
# In a solve a wrong pack list and a wrong wire look the same; here they do not.
# --------------------------------------------------------------------------
const N, x0, x1 = [24, 24], [0.0, 0.0], [1.0, 0.6]

devZeros(n) = (z = KernelAbstractions.allocate(backend, Float64, n);
               fill!(z, 0.0); z)

idValue(id) = 1.0 + 1.0e-6 * id

let
  if nR >= 2
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, haloDepth = 2)
    g   = Oblique.partitionedGrid(dec, rank; comm = comm)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    ex  = Oblique.bindDevice(Oblique.GPUExec(backend), g)
    ws  = Oblique.Workspace(devZeros(64 * max(g.nCells, g.nFaces, 8)))

    host = zeros(Float64, g.nCells, 1)
    for c = 1:g.nCells
      host[c, 1] = Oblique.isOwned(g, c) ? idValue(Oblique.domainCellId(g, c)) : 0.0
    end
    U = KernelAbstractions.allocate(backend, Float64, g.nCells, 1)
    copyto!(U, host)

    Oblique.exchangeHalo!(g, U, ws, ex)

    back  = Array(U)
    nHalo = 0
    worst = 0.0
    for c = 1:g.nCells
      (Oblique.isOwned(g, c) || Oblique.isGhost(g, c)) && continue
      nHalo += 1
      worst  = max(worst, abs(back[c, 1] - idValue(Oblique.domainCellId(g, c))))
    end
    total = round(Int, Oblique.globalSum(comm, Float64(nHalo)))
    check("every halo cell holds the owner's value",
          Oblique.globalMax(comm, worst) == 0.0 && total > 0,
          string(total, " halo cells over ", nR, " rank(s)"))
  else
    skip("every halo cell holds the owner's value", "needs 2 ranks")
  end
end

# --------------------------------------------------------------------------
# 3. The solver.
# --------------------------------------------------------------------------
const CPU   = Oblique.SerialExec()
const GPU   = Oblique.GPUExec(backend)        # unbound: a run binds it to its grid
const ARENA = 200

# The host comparison's sanity bound, relative: loose enough that only a wrong
# answer trips it, which is all this suite has to say about arithmetic it does
# not gate. The cut row shows why a tight one is the wrong instrument -- its
# mesh carries a cell clamped to the degenerate floor ('minFraction = 1e-9',
# printed by the row), where the residual is amplified by up to the inverse of
# that fraction, so an honest ulp bound there is nine orders wider than
# on a body-free mesh.
const HOST_SANITY = 1.0e-8

arenaFor(exec, n) = exec isa Oblique.GPUExec ? Oblique.Workspace(devZeros(n)) : Oblique.Workspace(n)

wallsOn!(g) = for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end

eulerProblem(; flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
             stencil = Oblique.WideNeighbours()) =
  Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
              Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction,
                               gradient = Oblique.LeastSquares(stencil)))

diffusionProblem() =
  Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
              Oblique.DiffusionFV())

# A run on 'g', its conditions attached, with its arena where its kernels run.
runOn(problem, scheme, g, exec; control = Oblique.StepControl(cfl = 0.4),
      ws = arenaFor(exec, ARENA * max(g.nCells, g.nFaces, 8)), callbacks = ()) =
  Oblique.init(problem, scheme, g; ws = ws, control = control, exec = exec,
               callbacks = callbacks)

# Written against the centroid, so the field does not depend on the split.
function eulerOn!(integ)
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  Cv, R = th.Cv, th.R
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    p   = Oblique.cellCentroid(g, c)
    rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*p[2])
    P   = 1.0e5*(1.0 + 0.30*sin(3.0*p[1] + 2.0*p[2]))
    u   =  90.0*sin(2.0*p[2])
    v   = -60.0*cos(3.0*p[1])
    U[c, L.irho]     = rho
    U[c, L.irhou[1]] = rho*u
    U[c, L.irhou[2]] = rho*v
    U[c, L.irhoEt]   = rho*(Cv*P/(rho*R) + 0.5*(u^2 + v^2))
  end
  copyto!(integ.U, U)
  return integ
end

# A blob rather than the wall temperature: a field that starts AT the steady
# state lets a Krylov solver converge before it has iterated, which is how a
# host loop once hid inside 'NoPreconditioner'.
function diffusionOn!(integ)
  g = integ.grid
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    U[c, 1] = 300.0 + 200.0 * exp(-40 * ((x[1]-0.5)^2 + (x[2]-0.3)^2))
  end
  copyto!(integ.U, U)
  return integ
end

# The end time and the number of steps taken to reach it.
go(integ, tEnd) = (Oblique.solve!(integ, tEnd), integ.step)

function ownedMap(g, d)
  U = Array(d.U)
  m = Dict{Int64,Vector{Float64}}()
  for c = 1:g.nCells
    Oblique.isOwned(g, c) && (m[Oblique.domainCellId(g, c)] = U[c, :])
  end
  return m
end

# max |this rank's owned cells - the reference|, and the reference's own largest
# magnitude, which is what an ulp of the answer is an ulp OF.
function worstAgainst(g, U, ref)
  worst, scale = 0.0, 0.0
  for c = 1:g.nCells
    Oblique.isOwned(g, c) || continue
    r = get(ref, Oblique.domainCellId(g, c), nothing)
    r === nothing && return (Inf, scale)
    worst = max(worst, maximum(abs, U[c, :] .- r))
    scale = max(scale, maximum(abs, r))
  end
  return worst, scale
end

# 'build(exec, decomposed)' returns (grid, run). Three runs per rank: the
# serial host, this rank's own backend undecomposed, and the decomposed one.
# Each rank computes both references for itself -- the meshes are small, and
# gathering one would put a second transport inside the thing being tested.
function solverRow(build, name, tEnd; tol = 0.0)
  gH, iH    = build(CPU, false)
  tH, _     = go(iH, tEnd)
  refH      = ownedMap(gH, iH)

  gD, iD    = build(GPU, false)
  tD, _     = go(iD, tEnd)
  refD      = ownedMap(gD, iD)

  gP, iP    = build(GPU, true)
  tP, steps = go(iP, tEnd)

  UP     = Array(iP.U)
  wD, _  = worstAgainst(gP, UP, refD)
  wH, sc = worstAgainst(gP, UP, refH)

  wD     = Oblique.globalMax(comm, wD)
  wH     = Oblique.globalMax(comm, wH)
  sc     = max(Oblique.globalMax(comm, sc), 1.0)
  nOwned = round(Int, Oblique.globalSum(comm,
                   Float64(count(c -> Oblique.isOwned(gP, c), 1:gP.nCells))))
  nWant  = length(refD)

  # The gate: the same backend, the same arithmetic, a different rank count.
  # The end time is part of it -- 'dt' is an exact 'min' reduced over ranks, so
  # a decomposition cannot move it either.
  okD = tol > 0 ? wD <= tol * sc : wD === 0.0
  okT = tol > 0 ? abs(tP - tD) <= tol * abs(tD) : tP === tD
  okH = isfinite(wH) && wH <= HOST_SANITY * sc
  ok  = okD && okT && okH && nOwned == nWant

  # A mesh with a body in it reports the smallest volume fraction it carries,
  # because that is what the host column's size is a fraction OF. Both
  # reductions are reached by every rank: the count decides the branch and it
  # is the same number everywhere.
  cut = ""
  if hasproperty(gP, :cut) && gP.cut !== nothing
    # Counted over OWNED cells: 'cutReport' describes this rank's piece, halo
    # cells included, so summing its count over ranks counts the seam twice --
    # measured as 26, 35 and 56 for the same mesh at 1, 2 and 4 ranks.
    mine = count(c -> Oblique.isOwned(gP, c) && Oblique.isCutCell(gP.cut, c), 1:gP.nCells)
    nCut = round(Int, Oblique.globalSum(comm, Float64(mine)))
    nCut > 0 && (cut = @sprintf("  %d cut, minFrac %.0e", nCut,
                                Oblique.globalMin(comm, Oblique.cutReport(gP.cut).minFraction)))
  end

  ok || (global failures += 1)
  say("  ", rpad(name, 42), ok ? "PASS" : "FAIL",
      @sprintf("  vs 1 GPU %-9.3g  vs host %8.1f ulp of %-9.3g  steps %-4d cells %d/%d%s%s",
               wD, isfinite(wH) ? wH / eps(sc) : Inf, sc, steps, nOwned, nWant,
               okT ? "" : "  DECOMPOSED END TIME DIFFERS", cut))
  return
end

say()
say("Euler   (the GATE is 'vs 1 GPU': bit-identical at every rank count.")
say("         'vs host' is device arithmetic against host arithmetic, which is")
say("         reported here and gated in 'gputests.jl'.)")

const TEND = 6.0e-4

for (name, scheme, flux, reconstruction, stencil) in
    (("CartesianGrid, MUSCLHancock + Roe",  Oblique.MUSCLHancock(),  Oblique.RoeFlux(),
      Oblique.BarthJespersen(),     Oblique.WideNeighbours()),
     ("CartesianGrid, EulerExplicit",       Oblique.EulerExplicit(), Oblique.RoeFlux(),
      Oblique.BarthJespersen(),     Oblique.FaceNeighbours()),
     ("CartesianGrid, MUSCLHancock + AUSM", Oblique.MUSCLHancock(),  Oblique.AUSMFlux(),
      Oblique.Venkatakrishnan(0.3), Oblique.WideNeighbours()))

  solverRow(name, TEND) do exec, dec
    problem = eulerProblem(; flux = flux, reconstruction = reconstruction, stencil = stencil)
    hd = Oblique.haloDepth(problem, scheme)
    g  = dec ?
      Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                                     haloDepth = hd),
                          rank; comm = comm) :
      Oblique.CartesianGrid(N, x0, x1)
    wallsOn!(g)
    return g, eulerOn!(runOn(problem, scheme, g, exec))
  end
end

# A mesh big enough that a step's kernels are MILLISECONDS rather than
# microseconds, which is what it takes for an unsynchronized pack to still be
# running when MPI reads the buffer it writes. Every row above is 24 x 24, where
# the whole queue drains faster than such a race needs -- so all of them passed
# on the direct path while the 1024 scaling row threw a 'DomainError' out of
# 'sqrt'. A gate whose rows are all small cannot see it.
solverRow("CartesianGrid, 256^2, a halo worth racing", 6.0e-5) do exec, dec
  hd = Oblique.haloDepth(eulerProblem(), Oblique.MUSCLHancock())
  g  = dec ?
    Oblique.partitionedGrid(Oblique.CartesianDecomposition([256, 256], x0, x1;
                                                   nRanks = nR, haloDepth = hd),
                        rank; comm = comm) :
    Oblique.CartesianGrid([256, 256], x0, x1)
  wallsOn!(g)
  return g, eulerOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec))
end

buildTree() = Oblique.OctreeGrid(x0, x1; level = 4, maxLevel = 5,
                             refine = (p, l) -> p[1] < 0.5)

solverRow("OctreeGrid, refined", TEND) do exec, dec
  hd = Oblique.haloDepth(eulerProblem(), Oblique.MUSCLHancock())
  g  = if dec
    gg = buildTree()
    Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                              haloDepth = hd, comm = comm, nRanks = nR)
  else
    buildTree()
  end
  wallsOn!(g)
  return g, eulerOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec))
end

# A mesh that follows a blast's front, regridded after every step. Each rank
# decides on its host copy, the cells the new Morton split gives another rank
# move between processes through the host, and each rank's device copy of its
# new piece is made again; the gate is the one every row has, so the leaf set
# and every value must equal the one-GPU run's.
function blastOn!(integ)
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    p   = Oblique.cellCentroid(g, c)
    hot = (p[1] - 0.5)^2 + (p[2] - 0.3)^2 < 0.15^2
    rho = hot ? 1.0   : 0.125
    P   = hot ? 1.0e6 : 1.0e5
    U[c, L.irho]   = rho
    U[c, L.irhoEt] = th.Cv * P / th.R
  end
  copyto!(integ.U, U)
  return integ
end

const BLAST_ADAPT = Oblique.Adaptation(
  criterion = Oblique.LohnerCriterion(s -> view(s.V, :, Oblique.layout(eulerProblem().physics).iP)),
  interval = 1, refineAbove = 0.2, coarsenBelow = 0.05, maxLevel = 5)

solverRow("OctreeGrid, adaptive, from 64 cells", 8.0e-5) do exec, dec
  hd = Oblique.haloDepth(eulerProblem(), Oblique.MUSCLHancock())
  gg = Oblique.OctreeGrid(x0, x1; level = 3, maxLevel = 5)
  g  = dec ? Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                       haloDepth = hd, comm = comm, nRanks = nR) : gg
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec;
                           callbacks = (Oblique.Regrid(BLAST_ADAPT),)))
end

# The densest traffic on any row: the cut geometry's '2D+2' setup exchange, the
# integer 'kappa' field, and state redistribution's exchange of 'U' once per
# STAGE -- three kinds that exist nowhere else, every one of them device
# to device between processes here.
solverRow("cut cells + redistribution", TEND) do exec, dec
  body = Oblique.Sphere([0.45, 0.28], 0.15)
  hd   = Oblique.embeddedHaloDepth(eulerProblem(), Oblique.MUSCLHancock())
  g    = if dec
    gg = Oblique.OctreeGrid(x0, x1; level = 4)
    Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                              haloDepth = hd, comm = comm, nRanks = nR)
  else
    Oblique.OctreeGrid(x0, x1; level = 4)
  end
  Oblique.embedBoundary!(g, body; names = :body)      # a collective when decomposed
  wallsOn!(g)
  return g, eulerOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec))
end

# A box periodic both ways reaches across its sides through its halo when it is
# decomposed, so the halo wraps from the last rank's side to the first's; its
# one-rank piece, which reaches across the same way, is the reference.
periodicGrid(problem, scheme, dec) =
  Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = dec ? nR : 1, periodic = (true, true),
                                                 haloDepth = Oblique.haloDepth(problem, scheme)),
                      dec ? rank : 0; comm = dec ? comm : Oblique.SerialComm())

solverRow("CartesianGrid, periodic", TEND) do exec, dec
  g = periodicGrid(eulerProblem(), Oblique.MUSCLHancock(), dec)
  return g, eulerOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec))
end

# The finite-difference space at order 6: a halo three cells deep, the deepest
# any row sends, the split sum's lines reading across it.
solverRow("PointValueFD, order 6", TEND) do exec, dec
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
                        Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  scheme = Oblique.SSPRK3()
  hd = Oblique.haloDepth(problem, scheme)
  g  = dec ?
    Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, haloDepth = hd), rank; comm = comm) :
    Oblique.CartesianGrid(N, x0, x1)
  wallsOn!(g)
  return g, eulerOn!(runOn(problem, scheme, g, exec))
end

# An unstructured grid, cut by bisection: halo lists a partition derives from
# connectivity, not from a box's indices.
skewedSquare(n) = (vc = zeros(n + 1, n + 1, 2);
                   for i = 1:n+1, j = 1:n+1
                     xi, eta = (i - 1) / n, (j - 1) / n
                     vc[i, j, 1] = x1[1] * (xi + 0.05 * sin(pi * xi) * sin(2pi * eta))
                     vc[i, j, 2] = x1[2] * (eta + 0.05 * sin(pi * eta) * sin(2pi * xi))
                   end;
                   Oblique.UnstructGrid(vc))

solverRow("UnstructGrid, MUSCLHancock + Roe", TEND) do exec, dec
  hd = Oblique.haloDepth(eulerProblem(), Oblique.MUSCLHancock())
  g  = if dec
    gg = skewedSquare(20)
    Oblique.partitionedUnstructGrid(gg, Oblique.bisectionPartition(gg, nR), rank;
                                haloDepth = hd, comm = comm, nRanks = nR)
  else
    skewedSquare(20)
  end
  wallsOn!(g)
  return g, eulerOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec))
end

# The dynamic model: the test filter's contractions and then the eddy viscosity
# exchanged, between no-slip walls and a lid.
solverRow("Navier-Stokes, the dynamic model", TEND) do exec, dec
  fluid   = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7, subgrid = Oblique.DynamicSmagorinsky())
  problem = Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4), transport = fluid),
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                         faceGradient = Oblique.Corrected()))
  scheme = Oblique.MUSCLHancock()
  hd = Oblique.haloDepth(problem, scheme)
  g  = dec ?
    Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, haloDepth = hd), rank; comm = comm) :
    Oblique.CartesianGrid(N, x0, x1)
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [60.0, 0.0]) : Oblique.NoSlipWall())
  end
  return g, eulerOn!(runOn(problem, scheme, g, exec))
end

say()
say("Diffusion   (the operator exchanges the halo once per APPLY)")

solverRow("implicit, Jacobi", 2.0e-2) do exec, dec
  scheme = Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 30))
  hd = Oblique.haloDepth(diffusionProblem(), scheme)
  g  = dec ?
    Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                                   haloDepth = hd),
                        rank; comm = comm) :
    Oblique.CartesianGrid(N, x0, x1)
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
  end
  return g, diffusionOn!(runOn(diffusionProblem(), scheme, g, exec;
                               control = Oblique.StepControl(fo = 5.0)))
end

# The one row that cannot be bit-identical BY CONSTRUCTION: 'BiCGStab' is
# steered by 'rowDot', a sum over rows, and a backend that chunks differently
# sums in a different order. The allowance is ten times the solver's own
# convergence tolerance, and it applies to both comparisons.
solverRow("implicit, BiCGStab", 2.0e-2; tol = 1.0e-9) do exec, dec
  scheme = Oblique.ImplicitEuler(Oblique.BiCGStab())
  hd = Oblique.haloDepth(diffusionProblem(), scheme)
  g  = dec ?
    Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                                   haloDepth = hd),
                        rank; comm = comm) :
    Oblique.CartesianGrid(N, x0, x1)
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
  end
  return g, diffusionOn!(runOn(diffusionProblem(), scheme, g, exec;
                               control = Oblique.StepControl(fo = 5.0)))
end

say()
say("Incompressible flow, PISO   (HbyA and rAU exchanged once a correction, the")
say("         pressure once a solve, and the multigrid's coarsest level gathered)")

pisoProblem(; subgrid = Oblique.NoSubgrid()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01, subgrid = subgrid),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     faceGradient = Oblique.Corrected(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
const PISO_JACOBI = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                             pressureSolver = Oblique.Jacobi(nSweeps = 200))
const PISO_AMG    = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-12,
                                                           norm = Oblique.ScaledMaxNorm()),
                             pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                                    tol = 1e-12, norm = Oblique.ScaledMaxNorm()))

# The cavity from rest, its lid along the top, built on the host and copied.
function cavityOn!(g, problem, scheme, exec)
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
  end
  integ = runOn(problem, scheme, g, exec; control = Oblique.StepControl(cfl = 1.0))
  copyto!(integ.U, zeros(Float64, size(integ.U)...))
  return integ
end

boxOrPieces(problem, scheme, dec) = dec ?
  Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                                 haloDepth = Oblique.haloDepth(problem, scheme)),
                      rank; comm = comm) :
  Oblique.CartesianGrid(N, x0, x1)

# Jacobi at fixed sweep counts reduces nothing: bit for bit.
solverRow("PISO, cavity, Jacobi, BDF2", 0.05) do exec, dec
  g = boxOrPieces(pisoProblem(), PISO_JACOBI, dec)
  return g, cavityOn!(g, pisoProblem(), PISO_JACOBI, exec)
end

# The default solvers' structure, the multigrid under BiCGStab and conjugate
# gradients: its aggregates stay within a rank, so a decomposition changes the
# preconditioner and the answer moves within the solves' tolerance.
solverRow("PISO, cavity, multigrid both ways", 0.05; tol = 1.0e-9) do exec, dec
  g = boxOrPieces(pisoProblem(), PISO_AMG, dec)
  return g, cavityOn!(g, pisoProblem(), PISO_AMG, exec)
end

# The turbulent channel's configuration: periodic along the stream through the
# halo, graded to the walls, a uniform force, central convection, the
# symmetry-preserving coupling, the faces' Courant measure, BDF2 and WALE's
# model; its one-rank piece is the reference.
solverRow("PISO, a periodic graded channel, WALE", 0.2) do exec, dec
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / 180,
                                                       subgrid = Oblique.WALE(),
                                                       force = Oblique.UniformForce((1.0, 0.0))),
                        Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                               velocityCorrection = Oblique.SymmetryPreserving(),
                                               gradient = Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                                               courant = Oblique.FaceCourant()))
  wall(s) = (1 + tanh(1.8 * (2s - 1)) / tanh(1.8)) / 2
  g = Oblique.partitionedGrid(Oblique.CartesianDecomposition([24, 16], [0.0, -1.0], [2pi, 1.0]; nRanks = dec ? nR : 1,
                                                     periodic = (true, false), grading = (1, wall),
                                                     haloDepth = Oblique.haloDepth(problem, PISO_JACOBI)),
                          dec ? rank : 0; comm = dec ? comm : Oblique.SerialComm())
  for k in (:bottom, :top); Oblique.setBC!(g, k, Oblique.NoSlipWall()); end
  integ = runOn(problem, PISO_JACOBI, g, exec; control = Oblique.StepControl(cfl = 0.5))
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    p = Oblique.cellCentroid(g, c)
    d = 1 - p[2]^2
    U[c, 1] = 15.0 * d + 2.0 * sin(2 * p[1]) * d
    U[c, 2] = 0.5 * sin(p[1]) * d^2
  end
  copyto!(integ.U, U)
  return g, integ
end

# --------------------------------------------------------------------------
# 4. One thing only a session with both deferred files loaded can say.
# --------------------------------------------------------------------------
say()
say("The load:")

# 'ObliqueKAExt' and 'ObliqueMPIExt' are both extensions, so this is the only place
# their methods are ever in one session together.
let amb = rank == 0 ? detect_ambiguities(Oblique; recursive = true) : []
  check("no ambiguity with both files loaded", isempty(amb),
        isempty(amb) ? "" : string(amb))
end

# --------------------------------------------------------------------------
# 5. What it BUYS, which is the only reason to book four of them.
#
# Two questions, and one line cannot answer both. **Strong** scaling holds the
# global mesh fixed, so more ranks means a smaller problem on each GPU -- and
# this device is latency-bound a long way above its flat floor, so
# a strong curve that flattens has mixed the transport's cost with the per-GPU
# problem shrinking and cannot say which it measured. **Weak** scaling holds the
# cells per RANK fixed, so the per-GPU work does not move and what is left over
# is the transport. Run both and the two effects are separated.
#
# 'OBLIQUE_SCALING' selects: '1' or 'strong', 'weak', or 'both'. Off by default --
# this file is a gate, and 'gpubench.jl' is where measurement lives.
# --------------------------------------------------------------------------
function scalingRow(label, N, procs, tScale)
  problem, scheme = eulerProblem(), Oblique.MUSCLHancock()
  dec = Oblique.CartesianDecomposition(N, [0.0, 0.0], [1.0, 1.0];
                                   nRanks = nR, procs = procs,
                                   haloDepth = Oblique.haloDepth(problem, scheme))
  g  = Oblique.partitionedGrid(dec, rank; comm = comm)
  wallsOn!(g)
  # One arena for every repeat; each repeat is a new run from the start.
  ws = arenaFor(GPU, ARENA * max(g.nCells, g.nFaces, 8))
  newRun() = eulerOn!(runOn(problem, scheme, g, GPU; ws = ws))

  go(newRun(), tScale)                    # warm-up: this is what compiles it

  best = Inf
  for _ = 1:3
    integ = newRun()
    GC.gc()
    KernelAbstractions.synchronize(backend)
    Oblique.barrier(comm)                     # the measurement is the SLOWEST rank
    t0 = time_ns()
    _, steps = go(integ, tScale)
    KernelAbstractions.synchronize(backend)
    Oblique.barrier(comm)
    best = min(best, (time_ns() - t0) / 1.0e6 / steps)
  end
  best = Oblique.globalMax(comm, best)

  cells = prod(N)
  say(@sprintf("  %-8s %5d x %-5d %10d cells, %9d per rank:  %8.3f ms/step  %8.2f Mcell-steps/s",
               label, N[1], N[2], cells, cells ÷ nR, best, cells / best / 1000))
  return
end

let want = lowercase(get(ENV, "OBLIQUE_SCALING", "0"))
  if want != "0"
    # The process grid is asked for explicitly, so that the weak mesh is exactly
    # 'NS' cells per rank along each axis rather than a rounded square root.
    NS = parse(Int, get(ENV, "OBLIQUE_SCALING_N", "1024"))
    p  = Tuple(Oblique.balancedProcs(nR, Oblique.SmallVec(Int64[NS, NS])))

    say()
    # The transport is named once, because a staged halo and a direct one are
    # two different measurements and a log that does not say which is which is
    # worth neither of them.
    say("What it buys, halo ",
        STAGED  ? "STAGED through the host" :
        !DEVICE ? "in host memory" : "sent from the device",
        ", ranks laid out ", p, "   (compare each line across rank counts)")

    # 'dt' is CFL times the spacing over the fastest wave, so dividing the end
    # time by the finest axis count is about twenty steps whatever the mesh --
    # which is what keeps the rows comparable to each other and to 'gpubench.jl'.
    if want in ("1", "strong", "both")
      scalingRow("strong", [NS, NS], p, 0.005 / NS)
    end
    if want in ("weak", "both")
      NW = [NS * p[1], NS * p[2]]
      scalingRow("weak", NW, p, 0.005 / maximum(NW))
    end
  end
end

# --------------------------------------------------------------------------
anyFail = Oblique.globalMax(comm, Float64(failures)) > 0
say()
say("=" ^ 80)
say(anyFail ? "FAILED" : "ALL PASS",
    "   ", nR, " rank(s), backend ", WANT,
    STAGED ? ", halo STAGED through the host" : "")
say("=" ^ 80)

Oblique.barrier(comm)
anyFail && exit(1)
