#
# What a cell's chemistry costs on the host and on a device. A
# measurement, not a gate.
#
#     julia -t 4 test/chembench.jl          # the host serially and on its threads
#     julia -t 4 test/chembench.jl cuda     # ...and a CUDA device
#     julia test/chembench.jl cpu           # ...and KernelAbstractions' CPU backend, which checks the file
#     julia test/chembench.jl quick         # small meshes, to check the file
#
# Per mechanism (Li et al.'s hydrogen, 13 species, and GRI-Mech 3.0, 53), box,
# backend and integrator, Rodas5P and alpha-QSS:
#
#   * REACT, one 'reactCells!' over every cell for a split step's half, the
#     cells from a hot kernel to the cold gas around it, so they take different
#     substeps, each cell starting from the substep the half before left it,
#     as in a run: ms a call and ns a cell, the faster of the two calls after
#     the half that leaves the substeps (the one at a million cells). On a
#     device in seven forms: as 'reactCells!' does, its arena with room for as
#     many work items as it takes ('built'), and the chunked loop at 1, 2, 4
#     and 8 cells a work item, its cells in order of their last substep ('1
#     cost' to '8 cost') or of their index ('1 index', '8 index'). Serially on
#     the smallest box alone, where a cell costs what it does on any;
#   * ITEM, the cells a work item integrates, or a host's chunk;
#   * SPREAD, the cells' last substeps, the largest over the smallest: on a
#     device a warp waits for its slowest cell;
#   * DY, the largest difference of a mass fraction from Rodas5P's at rtol
#     1e-9 over the cells, the integrator's accuracy at its default tolerance;
#   * STEP, a flame's step, the mechanism's kinetics and mixture-averaged
#     transport under Strang's splitting around SSPRK3, ms a step, its arena
#     with room for as many work items as its chemistry takes.
#
# An arena holds the larger of what the flow's step peaked at on a 32^2 box,
# scaled to its own and a quarter more, and the chemistry's scratch, which a
# step takes in turn. A row whose arena would take more than four fifths of
# the memory free is skipped, saying so, and each row's memory is freed before
# the next: a guess of a few hundred columns a cell built 58 GB arenas for a
# million cells of GRI-Mech 3.0, row after row, until the host's memory ran
# out (2026-11-25).
#

using Oblique, Printf

const WANT = let dev = filter(a -> a in ("cpu", "cuda", "roc"), lowercase.(ARGS))
  isempty(dev) ? "host" : dev[1]
end
const DEVICE = WANT != "host"
const QUICK  = "quick" in ARGS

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

const DATA = joinpath(@__DIR__, "data", "mechanisms")
const MECHS = (("hydrogen", Oblique.readCantera(joinpath(DATA, "li2003", "li2003.yaml")),
                ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76], 1000.0, 1.0e-6),
               ("methane", Oblique.readCantera(joinpath(DATA, "gri30", "gri30.yaml")),
                ["CH4" => 1.0, "O2" => 2.0, "N2" => 7.52], 1500.0, 1.0e-6))
const SIZES = QUICK ? (16,) : (64, 256, 512, 1024)
const METHODS = (("Rodas5P", Oblique.Rodas5P()), ("alpha-QSS", Oblique.AlphaQSS()))

# Each backend with whether it is a device's; 'GPUExec' exists only once the
# device code is loaded.
execs() = (("serial", Oblique.SerialExec(), false),
           (Threads.nthreads() > 1 ? (("$(Threads.nthreads()) threads", Oblique.ThreadedExec(), false),) : ())...,
           (DEVICE ? (("device", Oblique.GPUExec(backend), true),) : ())...)

arenaFor(dev, k) = dev ? Oblique.Workspace(devZeros(k)) : Oblique.Workspace(k)

# Whether an arena of 'k' numbers fits in four fifths of the memory free where
# it would live, saying so where it does not.
function fits(dev, k)
  dev && WANT == "cuda" && CUDA.reclaim()
  free = dev && WANT == "cuda" ? Float64(CUDA.free_memory()) : Float64(Sys.free_memory())
  8.0 * k <= 0.8 * free && return true
  say(@sprintf("    skipped: its arena would take %.1f GB of the %.1f GB free", 8.0e-9 * k, 1.0e-9 * free))
  return false
end

# The forms of 'reactCells!' a device's rows compare: as built, and the
# chunked loop at a fixed number of cells a work item, by cost or by index.
const FORMS = (("built", 0, true), ("1 cost", 1, true), ("2 cost", 2, true), ("4 cost", 4, true),
               ("8 cost", 8, true), ("1 index", 1, false), ("8 index", 8, false))

function reactForm!(method, physics, U, V, dt, substep, g, ws, exec, cells, ordered)
  source = physics.source
  N  = Oblique.nComposition(physics)
  M  = N + 1
  L  = Oblique.layout(physics)
  ns = Oblique.stiffScratch(method, M)
  step = convert(eltype(U), dt)
  nOwned = count(c -> Oblique.isOwned(g, c), 1:g.nCells)
  order = ordered ? Oblique.sortedByCost(g, substep, exec, (c for c = 1:g.nCells if Oblique.isOwned(g, c)), nOwned, nOwned) :
                    1:g.nCells
  n   = length(order)
  nch = cld(n, cells)
  lay = Oblique.scratchLayout(exec)
  m   = Oblique.mark!(ws)
  scratch = Oblique.chunkScratch!(ws, lay, Oblique.reactionScratch(method, physics), nch)
  owned = Oblique.ownedMask(g, exec)
  kin, gas, W = source.table, physics.thermo, source.molarMass
  Oblique.forEachChunk(exec, n, nch) do lo, hi, ichunk
    buf = Oblique.chunkSlice(scratch, lay, ichunk)
    w   = Oblique.stiffWork(method, view(buf, 1:ns), M)
    rc  = Oblique.Reactor(kin, gas, view(buf, ns + 1 : ns + N), view(buf, ns + N + 1 : ns + 2 * N))
    y   = view(buf, ns + 2 * N + 1 : ns + 2 * N + M)
    for k = lo:hi
      c = order[k]
      owned[c] || continue
      for j = 1:N
        y[j] = U[c, L.irhoY[j]] / W[j]
      end
      y[M] = V[c, L.iT]
      out = Oblique.stiffIntegrate!(y, method, rc, step, substep[c] > 0 ? substep[c] : step, w)
      substep[c] = out.status == Oblique.STIFF_DONE ? out.step : -oftype(step, out.status)
      for j = 1:N
        U[c, L.irhoY[j]] = y[j] * W[j]
      end
    end
  end
  Oblique.release!(ws, m)
  return nothing
end

formOf(cells, ordered) = cells == 0 ? Oblique.reactCells! : (args...) -> reactForm!(args..., cells, ordered)

# The cells a form's loop runs over on the box 'g' of 'width' species, every
# cell but where it goes by cost, and the chunks it runs them in, with 'room'
# numbers free. A fixed form by cost sorts on any box; 'reactCells!' where the
# backend does.
function chunksOf(cells, ordered, exec, g, width, per, room)
  owned = length(Oblique.ownedCells(g))
  sorted = cells == 0 ? Oblique.ordersByCost(exec, owned, width) : ordered
  n = sorted ? owned : g.nCells
  return n, cells == 0 ? Oblique.scratchChunks(exec, n, per, room) : cld(n, cells)
end

# The mechanism's mixture under 'transport', its kinetics or none.
function gasPhysics(mech; transport = Oblique.Inviscid(), reacting = true)
  gas = Oblique.IdealGasMixture(mech)
  source = reacting ? Oblique.Kinetics(mech) : Oblique.NoSource()
  return Oblique.NavierStokes(dim = 2, thermo = gas, source = source, transport = transport)
end

# A box of n^2 cells of the mixture, a hot kernel in it, run by 'scheme', its
# arena 'arena' numbers or a generous guess.
function boxOf(mech, X, T0, n, exec, dev; transport = Oblique.Inviscid(), scheme = Oblique.SSPRK3(),
               arena = nothing, reacting = true)
  physics = gasPhysics(mech; transport = transport, reacting = reacting)
  gas = physics.thermo
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                           faceGradient = transport isa Oblique.Inviscid ? Oblique.Uncorrected() : Oblique.Corrected())
  g = Oblique.CartesianGrid([n, n], [0.0, 0.0], [0.01, 0.01])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.SlipWall())
  end
  length0 = arena === nothing ? (300 + 60 * length(mech.species)) * max(g.nCells, g.nFaces) : arena
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, g; exec = exec, ws = arenaFor(dev, length0),
                   control = Oblique.StepControl(cfl = 0.4))
  Y = Oblique.composition(mech; X = X)
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    T = T0 + 800.0 * exp(-sum(abs2, x .- 0.005) / 0.002^2)
    rho = 101325.0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, U, c, rho, [0.0, 0.0], T, Y)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  return integ, U
end

# What the flow, the mixture's without its reaction, peaks at in the arena on
# a 32^2 box of the backend, per cell or face, its state made or a step taken;
# and an arena of the larger of that on an n^2 box, a quarter more, and
# 'scratch' numbers.
function flowPeak(mech, X, T0, exec, dev; transport = Oblique.Inviscid(), stepping = true)
  probe, _ = boxOf(mech, X, T0, 32, exec, dev; transport = transport, reacting = false)
  stepping && Oblique.step!(probe)
  sync()
  g = probe.grid
  perElement = probe.data.ws.peak / max(g.nCells, g.nFaces)
  probe = nothing
  GC.gc(true)
  return perElement
end

arenaOf(perElement, n, scratch) = max(ceil(Int, 1.25 * perElement * 2 * (n + 2)^2), scratch) + 4_000_000

# The largest difference of a mass fraction from the reference's over the
# owned cells.
function massFractionGap(integ, Uref)
  g, L = integ.grid, Oblique.layout(integ.problem.physics)
  U = Array(integ.U)
  own = Oblique.ownedCells(g)
  return maximum(maximum(abs.(U[c, L.irhoY] .- Uref[c, L.irhoY])) / U[c, L.irho] for c in own)
end

function react(name, mech, X, T0, dt)
  say("\n$name, $(length(mech.species)) species: REACT (a half step of $(dt * 1e6) us)")
  say(@sprintf("  %-9s %-11s %-10s %-8s %6s %10s %10s %8s %9s", "cells", "backend", "method", "form", "item",
               "ms a call", "ns a cell", "spread", "dY"))
  physics = gasPhysics(mech)
  flows = Dict(label => flowPeak(mech, X, T0, exec, dev; stepping = false) for (label, exec, dev) in execs())
  threads = Oblique.ThreadedExec()
  refFlow = flowPeak(mech, X, T0, threads, false; stepping = false)
  tight = Oblique.Rodas5P(rtol = 1e-9, atol = 1e-14)
  for n in SIZES
    box = Oblique.CartesianGrid([n, n], [0.0, 0.0], [0.01, 0.01])
    ref, U0 = boxOf(mech, X, T0, n, threads, false;
                    arena = arenaOf(refFlow, n, Oblique.reactionScratch(tight, physics) * Oblique.nChunks(threads, box.nCells)))
    Oblique.reactCells!(tight, physics, ref.U, ref.V, dt, zeros(ref.grid.nCells), ref.grid, ref.data.ws, ref.exec)
    Uref = Array(ref.U)
    ref = nothing
    GC.gc(true)
    for (label, exec, dev) in execs(), (mname, method) in METHODS,
        (form, cells, ordered) in (dev ? FORMS : (("built", 0, false),))
      label == "serial" && n > 64 && continue
      per = Oblique.reactionScratch(method, physics)
      _, most = chunksOf(cells, ordered, exec, box, Oblique.nComposition(physics), per, typemax(Int))
      k = arenaOf(flows[label], n, per * most)
      fits(dev, k) || continue
      f! = formOf(cells, ordered)
      integ, _ = boxOf(mech, X, T0, n, exec, dev; arena = k)
      g = integ.grid
      loop, nch = chunksOf(cells, ordered, exec, g, Oblique.nComposition(physics), per,
                           Oblique.unusedLength(integ.data.ws))
      substep = dev ? devZeros(g.nCells) : zeros(g.nCells)
      f!(method, integ.problem.physics, integ.U, integ.V, dt, substep, g, integ.data.ws, integ.exec)
      sync()
      warm = copy(substep)
      best = Inf
      for rep = 1:(n >= 1024 ? 1 : 2)
        copyto!(integ.U, U0)
        copyto!(substep, warm)
        sync()
        t = @elapsed begin
          f!(method, integ.problem.physics, integ.U, integ.V, dt, substep, g, integ.data.ws, integ.exec)
          sync()
        end
        best = min(best, t)
      end
      h = Array(substep)[Oblique.ownedCells(g)]
      say(@sprintf("  %-9d %-11s %-10s %-8s %6.1f %10.2f %10.0f %8.1f %9.1e", length(h), label, mname, form,
                   loop / nch, 1e3 * best, 1e9 * best / length(h), maximum(h) / minimum(h[h .> 0]),
                   massFractionGap(integ, Uref)))
      integ = substep = warm = nothing
      GC.gc(true)
    end
  end
end

function step(name, mech, X, T0)
  say("\n$name: STEP (kinetics and mixture-averaged transport, Strang's splitting around SSPRK3)")
  say(@sprintf("  %-9s %-11s %-10s %10s", "cells", "backend", "method", "ms a step"))
  tables = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(tables), conduction = Oblique.MixtureConductivity(tables))
  transport = Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(tables))
  physics = gasPhysics(mech; transport = transport)
  flows = Dict(label => flowPeak(mech, X, T0, exec, dev; transport = transport) for (label, exec, dev) in execs())
  for n in SIZES, (label, exec, dev) in execs(), (mname, method) in METHODS
    n > 256 && !dev && continue
    label == "serial" && n > 64 && continue
    per = Oblique.reactionScratch(method, physics)
    _, most = chunksOf(0, true, exec, Oblique.CartesianGrid([n, n], [0.0, 0.0], [0.01, 0.01]),
                       Oblique.nComposition(physics), per, typemax(Int))
    k = arenaOf(flows[label], n, per * most)
    fits(dev, k) || continue
    scheme = Oblique.Strang(Oblique.SSPRK3(); integrator = method)
    integ, _ = boxOf(mech, X, T0, n, exec, dev; transport = transport, scheme = scheme, arena = k)
    Oblique.step!(integ)
    sync()
    best = Inf
    for _ = 1:3
      t = @elapsed (Oblique.step!(integ); sync())
      best = min(best, t)
    end
    say(@sprintf("  %-9d %-11s %-10s %10.2f", length(Oblique.ownedCells(integ.grid)), label, mname, 1e3 * best))
    integ = nothing
    GC.gc(true)
  end
end

for (name, mech, X, T0, dt) in MECHS
  react(name, mech, X, T0, dt)
  step(name, mech, X, T0)
end
