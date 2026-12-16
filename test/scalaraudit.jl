#
# Where does the solver touch a solution array ONE ELEMENT AT A TIME, and from
# where?
#
#     julia test/scalaraudit.jl
#
# An instrument with a verdict. It prints a table, and it also carries the HOST-SCALAR
# count each phase is expected to have, so that a phase which has GROWN fails the run
# and "re-run it and compare by eye" is not the discipline any more. It exists for the
# device backend, because the characteristic failure of a GPU port is host code
# indexing a device array element by element -- under CUDA.jl that is the
# '@allowscalar' error, and it is catchable here, with no device, by running the
# solver with its solution arrays allocated as something that is NOT an 'Array' and
# that records every element access with a backtrace.
#
# Three labels, and the whole value of the audit is in telling them apart:
#
#   kernel-loop   the access happened inside 'forEachCell', 'forEachChunk' or
#                 'reduceChunks'. Those three are the entire device
#                 surface, so on a device this is a kernel and the access is
#                 legitimate. Nothing to do.
#   whole-array   a 'fill!', a 'copyto!' or a '.=' that fell back to a scalar
#                 loop because the stand-in implements no kernel for it. A
#                 device array does implement one, so this is a false positive
#                 of the stand-in -- but it is listed, because the same line
#                 tells you which routines depend on broadcast reaching the
#                 device.
#   HOST-SCALAR   a per-element access from the host, outside all three loop
#                 forms. This is the finding list: each one is either a loop
#                 that has to become a kernel, or a host-side routine that will
#                 need a staging copy of the array it walks.
#
# Beside the accesses it counts the copies between the host and the solution's
# storage, and those that move a whole column of the state or more: a phase
# that declares how many it expects ('wholeCopies') fails when it makes more,
# since on a device each is a transfer of the domain.
#
# It records rather than throws, so one run finds every site instead of the
# first, and it deduplicates on the raw backtrace so a run's every distinct
# CALL PATH is reported once, with the number of accesses that took it.
#
# Re-run it after a change to the device path. A count that FELL is progress,
# and is reported rather than failed -- lower the expectation here when it does.
# A count that grew is a regression and exits non-zero.
#
# What this cannot see is whether the bodies it calls legitimate could be
# COMPILED for a device. That is 'CheckedExec' and the two admissibility
# testsets in 'runtests.jl', which ask the complementary question: this one
# asks where a solution ARRAY is touched from the host, that one asks whether
# the bodies touching it capture, dispatch and allocate as a kernel must.
#

using Oblique, Printf

# ---------------------------------------------------------------------------
# The stand-in.
# ---------------------------------------------------------------------------
mutable struct ScalarLog
  n      :: Int
  on     :: Bool
  seen   :: Dict{UInt,Int}        # call path -> how many accesses took it
  traces :: Vector{Any}
  keys   :: Vector{UInt}
  column :: Int                   # a column of the state, the run's cells
  copies :: Int                   # copies between the host and the storage
  whole  :: Int                   # ...of a column of the state or more
end
ScalarLog() = ScalarLog(0, true, Dict{UInt,Int}(), Any[], UInt[], 0, 0, 0)
reset!(lg::ScalarLog) = (lg.n = 0; lg.on = true; empty!(lg.seen);
                         empty!(lg.traces); empty!(lg.keys); lg.copies = 0; lg.whole = 0; lg)

function moved!(lg::ScalarLog, n)
  lg.on || return
  lg.copies += 1
  lg.column > 0 && n >= lg.column && (lg.whole += 1)
  return
end

# An 'AbstractArray' that is not an 'Array'. It pretends to be no device: the
# only property the audit turns on is that element access can be observed.
struct Guarded{T,N} <: AbstractArray{T,N}
  data :: Array{T,N}
  log  :: ScalarLog
end
Guarded(a::Array{T,N}, log) where {T,N} = Guarded{T,N}(a, log)

@inline function note(a::Guarded)
  lg = a.log
  lg.n += 1
  lg.on || return
  bt = backtrace()
  h  = hash(bt)
  if haskey(lg.seen, h)
    lg.seen[h] += 1
  else
    lg.seen[h] = 1
    push!(lg.traces, bt)
    push!(lg.keys, h)
  end
  return
end

Base.size(a::Guarded) = size(a.data)
Base.IndexStyle(::Type{<:Guarded}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(a::Guarded, i::Int)
  note(a); return a.data[i]
end
Base.@propagate_inbounds function Base.setindex!(a::Guarded, v, i::Int)
  note(a); a.data[i] = v; return a
end
Base.similar(a::Guarded, ::Type{S}, dims::Dims{M}) where {S,M} =
  Guarded(Array{S,M}(undef, dims), a.log)
Base.similar(a::Guarded{T}, dims::Dims{M}) where {T,M} =
  Guarded(Array{T,M}(undef, dims), a.log)

# Whole-array operations a device implements by kernel: delegate, do not record.
# What still reaches 'note' through a broadcast is a fallback over a VIEW of one
# of these, which is the 'whole-array' label below.
Base.fill!(a::Guarded, v) = (fill!(a.data, v); a)
Base.copyto!(d::Guarded, s::Guarded) = (copyto!(d.data, s.data); d)
Base.copyto!(d::Guarded, s::Array)   = (moved!(d.log, length(s)); copyto!(d.data, s); d)
Base.copyto!(d::Array, s::Guarded)   = (moved!(s.log, length(s)); copyto!(d, s.data); d)

# ---------------------------------------------------------------------------
# Reading a backtrace: which routine, and which of the three labels.
# ---------------------------------------------------------------------------
const HERE   = replace(abspath(joinpath(@__DIR__, "..")), '\\' => "/")
const MINE   = ("note", "getindex", "setindex!")
const LOOPS  = ("forEachCell", "forEachChunk", "reduceChunks")
const KERNEL = ("Broadcast", "copyto!", "fill!", "materialize", "LinearAlgebra",
                "mapreduce", "_mapreduce", "collect")

# The innermost frame that is THIS project's rather than Base's, so that a
# generic fallback is attributed to the routine that called it. Matched on the
# raw path: 'abspath' of a Base file such as "abstractarray.jl" would land
# under the working directory, which is usually this project.
issite(fr) = occursin(HERE, replace(string(fr.file), '\\' => "/"))

function classify(bt)
  site, inloop, kerny = nothing, false, false
  for fr in Base.StackTraces.stacktrace(bt)
    nm = string(fr.func)
    nm in MINE && continue
    site === nothing && issite(fr) && (site = fr)
    any(l -> occursin(l, nm), LOOPS) && (inloop = true)
    site === nothing && any(k -> occursin(k, nm), KERNEL) && (kerny = true)
  end
  return (site = site, inloop = inloop, kerny = kerny)
end

function report(name, lg)
  seen   = Dict{String,Any}()
  bucket = Dict("kernel-loop" => 0, "whole-array" => 0, "HOST-SCALAR" => 0)
  for (bt, h) in zip(lg.traces, lg.keys)
    c = classify(bt)
    c.site === nothing && continue
    hits = lg.seen[h]
    tag  = c.inloop ? "kernel-loop" : c.kerny ? "whole-array" : "HOST-SCALAR"
    bucket[tag] += hits
    # Keyed on the LABEL as well: a routine that both broadcasts and walks its
    # array by hand is two rows, or the benign half hides the other.
    key = string(tag, "  ", rpad(string(c.site.func), 26), basename(string(c.site.file)))
    e   = get!(seen, key, (n = Ref(0), lines = Set{Int}()))
    e.n[] += hits
    push!(e.lines, c.site.line)
  end
  @printf("\n=== %s\n", name)
  @printf("    %d accesses over %d call paths: %d in a loop form, %d whole-array, %d HOST\n",
          lg.n, length(lg.traces), bucket["kernel-loop"], bucket["whole-array"],
          bucket["HOST-SCALAR"])
  @printf("    %d copies between the host and the storage, %d of a column of the state or more\n",
          lg.copies, lg.whole)
  for k in sort(collect(keys(seen)))
    e = seen[k]
    @printf("  %8d  %s  %s\n", e.n[], k, string(sort(collect(e.lines))))
  end
  return bucket["HOST-SCALAR"]
end

# What each phase is expected to touch from the host, and why it is not zero
# where it is not, and the whole copies the phases that declare them expect.
# Only growth fails.
const VERDICT = Tuple{String,Int,Int,String}[]
const COPIES  = Tuple{String,Int,Int}[]

function phase(f, name, expected, note = ""; wholeCopies = nothing)
  lg = ScalarLog()
  f(lg)
  lg.on = false
  host = report(name, lg)
  push!(VERDICT, (name, expected, host, note))
  wholeCopies === nothing || push!(COPIES, (name, wholeCopies, lg.whole))
  return
end

# ---------------------------------------------------------------------------
# Small cases, because what is counted is call paths and not cells.
# ---------------------------------------------------------------------------
eulerProblem(; reconstruction = Oblique.BarthJespersen()) =
  Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
              Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = reconstruction,
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

diffusionProblem() =
  Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
              Oblique.DiffusionFV())

wallsOn!(g) = for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end

# A run whose arena, and so whose state, is a recording array.
function guardedRun(problem, scheme, g, lg; control = Oblique.StepControl(cfl = 0.3),
                    per = 120, callbacks = ())
  lg.column = g.nCells
  ws = Oblique.Workspace(Guarded(zeros(Float64, per * max(g.nCells, g.nFaces, 8)), lg))
  return Oblique.init(problem, scheme, g; ws = ws, control = control, callbacks = callbacks)
end

# A driver's own initial condition is host code writing the solution array cell
# by cell, which is why it is in the audit rather than assumed away.
function blastOn!(integ; centre = (0.5, 0.5), radius = 0.2)
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = (x[1]-centre[1])^2 + (x[2]-centre[2])^2 < radius^2
    rho = hot ? 1.0   : 0.125
    P   = hot ? 1.0e6 : 1.0e5
    integ.U[c, L.irho]   = rho
    for k in L.irhou; integ.U[c, k] = 0.0; end
    integ.U[c, L.irhoEt] = rho * th.Cv * P / (rho * th.R)
  end
  return integ
end

# The periodic phase's field, written cell by cell like any driver's own.
function waveOn!(integ; u0 = 90.0, v0 = -40.0, P0 = 1.0e5, rho0 = 1.2)
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    rho = rho0 * (1 + 0.2 * sin(2pi * x[1]) * sin(2pi * x[2]))
    integ.U[c, L.irho]     = rho
    integ.U[c, L.irhou[1]] = rho * u0
    integ.U[c, L.irhou[2]] = rho * v0
    integ.U[c, L.irhoEt]   = rho * (th.Cv * P0 / (rho * th.R) + 0.5 * (u0^2 + v0^2))
  end
  return integ
end

# Li et al.'s mechanism and a field of hydrogen against air, for the
# chemistry's phases below.
const LI_MECH = Oblique.readCantera(joinpath(@__DIR__, "data", "mechanisms", "li2003", "li2003.yaml"))
const LI_FUEL = Oblique.composition(LI_MECH; X = ["H2" => 1.0, "N2" => 1.0])
const LI_AIR  = Oblique.composition(LI_MECH; X = ["O2" => 0.21, "N2" => 0.79])
function mixing(x)
  s = (1 + sin(5.0 * x[1]) * sin(4.0 * x[2])) / 2
  return (600.0 + 900.0 * s, [30.0 * sin(6.0 * x[2]), -20.0 * cos(5.0 * x[1])], 1.0e5, s .* LI_FUEL .+ (1 - s) .* LI_AIR)
end
mixtureSpace(; transport = false) =
  Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                   faceGradient = transport ? Oblique.Corrected() : Oblique.Uncorrected())

mktempdir() do DIR

phase("setup: a driver's initial condition", 672, "a driver's own loop, and host by design") do lg
  g  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  blastOn!(guardedRun(eulerProblem(), Oblique.MUSCLHancock(), g, lg))
end

phase("sync!: primitives, halo, boundary conditions", 0) do lg
  g  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  integ = blastOn!(guardedRun(eulerProblem(), Oblique.MUSCLHancock(), g, lg))
  reset!(lg)                                  # past the initial condition
  Oblique.sync!(integ)
end

phase("solve!, CartesianGrid, MUSCLHancock/Roe", 0) do lg
  g  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  integ = blastOn!(guardedRun(eulerProblem(), Oblique.MUSCLHancock(), g, lg))
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.solve!(integ, 1.0e-5)
end

# A periodic ghost reads another cell's state, and a periodic ghost's SLOPE
# reads another cell's slope -- two loops no other phase reaches. A smooth wave
# rather than a blast, because a wrapped box does not fill its corner ghosts.
phase("solve!, CartesianGrid, periodic", 0) do lg
  g  = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  integ = waveOn!(guardedRun(eulerProblem(; reconstruction = Oblique.Minmod()), Oblique.MUSCLHancock(), g, lg))
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.solve!(integ, 2.0e-4)
end

phase("solve!, OctreeGrid, with a regrid", 0, "the regrid reads a host COPY") do lg
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                      refine = (p, l) -> p[1] < 0.5)
  wallsOn!(g)
  problem = eulerProblem()
  iP = Oblique.layout(problem.physics).iP
  ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, iP)),
                      interval = 1, refineAbove = 0.2, coarsenBelow = 0.05, maxLevel = 4)
  integ = blastOn!(guardedRun(problem, Oblique.MUSCLHancock(), g, lg;
                              callbacks = (Oblique.Regrid(ad),)))
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.solve!(integ, 1.0e-5)
end

phase("solve!, cut cells and state redistribution", 0) do lg
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  wallsOn!(g)
  integ = blastOn!(guardedRun(eulerProblem(), Oblique.MUSCLHancock(), g, lg);
                   centre = (0.15, 0.15), radius = 0.1)
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.solve!(integ, 1.0e-6)
end

phase("solve!, UnstructGrid, MUSCLHancock/Roe", 0) do lg
  vc = zeros(9, 7, 2)
  for i = 1:9, j = 1:7
    vc[i,j,1] = (i-1)/8
    vc[i,j,2] = (j-1)/6
  end
  g = Oblique.UnstructGrid(vc)
  wallsOn!(g)
  integ = blastOn!(guardedRun(eulerProblem(), Oblique.MUSCLHancock(), g, lg))
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.solve!(integ, 1.0e-5)
end

phase("solve!, explicit diffusion", 0) do lg
  g  = Oblique.CartesianGrid([10, 8], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
  end
  integ = guardedRun(diffusionProblem(), Oblique.EulerExplicit(), g, lg;
                     control = Oblique.StepControl(fo = 0.2))
  for c = 1:g.nCells; integ.U[c,1] = 300.0; end
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.solve!(integ, 1.0e-4)
end

# The compressible flow's later strategies, a phase each: what they read and
# write between stages is arena and state, and a host index of either is a
# failure on a device. Each starts from a state written cell by cell, a
# driver's own loop, which the reset leaves out.
gas2D() = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)

# '(T, u, P, Y)' at each centroid, written through the conversion a driver uses.
function stateOn!(integ, field)
  g, physics = integ.grid, integ.physics
  for c = 1 : g.nCells
    T, u, P, Y = field(Oblique.cellCentroid(g, c))
    R = Oblique.gasConstant(physics.thermo; Y = Y)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, P / (R * T), u, T, Y;
                                   K = zeros(length(Oblique.layout(physics).iK)))
  end
  return integ
end
swirl(x) = (300.0 + 30.0 * sin(5.0 * x[1]), [70.0 * sin(6.0 * x[2]), -45.0 * cos(5.0 * x[1])], 1.0e5, Float64[])
lidWalls!(g; wall = Oblique.ResolvedWall(), temperature = nothing) = for k in keys(g.boundaryGroup)
  Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0, 0.0], model = wall) :
                               Oblique.NoSlipWall(temperature = temperature, model = wall))
end
function auditSolve!(lg, problem, scheme, g, field; tEnd = 1.0e-5, per = 300, cfl = 0.3)
  integ = stateOn!(guardedRun(problem, scheme, g, lg; per = per, control = Oblique.StepControl(cfl = cfl)), field)
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.solve!(integ, tEnd)
end

phase("solve!, WENO-Z characteristic, HLLC, positivity", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.WENOZ(projection = Oblique.Characteristic()),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                           positivity = Oblique.PositivityLimiter())
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.SSPRK3(), g, swirl)
end

phase("solve!, CWENOZ at Gauss points, UnstructGrid", 0) do lg
  vc = zeros(11, 11, 2)
  for i = 1:11, j = 1:11
    xi, eta = (i - 1) / 10, (j - 1) / 10
    vc[i, j, 1] = xi + 0.05 * sin(pi * xi) * sin(2pi * eta)
    vc[i, j, 2] = eta + 0.05 * sin(pi * eta) * sin(2pi * xi)
  end
  g = Oblique.UnstructGrid(vc)
  wallsOn!(g)
  space = Oblique.FiniteVolume(flux = Oblique.SLAU2Flux(), reconstruction = Oblique.CWENOZ(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                           faceQuadrature = Oblique.GaussPoints())
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.SSPRK3(), g, swirl)
end

phase("solve!, CENO, refined tree", 0) do lg
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5)
  wallsOn!(g)
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.CENO(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.SSPRK3(), g, swirl)
end

phase("solve!, a hybrid of KEEP and HLLC by Ducros' sensor", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.WENOZ(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                           hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux(), sensor = Oblique.Ducros()))
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.SSPRK3(), g, swirl)
end

phase("solve!, non-reflecting inlet and outlet", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [60.0, 0.0], temperature = 300.0, length = 1.0))
  Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = 1.0))
  for s in (:top, :bottom); Oblique.setBC!(g, s, Oblique.SlipWall()); end
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.MUSCLHancock(), g,
              x -> (300.0 + 20.0 * exp(-50 * sum(abs2, x .- 0.5)), [60.0, 0.0], 1.0e5, Float64[]))
end

phase("solve!, a graded box", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, Oblique.Grading([(0.5, 0.5, 3.0), (0.5, 0.5, 1 / 3)])))
  wallsOn!(g)
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.MUSCLHancock(), g, swirl)
end

# The limiters on every mesh: a 1D limiter's ratio from the upwind cell's
# gradient, each face's two states from their own cells, the cells beside the
# walls fitted again with their ghosts; and Barth and Jespersen's bound at the
# faces' centroids, widened, direction by direction.
phase("solve!, a 1D limiter from the upwind gradient, refined tree", 0) do lg
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5)
  wallsOn!(g)
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(ratio = Oblique.UpwindGradient()),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                           reconstructVars = Oblique.PrimitiveVars())
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.SSPRK3(), g, swirl)
end

phase("solve!, multidirectional at the faces' centroids, widened, UnstructGrid", 0) do lg
  vc = zeros(11, 11, 2)
  for i = 1:11, j = 1:11
    xi, eta = (i - 1) / 10, (j - 1) / 10
    vc[i, j, 1] = xi + 0.05 * sin(pi * xi) * sin(2pi * eta)
    vc[i, j, 2] = eta + 0.05 * sin(pi * eta) * sin(2pi * xi)
  end
  g = Oblique.UnstructGrid(vc)
  wallsOn!(g)
  limiter = Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids(), coefficient = 0.5))
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = limiter,
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.MUSCLHancock(), g, swirl)
end

phase("solve!, a reacting gas", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  physics = Oblique.Euler(dim = 2, nScalars = 1, thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6),
                      source = Oblique.OneStepReaction(A = 5.5e8, Ta = 5.0e3))
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  hot(x) = sum(abs2, x .- 0.5) < 0.04
  auditSolve!(lg, Oblique.Problem(physics, space), Oblique.MUSCLHancock(), g,
              x -> hot(x) ? (1800.0, [0.0, 0.0], 1.0e5, [0.3]) : (300.0, [0.0, 0.0], 1.0e5, [0.0]))
end

# A mechanism's gas: frozen, its kinetics in the stages and split from them,
# and its transport mixture-averaged and at constant Lewis numbers, each with
# the light species' Soret effect. Hydrogen against air, hot where the
# hydrogen is.
phase("solve!, a frozen mixture", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(LI_MECH)), mixtureSpace()),
              Oblique.SSPRK3(), g, mixing)
end

phase("solve!, a mixture's kinetics in the stages", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(LI_MECH), source = Oblique.Kinetics(LI_MECH))
  auditSolve!(lg, Oblique.Problem(physics, mixtureSpace()), Oblique.SSPRK3(), g, mixing; tEnd = 1.0e-7)
end

phase("solve!, Strang's split step, Rodas5P", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(LI_MECH), source = Oblique.Kinetics(LI_MECH))
  auditSolve!(lg, Oblique.Problem(physics, mixtureSpace()), Oblique.Strang(Oblique.SSPRK3()), g, mixing)
end

# On a smaller box, its cells taking many more substeps than Rodas5P's.
phase("solve!, Strang's split step, alpha-QSS", 0) do lg
  g = Oblique.CartesianGrid([6, 5], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(LI_MECH), source = Oblique.Kinetics(LI_MECH))
  auditSolve!(lg, Oblique.Problem(physics, mixtureSpace()), Oblique.Strang(Oblique.SSPRK3(); integrator = Oblique.AlphaQSS()), g, mixing;
              tEnd = 1.0e-7)
end

for (nm, species) in (("mixture-averaged", fluid -> Oblique.MixtureAveraged(Oblique.TransportFits(LI_MECH);
                                                                       soret = Oblique.ThermalDiffusionRatios(LI_MECH))),
                      ("constant Lewis numbers", fluid -> Oblique.ConstantLewis(fluid, 0.3 .+ 0.1 .* (1:length(LI_MECH.species));
                                                                             soret = Oblique.ThermalDiffusionRatios(LI_MECH))))
  phase("solve!, a mixture's transport, " * nm * ", Soret", 0) do lg
    g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
    lidWalls!(g)
    fits  = Oblique.TransportFits(LI_MECH)
    fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
    physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(LI_MECH),
                               transport = Oblique.CompositeTransport(fluid, species(fluid)))
    auditSolve!(lg, Oblique.Problem(physics, mixtureSpace(transport = true)), Oblique.SSPRK3(), g, mixing)
  end
end

# A run's setup, which puts the mechanism's tables in the run's storage: what
# it checks of them it checks on the host's copies, since a device's cannot be
# read from the host.
phase("init: a mixture's kinetics and transport, Soret, Strang", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  lidWalls!(g)
  fits  = Oblique.TransportFits(LI_MECH)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
  species = Oblique.MixtureAveraged(fits; soret = Oblique.ThermalDiffusionRatios(LI_MECH))
  physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(LI_MECH), source = Oblique.Kinetics(LI_MECH),
                             transport = Oblique.CompositeTransport(fluid, species))
  guardedRun(Oblique.Problem(physics, mixtureSpace(transport = true)), Oblique.Strang(Oblique.SSPRK3()), g, lg; per = 300)
end

# The viscous terms with each kind of subgrid model: the dynamic one's test
# filter and its coefficient kept in the step's cache, the k-equation's scalar
# with its source and floor, and the Lagrangian average's two.
for (nm, sgs) in (("the dynamic model", Oblique.DynamicSmagorinsky()), ("the k-equation", Oblique.KEquation()),
                  ("the Lagrangian average", Oblique.DynamicSmagorinsky(average = Oblique.LagrangianAverage())))
  phase("solve!, Navier-Stokes, " * nm, 0) do lg
    g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
    lidWalls!(g)
    fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7, subgrid = sgs)
    space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), faceGradient = Oblique.Corrected())
    auditSolve!(lg, Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = gas2D(), transport = fluid), space),
                Oblique.SSPRK3(), g, swirl)
  end
end

# A wall model: each modelled wall face's shear and heat flux from the law of
# the wall, with no subgrid model.
phase("solve!, Navier-Stokes, modelled walls", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  lidWalls!(g; wall = Oblique.WallFunction(), temperature = 300.0)
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7)
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), faceGradient = Oblique.Corrected())
  auditSolve!(lg, Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = gas2D(), transport = fluid), space),
              Oblique.SSPRK3(), g, swirl)
end

# An equilibrium wall: each modelled wall face's layer solved on its points.
phase("solve!, Navier-Stokes, equilibrium walls", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  lidWalls!(g; wall = Oblique.EquilibriumWall(), temperature = 300.0)
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7)
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), faceGradient = Oblique.Corrected())
  auditSolve!(lg, Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = gas2D(), transport = fluid), space),
              Oblique.SSPRK3(), g, swirl)
end

# A compressible recycled inflow: the plane's rows packed in the run's storage
# and copied to the host between steps, the inflow faces' values copied back
# and read by the ghost fill, neither a whole column of the state.
phase("solve!, Navier-Stokes, a recycled inflow", 0; wholeCopies = 0) do lg
  g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [0.06, 0.02]; grading = (1.0, 4.0))
  Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [50.0, 0.0]))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
  for s in (:right, :top); Oblique.setBC!(g, s, Oblique.SlipWall()); end
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.71)
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), faceGradient = Oblique.Corrected())
  problem = Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1005.0, gamma = 1.4),
                                         transport = fluid), space)
  rec   = Oblique.Recycling(station = 0.04, thickness = 0.008, average = 1.0e-4)
  integ = guardedRun(problem, Oblique.SSPRK3(), g, lg; per = 300, callbacks = (rec,))
  stateOn!(integ, x -> (300.0 + 10.0 * exp(-x[2] / 0.005), [50.0 * tanh(264.67 * x[2]) + 0.5 * sin(300.0 * x[1]), 0.0],
                        1.0e5, Float64[]))
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.solve!(integ, 2.0e-6)
end

# The finite-difference space at order 6: the split sum, its transport terms
# with a subgrid model, and its shock capturing beside the positivity limiter.
phase("solve!, PointValueFD, order 6, viscous, WALE", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  lidWalls!(g)
  fluid = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72, subgrid = Oblique.WALE())
  auditSolve!(lg, Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = gas2D(), transport = fluid),
                              Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())), Oblique.SSPRK3(), g, swirl;
              cfl = 1.0)
end

phase("solve!, PointValueFD, order 6, shock capturing", 0) do lg
  g = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  space = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), positivity = Oblique.PositivityLimiter(),
                           shocks = Oblique.ShockCapturing(weno = Oblique.TENO(), flux = Oblique.HLLCFlux(),
                                                       sensor = (Oblique.Ducros(), Oblique.TENOSensor())))
  hot(x) = sum(abs2, x .- 0.5) < 0.04
  auditSolve!(lg, Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas2D()), space), Oblique.SSPRK3(), g,
              x -> (300.0, [0.0, 0.0], hot(x) ? 1.0e6 : 1.0e5, Float64[]); tEnd = 1.0e-6)
end

# One phase each. They agree now, and they are kept apart because their GATES do
# not: 'Jacobi' has no reduction and reproduces a serial run exactly, where
# 'BiCGStab' is steered by a sum over rows and is held to a tolerance.
for (nm, solver, want, note) in
    (("implicit diffusion, Jacobi",   Oblique.Jacobi(nSweeps = 30), 0,
      "the solver's own loops are loop forms"),
     ("implicit diffusion, BiCGStab", Oblique.BiCGStab(),             0,
      "its loops and reductions are loop forms"),
     ("implicit diffusion, multigrid", Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(coarsest = 20)), 0,
      "the hierarchy re-weighted from the diffusion operator's terms"))
phase(nm, want, note) do lg
  let
    g  = Oblique.CartesianGrid([10, 8], [0.0, 0.0], [1.0, 1.0])
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
    end
    integ = guardedRun(diffusionProblem(), Oblique.ImplicitEuler(solver), g, lg;
                       control = Oblique.StepControl(fo = 5.0), per = 200)
    # NOT the boundary value everywhere: a uniform field at 'T' is already the
    # answer, so a solver with a convergence test exits before its loop body
    # runs and the audit sees none of it.
    for c = 1:g.nCells
      p = Oblique.cellCentroid(g, c)
      integ.U[c,1] = 300.0 + 100.0 * exp(-40 * ((p[1]-0.5)^2 + (p[2]-0.5)^2))
    end
    Oblique.sync!(integ)
    reset!(lg)
    Oblique.solve!(integ, 1.0e-3)
  end
end
end

# Incompressible flow under PISO: the two operators, both solvers, the
# corrections, a regrid's projection and a slip body's coupling constants. The
# lid-driven cavity from rest, and a stream past a slip cylinder on cut cells.
# Three steps, which take every call path: the second is BDF2's first with two
# levels, and a regrid every second step falls among them. The solves are
# short, since a recorded access costs a backtrace.
incompressibleProblem(fg = Oblique.Uncorrected()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     faceGradient = fg,
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
pisoJacobi(td = Oblique.BackwardEuler()) =
  Oblique.PISO(timeDerivative = td, momentumSolver = Oblique.Jacobi(nSweeps = 3),
           pressureSolver = Oblique.Jacobi(nSweeps = 5))
threeSteps!(integ) = (for _ = 1:3; Oblique.step!(integ); end; Oblique.sync!(integ))
lidOn!(g; wall = Oblique.ResolvedWall()) = for k in keys(g.boundaryGroup)
  Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0], model = wall) :
                               Oblique.NoSlipWall(model = wall))
end

function pisoCavity(g, lg, scheme; fg = Oblique.Uncorrected(), callbacks = ())
  lidOn!(g)
  integ = guardedRun(incompressibleProblem(fg), scheme, g, lg; per = 200, callbacks = callbacks,
                     control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

phase("three steps, PISO, CartesianGrid, Jacobi", 0) do lg
  pisoCavity(Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0]), lg, pisoJacobi())
end

# A running average: its sums in the run's storage, advanced by a loop over the
# owned cells after each step, and nothing copied to the host.
phase("three steps, PISO, a running average", 0; wholeCopies = 0) do lg
  pisoCavity(Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0]), lg, pisoJacobi();
             callbacks = (Oblique.RunningAverage([1, 2]; products = [(1, 1), (1, 2)]),))
end

phase("three steps, PISO, a running average of fields", 0; wholeCopies = 0) do lg
  pisoCavity(Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0]), lg, pisoJacobi();
             callbacks = (Oblique.RunningAverage(
                            [Oblique.VelocityField(), Oblique.PressureField()];
                            products = [(Oblique.VelocityField(), Oblique.VelocityField())]),))
end

phase("three steps, PISO, BiCGStab, BDF2", 0) do lg
  krylov = Oblique.PISO(timeDerivative = Oblique.BDF2(),
                    momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-4,
                                                  norm = Oblique.ScaledMaxNorm()),
                    pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-4))
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  pisoCavity(tree, lg, krylov; fg = Oblique.Corrected())
end

phase("three steps, PISO, with a regrid", 0, "the projection after it is the first step's") do lg
  ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, 1); epsilon = 0.01),
                      minLevel = 3, maxLevel = 5, refineAbove = 0.2, coarsenBelow = 0.05,
                      interval = 2)
  pisoCavity(Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5), lg,
             pisoJacobi(Oblique.BDF2()); fg = Oblique.Corrected(), callbacks = (Oblique.Regrid(ad),))
end

phase("three steps, PISO, a dye, BDF2", 0) do lg
  dye = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                   passiveScalars = 1, diffusivity = 0.01),
                    incompressibleProblem(Oblique.Corrected()).space)
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                     refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  lidOn!(g)
  integ = guardedRun(dye, pisoJacobi(Oblique.BDF2()), g, lg; per = 200,
                     control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
  end
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

# Linear upwind under the limiters on every mesh, the momentum's and a dye's: a
# 1D limiter's face values from the upwind cell's gradient, the cells beside the
# walls fitted again with their ghosts, on a refined tree; and a gradient
# bounded direction by direction at the faces' centroids, a dye entering a
# channel of skewed cells.
function limitedDye(convection)
  return Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                    passiveScalars = 1, diffusivity = 0.01),
                     Oblique.PressureVelocityFV(convection = convection, scalarConvection = convection,
                                            faceGradient = Oblique.Corrected(),
                                            gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
end

phase("three steps, PISO, a 1D limiter from the upwind gradient, BDF2", 0) do lg
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                     refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  lidOn!(g)
  integ = guardedRun(limitedDye(Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient()))),
                     pisoJacobi(Oblique.BDF2()), g, lg; per = 200, control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
  end
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

phase("three steps, PISO, multidirectional at the faces' centroids, an inflow", 0) do lg
  vc = zeros(11, 11, 2)
  for i = 1:11, j = 1:11
    xi, eta = (i - 1) / 10, (j - 1) / 10
    vc[i, j, 1] = xi + 0.05 * sin(pi * xi) * sin(2pi * eta)
    vc[i, j, 2] = eta + 0.05 * sin(pi * eta) * sin(2pi * xi)
  end
  g = Oblique.UnstructGrid(vc)
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = x -> (4 * x[2] * (1 - x[2]), 0.0), Z = [1.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall()); end
  bounded = Oblique.LinearUpwind(Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())))
  integ = guardedRun(limitedDye(bounded), pisoJacobi(Oblique.BDF2()), g, lg; per = 200,
                     control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    integ.U[c, 1] = 4 * Oblique.cellCentroid(g, c)[2] * (1 - Oblique.cellCentroid(g, c)[2])
  end
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

# A dye leaving a channel through a convective outlet with its pressure free:
# the outlet's weights, its share of the rows, the faces' values, and the
# balance, which sums a host copy of the outlet's fluxes.
phase("three steps, PISO, a free convective outlet", 0) do lg
  dye = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                   passiveScalars = 1, diffusivity = 0.01),
                    incompressibleProblem(Oblique.Corrected()).space)
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                     refine = (x, l) -> x[1] > 0.6)
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [0.0]))
  Oblique.setBC!(g, :right, Oblique.ConvectiveOutlet())
  for s in (:top, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall()); end
  integ = guardedRun(dye, pisoJacobi(Oblique.BDF2()), g, lg; per = 200,
                     control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 1] = 1.0
    integ.U[c, 4] = (x[1] - 0.7)^2 + (x[2] - 0.5)^2 < 0.04 ? 1.0 : 0.0
  end
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

phase("three steps, PISO, a heated cavity", 0) do lg
  heated = Oblique.Problem(
    Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.71, passiveScalars = 1,
                                   diffusivity = 1.0,
                                   buoyancy = Oblique.Boussinesq(beta = 1.0, Tref = 0.5,
                                                             gravity = [0.0, -7100.0])),
    Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                           faceGradient = Oblique.Corrected(),
                           velocityCorrection = Oblique.FaceReconstruction(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                     refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  Oblique.setBC!(g, :left, Oblique.NoSlipWall(temperature = 1.0))
  Oblique.setBC!(g, :right, Oblique.NoSlipWall(temperature = 0.0))
  for s in (:top, :bottom)
    Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  integ = guardedRun(heated, pisoJacobi(Oblique.BDF2()), g, lg; per = 300,
                     control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-3))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    integ.U[c, 4] = 1.0 - Oblique.cellCentroid(g, c)[1]
  end
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

phase("three steps, PISO, cut cells, slip body", 0) do lg
  body = Oblique.Sphere([0.7, 1.0], 0.2)
  g = Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = 4, maxLevel = 5,
                     refine = (x, l) -> abs(Oblique.signedDistance(body, x, 0.0)) < 0.25)
  Oblique.embedBoundary!(g, body; names = :body, redistribute = false)
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom, :body); Oblique.setBC!(g, s, Oblique.SlipWall()); end
  integ = guardedRun(incompressibleProblem(Oblique.Corrected()), pisoJacobi(), g, lg; per = 200,
                     control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  view(integ.U, :, 1) .= 1.0
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

# The turbulent channel's configuration: a box periodic along the stream
# through its halo, graded to its walls, a uniform force, central convection,
# the symmetry-preserving coupling, the faces' Courant measure and WALE's
# model; and a subgrid model's own scalars, the k-equation's energy and the
# Lagrangian average's two, solved after the corrections.
phase("three steps, PISO, the channel's configuration", 0) do lg
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / 180,
                                                       subgrid = Oblique.WALE(), force = Oblique.UniformForce((1.0, 0.0))),
                        Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                               velocityCorrection = Oblique.SymmetryPreserving(),
                                               gradient = Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                                               courant = Oblique.FaceCourant()))
  scheme = pisoJacobi(Oblique.BDF2())
  wall(s) = (1 + tanh(1.8 * (2s - 1)) / tanh(1.8)) / 2
  g = Oblique.partitionedGrid(Oblique.CartesianDecomposition([12, 10], [0.0, -1.0], [2pi, 1.0]; nRanks = 1,
                                                     periodic = (true, false), grading = (1, wall),
                                                     haloDepth = Oblique.haloDepth(problem, scheme)), 0)
  for s in (:bottom, :top); Oblique.setBC!(g, s, Oblique.NoSlipWall()); end
  integ = guardedRun(problem, scheme, g, lg; per = 300, control = Oblique.StepControl(cfl = 0.5))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 1] = 15.0 * (1 - x[2]^2) + 2.0 * sin(2 * x[1]) * (1 - x[2]^2)
    integ.U[c, 2] = 0.5 * sin(x[1]) * (1 - x[2]^2)^2
  end
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

# A recycled inflow under PISO: the plane's rows packed in the run's storage
# and copied to the host between steps, and the inflow faces' values copied
# back, neither a whole column of the state.
phase("three steps, PISO, a recycled inflow", 0; wholeCopies = 0) do lg
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1.0e-3),
                        incompressibleProblem(Oblique.Uncorrected()).space)
  g = Oblique.CartesianGrid([16, 10], [0.0, 0.0], [6.0, 2.0]; grading = (1.0, 4.0))
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(g, :top, Oblique.SlipWall())
  integ = guardedRun(problem, pisoJacobi(Oblique.BDF2()), g, lg; per = 300, control = Oblique.StepControl(cfl = 0.5),
                     callbacks = (Oblique.Recycling(station = 4.0, thickness = 0.7, average = 1.0),))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    integ.U[c, 1] = tanh(2.6467 * Oblique.cellCentroid(g, c)[2])
  end
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

# A wall model under PISO: each modelled wall face's viscosity in the
# momentum operators, the law's, with no subgrid model.
phase("three steps, PISO, modelled walls", 0) do lg
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1.0e-3),
                        incompressibleProblem(Oblique.Corrected()).space)
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                     refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  lidOn!(g; wall = Oblique.WallFunction())
  integ = guardedRun(problem, pisoJacobi(Oblique.BDF2()), g, lg; per = 300, control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
    integ.U[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
  end
  Oblique.sync!(integ)
  reset!(lg)
  threeSteps!(integ)
end

for (nm, sgs) in (("the k-equation", Oblique.KEquation()),
                  ("the Lagrangian average", Oblique.DynamicSmagorinsky(average = Oblique.LagrangianAverage())))
  phase("three steps, PISO, " * nm, 0) do lg
    problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01, subgrid = sgs),
                          incompressibleProblem(Oblique.Corrected()).space)
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                       refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
    lidOn!(g)
    integ = guardedRun(problem, pisoJacobi(Oblique.BDF2()), g, lg; per = 300, control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
      integ.U[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
      for k in Oblique.layout(problem.physics).iK; integ.U[c, k] = 1.0e-2; end
    end
    Oblique.sync!(integ)
    reset!(lg)
    threeSteps!(integ)
  end
end

# The pressure solved by 'BiCGStab' with the multigrid, W-cycles over several
# levels: the re-weighting, the eliminated ghost rows, smoothing, restriction
# and prolongation. The coarsest level crosses to the host in one copy and back
# in one, which the audit counts as whole-array.
phase("three steps, PISO, multigrid pressure", 0, "the coarsest level is the host's, one copy each way") do lg
  amg = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 3),
                 pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(cycle = Oblique.WCycle(),
                                                                                   coarsest = 20),
                                               tol = 1e-4))
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  pisoCavity(tree, lg, amg; fg = Oblique.Corrected())
end

# Chebyshev iteration alone, its upper bound from the operator's assembly on
# the host's copy, and as the multigrid's smoother, its bound on each level a
# reduction where the backend runs.
phase("three steps, PISO, Chebyshev alone", 0, "the bound reads a host copy of the operator") do lg
  cheb = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 3),
                  pressureSolver = Oblique.Chebyshev(degree = 10, ratio = 100))
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  pisoCavity(tree, lg, cheb; fg = Oblique.Corrected())
end

phase("three steps, PISO, Chebyshev smoothing", 0) do lg
  amg = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 3),
                 pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(smoother = Oblique.Chebyshev(),
                                                                                   coarsest = 20),
                                               tol = 1e-4))
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  pisoCavity(tree, lg, amg; fg = Oblique.Corrected())
end

# Conjugate gradients on the eliminated system: the elimination, the pinned
# row, the iteration on the first level and the ghosts recovered.
phase("three steps, PISO, conjugate gradients", 0) do lg
  cg = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 3),
                pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(coarsest = 20),
                                                       tol = 1e-4))
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  pisoCavity(tree, lg, cg; fg = Oblique.Corrected())
end

# The flexible methods: GCR for the momentum, its directions arena vectors,
# and flexible CG around the K-cycle, whose coarse levels iterate.
phase("three steps, PISO, GCR and the K-cycle", 0) do lg
  flex = Oblique.PISO(momentumSolver = Oblique.GCR(preconditioner = Oblique.Jacobi(), tol = 1e-4),
                  pressureSolver = Oblique.FlexibleCG(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle(),
                                                                                       coarsest = 20),
                                                  tol = 1e-4))
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  pisoCavity(tree, lg, flex; fg = Oblique.Corrected())
end

# GMRES: its basis an arena matrix, its fused inner products one reduction,
# the guess updated by one combination; flexible GMRES around the K-cycle.
phase("three steps, PISO, GMRES both ways", 0) do lg
  gm = Oblique.PISO(momentumSolver = Oblique.GMRES(preconditioner = Oblique.Jacobi(), tol = 1e-4,
                                           orthogonalisation = Oblique.ClassicalGramSchmidt2()),
                pressureSolver = Oblique.FlexibleGMRES(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle(),
                                                                                       coarsest = 20),
                                                   tol = 1e-4))
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  pisoCavity(tree, lg, gm; fg = Oblique.Corrected())
end

# The multigrid for the momentum and a scalar: the convection-diffusion
# operator's terms re-weighted each step from the flux.
phase("three steps, PISO, multigrid momentum", 0) do lg
  amg = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(coarsest = 20), tol = 1e-4),
                 pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(coarsest = 20),
                                                        tol = 1e-4))
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  pisoCavity(tree, lg, amg; fg = Oblique.Corrected())
end

for (label, cont) in (("three steps, low-Mach PIMPLE, MassFlux", Oblique.MassFluxContinuity()),
                      ("three steps, low-Mach PIMPLE, Dilatation", Oblique.DilatationContinuity()))
  phase(label, 0) do lg
    p0   = 101325.0
    gas  = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
    phys = Oblique.LowMachNavierStokes(
             dim = 2, thermo = gas, referencePressure = p0,
             transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.71))
    sp   = Oblique.PressureVelocityFV(
             convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
             scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
             faceGradient = Oblique.Corrected())
    sc   = Oblique.PIMPLE(
             momentumSolver = Oblique.Jacobi(nSweeps = 5),
             pressureSolver = Oblique.Jacobi(nSweeps = 15),
             timeDerivative = Oblique.BDF2(),
             continuity = cont, outerCorrectors = 2, correctors = 2)
    g = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.0, 0.5])
    Oblique.setBC!(g, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
    Oblique.setBC!(g, :right,  Oblique.PressureOutlet(pressure = 0.0))
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 600.0))
    Oblique.setBC!(g, :top,    Oblique.NoSlipWall(temperature = 600.0))
    integ = Oblique.init(Oblique.Problem(phys, sp), sc, g;
                         ws = Oblique.Workspace(Guarded(zeros(Float64, 400_000), lg)),
                         control = Oblique.StepControl(cfl = 0.4, maxStep = 0.02))
    L = Oblique.layout(phys)
    U = Array(integ.U)
    for c = 1 : g.nCells
      U[c, 1] = 1.0; U[c, 2] = 0.0; U[c, L.iP] = 0.0
      U[c, L.ih] = Oblique.enthalpy(gas; T = 300.0)
    end
    copyto!(integ.U, U)
    Oblique.sync!(integ)
    reset!(lg)
    for _ = 1 : 3
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
  end
end

phase("halo exchange, 2 ranks (loopback)", 0, "pack and unpack are loop forms") do lg
  problem, scheme = eulerProblem(), Oblique.MUSCLHancock()
  dec = Oblique.CartesianDecomposition([12, 10], [0.0, 0.0], [1.0, 1.0]; nRanks = 2,
                                   procs = (2,1), haloDepth = Oblique.haloDepth(problem, scheme))
  grids, world = Oblique.loopbackGrids(dec)
  foreach(wallsOn!, grids)
  integs = [blastOn!(guardedRun(problem, scheme, g, lg)) for g in grids]
  reset!(lg)
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
  end
end

phase("outputVTK", 120, "a writer walks the array on the host") do lg
  g  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  integ = blastOn!(guardedRun(eulerProblem(), Oblique.MUSCLHancock(), g, lg))
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.outputVTK(g, 0, DIR, [(var = view(integ.V, :, Oblique.layout(integ.physics).iP), name = "P")])
end

phase("restart: write and read", 960, "the format walks the array on the host") do lg
  g  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  integ = blastOn!(guardedRun(eulerProblem(), Oblique.MUSCLHancock(), g, lg))
  Oblique.sync!(integ)
  reset!(lg)
  Oblique.writeRestart(integ, DIR)
  Oblique.readRestart!(integ, DIR, 0)
end

end   # mktempdir

# ---------------------------------------------------------------------------
# The verdict.
# ---------------------------------------------------------------------------
println()
println("=" ^ 86)
@printf("%-44s %9s %9s  %s\n", "phase", "expected", "actual", "")
grown = String[]
for (name, expected, actual, note) in VERDICT
  mark = actual > expected ? "GROWN" : actual < expected ? "fell" : "ok"
  actual > expected && push!(grown, name)
  @printf("%-44s %9d %9d  %-5s %s\n", first(name, 44), expected, actual, mark, note)
end
println("=" ^ 86)
@printf("%-44s %9s %9s  %s\n", "whole copies, host and storage", "expected", "actual", "")
for (name, expected, actual) in COPIES
  mark = actual > expected ? "GROWN" : actual < expected ? "fell" : "ok"
  actual > expected && push!(grown, name * " (whole copies)")
  @printf("%-44s %9d %9d  %s\n", first(name, 44), expected, actual, mark)
end
println("=" ^ 86)
if isempty(grown)
  println("No phase indexes a solution array from the host, or copies it whole, more than it is expected to.")
else
  println("GREW in: ", join(grown, ", "))
  exit(1)
end
