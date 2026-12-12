# An instrument, not a suite: does the DEVICE fuse a multiply and an add where
# the HOST does not?
#
# Why that is the question. Every Euler device row differs from serial by half an
# ulp to one, and both diffusion rows are exactly 0.0. A conforming device
# reproduces a host exactly for '+', '-', '*', '/' and 'sqrt', because IEEE-754
# pins those, and a walk of every kernel of both equations, transitively,
# found they compute nothing else. So no library function accounts for the
# difference, and what is left is CONTRACTION: 'a*b+c' evaluated as one fused
# operation rounds once where two operations round twice, and the gap is exactly
# the half-ulp scale the rows show.
#
# That walk is what makes this test decisive. The Julia IR asks for no 'fma' and
# no 'muladd' anywhere, so an 'fma.rn.f64' in the PTX cannot have been requested
# by the source -- it can only have been introduced below Julia, which is the
# thing being looked for. A count of zero is just as informative: it says the
# arithmetic the source expresses cannot account for the difference and the next
# place to look is outside it.
#
#   julia test/ptxprobe.jl
#
# It needs a device and CUDA.jl, and it compiles kernels rather than running a
# solve, so it is quick and wants no booked node beyond one that has a GPU.

using CUDA
using KernelAbstractions
using Printf
import InteractiveUtils

using Oblique

# The gate's own math mode, because the question is about the device a
# bit-identity run actually uses.
CUDA.math_mode!(CUDA.PEDANTIC_MATH)

const backend = CUDABackend()
say(args...) = (println(args...); flush(stdout))

devZeros(n) = (z = KernelAbstractions.allocate(backend, Float64, n);
               fill!(z, 0.0); z)

# --------------------------------------------------------------------------
# The two cases, each one step so that every kernel of its path is compiled.
# --------------------------------------------------------------------------
const TH = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)

arenaFor(n) = Oblique.Workspace(devZeros(n))

# The Euler step on each grid type: the face and cell accessors a kernel inlines
# are the grid's own, so each compiles kernels of its own.
cartesianGrid() = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
octreeGrid()    = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                 refine = (p, l) -> p[1] < 0.5)
function unstructGrid()
  vc = zeros(13, 11, 2)
  for i = 1:13, j = 1:11
    vc[i,j,1] = (i-1)/12
    vc[i,j,2] = (j-1)/10
  end
  return Oblique.UnstructGrid(vc)
end
function cutGrid()
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  return g
end

function eulerStep(makeGrid = cartesianGrid)
  g = makeGrid()
  for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = TH),
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  integ = Oblique.init(problem, Oblique.MUSCLHancock(), g;
                   ws = arenaFor(200 * max(g.nCells, g.nFaces, 8)),
                   control = Oblique.StepControl(cfl = 0.3, endPolicy = Oblique.SingleStep()),
                   exec = Oblique.GPUExec(backend))
  L = Oblique.layout(problem.physics)
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.04
    rho = hot ? 1.0 : 0.125
    U[c, L.irho]   = rho
    U[c, L.irhoEt] = rho * TH.Cv * (hot ? 1.0e6 : 1.0e5) / (rho * TH.R)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  Oblique.solve!(integ, 1.0)
  return
end

function diffusionStep(scheme)
  g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
  end
  problem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                        Oblique.DiffusionFV())
  integ = Oblique.init(problem, scheme, g; ws = arenaFor(200 * max(g.nCells, g.nFaces, 8)),
                   control = Oblique.StepControl(fo = scheme isa Oblique.ImplicitEuler ? 5.0 : 0.2),
                   exec = Oblique.GPUExec(backend))
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    p = Oblique.cellCentroid(g, c)
    U[c,1] = 300.0 + 100.0 * exp(-40 * ((p[1]-0.5)^2 + (p[2]-0.5)^2))
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  Oblique.solve!(integ, 1.0e-5)
  return
end

# The reconstructions and spaces built since, one step each: the quadratic
# fits solve a Cholesky factor on the stack in every cell, and the
# finite-difference space at order 8 reads lines of eight cells, so these are
# the kernels likeliest to hold local memory.
function spaceStep(space, makeGrid = cartesianGrid; physics = Oblique.Euler(dim = 2, thermo = TH),
                   wall = Oblique.SlipWall())
  g = makeGrid()
  for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, wall); end
  problem = Oblique.Problem(physics, space)
  integ = Oblique.init(problem, Oblique.SSPRK3(), g;
                   ws = arenaFor(300 * max(g.nCells, g.nFaces, 8)),
                   control = Oblique.StepControl(cfl = 0.3, endPolicy = Oblique.SingleStep()),
                   exec = Oblique.GPUExec(backend))
  L = Oblique.layout(problem.physics)
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.04
    rho = hot ? 1.0 : 0.125
    U[c, L.irho]   = rho
    U[c, L.irhoEt] = rho * TH.Cv * (hot ? 1.0e6 : 1.0e5) / (rho * TH.R)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  Oblique.solve!(integ, 1.0)
  return
end
fvSpace(reconstruction; flux = Oblique.HLLCFlux(), faceQuadrature = Oblique.FaceCentroid()) =
  Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, faceQuadrature = faceQuadrature,
                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))

# The state's width: passive scalars standing in for a mechanism's species, in
# 3D, where 53 of them make a state of 58 numbers that every face's and cell's
# kernel builds on its stack. 'test/scalarbench.jl' times the same rows.
const WIDTHS = (0, 9, 21, 53)
const FLUID  = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72)

function widthStep(n, space, scheme; viscous = false)
  g = Oblique.CartesianGrid([8, 8, 8], zeros(3), ones(3))
  for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, viscous ? Oblique.NoSlipWall() : Oblique.SlipWall()); end
  physics = viscous ?
    Oblique.NavierStokes(dim = 3, thermo = TH, passiveScalars = n,
                     transport = n == 0 ? FLUID :
                       Oblique.CompositeTransport(FLUID, Oblique.FickianDiffusion(diffusivity = 2.0e-5))) :
    Oblique.Euler(dim = 3, thermo = TH, passiveScalars = n)
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                   ws = arenaFor((40 + 17 * Oblique.nVars(physics)) * max(g.nCells, g.nFaces)),
                   control = Oblique.StepControl(cfl = 0.3, endPolicy = Oblique.SingleStep()),
                   exec = Oblique.GPUExec(backend))
  L = Oblique.layout(physics)
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = exp(-sum(d -> (x[d] - 0.5)^2, 1:3) / 0.02)
    rho = 1.0 + 0.5 * hot
    U[c, L.irho]   = rho
    U[c, L.irhoEt] = rho * TH.Cv * 1.0e5 * (1.0 + hot) / (rho * TH.R)
    for (k, j) in enumerate(L.irhoS)
      U[c, j] = rho * (0.5 + 0.4 * sin(2pi * (x[1] + k * x[2] / 7) + k))
    end
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  Oblique.solve!(integ, 1.0)
  return
end

const WIDTH_ROWS =
  (("HLLC + BarthJespersen, MUSCLHancock",
    n -> widthStep(n, fvSpace(Oblique.BarthJespersen()), Oblique.MUSCLHancock())),
   ("WENO-Z characteristic, SSPRK3",
    n -> widthStep(n, fvSpace(Oblique.WENOZ(projection = Oblique.Characteristic())), Oblique.SSPRK3())),
   ("PointValueFD 6 + KEEP, viscous",
    n -> widthStep(n, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()), Oblique.SSPRK3();
                   viscous = true)))

# A cell's chemistry: 'reactCells!' integrates each cell by Rodas5P,
# its stages, Jacobian and LU a slice of the arena for each work item, or by
# alpha-QSS, its states and rates alone, so what its kernel holds beyond that
# slice is its local memory.
const MECHANISMS = (("Li et al., 13 species", "li2003", ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76]),
                    ("GRI-Mech 3.0, 53 species", "gri30", ["CH4" => 1.0, "O2" => 2.0, "N2" => 7.52]))

function reactorStep(dir, X, method)
  mech = Oblique.readCantera(joinpath(@__DIR__, "data", "mechanisms", dir, dir * ".yaml"))
  gas = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 2, thermo = gas, source = Oblique.Kinetics(mech))
  g = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [0.01, 0.01])
  for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CellStates(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), g;
                   ws = arenaFor((300 + 60 * length(mech.species)) * max(g.nCells, g.nFaces)),
                   control = Oblique.StepControl(cfl = 0.3, endPolicy = Oblique.SingleStep()),
                   exec = Oblique.GPUExec(backend))
  Y = Oblique.composition(mech; X = X)
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    T = 1500.0 + 500.0 * exp(-sum(abs2, Oblique.cellCentroid(g, c) .- 0.005) / 0.002^2)
    rho = 101325.0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, U, c, rho, [0.0, 0.0], T, Y)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  substep = devZeros(g.nCells)
  Oblique.reactCells!(method, integ.problem.physics, integ.U, integ.V, 1.0e-6, substep, g,
                  integ.data.ws, integ.exec)
  return
end

# The arena's slice of a work item, in bytes: the integrator's work, the
# reactor's two rows of species and the state.
function reactorSlice(dir, method)
  mech = Oblique.readCantera(joinpath(@__DIR__, "data", "mechanisms", dir, dir * ".yaml"))
  N = length(mech.species)
  return 8 * (Oblique.stiffScratch(method, N + 1) + 2 * N + N + 1)
end
const REACTOR_METHODS = (("Rodas5P", Oblique.Rodas5P()), ("alpha-QSS", Oblique.AlphaQSS()))

# --------------------------------------------------------------------------
# The PTX of every kernel a case compiles. '@device_code_ptx' emits on COMPILE,
# so each case must be the first to compile its own kernels -- which they are,
# the loop bodies of the two equations being different closures.
# --------------------------------------------------------------------------
function ptxOf(name, f; save = true)
  say("  ... compiling ", name)              # so a hang or a raise has a place
  io = IOBuffer()
  try
    CUDA.@device_code_ptx io = io f()
  catch err
    say("  ", rpad(name, 28), "RAISED  ", first(sprint(showerror, err), 400))
    for (i, fr) in enumerate(stacktrace(catch_backtrace()))
      i > 8 && break
      say("        ", fr)
    end
    return ""
  end
  ptx = String(take!(io))
  save || return ptx
  # On disk as well as counted, so the answer survives a summary that does not
  # fit the case: 'grep -c fma.rn.f64' on the file says the same thing.
  dir = get(ENV, "OBLIQUE_PTX_DIR", pwd())
  mkpath(dir)
  path = joinpath(dir, "ptx_" * replace(lowercase(name), r"[^a-z0-9]+" => "_") * ".ptx")
  write(path, ptx)
  say("  ... wrote ", path, "  (", length(ptx), " bytes)")
  return ptx
end

count_(ptx, pat) = length(collect(eachmatch(pat, ptx)))

# The kernels that hold local memory, and how much against their argument. A
# kernel whose local memory is about its argument's size copies the whole
# argument there, once per thread; that is what a run-time index into the
# argument, or a call the compiler did not inline, costs.
function localRows(ptx)
  starts = [m.offset for m in eachmatch(r"\.visible \.entry", ptx)]
  push!(starts, length(ptx) + 1)
  rows = Tuple{String,Int,Int}[]
  for (a, b) in zip(starts, starts[2:end])
    body  = ptx[a:prevind(ptx, b)]
    depot = match(r"__local_depot\d+\[(\d+)\]", body)
    depot === nothing && continue
    param = maximum(parse.(Int, [m.captures[1] for m in
                    eachmatch(r"\.param \.align \d+ \.b8 \S+\[(\d+)\]", body)]); init = 0)
    # The loop body's closure, its name length-prefixed after an 'E' however
    # the launch's parameters before it are mangled.
    what  = match(r"E\d+(_[A-Za-z][A-Za-z0-9]*__+\d+)", body)
    push!(rows, (what === nothing ? "?" : what.captures[1], param, parse(Int, depot.captures[1])))
  end
  return rows
end

function reportLocal(name, ptx)
  isempty(ptx) && return
  rows = localRows(ptx)
  say(@sprintf("  %-28s %d of %d kernels hold local memory", name, length(rows),
               count_(ptx, r"\.visible \.entry")))
  for (what, param, depot) in rows
    say(@sprintf("      %-34s argument %5d B   local %5d B per thread", what, param, depot))
  end
  return
end

# One line a row and count: the kernels, how many hold local memory, the most
# any holds and its sum over the kernels; then the three that hold the most.
function reportWidth(name, n, ptx)
  isempty(ptx) && return
  rows = sort!(localRows(ptx), by = r -> -r[3])
  say(@sprintf("  %-36s %3d scalars  %3d kernels  %3d with local memory  largest %6d B  sum %7d B",
               name, n, count_(ptx, r"\.visible \.entry"), length(rows),
               isempty(rows) ? 0 : rows[1][3], sum(r -> r[3], rows; init = 0)))
  for (what, param, depot) in rows[1:min(3, end)]
    say(@sprintf("      %-34s argument %5d B   local %6d B per thread", what, param, depot))
  end
  return
end

# PTX spells the default rounding without the suffix for a bare multiply or add
# and WITH it for a fused one, so the two need different patterns. Getting that
# wrong reports a count with no denominator.
const FMA64 = r"\bfma\.rn\.f64\b"
const MUL64 = r"\bmul(\.rn)?\.f64\b"
const ADD64 = r"\b(add|sub)(\.rn)?\.f64\b"

function reportPTX(name, ptx)
  isempty(ptx) && return
  fma64 = count_(ptx, FMA64)
  mul64 = count_(ptx, MUL64)
  add64 = count_(ptx, ADD64)
  krn   = count_(ptx, r"\.visible \.entry")
  frac  = fma64 + mul64 == 0 ? 0.0 : 100 * fma64 / (fma64 + mul64)
  say(@sprintf("  %-28s %4d kernels   fma %5d   mul %5d   add/sub %5d   fused %4.0f%% of products",
               name, krn, fma64, mul64, add64, frac))
  return fma64
end

# WHERE the fusions are, per kernel, because that is the question the counts
# leave open: a fused multiply-add differs from a rounded one only when the
# PRODUCT would have been rounded, so a path can contract and still be exact.
function localise(name, ptx; show = 3)
  isempty(ptx) && return
  say("")
  say("  ", name, " -- the kernels that contract, and the first few sites:")
  kernel = "?"
  shown  = 0
  perK   = Dict{String,Int}()
  lines  = split(ptx, '\n')
  for (i, ln) in enumerate(lines)
    m = match(r"\.visible \.entry ([A-Za-z0-9_\$]+)", ln)
    m === nothing || (kernel = m.captures[1])
    occursin(FMA64, ln) || continue
    perK[kernel] = get(perK, kernel, 0) + 1
    shown < show || continue
    shown += 1
    say("    ", first(kernel, 70))
    for j = max(1, i-2) : min(length(lines), i+1)
      say("      ", j == i ? ">> " : "   ", strip(lines[j]))
    end
  end
  for (k, n) in sort(collect(perK), by = x -> -x[2])
    say(@sprintf("    %6d in %s", n, first(k, 76)))
  end
  return
end

# --------------------------------------------------------------------------
# And the host, because the question is a DIFFERENCE. Julia sets floating-point
# contraction off, so this is expected to find none -- and if it finds some, the
# asymmetry is the other way round and this is where it lives.
# --------------------------------------------------------------------------
hostMulAdd(a, b, c) = a * b + c
function hostAccumulate(y, w, u, n)        # the shape both residuals are written in
  s = 0.0
  for i = 1:n; s += w[i] * u[i]; end
  y[1] = s
end

function reportHost()
  say("")
  say("The host, for the same question ('fmadd'/'fmla' on aarch64, 'vfmadd' on x86):")
  for (nm, f, types) in (("a*b+c", hostMulAdd, (Float64, Float64, Float64)),
                         ("sum of w*u", hostAccumulate,
                          (Vector{Float64}, Vector{Float64}, Vector{Float64}, Int)))
    io = IOBuffer()
    InteractiveUtils.code_native(io, f, types; debuginfo = :none)
    asm  = String(take!(io))
    hits = unique([m.match for m in eachmatch(r"v?fn?m(add|sub|la|ls)[a-z0-9.]*", asm)])
    say("  ", rpad(nm, 28), isempty(hits) ? "no fused multiply-add" : join(hits, ", "))
  end
end

say("=" ^ 92)
say("ptxprobe -- does the device fuse a multiply-add that the host does not?")
say("  device    : ", CUDA.name(CUDA.device()))
say("  math mode : ", CUDA.math_mode())
say("=" ^ 92)
say("")
say("The PTX each path compiles. The Julia IR asks for no 'fma' and no 'muladd'")
say("anywhere, so every 'fma.rn.f64' below was introduced beneath Julia:")

ptxE  = ptxOf("Euler", eulerStep)
ptxEO = ptxOf("Euler, octree", () -> eulerStep(octreeGrid))
ptxEU = ptxOf("Euler, unstructured", () -> eulerStep(unstructGrid))
ptxEC = ptxOf("Euler, cut cells", () -> eulerStep(cutGrid))
ptxD1 = ptxOf("Diffusion, explicit", () -> diffusionStep(Oblique.EulerExplicit()))
ptxD2 = ptxOf("Diffusion, implicit",
              () -> diffusionStep(Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 5))))
ptxW  = ptxOf("WENO-Z, characteristic",
              () -> spaceStep(fvSpace(Oblique.WENOZ(projection = Oblique.Characteristic()))))
ptxQ  = ptxOf("CENO", () -> spaceStep(fvSpace(Oblique.CENO(); flux = Oblique.RoeFlux())))
ptxQG = ptxOf("CWENOZ, Gauss points, unstructured",
              () -> spaceStep(fvSpace(Oblique.CWENOZ(); flux = Oblique.SLAU2Flux(), faceQuadrature = Oblique.GaussPoints()),
                              unstructGrid))
ptxP8 = ptxOf("PointValueFD, order 8, viscous",
              () -> spaceStep(Oblique.PointValueFD(order = 8, flux = Oblique.KEEPFlux());
                              physics = Oblique.NavierStokes(dim = 2, thermo = TH,
                                                         transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(),
                                                                                        Pr = 0.72)),
                              wall = Oblique.NoSlipWall()))

e  = reportPTX("Euler, MUSCLHancock + Roe", ptxE)
d1 = reportPTX("Diffusion, explicit",       ptxD1)
d2 = reportPTX("Diffusion, implicit Jacobi", ptxD2)

localise("Euler", ptxE)
localise("Diffusion, explicit", ptxD1)

say("")
say("Local memory per thread, which a kernel spends copying its argument when it")
say("indexes it at a run-time index or passes a closure over it to a call:")
for (nm, ptx) in (("Euler, CartesianGrid", ptxE), ("Euler, OctreeGrid", ptxEO),
                  ("Euler, UnstructGrid", ptxEU), ("Euler, cut cells", ptxEC),
                  ("Diffusion, explicit", ptxD1), ("Diffusion, implicit", ptxD2),
                  ("WENO-Z, characteristic", ptxW), ("CENO", ptxQ),
                  ("CWENOZ, Gauss points", ptxQG), ("PointValueFD, order 8", ptxP8))
  reportLocal(nm, ptx)
end

say("")
say("The state's width in 3D: local memory per thread as passive scalars widen")
say("the state from 5 numbers to 58. A kernel whose local memory grows")
say("with the count holds states on its stack beyond the registers:")
for (nm, f) in WIDTH_ROWS, n in WIDTHS
  reportWidth(nm, n, ptxOf(string(nm, ", ", n, " scalars"), () -> f(n); save = false))
end

say("")
say("A cell's chemistry by Rodas5P and by alpha-QSS: each work item's")
say("slice of the arena, which holds the integrator's work, Rodas5P's stages,")
say("Jacobian and LU, and the local memory of the kernels a reacting step compiles")
say("beyond it:")
for (nm, dir, X) in MECHANISMS, (mname, method) in REACTOR_METHODS
  row = string(nm, ", ", mname)
  say(@sprintf("  %-36s arena %7d B per work item", row, reactorSlice(dir, method)))
  ptx = ptxOf(row, () -> reactorStep(dir, X, method); save = false)
  isempty(ptx) && continue
  rows = sort!(localRows(ptx), by = r -> -r[3])
  say(@sprintf("  %-36s %3d kernels  %3d with local memory", "", count_(ptx, r"\.visible \.entry"), length(rows)))
  for (what, param, depot) in rows[1:min(4, end)]
    say(@sprintf("      %-34s argument %5d B   local %6d B per thread", what, param, depot))
  end
end

reportHost()

say("")
say("=" ^ 92)
if e === nothing
  say("INCONCLUSIVE: no PTX was captured.")
elseif e > 0 && (d1 == 0 && d2 == 0)
  say("The device contracts in EULER and not in diffusion, which is the whole of it:")
  say("one rounding against two, on exactly the rows that differ.")
elseif e > 0
  say("The device contracts in BOTH and the host contracts in neither, so the device")
  say("is computing BETTER arithmetic than the host and therefore not the host's.")
  say("That a path contracts does not make it differ, though: a fused multiply-add")
  say("equals a rounded one exactly whenever the PRODUCT was exact. So the question")
  say("the counts leave is where each path's fusions sit, which is what the listing")
  say("above is for -- a diffusion fusion on grid geometry costs nothing, and an")
  say("Euler one on a velocity or a pressure costs half an ulp.")
else
  say("No contraction anywhere. Then nothing in the arithmetic the source expresses")
  say("accounts for the Euler rows' half an ulp, and the next place to look is")
  say("outside it -- the launch, the arena, or the order something is read in.")
end
say("=" ^ 92)
