# Helpers shared by the test files: test-only types, small builders, the
# allocation probe, '@asfunction', and a reader for the VTK files the writers
# produce. Included once by runtests.jl or a worker of shardtests.jl, after
# test/testfiles.jl and before any test file.

const SV = Oblique.SmallVec

# used by the boundary-condition tests below
struct MadeUpBC <: Oblique.BoundaryCondition end

# used by the boundary-condition tests below: a relation over THREE cells, which
# no shipped condition needs and the interface has to be able to state.
# It is a real condition rather than an arbitrary one -- a Dirichlet wall closed
# with a quadratic through the wall value and the two cells inward, where
# 'FixedValue' uses the line through the wall value and one -- so the
# test can gate it on a property, exact for a linear field, rather than on a
# number copied out of the implementation. On a CartesianGrid the second cell
# inward is the ghost reflected twice.
struct QuadraticTemperature <: Oblique.BoundaryCondition
  T :: Float64
end

Oblique.ghostRelation(bd::QuadraticTemperature, physics, grid, icell, ighost, dx) =
  Oblique.GhostRelation{2}(SV{2,Int64}((icell, 2*icell - ighost)),
                       SV{2,Float64}((-2.0, 1/3)), (8/3) * bd.T)

# used by the regrid tests below: a criterion that implements nothing
struct MadeUpCriterion <: Oblique.RefinementCriterion end

# used by the linear-solver tests below: an operator that implements none of the
# interface, to check that each missing method names itself
struct BareOperator <: Oblique.LinearOperator end

# used by the linear-solver tests below: a small dense matrix on its first rows,
# for a solver's path that only a chosen system reaches
mutable struct DenseOperator{G} <: Oblique.LinearOperator
  A          :: Matrix{Float64}
  grid       :: G
  iterations :: Int64
end
DenseOperator(A) = DenseOperator(A, Oblique.CartesianGrid([size(A, 1)], [0.0], [1.0]), 0)
function Oblique.applyOperator!(y, x, op::DenseOperator, ws)
  n = size(op.A, 1)
  y[1:n] .= op.A * x[1:n]
  return y
end
Oblique.operatorDiagonal(op::DenseOperator) = [op.A[i, i] for i in axes(op.A, 1)]
Oblique.rowsOf(op::DenseOperator) = 1:size(op.A, 1)
Oblique.operatorGrid(op::DenseOperator) = op.grid
Oblique.exchangeOperatorHalo!(op::DenseOperator, x, ws) = nothing
Oblique.recordSolve!(op::DenseOperator, iterations, residual) = (op.iterations = iterations; nothing)

# used by the flux tests below: a physics that states its flux and not its wave
# speeds, to check that a flux needing them names what is missing
struct SpeedlessPhysics end
Oblique.physicalFlux(::SpeedlessPhysics, u, v) = u

# used by the tests below that check an unimplemented interface names itself
struct NotAGeometry <: Oblique.ImplicitGeometry{2} end
struct UndeclaredScheme <: Oblique.ExplicitMarchingScheme end
struct UndeclaredKind <: Oblique.StencilKind end
struct UndeclaredGradient <: Oblique.GradientScheme end
struct UndeclaredFaceGradient <: Oblique.FaceGradientScheme end

# ---------------------------------------------------------------- helpers ---

const TEST_GAS = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)

# The exact solution of an ideal gas's Riemann problem, for the shock tubes.
include(joinpath(@__DIR__, "exactRiemann.jl"))

# The exact steady flow through a nozzle, for the ducts.
include(joinpath(@__DIR__, "exactNozzle.jl"))

# Sod's tube in the reacting gas with the reaction off, in Toro's units (R = 1),
# the burnt fraction 'Yl' left of the diaphragm and 'Yr' right of it, on
# primitive-variable reconstruction: the density, velocity and pressure at
# t = 0.2. With one gas, rho*(E + Q*Y) obeys the ideal gas's equations, so the
# flow is the same whatever Q is wherever the burnt fraction is not clamped.
function frozenSod(flux, scheme, Q, Yl, Yr; N = 100)
  physics = Oblique.Euler(dim = 1, nScalars = 1,
                      thermo = Oblique.OneStepReacIdealGas(Cp_u = 3.5, gamma_u = 1.4, Q = Q))
  L    = Oblique.layout(physics)
  grid = Oblique.CartesianGrid([N], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                           reconstructVars = Oblique.PrimitiveVars())
  integ = testRun(Oblique.Problem(physics, space), scheme, grid; cfl = 0.5,
                  endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    left = Oblique.cellCentroid(grid, c)[1] < 0.5
    rho, p = left ? (1.0, 1.0) : (0.125, 0.1)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], p / rho, [left ? Yl : Yr])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.2)
  own = Oblique.ownedFlags(grid)
  return integ.U[own, L.irho], integ.V[own, L.iu[1]], integ.V[own, L.iP]
end

# A finite-volume Euler problem on an ideal gas, the way most tests pose one.
eulerProblem(dim; flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
             reconstructVars = Oblique.ConservedVars(), boundary = Oblique.FaceBoundary(),
             faceQuadrature = Oblique.FaceCentroid()) =
  Oblique.Problem(Oblique.Euler(dim = dim, thermo = TEST_GAS),
              Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, gradient = gradient,
                               reconstructVars = reconstructVars, boundary = boundary,
                               faceQuadrature = faceQuadrature))

# Gas at rest in density and pressure streaming out of the unit box's centre at
# 'speed' times its sound speed, which opens a vacuum there: what the positivity
# limiter acts on. The caller syncs.
function radialStreams!(integ; speed)
  physics, g = integ.physics, integ.grid
  th = physics.thermo
  c0 = sqrt(th.gamma * 1.0e5)
  for c = 1:g.nCells
    d = Oblique.cellCentroid(g, c) .- 0.5
    r = sqrt(sum(abs2, d))
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, r > 0 ? speed * c0 .* d ./ r : zero(d),
                                   1.0e5 / th.R, Float64[])
  end
  return integ
end

# An incompressible problem in 2D, the way the PISO tests pose one.
pisoProblem(; rho = 1.0, mu = 0.05, form = Oblique.Advective(),
            convection = Oblique.Upwind(form = form), faceGradient = Oblique.Uncorrected(),
            velocityCorrection = Oblique.CellGradient(), courant = Oblique.IsotropicCourant()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = rho, viscosity = mu),
              Oblique.PressureVelocityFV(convection = convection, faceGradient = faceGradient,
                                     velocityCorrection = velocityCorrection, courant = courant,
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# PISO with its pressure solved directly, which is what holds a step to the
# scheme's own exact properties; its default solvers stop at a tolerance.
directPISO(; kw...) = Oblique.PISO(; pressureSolver = Oblique.DirectLU(), kw...)

function pisoRun(grid, problem; scheme = directPISO(), cfl = 0.5, maxStep = Inf, T = Float64,
                 exec = Oblique.SerialExec())
  return Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(100 * grid.nCells, T = T), exec = exec,
                  control = Oblique.StepControl(cfl = cfl, maxStep = maxStep,
                                            endPolicy = Oblique.LandOnEnd()))
end

# The corners of a box from 'x0' to 'x1' in a block's order.
boxCorners(x0, x1) = (D = length(x0);
                      [x0[d] + (x1[d] - x0[d]) * Oblique._cornerBits(Val(D), k)[d] for k = 1:2^D, d = 1:D])

# A run on 'grid', its arena sized by the grid; attach the conditions first.
testRun(problem, scheme, grid; wsCells = 200, cfl = 0.4, fo = nothing,
        endPolicy = Oblique.MayOvershoot(), kw...) =
  Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(wsCells * max(grid.nCells, grid.nFaces)),
           control = fo === nothing ? Oblique.StepControl(cfl = cfl, endPolicy = endPolicy) :
                                      Oblique.StepControl(fo = fo, endPolicy = endPolicy),
           kw...)

# Set every cell to (T, u, P) at its value location, and each boundary ghost to
# the field where a condition reproducing it would put it: mirrored across its
# face, 'gradientDistance' along the normal from the interior value.
function setFlowField!(integ, field)
  physics = integ.physics
  th = physics.thermo
  g  = integ.grid
  put!(c, x) = begin
    T, u, P = field(x)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, P / (th.R * T), u, T, Float64[])
  end
  for c = 1 : g.nCells
    put!(c, Oblique.valueLocation(g, c))
  end
  for group in values(g.boundaryGroup), ib = 1 : group.nf
    f = group.bface[ib]
    Oblique.faceArea(g, f) > 0 || continue
    icell, ghost = group.bcell[ib], group.gcell[ib]
    s = Oblique.LCell(g, f) == icell ? 1.0 : -1.0
    put!(ghost, Oblique.valueLocation(g, icell) .+ s * Oblique.gradientDistance(g, f) .* Oblique.faceNormal(g, f))
  end
  Oblique.updatePrimitives!(physics, integ.U, integ.V, trues(g.nCells), Oblique.SerialExec())
  return integ
end

# The transport term's contribution to dU/dt, per cell.
function viscousRate(integ)
  g, problem = integ.grid, integ.problem
  nv  = size(integ.U, 2)
  F_f = zeros(Oblique.nComputedFaces(g), nv)
  Oblique.transportFlux!(problem.physics.transport, F_f, g, integ.U, integ.V, 0.0, problem,
                     integ.data.ws, Oblique.SerialExec())
  F = zeros(g.nCells, nv)
  Oblique.fluxFaceToCell!(F, g, F_f)
  return F, F_f
end

# A small shock tube, closed with walls so that mass and total energy are
# conserved exactly. Returns the relative drift in each, sanity flags and the run.
function shockTube(; scheme, flux, reconstruction, dim=2, nSteps=8, reacting=false,
                   reconstructVars=Oblique.ConservedVars(),
                   execution=Oblique.SerialExec())
  N  = dim == 1 ? [40]      : [20, 8]
  x0 = dim == 1 ? [0.0]     : [0.0, 0.0]
  x1 = dim == 1 ? [1.0]     : [1.0, 0.5]

  if reacting
    physics = Oblique.Euler(dim=dim, nScalars=1,
                        thermo=Oblique.OneStepReacIdealGas(Cp_u=1000.0, gamma_u=1.4, Q=1.0e6),
                        source=Oblique.OneStepReaction(A=1.0e5, Ta=1.0e4))
  else
    physics = Oblique.Euler(dim=dim, thermo=TEST_GAS)
  end
  space = Oblique.FiniteVolume(flux=flux, reconstruction=reconstruction,
                           gradient=Oblique.LeastSquares(Oblique.WideNeighbours()),
                           reconstructVars=reconstructVars)

  grid = Oblique.CartesianGrid(N, x0, x1)
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end
  # Whole steps until the end time is passed: a handful of steps on these grids.
  integ = testRun(Oblique.Problem(physics, space), scheme, grid; wsCells=90, cfl=0.2,
                  exec=execution)
  nc = grid.nCells
  L  = Oblique.layout(physics)

  th = physics.thermo
  R  = reacting ? th.R_u : th.R
  Cv = reacting ? th.Cv_u : th.Cv
  rho_L, P_L = 4.0, 4.0e5
  rho_R, P_R = 1.0, 1.0e5
  e_L = Cv * P_L/(rho_L*R)
  e_R = Cv * P_R/(rho_R*R)

  mid = nc ÷ 2
  integ.U[1:mid,     L.irho]   .= rho_L
  integ.U[1:mid,     L.irhoEt] .= rho_L*e_L
  integ.U[mid+1:end, L.irho]   .= rho_R
  integ.U[mid+1:end, L.irhoEt] .= rho_R*e_R
  integ.U[:, L.irhou] .= 0.0
  if reacting
    integ.U[:, L.irhoY[1]] .= 0.0
  end
  Oblique.sync!(integ)

  own  = Oblique.ownedFlags(grid)
  m0   = sum(integ.U[own, L.irho])
  e0   = sum(integ.U[own, L.irhoEt])

  Oblique.solve!(integ, nSteps * 1.0e-5)

  m1 = sum(integ.U[own, L.irho])
  e1 = sum(integ.U[own, L.irhoEt])

  return (massDrift = (m1-m0)/m0,
          energyDrift = (e1-e0)/e0,
          finite = all(isfinite, integ.U),
          positiveP = minimum(integ.V[own, L.iP]) > 0,
          positiveRho = minimum(integ.U[own, L.irho]) > 0,
          peak = integ.data.ws.peak,
          cursor = integ.data.ws.cursor,
          integ = integ)
end

# A 2D blast whose shock leaves through outlets on every side of 'grid', a
# supersonic stream entering at the left when 'inlet', under a boundary
# reconstruction. Returns the run, solved to 'tEnd'.
function openBlast(grid, boundary; reconstruction = Oblique.BarthJespersen(), tEnd = 1.2e-3, inlet = false,
                   exec = Oblique.SerialExec(), T = Float64, flux = Oblique.RoeFlux(),
                   ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces); T = T))
  for s in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, s, Oblique.Outlet(pressure = 1.0e5))
  end
  inlet && Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [700.0, 0.0]))
  space = Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction,
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), boundary = boundary)
  integ = Oblique.init(Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS), space), Oblique.MUSCLHancock(), grid;
                   ws = ws, exec = exec,
                   control = Oblique.StepControl(cfl = 0.4))
  physics = integ.problem.physics
  R = Oblique.gasConstant(TEST_GAS)
  for c = 1:grid.nCells
    x   = Oblique.cellCentroid(grid, c)
    hot = (x[1] - 0.45)^2 + (x[2] - 0.5)^2 < 0.04
    rho, p = hot ? (5.0, 1.0e6) : (1.2, 1.0e5)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, inlet ? [700.0, 0.0] : [0.0, 0.0],
                                   p / (rho * R), Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  return integ
end

# A 2D quadrilateral grid of the unit square, n cells a side, its vertical
# lines skewed by up to a fraction 'skew' of a cell.
function skewedSquare(n; skew = 0.3)
  vc = zeros(n + 1, n + 1, 2)
  for i = 1:n+1, j = 1:n+1
    vc[i, j, 1] = (i - 1) / n + skew / n * sin(1.7 * j)
    vc[i, j, 2] = (j - 1) / n
  end
  return Oblique.UnstructGrid(vc)
end

# The OpenFOAM meshes in test/data/openfoam, which make.sh there regenerates.
const FOAM_FIXTURES = normpath(joinpath(@__DIR__, "..", "data", "openfoam"))
foamFixture(name) = joinpath(FOAM_FIXTURES, name)

# The thickness of a 2D fixture between its two 'empty' sides.
foamThickness(name) = (z = Oblique.readPolyMeshData(foamFixture(name)).points[:, 3];
                       maximum(z) - minimum(z))

# The message 'f' raises, or "" when it raises nothing.
refusalOf(f) = try (f(); "") catch e; sprint(showerror, e) end

# Every field of two grids' meshes equal, and their groups and halo lists.
function sameGrid(a, b)
  same(x::Oblique.CSRList, y::Oblique.CSRList) = x.offset == y.offset && x.value == y.value
  same(x::Tuple, y::Tuple) = all(same(x[i], y[i]) for i in eachindex(x))
  same(x::Union{Oblique.BoundaryPatches,Oblique.HaloLists}, y) =
    all(getfield(x, f) == getfield(y, f) for f in fieldnames(typeof(x)))
  same(x, y) = isequal(x, y)
  pa, pb = a.partition, b.partition
  return all(same(getfield(a.mesh, f), getfield(b.mesh, f)) for f in fieldnames(typeof(a.mesh))) &&
         collect(keys(a.boundaryGroup)) == collect(keys(b.boundaryGroup)) &&
         (pa.rank, pa.nRanks, pa.haloDepth) == (pb.rank, pb.nRanks, pb.haloDepth) &&
         length(pa.neighbour) == length(pb.neighbour) &&
         all((n.rank, n.sendCells, n.recvCells) == (m.rank, m.sendCells, m.recvCells)
             for (n, m) in zip(pa.neighbour, pb.neighbour))
end

# A small 2D unstructured grid (nx x ny quads).
function smallUnstruct(nx=6, ny=4)
  vc = zeros(nx+1, ny+1, 2)
  for i in 1:nx+1, j in 1:ny+1
    vc[i,j,1] = (i-1)/nx
    vc[i,j,2] = (j-1)/ny * 0.5
  end
  return Oblique.UnstructGrid(vc)
end

# allocation of f() after warm-up
function allocOf(f)
  f()
  return @allocated f()
end

# Runs a testset as a closure called at once, so that it is compiled as a
# function of its own.
#
# Julia lowers and compiles a top-level block as ONE thunk before running any
# of it, so that work is wall clock that no '@testset' timer shows, and it grows
# worse than linearly with the thunk's size. Measured when the suite was one
# file inside '@testset "Oblique"': the CartesianGrid view testset written inline
# made the suite 2088 s of wall clock where '@testset' reported 6m29, and as a
# function 626 s; wrapping the 47 testsets still inline then took the suite
# from 865 s to 656 s, with the same assertions. So every top-level testset in
# test/unit is written '@asfunction @testset ...', and a large one that
# instantiates many concrete types may be a named top-level function instead.
# A closure cannot hold a 'struct', so types and helpers stay at top level.
#
# It also counts the file's top-level testsets, so that a process can run a
# share of a file: 'runTestFile("execution:2/3")' runs the second of every three,
# and the shares 1/3 to 3/3 run each once. A top-level test written as a
# function is called through it too, '@asfunction _restartTests()'.
macro asfunction(testset)
  return :(inTestShare() && (() -> $(esc(testset)))())
end

const TEST_SHARE   = Ref((1, 1))
const TESTSET_SEEN = Ref(0)

function inTestShare()
  TESTSET_SEEN[] += 1
  k, n = TEST_SHARE[]
  return mod(TESTSET_SEEN[] - 1, n) == k - 1
end

# Runs a file of test/unit, or a share of one (test/testfiles.jl), and prints
# its wall time.
function runTestFile(entry)
  name, share = testShare(entry)
  TEST_SHARE[], TESTSET_SEEN[] = share, 0
  t0 = time()
  include(joinpath(@__DIR__, name * ".jl"))
  println("  ", rpad(entry, 20), lpad(string(round(time() - t0, digits = 1)), 8), " s")
  TEST_SHARE[], TESTSET_SEEN[] = (1, 1), 0
  return nothing
end

# ---------------------------------------------------------------------------
# Reading back what outputVTK wrote, in any of its three encodings.
#
# Not a general VTK reader and not trying to be -- the format is ours, so a regex
# reader is proportionate. It exists because an appended encoding's failure mode
# is an OFFSET that points at the wrong bytes: the XML stays well formed, every
# structural check still passes, and a viewer answers with a picture rather than
# with an error. The only way to see it is to follow the offsets and look at the
# numbers, which is what '_vtkEncodingTests' then does.
using Zlib_jll

_vtkEltype(s) = s == "Float64" ? Float64 : s == "Float32" ? Float32 :
                s == "Int64"   ? Int64   : s == "UInt8"   ? UInt8   :
                error("unknown VTK array type $s")

const _VTK_DECL = "<DataArray type=\"([A-Za-z0-9]+)\"(?: Name=\"([^\"]*)\")?" *
                  "(?: NumberOfComponents=\"([0-9]+)\")?"

# zlib's 'uncompress', which is a different entry point from the writer's
# 'compress2' -- so the reader is not the writer run backwards.
function _inflate(src, n::Int)
  dst  = Vector{UInt8}(undef, n)
  dlen = Ref{Culong}(n)
  rc = ccall((:uncompress, libz), Cint,
             (Ptr{UInt8}, Ptr{Culong}, Ptr{UInt8}, Culong),
             dst, dlen, src, Culong(length(src)))
  rc == 0 || error("zlib uncompress failed with code $rc")
  Int(dlen[]) == n || error("inflated $(dlen[]) bytes, expected $n")
  return dst
end

# The XML half of a file: everything before the appended section, which is raw
# bytes and must never be handed to a regex.
function vtkHeaderText(file)
  s  = String(read(file))
  ap = findfirst("<AppendedData", s)
  return ap === nothing ? s : s[1:first(ap)-1]
end

# Every DataArray in the file, in file order, as (name, ncomp, vals) with vals
# typed as the file declares it. All three encodings answer with the same thing,
# which is what lets the suite demand that they hold the same numbers.
function readVTKArrays(file)
  bytes = read(file)
  s     = String(copy(bytes))
  ap    = findfirst("<AppendedData", s)

  if ap === nothing                                 # ascii: the values are inline
    return NamedTuple[
      (name  = m.captures[2] === nothing ? "" : m.captures[2],
       ncomp = m.captures[3] === nothing ? 1  : parse(Int, m.captures[3]),
       vals  = parse.(_vtkEltype(m.captures[1]), split(m.captures[4])))
      for m in eachmatch(Regex(_VTK_DECL * " format=\"ascii\">(.*?)</DataArray>", "s"), s)]
  end

  # appended: offset 0 is the byte AFTER the underscore
  us      = findnext(==(UInt8('_')), bytes, first(ap))
  hdr     = s[1:first(ap)-1]
  zipped  = occursin("compressor=\"vtkZLibDataCompressor\"", hdr)
  word(p) = Int(ltoh(only(reinterpret(UInt64, bytes[p:p+7]))))

  function readRaw(::Type{T}, off) where {T}
    p = us + 1 + off
    if !zipped                                      # one length word, then bytes
      nb = word(p)
      return collect(ltoh.(reinterpret(T, bytes[p+8 : p+7+nb])))
    end
    # [nBlocks, blockSize, lastBlockSize, size_1 ... size_n], then the blocks
    nblk, blk, last = word(p), word(p+8), word(p+16)
    sizes = [word(p + 8*(2 + j)) for j = 1:nblk]
    q, out = p + 8*(3 + nblk), UInt8[]
    for j = 1:nblk
      append!(out, _inflate(bytes[q : q + sizes[j] - 1], j == nblk ? last : blk))
      q += sizes[j]
    end
    return collect(ltoh.(reinterpret(T, out)))
  end

  return NamedTuple[
    (name  = m.captures[2] === nothing ? "" : m.captures[2],
     ncomp = m.captures[3] === nothing ? 1  : parse(Int, m.captures[3]),
     vals  = readRaw(_vtkEltype(m.captures[1]), parse(Int, m.captures[4])))
    for m in eachmatch(Regex(_VTK_DECL * " format=\"appended\" offset=\"([0-9]+)\"/>"), hdr)]
end

# The same, by name. The Points array is the one this cannot hold, being the only
# unnamed one, so a caller that wants it takes it from the ordered list.
readVTKNamed(file) = Dict(a.name => a for a in readVTKArrays(file) if !isempty(a.name))

# Where the appended section actually put things, read from the BYTES rather than
# from the declarations: the payload start, each array's declared offset, and the
# total length found at it -- header words included, which for a compressed array
# means the block table as well. Enough to say that the offsets ARE the running
# total of what precedes them, which is the one invariant the writer is built to
# keep and the one thing no reader of the numbers alone can confirm.
function vtkAppendedLayout(file)
  bytes = read(file)
  s     = String(copy(bytes))
  ap    = findfirst("<AppendedData", s)
  ap === nothing && return nothing
  us      = findnext(==(UInt8('_')), bytes, first(ap))
  hdr     = s[1:first(ap)-1]
  zipped  = occursin("compressor=\"vtkZLibDataCompressor\"", hdr)
  word(p) = Int(ltoh(only(reinterpret(UInt64, bytes[p:p+7]))))

  offs = [parse(Int, m.captures[1]) for m in eachmatch(r"offset=\"(\d+)\"/>", hdr)]
  lens = Int[]
  for o in offs
    p = us + 1 + o
    if zipped
      nb = word(p)
      push!(lens, 8*(3 + nb) + sum(Int[word(p + 8*(2 + j)) for j = 1:nb]; init = 0))
    else
      push!(lens, 8 + word(p))
    end
  end
  return (start = us + 1, offsets = offs, lengths = lens, nbytes = length(bytes))
end

# The test data beside the suite: OpenFOAM's meshes, the mechanisms and
# Cantera's fixtures.
const CHEMISTRY_DATA = joinpath(@__DIR__, "..", "data")

# Runs of a thermally perfect gas against the exact solutions above.
include(joinpath(@__DIR__, "thermallyPerfectRuns.jl"))

# Cantera's fixtures: a mechanism's rates at states, and a reactor's history.
const LI_MECHANISM  = joinpath(CHEMISTRY_DATA, "mechanisms", "li2003", "li2003.yaml")
const GRI_MECHANISM = joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "gri30.yaml")

const RATE_MECHANISMS = (("kinds", ("mechanisms", "kinds", "kinds.yaml")),
                         ("li2003", ("mechanisms", "li2003", "li2003.yaml")),
                         ("h2o2", ("cantera", "files-3.1.0", "h2o2.yaml")),
                         ("gri30", ("mechanisms", "gri30", "gri30.yaml")))

# A rates fixture: the species, then each state's kind, T, p and
# concentrations in kmol/m^3, and Cantera's kf, kr, Kc, q, qf and wdot.
function readRateFixture(path)
  states = Dict{String,Any}[]
  species = String[]
  for line in eachline(path)
    startswith(line, "#") && continue
    t = split(line)
    if t[1] == "species"
      species = String.(t[2:end])
    elseif t[1] == "state"
      push!(states, Dict{String,Any}("kind" => t[2], "T" => parse(Float64, t[3]), "P" => parse(Float64, t[4]),
                                     "C" => parse.(Float64, t[5:end])))
    else
      states[end][t[1]] = parse.(Float64, t[2:end])
    end
  end
  return species, states
end

# A reactor fixture: the initial state, the ignition delay, the states at
# fractions of it and the equilibrium at the initial density and energy.
function readReactorFixture(path)
  fx = Dict{String,Any}("states" => [])
  for line in eachline(path)
    startswith(line, "#") && continue
    t = split(line)
    v(i) = parse(Float64, t[i])
    if t[1] == "species"
      fx["species"] = String.(t[2:end])
    elseif t[1] == "initial"
      fx["T0"], fx["P0"], fx["Y0"] = v(2), v(3), parse.(Float64, t[4:end])
    elseif t[1] == "delay"
      fx["delay"] = v(2)
    elseif t[1] == "state"
      push!(fx["states"], (f = v(2), T = v(3), P = v(4), Y = parse.(Float64, t[5:end])))
    elseif t[1] == "equilibrium"
      fx["equilibrium"] = (T = v(2), P = v(3), Y = parse.(Float64, t[4:end]))
    end
  end
  return fx
end

# The one-step gas stated in Cantera's YAML as two species of constant heat
# capacity, U fresh and B burnt, the burnt one's enthalpy lower by Q.
const ONE_STEP_GAS = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Cp_b = 1200.0, gamma_b = 1.3,
                                            Q = 1.5e6)

function oneStepMechanism(one)
  Ru = Oblique.MOLAR_GAS_CONSTANT
  Wu, Wb = Ru / one.R_u, Ru / one.R_b
  Cpu, Cpb = one.Cv_u + one.R_u, one.Cv_b + one.R_b
  path = joinpath(mktempdir(), "onestep.yaml")
  write(path, """
    units: {quantity: mol}
    elements:
    - {symbol: Xu, atomic-weight: $(1000 * Wu)}
    - {symbol: Xb, atomic-weight: $(1000 * Wb)}
    phases:
    - {name: onestep, thermo: ideal-gas, elements: [Xu, Xb], species: [U, B]}
    species:
    - name: U
      composition: {Xu: 1}
      thermo: {model: constant-cp, T0: 300.0, h0: $(Cpu * Wu * 300), cp0: $(Cpu * Wu)}
    - name: B
      composition: {Xb: 1}
      thermo: {model: constant-cp, T0: 300.0, h0: $((Cpb * 300 - one.Q) * Wb), cp0: $(Cpb * Wb)}
    """)
  return Oblique.readCantera(path)
end
