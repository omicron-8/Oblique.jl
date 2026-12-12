# Turbulent inflow by recycling: a plane of the flow downstream rescaled to
# the inflow's thickness and stated as its inflow, under PISO and in the
# compressible spaces.

const REC_GAS = Oblique.IdealGas(Cp = 1005.0, gamma = 1.4)

recProfile(y, delta) = tanh(2.6467 * y / delta)

# A layer along x over a wall at y = 0, its streamwise velocity a profile of
# y / delta with a spanwise ripple in 3D, under PISO from a 'VelocityInlet'.
function recPISO(grid; delta = 1.0, thickness = 1.0, station = 4.0, average = 1.0, scheme = directPISO(),
                 exec = Oblique.SerialExec(), T = Float64, dir = nothing, interval = 0, freestream = nothing,
                 arena = n -> Oblique.Workspace(n; T = T))
  D = grid.dim
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = D, density = 1.0, viscosity = 1.0e-3),
                        Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0; zeros(D - 1)]))
  Oblique.setBC!(grid, :right, Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(grid, :top, Oblique.SlipWall())
  rec = Oblique.Recycling(station = station, thickness = thickness, average = average, dir = dir,
                      interval = interval, freestream = freestream)
  integ = Oblique.init(problem, scheme, grid; ws = arena(200 * grid.nCells), exec = exec,
                   control = Oblique.StepControl(cfl = 0.5), callbacks = (rec,))
  fill!(integ.U, 0.0)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    integ.U[c, 1] = recProfile(x[2], delta) +
                    (D == 3 ? 0.05 * sin(2pi * x[3]) * x[2] * exp(-x[2]) : 0.0) + 0.01 * sin(x[1])
    D == 3 && (integ.U[c, 3] = 0.02 * cos(2pi * x[3]) * x[2] * exp(-x[2]))
  end
  Oblique.sync!(integ)
  return integ, rec
end

recBox3D(; kw...) = Oblique.CartesianGrid([12, 10, 6], [0.0, 0.0, 0.0], [6.0, 2.0, 1.0]; grading = (1.0, 4.0, 1.0),
                                       periodic = (false, false, true), kw...)

# Each inflow face's values against the plane's cell of its row and column.
function recAgainstPlane(integ, rec, values)
  g = integ.grid
  group = g.boundaryGroup[:left]
  worst = 0.0
  plane = Dict((Oblique.cellCentroid(g, c)[2], g.dim == 3 ? Oblique.cellCentroid(g, c)[3] : 0.0) => c for c in rec.cells)
  for ib = 1:group.nf
    c = group.bcell[ib]
    key = (Oblique.cellCentroid(g, c)[2], g.dim == 3 ? Oblique.cellCentroid(g, c)[3] : 0.0)
    worst = max(worst, maximum(abs, values(group.bface[ib], plane[key])))
  end
  return worst
end

# A plane at the inflow's own thickness comes in unchanged, its mean and its
# fluctuations, the ratio of the friction velocities one: under PISO on a box
# graded to the wall with a spanwise ripple, and in the compressible spaces
# with a temperature and pressure; Lund, Wu and Squires' weight is zero at the
# wall, a half at a fifth of the thickness and one beyond it.
@asfunction @testset "a recycled plane at its own thickness comes in unchanged" begin
  integ, rec = recPISO(recBox3D())
  Oblique.initialize!(rec, integ)
  d = Oblique.thickness99(rec.heights, rec.mean[:, 1], rec.mean[end, 1])
  integ, rec = recPISO(recBox3D(); thickness = d)
  Oblique.initialize!(rec, integ)
  @test integ.grid.boundaryGroup[:left].boundaryCondition isa Oblique.VelocityInlet{<:Oblique.FaceValues}
  @test Oblique.scalingRatio(rec, rec.mean[:, 1], d, rec.mean[end, 1]) ≈ 1 atol = 1.0e-14
  @test recAgainstPlane(integ, rec, (f, c) -> rec.values[f, 1:3] .- integ.U[c, 1:3]) < 1.0e-13
  @test length(rec.heights) == 10 && length(rec.spans) == 6

  g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [0.06, 0.02]; grading = (1.0, 4.0))
  physics = Oblique.NavierStokes(dim = 2, thermo = REC_GAS,
                             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.71))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected())
  Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [50.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(g, :top, Oblique.SlipWall())
  d = 0.010081672364387076
  rec = Oblique.Recycling(station = 0.04, thickness = d, average = 1.0e-4)
  c2 = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), g; ws = Oblique.Workspace(300 * g.nCells),
                control = Oblique.StepControl(cfl = 0.5), callbacks = (rec,))
  fill!(c2.U, 0.0)
  for c = 1:g.nCells
    y = Oblique.cellCentroid(g, c)[2]
    T = 300.0 + 10 * exp(-y / 0.005)
    Oblique.setConservedFromPrimitive!(physics, c2.U, c, 1.0e5 / (REC_GAS.R * T), [50 * recProfile(y, 0.01), 0.0], T,
                                   Float64[])
  end
  Oblique.sync!(c2)
  Oblique.initialize!(rec, c2)
  @test g.boundaryGroup[:left].boundaryCondition isa Oblique.RecycledInlet
  @test Oblique.thickness99(rec.heights, rec.mean[:, 1], rec.mean[end, 1]) ≈ d rtol = 1.0e-14
  L = Oblique.layout(physics)
  @test recAgainstPlane(c2, rec, (f, c) -> [(rec.values[f, 1] - c2.U[c, L.irho]) / c2.U[c, L.irho],
                                            (rec.values[f, 2] - c2.V[c, L.iu[1]]) / 50,
                                            (rec.values[f, 4] - c2.V[c, L.iP]) / 1.0e5]) < 1.0e-13

  @test Oblique.recyclingWeight(0.0) == 0
  @test Oblique.recyclingWeight(0.2) ≈ 0.5 atol = 1.0e-15
  @test Oblique.recyclingWeight(1.0) == 1 && Oblique.recyclingWeight(2.0) == 1

  # A plane whose mean is no boundary layer, faster than the stream across its
  # whole height, is refused by name rather than by a power of a negative number.
  @test_throws "no longer a boundary layer" Oblique.scalingRatio(rec, fill(1.2, length(rec.heights)), d, 1.0)
end

# A compressible flow's fluctuations are taken about the plane's mean across
# the span at the instant: a sound wave uniform across it, here a pressure and
# velocity raised over the whole plane, does not come in, the inflow the
# plane's mean over time, which a step's share of the averaging moves by
# 1e-4 of the rise; under PISO the same rise comes in whole.
@asfunction @testset "a recycled compressible inflow takes in nothing uniform across the span" begin
  grid = Oblique.CartesianGrid([24, 8, 4], [0.0, 0.0, 0.0], [0.06, 0.02, 0.01]; periodic = (false, false, true))
  physics = Oblique.NavierStokes(dim = 3, thermo = REC_GAS,
                             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.71))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected())
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [50.0, 0.0, 0.0]))
  Oblique.setBC!(grid, :right, Oblique.Outlet(pressure = 1.0e5))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(grid, :top, Oblique.SlipWall())
  rec = Oblique.Recycling(station = 0.04, thickness = 0.008, average = 1.0e-4)
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; ws = Oblique.Workspace(300 * grid.nCells),
                   control = Oblique.StepControl(cfl = 0.5), callbacks = (rec,))
  state(c, rise) = begin
    x = Oblique.cellCentroid(grid, c)
    T = 300.0 + 10 * exp(-x[2] / 0.005)
    P = 1.0e5 * (1 + rise)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, P / (REC_GAS.R * T),
                                   [50 * recProfile(x[2], 0.01) * (1 + rise) + 0.5 * sin(2pi * x[3] / 0.01), 0.0, 0.0],
                                   T, Float64[])
  end
  fill!(integ.U, 0.0)
  foreach(c -> state(c, 0.0), 1:grid.nCells)
  Oblique.sync!(integ)
  Oblique.initialize!(rec, integ)
  before = copy(rec.values)
  nz  = length(rec.spans)
  top = [f for (i, f) in enumerate(rec.faces) if (rec.faceKeys[i] - 1) ÷ nz + 1 == length(rec.heights)]
  @test maximum(before[top, 2]) - minimum(before[top, 2]) > 0.5
  foreach(c -> state(c, 0.01), rec.cells)
  Oblique.sync!(integ)
  Oblique.recycle!(rec, integ, 1.0e-8)
  change = maximum(abs.(view(rec.values, rec.faces, 2) .- view(before, rec.faces, 2)) ./ 50)
  @test change < 2.0e-6
  @test maximum(abs.(view(rec.values, rec.faces, 5) .- view(before, rec.faces, 5)) ./ 1.0e5) < 2.0e-6

  pisoInteg, pisoRec = recPISO(recBox3D())
  Oblique.initialize!(pisoRec, pisoInteg)
  pisoBefore = copy(pisoRec.values)
  for c in pisoRec.cells
    pisoInteg.U[c, 1] *= 1.01
  end
  Oblique.recycle!(pisoRec, pisoInteg, 0.0)
  @test maximum(abs.(view(pisoRec.values, pisoRec.faces, 1) .- view(pisoBefore, pisoRec.faces, 1))) > 1.0e-3
end

# At another thickness the inflow is the plane rescaled: its friction
# velocities' ratio the momentum thicknesses' to the eighth, which it solves to
# round-off, and its thickness the stated one, to the profile's interpolation.
@asfunction @testset "a recycled plane rescaled to the inflow's thickness" begin
  for thickness in (0.6, 1.5)
    integ, rec = recPISO(Oblique.CartesianGrid([24, 48], [0.0, 0.0], [6.0, 3.0]); thickness = thickness)
    Oblique.initialize!(rec, integ)
    U, Uinf = rec.mean[:, 1], rec.mean[end, 1]
    dR = Oblique.thickness99(rec.heights, U, Uinf)
    gamma = Oblique.scalingRatio(rec, U, dR, Uinf)
    thetaIn = Oblique.momentumThickness(rec.heights, Oblique.inflowMeanU(rec, U, dR, Uinf, gamma), Uinf)
    @test gamma ≈ (Oblique.momentumThickness(rec.heights, U, Uinf) / thetaIn)^(1 / 8) rtol = 1.0e-14
    @test (gamma > 1) == (thickness < dR)
    inflow = [rec.values[f, 1] for f in rec.faces]
    @test Oblique.thickness99(rec.heights, inflow, Uinf) ≈ thickness rtol = 0.02
  end
end

# With 'freestream' stated, the plane's velocities are taken relative to its own
# free stream, its mean at its top, so the inflow's free stream is the stated
# one whatever the plane's has become: stated as the plane's own, the inflow is
# the unstated one's bit for bit; a plane 3% faster throughout comes in as the
# plane it was, to round-off, and without 'freestream' 3% faster.
@asfunction @testset "a recycled inflow's free stream held at the stated one" begin
  integ, rec = recPISO(recBox3D())
  Oblique.initialize!(rec, integ)
  d, Ue = Oblique.thickness99(rec.heights, rec.mean[:, 1], rec.mean[end, 1]), rec.mean[end, 1]
  base, baseRec = recPISO(recBox3D(); thickness = d)
  Oblique.initialize!(baseRec, base)
  held, heldRec = recPISO(recBox3D(); thickness = d, freestream = Ue)
  Oblique.initialize!(heldRec, held)
  @test view(heldRec.values, heldRec.faces, :) == view(baseRec.values, baseRec.faces, :)
  for (freestream, factor) in ((Ue, 1.0), (nothing, 1.03))
    fast, fastRec = recPISO(recBox3D(); thickness = d, freestream = freestream)
    fast.U[:, 1:3] .*= 1.03
    Oblique.sync!(fast)
    Oblique.initialize!(fastRec, fast)
    @test fastRec.mean[end, 1] ≈ 1.03 * Ue rtol = 1.0e-14
    @test maximum(abs, view(fastRec.values, fastRec.faces, 1:3) .-
                       factor .* view(baseRec.values, baseRec.faces, 1:3)) < 1.0e-13
  end
end

# Decomposed, every rank gathers the plane and forms the inflow alike, so N
# ranks are the one-rank piece bit for bit, cut across the stream between the
# plane and the inflow, along the wall's normal and across the span; a run
# stopped, written and continued with its mean is the uninterrupted one bit for
# bit; and on a device its loop bodies are admissible, widening nothing, and
# under 'MirrorExec' nothing they read is the host's, the run the host's bit for
# bit, with only the plane's rows and the inflow faces' values moved between the
# host and the run's storage.
@asfunction @testset "a recycled inflow decomposed, restarted and on a device" begin
  N, x0, x1 = [12, 10, 6], [0.0, 0.0, 0.0], [6.0, 2.0, 1.0]
  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  dec(nR, procs) = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, grading = (1.0, 4.0, 1.0),
                                              periodic = (false, false, true), haloDepth = 2)
  steps!(integ, n) = (for _ = 1:n; Oblique.step!(integ); end; Oblique.sync!(integ); integ)
  one, _ = recPISO(Oblique.partitionedGrid(dec(1, (1, 1, 1)), 0); scheme = jacobi)
  steps!(one, 4)
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  for (nR, procs) in ((2, (2, 1, 1)), (2, (1, 2, 1)), (2, (1, 1, 2)), (3, (3, 1, 1)))
    grids, world = Oblique.loopbackGrids(dec(nR, procs))
    integs = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      integs[r] = steps!(recPISO(grids[r]; scheme = jacobi)[1], 4)
    end
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)] for (r, g) in enumerate(grids)
              for c in Oblique.ownedCells(g))
  end

  mktempdir() do d
    full, _ = recPISO(recBox3D())
    steps!(full, 6)
    half, _ = recPISO(recBox3D(); dir = d, interval = 3)
    steps!(half, 3)
    Oblique.writeRestart(half, d)
    cont, rec = recPISO(recBox3D())
    Oblique.readRestart!(cont, d, 3)
    Oblique.readRecycling!(rec, cont, d, 3)
    steps!(cont, 3)
    own = Oblique.ownedCells(cont.grid)
    @test cont.U[own, :] == full.U[own, :]
  end

  checked = Oblique.CheckedExec()
  device, _ = recPISO(recBox3D(); scheme = jacobi, exec = checked, T = Float32)
  steps!(device, 2)
  @test all(isfinite, device.U)
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)

  ex = Oblique.MirrorExec()
  mirror, rec = recPISO(recBox3D(); scheme = jacobi, exec = ex, arena = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  serial, _ = recPISO(recBox3D(); scheme = jacobi)
  steps!(mirror, 3)
  steps!(serial, 3)
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
  @test rec.values isa Oblique.MirrorArray && size(rec.values, 1) == mirror.grid.nFaces
  @test size(rec.stored.rows) == (length(rec.cells), size(mirror.U, 2)) && rec.stored.rows isa Oblique.MirrorArray
  @test size(rec.stored.values, 1) == length(rec.faces) && rec.stored.values isa Oblique.MirrorArray
end

# The same in the compressible spaces: an 'Inlet' replaced by each face's own
# state, decomposed bit for bit and admissible on a device.
function recCompressible(grid; exec = Oblique.SerialExec(), T = Float64)
  physics = Oblique.NavierStokes(dim = grid.dim, thermo = REC_GAS,
                             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.71))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected())
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [50.0, 0.0]))
  Oblique.setBC!(grid, :right, Oblique.Outlet(pressure = 1.0e5))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(temperature = 310.0))
  Oblique.setBC!(grid, :top, Oblique.SlipWall())
  rec = Oblique.Recycling(station = 0.04, thickness = 0.008, average = 1.0e-4)
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; ws = Oblique.Workspace(300 * grid.nCells; T = T),
                   exec = exec, control = Oblique.StepControl(cfl = 0.5), callbacks = (rec,))
  fill!(integ.U, 0.0)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    Tc = 300.0 + 10 * exp(-x[2] / 0.005)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0e5 / (REC_GAS.R * Tc),
                                   [50 * recProfile(x[2], 0.01) + 0.5 * sin(300 * x[1]), 0.0], Tc, Float64[])
  end
  Oblique.sync!(integ)
  return integ, rec
end

@asfunction @testset "a recycled compressible inflow decomposed and on a device" begin
  N, x0, x1 = [24, 16], [0.0, 0.0], [0.06, 0.02]
  dec(nR, procs) = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, grading = (1.0, 4.0),
                                              haloDepth = 2)
  steps!(integ, n) = (for _ = 1:n; Oblique.step!(integ); end; Oblique.sync!(integ); integ)
  one = steps!(recCompressible(Oblique.partitionedGrid(dec(1, (1, 1)), 0))[1], 5)
  @test all(isfinite, one.U)
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  for (nR, procs) in ((2, (2, 1)), (2, (1, 2)))
    grids, world = Oblique.loopbackGrids(dec(nR, procs))
    integs = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      integs[r] = steps!(recCompressible(grids[r])[1], 5)
    end
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)] for (r, g) in enumerate(grids)
              for c in Oblique.ownedCells(g))
  end
  checked = Oblique.CheckedExec()
  device, _ = recCompressible(Oblique.CartesianGrid(N, x0, x1; grading = (1.0, 4.0)); exec = checked, T = Float32)
  steps!(device, 3)
  @test all(isfinite, device.U)
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

# What it refuses: a mesh other than the box, and an inflow other than an
# 'Inlet' or a 'VelocityInlet'.
@asfunction @testset "a recycled inflow refused where it has no plane or no inflow" begin
  tree = Oblique.OctreeGrid([0.0, 0.0], [6.0, 2.0]; level = 3)
  integ, rec = (try recPISO(tree) catch e; (e, nothing) end)
  @test rec === nothing || occursin("column of the box's cells", refusalOf(() -> Oblique.initialize!(rec, integ)))
  integ, rec = recPISO(recBox3D())
  Oblique.setBC!(integ.grid, :left, Oblique.SlipWall())
  @test occursin("give it an Inlet", refusalOf(() -> Oblique.initialize!(rec, integ)))
end
