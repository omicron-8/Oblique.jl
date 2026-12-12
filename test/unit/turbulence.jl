# What a turbulent run needs around its model: a random velocity field of a
# stated spectrum, the energy spectrum of a periodic box, and a running average
# kept by a callback.

# A spectrum peaking at k = 4, and one band of it.
turbulenceSpectrum(k) = 16 * sqrt(2 / pi) * k^4 / 4^5 * exp(-2 * (k / 4)^2)

# A periodic box of N cells a side on [0, 2 pi]^D, as the one-rank piece that
# reaches across its periodic sides, so a gradient there is the interior's.
periodicPiece(N, D; haloDepth = 2) =
  Oblique.partitionedGrid(Oblique.CartesianDecomposition(fill(N, D), zeros(D), fill(2pi, D); nRanks = 1,
                                                 periodic = ntuple(_ -> true, D),
                                                 haloDepth = haloDepth), 0)

fieldOn(grid, field, D) = (W = zeros(grid.nCells, D);
                           for c = 1:grid.nCells; W[c, :] .= field(Oblique.cellCentroid(grid, c)); end; W)

# The field's spectrum is the one asked for, shell by shell, up to its largest
# wavenumber and nothing beyond: the transform of a field of the box's modes is
# exact. It is a function of position from a fixed generator, so a seed builds
# the same field on any rank count, and another seed another field.
@asfunction @testset "A random velocity field of a stated spectrum" begin
  for (D, N) in ((2, 48), (3, 20))
    field = Oblique.TurbulentVelocity(turbulenceSpectrum; lengths = fill(2pi, D), kmax = 6)
    grid  = Oblique.CartesianGrid(fill(N, D), zeros(D), fill(2pi, D); periodic = ntuple(_ -> true, D))
    sp    = Oblique.energySpectrum(grid, fieldOn(grid, field, D))
    @test sp.k[1:6] ≈ 1.0:6.0 rtol = 1e-14
    @test maximum(abs.(sp.E[1:6] ./ turbulenceSpectrum.(sp.k[1:6]) .- 1)) < 1e-12
    @test maximum(sp.E[7:end]) < 1e-25
    x = [0.3, 1.1, 2.9][1:D]
    @test Oblique.TurbulentVelocity(turbulenceSpectrum; lengths = fill(2pi, D), kmax = 6)(x) == field(x)
    @test Oblique.TurbulentVelocity(turbulenceSpectrum; lengths = fill(2pi, D), kmax = 6, seed = 2)(x) != field(x)
  end

  # Free of divergence pointwise, so a cell gradient's divergence falls at its
  # second order.
  field = Oblique.TurbulentVelocity(turbulenceSpectrum; lengths = [2pi, 2pi], kmax = 5)
  ratios = map((32, 64)) do N
    grid = periodicPiece(N, 2)
    W    = fieldOn(grid, field, 2)
    G, _ = Oblique.grad(Oblique.LeastSquares(Oblique.WideNeighbours()), grid, W, Oblique.SerialExec())
    own  = Oblique.ownedCells(grid)
    maximum(abs(G[c, 1, 1] + G[c, 2, 2]) for c in own) / maximum(abs, G[own, :, :])
  end
  @test log2(ratios[1] / ratios[2]) > 1.9

  # Every rank count builds the same field.
  serial = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [2pi, 2pi])
  ref    = Dict(Oblique.globalCellId(serial, c) => field(Oblique.cellCentroid(serial, c)) for c in Oblique.ownedCells(serial))
  grids, _ = Oblique.loopbackGrids(Oblique.CartesianDecomposition([16, 16], [0.0, 0.0], [2pi, 2pi]; nRanks = 4,
                                                          procs = (2, 2), haloDepth = 1))
  @test all(field(Oblique.cellCentroid(g, c)) == ref[Oblique.globalCellId(g, c)] for g in grids for c in Oblique.ownedCells(g))

  @test occursin("smallest wavenumber",
                 refusalOf(() -> Oblique.TurbulentVelocity(turbulenceSpectrum; lengths = [2pi, 2pi], kmax = 0.2)))
  @test occursin("negative",
                 refusalOf(() -> Oblique.TurbulentVelocity(k -> -1.0; lengths = [2pi, 2pi], kmax = 2)))
end

# A single mode's energy is all in its shell, exactly; a decomposed box's
# spectrum is the serial one to round-off, each rank transforming its own cells;
# and a graded box is refused.
@asfunction @testset "The energy spectrum of a periodic box" begin
  A, B = 0.7, 0.4
  mode(x) = [A * cos(3x[1] + 2x[2]), B * cos(5x[2])]
  N = 24
  grid = Oblique.CartesianGrid([N, N], [0.0, 0.0], [2pi, 2pi]; periodic = (true, true))
  W    = zeros(grid.nCells, 2)
  for c = 1:grid.nCells
    W[c, :] .= mode(Oblique.cellCentroid(grid, c))
  end
  sp = Oblique.energySpectrum(grid, W)
  @test sp.E[4] ≈ A^2 / 4 rtol = 1e-13             # |(3, 2)| rounds to shell 4
  @test sp.E[5] ≈ B^2 / 4 rtol = 1e-13
  @test maximum(sp.E[[1, 2, 3, (6:length(sp.E))...]]) < 1e-28
  @test sum(sp.E) * (sp.k[2] - sp.k[1]) ≈ (A^2 + B^2) / 4 rtol = 1e-13

  field = Oblique.TurbulentVelocity(turbulenceSpectrum; lengths = [2pi, 2pi], kmax = 8)
  W  = fieldOn(grid, field, 2)
  sp = Oblique.energySpectrum(grid, W)
  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition([N, N], [0.0, 0.0], [2pi, 2pi]; nRanks = nR,
                                                                procs = procs, haloDepth = 1,
                                                                periodic = (true, true)))
    spectra = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      spectra[r] = Oblique.energySpectrum(grids[r], fieldOn(grids[r], field, 2))
    end
    @test all(s.k == sp.k for s in spectra)
    @test all(maximum(abs, s.E .- sp.E) < 1e-14 * maximum(sp.E) for s in spectra)
    @test all(s.E == spectra[1].E for s in spectra)
  end

  graded = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [2pi, 2pi]; grading = (2.0, 1.0))
  @test occursin("graded", refusalOf(() -> Oblique.energySpectrum(graded, zeros(graded.nCells, 2))))
end

# A cell's place on a periodic box of side 2 pi and N cells, by global index.
boxIndex(grid, c, N) = Tuple(round.(Int, Oblique.cellCentroid(grid, c) ./ (2pi / N) .+ 0.5))

# The rescale holds each shell to a stated spectrum up to 'kmax', exactly, and
# empties the shells beyond, the mean flow kept; a second rescale changes
# nothing; a decomposed box's is the serial one to round-off, each rank writing
# its own cells; and a graded box is refused.
@asfunction @testset "A periodic box's spectrum rescaled shell by shell" begin
  target(k) = 0.5 * turbulenceSpectrum(k) * (1 + k / 8)
  N     = 24
  field = Oblique.TurbulentVelocity(turbulenceSpectrum; lengths = [2pi, 2pi], kmax = 10)
  grid  = Oblique.CartesianGrid([N, N], [0.0, 0.0], [2pi, 2pi]; periodic = (true, true))
  own   = Oblique.ownedCells(grid)
  W     = fieldOn(grid, field, 2)
  W[:, 1] .+= 0.3
  @test Oblique.rescaleSpectrum!(grid, W, target; kmax = 6) === W
  sp = Oblique.energySpectrum(grid, W)
  @test maximum(abs.(sp.E[1:6] ./ target.(sp.k[1:6]) .- 1)) < 1e-12
  @test maximum(sp.E[7:end]) < 1e-25
  @test sum(W[own, 1]) / length(own) ≈ 0.3 rtol = 1e-12
  @test abs(sum(W[own, 2])) / length(own) < 1e-14
  again = copy(W)
  Oblique.rescaleSpectrum!(grid, again, target; kmax = 6)
  @test maximum(abs, again[own, :] .- W[own, :]) < 1e-13

  serial = Dict(boxIndex(grid, c, N) => W[c, :] for c in own)
  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition([N, N], [0.0, 0.0], [2pi, 2pi]; nRanks = nR,
                                                                procs = procs, haloDepth = 1,
                                                                periodic = (true, true)))
    pieces = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      Wr = fieldOn(grids[r], field, 2)
      Wr[:, 1] .+= 0.3
      pieces[r] = Oblique.rescaleSpectrum!(grids[r], Wr, target; kmax = 6)
    end
    @test all(maximum(abs, pieces[r][c, :] .- serial[boxIndex(grids[r], c, N)]) < 1e-13
              for r = 1:nR for c in Oblique.ownedCells(grids[r]))
  end

  graded = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [2pi, 2pi]; grading = (2.0, 1.0))
  @test occursin("graded", refusalOf(() -> Oblique.rescaleSpectrum!(graded, zeros(graded.nCells, 2), target;
                                                                kmax = 2)))
end

# A field of the box's modes, summed from them, is the field again on its own
# mesh, and on a coarser box whose modes hold it the field there too, so a
# field developed on one mesh starts a run on another; every rank of a
# decomposed box holds the same sum; and a graded box is refused.
@asfunction @testset "A periodic box's field as a sum of its modes" begin
  field  = Oblique.TurbulentVelocity(turbulenceSpectrum; lengths = [2pi, 2pi], kmax = 5)
  fine   = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [2pi, 2pi]; periodic = (true, true))
  coarse = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [2pi, 2pi]; periodic = (true, true))
  W      = fieldOn(fine, field, 2)
  whole  = Oblique.FourierField(fine, W; kmax = 100.0)
  @test maximum(maximum(abs, whole(Oblique.cellCentroid(fine, c)) .- W[c, :]) for c in Oblique.ownedCells(fine)) < 1e-13
  held = Oblique.FourierField(fine, W; kmax = 8.0)
  @test maximum(maximum(abs, held(x) .- field(x))
                for x in (Oblique.cellCentroid(coarse, c) for c in Oblique.ownedCells(coarse))) < 1e-13
  @test length(held.wavevectors) < length(whole.wavevectors)

  x = [0.37, 4.1]
  grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition([24, 24], [0.0, 0.0], [2pi, 2pi]; nRanks = 4,
                                                              procs = (2, 2), haloDepth = 1,
                                                              periodic = (true, true)))
  values = Vector{Any}(undef, 4)
  Oblique.lockstep(world) do r
    values[r] = Oblique.FourierField(grids[r], fieldOn(grids[r], field, 2); kmax = 8.0)(x)
  end
  @test all(maximum(abs, v .- held(x)) < 1e-13 for v in values)

  graded = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [2pi, 2pi]; grading = (2.0, 1.0))
  @test occursin("graded", refusalOf(() -> Oblique.FourierField(graded, zeros(graded.nCells, 2); kmax = 2)))
end

# A uniform stream on a doubly periodic box is steady, and under a uniform force
# it accelerates uniformly, 'u = f t', each step exactly; a box at rest with a
# lid, for a run that writes restarts.
function averageStream(; u0 = [1.3, -0.4], f = [0.0, 0.0], callbacks = (), N = 8)
  g = Oblique.CartesianGrid([N, N], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  physics = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                           force = Oblique.UniformForce(f))
  problem = Oblique.Problem(physics, Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  integ = Oblique.init(problem, Oblique.PISO(pressureSolver = Oblique.DirectLU()), g; ws = Oblique.Workspace(200 * g.nCells),
                   control = Oblique.StepControl(cfl = 1e6, maxStep = 0.1), callbacks = callbacks)
  fill!(integ.U, 0.0)
  integ.U[:, 1] .= u0[1]
  integ.U[:, 2] .= u0[2]
  Oblique.sync!(integ)
  return integ
end

# The running average of a steady field is the field, and of one growing
# linearly in time its value at the middle of the interval averaged over, from
# the first state at or after 'start'; the products' too.
@asfunction @testset "A running average" begin
  avg   = Oblique.RunningAverage([1, 2]; products = [(1, 2), (2, 2)])
  integ = averageStream(callbacks = (avg,))
  for _ = 1:7; Oblique.step!(integ); end
  A   = Oblique.average(avg)
  own = Oblique.ownedCells(integ.grid)
  @test maximum(abs, A[own, 1] .- 1.3) < 1e-15 && maximum(abs, A[own, 2] .+ 0.4) < 1e-15
  @test maximum(abs, A[own, 3] .+ 0.52) < 1e-15 && maximum(abs, A[own, 4] .- 0.16) < 1e-15
  @test avg.weight ≈ 0.7 rtol = 1e-14

  avg   = Oblique.RunningAverage([1]; start = 0.25)
  integ = averageStream(u0 = [0.0, 0.0], f = [2.0, 0.0], callbacks = (avg,))
  for _ = 1:10; Oblique.step!(integ); end
  @test maximum(abs, integ.U[own, 1] .- 2.0 * integ.t) < 1e-14
  @test avg.weight ≈ 1.0 - 0.3 rtol = 1e-13          # from the step reaching t = 0.3
  @test maximum(abs, Oblique.average(avg)[own, 1] .- 2.0 * (0.3 + 1.0) / 2) < 1e-14

  @test occursin("nothing to average", refusalOf(() -> Oblique.RunningAverage(Int[])))
  @test occursin("no time", refusalOf(() -> Oblique.average(Oblique.RunningAverage([1]))))
end

# A running average lives in the run's storage, a loop over the owned cells
# advancing it after each step: under 'MirrorExec' nothing it reads is the
# host's and its average and file are the host run's bit for bit; its loop body
# is admissible and allocates nothing, and on a 'Float32' state it widens the
# state to its 'Float64' sums, which no other body of the step does.
@asfunction @testset "A running average in the run's storage" begin
  dir = mktempdir()
  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  function lidAverage(exec, arena, d)
    g = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
    for s in (:left, :right, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall()); end
    avg = Oblique.RunningAverage([1, 2]; products = [(1, 1), (1, 2)], dir = d, interval = 4)
    integ = Oblique.init(problem, jacobi, g; ws = arena(200 * g.nCells), exec = exec,
                     control = Oblique.StepControl(cfl = 1.0), callbacks = (avg,))
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    for _ = 1:4; Oblique.step!(integ); end
    return integ, avg
  end
  bytes(d) = read(joinpath(d, "average4.obq"))

  serial, serialAvg = lidAverage(Oblique.SerialExec(), n -> Oblique.Workspace(n), joinpath(dir, "serial"))
  ex = Oblique.MirrorExec()
  mirror, mirrorAvg = lidAverage(ex, n -> Oblique.Workspace(Oblique.mirrorArena(n)), joinpath(dir, "mirror"))
  @test isempty(Oblique.onHost(ex.report))
  @test mirrorAvg.sums isa Oblique.MirrorArray && mirrorAvg.previous isa Oblique.MirrorArray
  @test Array(mirror.U) == serial.U
  @test Oblique.average(mirrorAvg) == Oblique.average(serialAvg)
  @test bytes(joinpath(dir, "mirror")) == bytes(joinpath(dir, "serial"))

  checked = Oblique.CheckedExec()
  lidAverage(checked, n -> Oblique.Workspace(n), nothing)
  @test Oblique.admissible(checked.report)
  @test isempty(checked.report.widened)

  checked = Oblique.CheckedExec()
  single, singleAvg = lidAverage(checked, n -> Oblique.Workspace(n; T = Float32), nothing)
  @test Oblique.admissible(checked.report)
  @test !isempty(checked.report.widened) && all(w -> startswith(w, "averages.jl"), checked.report.widened)
  @test eltype(singleAvg.sums) == Float64 && all(isfinite, Oblique.average(singleAvg))
end

# The average writes its own file beside a restart's, keyed by the cells, so a
# run stopped, written, read and continued averages as the uninterrupted one,
# its file byte for byte the same; serially, and across rank counts with Jacobi,
# whose decomposed run is serial's. A mesh that changes under it is refused.
@asfunction @testset "A running average continues from a restart" begin
  dir = mktempdir()
  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  function lidRun(g, d; average = true)
    haskey(g.boundaryGroup, :top) && Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
    for s in (:left, :right, :bottom)
      haskey(g.boundaryGroup, s) && Oblique.setBC!(g, s, Oblique.NoSlipWall())
    end
    avg = Oblique.RunningAverage([1, 2]; products = [(1, 1), (1, 2)], start = 0.1, dir = d, interval = 4)
    integ = Oblique.init(problem, jacobi, g; ws = Oblique.Workspace(200 * g.nCells),
                     control = Oblique.StepControl(cfl = 1.0),
                     callbacks = (avg, Oblique.Restart(d; interval = 4)))
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    return integ, avg
  end
  box() = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  run!(integ, n) = (for _ = 1:n; Oblique.step!(integ); end; integ)
  bytes(d, s) = read(joinpath(d, "average$(s).obq"))

  full, fullAvg = lidRun(box(), joinpath(dir, "full"))
  run!(full, 8)
  half, _ = lidRun(box(), joinpath(dir, "half"))
  run!(half, 4)
  cont, contAvg = lidRun(box(), joinpath(dir, "cont"))
  Oblique.readRestart!(cont, joinpath(dir, "half"), 4)
  Oblique.readAverage!(contAvg, cont, joinpath(dir, "half"), 4)
  run!(cont, 4)
  @test cont.U == full.U
  @test Oblique.average(contAvg) == Oblique.average(fullAvg)
  @test bytes(joinpath(dir, "cont"), 8) == bytes(joinpath(dir, "full"), 8)

  grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0]; nRanks = 2,
                                                              haloDepth = Oblique.haloDepth(problem, jacobi)))
  runs = Vector{Any}(undef, 2)
  Oblique.lockstep(world) do r
    runs[r] = lidRun(grids[r], joinpath(dir, "two"))
    run!(runs[r][1], 4)
  end
  @test length(Oblique.restartPieces(joinpath(dir, "two"), 4; prefix = "average")) == 2
  cont, contAvg = lidRun(box(), joinpath(dir, "fromTwo"))
  Oblique.readRestart!(cont, joinpath(dir, "two"), 4)
  Oblique.readAverage!(contAvg, cont, joinpath(dir, "two"), 4)
  run!(cont, 4)
  @test Oblique.average(contAvg) == Oblique.average(fullAvg)

  stale, staleAvg = lidRun(box(), joinpath(dir, "stale"))
  @test occursin("the run is at", refusalOf(() -> Oblique.readAverage!(staleAvg, stale, joinpath(dir, "half"), 4)))

  # A regrid changes the mesh under the average.
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4)
  ad   = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x, l) -> x[1] < 0.5),
                        minLevel = 3, maxLevel = 4, refineAbove = 0.5, coarsenBelow = 0.1, interval = 1)
  Oblique.setBC!(tree, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
  for s in (:left, :right, :bottom); Oblique.setBC!(tree, s, Oblique.NoSlipWall()); end
  treeRun = Oblique.init(problem, jacobi, tree; ws = Oblique.Workspace(400 * tree.nCells),
                     control = Oblique.StepControl(cfl = 1.0),
                     callbacks = (Oblique.Regrid(ad), Oblique.RunningAverage([1])))
  fill!(treeRun.U, 0.0)
  Oblique.sync!(treeRun)
  @test occursin("mesh changed", refusalOf(() -> run!(treeRun, 2)))
end
