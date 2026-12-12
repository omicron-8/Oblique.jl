# The integrator and its callbacks.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# The same tube built from its parts, the way a driver writes a run.
function frontDoorTube()
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4))
  space   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  grid    = Oblique.CartesianGrid([20, 6], [0.0, 0.0], [1.0, 0.3])
  for g in keys(grid.boundaryGroup); Oblique.setBC!(grid, g, Oblique.SlipWall()); end
  return Oblique.Problem(physics, space), grid
end

function frontDoorState!(integ)
  R = integ.physics.thermo.R
  for c = 1:integ.grid.nCells
    x = Oblique.cellCentroid(integ.grid, c)
    rho, P = x[1] < 0.5 ? (4.0, 4.0e5) : (1.0, 1.0e5)
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, rho, [0.0, 0.0],
                                      P / (rho * R), Oblique.SmallVec{0,Float64}(()))
  end
  Oblique.sync!(integ)
  return integ
end

# A tube run, synced and ready to step.
function tubeRun(; endPolicy = Oblique.MayOvershoot(), exec = Oblique.SerialExec(), callbacks = (),
                 startStep = 0, ws = nothing)
  problem, grid = frontDoorTube()
  ws = ws === nothing ? Oblique.Workspace(90 * max(grid.nCells, grid.nFaces)) : ws
  integ = Oblique.init(problem, Oblique.MUSCLHancock(), grid; ws = ws, exec = exec,
                   control = Oblique.StepControl(cfl = 0.4, endPolicy = endPolicy),
                   callbacks = callbacks, startStep = startStep)
  return frontDoorState!(integ)
end

@asfunction @testset "The integrator" begin
  T = 2.0e-4

  @testset "a callback counts its own actions" begin
    # 'n' is how many times this callback has acted before, which is what
    # numbers an output's files; it acts at the start and then once per interval.
    seen, counts = Float64[], Int[]
    integ = tubeRun(callbacks = (Oblique.Callback(Oblique.EveryTime(5.0e-5),
                                              (i, n) -> (push!(seen, i.t); push!(counts, n))),))
    Oblique.solve!(integ, T)
    @test counts == 0:length(counts) - 1 && length(counts) > 3
    @test seen[1] == 0.0 && issorted(seen) && seen[end] == integ.t
  end

  @testset "two solves are one solve" begin
    # Whole steps: stopping at T/2 and going on takes the steps one solve takes.
    i1 = tubeRun()
    Oblique.solve!(i1, T)
    i2 = tubeRun()
    Oblique.solve!(i2, T / 2)
    @test i2.t >= T / 2 && i2.t < T
    Oblique.solve!(i2, T)
    @test i2.t == i1.t && i2.step == i1.step && i2.U == i1.U
  end

  @testset "a step counts on from startStep, and EveryStep reads the count" begin
    steps = Int[]
    integ = tubeRun(startStep = 3,
                    callbacks = (Oblique.Callback(Oblique.EveryStep(2), (i, n) -> push!(steps, i.step)),))
    for _ = 1:5
      Oblique.step!(integ)
    end
    @test integ.step == 8 && steps == [4, 6, 8]
    @test integ.t > 0 && integ.dt > 0
  end

  @testset "a callback acts on an empty arena, synced when it asks to be" begin
    synced, cursors = Bool[], Int[]
    check(i, n) = (V = copy(i.V); Oblique.sync!(i); push!(synced, i.V == V);
                push!(cursors, i.data.ws.cursor))
    integ = tubeRun(callbacks = (Oblique.Callback(Oblique.EveryStep(1), check),))
    Oblique.solve!(integ, T)
    @test !isempty(synced) && all(synced) && all(==(0), cursors)
  end

  @testset "AtEnd acts once, on the final synced state" begin
    ends = Float64[]
    integ = tubeRun(endPolicy = Oblique.LandOnEnd(),
                    callbacks = (Oblique.Callback(Oblique.AtEnd(), (i, n) -> push!(ends, i.t)),))
    Oblique.solve!(integ, T)
    @test ends == [T]                             # LandOnEnd: the last step lands on T
    V = copy(integ.V); Oblique.sync!(integ)
    @test integ.V == V
  end

  @testset "a run binds its backend to its grid" begin
    # 'MirrorExec()' names a storage and holds no mesh. The run gives it the
    # grid's copy, and the report the driver holds records the run: nothing a
    # loop read was the host's, and the state is the host run's bit for bit.
    iH = tubeRun()
    Oblique.solve!(iH, T)

    ex = Oblique.MirrorExec()
    @test ex.device === nothing
    problem, g = frontDoorTube()
    n = 90 * max(g.nCells, g.nFaces)
    integ = Oblique.init(problem, Oblique.MUSCLHancock(), g; ws = Oblique.Workspace(Oblique.mirrorArena(n)),
                     control = Oblique.StepControl(cfl = 0.4), exec = ex)
    @test g.device !== nothing && g.device.owner isa Oblique.MirrorOwner
    copyto!(integ.U, frontDoorState!(tubeRun()).U)
    Oblique.sync!(integ)
    Oblique.solve!(integ, T)
    @test isempty(Oblique.onHost(ex.report))
    @test Array(integ.U) == iH.U
    @test Oblique.bindDevice(Oblique.SerialExec(), g) === Oblique.SerialExec()
  end

  @testset "Restart writes after every n-th step and after the last" begin
    mktempdir() do dir
      integ = tubeRun(callbacks = (Oblique.Restart(dir; interval = 4),))
      Oblique.solve!(integ, T)
      n = integ.step
      written = sort([parse(Int, m.captures[1])
                      for m in (match(r"^restart(\d+)\.obq$", f) for f in readdir(dir))
                      if m !== nothing])
      expected = collect(4:4:n)
      n % 4 == 0 || push!(expected, n)
      @test written == expected
    end
  end
end

@asfunction @testset "A diffusion run regrids" begin
  # A diffusion problem's stable step depends on the mesh alone. It used to be
  # computed once above the loop, which is why a diffusion run could not regrid;
  # the integrator computes it once per mesh.
  model = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
  blob(x) = 1.0 + exp(-((x[1] - 0.5)^2 + (x[2] - 0.5)^2) / 0.005)
  for (scheme, Fo) in ((Oblique.EulerExplicit(), 0.4), (Oblique.ImplicitEuler(Oblique.DirectLU()), 4.0))
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 6)
    for g in keys(grid.boundaryGroup); Oblique.setBC!(grid, g, Oblique.Zerograd()); end
    ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.U, :, 1)),
                        minLevel = 3, maxLevel = 6, interval = 1)
    # Before the regrid, so each step is recorded with the mesh it ran on.
    finest(g) = maximum(g.cellLevel[c] for c = 1:g.nInteriorCells)
    levels, dts = Int[], Float64[]
    record(i, n) = (push!(levels, finest(i.grid)); push!(dts, i.dt); nothing)
    data = Oblique.init(Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV()), scheme, grid;
                    ws = Oblique.Workspace(80 * max(grid.nCells, grid.nFaces)),
                    control = Oblique.StepControl(fo = Fo),
                    callbacks = (Oblique.Callback(Oblique.EveryStep(1), record; sync = false),
                                 Oblique.Regrid(ad)))
    for c = 1:grid.nCells
      data.U[c, 1] = blob(Oblique.cellCentroid(grid, c))
    end
    Oblique.sync!(data)
    heat() = sum(data.U[c, 1] * Oblique.cellVolume(grid, c) for c = 1:grid.nCells if Oblique.isOwned(grid, c))
    h0 = heat()

    for _ = 1:8
      Oblique.step!(data)
    end

    # The finest level moved, and the step with it: a quarter per level, exactly.
    @test length(unique(levels)) > 1
    @test all(dts[k] * 4.0^levels[k] == dts[1] * 4.0^levels[1] for k in eachindex(dts))
    @test all(isfinite, data.U)
    @test abs(heat() - h0) / h0 < 1.0e-12           # insulated, through every remap
  end
end

@asfunction @testset "The front door" begin
  T = 2.0e-4

  @testset "a run reports what its linear solve cost" begin
    # The count is recorded on the operator the first implicit step builds. A
    # run answers for its cache, so a run not yet stepped and a scheme that
    # solves no system answer zero rather than failing.
    model = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
    g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [0.6, 0.5])
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
    problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
    function run(scheme, fo)
      integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(40 * g.nCells),
                       control = Oblique.StepControl(fo = fo))
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 1] = 20.0 + 60.0 * exp(-((x[1] - 0.3)^2 + (x[2] - 0.25)^2) / 0.01)
      end
      Oblique.sync!(integ)
      return integ
    end

    explicit = run(Oblique.EulerExplicit(), 0.2)
    Oblique.step!(explicit)
    @test Oblique.solverIterations(explicit) == 0

    krylov = run(Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                tol = 1.0e-10)), 8.0)
    @test Oblique.solverIterations(krylov) == 0
    Oblique.step!(krylov)
    @test Oblique.solverIterations(krylov) > 0
    @test Oblique.solverIterations(krylov) == Oblique.solverIterations(krylov.data.cache.operator)

    direct = run(Oblique.ImplicitEuler(Oblique.DirectLU()), 8.0)
    Oblique.step!(direct)
    @test Oblique.solverIterations(direct) == 0
  end

  @testset "a run takes its problem in the workspace's float type" begin
    # The driver's numbers are Float64; the run's are the workspace's.
    problem, g = frontDoorTube()
    run(F) = frontDoorState!(Oblique.init(problem, Oblique.MUSCLHancock(), g;
                                      ws = Oblique.Workspace(90 * max(g.nCells, g.nFaces); T = F),
                                      control = Oblique.StepControl(cfl = 0.4)))
    single, double = run(Float32), run(Float64)
    @test single.physics.thermo isa Oblique.IdealGas{Float32}
    @test double.problem === problem
    @test Oblique.withFloatType(Float64, problem) === problem
    Oblique.solve!(single, T)
    Oblique.solve!(double, T)
    @test eltype(single.U) == Float32 && eltype(single.V) == Float32
    @test single.step == double.step
    own = [c for c = 1:g.nCells if Oblique.isOwned(g, c)]
    for k = 1:size(double.U, 2)
      scale = maximum(abs, double.U[own, k])
      @test maximum(abs.(single.U[own, k] .- double.U[own, k])) <= 1.0e-5 * scale
    end
  end

  @testset "a restart continues the run it was written from" begin
    mktempdir() do dir
      problem = frontDoorTube()[1]
      run(g) = Oblique.init(problem, Oblique.MUSCLHancock(), g;
                        ws = Oblique.Workspace(90 * max(g.nCells, g.nFaces)),
                        control = Oblique.StepControl(cfl = 0.4))
      whole = frontDoorState!(run(frontDoorTube()[2]))
      Oblique.solve!(whole, T)

      first = frontDoorState!(run(frontDoorTube()[2]))
      Oblique.solve!(first, T / 2)
      Oblique.writeRestart(first, dir)

      again = run(frontDoorTube()[2])
      Oblique.readRestart!(again, dir, first.step)
      @test again.t == first.t && again.step == first.step
      Oblique.solve!(again, T)
      # Owned cells: a corner ghost is filled by no condition and never read.
      own = [c for c = 1:whole.grid.nCells if Oblique.isOwned(whole.grid, c)]
      @test again.U[own, :] == whole.U[own, :] && again.step == whole.step
    end
  end
end

# The convective step is each cell's faces' sum of its fastest waves,
# 2 V / sum_f A_f s_f, so a first-order step's limit is a CFL number near 1 in
# every dimension: in 1D it is dx/(|u| + c), the one-direction step it replaced,
# bit for bit; on the box 1/sum_d (|u_d| + c)/h_d; on a block mesh of the box the
# box's to round-off; and on a cut tree the uncut tree's, bit for bit, the step
# state redistribution earns.
@asfunction @testset "The convective step is the faces' sum of the fastest waves" begin
  function flowOn(g, D)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    integ = testRun(eulerProblem(D), Oblique.MUSCLHancock(), g; cfl = 0.5)
    for c = 1:g.nCells
      x   = Oblique.cellCentroid(g, c)
      vel = [d == 1 ? 60.0 * sin(3 * x[min(2, D)]) : d == 2 ? -40.0 * cos(2 * x[1]) : 20.0 for d = 1:D]
      Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, 1.2 + 0.1 * sin(5 * x[1]), vel,
                                     300.0 + 20.0 * cos(4 * x[1]), Float64[])
    end
    Oblique.sync!(integ)
    return integ
  end
  sound(integ, c) = (L = Oblique.layout(integ.physics);
                     Oblique.soundSpeed(TEST_GAS; rho = integ.U[c, L.irho], p = integ.V[c, L.iP],
                                    T = integ.V[c, L.iT], Y = SV{0,Float64}(())))
  own(g) = findall(Oblique.ownedFlags(g))

  one = flowOn(Oblique.CartesianGrid([40], [0.0], [1.0]), 1)
  L1  = Oblique.layout(one.physics)
  before = 0.5 * minimum(0.025 / (sqrt(one.V[c, L1.iu2]) + sound(one, c)) for c in own(one.grid))
  @test Oblique.stableTimeStep(one.problem, one) == before

  for (N, D) in (([20, 16], 2), ([10, 8, 6], 3))
    box = flowOn(Oblique.CartesianGrid(N, zeros(D), ones(D)), D)
    L   = Oblique.layout(box.physics)
    h   = 1 ./ N
    closed = 0.5 * minimum(1 / sum((abs(box.V[c, L.iu[d]]) + sound(box, c)) / h[d] for d = 1:D)
                           for c in own(box.grid))
    @test isapprox(Oblique.stableTimeStep(box.problem, box), closed; rtol = 1e-14)
  end

  blocks = Oblique.UnstructGrid(Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0],
                                          [Oblique.MeshBlock((1, 2, 3, 4), (12, 10))]))
  onBlocks = flowOn(blocks, 2)
  onBox    = flowOn(Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]), 2)
  @test isapprox(Oblique.stableTimeStep(onBlocks.problem, onBlocks),
                 Oblique.stableTimeStep(onBox.problem, onBox); rtol = 1e-13)

  cut = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(cut, Oblique.Sphere([0.5, 0.5], 0.21; tag = 1); names = Dict(Int8(1) => :body))
  onCut = flowOn(cut, 2)
  L2    = Oblique.layout(onCut.physics)
  mesh  = Oblique.gridView(cut)
  cells = [c for c in own(cut) if Oblique.isCutCell(cut, c)]
  @test length(cells) > 20
  worst = maximum(cells) do c
    whole = 1 / sum((abs(onCut.V[c, L2.iu[d]]) + sound(onCut, c)) * 32 for d = 1:2)
    abs(Oblique.cellConvectiveStep(onCut.physics, mesh, c, Oblique.loadState(onCut.U, c, onCut.physics)) /
        whole - 1)
  end
  @test worst < 1e-14
end
