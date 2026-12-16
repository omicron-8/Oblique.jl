# The split step, 'Strang': half a step of the reaction cell by cell around
# the inner scheme's step. Without a reaction the inner scheme bit for bit; a
# uniform box each half a constant-volume reactor; second order in time; mass, energy
# and each element conserved; no chemical limit on the step; decomposed,
# restarted and regridded; admissible; what it refuses.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const SPLIT_MECH = Oblique.readCantera(LI_MECHANISM)
const SPLIT_AIR  = Oblique.composition(SPLIT_MECH; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])

# A box of Li et al.'s hydrogen and air at one pressure, its temperature
# 'Tof(x)', its velocity 'vel', on 'grid' with slip walls where it is not
# periodic, under 'scheme'.
function splitRun(scheme, grid; Tof = x -> 1000.0 + 1000.0 * exp(-sum(abs2, x .- 0.005) / 0.002^2),
                  vel = zeros(length(Oblique.cellCentroid(grid, 1))), source = Oblique.Kinetics(SPLIT_MECH),
                  exec = Oblique.SerialExec(), T = Float64, arena = k -> Oblique.Workspace(k; T = T),
                  control = Oblique.StepControl(cfl = 0.4), callbacks = (), space = nothing)
  D = length(vel)
  gas = Oblique.IdealGasMixture(SPLIT_MECH)
  physics = Oblique.Euler(dim = D, thermo = gas, source = source)
  sp = space !== nothing ? space :
       Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                        gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = Oblique.PrimitiveVars())
  for g in keys(grid.boundaryGroup)
    grid.boundaryGroup[g].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(grid, g, Oblique.SlipWall())
  end
  integ = Oblique.init(Oblique.Problem(physics, sp), scheme, grid; exec = exec, ws = arena(2000 * max(grid.nCells, grid.nFaces)),
                   control = control, callbacks = callbacks)
  U0 = zeros(T, size(integ.U)...)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    Tc = Tof(x)
    rho = 101325.0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(SPLIT_AIR))) * Tc)
    Oblique.setConservedFromPrimitive!(physics, U0, c, rho, vel, Tc, SPLIT_AIR)
  end
  copyto!(integ.U, U0)
  Oblique.sync!(integ)
  return integ
end

splitBox(n = 12) = Oblique.CartesianGrid([n, n], [0.0, 0.0], [0.01, 0.01])

# ---------------------------------------------------------------------------
# Without a reaction the split step is its inner scheme bit for bit on every
# owned cell. A uniform periodic box is a constant-volume reactor whose flow
# step changes nothing, forward Euler's update adding a zero, so each of its
# halves is the constant-volume reactor integrated over half a step from the temperature
# its energy gives, its substep carried on: bit for bit, through its ignition.
# The step is the flow's alone, where the explicit route's falls to the
# chemistry's as the radicals grow (2e-8 s against the flow's 1.7e-7 within 40
# steps of a hot kernel).
@asfunction @testset "The split step's halves" begin
  plain = splitRun(Oblique.SSPRK3(), splitBox(); source = Oblique.NoSource())
  split = splitRun(Oblique.Strang(Oblique.SSPRK3()), splitBox(); source = Oblique.NoSource())
  for _ = 1:6
    Oblique.step!(plain)
    Oblique.step!(split)
  end
  cells = Oblique.ownedCells(plain.grid)
  @test plain.U[cells, :] == split.U[cells, :]

  uniform = Oblique.CartesianGrid([4], [0.0], [0.01]; periodic = (true,))
  run = splitRun(Oblique.Strang(Oblique.EulerExplicit()), uniform; Tof = x -> 1200.0, vel = [0.0],
                 control = Oblique.StepControl(cfl = 0.4, maxStep = 1e-6),
                 space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CellStates(),
                                          gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  gas, W = run.problem.physics.thermo, Oblique.Kinetics(SPLIT_MECH).molarMass
  L = Oblique.layout(run.problem.physics)
  c = first(Oblique.ownedCells(uniform))
  rho, E = run.U[c, L.irho], run.U[c, L.irhoEt]
  rc = Oblique.Reactor(Oblique.Kinetics(SPLIT_MECH).table, gas, zeros(length(W)), zeros(length(W)))
  method = Oblique.Rodas5P()
  M = length(W) + 1
  w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, M)), M)
  rY = run.U[c, L.irhoY]
  h = 0.0
  for _ = 1:60
    Oblique.step!(run)
    half = run.dt / 2
    for _ = 1:2
      Ys = Oblique.SmallVec(Tuple(rY ./ rho))
      y = [rY ./ W; Oblique.temperatureFromE(gas; e = E / rho, Y = Ys)]
      h = Oblique.stiffIntegrate!(y, method, rc, half, h > 0 ? h : half, w).step
      rY = y[1:end-1] .* W
    end
  end
  @test run.U[c, L.irhoY] == rY
  @test run.U[c, L.irhoEt] == E
  Oblique.sync!(run)
  @test run.V[c, L.iT] > 2000.0

  split = splitRun(Oblique.Strang(Oblique.SSPRK3()), splitBox())
  explicit = splitRun(Oblique.SSPRK3(), splitBox())
  for _ = 1:40
    Oblique.step!(split)
    Oblique.step!(explicit)
  end
  @test split.dt > 4 * explicit.dt
end

# ---------------------------------------------------------------------------
# Second order in time: a smooth wave of temperature, 1100 K to 1150 K,
# carried at 100 m/s across a periodic line of 32 cells while it starts to
# react, to 2e-5 s at steps of 4e-7 s to 1e-7 s, against a step of 1.25e-8 s;
# halving the step quarters the error (ratios measured 4.6 and 4.7, and 3.9
# from 1e-7 to 5e-8).
@asfunction @testset "Second order in time" begin
  wave(x) = 1125.0 + 25.0 * sin(2pi * x[1] / 0.01)
  function at(dt)
    grid = Oblique.CartesianGrid([32], [0.0], [0.01]; periodic = (true,))
    run = splitRun(Oblique.Strang(Oblique.SSPRK3(); integrator = Oblique.Rodas5P(rtol = 1e-11, atol = 1e-16)), grid;
                   Tof = wave, vel = [100.0],
                   control = Oblique.StepControl(cfl = 100.0, maxStep = dt, endPolicy = Oblique.LandOnEnd()),
                   space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                                            gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                                            reconstructVars = Oblique.PrimitiveVars()))
    Oblique.solve!(run, 2e-5)
    L = Oblique.layout(run.problem.physics)
    return run.U[Oblique.ownedCells(grid), L.irhoY]
  end
  ref = at(1.25e-8)
  errs = [maximum(abs.(at(dt) .- ref)) for dt in (4e-7, 2e-7, 1e-7)]
  @test errs[1] / errs[2] > 3.5 && errs[2] / errs[3] > 3.5
end

# ---------------------------------------------------------------------------
# A closed box with a hot kernel conserves its mass, energy and each element
# to round-off through the split step, the energy untouched by the reaction's
# halves.
@asfunction @testset "Conserved in a closed box" begin
  run = splitRun(Oblique.Strang(Oblique.SSPRK3()), splitBox())
  L = Oblique.layout(run.problem.physics)
  W = Oblique.Kinetics(SPLIT_MECH).molarMass
  cells = Oblique.ownedCells(run.grid)
  totals(U) = (sum(U[cells, L.irho]), sum(U[cells, L.irhoEt]),
               SPLIT_MECH.atoms' * vec(sum(U[cells, L.irhoY] ./ W', dims = 1)))
  m0, E0, el0 = totals(run.U)
  for _ = 1:30
    Oblique.step!(run)
  end
  m, E, el = totals(run.U)
  @test abs(m / m0 - 1) <= 1e-14 && abs(E / E0 - 1) <= 1e-14
  @test maximum(abs.(el .- el0)) <= 1e-14 * maximum(el0)
  @test maximum(run.V[cells, L.iT]) > maximum(splitRun(Oblique.SSPRK3(), splitBox(); source = Oblique.NoSource()).V[cells, L.iT])
end

# ---------------------------------------------------------------------------
# Decomposed on two ranks a hot box is the one-rank run bit for bit. Stopped,
# written and continued it is the uninterrupted run bit for bit, the cells'
# substeps in the file; a file without them, a run's before its first step,
# names none. A regrid starts every cell's substep afresh.
@asfunction @testset "Decomposed, restarted and regridded" begin
  scheme = Oblique.Strang(Oblique.SSPRK3())
  dec(nRanks) = Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [0.01, 0.01]; nRanks = nRanks, procs = (nRanks, 1),
                                           haloDepth = 2)
  one = splitRun(scheme, Oblique.partitionedGrid(dec(1), 0))
  for _ = 1:8
    Oblique.step!(one)
  end
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  grids, world = Oblique.loopbackGrids(dec(2))
  runs = Vector{Any}(undef, 2)
  Oblique.lockstep(world) do r
    runs[r] = splitRun(scheme, grids[r])
    for _ = 1:8
      Oblique.step!(runs[r])
    end
  end
  @test all(runs[r].U[c, :] == ref[Oblique.globalCellId(g, c)] for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))

  dir = mktempdir()
  half = splitRun(scheme, splitBox())
  Oblique.writeRestart(half, dir)
  @test isempty(Oblique.schemeState(half.data.cache, half.grid).cells)
  for _ = 1:5
    Oblique.step!(half)
  end
  Oblique.writeRestart(half, dir)
  whole = splitRun(scheme, splitBox())
  for _ = 1:10
    Oblique.step!(whole)
  end
  again = splitRun(scheme, splitBox())
  Oblique.readRestart!(again, dir, 5)
  @test again.data.cache.substep == half.data.cache.substep
  for _ = 1:5
    Oblique.step!(again)
  end
  cells = Oblique.ownedCells(whole.grid)
  @test again.U[cells, :] == whole.U[cells, :]

  tree = Oblique.OctreeGrid([0.0, 0.0], [0.01, 0.01]; level = 3, maxLevel = 4)
  iT = Oblique.layout(Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(SPLIT_MECH))).iT
  adaptation = Oblique.Adaptation(criterion = Oblique.JumpCriterion(s -> view(s.V, :, iT)),
                              interval = 2, refineAbove = 0.2, coarsenBelow = 0.05, maxLevel = 4)
  run = splitRun(scheme, tree)
  for _ = 1:2
    Oblique.step!(run)
  end
  @test any(!iszero, run.data.cache.substep)
  n = run.grid.nCells
  Oblique.regrid!(run, adaptation)
  @test run.grid.nCells != n && length(run.data.cache.substep) == run.grid.nCells
  @test all(iszero, run.data.cache.substep) && !run.data.cache.stepped
  Oblique.step!(run)
  @test all(isfinite, run.U) && any(!iszero, run.data.cache.substep)
end

# ---------------------------------------------------------------------------
# The reaction shared across ranks. A hot kernel in one rank's part of a box
# ten centimetres wide costs that rank three times the substeps of another, so
# under 'ShareCells' the ranks above the mean send cells to those below each
# half, the step before the last among them. Every owned cell, its last
# substep and the substeps it took are serial's bit for bit, at two and three
# ranks, and under 'KeepCells', which moves nothing. How the ranks share is
# left out of a restart's signature.
@asfunction @testset "The reaction shared across ranks" begin
  hot(x) = 1000.0 + 1200.0 * exp(-sum(abs2, x .- [0.02, 0.05]) / 0.02^2)
  dec(nRanks) = Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [0.1, 0.1]; nRanks = nRanks, procs = (nRanks, 1),
                                               haloDepth = 2)
  cellState(run, c) = (run.U[c, :], run.data.cache.substep[c], run.data.cache.firstCost[c], run.data.cache.secondCost[c])
  one = splitRun(Oblique.Strang(Oblique.SSPRK3()), Oblique.partitionedGrid(dec(1), 0); Tof = hot)
  for _ = 1:8
    Oblique.step!(one)
  end
  ref = Dict(Oblique.globalCellId(one.grid, c) => cellState(one, c) for c in Oblique.ownedCells(one.grid))
  @test maximum(one.data.cache.secondCost) >= 3
  for (nRanks, sharing) in ((2, Oblique.ShareCells()), (3, Oblique.ShareCells(tolerance = 0.0)), (2, Oblique.KeepCells()))
    grids, world = Oblique.loopbackGrids(dec(nRanks))
    runs, moved = Vector{Any}(undef, nRanks), zeros(Int, nRanks)
    Oblique.lockstep(world) do r
      runs[r] = splitRun(Oblique.Strang(Oblique.SSPRK3(); sharing = sharing), grids[r]; Tof = hot)
      for _ = 1:7
        Oblique.step!(runs[r])
      end
      share = Oblique.shareCells(sharing, grids[r], runs[r].data.cache.firstCost)
      moved[r] = share === nothing ? 0 : Oblique.nSent(share)
      Oblique.step!(runs[r])
    end
    @test all(cellState(runs[r], c) == ref[Oblique.globalCellId(g, c)] for (r, g) in enumerate(grids)
              for c in Oblique.ownedCells(g))
    @test (sum(moved) > 0) == (sharing isa Oblique.ShareCells)
  end
  @test Oblique.Strang(Oblique.SSPRK3()).sharing == Oblique.ShareCells()
  @test Oblique.stableName(Oblique.Strang(Oblique.SSPRK3(); sharing = Oblique.KeepCells())) == "Strang{SSPRK3,Rodas5P}"
end

# ---------------------------------------------------------------------------
# The split step could run on a device: its reaction's loop body and the inner
# scheme's admissible in Float32 under 'CheckedExec', nothing on the host under
# 'MirrorExec', serial's run. What it refuses: a source other than a
# mechanism's kinetics, which stays in the stages, and an inner scheme's own
# refusals.
@asfunction @testset "Admissible, and what it refuses" begin
  checked = Oblique.CheckedExec()
  run = splitRun(Oblique.Strang(Oblique.SSPRK3(); integrator = Oblique.Rodas5P(rtol = 1e-4, atol = 1e-8)), splitBox(8);
                 exec = checked, T = Float32)
  for _ = 1:2
    Oblique.step!(run)
  end
  rep = checked.report
  @test eltype(run.U) === Float32 && all(isfinite, run.U)
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
  @test isempty(rep.widened) && isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
  serial = splitRun(Oblique.Strang(Oblique.SSPRK3()), splitBox(8))
  ex = Oblique.MirrorExec()
  mirror = splitRun(Oblique.Strang(Oblique.SSPRK3()), splitBox(8); exec = ex, arena = k -> Oblique.Workspace(Oblique.mirrorArena(k)))
  for _ = 1:2
    Oblique.step!(serial)
    Oblique.step!(mirror)
  end
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U

  one = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
  physics = Oblique.Euler(dim = 1, nScalars = 1, thermo = one, source = Oblique.OneStepReaction(A = 1.0e6, Ta = 1.0e4))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CellStates(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  grid = Oblique.CartesianGrid([8], [0.0], [1.0]; periodic = (true,))
  @test occursin("stays in the stages", refusalOf(() -> testRun(Oblique.Problem(physics, space), Oblique.Strang(Oblique.SSPRK3()), grid)))
  @test occursin("MUSCLHancock", refusalOf(() -> splitRun(Oblique.Strang(Oblique.MUSCLHancock()), splitBox(4);
                                                         space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(),
                                                                                  reconstruction = Oblique.CellStates(),
                                                                                  gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))))
  sig = Oblique.equationSignature(run.problem, Oblique.Strang(Oblique.SSPRK3()), Float64, 2)
  @test occursin("Strang{SSPRK3,Rodas5P}", sig)
end
