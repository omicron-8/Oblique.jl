# The double flux: each cell's gas frozen over a step, every face flux formed in
# each side's frozen gas, the cells beside a shock conservative, and the energy
# restored at the step's end. Contacts between unlike gases held under every
# flux, a gas of one heat capacity left as it was, shocks, tubes, a nozzle and a
# detonation within their errors, on every mesh, decomposed, restarted and on a
# device, and what it refuses.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const DF_FLUXES = (Oblique.RoeFlux(), Oblique.HLLCFlux(), Oblique.HLLCLMFlux(), Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(),
                   Oblique.RusanovFlux(), Oblique.CentralUpwindFlux())

# The message an error raises, or "" if none.
doubleFluxMessage(f) = try (f(); "") catch e; sprint(showerror, e) end

# ---------------------------------------------------------------------------
# Argon at 300 K against nitrogen at 1200 K at one pressure, moving at 100 m/s
# across a periodic line: a conservative scheme disturbs the pressure 10% to
# 24% and the velocity 18% to 49% under every flux, first order and second; the
# double flux keeps both to round-off, and nitrogen at two temperatures alike:
# every flux at second order here, Roe's and HLLC at first.
# The total energy is its price, 9.2% of the internal energy lost in one
# crossing at first order on 100 cells, 3.1% at second, falling with the mesh
# (7.4% and 1.9% at 200). Nitrogen at 1000 K would sit on its fits'
# breakpoint, whose two ranges overlap by 2e-4 K, so an energy taken back to a
# temperature there has two roots: a face state with a trace of argon found the
# other, a pressure 2e-7 off. The contacts are kept off it.
@asfunction @testset "A contact between unlike gases keeps its pressure" begin
  mech = Oblique.readCantera(H2O2_MECH)
  gas  = Oblique.IdealGasMixture(mech)
  Yar, Yn2 = Oblique.composition(mech; X = ["AR" => 1.0]), Oblique.composition(mech; X = ["N2" => 1.0])
  first  = (Oblique.CellStates(), Oblique.ConservedVars(), Oblique.EulerExplicit())
  second = (Oblique.VanLeer(), Oblique.PrimitiveVars(), Oblique.SSPRK2())
  df = Oblique.DoubleFlux()
  for flux in DF_FLUXES, order in (first, second)
    order === first && !(flux isa Oblique.RoeFlux || flux isa Oblique.HLLCFlux) && continue
    dp, du, dE = movingContact(gas, (Yn2, 1200.0), (Yar, 300.0), flux, order...; doubleFlux = df)
    @test (nameof(typeof(flux)), dp <= 1e-13 && du <= 1e-13) == (nameof(typeof(flux)), true)
    @test -0.15 < dE < -0.01
  end
  dp, du, _ = movingContact(gas, (Yn2, 1200.0), (Yar, 300.0), Oblique.HLLCFlux(), second...)
  @test dp > 0.05 && du > 0.1
  dp, du, _ = movingContact(gas, (Yn2, 1200.0), (Yn2, 300.0), Oblique.HLLCFlux(), second...; doubleFlux = df)
  @test dp <= 1e-13 && du <= 1e-13
  _, _, coarse = movingContact(gas, (Yn2, 1200.0), (Yar, 300.0), Oblique.HLLCFlux(), second...; doubleFlux = df)
  _, _, fine   = movingContact(gas, (Yn2, 1200.0), (Yar, 300.0), Oblique.HLLCFlux(), second...; doubleFlux = df, n = 200)
  @test abs(fine) < abs(coarse) / 1.4
end

# ---------------------------------------------------------------------------
# The one-step gas, its burnt gas of another heat capacity, at a contact: the
# conservative scheme disturbs the pressure 10%, the double flux keeps it to
# round-off. KEEP's flux on a smooth wave of composition and temperature, the
# argon touching zero: the conservative 9e-5 of the pressure, the double flux
# round-off, the clamp of the argon's partial density kept at the cell's frozen
# pressure (at fixed energy it moved the pressure 3e-10 at the first clamp and
# 6e-7 over the crossing).
@asfunction @testset "The one-step gas and a smooth wave" begin
  one = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Cp_b = 1400.0, gamma_b = 1.25, Q = 0.0)
  for order in ((Oblique.CellStates(), Oblique.ConservedVars(), Oblique.EulerExplicit()),
                (Oblique.VanLeer(), Oblique.PrimitiveVars(), Oblique.SSPRK2()))
    dp, _, _ = movingContact(one, ([1.0], 1500.0), ([0.0], 300.0), Oblique.HLLCFlux(), order...; nScalars = 1)
    @test dp > 0.05
    dp, du, _ = movingContact(one, ([1.0], 1500.0), ([0.0], 300.0), Oblique.HLLCFlux(), order...; nScalars = 1,
                              doubleFlux = Oblique.DoubleFlux())
    @test dp <= 1e-13 && du <= 1e-13
  end
  mech = Oblique.readCantera(H2O2_MECH)
  gas  = Oblique.IdealGasMixture(mech)
  Yar, Yn2 = Oblique.composition(mech; X = ["AR" => 1.0]), Oblique.composition(mech; X = ["N2" => 1.0])
  smooth(x) = (s = 0.5 + 0.5 * sin(2pi * x); (s .* Yar .+ (1 - s) .* Yn2, 300.0 * s + 900.0 * (1 - s)))
  keep = (Oblique.KEEPFlux(), Oblique.CellStates(), Oblique.PrimitiveVars(), Oblique.SSPRK3())
  dp, _, _ = movingContact(gas, smooth, nothing, keep...)
  @test dp > 1e-5
  dp, du, dE = movingContact(gas, smooth, nothing, keep...; doubleFlux = Oblique.DoubleFlux())
  @test dp <= 1e-12 && du <= 1e-12
  @test abs(dE) < 1e-4
end

# ---------------------------------------------------------------------------
# On a gas of one heat capacity each cell's frozen gas is the gas, so the double
# flux is the conservative scheme: Sod's tube agrees to round-off with it, the
# shock's cells marked or not.
@asfunction @testset "A gas of one heat capacity is left as it was" begin
  function sod(df)
    physics = Oblique.Euler(dim = 1, thermo = TEST_GAS)
    grid = Oblique.CartesianGrid([100], [0.0], [1.0])
    Oblique.setBC!(grid, :left, Oblique.Zerograd())
    Oblique.setBC!(grid, :right, Oblique.Zerograd())
    space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                             doubleFlux = df)
    integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK2(), grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
    for c = 1:grid.nCells
      left = Oblique.cellCentroid(grid, c)[1] < 0.5
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, left ? 1.0 : 0.125, [0.0],
                                     (left ? 1.0e5 : 1.0e4) / ((left ? 1.0 : 0.125) * TEST_GAS.R), Float64[])
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 5.0e-4)
    return integ.U
  end
  ref = sod(Oblique.NoDoubleFlux())
  for df in (Oblique.DoubleFlux(), Oblique.DoubleFlux(jump = Inf))
    @test maximum(abs.(sod(df) .- ref) ./ maximum(abs.(ref), dims = 1)) <= 1e-12
  end
end

# ---------------------------------------------------------------------------
# Across a shock in a thermally perfect gas the two cells' frozen gases differ,
# and so do their fluxes: the double flux everywhere stands a Mach 4 shock in
# air at 1500 K 0.64 cells from its place under HLLC and 0.82 under Roe's flux,
# its states 1.3% and 1.6% off, still moving. The cells beside a shock, a face
# whose pressure jumps by more than a tenth of the lower, take the gas's own
# flux and keep their energy: the shock is then the conservative scheme's, held
# in place to round-off, at any jump from 0.02 to 0.5.
@asfunction @testset "A standing shock, conservative beside it" begin
  mech = Oblique.readCantera(AIR9_PATH)
  gas  = Oblique.IdealGasMixture(mech)
  Y    = Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])
  hllc = (Oblique.HLLCFlux(), Oblique.VanLeer(), Oblique.MUSCLHancock(), (1000, 2000))
  states, place = standingShock(gas, Y, hllc...; vars = Oblique.PrimitiveVars(), doubleFlux = Oblique.DoubleFlux())
  @test states <= 1e-14 && abs(place[1]) <= 1e-12 && abs(place[2]) <= 1e-12
  states, place = standingShock(gas, Y, hllc...; vars = Oblique.PrimitiveVars(), doubleFlux = Oblique.DoubleFlux(jump = Inf))
  @test states > 1e-3 && abs(place[1]) > 0.1
  roe = (Oblique.RoeFlux(), Oblique.CellStates(), Oblique.EulerExplicit(), (1000,))
  plain, at = standingShock(gas, Y, roe...)
  states, place = standingShock(gas, Y, roe...; doubleFlux = Oblique.DoubleFlux())
  @test abs(states - plain) <= 1e-12 && abs(place[1] - at[1]) <= 1e-8
end

# ---------------------------------------------------------------------------
# The thermally perfect gas's shock tubes and nozzle are within their errors
# under the double flux: hot air and hydrogen driving air against the exact solution of a
# thermally perfect gas, and the nozzle of hot air from its reservoir against
# its exact flow.
@asfunction @testset "Tubes and a nozzle within their errors" begin
  air9 = Oblique.readCantera(AIR9_PATH)
  hot  = Oblique.IdealGasMixture(air9)
  Yair = Oblique.composition(air9; X = ["O2" => 0.21, "N2" => 0.79])
  h2o2 = Oblique.readCantera(H2O2_MECH)
  mixH = Oblique.IdealGasMixture(h2o2)
  Yh2, Yah = Oblique.composition(h2o2; X = ["H2" => 1.0]), Oblique.composition(h2o2; X = ["O2" => 0.21, "N2" => 0.79])
  for (gas, YL, YR, TL, pL, TR, pR, tEnd) in ((hot, Yair, Yair, 3000.0, 1.0e6, 300.0, 1.0e5, 2.0e-4),
                                            (mixH, Yh2, Yah, 300.0, 2.0e6, 300.0, 1.0e5, 1.5e-4))
    gL, gR = perfectGasOf(gas, YL), perfectGasOf(gas, YR)
    WL, WR = (pL / (gL.R * TL), 0.0, pL), (pR / (gR.R * TR), 0.0, pR)
    plain  = perfectTube(gas, YL, YR, WL, WR, 200, tEnd)
    double = perfectTube(gas, YL, YR, WL, WR, 200, tEnd; doubleFlux = Oblique.DoubleFlux())
    @test all(double[k] < 1.05 * plain[k] for k = 1:3)
  end
  gentle(x) = 1 + 0.2 * (x - 1.5)^2
  e, m, _ = hotNozzle(gentle, 0.93e6, 30)
  ed, md, _ = hotNozzle(gentle, 0.93e6, 30; doubleFlux = Oblique.DoubleFlux())
  @test abs(ed / e - 1) < 1e-3 && abs(md / m - 1) < 1e-2
end

# ---------------------------------------------------------------------------
# A detonation in the one-step gas, its burnt gas of another heat capacity, from
# a burnt slab against fresh gas behind a slip wall: the double flux loses 0.2%
# to 0.3% of the energy by 1.2 ms at second order where the conservative scheme
# keeps it to round-off, and its front is 0.3% behind (2.038 against 2.046 m at
# 1000 cells), the lag falling with the mesh.
@asfunction @testset "A detonation" begin
  function detonation(df; n = 1000)
    thermo  = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Cp_b = 1400.0, gamma_b = 1.25, Q = 1.5e6)
    physics = Oblique.Euler(dim = 1, nScalars = 1, thermo = thermo, source = Oblique.OneStepReaction(A = 1.5e6, Ta = 10_000.0))
    space   = Oblique.FiniteVolume(flux = Oblique.SLAU2Flux(), reconstruction = Oblique.Minmod(),
                               gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                               doubleFlux = df)
    grid = Oblique.CartesianGrid([n], [0.0], [4.0])
    Oblique.setBC!(grid, :left, Oblique.SlipWall())
    Oblique.setBC!(grid, :right, Oblique.Zerograd())
    integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK2(), grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
    for c = 1:grid.nCells
      burnt = Oblique.cellCentroid(grid, c)[1] < 1.0
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, burnt ? 3.0 : 1.0, [0.0],
                                     burnt ? 3500.0 : 1.0e5 / thermo.R_u, [burnt ? 1.0 : 0.0])
    end
    Oblique.sync!(integ)
    L  = Oblique.layout(physics)
    E0 = Oblique.reduceSum(grid, integ.U, L.irhoEt)
    Oblique.solve!(integ, 1.2e-3)
    front = maximum(Oblique.cellCentroid(grid, c)[1] for c in Oblique.ownedCells(grid) if integ.V[c, L.iY[1]] > 0.5)
    return front, Oblique.reduceSum(grid, integ.U, L.irhoEt) / E0 - 1
  end
  front, dE = detonation(Oblique.NoDoubleFlux())
  @test abs(dE) <= 1e-13
  frontD, dED = detonation(Oblique.DoubleFlux())
  @test -1e-2 < dED < -1e-4
  @test 0 <= front - frontD < 0.01 * front
end

# ---------------------------------------------------------------------------
# A bubble of nitrogen at 1200 K in argon at 300 K at one pressure, carried at
# 100 m/s between slip walls, keeps the pressure and velocity to round-off on
# the box, a skewed unstructured grid and a tree refined at the bubble, under
# Barth and Jespersen's limiter on the primitive variables. A 'pulse' of
# pressure beside it sends waves for the shocks' flags to mark.
function doubleFluxBubble(grid; steps = 16, exec = Oblique.SerialExec(), T = Float64,
                          arena = k -> Oblique.Workspace(k; T = T), df = Oblique.DoubleFlux(), scheme = Oblique.SSPRK2(),
                          pulse = 0.0)
  mech = Oblique.readCantera(H2O2_MECH)
  gas  = Oblique.IdealGasMixture(mech)
  Yar, Yn2 = Oblique.composition(mech; X = ["AR" => 1.0]), Oblique.composition(mech; X = ["N2" => 1.0])
  physics = Oblique.Euler(dim = 2, thermo = gas)
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                           doubleFlux = df)
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, g in (:left, :right) ? Oblique.Zerograd() : Oblique.SlipWall())
  end
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, grid; exec = exec, ws = arena(300 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.4))
  U0 = zeros(T, size(integ.U)...)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    inside = sum(abs2, x .- [0.4, 0.5]) < 0.2^2
    Y, Tc = inside ? (Yn2, 1200.0) : (Yar, 300.0)
    p = 1.0e5 * (1 + pulse * exp(-sum(abs2, x .- [0.8, 0.5]) / 0.01))
    rho = p / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * Tc)
    Oblique.setConservedFromPrimitive!(physics, U0, c, rho, [100.0, 0.0], Tc, Y)
  end
  copyto!(integ.U, U0)
  Oblique.sync!(integ)
  for _ = 1:steps
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  return integ
end

@asfunction @testset "A bubble on every mesh" begin
  meshes = (("box", () -> Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])),
            ("skewed", () -> skewedSquare(16)),
            ("refined tree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                                  refine = (x, l) -> abs(sqrt(sum(abs2, x .- [0.4, 0.5])) - 0.2) < 0.1)))
  for (name, gridOf) in meshes
    integ = doubleFluxBubble(gridOf())
    L = Oblique.layout(integ.problem.physics)
    cells = Oblique.ownedCells(integ.grid)
    @test (name, maximum(abs.(integ.V[cells, L.iP] ./ 1.0e5 .- 1)) <= 1e-13) == (name, true)
    @test (name, maximum(abs.(integ.V[cells, L.iu[1]] ./ 100.0 .- 1)) <= 1e-13) == (name, true)
    @test maximum(abs, integ.V[cells, L.iu[2]]) <= 1e-11
  end
end

# ---------------------------------------------------------------------------
# Decomposed on two ranks a bubble is the one-rank run bit for bit, with a jump
# of a thousandth marking cells beside the waves its start sends, whose flags a
# halo cell takes from its owner. Stopped, written and continued it is the
# uninterrupted run bit for bit: the frozen gases are a function of the state.
@asfunction @testset "Decomposed and restarted" begin
  df = Oblique.DoubleFlux(jump = 1.0e-3)
  bubbleDecomposition(nRanks) = Oblique.CartesianDecomposition([16, 16], [0.0, 0.0], [1.0, 1.0]; nRanks = nRanks,
                                                           procs = (nRanks, 1), haloDepth = 2)
  one = doubleFluxBubble(Oblique.partitionedGrid(bubbleDecomposition(1), 0); df = df, steps = 12, pulse = 0.2)
  @test count(!iszero, one.data.cache.shocked) > 0
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  grids, world = Oblique.loopbackGrids(bubbleDecomposition(2))
  integs = Vector{Any}(undef, length(grids))
  Oblique.lockstep(world) do r
    integs[r] = doubleFluxBubble(grids[r]; df = df, steps = 12, pulse = 0.2)
  end
  @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(gr, c)] for (r, gr) in enumerate(grids)
            for c in Oblique.ownedCells(gr))

  dir = mktempdir()
  box() = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  half = doubleFluxBubble(box(); df = df, steps = 6, pulse = 0.2)
  Oblique.writeRestart(half, dir)
  whole = doubleFluxBubble(box(); df = df, steps = 12, pulse = 0.2)
  again = doubleFluxBubble(box(); df = df, steps = 0, pulse = 0.2)
  Oblique.readRestart!(again, dir, 6)
  for _ = 1:6
    Oblique.step!(again)
  end
  Oblique.sync!(again)
  @test again.U == whole.U
  plain = doubleFluxBubble(box(); df = Oblique.NoDoubleFlux(), steps = 0)
  @test occursin("doubleFlux", doubleFluxMessage(() -> Oblique.readRestart!(plain, dir, 6)))
end

# ---------------------------------------------------------------------------
# The double flux could run on a device: under 'CheckedExec' every loop body is
# admissible, allocates nothing and widens nothing in 'Float32', on the box and
# a refined tree; under 'MirrorExec' nothing a body reads is the host's, and the
# run is serial's.
@asfunction @testset "Its loop bodies could run on a device" begin
  for gridOf in (() -> Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]),
                 () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                      refine = (x, l) -> x[1] < 0.5))
    checked = Oblique.CheckedExec()
    integ = doubleFluxBubble(gridOf(); exec = checked, T = Float32, steps = 3, df = Oblique.DoubleFlux(jump = 1.0e-3))
    rep = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  serial = doubleFluxBubble(Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]); steps = 3)
  ex     = Oblique.MirrorExec()
  mirror = doubleFluxBubble(Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]); exec = ex, steps = 3,
                            arena = k -> Oblique.Workspace(Oblique.mirrorArena(k)))
  @test mirror.data.cache.table isa Oblique.MirrorArray
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end

# ---------------------------------------------------------------------------
# What the double flux cannot take is refused by name: reconstructed conserved
# variables at second order, which mix a contact's pressure, the positivity
# limiter, a hybrid and the Gauss points, each one flux a face, Ranocha's flux,
# an ideal gas's, a physics with no gas, Richtmyer's step, and a jump that is
# not positive.
@asfunction @testset "What the double flux refuses" begin
  mech = Oblique.readCantera(H2O2_MECH)
  physics = Oblique.Euler(dim = 1, thermo = Oblique.IdealGasMixture(mech))
  grid = Oblique.CartesianGrid([16], [0.0], [1.0]; periodic = (true,))
  space(; kw...) = Oblique.FiniteVolume(; flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                                    gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                                    doubleFlux = Oblique.DoubleFlux(), kw...)
  run(sp, scheme = Oblique.SSPRK2(), ph = physics) = doubleFluxMessage(() -> testRun(Oblique.Problem(ph, sp), scheme, grid))
  @test run(space()) == ""
  @test occursin("PrimitiveVars", run(space(reconstructVars = Oblique.ConservedVars())))
  @test run(space(reconstructVars = Oblique.ConservedVars()), Oblique.EulerExplicit()) == ""
  @test occursin("positivity", run(space(positivity = Oblique.PositivityLimiter())))
  @test occursin("hybrid", run(space(hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux()), reconstruction = Oblique.CellStates())))
  gauss = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CWENOZ(), faceQuadrature = Oblique.GaussPoints(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                           doubleFlux = Oblique.DoubleFlux())
  @test occursin("Gauss points", Oblique.doubleFluxRefusal(Oblique.DoubleFlux(),
                                                        Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS), gauss),
                                                        Oblique.SSPRK3()))
  @test occursin("KEEPFlux", run(space(flux = Oblique.RanochaFlux()), Oblique.SSPRK2(), Oblique.Euler(dim = 1, thermo = TEST_GAS)))
  @test occursin("Richtmyer", run(space(reconstruction = Oblique.CellStates()), Oblique.Richtmyer()))
  burgers = Oblique.FiniteVolume(flux = Oblique.GodunovFlux(), reconstruction = Oblique.VanLeer(),
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), doubleFlux = Oblique.DoubleFlux())
  @test occursin("no gas", run(burgers, Oblique.SSPRK2(), Oblique.Burgers(direction = [1.0])))
  @test occursin("positive", doubleFluxMessage(() -> Oblique.DoubleFlux(jump = 0.0)))
  sig = Oblique.equationSignature(Oblique.Problem(physics, space()), Oblique.SSPRK2(), Float64, 1)
  @test occursin("doubleFlux DoubleFlux, jump 0.1", sig)
  @test !occursin("doubleFlux", Oblique.equationSignature(Oblique.Problem(physics, space(doubleFlux = Oblique.NoDoubleFlux())),
                                                      Oblique.SSPRK2(), Float64, 1))
end
