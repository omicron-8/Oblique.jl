# Shocks and isentropes of a thermally perfect gas: the isentrope a mixture
# states to the open conditions, a standing shock between its Rankine-Hugoniot
# states, shock tubes and a nozzle against the exact solutions of
# 'exactRiemann.jl' and 'exactNozzle.jl', and a moving contact.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# A gas of one species of constant heat capacity, as a mixture, beside the
# ideal gas it is.
function constantCpMixture(ideal)
  W = Oblique.MOLAR_GAS_CONSTANT / ideal.R
  path = joinpath(mktempdir(), "one.yaml")
  write(path, """
    units: {quantity: mol}
    elements:
    - {symbol: Xa, atomic-weight: $(1000 * W)}
    phases:
    - {name: one, thermo: ideal-gas, elements: [Xa], species: [A]}
    species:
    - name: A
      composition: {Xa: 1}
      thermo: {model: constant-cp, T0: 300.0, h0: $(ideal.Cp * W * 300), cp0: $(ideal.Cp * W)}
    """)
  return Oblique.IdealGasMixture(Oblique.readCantera(path))
end

isentropeCalls(gas, Y) = (Oblique.staticFromTotal(gas; p0 = 1.0e6, T0 = 3000.0, speed = 800.0, Y = Y),
                          Oblique.invariantRise(gas; Ta = 2900.0, ca = 1000.0, Tb = 2950.0, cb = 1010.0, Y = Y),
                          Oblique.reservoirInflowSpeed(gas; T0 = 3000.0, vel = 50.0, c = 1000.0, T = 2980.0,
                                                   ut2 = 0.0, Y = Y))

# ---------------------------------------------------------------------------
# The isentrope a gas states to 'TotalPressure' and 'Pressure': the reservoir's
# static state at a speed, the leaving wave's invariant from one temperature to
# another, and the speed a reservoir enters at keeping it. A gas of constant
# heat capacity stated as a mixture gives the ideal gas's closed forms to
# round-off; hot air of NASA's nine-coefficient fits lies on the isentrope the
# exact solvers integrate, its enthalpy balanced exactly and its invariant to
# round-off (the rule was 4e-10 off whole on the high-temperature fits, and is
# split into parts since); nothing allocates, and 'Float32' stays in 'Float32'.
@asfunction @testset "The isentrope of a thermally perfect gas" begin
  ideal = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  one   = constantCpMixture(ideal)
  none, Y1 = Oblique.SmallVec{0,Float64}(()), Oblique.SmallVec(1.0)
  for speed in (0.0, 100.0, 400.0, 900.0)
    pI, TI = Oblique.staticFromTotal(ideal; p0 = 3.0e5, T0 = 800.0, speed = speed, Y = none)
    pM, TM = Oblique.staticFromTotal(one; p0 = 3.0e5, T0 = 800.0, speed = speed, Y = Y1)
    @test pM ≈ pI rtol = 4e-15
    @test TM ≈ TI rtol = 4e-15
  end
  for (Ta, Tb) in ((300.0, 310.0), (300.0, 900.0), (900.0, 250.0), (2000.0, 20.0))
    ca, cb = sqrt(1.4 * ideal.R * Ta), sqrt(1.4 * ideal.R * Tb)
    @test Oblique.invariantRise(one; Ta = Ta, ca = ca, Tb = Tb, cb = cb, Y = Y1) ≈
          Oblique.invariantRise(ideal; Ta = Ta, ca = ca, Tb = Tb, cb = cb, Y = none) rtol = 1e-14
  end
  for (vel, T, ut2) in ((0.0, 800.0, 0.0), (50.0, 780.0, 0.0), (120.0, 700.0, 100.0), (10.0, 950.0, 0.0),
                        (0.0, 2000.0, 0.0))
    c = sqrt(1.4 * ideal.R * T)
    @test isapprox(Oblique.reservoirInflowSpeed(one; T0 = 800.0, vel = vel, c = c, T = T, ut2 = ut2, Y = Y1),
                   Oblique.reservoirInflowSpeed(ideal; T0 = 800.0, vel = vel, c = c, T = T, ut2 = ut2, Y = none);
                   atol = 1e-11)
  end

  mech = Oblique.readCantera(AIR9_PATH)
  gas  = Oblique.IdealGasMixture(mech)
  Y    = Oblique.SmallVec(Tuple(Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])))
  tp   = perfectGasOf(gas, Y)
  w, S = Oblique.mixtureWeights(gas, Y)
  for (Ta, Tb) in ((300.0, 320.0), (300.0, 1500.0), (6000.0, 900.0), (200.0, 15000.0), (20.0, 300.0))
    @test Oblique.invariantIntegral(gas, w, S, Ta, Tb) ≈ perfectG(tp, Ta, Tb) rtol = 1e-13
  end
  h0 = Oblique.enthalpy(gas; T = 4000.0, Y = Y)
  for speed in (100.0, 1000.0, 2500.0)
    p, T = Oblique.staticFromTotal(gas; p0 = 1.0e6, T0 = 4000.0, speed = speed, Y = Y)
    @test Oblique.enthalpy(gas; T = T, Y = Y) + speed^2 / 2 ≈ h0 rtol = 1e-15
    @test log(p / 1.0e6) ≈ perfectPhi(tp, 4000.0, T) / tp.R atol = 1e-13
  end
  @test isentropeCalls(gas, Y) == isentropeCalls(gas, Y)
  @test allocOf(() -> isentropeCalls(gas, Y)) == 0
  gas32, Y32 = Oblique.withFloatType(Float32, gas), Oblique.SmallVec(ntuple(k -> Float32(Y[k]), length(Y)))
  p32, T32 = Oblique.staticFromTotal(gas32; p0 = 1.0f6, T0 = 3000.0f0, speed = 800.0f0, Y = Y32)
  rise32   = Oblique.invariantRise(gas32; Ta = 2900.0f0, ca = 1.0f3, Tb = 2950.0f0, cb = 1.01f3, Y = Y32)
  ub32     = Oblique.reservoirInflowSpeed(gas32; T0 = 3000.0f0, vel = 50.0f0, c = 1.0f3, T = 2980.0f0, ut2 = 0.0f0,
                                      Y = Y32)
  (p64, T64), rise64, ub64 = isentropeCalls(gas, Y)
  @test (p32, T32, rise32, ub32) isa NTuple{4,Float32}
  @test p32 ≈ p64 rtol = 1e-5
  @test rise32 ≈ rise64 rtol = 1e-4
  @test ub32 ≈ ub64 rtol = 1e-4
end

# A duct of a constant section fed through 'TotalPressure' or 'Pressure' and
# leaving through an 'Outlet', after 'steps' steps of MUSCL-Hancock.
function fedDuct(gas, Y, inflow, steps; T0 = 800.0)
  physics = Oblique.Euler(dim = 1, thermo = gas)
  grid = Oblique.UnstructGrid(range(0.0, 1.0, length = 41))
  Oblique.setBC!(grid, :left, inflow)
  Oblique.setBC!(grid, :right, Oblique.Outlet(pressure = 0.8e5))
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars())
  integ = testRun(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid; cfl = 0.8)
  R = Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y)))
  for c = 1:grid.nCells
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0e5 / (R * T0), [20.0], T0, Y)
  end
  Oblique.sync!(integ)
  for _ = 1:steps
    Oblique.step!(integ, Inf)
  end
  Oblique.sync!(integ)
  return integ
end

# ---------------------------------------------------------------------------
# Through the conditions on the isentrope, the gas of constant heat capacity
# stated as a mixture runs as the ideal gas: a duct fed from a reservoir by
# 'TotalPressure', and at a stated state by 'Pressure', each subsonic inflow
# taking the leaving wave's invariant, to round-off after 300 steps.
@asfunction @testset "A constant heat capacity as a mixture, through the open conditions" begin
  ideal = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  one   = constantCpMixture(ideal)
  for (inI, inM) in ((Oblique.TotalPressure(totalPressure = 1.0e5, totalTemperature = 800.0, velocity = [1.0]),
                      Oblique.TotalPressure(totalPressure = 1.0e5, totalTemperature = 800.0, velocity = [1.0], Y = [1.0])),
                     (Oblique.Pressure(pressure = 1.0e5, density = 0.45, velocity = [60.0]),
                      Oblique.Pressure(pressure = 1.0e5, density = 0.45, velocity = [60.0], Y = [1.0])))
    @testset "$(nameof(typeof(inI)))" begin
      a = fedDuct(ideal, Float64[], inI, 300)
      b = fedDuct(one, [1.0], inM, 300)
      cells = Oblique.ownedCells(a.grid)
      @test a.t ≈ b.t rtol = 1e-12
      for k = 1:3
        @test maximum(abs, a.U[cells, k] - b.U[cells, k]) <= 1e-11 * maximum(abs, a.U[cells, k])
      end
      @test maximum(abs, a.V[cells, 2]) > 50.0
    end
  end
end

# ---------------------------------------------------------------------------
# A normal shock standing between the thermally perfect gas's Rankine-Hugoniot
# states, the pressure ratio 18.22 where the ratio of heat capacities frozen at
# the stream's temperature gives 18.01, is held. HLLC keeps it exactly at second
# order. Roe's flux, whose averages lose Roe's property for a varying ratio,
# keeps the states either side to round-off and its shock settles 7.1e-5 cells
# from where it started, where the ideal gas's stays to round-off, moving 1.4e-9
# cells from its 1000th step to its 2000th: Glaister's averages are not needed.
# AUSM+ settles 2.0e-4 cells off, moving 3e-7.
@asfunction @testset "A standing shock between the Rankine-Hugoniot states" begin
  mech = Oblique.readCantera(AIR9_PATH)
  gas  = Oblique.IdealGasMixture(mech)
  Y    = Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])
  tp   = perfectGasOf(gas, Y)
  W1   = (1.0e5 / (tp.R * 1500.0), 4 * perfectSound(tp, 1500.0), 1.0e5)
  @test perfectStandingShock(tp, W1)[3] / W1[3] ≈ 18.22 atol = 0.01
  states, place = standingShock(gas, Y, Oblique.HLLCFlux(), Oblique.VanLeer(), Oblique.MUSCLHancock(), (1000,))
  @test states <= 1e-14 && abs(place[1]) <= 1e-12
  states, place = standingShock(gas, Y, Oblique.RoeFlux(), Oblique.CellStates(), Oblique.EulerExplicit(), (1000, 2000))
  @test states <= 1e-13
  @test abs(place[1]) <= 1e-3 && abs(place[2] - place[1]) <= 1e-8
  states, place = standingShock(gas, Y, Oblique.AUSMPlusFlux(), Oblique.VanLeer(), Oblique.MUSCLHancock(), (1000, 2000))
  @test states <= 1e-9
  @test abs(place[1]) <= 1e-3 && abs(place[2] - place[1]) <= 1e-6
end

# ---------------------------------------------------------------------------
# Shock tubes against the exact solution of a thermally perfect gas: air at
# 3000 K and 10 bar against air at 300 K and 1 bar, and hydrogen at 20 bar
# driving air, at 300 K. Both converge on it at first order, a shock's rate
# (the density's error 8.5e-3, 5.0e-3 and 2.6e-3 of itself at 200, 400 and 800
# cells in hot air); in hot air the calorically perfect exact solution at the
# hot side's ratio is 3.7e-3 of the pressure from it, four times the run's
# distance at 400 cells.
@asfunction @testset "Shock tubes against the thermally perfect exact solution" begin
  air9 = Oblique.readCantera(AIR9_PATH)
  hot  = Oblique.IdealGasMixture(air9)
  Yair = Oblique.composition(air9; X = ["O2" => 0.21, "N2" => 0.79])
  h2o2 = Oblique.readCantera(H2O2_MECH)
  mixH = Oblique.IdealGasMixture(h2o2)
  Yh2, Yah = Oblique.composition(h2o2; X = ["H2" => 1.0]), Oblique.composition(h2o2; X = ["O2" => 0.21, "N2" => 0.79])
  for (name, gas, YL, YR, TL, pL, TR, pR, tEnd) in (("hot air", hot, Yair, Yair, 3000.0, 1.0e6, 300.0, 1.0e5, 2.0e-4),
                                                  ("hydrogen into air", mixH, Yh2, Yah, 300.0, 2.0e6, 300.0, 1.0e5, 1.5e-4))
    @testset "$name" begin
      gL, gR = perfectGasOf(gas, YL), perfectGasOf(gas, YR)
      WL, WR = (pL / (gL.R * TL), 0.0, pL), (pR / (gR.R * TR), 0.0, pR)
      coarse = perfectTube(gas, YL, YR, WL, WR, 200, tEnd)
      fine   = perfectTube(gas, YL, YR, WL, WR, 400, tEnd)
      for k = 1:3
        @test fine[k] < coarse[k] / 1.4
      end
      @test maximum(fine[1:3]) < 6e-3
      if name == "hot air"
        gamma = Oblique.gammaEff(gas; T = TL, Y = Oblique.SmallVec(Tuple(YL)))
        _, _, pc = exactRiemann(WL, WR, gamma, fine[4], 0.5, tEnd)
        @test sum(abs, pc - fine[5]) / length(pc) / maximum(fine[5]) > 2 * fine[3]
      end
    end
  end
end

# ---------------------------------------------------------------------------
# A moving contact at one pressure. A conservative scheme mixes the two sides'
# conserved states, which keeps the pressure where the energy per volume is
# linear in them at that pressure: in a gas of constant heat capacity, and
# between gases at one temperature at first order. A jump of temperature in a
# gas whose heat capacity varies moves it: nitrogen at 300 K against nitrogen
# at 1000 K by 1.6% under Roe's flux, argon at 300 K against nitrogen at 1000 K
# by 10%, the same at 100 and 200 cells and under every flux from 8.8% to 15%,
# each within what one conservative mix of the two states does (2.5% and 20%);
# a smooth wave of composition at one temperature keeps it to round-off under
# KEEP's flux. The double flux, which holds the jump, is tested in doubleFlux.jl.
@asfunction @testset "A moving contact between gases of different heat capacities" begin
  mech = Oblique.readCantera(H2O2_MECH)
  gas  = Oblique.IdealGasMixture(mech)
  Yar, Yn2 = Oblique.composition(mech; X = ["AR" => 1.0]), Oblique.composition(mech; X = ["N2" => 1.0])
  roe = (Oblique.RoeFlux(), Oblique.CellStates(), Oblique.ConservedVars(), Oblique.EulerExplicit())
  dp, du = movingContact(gas, (Yar, 1000.0), (Yar, 300.0), roe...)
  @test dp <= 1e-14 && du <= 1e-14
  dp, du = movingContact(gas, (Yn2, 300.0), (Yar, 300.0), roe...)
  @test dp <= 1e-14 && du <= 1e-14
  dp, _ = movingContact(gas, (Yn2, 1000.0), (Yn2, 300.0), roe...)
  @test 1e-3 < dp < 2.5e-2
  dp, _ = movingContact(gas, (Yn2, 1000.0), (Yar, 300.0), roe...)
  @test 1e-2 < dp < 0.2
  wave(x) = (s = 0.5 + 0.4 * sin(2pi * x); (s .* Yar .+ (1 - s) .* Yn2, 300.0))
  dp, du = movingContact(gas, wave, nothing, Oblique.KEEPFlux(), Oblique.CellStates(), Oblique.ConservedVars(), Oblique.SSPRK3())
  @test dp <= 1e-12 && du <= 1e-12
end

# ---------------------------------------------------------------------------
# 'TotalPressure' feeds a nozzle of hot air, its reservoir's state on the
# thermally perfect isentrope and its inflow keeping the leaving wave's
# invariant, at second order against the exact flow: subsonic through a gentle
# nozzle (the pressure's error 1.5e-4, 3.0e-5 and 6.5e-6 of the reservoir's at
# 30, 60 and 120 cells) and supersonic to the exit of Anderson's (5.9e-4,
# 1.7e-4, 4.5e-5). At the inlet's speeds a ratio frozen at the reservoir's
# temperature would put the boundary within 2.5e-7 of the isentrope, but its
# exact nozzle's exit pressure is 4.7% from the thermally perfect one, where
# the run's last cell at 60 cells is within 0.41%. Under 'CheckedExec' its loop bodies,
# the conditions' among them, are admissible and widen nothing in 'Float32'.
@asfunction @testset "A nozzle of hot air fed from a reservoir" begin
  gentle(x)   = 1 + 0.2 * (x - 1.5)^2
  anderson(x) = 1 + 2.2 * (x - 1.5)^2
  for (area, pb, ratio) in ((gentle, 0.93e6, 4.0), (anderson, 0.01e6, 3.0))
    e30, m30, _ = hotNozzle(area, pb, 30)
    e60, m60, pExit, xExit, flow, tp = hotNozzle(area, pb, 60)
    @test e60 < e30 / ratio
    @test abs(m60) < abs(m30)
    if area === anderson
      pExact = perfectNozzleState(flow, xExit)[3]
      gamma = tp.cp(3000.0) / (tp.cp(3000.0) - tp.R)
      frozen = nozzleState(nozzleFlow(area, 1.5, 3.0, 1.0e6, 3000.0, pb; gamma = gamma, R = tp.R), xExit)[3]
      @test abs(frozen / pExact - 1) > 0.04
      @test abs(pExit / pExact - 1) < 5e-3
    end
  end
  checked = Oblique.CheckedExec()
  integ = hotNozzle(gentle, 0.93e6, 20; exec = checked, T = Float32, steps = 20)
  rep = checked.report
  @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end
