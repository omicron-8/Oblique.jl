# A conjugate wall: heat through a notional solid, its far side held or open to a
# far field, the heat through it the fluid's at the wall, in every physics that
# tracks a temperature.

# Every loop body a CheckedExec run met admissible on a device.
_conjugateAdmissible(chk) = (r = chk.report;
  isempty(r.captures) && isempty(r.dispatch) && isempty(r.values) && all(==(0), values(r.allocated)))

const CONJUGATE_SUTHERLAND = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.71)

# The resistance and the wall's temperature: with none the far side's exactly,
# and otherwise the temperature at which the heat the cell conducts to the wall
# is the heat the solid takes, the conductivity at the wall's temperature where
# it varies.
@asfunction @testset "A conjugate wall's balance" begin
  w = Oblique.ConjugateWall(thickness = 2.0e-3, conductivity = 16.0, h = 25.0, farField = 293.0)
  @test Oblique.wallResistance(w) == 2.0e-3 / 16.0 + 1 / 25.0
  held = Oblique.ConjugateWall(thickness = 2.0e-3, conductivity = 16.0, temperature = 350.0)
  @test held.h == Inf && Oblique.wallResistance(held) == 2.0e-3 / 16.0
  @test_throws ErrorException Oblique.ConjugateWall(thickness = 1.0e-3, conductivity = 1.0)
  @test_throws ErrorException Oblique.ConjugateWall(thickness = 1.0e-3, conductivity = 1.0, h = 5.0)
  @test_throws ErrorException Oblique.ConjugateWall(thickness = 1.0e-3, conductivity = 1.0, temperature = 300.0,
                                                    h = 5.0, farField = 290.0)
  @test_throws ErrorException Oblique.ConjugateWall(thickness = -1.0e-3, conductivity = 1.0, temperature = 300.0)
  @test_throws ErrorException Oblique.ConjugateWall(thickness = 1.0e-3, conductivity = 0.0, temperature = 300.0)
  @test_throws ErrorException Oblique.ConjugateWall(thickness = 1.0e-3, conductivity = 1.0, h = 0.0, farField = 290.0)
  @test isbitstype(typeof(Oblique.NoSlipWall(temperature = w)))

  none = Oblique.ConjugateWall(thickness = 0.0, conductivity = 1.0, temperature = 350.0)
  @test Oblique.conjugateWallTemperature(none, 0.03, 412.7, 1.0e-3) === 350.0
  @test Oblique.conjugateCoefficients(none, 40.0, 1.0e-3) ==
        Oblique.ghostCoefficients(Oblique.FixedValue(350.0), nothing, 1.0e-3)

  k, Tc, d = 0.03, 412.7, 1.0e-3
  Tw = Oblique.conjugateWallTemperature(w, k, Tc, d)
  @test k * (Tc - Tw) / d ≈ (Tw - 293.0) / Oblique.wallResistance(w) rtol = 1e-13
  kOf(T) = 0.026 * (T / 300.0)^0.7
  Tw = Oblique.conjugateWallTemperature(w, kOf, Tc, d)
  @test kOf(Tw) * (Tc - Tw) / d ≈ (Tw - 293.0) / Oblique.wallResistance(w) rtol = 1e-13
  @test Oblique.conjugateWallTemperature(w, kOf, 412.7f0, 1.0e-3) isa Float32
end

# Heat conduction through a slab, held on one side and losing its heat through
# a notional solid to a far field on the other: the steady profile is linear,
# which the scheme holds exactly, its heat the solid's. Explicit and implicit,
# in Float32, and admissible on a device.
@asfunction @testset "A conjugate wall under heat conduction" begin
  L, N, T1 = 0.1, 10, 400.0
  model   = Oblique.ConstantDiffusion(lambda = 40.0, rhoCapacity = 3.0e6)
  problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
  w       = Oblique.ConjugateWall(thickness = 5.0e-3, conductivity = 1.5, h = 120.0, farField = 290.0)
  function slab()
    g = Oblique.CartesianGrid([N, 2], [0.0, 0.0], [L, 0.02])
    Oblique.setBC!(g, :left, Oblique.FixedValue(T1))
    Oblique.setBC!(g, :right, w)
    Oblique.setBC!(g, :bottom, Oblique.Zerograd())
    Oblique.setBC!(g, :top, Oblique.Zerograd())
    return g
  end
  q = (T1 - 290.0) / (L / 40.0 + Oblique.wallResistance(w))
  exact(x) = T1 - q * x / 40.0

  # The ghost the explicit fill writes is the one the implicit row states.
  g = slab()
  U = zeros(g.nCells, 1)
  U[Oblique.notGhostFlags(g), 1] .= range(300.0, 420.0, length = count(Oblique.notGhostFlags(g)))
  Oblique.updateBoundary!(g, U, zeros(g.nCells, 0), 0.0, problem.physics, Oblique.SerialExec())
  A, rhsBC = Oblique.assembleImplicitSystem(problem, g, 1.0, 0.01)
  for ib = 1 : g.boundaryGroup[:right].nf
    ig = g.boundaryGroup[:right].gcell[ib]
    @test dot(A[ig, :], U[:, 1]) ≈ rhsBC[ig] atol = 1e-9
  end

  for (scheme, fo, steps, T, tol) in ((Oblique.ImplicitEuler(), 1.0e6, 3, Float64, 1e-9),
                                      (Oblique.ImplicitEuler(), 1.0e6, 3, Float32, 1e-3),
                                      (Oblique.SSPRK3(), 0.4, 12000, Float64, 1e-8))
    g = slab()
    integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces); T = T),
                         control = Oblique.StepControl(fo = fo))
    integ.U .= 300.0
    Oblique.sync!(integ)
    for _ = 1 : steps
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
    @test maximum(abs(integ.U[c, 1] - exact(Oblique.cellCentroid(g, c)[1])) for c in Oblique.ownedCells(g)) < tol
  end

  g   = slab()
  chk = Oblique.CheckedExec(Oblique.SerialExec())
  integ = testRun(problem, Oblique.SSPRK3(), g; fo = 0.4, exec = chk)
  integ.U .= 300.0
  Oblique.sync!(integ)
  for _ = 1 : 5
    Oblique.step!(integ)
  end
  @test _conjugateAdmissible(chk)
end

# In a gas: with no resistance the wall is the one held at the far side's
# temperature, bit for bit; a gas at rest conducting between a held wall and a
# conjugate one keeps its linear profile, the heat through it the solid's; at
# every face the conductivity at the wall's temperature balances the two; and
# under the law of the wall and the equilibrium layer the heat crosses the layer
# and the solid in series.
@asfunction @testset "A conjugate wall in a compressible gas" begin
  problemOf(fluid) = Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = fluid),
                                     Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                                          gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                          faceGradient = Oblique.Corrected()))
  L = Oblique.layout(problemOf(CONJUGATE_SUTHERLAND).physics)

  function heatedBox(bottom; exec = Oblique.SerialExec(), model = Oblique.ResolvedWall(), u = [0.0, 0.0])
    g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0e-2, 1.0e-2])
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = bottom, model = model))
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [30.0, 0.0]))
    Oblique.setBC!(g, :left, Oblique.NoSlipWall())
    Oblique.setBC!(g, :right, Oblique.NoSlipWall())
    integ = testRun(problemOf(CONJUGATE_SUTHERLAND), Oblique.MUSCLHancock(), g; exec = exec)
    setFlowField!(integ, x -> (300.0, u, 1.0e5))
    Oblique.sync!(integ)
    for _ = 1 : 5
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
    return integ
  end
  held = heatedBox(400.0)
  bare = Oblique.ConjugateWall(thickness = 0.0, conductivity = 1.0, temperature = 400.0)
  none = heatedBox(bare)
  @test none.U == held.U
  for model in (Oblique.WallFunction(), Oblique.EquilibriumWall())
    @test heatedBox(bare; model = model, u = [20.0, 0.0]).U == heatedBox(400.0; model = model, u = [20.0, 0.0]).U
  end

  # The balance at every face, the conductivity Sutherland's at the wall's temperature.
  w   = Oblique.ConjugateWall(thickness = 1.0e-3, conductivity = 0.2, temperature = 500.0)
  chk = Oblique.CheckedExec(Oblique.SerialExec())
  cht = heatedBox(w; exec = chk)
  @test _conjugateAdmissible(chk)
  grp = cht.grid.boundaryGroup[:bottom]
  kOf(T) = Oblique.viscosity(Oblique.Sutherland(), T) * 1000.0 / 0.71
  for ib = 1 : grp.nf
    c, gh, f = grp.bcell[ib], grp.gcell[ib], grp.bface[ib]
    Tc = cht.V[c, L.iT]
    Tw = (Tc + cht.V[gh, L.iT]) / 2
    d  = Oblique.gradientDistance(cht.grid, f) / 2
    @test kOf(Tw) * (Tc - Tw) / d ≈ (Tw - 500.0) / Oblique.wallResistance(w) rtol = 1e-9
  end

  # A gas at rest between a held wall and a conjugate one: the linear profile to
  # the wall's temperature is a fixed point, and the heat through it the solid's.
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7)
  k, H, T1 = 2.0e-2 * 1000.0 / 0.7, 0.1, 400.0
  w     = Oblique.ConjugateWall(thickness = 2.0e-3, conductivity = 0.5, h = 50.0, farField = 300.0)
  R     = Oblique.wallResistance(w)
  Tw    = (300.0 + k * R / H * T1) / (1 + k * R / H)
  g = Oblique.CartesianGrid([4, 10], [0.0, 0.0], [0.25, H]; periodic = (true, false))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = T1))
  Oblique.setBC!(g, :top, Oblique.NoSlipWall(temperature = w))
  integ = testRun(problemOf(fluid), Oblique.MUSCLHancock(), g)
  setFlowField!(integ, x -> (T1 + (Tw - T1) * x[2] / H, [0.0, 0.0], 1.0e5))
  Oblique.sync!(integ)
  F, _ = viscousRate(integ)
  own  = [Oblique.isOwned(g, c) for c = 1 : g.nCells]
  @test maximum(abs, F[own, L.irhoEt]) < 1.0e-10 * k * (T1 - Tw) / H^2
  @test Oblique.surfaceLoads(integ, :top).heat ≈ (Tw - 300.0) / R * 0.25 rtol = 1e-10

  # The law of the wall and the equilibrium layer: the heat through the layer at
  # the wall's temperature the closure implies is the heat it gives.
  physics = problemOf(CONJUGATE_SUTHERLAND).physics
  row = zeros(1, Oblique.nVars(physics))
  Oblique.setConservedFromPrimitive!(physics, row, 1, 1.2, [10.0, 0.0], 320.0, Float64[])
  v   = Oblique.primitives(physics, Oblique.loadState(row, 1, physics))
  m   = CONJUGATE_SUTHERLAND
  mu  = Oblique.cellViscosity(m.law, physics, v)
  rho = Oblique.gasDensity(physics, v)
  thermal = Oblique.WallFunction().thermal
  y, utau = 2.0e-3, 0.4
  w = Oblique.ConjugateWall(thickness = 3.0e-3, conductivity = 0.8, h = 40.0, farField = 450.0)
  q = Oblique.wallHeatFlux(w, thermal, m, physics, v, mu, rho, utau, y, mu / rho)
  @test q > 0
  @test Oblique.wallHeatFlux(450.0 - q * Oblique.wallResistance(w), thermal, m, physics, v, mu, rho, utau, y,
                             mu / rho) ≈ q rtol = 1e-12
  law = Oblique.EquilibriumWall().law
  R   = Oblique.wallResistance(w)
  tau, qe, Twall = Oblique.equilibriumLayer(law, m, physics, v, 10.0, y, w)
  @test qe > 0 && Twall == 450.0 - qe * R
  _, qh, _ = Oblique.equilibriumLayer(law, m, physics, v, 10.0, y, Twall)
  @test qh ≈ qe rtol = 1e-2                       # the layer's grid formed at another temperature
  # At rest the layer conducts at the temperature it starts from, the balance at
  # the cell's conductivity.
  _, q0, T0 = Oblique.equilibriumLayer(law, m, physics, v, 0.0, y, w)
  Ts  = Oblique.conjugateWallTemperature(w, kOf(320.0), 320.0, y)
  @test 320.0 < Ts < 450.0
  @test q0 ≈ (450.0 - 320.0) / (y / kOf(Ts) + R) rtol = 1e-12
  @test T0 == 450.0 - q0 * R

  # The Euler equations conduct nothing, and the condition is a wall's temperature in a flow.
  euler = Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS),
                          Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                                               gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  g = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0])
  for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = w)); end
  @test occursin("Euler equations do not conduct", refusalOf(() -> testRun(euler, Oblique.SSPRK3(), g)))
  Oblique.setBC!(g, :left, w)
  @test occursin("NoSlipWall(temperature = ConjugateWall",
                 refusalOf(() -> testRun(problemOf(fluid), Oblique.SSPRK3(), g)))
end

# In low-Mach flow: with no resistance the wall held at the far side's
# temperature, bit for bit; with one, the wall's enthalpy taken again each step
# from the state, so the balance holds at every face once the step's ghosts are
# filled; admissible on a device; and the wall models, which state a face's
# diffusivity, refused with one.
@asfunction @testset "A conjugate wall in low-Mach flow" begin
  p0  = 101325.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  physics = Oblique.LowMachNavierStokes(dim = 2, thermo = gas, referencePressure = p0,
                                        transport = CONJUGATE_SUTHERLAND)
  space   = Oblique.PressureVelocityFV(convection = Oblique.Upwind(form = Oblique.Conservative()),
                                       scalarConvection = Oblique.Upwind(form = Oblique.Conservative()),
                                       gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  scheme  = Oblique.PIMPLE(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                             tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
                           pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                                      tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
                           timeDerivative = Oblique.BDF2(), outerCorrectors = 3, correctors = 2)
  L = Oblique.layout(physics)
  function duct(wall; exec = Oblique.SerialExec(), physics = physics, Y = Float64[])
    L = Oblique.layout(physics)
    g = Oblique.CartesianGrid([12, 6], [0.0, 0.0], [1.0, 0.5])
    Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0, Y = Y))
    Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = wall))
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(temperature = wall))
    integ = Oblique.init(Oblique.Problem(physics, space), scheme, g; ws = Oblique.Workspace(400_000), exec = exec,
                         control = Oblique.StepControl(cfl = 0.4, maxStep = 0.02))
    Ys = Oblique.SmallVec(ntuple(k -> Y[k], length(Y)))
    for c = 1 : g.nCells
      integ.U[c, 1] = 1.0; integ.U[c, 2] = 0.0; integ.U[c, L.iP] = 0.0
      integ.U[c, L.ih] = Oblique.enthalpy(physics.thermo; T = 300.0, Y = Ys)
      for k = 1 : length(Y)
        integ.U[c, L.iY[k]] = Y[k]
      end
    end
    Oblique.sync!(integ)
    for _ = 1 : 3
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
    return integ
  end
  @test duct(Oblique.ConjugateWall(thickness = 0.0, conductivity = 1.0, temperature = 600.0)).U == duct(600.0).U

  w   = Oblique.ConjugateWall(thickness = 3.0e-3, conductivity = 1.0, h = 20.0, farField = 600.0)
  chk = Oblique.CheckedExec(Oblique.SerialExec())
  cht = duct(w; exec = chk)
  @test _conjugateAdmissible(chk)
  kOf(T) = Oblique.viscosity(Oblique.Sutherland(), T) * 1004.5 / 0.71
  for side in (:bottom, :top)
    grp = cht.grid.boundaryGroup[side]
    for ib = 1 : grp.nf
      c, gh = grp.bcell[ib], grp.gcell[ib]
      Tc = cht.V[c, L.iT]
      Tw = (Tc + cht.V[gh, L.iT]) / 2
      @test kOf(Tw) * (Tc - Tw) / (grp.dx[ib] / 2) ≈ (Tw - 600.0) / Oblique.wallResistance(w) rtol = 1e-9
    end
  end

  # A mixture, whose heat capacity varies: the heat the enthalpy's diffusion
  # carries to the wall, its diffusivity at the wall's temperature, is the
  # solid's.
  mech  = Oblique.readCantera(joinpath(@__DIR__, "..", "data", "mechanisms", "burke2012", "burke2012.yaml"))
  mgas  = Oblique.IdealGasMixture(mech)
  fits  = Oblique.TransportFits(mech)
  mixed = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
  mphys = Oblique.LowMachNavierStokes(dim = 2, thermo = mgas, referencePressure = p0, transport = mixed)
  Yu    = [k == "H2" ? 0.015 : k == "O2" ? 0.23 : k == "N2" ? 0.755 : 0.0 for k in mech.species]
  @test duct(Oblique.ConjugateWall(thickness = 0.0, conductivity = 1.0, temperature = 600.0);
             physics = mphys, Y = Yu).U == duct(600.0; physics = mphys, Y = Yu).U
  chk = Oblique.CheckedExec(Oblique.SerialExec())
  cht = duct(w; physics = mphys, Y = Yu, exec = chk)
  @test _conjugateAdmissible(chk)
  ML  = Oblique.layout(mphys)
  for side in (:bottom, :top)
    grp = cht.grid.boundaryGroup[side]
    for ib = 1 : grp.nf
      c, gh = grp.bcell[ib], grp.gcell[ib]
      Yc = Oblique.SmallVec(ntuple(k -> cht.U[c, ML.iY[k]], length(Yu)))
      hw = (cht.U[c, ML.ih] + cht.U[gh, ML.ih]) / 2
      Tw = Oblique.temperatureFromH(mgas; h = hw, Y = Yc)
      mu = Oblique.faceFluidViscosity(mixed.law, mgas, Tw, Yc)
      alpha = Oblique.faceEnthalpyDiffusivity(mixed.conduction, mgas, Tw, Yc, mu)
      @test alpha * (cht.U[c, ML.ih] - hw) / (grp.dx[ib] / 2) ≈ (Tw - 600.0) / Oblique.wallResistance(w) rtol = 1e-8
    end
  end

  g = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = w, model = Oblique.WallFunction()))
  end
  @test occursin("wall models", refusalOf(() -> Oblique.init(Oblique.Problem(physics, space), scheme, g;
                                                             ws = Oblique.Workspace(100_000),
                                                             control = Oblique.StepControl(cfl = 0.4))))
end

# In incompressible flow, its Boussinesq temperature: with no resistance the
# wall held at the far side's temperature, bit for bit; a fluid at rest
# conducting between a held wall and a conjugate one settles to the linear
# profile, its wall's temperature the balance's at the conductivity 'rho cp
# alpha'; and without a heat capacity, or under a wall model, refused.
@asfunction @testset "A conjugate wall in incompressible flow" begin
  problemOf(beta, gravity; cp = 2.0) =
    Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1.0, passiveScalars = 1,
                                                       diffusivity = 1.0,
                                                       buoyancy = Oblique.Boussinesq(beta = beta, Tref = 0.5,
                                                                                     gravity = gravity, cp = cp)),
                    Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                               velocityCorrection = Oblique.FaceReconstruction()))
  function heated(top, problem, grid, steps, maxStep)
    Oblique.setBC!(grid, :top, Oblique.NoSlipWall(temperature = top))
    Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(temperature = 0.0))
    for s in keys(grid.boundaryGroup)
      s in (:top, :bottom) || Oblique.setBC!(grid, s, Oblique.NoSlipWall())
    end
    integ = pisoRun(grid, problem; scheme = directPISO(momentumSolver = Oblique.DirectLU()), maxStep = maxStep)
    fill!(integ.U, 0.0)
    for c = 1 : grid.nCells
      integ.U[c, 4] = Oblique.valueLocation(grid, c)[2]
    end
    Oblique.sync!(integ)
    for _ = 1 : steps
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
    return integ
  end
  box() = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  convecting = problemOf(1.0, [0.0, -1.0e3])
  none = Oblique.ConjugateWall(thickness = 0.0, conductivity = 1.0, temperature = 1.0)
  @test heated(none, convecting, box(), 5, 1e-3).U == heated(1.0, convecting, box(), 5, 1e-3).U

  # At rest, the wall below losing its heat to a far field at zero.
  w     = Oblique.ConjugateWall(thickness = 0.05, conductivity = 1.0, h = 10.0, farField = 0.0)
  strip = Oblique.CartesianGrid([2, 16], [0.0, 0.0], [0.125, 1.0]; periodic = (true, false))
  Oblique.setBC!(strip, :bottom, Oblique.NoSlipWall(temperature = w))
  Oblique.setBC!(strip, :top, Oblique.NoSlipWall(temperature = 1.0))
  integ = pisoRun(strip, problemOf(0.0, [0.0, -1.0]); scheme = directPISO(momentumSolver = Oblique.DirectLU()),
                  maxStep = 1.0)
  fill!(integ.U, 0.0)
  integ.U[:, 4] .= 0.5
  Oblique.sync!(integ)
  for _ = 1 : 30
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  psi = 2.0 * Oblique.wallResistance(w) / 1.0
  Tw  = psi / (1 + psi)
  @test maximum(abs(integ.U[c, 4] - (Tw + (1 - Tw) * Oblique.valueLocation(strip, c)[2]))
                for c in Oblique.ownedCells(strip)) < 1e-9

  g = box()
  for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = w)); end
  @test occursin("Boussinesq(; cp)",
                 refusalOf(() -> pisoRun(g, problemOf(1.0, [0.0, -1.0]; cp = nothing))))
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = w, model = Oblique.WallFunction()))
  end
  @test occursin("wall models", refusalOf(() -> pisoRun(g, problemOf(1.0, [0.0, -1.0]))))
end
