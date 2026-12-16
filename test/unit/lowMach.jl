# Low-Mach Navier-Stokes and PIMPLE unit tests.

@asfunction @testset "Low-Mach constant-temperature limit matches incompressible PISO" begin
  D    = 2
  p0   = 101325.0
  T0   = 300.0
  gas  = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  rho0 = Oblique.density(gas; p = p0, T = T0)
  mu0  = 1.0e-2
  h0   = Oblique.enthalpy(gas; T = T0)

  # Exact fully developed 2D Poiseuille flow driven by UniformForce: uniform T,
  # div u = 0 and d(du_x/dy)/dx = 0 identically, so low-Mach matches PISO closely.
  fDrive = 0.08
  gInc = Oblique.CartesianGrid([8, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false))
  Oblique.setBC!(gInc, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(gInc, :top,    Oblique.NoSlipWall())

  gLM = Oblique.CartesianGrid([8, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false))
  Oblique.setBC!(gLM, :bottom, Oblique.NoSlipWall(temperature = T0))
  Oblique.setBC!(gLM, :top,    Oblique.NoSlipWall(temperature = T0))

  space = Oblique.PressureVelocityFV(convection = Oblique.Upwind(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  pInc = Oblique.Problem(Oblique.IncompressibleNavierStokes(
                           dim = D, density = rho0, viscosity = mu0,
                           force = Oblique.UniformForce([fDrive, 0.0])), space)
  pLM  = Oblique.Problem(Oblique.LowMachNavierStokes(
                           dim = D, thermo = gas, referencePressure = p0,
                           transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu0),
                                                              Pr = 0.71),
                           force = Oblique.UniformForce([fDrive, 0.0])), space)
  ctrl = Oblique.StepControl(cfl = 0.5, maxStep = 0.05)

  sInc = Oblique.PISO(momentumSolver = Oblique.BiCGStab(tol = 1e-12, norm = Oblique.ScaledMaxNorm()),
                      pressureSolver = Oblique.DirectLU(),
                      correctors = 2)
  sLM  = Oblique.PIMPLE(momentumSolver = Oblique.BiCGStab(tol = 1e-12, norm = Oblique.ScaledMaxNorm()),
                        pressureSolver = Oblique.DirectLU(),
                        outerCorrectors = 1, correctors = 2)

  iInc = Oblique.init(pInc, sInc, gInc; ws = Oblique.Workspace(400_000), control = ctrl)
  iLM  = Oblique.init(pLM,  sLM,  gLM;  ws = Oblique.Workspace(400_000), control = ctrl)

  L = Oblique.layout(pLM.physics)
  for c = 1 : gInc.nCells
    iInc.U[c, 1] = 0.0; iInc.U[c, 2] = 0.0; iInc.U[c, 3] = 0.0
    iLM.U[c, 1]  = 0.0; iLM.U[c, 2]  = 0.0; iLM.U[c, 3]  = 0.0; iLM.U[c, L.ih] = h0
  end
  Oblique.sync!(iInc)
  Oblique.sync!(iLM)

  for _ = 1 : 8
    Oblique.step!(iInc)
    Oblique.step!(iLM)
  end
  Oblique.sync!(iInc)
  Oblique.sync!(iLM)

  maxU, maxP, maxT, maxRho = 0.0, 0.0, 0.0, 0.0
  for c = 1 : gLM.nCells
    Oblique.isOwned(gLM, c) || continue
    maxU   = max(maxU, abs(iLM.U[c, 1] - iInc.U[c, 1]), abs(iLM.U[c, 2] - iInc.U[c, 2]))
    maxP   = max(maxP, abs(iLM.U[c, 3] - iInc.U[c, 3]))
    maxT   = max(maxT, abs(iLM.V[c, L.iT] - T0))
    maxRho = max(maxRho, abs(iLM.V[c, L.irho] - rho0))
  end
  @test maxT < 1e-11
  @test maxRho < 1e-13
  @test maxU < 1e-10
  @test maxP < 1e-10
  @test isapprox(Oblique.thermodynamicPressure(iLM), p0; rtol = 1e-13)
end

@asfunction @testset "Low-Mach heated channel thermal expansion and exact mass balance" begin
  p0    = 101325.0
  Tin   = 300.0
  Tw    = 900.0
  gas   = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  hin   = Oblique.enthalpy(gas; T = Tin)
  rhoIn = Oblique.density(gas; p = p0, T = Tin)
  uIn   = 0.5

  # 2D heated duct: gas enters at 300 K, walls held at 900 K (3:1 density drop).
  g = Oblique.CartesianGrid([24, 10], [0.0, 0.0], [0.06, 0.01])
  Oblique.setBC!(g, :left,   Oblique.VelocityInlet(velocity = [uIn, 0.0], temperature = Tin))
  Oblique.setBC!(g, :right,  Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = Tw))
  Oblique.setBC!(g, :top,    Oblique.NoSlipWall(temperature = Tw))

  physics = Oblique.LowMachNavierStokes(
              dim = 2, thermo = gas, referencePressure = p0,
              transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.71))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.LinearUpwind(Oblique.Unlimited()),
              scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
              velocityCorrection = Oblique.FaceReconstruction())
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                tol = 1e-11, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                         tol = 1e-11, norm = Oblique.ScaledMaxNorm()),
              timeDerivative = Oblique.BackwardEuler(),
              outerCorrectors = 4, outerTolerance = 1e-10, correctors = 2)
  ctrl    = Oblique.StepControl(cfl = 0.5, maxStep = 5e-3)
  integ   = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                         ws = Oblique.Workspace(800_000), control = ctrl)
  L = Oblique.layout(physics)
  for c = 1 : g.nCells
    integ.U[c, 1] = uIn; integ.U[c, 2] = 0.0; integ.U[c, 3] = 0.0; integ.U[c, L.ih] = hin
  end
  Oblique.sync!(integ)

  rhoBefore = zeros(g.nCells)
  for _ = 1 : 30
    for c = 1 : g.nCells
      rhoBefore[c] = integ.V[c, L.irho]
    end
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)

  # Check temperature bounds [Tin, Tw] and thermal acceleration.
  Tmin, Tmax, uMax = Inf, -Inf, 0.0
  for c = 1 : g.nCells
    Oblique.isOwned(g, c) || continue
    Tc = integ.V[c, L.iT]
    Tmin = min(Tmin, Tc)
    Tmax = max(Tmax, Tc)
    uMax = max(uMax, integ.U[c, 1])
  end
  @test Tmin >= Tin - 1e-6
  @test Tmax <= Tw + 1e-6
  @test Tmax > 600.0
  @test uMax > 1.8 * uIn

  # Verify exact discrete cell-by-cell mass conservation on the last step:
  #   (rho^{n+1} - rho^n) / dt * V_c + sum_f mdot_f == 0
  cache = integ.data.cache
  mesh  = Oblique.gridView(g)
  dt    = integ.dt
  maxCellRes, globalDmdt, mIn, mOut = 0.0, 0.0, 0.0, 0.0
  for c = 1 : g.nCells
    Oblique.isOwned(g, c) || continue
    dmdt = (integ.V[c, L.irho] - rhoBefore[c]) / dt * Oblique.cellVolume(mesh, c)
    netOut = 0.0
    for i = 1 : Oblique.nCellFaces(mesh, c)
      f, sgn = Oblique.cellFace(mesh, c, i)
      netOut -= sgn * cache.flux[f]
    end
    maxCellRes = max(maxCellRes, abs(dmdt + netOut))
    globalDmdt += dmdt
  end
  for ib = 1 : g.boundaryGroup[:left].nf
    f = g.boundaryGroup[:left].bface[ib]
    c = g.boundaryGroup[:left].bcell[ib]
    sgn = Oblique.LCell(mesh, f) == c ? 1.0 : -1.0
    mIn += -sgn * cache.flux[f]
  end
  for ib = 1 : g.boundaryGroup[:right].nf
    f = g.boundaryGroup[:right].bface[ib]
    c = g.boundaryGroup[:right].bcell[ib]
    sgn = Oblique.LCell(mesh, f) == c ? 1.0 : -1.0
    mOut += sgn * cache.flux[f]
  end
  mExpected = rhoIn * uIn * 0.01
  @test abs(mIn - mExpected) / mExpected < 1e-12
  @test maxCellRes / mExpected < 1e-9
  # Transient thermal expansion: mass leaving exceeds mass entering by -dM/dt.
  @test mOut > mIn
  @test abs(globalDmdt + (mOut - mIn)) / mExpected < 1e-9

  # Surface loads: wall heats fluid so heat into wall is negative.
  loads = Oblique.surfaceLoads(integ, :bottom)
  @test all(isfinite, loads.force)
  @test loads.heat < 0.0
end

@asfunction @testset "Low-Mach restart bit-identity, CheckedExec and Float32" begin
  p0  = 101325.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  g1  = Oblique.CartesianGrid([12, 6], [0.0, 0.0], [1.0, 0.5])
  g2  = Oblique.CartesianGrid([12, 6], [0.0, 0.0], [1.0, 0.5])
  for g in (g1, g2)
    Oblique.setBC!(g, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
    Oblique.setBC!(g, :right,  Oblique.PressureOutlet(pressure = 0.0))
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 600.0))
    Oblique.setBC!(g, :top,    Oblique.NoSlipWall(temperature = 600.0))
  end

  physics = Oblique.LowMachNavierStokes(
              dim = 2, thermo = gas, referencePressure = p0,
              transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.71))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.Upwind(form = Oblique.Conservative()),
              scalarConvection = Oblique.Upwind(form = Oblique.Conservative()),
              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                         tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
              timeDerivative = Oblique.BDF2(), outerCorrectors = 3, correctors = 2)
  ctrl    = Oblique.StepControl(cfl = 0.4, maxStep = 0.02)

  # Uninterrupted 6-step run under CheckedExec (verifies GPU loop admissibility).
  chk = Oblique.CheckedExec(Oblique.SerialExec())
  i1  = Oblique.init(Oblique.Problem(physics, space), scheme, g1;
                     ws = Oblique.Workspace(400_000), control = ctrl, exec = chk)
  L   = Oblique.layout(physics)
  h0  = Oblique.enthalpy(gas; T = 300.0)
  for c = 1 : g1.nCells
    i1.U[c, 1] = 1.0; i1.U[c, 2] = 0.0; i1.U[c, 3] = 0.0; i1.U[c, L.ih] = h0
  end
  Oblique.sync!(i1)

  mktempdir() do dir
    for _ = 1 : 3
      Oblique.step!(i1)
    end
    Oblique.sync!(i1)
    Oblique.writeRestart(i1, dir)
    for _ = 1 : 3
      Oblique.step!(i1)
    end
    Oblique.sync!(i1)

    i2 = Oblique.init(Oblique.Problem(physics, space), scheme, g2;
                      ws = Oblique.Workspace(400_000), control = ctrl)
    Oblique.readRestart!(i2, dir, 3)
    for _ = 1 : 3
      Oblique.step!(i2)
    end
    Oblique.sync!(i2)

    owned = [c for c = 1 : g1.nCells if Oblique.isOwned(g1, c)]
    @test i1.U[owned, :] == i2.U[owned, :]
    @test i1.V[owned, :] == i2.V[owned, :]
    @test Oblique.thermodynamicPressure(i1) == Oblique.thermodynamicPressure(i2)
  end

  rep = chk.report
  @test isempty(rep.captures)
  @test isempty(rep.dispatch)
  @test isempty(rep.values)
  @test all(==(0), values(rep.allocated))

  # Float32 workspace check under CheckedExec (no fpext widening in loop bodies).
  g32 = Oblique.CartesianGrid([8, 4], [0.0, 0.0], [1.0, 0.5])
  Oblique.setBC!(g32, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
  Oblique.setBC!(g32, :right,  Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(g32, :bottom, Oblique.NoSlipWall(temperature = 450.0))
  Oblique.setBC!(g32, :top,    Oblique.NoSlipWall(temperature = 450.0))
  chk32 = Oblique.CheckedExec(Oblique.SerialExec())
  s32 = Oblique.PIMPLE(
          momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                            tol = 1e-5, norm = Oblique.ScaledMaxNorm()),
          pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                     tol = 1e-5, norm = Oblique.ScaledMaxNorm()),
          outerCorrectors = 2, correctors = 2)
  i32 = Oblique.init(Oblique.Problem(physics, space), s32, g32;
                     ws = Oblique.Workspace(200_000; T = Float32), control = ctrl, exec = chk32)
  for c = 1 : g32.nCells
    i32.U[c, 1] = 1f0; i32.U[c, 2] = 0f0; i32.U[c, 3] = 0f0; i32.U[c, L.ih] = Float32(h0)
  end
  Oblique.sync!(i32)
  Oblique.step!(i32)
  Oblique.sync!(i32)
  @test eltype(i32.U) === Float32
  @test all(isfinite, i32.U[Oblique.ownedCells(g32), :])
  @test isempty(chk32.report.captures)
  @test isempty(chk32.report.dispatch)
  @test isempty(chk32.report.values)
  @test isempty(chk32.report.widened)
end

@asfunction @testset "Low-Mach Gravity holds hydrostatic stratified gas at rest (4:1 density ratio)" begin
  p0  = 101325.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)

  # CellGradient must be refused under Gravity (just like Boussinesq).
  gBad = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(gBad, s, Oblique.NoSlipWall())
  end
  pBad = Oblique.Problem(
           Oblique.LowMachNavierStokes(dim = 2, thermo = gas, referencePressure = p0,
                                       force = Oblique.Gravity([0.0, -9.81])),
           Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                      velocityCorrection = Oblique.CellGradient()))
  @test_throws ErrorException Oblique.init(pBad, Oblique.PIMPLE(), gBad;
                                           ws = Oblique.Workspace(50_000),
                                           control = Oblique.StepControl(cfl = 0.5, maxStep = 0.01))

  # Stratified gas at rest with T(y) = 240 + 720*y (4:1 density ratio bottom to top),
  # inviscid so T(y) is stationary. FaceReconstruction balances -(g.x) grad(rho)
  # face by face with p_rgh, keeping u = 0 to solver tolerance.
  for vc in (Oblique.FaceReconstruction(), Oblique.SymmetryPreserving())
    g = Oblique.CartesianGrid([8, 12], [0.0, 0.0], [1.0, 1.0])
    for s in (:left, :right, :bottom, :top)
      Oblique.setBC!(g, s, Oblique.NoSlipWall())
    end
    physics = Oblique.LowMachNavierStokes(dim = 2, thermo = gas, referencePressure = p0,
                                          transport = Oblique.Inviscid(),
                                          force = Oblique.Gravity([0.0, -9.81]))
    space   = Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                         velocityCorrection = vc)
    scheme  = Oblique.PIMPLE(momentumSolver = Oblique.BiCGStab(tol = 1e-13, norm = Oblique.ScaledMaxNorm()),
                             pressureSolver = Oblique.DirectLU(),
                             outerCorrectors = 2, correctors = 2)
    integ   = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                           ws = Oblique.Workspace(300_000),
                           control = Oblique.StepControl(cfl = 0.5, maxStep = 0.05))
    L = Oblique.layout(physics)
    for c = 1 : g.nCells
      y = Oblique.cellCentroid(g, c)[2]
      Tc = 240.0 + 720.0 * clamp(y, 0.0, 1.0)
      integ.U[c, 1] = 0.0; integ.U[c, 2] = 0.0; integ.U[c, 3] = 0.0
      integ.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc)
    end
    Oblique.sync!(integ)
    for _ = 1 : 5
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)

    maxU = 0.0
    for c = 1 : g.nCells
      Oblique.isOwned(g, c) || continue
      maxU = max(maxU, abs(integ.U[c, 1]), abs(integ.U[c, 2]))
    end
    @test maxU < 1e-11
  end
end

@asfunction @testset "Low-Mach closed-vessel heating rises p0 with exact mass conservation" begin
  p0  = 101325.0
  T0  = 300.0
  Tw  = 600.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)

  # Closed square box initially at 300 K with all 4 walls held at 600 K:
  # total mass stays constant and thermodynamic pressure p0(t) rises toward 2*p0.
  g = Oblique.CartesianGrid([10, 10], [0.0, 0.0], [0.02, 0.02])
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = Tw))
  end

  physics = Oblique.LowMachNavierStokes(
              dim = 2, thermo = gas, referencePressure = p0,
              transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-3),
                                                 Pr = 0.71))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.Upwind(),
              scalarConvection = Oblique.Upwind(),
              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
              velocityCorrection = Oblique.FaceReconstruction())
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                tol = 1e-11, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                         tol = 1e-11, norm = Oblique.ScaledMaxNorm()),
              timeDerivative = Oblique.BDF2(),
              outerCorrectors = 6, outerTolerance = 1e-10, correctors = 2)
  integ   = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                         ws = Oblique.Workspace(400_000),
                         control = Oblique.StepControl(cfl = 0.5, maxStep = 0.02))
  L = Oblique.layout(physics)
  h0 = Oblique.enthalpy(gas; T = T0)
  for c = 1 : g.nCells
    integ.U[c, 1] = 0.0; integ.U[c, 2] = 0.0; integ.U[c, 3] = 0.0; integ.U[c, L.ih] = h0
  end
  Oblique.sync!(integ)

  mass0 = sum(integ.V[c, L.irho] * Oblique.cellVolume(g, c)
              for c = 1 : g.nCells if Oblique.isOwned(g, c))

  for _ = 1 : 25
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)

  massEnd = sum(integ.V[c, L.irho] * Oblique.cellVolume(g, c)
                for c = 1 : g.nCells if Oblique.isOwned(g, c))
  pEnd    = Oblique.thermodynamicPressure(integ)
  Tmean   = sum(integ.V[c, L.iT] * Oblique.cellVolume(g, c)
                for c = 1 : g.nCells if Oblique.isOwned(g, c)) / (0.02 * 0.02)

  @test abs(massEnd - mass0) / mass0 < 1e-12
  @test pEnd > 1.95 * p0
  @test abs(pEnd / p0 - Tw / T0) < 0.02
  @test abs(Tmean - Tw) < 5.0
end

@asfunction @testset "Low-Mach differentially heated cavity (epsilon = 0.6, TH/TC = 4)" begin
  # Le Quere et al. (2005) / Chenoweth & Paolucci (1986) non-Boussinesq cavity:
  # T0 = 600 K, eps = 0.6 => TH = 960 K (left), TC = 240 K (right), adiabatic top/bottom,
  # Sutherland viscosity, Pr = 0.71, Ra = 1e4 (fast unit test).
  p0   = 101325.0
  T0   = 600.0
  eps  = 0.6
  TH   = T0 * (1 + eps)   # 960 K
  TC   = T0 * (1 - eps)   # 240 K
  Pr   = 0.71
  Ra   = 1.0e4
  gas  = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  suth = Oblique.Sutherland(mu = 1.68e-5, Tref = 273.0, S = 110.5)
  mu0  = Oblique.viscosity(suth, T0)
  rho0 = Oblique.density(gas; p = p0, T = T0)
  gval = 9.81
  # Ra = g * rho0^2 * L^3 * Pr * (2 eps) / mu0^2
  Lbox = (Ra * mu0^2 / (gval * rho0^2 * Pr * 2 * eps))^(1 / 3)

  g = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [Lbox, Lbox])
  Oblique.setBC!(g, :left,   Oblique.NoSlipWall(temperature = TH))
  Oblique.setBC!(g, :right,  Oblique.NoSlipWall(temperature = TC))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(g, :top,    Oblique.NoSlipWall())

  physics = Oblique.LowMachNavierStokes(
              dim = 2, thermo = gas, referencePressure = p0,
              transport = Oblique.NewtonianFluid(law = suth, Pr = Pr),
              force = Oblique.Gravity([0.0, -gval]))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.LinearUpwind(Oblique.Unlimited()),
              scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
              velocityCorrection = Oblique.FaceReconstruction())
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                         tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
              timeDerivative = Oblique.BackwardEuler(),
              outerCorrectors = 4, outerTolerance = 1e-9, correctors = 2)
  # Diffusion time scale ~ rho0 * L^2 * Pr / mu0
  tDiff = rho0 * Lbox^2 * Pr / mu0
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                       ws = Oblique.Workspace(800_000),
                       control = Oblique.StepControl(cfl = 0.8, maxStep = tDiff / 20))
  L = Oblique.layout(physics)
  h0 = Oblique.enthalpy(gas; T = T0)
  for c = 1 : g.nCells
    integ.U[c, 1] = 0.0; integ.U[c, 2] = 0.0; integ.U[c, 3] = 0.0; integ.U[c, L.ih] = h0
  end
  Oblique.sync!(integ)
  mass0 = sum(integ.V[c, L.irho] * Oblique.cellVolume(g, c)
              for c = 1 : g.nCells if Oblique.isOwned(g, c))

  Oblique.solve!(integ, 1.5 * tDiff)

  massEnd = sum(integ.V[c, L.irho] * Oblique.cellVolume(g, c)
                for c = 1 : g.nCells if Oblique.isOwned(g, c))
  pRatio  = Oblique.thermodynamicPressure(integ) / p0
  qLeft   = Oblique.surfaceLoads(integ, :left).heat    # negative (left wall heats fluid)
  qRight  = Oblique.surfaceLoads(integ, :right).heat   # positive (right wall cools fluid)
  # Nusselt number: Nu = q / (k0 * (TH - TC))
  k0   = mu0 * gas.Cp / Pr
  NuH  = -qLeft / (k0 * (TH - TC))
  NuC  =  qRight / (k0 * (TH - TC))

  # Mass conserved to round-off; pressure drops below p0 due to 1/T weighting;
  # left and right wall heat fluxes balance; Nu is ~2.2 at Ra = 1e4, eps = 0.6.
  @test abs(massEnd - mass0) / mass0 < 1e-12
  @test 0.85 < pRatio < 0.99
  @test abs(NuH - NuC) / NuH < 0.02
  @test 1.8 < NuH < 2.7
end

@asfunction @testset "Low-Mach 1D one-step premixed flame matches compressible flame speed" begin
  # Same one-step flame as examples/flame_turbulence_2D.jl (compressible S_L = 17.34 m/s,
  # T_u = 300 K, T_b = 1300 K, rho_u/rho_b = 13/3 ~ 4.33).
  p0  = 1.0e5
  Tu  = 300.0
  Tb  = 1300.0
  gas = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
  mu  = 2.5e-4
  Pr  = 0.72
  rhoU = Oblique.density(gas; p = p0, T = Tu, Y = Oblique.SmallVec((0.0,)))
  Dsp  = mu / (rhoU * Pr)
  uIn  = 17.34
  len  = 0.8e-3

  g = Oblique.CartesianGrid([100], [0.0], [len])
  Oblique.setBC!(g, :left,  Oblique.VelocityInlet(velocity = [uIn], temperature = Tu, Y = [0.0],
                                                  scalars = Oblique.StatedFlux()))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))

  physics = Oblique.LowMachNavierStokes(
              dim = 1, thermo = gas, referencePressure = p0,
              source = Oblique.OneStepReaction(A = 5.5e8, Ta = 5.0e3),
              transport = Oblique.CompositeTransport(
                Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = Pr),
                Oblique.FickianDiffusion(diffusivity = Dsp)))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.LinearUpwind(Oblique.Unlimited()),
              scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
              gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(tol = 1e-11, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.DirectLU(),
              timeDerivative = Oblique.BDF2(),
              outerCorrectors = 4, outerTolerance = 1e-9, correctors = 2)
  # Acoustic step would be ~2e-8 s; low-Mach steps at convective CFL ~ 0.4 (~1e-7 s)
  # with implicit diffusion and implicit reaction linearization.
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                       ws = Oblique.Workspace(400_000),
                       control = Oblique.StepControl(cfl = 0.4, maxStep = 2.0e-7))
  L = Oblique.layout(physics)
  for c = 1 : g.nCells
    x  = Oblique.cellCentroid(g, c)[1]
    Y0 = 0.5 * (1.0 + tanh((x - 0.5 * len) / 2.5e-5))
    T0 = Tu + (Tb - Tu) * Y0
    rho0 = Oblique.density(gas; p = p0, T = T0, Y = Oblique.SmallVec((Y0,)))
    integ.U[c, 1]      = rhoU * uIn / rho0
    integ.U[c, L.iP]   = 0.0
    integ.U[c, L.ih]   = Oblique.enthalpy(gas; T = T0, Y = Oblique.SmallVec((Y0,)))
    integ.U[c, L.iY[1]] = Y0
  end
  Oblique.sync!(integ)

  Oblique.solve!(integ, 3.0e-5)

  # Consumption speed: integral(omega dV) / rhoU, compared to compressible 17.34 m/s.
  omegaInt, Tmax, uOut = 0.0, 0.0, 0.0
  for c = 1 : g.nCells
    Oblique.isOwned(g, c) || continue
    rho   = integ.V[c, L.irho]
    Tcell = integ.V[c, L.iT]
    Y     = integ.U[c, L.iY[1]]
    omegaInt += rho * 5.5e8 * exp(-5.0e3 / Tcell) * (1.0 - Y) * Oblique.cellVolume(g, c)
    Tmax = max(Tmax, Tcell)
    uOut = max(uOut, integ.U[c, 1])
  end
  SL = omegaInt / rhoU

  @test abs(SL - 17.34) / 17.34 < 0.02
  @test abs(Tmax - Tb) < 5.0
  # Burnt gas velocity must accelerate by Tb/Tu = 13/3 ~ 4.33x.
  @test abs(uOut / uIn - Tb / Tu) / (Tb / Tu) < 0.03
end

@asfunction @testset "Low-Mach closed-vessel 1D one-step flame raises thermodynamic pressure" begin
  p0  = 1.0e5
  Tu  = 300.0
  Tb  = 1300.0
  gas = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
  mu  = 2.5e-4
  Pr  = 0.72
  rhoU = Oblique.density(gas; p = p0, T = Tu, Y = Oblique.SmallVec((0.0,)))
  Dsp  = mu / (rhoU * Pr)
  len  = 0.8e-3

  g = Oblique.CartesianGrid([64], [0.0], [len])
  Oblique.setBC!(g, :left,  Oblique.NoSlipWall())
  Oblique.setBC!(g, :right, Oblique.NoSlipWall())

  physics = Oblique.LowMachNavierStokes(
              dim = 1, thermo = gas, referencePressure = p0,
              source = Oblique.OneStepReaction(A = 5.5e8, Ta = 5.0e3),
              transport = Oblique.CompositeTransport(
                Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = Pr),
                Oblique.FickianDiffusion(diffusivity = Dsp)))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.Upwind(),
              scalarConvection = Oblique.Upwind(),
              gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(tol = 1e-11, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.DirectLU(),
              outerCorrectors = 5, outerTolerance = 1e-9, correctors = 2)
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                       ws = Oblique.Workspace(400_000),
                       control = Oblique.StepControl(cfl = 0.4, maxStep = 2.0e-7))
  L = Oblique.layout(physics)
  for c = 1 : g.nCells
    x  = Oblique.cellCentroid(g, c)[1]
    Y0 = 0.5 * (1.0 - tanh((x - 0.15 * len) / 3.0e-5))
    T0 = Tu + (Tb - Tu) * Y0
    integ.U[c, 1]       = 0.0
    integ.U[c, L.iP]    = 0.0
    integ.U[c, L.ih]    = Oblique.enthalpy(gas; T = T0, Y = Oblique.SmallVec((Y0,)))
    integ.U[c, L.iY[1]] = Y0
  end
  Oblique.sync!(integ)
  mass0 = sum(integ.V[c, L.irho] * Oblique.cellVolume(g, c)
              for c = 1 : g.nCells if Oblique.isOwned(g, c))

  Oblique.solve!(integ, 8.0e-6)

  massEnd = sum(integ.V[c, L.irho] * Oblique.cellVolume(g, c)
                for c = 1 : g.nCells if Oblique.isOwned(g, c))
  pEnd = Oblique.thermodynamicPressure(integ)

  @test abs(massEnd - mass0) / mass0 < 1e-12
  @test pEnd > 1.5 * p0
end

# Read a Cantera flame profile from test/data/cantera/flames/<name>.txt.
function _readCanteraFlame(name)
  path = joinpath(@__DIR__, "..", "data", "cantera", "flames", name * ".txt")
  speeds, speed, lewis = Float64[], nothing, Float64[]
  x, T, Y = Float64[], Float64[], Vector{Float64}[]
  for line in eachline(path)
    startswith(line, "#") && continue
    t = split(line)
    isempty(t) && continue
    if t[1] == "speeds"
      speeds = parse.(Float64, t[3:2:end])
    elseif t[1] == "speed"
      speed = parse(Float64, t[2])
    elseif t[1] == "lewis"
      lewis = parse.(Float64, t[2:end])
    elseif t[1] == "point"
      v = parse.(Float64, t[2:end])
      push!(x, v[1]); push!(T, v[3]); push!(Y, v[4:end])
    end
  end
  return (speed = something(speed, speeds[end]), lewis = lewis, x = x, T = T, Y = Y)
end

function _interpFlame(xs, vs, x)
  x <= xs[1] && return vs[1]
  x >= xs[end] && return vs[end]
  i = searchsortedlast(xs, x)
  i == length(xs) && return vs[end]
  w = (x - xs[i]) / (xs[i + 1] - xs[i])
  return (1 - w) * vs[i] + w * vs[i + 1]
end

@asfunction @testset "IsobaricReactor Jacobian, enthalpy conservation and CheckedExec" begin
  mechDir = joinpath(@__DIR__, "..", "data", "mechanisms")

  # 1. Analytic Jacobian vs central finite differences on Burke 2012 and all 10 reaction kinds.
  for (mechFile, p0, T0) in (
      (joinpath(mechDir, "burke2012", "burke2012.yaml"), 1.0e5, 1450.0),
      (joinpath(mechDir, "kinds", "kinds.yaml"),         2.0e5, 1300.0))
    mech = Oblique.readCantera(mechFile)
    gas  = Oblique.IdealGasMixture(mech)
    kin  = Oblique.Kinetics(mech)
    NS   = length(mech.species)
    Y0   = [0.05 + 0.01 * k for k = 1 : NS]
    Y0 ./= sum(Y0)
    y = vcat(Y0, [T0])
    r = Oblique.IsobaricReactor(kin.table, gas, p0, zeros(NS), zeros(NS), zeros(NS))

    f0 = zeros(NS + 1)
    J  = zeros(NS + 1, NS + 1)
    Oblique.stiffJacobian!(J, f0, r, y)

    Jfd = zeros(NS + 1, NS + 1)
    fp, fm = zeros(NS + 1), zeros(NS + 1)
    for j = 1 : NS + 1
      eps = 1e-7 * max(abs(y[j]), 1.0)
      yp = copy(y); yp[j] += eps
      ym = copy(y); ym[j] -= eps
      Oblique.stiffRHS!(fp, r, yp)
      Oblique.stiffRHS!(fm, r, ym)
      Jfd[:, j] = (fp .- fm) ./ (2eps)
    end
    relErr = maximum(abs.(J .- Jfd)) / max(maximum(abs.(Jfd)), 1.0)
    @test relErr < 1e-6
  end

  # 2. Constant-pressure H2-air ignition across every stiff integrator: enthalpy & mass exact.
  mech = Oblique.readCantera(joinpath(mechDir, "burke2012", "burke2012.yaml"))
  gas  = Oblique.IdealGasMixture(mech)
  kin  = Oblique.Kinetics(mech)
  NS   = length(mech.species)
  p0   = 101325.0
  T0   = 1200.0
  X0   = zeros(NS)
  X0[findfirst(==("H2"), mech.species)] = 2.0
  X0[findfirst(==("O2"), mech.species)] = 1.0
  X0[findfirst(==("N2"), mech.species)] = 3.76
  Y0   = [X0[k] * mech.molarMass[k] for k = 1 : NS]
  Y0 ./= sum(Y0)
  h0 = Oblique.enthalpy(gas; T = T0, Y = Oblique.SmallVec(ntuple(k -> Y0[k], Val(NS))))

  r = Oblique.IsobaricReactor(kin.table, gas, p0, zeros(NS), zeros(NS), zeros(NS))
  Tref = 0.0
  for method in (Oblique.Rodas5P(rtol = 1e-8, atol = 1e-12),
                 Oblique.Rodas4(rtol = 1e-8, atol = 1e-12),
                 Oblique.ROS34PW2(rtol = 1e-8, atol = 1e-12),
                 Oblique.SEULEX(rtol = 1e-8, atol = 1e-12),
                 Oblique.AlphaQSS(rtol = 1e-6, atol = 1e-12))
    y   = vcat(Y0, [T0])
    buf = zeros(Oblique.stiffScratch(method, NS + 1))
    w   = Oblique.stiffWork(method, buf, NS + 1)
    out = Oblique.stiffIntegrate!(y, method, r, 1.0e-4, 1.0e-6, w)
    @test out.status == Oblique.STIFF_DONE
    Tend = y[NS + 1]
    Yend = Oblique.SmallVec(ntuple(k -> y[k], Val(NS)))
    hend = Oblique.enthalpy(gas; T = Tend, Y = Yend)
    @test Tend > 2300.0
    @test abs(sum(y[1:NS]) - 1.0) < 1e-8
    @test abs(hend - h0) / max(abs(h0), 1e5) < 1e-6
    if Tref == 0.0
      Tref = Tend
    else
      @test abs(Tend - Tref) / Tref < 5e-3
    end
  end

  # 3. CheckedExec admissibility of reactCellsIsobaric! on a multi-cell grid.
  g = Oblique.CartesianGrid([8], [0.0], [1.0])
  Y0mat = zeros(Float64, g.nCells, NS)
  YOut  = zeros(Float64, g.nCells, NS)
  Tvec  = fill(T0, g.nCells)
  for c = 1 : g.nCells, k = 1 : NS
    Y0mat[c, k] = Y0[k]
  end
  fY      = zeros(Float64, g.nCells, NS)
  fh      = zeros(Float64, g.nCells)
  substep = zeros(Float64, g.nCells)
  ws      = Oblique.Workspace(200_000)
  checked = Oblique.CheckedExec(Oblique.SerialExec())
  method  = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-11)
  fail = Oblique.reactCellsIsobaric!(method, kin, gas, p0, YOut, Y0mat, Tvec, fY, fh,
                                     1.0e-5, substep, g, ws, checked)
  @test fail.code == Oblique.NO_FAILURE
  rep = checked.report
  @test isempty(rep.captures)
  @test isempty(rep.dispatch)
  @test isempty(rep.values)
end

# Consumption speed from fuel mass production rate integral over owned cells.
function _flameConsumptionSpeed(integ, g, kin, gas, iFuel, rhoU, YFuelU)
  L  = Oblique.layout(integ.problem.physics)
  NS = length(L.iY)
  C  = zeros(NS)
  gB = zeros(NS)
  wB = zeros(NS)
  omegaFuel, Tmax, uOut, sumYErr = 0.0, 0.0, 0.0, 0.0
  for c = 1 : g.nCells
    Oblique.isOwned(g, c) || continue
    Tc   = integ.V[c, L.iT]
    rhoc = integ.V[c, L.irho]
    sY   = 0.0
    for k = 1 : NS
      yk   = integ.U[c, L.iY[k]]
      sY  += yk
      C[k] = rhoc * yk * gas.inverseW[k]
    end
    sumYErr = max(sumYErr, abs(sY - 1.0))
    Oblique.speciesGibbs!(gB, gas, Tc)
    Oblique.productionRates!(wB, kin.table, Tc, C, gB)
    omegaFuel += (-wB[iFuel] / gas.inverseW[iFuel]) * Oblique.cellVolume(g, c)
    Tmax = max(Tmax, Tc)
    uOut = max(uOut, integ.U[c, 1])
  end
  return (SL = omegaFuel / (rhoU * YFuelU), Tmax = Tmax, uOut = uOut, sumYErr = sumYErr)
end

@asfunction @testset "Low-Mach 1D Burke 2012 H2 flames: MixtureAveraged, Soret, UnityLewis and CheckedExec" begin
  mech = Oblique.readCantera(joinpath(@__DIR__, "..", "data", "mechanisms", "burke2012", "burke2012.yaml"))
  gas  = Oblique.IdealGasMixture(mech)
  kin  = Oblique.Kinetics(mech)
  fits = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                                 conduction = Oblique.MixtureConductivity(fits))
  fl   = _readCanteraFlame("burke2012_phi0.5_298K_1bar")
  p0   = 1.0e5
  Tu   = fl.T[1]
  NS   = length(mech.species)
  Yu   = fl.Y[1]
  rhoU = Oblique.density(gas; p = p0, T = Tu, Y = Oblique.SmallVec(ntuple(k -> Yu[k], Val(NS))))
  iH2  = findfirst(==("H2"), mech.species)
  xMid = fl.x[findfirst(>=(0.5 * (fl.T[1] + fl.T[end])), fl.T)]

  function runH2Flame(diffModel; exec = Oblique.SerialExec(), tEnd = 5.0e-4)
    len  = 4.5e-3
    nc   = 100
    g    = Oblique.CartesianGrid([nc], [0.0], [len])
    uIn  = fl.speed
    Oblique.setBC!(g, :left,  Oblique.VelocityInlet(velocity = [uIn], temperature = Tu, Y = Yu,
                                                    scalars = Oblique.StatedFlux()))
    Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))

    transport = Oblique.CompositeTransport(fluid, diffModel)
    physics = Oblique.LowMachNavierStokes(
                dim = 1, thermo = gas, referencePressure = p0,
                source = kin, transport = transport)
    space   = Oblique.PressureVelocityFV(
                convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    scheme  = Oblique.PIMPLE(
                momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                  tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
                pressureSolver = Oblique.DirectLU(),
                timeDerivative = Oblique.BDF2(),
                outerCorrectors = 2, outerTolerance = 1e-7, correctors = 2,
                stiffIntegrator = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-11))
    integ = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                         ws = Oblique.Workspace(600_000), exec = exec,
                         control = Oblique.StepControl(cfl = 0.4, maxStep = 2.0e-5))
    L = Oblique.layout(physics)
    for c = 1 : g.nCells
      xc = Oblique.cellCentroid(g, c)[1] - 1.5e-3 + xMid
      Tc = _interpFlame(fl.x, fl.T, xc)
      Yc = _interpFlame(fl.x, fl.Y, xc)
      Ys = Oblique.SmallVec(ntuple(k -> Yc[k], Val(NS)))
      rhoc = Oblique.density(gas; p = p0, T = Tc, Y = Ys)
      integ.U[c, 1]    = rhoU * uIn / rhoc
      integ.U[c, L.iP] = 0.0
      integ.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc, Y = Ys)
      for k = 1 : NS
        integ.U[c, L.iY[k]] = Yc[k]
      end
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, tEnd)
    return _flameConsumptionSpeed(integ, g, kin, gas, iH2, rhoU, Yu[iH2])
  end

  # Mixture-averaged transport under CheckedExec: matches Cantera 0.5272 m/s and is GPU-admissible.
  checked = Oblique.CheckedExec(Oblique.SerialExec())
  rMix = runH2Flame(Oblique.MixtureAveraged(fits); exec = checked)
  @test abs(rMix.SL - fl.speed) / fl.speed < 0.02
  @test abs(rMix.Tmax - fl.T[end]) < 15.0
  @test rMix.sumYErr < 1e-10
  @test rMix.uOut / fl.speed > 4.5
  rep = checked.report
  @test isempty(rep.captures)
  @test isempty(rep.dispatch)
  @test isempty(rep.values)

  # ConstantLewis + Soret relaxes over ~3 flame times from the MixtureAveraged start
  # to ~0.501 m/s (vs 0.5012 m/s in compressible thermodiffusive_2D.jl).
  rSoret = runH2Flame(Oblique.ConstantLewis(fluid, fl.lewis;
                                            soret = Oblique.ThermalDiffusionRatios(mech));
                      tEnd = 3.0e-3)
  @test 0.45 < rSoret.SL < rMix.SL
  @test abs(rSoret.SL - 0.501) / 0.501 < 0.03

  # UnityLewis removes preferential H2 diffusion, strongly lowering lean H2 flame speed.
  rUnity = runH2Flame(Oblique.UnityLewis(fluid); tEnd = 2.0e-4)
  @test 0.15 < rUnity.SL < rSoret.SL
end

@asfunction @testset "Low-Mach 1D Smooke CH4 detailed-chemistry flame (16 species)" begin
  mech = Oblique.readCantera(joinpath(@__DIR__, "..", "data", "mechanisms", "smooke", "smooke.yaml"))
  gas  = Oblique.IdealGasMixture(mech)
  kin  = Oblique.Kinetics(mech)
  fits = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                                 conduction = Oblique.MixtureConductivity(fits))
  fl   = _readCanteraFlame("smooke_phi1")
  p0   = 101325.0
  Tu   = fl.T[1]
  NS   = length(mech.species)
  Yu   = fl.Y[1]
  rhoU = Oblique.density(gas; p = p0, T = Tu, Y = Oblique.SmallVec(ntuple(k -> Yu[k], Val(NS))))
  iCH4 = findfirst(==("CH4"), mech.species)
  xMid = fl.x[findfirst(>=(0.5 * (fl.T[1] + fl.T[end])), fl.T)]

  len = 4.0e-3
  nc  = 100
  g   = Oblique.CartesianGrid([nc], [0.0], [len])
  uIn = fl.speed
  Oblique.setBC!(g, :left,  Oblique.VelocityInlet(velocity = [uIn], temperature = Tu, Y = Yu,
                                                  scalars = Oblique.StatedFlux()))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))

  physics = Oblique.LowMachNavierStokes(
              dim = 1, thermo = gas, referencePressure = p0,
              source = kin,
              transport = Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits)))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.LinearUpwind(Oblique.Unlimited()),
              scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
              gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.DirectLU(),
              timeDerivative = Oblique.BDF2(),
              outerCorrectors = 2, outerTolerance = 1e-7, correctors = 2,
              stiffIntegrator = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-11))
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                       ws = Oblique.Workspace(800_000),
                       control = Oblique.StepControl(cfl = 0.4, maxStep = 2.0e-5))
  L = Oblique.layout(physics)
  for c = 1 : g.nCells
    xc = Oblique.cellCentroid(g, c)[1] - 1.5e-3 + xMid
    Tc = _interpFlame(fl.x, fl.T, xc)
    Yc = _interpFlame(fl.x, fl.Y, xc)
    Ys = Oblique.SmallVec(ntuple(k -> Yc[k], Val(NS)))
    rhoc = Oblique.density(gas; p = p0, T = Tc, Y = Ys)
    integ.U[c, 1]    = rhoU * uIn / rhoc
    integ.U[c, L.iP] = 0.0
    integ.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc, Y = Ys)
    for k = 1 : NS
      integ.U[c, L.iY[k]] = Yc[k]
    end
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 3.0e-4)

  res = _flameConsumptionSpeed(integ, g, kin, gas, iCH4, rhoU, Yu[iCH4])
  TExitRef = _interpFlame(fl.x, fl.T, xMid + (len - 1.5e-3))
  @test abs(res.SL - fl.speed) / fl.speed < 0.03
  @test abs(res.Tmax - TExitRef) < 25.0
  @test res.sumYErr < 1e-10
end

@asfunction @testset "Low-Mach 2D lean H2 flame strip and BDF2 restart bit-identity" begin
  mech = Oblique.readCantera(joinpath(@__DIR__, "..", "data", "mechanisms", "burke2012", "burke2012.yaml"))
  gas  = Oblique.IdealGasMixture(mech)
  kin  = Oblique.Kinetics(mech)
  fits = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                                 conduction = Oblique.MixtureConductivity(fits))
  fl   = _readCanteraFlame("burke2012_phi0.5_298K_1bar")
  p0   = 1.0e5
  Tu   = fl.T[1]
  NS   = length(mech.species)
  Yu   = fl.Y[1]
  rhoU = Oblique.density(gas; p = p0, T = Tu, Y = Oblique.SmallVec(ntuple(k -> Yu[k], Val(NS))))
  xMid = fl.x[findfirst(>=(0.5 * (fl.T[1] + fl.T[end])), fl.T)]

  Lx, Ly = 3.0e-3, 1.5e-3
  function make2DFlame()
    g = Oblique.CartesianGrid([30, 12], [0.0, 0.0], [Lx, Ly]; periodic = (false, true))
    Oblique.setBC!(g, :left,  Oblique.VelocityInlet(velocity = [fl.speed, 0.0], temperature = Tu,
                                                    Y = Yu, scalars = Oblique.StatedFlux()))
    Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
    physics = Oblique.LowMachNavierStokes(
                dim = 2, thermo = gas, referencePressure = p0,
                source = kin,
                transport = Oblique.CompositeTransport(
                  fluid,
                  Oblique.ConstantLewis(fluid, fl.lewis;
                                        soret = Oblique.ThermalDiffusionRatios(mech))))
    space   = Oblique.PressureVelocityFV(
                convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    scheme  = Oblique.PIMPLE(
                momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                  tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
                pressureSolver = Oblique.DirectLU(),
                timeDerivative = Oblique.BDF2(),
                outerCorrectors = 2, outerTolerance = 1e-7, correctors = 2,
                stiffIntegrator = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-11))
    integ = Oblique.init(Oblique.Problem(physics, space), scheme, g;
                         ws = Oblique.Workspace(2_000_000),
                         control = Oblique.StepControl(cfl = 0.4, maxStep = 1.0e-5))
    L = Oblique.layout(physics)
    for c = 1 : g.nCells
      pt = Oblique.cellCentroid(g, c)
      dx = 8.0e-5 * cos(2pi * pt[2] / Ly)
      xc = pt[1] - 1.2e-3 - dx + xMid
      Tc = _interpFlame(fl.x, fl.T, xc)
      Yc = _interpFlame(fl.x, fl.Y, xc)
      Ys = Oblique.SmallVec(ntuple(k -> Yc[k], Val(NS)))
      rhoc = Oblique.density(gas; p = p0, T = Tc, Y = Ys)
      integ.U[c, 1]    = rhoU * fl.speed / rhoc
      integ.U[c, 2]    = 0.0
      integ.U[c, L.iP] = 0.0
      integ.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc, Y = Ys)
      for k = 1 : NS
        integ.U[c, L.iY[k]] = Yc[k]
      end
    end
    Oblique.sync!(integ)
    return g, integ, L
  end

  g1, i1, L = make2DFlame()
  for _ = 1 : 4
    Oblique.step!(i1)
  end
  Oblique.sync!(i1)
  # Verify 2D perturbation creates transverse velocity and stays bounded.
  vMax = maximum(abs(i1.U[c, 2]) for c = 1 : g1.nCells if Oblique.isOwned(g1, c))
  Tmax = maximum(i1.V[c, L.iT]   for c = 1 : g1.nCells if Oblique.isOwned(g1, c))
  @test vMax > 1e-3
  @test 1500.0 < Tmax < 1900.0

  # BDF2 restart bit-identity on owned cells for detailed chemistry.
  g2, i2, _ = make2DFlame()
  for _ = 1 : 2
    Oblique.step!(i2)
  end
  Oblique.sync!(i2)
  mktempdir() do dir
    Oblique.writeRestart(i2, dir)
    g3, i3, _ = make2DFlame()
    Oblique.readRestart!(i3, dir, 2)
    for _ = 1 : 2
      Oblique.step!(i3)
    end
    Oblique.sync!(i3)
    owned = [c for c = 1 : g1.nCells if Oblique.isOwned(g1, c)]
    @test i1.U[owned, :] == i3.U[owned, :]
    @test i1.V[owned, :] == i3.V[owned, :]
    @test Oblique.thermodynamicPressure(i1) == Oblique.thermodynamicPressure(i3)
  end
end

# The flame strip's chemistry shared across ranks: cut in three along the
# stream, the flame in the first two, the ranks share each step's reaction
# under 'ShareCells', a shared cell carrying its transport forcing with its
# state, and every owned cell is the one-rank run's bit for bit, its last
# substep and its substeps too. The solvers are Jacobi's at fixed sweeps, which
# a decomposition does not change.
@asfunction @testset "Low-Mach chemistry shared across ranks" begin
  mech = Oblique.readCantera(joinpath(@__DIR__, "..", "data", "mechanisms", "burke2012", "burke2012.yaml"))
  gas  = Oblique.IdealGasMixture(mech)
  fits = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                                 conduction = Oblique.MixtureConductivity(fits))
  fl   = _readCanteraFlame("burke2012_phi0.5_298K_1bar")
  p0   = 1.0e5
  NS   = length(mech.species)
  Yu   = fl.Y[1]
  rhoU = Oblique.density(gas; p = p0, T = fl.T[1], Y = Oblique.SmallVec(ntuple(k -> Yu[k], Val(NS))))
  xMid = fl.x[findfirst(>=(0.5 * (fl.T[1] + fl.T[end])), fl.T)]
  Lx, Ly = 3.0e-3, 1.5e-3
  physics = Oblique.LowMachNavierStokes(dim = 2, thermo = gas, referencePressure = p0, source = Oblique.Kinetics(mech),
                                        transport = Oblique.CompositeTransport(fluid, Oblique.ConstantLewis(fluid, fl.lewis)))
  space = Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                     scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  problem = Oblique.Problem(physics, space)
  L = Oblique.layout(physics)
  schemeOf(sharing) = Oblique.PIMPLE(momentumSolver = Oblique.Jacobi(nSweeps = 20),
                                     pressureSolver = Oblique.Jacobi(nSweeps = 80),
                                     timeDerivative = Oblique.BDF2(), outerCorrectors = 2, correctors = 2,
                                     stiffIntegrator = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-11), sharing = sharing)
  dec(nRanks) = Oblique.CartesianDecomposition([30, 12], [0.0, 0.0], [Lx, Ly]; nRanks = nRanks, procs = (nRanks, 1),
                                               periodic = (false, true),
                                               haloDepth = Oblique.haloDepth(problem, schemeOf(Oblique.KeepCells())))
  function flameOn(g, sharing)
    Oblique.setBC!(g, :left,  Oblique.VelocityInlet(velocity = [fl.speed, 0.0], temperature = fl.T[1],
                                                    Y = Yu, scalars = Oblique.StatedFlux()))
    Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
    integ = Oblique.init(problem, schemeOf(sharing), g; ws = Oblique.Workspace(2_000_000),
                         control = Oblique.StepControl(cfl = 0.4, maxStep = 1.0e-5))
    for c = 1 : g.nCells
      pt = Oblique.cellCentroid(g, c)
      xc = pt[1] - 1.2e-3 - 8.0e-5 * cos(2pi * pt[2] / Ly) + xMid
      Tc = _interpFlame(fl.x, fl.T, xc)
      Yc = _interpFlame(fl.x, fl.Y, xc)
      Ys = Oblique.SmallVec(ntuple(k -> Yc[k], Val(NS)))
      rhoc = Oblique.density(gas; p = p0, T = Tc, Y = Ys)
      integ.U[c, 1]    = rhoU * fl.speed / rhoc
      integ.U[c, 2]    = 0.0
      integ.U[c, L.iP] = 0.0
      integ.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc, Y = Ys)
      for k = 1 : NS
        integ.U[c, L.iY[k]] = Yc[k]
      end
    end
    Oblique.sync!(integ)
    return integ
  end
  cellState(run, c) = (run.U[c, :], run.data.cache.substep[c], run.data.cache.reactionCost[c])

  one = flameOn(Oblique.partitionedGrid(dec(1), 0), Oblique.ShareCells())
  for _ = 1 : 3
    Oblique.step!(one)
  end
  Oblique.sync!(one)
  ref = Dict(Oblique.globalCellId(one.grid, c) => cellState(one, c) for c in Oblique.ownedCells(one.grid))

  grids, world = Oblique.loopbackGrids(dec(3))
  runs, moved = Vector{Any}(undef, 3), zeros(Int, 3)
  Oblique.lockstep(world) do r
    runs[r] = flameOn(grids[r], Oblique.ShareCells(tolerance = 0.0))
    for _ = 1 : 2
      Oblique.step!(runs[r])
    end
    share = Oblique.shareCells(Oblique.ShareCells(tolerance = 0.0), grids[r], runs[r].data.cache.reactionCost)
    moved[r] = share === nothing ? 0 : Oblique.nSent(share)
    Oblique.step!(runs[r])
    Oblique.sync!(runs[r])
  end
  @test sum(moved) > 0
  @test all(cellState(runs[r], c) == ref[Oblique.globalCellId(g, c)] for (r, g) in enumerate(grids)
            for c in Oblique.ownedCells(g))
  @test Oblique.stableName(schemeOf(Oblique.KeepCells())) == Oblique.stableName(schemeOf(Oblique.ShareCells()))
end

@asfunction @testset "Low-Mach DilatationContinuity and chemistrySkipTolerance" begin
  p0  = 101325.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)

  # 1. Sharp 4:1 inviscid density contact in uniform u = 1 flow: DilatationContinuity
  #    holds uniform velocity to round-off (zero numerical-diffusion dilatation wiggle).
  g = Oblique.CartesianGrid([40], [0.0], [1.0]; periodic = (true,))
  phys = Oblique.LowMachNavierStokes(dim = 1, thermo = gas, referencePressure = p0)
  sp   = Oblique.PressureVelocityFV(convection = Oblique.Upwind(),
                                    scalarConvection = Oblique.Upwind(),
                                    gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  chk  = Oblique.CheckedExec(Oblique.SerialExec())
  sc   = Oblique.PIMPLE(momentumSolver = Oblique.BiCGStab(tol = 1e-12, norm = Oblique.ScaledMaxNorm()),
                        pressureSolver = Oblique.DirectLU(),
                        continuity = Oblique.DilatationContinuity(),
                        outerCorrectors = 3, correctors = 2)
  integ = Oblique.init(Oblique.Problem(phys, sp), sc, g;
                       ws = Oblique.Workspace(200_000), exec = chk,
                       control = Oblique.StepControl(cfl = 0.4, maxStep = 0.01))
  L = Oblique.layout(phys)
  for c = 1 : g.nCells
    x  = Oblique.cellCentroid(g, c)[1]
    Tc = (0.3 <= x <= 0.6) ? 1200.0 : 300.0
    integ.U[c, 1]    = 1.0
    integ.U[c, L.iP] = 0.0
    integ.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc)
  end
  Oblique.sync!(integ)
  for _ = 1 : 10
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  uErr = maximum(abs(integ.U[c, 1] - 1.0) for c = 1 : g.nCells if Oblique.isOwned(g, c))
  @test uErr < 1e-12
  @test isempty(chk.report.captures)
  @test isempty(chk.report.dispatch)
  @test isempty(chk.report.values)

  # 2. Closed-vessel heating under DilatationContinuity: exact mass conservation and p0 rise.
  gc = Oblique.CartesianGrid([16], [0.0], [0.02])
  Oblique.setBC!(gc, :left,  Oblique.NoSlipWall(temperature = 600.0))
  Oblique.setBC!(gc, :right, Oblique.NoSlipWall(temperature = 600.0))
  physC = Oblique.LowMachNavierStokes(
            dim = 1, thermo = gas, referencePressure = p0,
            transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2e-4), Pr = 0.7))
  integC = Oblique.init(Oblique.Problem(physC, sp), sc, gc;
                        ws = Oblique.Workspace(200_000),
                        control = Oblique.StepControl(cfl = 0.5, maxStep = 5e-3))
  Lc = Oblique.layout(physC)
  for c = 1 : gc.nCells
    integC.U[c, 1]     = 0.0
    integC.U[c, Lc.iP] = 0.0
    integC.U[c, Lc.ih] = Oblique.enthalpy(gas; T = 300.0)
  end
  Oblique.sync!(integC)
  m0 = sum(integC.V[c, Lc.irho] * Oblique.cellVolume(gc, c)
           for c = 1 : gc.nCells if Oblique.isOwned(gc, c))
  Oblique.solve!(integC, 0.25)
  m1 = sum(integC.V[c, Lc.irho] * Oblique.cellVolume(gc, c)
           for c = 1 : gc.nCells if Oblique.isOwned(gc, c))
  @test abs(m1 - m0) / m0 < 1e-12
  @test 1.8 < Oblique.thermodynamicPressure(integC) / p0 < 2.0

  # 3. Detailed-chemistry 1D H2 flame under DilatationContinuity and chemistrySkipTolerance = 1e-6.
  mech = Oblique.readCantera(joinpath(@__DIR__, "..", "data", "mechanisms", "burke2012", "burke2012.yaml"))
  mgas = Oblique.IdealGasMixture(mech)
  kin  = Oblique.Kinetics(mech)
  fits = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                                 conduction = Oblique.MixtureConductivity(fits))
  fl   = _readCanteraFlame("burke2012_phi0.5_298K_1bar")
  pF   = 1.0e5
  Tu   = fl.T[1]
  NS   = length(mech.species)
  Yu   = fl.Y[1]
  rhoU = Oblique.density(mgas; p = pF, T = Tu, Y = Oblique.SmallVec(ntuple(k -> Yu[k], Val(NS))))
  iH2  = findfirst(==("H2"), mech.species)
  xMid = fl.x[findfirst(>=(0.5 * (fl.T[1] + fl.T[end])), fl.T)]
  for (cont, skipTol) in ((Oblique.DilatationContinuity(), 0.0),
                          (Oblique.MassFluxContinuity(),   1e-6))
    gf = Oblique.CartesianGrid([100], [0.0], [4.5e-3])
    Oblique.setBC!(gf, :left,  Oblique.VelocityInlet(velocity = [fl.speed], temperature = Tu,
                                                     Y = Yu, scalars = Oblique.StatedFlux()))
    Oblique.setBC!(gf, :right, Oblique.PressureOutlet(pressure = 0.0))
    physF = Oblique.LowMachNavierStokes(
              dim = 1, thermo = mgas, referencePressure = pF, source = kin,
              transport = Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits)))
    spF = Oblique.PressureVelocityFV(
            convection = Oblique.LinearUpwind(Oblique.Unlimited()),
            scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
            gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    scF = Oblique.PIMPLE(
            momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                              tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
            pressureSolver = Oblique.DirectLU(), timeDerivative = Oblique.BDF2(),
            continuity = cont, chemistrySkipTolerance = skipTol,
            outerCorrectors = 2, outerTolerance = 1e-7, correctors = 2,
            stiffIntegrator = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-11))
    integF = Oblique.init(Oblique.Problem(physF, spF), scF, gf;
                          ws = Oblique.Workspace(600_000),
                          control = Oblique.StepControl(cfl = 0.4, maxStep = 2.0e-5))
    Lf = Oblique.layout(physF)
    for c = 1 : gf.nCells
      xc = Oblique.cellCentroid(gf, c)[1] - 1.5e-3 + xMid
      Tc = _interpFlame(fl.x, fl.T, xc)
      Yc = _interpFlame(fl.x, fl.Y, xc)
      Ys = Oblique.SmallVec(ntuple(k -> Yc[k], Val(NS)))
      rhoc = Oblique.density(mgas; p = pF, T = Tc, Y = Ys)
      integF.U[c, 1]     = rhoU * fl.speed / rhoc
      integF.U[c, Lf.iP] = 0.0
      integF.U[c, Lf.ih] = Oblique.enthalpy(mgas; T = Tc, Y = Ys)
      for k = 1 : NS
        integF.U[c, Lf.iY[k]] = Yc[k]
      end
    end
    Oblique.sync!(integF)
    Oblique.solve!(integF, 4.0e-4)
    res = _flameConsumptionSpeed(integF, gf, kin, mgas, iH2, rhoU, Yu[iH2])
    @test abs(res.SL - fl.speed) / fl.speed < 0.02
    @test abs(res.Tmax - fl.T[end]) < 15.0
  end
end

@asfunction @testset "Low-Mach LES subgrid models and modelled walls" begin
  p0  = 101325.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  sp  = Oblique.PressureVelocityFV(
          convection = Oblique.Upwind(), scalarConvection = Oblique.Upwind(),
          gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  sc  = Oblique.PIMPLE(
          momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                            tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
          pressureSolver = Oblique.DirectLU(),
          outerCorrectors = 2, correctors = 2)

  for sgs in (Oblique.Smagorinsky(), Oblique.WALE(), Oblique.DynamicSmagorinsky(),
              Oblique.KEquation())
    g = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false))
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 300.0, model = Oblique.WallFunction()))
    Oblique.setBC!(g, :top,    Oblique.NoSlipWall(temperature = 500.0, model = Oblique.WallFunction()))
    phys = Oblique.LowMachNavierStokes(
             dim = 2, thermo = gas, referencePressure = p0,
             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1e-3),
                                                Pr = 0.71, subgrid = sgs),
             force = Oblique.UniformForce([1.0, 0.0]))
    chk = Oblique.CheckedExec(Oblique.SerialExec())
    integ = Oblique.init(Oblique.Problem(phys, sp), sc, g;
                         ws = Oblique.Workspace(400_000), exec = chk,
                         control = Oblique.StepControl(cfl = 0.4, maxStep = 0.05))
    L = Oblique.layout(phys)
    for c = 1 : g.nCells
      y = Oblique.cellCentroid(g, c)[2]
      integ.U[c, 1]    = 4.0 * y * (1.0 - y)
      integ.U[c, 2]    = 0.0
      integ.U[c, L.iP] = 0.0
      integ.U[c, L.ih] = Oblique.enthalpy(gas; T = 300.0 + 200.0 * y)
      for k in L.iK
        integ.U[c, k] = 1e-3
      end
    end
    Oblique.sync!(integ)
    for _ = 1 : 3
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
    E = Oblique.eddyViscosity(integ)
    @test all(isfinite, integ.U)
    @test maximum(E) > 0.0
    @test minimum(E) >= 0.0
    if !isempty(L.iK)
      @test all(integ.U[c, L.iK[1]] >= 0.0 for c = 1 : g.nCells if Oblique.isOwned(g, c))
    end
    @test isempty(chk.report.captures)
    @test isempty(chk.report.dispatch)
    @test isempty(chk.report.values)
  end
end

@asfunction @testset "Low-Mach unstructured (Corrected), OctreeGrid + Regrid, and cut cells" begin
  p0  = 101325.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)

  # 1. Skewed unstructured 2D heated duct with Corrected() faceGradient.
  gU = smallUnstruct(10, 6)
  Oblique.setBC!(gU, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
  Oblique.setBC!(gU, :right,  Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(gU, :bottom, Oblique.NoSlipWall(temperature = 600.0))
  Oblique.setBC!(gU, :top,    Oblique.NoSlipWall(temperature = 600.0))
  phys = Oblique.LowMachNavierStokes(
           dim = 2, thermo = gas, referencePressure = p0,
           transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(5e-3), Pr = 0.71))
  spC  = Oblique.PressureVelocityFV(
           convection = Oblique.Upwind(), scalarConvection = Oblique.Upwind(),
           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
           faceGradient = Oblique.Corrected())
  scC  = Oblique.PIMPLE(
           momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                             tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
           pressureSolver = Oblique.DirectLU(),
           outerCorrectors = 3, correctors = 2, nonOrthogonalCorrectors = 0)
  iU = Oblique.init(Oblique.Problem(phys, spC), scC, gU;
                    ws = Oblique.Workspace(400_000),
                    control = Oblique.StepControl(cfl = 0.4, maxStep = 0.05))
  L = Oblique.layout(phys)
  for c = 1 : gU.nCells
    iU.U[c, 1] = 1.0; iU.U[c, 2] = 0.0; iU.U[c, L.iP] = 0.0
    iU.U[c, L.ih] = Oblique.enthalpy(gas; T = 300.0)
  end
  Oblique.sync!(iU)
  for _ = 1 : 5
    Oblique.step!(iU)
  end
  Oblique.sync!(iU)
  TmaxU = maximum(iU.V[c, L.iT] for c = 1 : gU.nCells if Oblique.isOwned(gU, c))
  uMaxU = maximum(iU.U[c, 1]    for c = 1 : gU.nCells if Oblique.isOwned(gU, c))
  @test all(isfinite, iU.U)
  @test 310.0 < TmaxU < 605.0
  @test uMaxU > 1.05

  # 2. OctreeGrid + Regrid following a thermal front.
  gO = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.5]; level = 3, maxLevel = 4)
  Oblique.setBC!(gO, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
  Oblique.setBC!(gO, :right,  Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(gO, :bottom, Oblique.SlipWall())
  Oblique.setBC!(gO, :top,    Oblique.SlipWall())
  crit = Oblique.JumpCriterion(s -> view(s.U, :, L.ih))
  ad   = Oblique.Adaptation(criterion = crit, maxLevel = 4, minLevel = 2,
                            refineAbove = 0.15, coarsenBelow = 0.03, interval = 2)
  iO   = Oblique.init(Oblique.Problem(phys, spC), scC, gO;
                      ws = Oblique.Workspace(800_000),
                      control = Oblique.StepControl(cfl = 0.4, maxStep = 0.03),
                      callbacks = (Oblique.Regrid(ad),))
  for c = 1 : gO.nCells
    x  = Oblique.cellCentroid(gO, c)[1]
    Tc = 300.0 + 300.0 * 0.5 * (1.0 + tanh((x - 0.35) / 0.08))
    iO.U[c, 1] = 1.0; iO.U[c, 2] = 0.0; iO.U[c, L.iP] = 0.0
    iO.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc)
  end
  Oblique.sync!(iO)
  nBefore = gO.nCells
  for _ = 1 : 4
    Oblique.step!(iO)
  end
  Oblique.sync!(iO)
  @test gO.nCells != nBefore
  @test all(isfinite, iO.U)
  @test all(250.0 < iO.V[c, L.iT] < 650.0 for c = 1 : gO.nCells if Oblique.isOwned(gO, c))

  # 3. Cut-cell hot cylinder in a low-Mach crossflow (embedBoundary! on OctreeGrid).
  gCut = Oblique.OctreeGrid([0.0, 0.0], [1.6, 1.0]; level = 4)
  Oblique.embedBoundary!(gCut, Oblique.Sphere([0.6, 0.5], 0.18); names = :body,
                         redistribute = false)
  Oblique.setBC!(gCut, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
  Oblique.setBC!(gCut, :right,  Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(gCut, :bottom, Oblique.SlipWall())
  Oblique.setBC!(gCut, :top,    Oblique.SlipWall())
  Oblique.setBC!(gCut, :body,   Oblique.NoSlipWall(temperature = 600.0))
  iCut = Oblique.init(Oblique.Problem(phys, spC), scC, gCut;
                      ws = Oblique.Workspace(800_000),
                      control = Oblique.StepControl(cfl = 0.4, maxStep = 0.04))
  for c = 1 : gCut.nCells
    iCut.U[c, 1] = 1.0; iCut.U[c, 2] = 0.0; iCut.U[c, L.iP] = 0.0
    iCut.U[c, L.ih] = Oblique.enthalpy(gas; T = 300.0)
  end
  Oblique.sync!(iCut)
  for _ = 1 : 5
    Oblique.step!(iCut)
  end
  Oblique.sync!(iCut)
  TmaxCut = maximum(iCut.V[c, L.iT] for c = 1 : gCut.nCells if Oblique.isOwned(gCut, c))
  @test all(isfinite, iCut.U)
  @test 310.0 < TmaxCut < 610.0
end
