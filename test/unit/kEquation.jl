# The k-equation model: the subgrid kinetic energy as a scalar of the state of
# its own, its production and dissipation as the second member of a source, its
# floor as the second member of a constraint, on both physics.

kFluid(; mu = 1.0e-3, Ck = 0.094, Ce = 1.048, sigmak = 1.0, filter = Oblique.CubeRootVolume()) =
  Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.72,
                     subgrid = Oblique.KEquation(Ck = Ck, Ce = Ce, sigmak = sigmak, filter = filter))

kSpace(; flux = Oblique.KEEPFlux(), reconstruction = Oblique.CellStates()) =
  Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction,
                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), faceGradient = Oblique.Corrected())

kProblem(; dim = 2, fluid = kFluid(), space = kSpace(), kw...) =
  Oblique.Problem(Oblique.NavierStokes(; dim = dim, thermo = TEST_GAS, transport = fluid, kw...), space)

# Each cell of a compressible run set to (T, u, P, k) at its value location.
function setKField!(integ, field)
  physics, g = integ.physics, integ.grid
  for c = 1 : g.nCells
    T, u, P, k = field(Oblique.valueLocation(g, c))
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, P / (TEST_GAS.R * T), u, T, Float64[]; K = [k])
  end
  return integ
end

# Each column of U summed over the owned cells by volume.
kTotals(integ) = (g = integ.grid;
                  [sum(integ.U[c, k] * Oblique.cellVolume(g, c) for c = 1 : g.nCells if Oblique.isOwned(g, c))
                   for k = 1 : size(integ.U, 2)])

# The subgrid energy of the owned cells.
kOwned(integ) = (g = integ.grid; K = Oblique.layout(integ.physics).iK[1];
                 [integ.V[c, K] for c = 1 : g.nCells if Oblique.isOwned(g, c)])

# The incompressible flow with the model, and its run.
kPisoProblem(; rho = 1.0, mu = 1.0e-5, passiveScalars = 0, diffusivity = 0.0,
             convection = Oblique.LinearUpwind(Oblique.BarthJespersen()), sgs = Oblique.KEquation(), dim = 2) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = dim, density = rho, viscosity = mu, subgrid = sgs,
                                             passiveScalars = passiveScalars, diffusivity = diffusivity),
              Oblique.PressureVelocityFV(convection = convection, faceGradient = Oblique.Corrected(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

kPisoRun(g, problem, scheme; cfl = 0.5, maxStep = Inf, exec = Oblique.SerialExec(), T = Float64) =
  Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * g.nCells; T = T), exec = exec,
           control = Oblique.StepControl(cfl = cfl, maxStep = maxStep, endPolicy = Oblique.LandOnEnd()))

kSteps!(integ, n) = (Oblique.sync!(integ); for _ = 1 : n; Oblique.step!(integ); end; Oblique.sync!(integ); integ)

# The square root of the subgrid energy in a homogeneous shear of rate gamma,
# s' = a - b s^2 with a = Ck Delta gamma^2 / 2 and b = Ce / (2 Delta), from s0.
function shearEnergy(m, delta, gamma, k0, t)
  a, b = m.Ck * delta * gamma^2 / 2, m.Ce / (2 * delta)
  r = sqrt(a / b)
  return (r * tanh(sqrt(a * b) * t + atanh(sqrt(k0) / r)))^2
end

# ...and its decay from rest, k0 / (1 + t / tau)^2 with tau = 2 Delta / (Ce sqrt(k0)).
decayEnergy(m, delta, k0, t) = k0 / (1 + m.Ce * sqrt(k0) * t / (2 * delta))^2

# The model: its constants, its one scalar after the passive ones on both
# physics, the conditions that state it, and a restart's signature, which names
# it where there is one and is what it was where there is none.
@asfunction @testset "The k-equation: its scalar, its conditions and its signature" begin
  m = Oblique.KEquation()
  @test (m.Ck, m.Ce, m.sigmak) == (0.094, 1.048, 1.0) && isbits(m) && isbits(kFluid())
  @test Oblique.nModelScalars(m) == 1 && Oblique.nModelScalars(Oblique.WALE()) == 0
  @test Oblique.nModelScalars(Oblique.NoSubgrid()) == 0
  @test Oblique.withFloatType(Float32, kFluid()).subgrid isa Oblique.KEquation{Float32, Oblique.CubeRootVolume}
  @test_throws ErrorException Oblique.KEquation(Ck = -1.0)
  @test_throws ErrorException Oblique.KEquation(Ce = -1.0)
  @test_throws ErrorException Oblique.KEquation(sigmak = 0.0)

  physics = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = kFluid(), passiveScalars = 2)
  L = Oblique.layout(physics)
  @test Oblique.nVars(physics) == 7 && Oblique.nComposition(physics) == 0
  @test L.irhoS == 5:7 && L.irhoZ == 5:6 && L.irhoK == 7:7 && isempty(L.irhoY)
  @test L.iS == 7:9 && L.iZ == 7:8 && L.iK == 9:9
  plain = Oblique.Euler(dim = 2, thermo = TEST_GAS, nScalars = 1, passiveScalars = 1)
  Lp = Oblique.layout(plain)
  @test Lp.irhoY == 5:5 && Lp.irhoZ == 6:6 && isempty(Lp.irhoK) && Oblique.nVars(plain) == 6
  reacting = Oblique.NavierStokes(dim = 1, thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6),
                              nScalars = 1, transport = kFluid())
  @test Oblique.layout(reacting).irhoY == 4:4 && Oblique.layout(reacting).irhoK == 5:5
  @test Oblique.nComposition(reacting) == 1

  grid = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0])
  sig(problem) = Oblique.equationSignature(testRun(problem, Oblique.SSPRK3(), grid))
  @test occursin("scalars 1, passive 0, model 1;", sig(kProblem()))
  @test occursin("KEquation{Float64,CubeRootVolume}", sig(kProblem()))
  @test occursin("scalars 3, passive 2, model 1;", sig(kProblem(passiveScalars = 2)))
  @test occursin("Euler; dim 2; scalars 0; float Float64", sig(Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS),
                                                                            kSpace())))
  @test occursin("scalars 1, passive 1;", sig(Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS,
                                                                    passiveScalars = 1), kSpace())))

  # An inflow states the model's scalar, and one that does not is refused.
  open(bc) = (g = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0]);
              foreach(k -> Oblique.setBC!(g, k, k == :left ? bc : Oblique.SlipWall()), keys(g.boundaryGroup));
              integ = setKField!(testRun(kProblem(), Oblique.SSPRK3(), g), x -> (300.0, [10.0, 0.0], 1.0e5, 0.5));
              Oblique.sync!(integ))
  inflow(; kw...) = Oblique.Inlet(; pressure = 1.0e5, density = 1.2, velocity = [10.0, 0.0], kw...)
  @test occursin("K has 0", refusalOf(() -> open(inflow())))
  @test refusalOf(() -> open(inflow(K = [0.5]))) == ""
  @test occursin("K has 0", refusalOf(() -> open(Oblique.TotalPressure(totalPressure = 1.1e5,
                                                                    totalTemperature = 300.0,
                                                                    velocity = [1.0, 0.0]))))
  @test occursin("K has 2", refusalOf(() -> open(Oblique.Pressure(pressure = 1.0e5, density = 1.2,
                                                               velocity = [1.0, 0.0], K = [1.0, 2.0]))))
  @test occursin("K has 0", refusalOf(() -> open(Oblique.NonReflectingInlet(velocity = [10.0, 0.0],
                                                                         temperature = 300.0, length = 1.0))))

  # Under PISO the scalar follows the passive ones, diffusing at the kinematic
  # viscosity with its own Schmidt number.
  ip = Oblique.IncompressibleNavierStokes(dim = 2, density = 2.0, viscosity = 0.01, passiveScalars = 1,
                                      diffusivity = 1.0e-3, Sct = 0.5,
                                      subgrid = Oblique.KEquation(sigmak = 0.8))
  Li = Oblique.layout(ip)
  @test Li.iZ == 4:4 && Li.iK == 5:5 && Oblique.nVars(ip) == 5
  @test ip.diffusivity == SV{2,Float64}((1.0e-3, 0.005)) && ip.Sct == SV{2,Float64}((0.5, 0.8))
  @test Oblique.layout(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01)).iZ == 4:3
  walled(bc) = (g = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0]);
                foreach(k -> Oblique.setBC!(g, k, k == :left ? bc : Oblique.NoSlipWall()), keys(g.boundaryGroup)); g)
  @test occursin("K has 0", refusalOf(() -> Oblique.sync!(kPisoRun(walled(Oblique.VelocityInlet(velocity = [1.0, 0.0],
                                                                                         Z = [0.0])),
                                                               Oblique.Problem(ip, kPisoProblem().space),
                                                               directPISO()))))
  @test occursin("subgrid KEquation{Float64,CubeRootVolume};",
                 Oblique.equationSignature(kPisoRun(walled(Oblique.NoSlipWall()), kPisoProblem(), directPISO())))
end

# The eddy viscosity is the state's, 'rho Ck Delta sqrt(k)', none where k is
# not positive; the subgrid energy diffuses by 'mu + mu_t / sigmak' and its
# isotropic stress, '2 rho k / 3', pushes on a face as a pressure and works; a
# composite's species diffusion leaves the model's scalar to the model.
@asfunction @testset "The k-equation's eddy viscosity and transport" begin
  sgs     = Oblique.KEquation(Ck = 0.1, sigmak = 0.8)
  fluid   = kFluid(mu = 2.0e-3, Ck = 0.1, sigmak = 0.8)
  problem = kProblem(fluid = fluid)
  g = Oblique.CartesianGrid([16, 8], [0.0, 0.0], [2.0, 1.0])
  foreach(k -> Oblique.setBC!(g, k, Oblique.SlipWall()), keys(g.boundaryGroup))
  integ = testRun(problem, Oblique.SSPRK3(), g)
  a, k0 = 0.7, 2.0
  setKField!(integ, x -> (300.0, [0.0, 0.0], 1.0e5, k0 + a * x[1]))
  Oblique.sync!(integ)
  rho, delta = 1.0e5 / (TEST_GAS.R * 300.0), 0.125
  E = Oblique.eddyViscosity(integ)
  own = [c for c = 1 : g.nCells if Oblique.isOwned(g, c)]
  @test maximum(abs(E[c] - rho * 0.1 * delta * sqrt(k0 + a * Oblique.cellCentroid(g, c)[1])) for c in own) <
        1.0e-14 * rho * delta * 2
  F, F_f = viscousRate(integ)
  L = Oblique.layout(problem.physics)
  mesh = Oblique.gridView(g)
  inner = [f for f = 1 : Oblique.nComputedFaces(g)
           if Oblique.isOwned(g, Oblique.LCell(mesh, f)) && Oblique.isOwned(g, Oblique.RCell(mesh, f))]
  for f in inner
    cL, cR = Oblique.LCell(mesh, f), Oblique.RCell(mesh, f)
    n  = Oblique.faceNormal(mesh, f)
    kf = (integ.V[cL, L.iK[1]] + integ.V[cR, L.iK[1]]) / 2
    mutf = (E[cL] + E[cR]) / 2
    @test F_f[f, L.irhoK[1]] ≈ -(2.0e-3 + mutf / 0.8) * a * n[1] rtol = 1.0e-10
    @test F_f[f, L.irhou[1]] ≈ 2 * rho * kf / 3 * n[1] atol = 1.0e-10 * rho * kf
    @test F_f[f, L.irhou[2]] ≈ 2 * rho * kf / 3 * n[2] atol = 1.0e-10 * rho * kf
  end
  # A slip wall's face takes the cell's isotropic stress, normal to it, and
  # carries no subgrid energy.
  bottom = g.boundaryGroup[:bottom]
  for ib = 1 : bottom.nf
    f, c = bottom.bface[ib], bottom.bcell[ib]
    @test F_f[f, L.irhoK[1]] == 0.0
    @test F_f[f, L.irhou[2]] ≈ 2 * rho * integ.V[c, L.iK[1]] / 3 rtol = 1.0e-12
  end

  # Under 'FickianDiffusion' beside it a passive scalar diffuses and the
  # model's scalar does not, by Fick's law.
  both = Oblique.CompositeTransport(fluid, Oblique.FickianDiffusion(diffusivity = 0.05))
  pb = kProblem(fluid = both, passiveScalars = 1)
  @test Oblique.nTransportGradients(both, pb.physics) == 1 + 2 + 1 + 1
  ib = testRun(pb, Oblique.SSPRK3(), g)
  for c = 1 : g.nCells
    x = Oblique.valueLocation(g, c)
    Oblique.setConservedFromPrimitive!(pb.physics, ib.U, c, rho, [0.0, 0.0], 300.0, Float64[];
                                   Z = [0.0], K = [k0 + a * x[1]])
  end
  Oblique.sync!(ib)
  _, Fb = viscousRate(ib)
  Lb = Oblique.layout(pb.physics)
  @test Fb[inner, Lb.irhoK[1]] ≈ F_f[inner, L.irhoK[1]] rtol = 1.0e-12
  @test all(iszero, Fb[inner, Lb.irhoZ[1]])
end

# What the subgrid energy gains the total energy loses, so a closed box keeps
# 'rho E + rho k' and its mass to round-off, on the box and with the finite
# differences, under each explicit scheme, while the energy moves between the
# two; and the work the subgrid stress does on the resolved flow, which a split
# flux with no viscosity leaves as the only change of its kinetic energy, is the
# production the model gains, to the order of the mesh.
@asfunction @testset "The k-equation conserves rho E + rho k" begin
  vortex(x) = (300.0 + 10.0 * sin(2pi * x[1]) * sin(2pi * x[2]),
               40.0 .* [sin(2pi * x[1]) * cos(2pi * x[2]), -cos(2pi * x[1]) * sin(2pi * x[2])] .+ [15.0, 0.0],
               1.0e5, 20.0 * (1 + 0.5 * sin(2pi * x[1] + 1.0) * cos(2pi * x[2])))
  periodicBox(problem, scheme, N, order = nothing) =
    Oblique.partitionedGrid(Oblique.CartesianDecomposition([N, N], [0.0, 0.0], [1.0, 1.0]; nRanks = 1,
                                                   periodic = (true, true),
                                                   haloDepth = Oblique.haloDepth(problem, scheme)), 0)
  for (label, problem, scheme) in
      (("split flux, SSPRK3", kProblem(), Oblique.SSPRK3()),
       ("Roe and Barth-Jespersen, MUSCL-Hancock",
        kProblem(space = kSpace(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen())), Oblique.MUSCLHancock()),
       ("finite differences, order 6",
        kProblem(space = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())), Oblique.SSPRK3()))
    @testset "$label" begin
      g = periodicBox(problem, scheme, 16)
      integ = setKField!(testRun(problem, scheme, g; cfl = 0.5), vortex)
      Oblique.sync!(integ)
      L = Oblique.layout(problem.physics)
      before = kTotals(integ)
      for _ = 1 : 20; Oblique.step!(integ); end
      after = kTotals(integ)
      @test abs(after[L.irho] - before[L.irho]) < 1.0e-14 * before[L.irho]
      total = before[L.irhoEt] + before[L.irhoK[1]]
      @test abs(after[L.irhoEt] + after[L.irhoK[1]] - total) < 1.0e-14 * total
      @test abs(after[L.irhoK[1]] - before[L.irhoK[1]]) > 1.0e-3 * before[L.irhoK[1]]
    end
  end

  # The resolved kinetic energy's rate at the start against the production,
  # 'Ce = 0', at a uniform pressure, under the split flux and no viscosity.
  function mismatch(N)
    problem = kProblem(fluid = kFluid(mu = 0.0, Ce = 0.0))
    g = periodicBox(problem, Oblique.SSPRK3(), N)
    integ = setKField!(testRun(problem, Oblique.SSPRK3(), g), x -> (300.0, vortex(x)[2] .- [15.0, 0.0], 1.0e5,
                                                                 vortex(x)[4]))
    Oblique.sync!(integ)
    L  = Oblique.layout(problem.physics)
    nc = g.nCells
    F  = zeros(nc, size(integ.U, 2))
    S  = zeros(nc, size(integ.U, 2))
    Oblique.rhs!(F, S, integ.U, integ.V, 0.0, 1.0e-6, problem, g, integ.data.ws, Oblique.SerialExec(); fresh = true)
    lost, gained = 0.0, 0.0
    for c = 1 : nc
      Oblique.isOwned(g, c) || continue
      V = Oblique.cellVolume(g, c)
      u = integ.V[c, L.iu]
      lost   -= V * (sum(u .* F[c, L.irhou]) - sum(abs2, u) / 2 * F[c, L.irho])
      gained += V * S[c, L.irhoK[1]]
      @test S[c, L.irhoEt] == -S[c, L.irhoK[1]]
    end
    return abs(lost - gained) / gained
  end
  e16, e32, e64 = mismatch(16), mismatch(32), mismatch(64)
  @test e16 < 0.2
  @test e32 < 0.3 * e16 && e64 < 0.3 * e32
end

# In a homogeneous shear of rate gamma the subgrid energy follows its ordinary
# differential equation, 'k' = Ck Delta sqrt(k) gamma^2 - Ce k^(3/2) / Delta',
# toward 'Ck Delta^2 gamma^2 / Ce', away from the walls that hold it at zero:
# compressible, between walls moving apart in a periodic channel, and under
# PISO, where the step's linearised sink makes it first order in time under
# backward Euler and second under BDF2.
@asfunction @testset "The subgrid energy in a homogeneous shear" begin
  m, delta, U = Oblique.KEquation(), 1 / 32, 100.0
  gamma = 2U
  problem = kProblem(fluid = kFluid(mu = 1.0e-5))
  g = Oblique.CartesianGrid([8, 32], [0.0, 0.0], [0.25, 1.0]; periodic = (true, false))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(velocity = [-U, 0.0]))
  Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [U, 0.0]))
  integ = setKField!(testRun(problem, Oblique.SSPRK3(), g; cfl = 0.5), x -> (300.0, [-U + gamma * x[2], 0.0], 1.0e5, 0.1))
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, 0.02)
  L = Oblique.layout(problem.physics)
  centre = [c for c = 1 : g.nCells if Oblique.isOwned(g, c) && 0.375 < Oblique.cellCentroid(g, c)[2] < 0.625]
  exact = shearEnergy(m, delta, gamma, 0.1, t)
  @test exact > 10 * 0.1
  @test maximum(abs, integ.V[centre, L.iK[1]] .- exact) < 1.0e-5 * exact
  wall = [c for c = 1 : g.nCells if Oblique.isOwned(g, c) && Oblique.cellCentroid(g, c)[2] < 1 / 32]
  @test all(integ.V[wall, L.iK[1]] .< 0.95 * exact)

  function piso(td, cfl)
    p = kPisoProblem()
    gp = Oblique.CartesianGrid([8, 32], [0.0, 0.0], [0.25, 1.0]; periodic = (true, false))
    Oblique.setBC!(gp, :bottom, Oblique.NoSlipWall(velocity = [-1.0, 0.0]))
    Oblique.setBC!(gp, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
    run = kPisoRun(gp, p, directPISO(timeDerivative = td); cfl = cfl)
    fill!(run.U, 0.0)
    for c = 1 : gp.nCells
      run.U[c, 1] = -1.0 + 2.0 * Oblique.cellCentroid(gp, c)[2]
      run.U[c, 4] = 1.0e-5
    end
    Oblique.sync!(run)
    Oblique.solve!(run, 4.0)
    mid = [c for c = 1 : gp.nCells if Oblique.isOwned(gp, c) && 0.375 < Oblique.cellCentroid(gp, c)[2] < 0.625]
    return maximum(abs, run.U[mid, 4] .- shearEnergy(m, delta, 2.0, 1.0e-5, 4.0)) /
           shearEnergy(m, delta, 2.0, 1.0e-5, 4.0)
  end
  be1, be2 = piso(Oblique.BackwardEuler(), 0.5), piso(Oblique.BackwardEuler(), 0.25)
  bd1, bd2 = piso(Oblique.BDF2(), 0.5), piso(Oblique.BDF2(), 0.25)
  @test 1.8 < be1 / be2 < 2.2
  @test bd1 / bd2 > 3.5
  @test bd1 < be1
end

# From rest the subgrid energy decays as 'k0 / (1 + t / tau)^2',
# 'tau = 2 Delta / (Ce sqrt(k0))', the power law '(t + tau)^-2': explicitly to
# the scheme's accuracy, and under PISO's linearised sink at first order in time
# under backward Euler and second under BDF2. The dissipated energy heats the
# compressible gas, the sum unchanged.
@asfunction @testset "The subgrid energy's decay from rest" begin
  m = Oblique.KEquation()
  problem = kProblem()
  g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  foreach(k -> Oblique.setBC!(g, k, Oblique.SlipWall()), keys(g.boundaryGroup))
  integ = setKField!(testRun(problem, Oblique.SSPRK3(), g; cfl = 0.5), x -> (300.0, [0.0, 0.0], 1.0e5, 100.0))
  Oblique.sync!(integ)
  L = Oblique.layout(problem.physics)
  before = kTotals(integ)
  t = Oblique.solve!(integ, 0.036)
  k = kOwned(integ)
  exact = decayEnergy(m, 1 / 16, 100.0, t)
  @test exact < 0.1 * 100.0
  @test maximum(abs, k .- exact) < 1.0e-7 * exact
  @test exact * (t + 2 / (16 * m.Ce * 10.0))^2 ≈ 100.0 * (2 / (16 * m.Ce * 10.0))^2 rtol = 1.0e-12
  after = kTotals(integ)
  @test abs(after[L.irhoEt] + after[L.irhoK[1]] - before[L.irhoEt] - before[L.irhoK[1]]) <
        1.0e-12 * before[L.irhoEt]
  @test maximum(abs, integ.V[[c for c = 1 : g.nCells if Oblique.isOwned(g, c)], L.iu]) < 1.0e-10

  function piso(td, n)
    gp = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
    foreach(s -> Oblique.setBC!(gp, s, Oblique.SlipWall()), keys(gp.boundaryGroup))
    T = 2 * 2 / (8 * m.Ce * 0.1)
    run = kPisoRun(gp, kPisoProblem(), directPISO(timeDerivative = td); maxStep = T / n)
    fill!(run.U, 0.0)
    run.U[:, 4] .= 1.0e-2
    Oblique.sync!(run)
    Oblique.solve!(run, T)
    return maximum(abs, kOwned(run) .- decayEnergy(m, 1 / 8, 1.0e-2, T)) / decayEnergy(m, 1 / 8, 1.0e-2, T)
  end
  be1, be2 = piso(Oblique.BackwardEuler(), 20), piso(Oblique.BackwardEuler(), 40)
  bd1, bd2 = piso(Oblique.BDF2(), 20), piso(Oblique.BDF2(), 40)
  @test 1.8 < be1 / be2 < 2.2
  @test bd1 / bd2 > 3.5
end

# The floor holds the subgrid energy at zero or more after every stage: a
# central flux carrying a step of it overshoots below zero within a step, and a
# run of it never goes there, compressible and under PISO with central
# convection; the floor alone sets a negative energy to zero.
@asfunction @testset "The subgrid energy is never negative" begin
  problem = kProblem()
  g = Oblique.partitionedGrid(Oblique.CartesianDecomposition([32, 4], [0.0, 0.0], [1.0, 0.125]; nRanks = 1,
                                                     periodic = (true, true),
                                                     haloDepth = Oblique.haloDepth(problem, Oblique.SSPRK3())), 0)
  hat(x) = (300.0, [100.0, 0.0], 1.0e5, 0.25 < x[1] < 0.5 ? 1.0 : 0.0)
  integ = setKField!(testRun(problem, Oblique.SSPRK3(), g; cfl = 0.5), hat)
  Oblique.sync!(integ)
  L, nc = Oblique.layout(problem.physics), g.nCells
  F, S = zeros(nc, size(integ.U, 2)), zeros(nc, size(integ.U, 2))
  Oblique.rhs!(F, S, integ.U, integ.V, 0.0, 1.0e-6, problem, g, integ.data.ws, Oblique.SerialExec(); fresh = true)
  dt = Oblique.stableTimeStep(integ)
  own = [c for c = 1 : nc if Oblique.isOwned(g, c)]
  @test minimum(integ.U[c, L.irhoK[1]] + dt * (F[c, L.irhoK[1]] + S[c, L.irhoK[1]]) for c in own) < 0
  for _ = 1 : 30
    Oblique.step!(integ)
    @test minimum(integ.U[own, L.irhoK[1]]) >= 0.0
  end
  @test count(==(0.0), integ.U[own, L.irhoK[1]]) > 0 && maximum(integ.U[own, L.irhoK[1]]) > 0

  U = copy(integ.U)
  U[own[1], L.irhoK[1]] = -0.3
  @test Oblique.succeeded(Oblique.constrainU!(problem.physics, U, Oblique.ownedMask(g), Oblique.SerialExec()))
  @test U[own[1], L.irhoK[1]] == 0.0

  p = kPisoProblem(convection = Oblique.Central())
  gp = Oblique.CartesianGrid([32, 4], [0.0, 0.0], [1.0, 0.125]; periodic = (true, false))
  foreach(s -> Oblique.setBC!(gp, s, Oblique.SlipWall()), (:bottom, :top))
  run = kPisoRun(gp, p, directPISO(); cfl = 0.5)
  fill!(run.U, 0.0)
  for c = 1 : gp.nCells
    run.U[c, 1] = 1.0
    run.U[c, 4] = 0.25 < Oblique.cellCentroid(gp, c)[1] < 0.5 ? 1.0e-2 : 0.0
  end
  ownp = [c for c = 1 : gp.nCells if Oblique.isOwned(gp, c)]
  Oblique.sync!(run)
  for _ = 1 : 20
    Oblique.step!(run)
    @test minimum(run.U[ownp, 4]) >= 0.0
  end
  @test count(==(0.0), run.U[ownp, 4]) > 0
end

# A no-slip wall holds the subgrid energy at zero, its ghost the cell's negated,
# so the face's value and its isotropic stress are zero; an inflow states it and
# an outflow takes the cell's: compressible and under PISO.
@asfunction @testset "The subgrid energy at walls and openings" begin
  problem = kProblem()
  g = Oblique.CartesianGrid([8, 4], [0.0, 0.0], [1.0, 0.5])
  Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [20.0, 0.0], K = [0.8]))
  Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(g, :top, Oblique.NoSlipWall(temperature = 320.0))
  integ = setKField!(testRun(problem, Oblique.SSPRK3(), g), x -> (300.0, [20.0, 0.0], 1.0e5, 0.3 + 0.2 * x[2]))
  Oblique.sync!(integ)
  L = Oblique.layout(problem.physics)
  for (side, expect) in ((:left, (c, k) -> 0.8), (:right, (c, k) -> k), (:bottom, (c, k) -> -k),
                         (:top, (c, k) -> -k))
    grp = g.boundaryGroup[side]
    for ib = 1 : grp.nf
      c, gh = grp.bcell[ib], grp.gcell[ib]
      @test integ.V[gh, L.iK[1]] ≈ expect(c, integ.V[c, L.iK[1]]) rtol = 1.0e-14
    end
  end
  F, F_f = viscousRate(integ)
  wall = g.boundaryGroup[:bottom]
  rho = 1.0e5 / (TEST_GAS.R * 300.0)
  for ib = 1 : wall.nf
    f, c = wall.bface[ib], wall.bcell[ib]
    @test abs(F_f[f, L.irhou[2]]) < 1.0e-10 * rho * integ.V[c, L.iK[1]]
    @test F_f[f, L.irhoK[1]] ≈ -1.0e-3 * 2 * integ.V[c, L.iK[1]] / Oblique.gradientDistance(g, f) rtol = 1.0e-12
  end
  for _ = 1 : 10; Oblique.step!(integ); end
  @test all(isfinite, integ.U) && minimum(kOwned(integ)) >= 0

  p  = kPisoProblem()
  gp = Oblique.CartesianGrid([8, 4], [0.0, 0.0], [1.0, 0.5])
  Oblique.setBC!(gp, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], K = [0.02]))
  Oblique.setBC!(gp, :right, Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(gp, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(gp, :top, Oblique.SlipWall())
  run = kPisoRun(gp, p, directPISO())
  fill!(run.U, 0.0)
  for c = 1 : gp.nCells
    run.U[c, 1] = 1.0
    run.U[c, 4] = 0.01 + 0.02 * Oblique.cellCentroid(gp, c)[2]
  end
  Oblique.sync!(run)
  for (side, expect) in ((:left, k -> 2 * 0.02 - k), (:right, k -> k), (:bottom, k -> -k), (:top, k -> k))
    grp = gp.boundaryGroup[side]
    @test all(run.U[grp.gcell[ib], 4] ≈ expect(run.U[grp.bcell[ib], 4]) for ib = 1 : grp.nf)
  end
  # From none, the inflow carries it in.
  run.U[Oblique.ownedCells(gp), 4] .= 0.0
  kSteps!(run, 10)
  @test all(isfinite, run.U) && minimum(kOwned(run)) >= 0
  inflow = [c for c in Oblique.ownedCells(gp) if Oblique.cellCentroid(gp, c)[1] < 0.125]
  @test all(run.U[inflow, 4] .> 0.01)
end

# A reacting gas with the model: its source is the reaction's and the model's,
# each member's part what it is alone; its bound the gas's clamp and the
# model's floor, each acting on its own columns; and a closed reacting box
# keeps 'rho E + rho k', the chemical energy within E.
@asfunction @testset "A reacting gas with the k-equation" begin
  gas = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
  physics = Oblique.NavierStokes(dim = 2, thermo = gas, nScalars = 1, transport = kFluid(),
                             source = Oblique.OneStepReaction(A = 5.0e3, Ta = 3.0e3))
  problem = Oblique.Problem(physics, kSpace())
  g = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.0, 0.5])
  foreach(k -> Oblique.setBC!(g, k, Oblique.SlipWall()), keys(g.boundaryGroup))
  integ = testRun(problem, Oblique.SSPRK3(), g)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    T = 1200.0 + 300.0 * sin(3x[1])
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0e5 / (Oblique.rEff(gas; Y = [0.3]) * T),
                                   [30.0 * sin(6x[2]), 10.0 * cos(5x[1])], T, [0.3 + 0.2 * x[1]];
                                   K = [5.0 + 3.0 * x[2]])
  end
  Oblique.sync!(integ)
  L, nc, ws = Oblique.layout(physics), g.nCells, integ.data.ws
  mask = Oblique.notGhostMask(g)
  m = Oblique.mark!(ws)
  stage = Oblique.stageTransportFlux!(physics.transport, zeros(Oblique.nComputedFaces(g), Oblique.nVars(physics)), g,
                                  integ.U, integ.V, 0.0, problem, ws, Oblique.SerialExec())
  S, Sr, Sk = (zeros(nc, Oblique.nVars(physics)) for _ = 1:3)
  Oblique.stageSource!(physics, integ.U, integ.V, S, mask, Oblique.SerialExec(), stage)
  Oblique.sourceTerm!(physics.source, physics, integ.U, integ.V, Sr, mask, Oblique.SerialExec())
  Oblique.sourceTerm!(Oblique.modelSource(physics.transport.subgrid), physics, integ.U, integ.V, Sk, mask,
                  Oblique.SerialExec(), stage)
  Oblique.release!(ws, m)
  @test S == Sr .+ Sk
  @test any(!iszero, Sr[:, L.irhoY[1]]) && all(iszero, Sr[:, L.irhoK[1]])
  @test any(!iszero, Sk[:, L.irhoK[1]]) && all(iszero, Sk[:, L.irhoY[1]])
  @test Oblique.hasSource(physics) && Oblique.hasSource(Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = kFluid()))
  @test !Oblique.hasSource(Oblique.NavierStokes(dim = 2, thermo = TEST_GAS,
                                        transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0), Pr = 0.7)))

  U = copy(integ.U)
  c1, c2 = Oblique.ownedCells(g)[1:2]
  U[c1, L.irhoY[1]] = 2 * U[c1, L.irho]
  U[c2, L.irhoK[1]] = -1.0
  ref = copy(U)
  Oblique.constrainU!(physics, U, Oblique.ownedMask(g), Oblique.SerialExec())
  @test U[c1, L.irhoY[1]] == U[c1, L.irho] && U[c2, L.irhoK[1]] == 0.0
  @test U[c1, L.irhoK[1]] == ref[c1, L.irhoK[1]] && U[c2, L.irhoY[1]] == ref[c2, L.irhoY[1]]

  before = kTotals(integ)
  for _ = 1 : 15; Oblique.step!(integ); end
  after = kTotals(integ)
  @test after[L.irhoY[1]] > before[L.irhoY[1]]
  @test abs(after[L.irhoEt] + after[L.irhoK[1]] - before[L.irhoEt] - before[L.irhoK[1]]) <
        1.0e-13 * before[L.irhoEt]
end

# Through a regrid the subgrid energy is remapped with the rest of the state:
# its total conserved to round-off and within the bounds it had.
@asfunction @testset "The subgrid energy through a regrid" begin
  problem = kProblem(space = kSpace(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen()))
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 6)
  foreach(k -> Oblique.setBC!(g, k, Oblique.SlipWall()), keys(g.boundaryGroup))
  integ = setKField!(testRun(problem, Oblique.MUSCLHancock(), g),
                     x -> (300.0, [20.0, 0.0], 1.0e5, 1.0 + 9.0 * exp(-80 * sum(abs2, x .- 0.5))))
  Oblique.sync!(integ)
  L = Oblique.layout(problem.physics)
  ad = Oblique.Adaptation(criterion = Oblique.JumpCriterion(st -> view(st.V, :, L.iK[1])), minLevel = 3,
                      maxLevel = 6, refineAbove = 0.2, coarsenBelow = 0.05)
  for _ = 1 : 2
    total, (lo, hi) = kTotals(integ)[L.irhoK[1]], extrema(kOwned(integ))
    cells = g.nCells
    Oblique.regrid!(integ, ad)
    Oblique.sync!(integ)
    @test g.nCells != cells
    @test abs(kTotals(integ)[L.irhoK[1]] - total) < 1.0e-13 * total
    @test lo - 1.0e-12 <= minimum(kOwned(integ)) && maximum(kOwned(integ)) <= hi + 1.0e-12
  end
end

# A run stopped, written, read and continued is the uninterrupted run bit for
# bit, the subgrid energy among the state: compressible, and under PISO with
# BDF2, whose previous level holds it.
@asfunction @testset "A run with the k-equation continues from a restart" begin
  dir = mktempdir()
  problem = kProblem()
  box() = (g = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.0, 0.5]);
           foreach(k -> Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [30.0, 0.0]) : Oblique.NoSlipWall()),
                   keys(g.boundaryGroup)); g)
  start() = (i = setKField!(testRun(problem, Oblique.SSPRK3(), box()),
                            x -> (300.0, [30.0 * x[2], 0.0], 1.0e5, 2.0 + sin(4x[1]))); Oblique.sync!(i); i)
  full = start()
  for _ = 1 : 8; Oblique.step!(full); end
  half = start()
  for _ = 1 : 4; Oblique.step!(half); end
  Oblique.writeRestart(half, joinpath(dir, "half"))
  cont = start()
  Oblique.readRestart!(cont, joinpath(dir, "half"), 4)
  for _ = 1 : 4; Oblique.step!(cont); end
  @test cont.U == full.U && cont.t == full.t

  p = kPisoProblem(passiveScalars = 1, diffusivity = 1.0e-3)
  cavity() = (gp = Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0]);
              foreach(k -> Oblique.setBC!(gp, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall()),
                      keys(gp.boundaryGroup)); gp)
  scheme = directPISO(timeDerivative = Oblique.BDF2())
  pstart() = (r = kPisoRun(cavity(), p, scheme; cfl = 1.0); fill!(r.U, 0.0);
              r.U[:, 4] .= [Oblique.cellCentroid(r.grid, c)[1] for c = 1 : r.grid.nCells];
              r.U[:, 5] .= 1.0e-3; r)
  pfull = kSteps!(pstart(), 8)
  phalf = kSteps!(pstart(), 4)
  Oblique.writeRestart(phalf, joinpath(dir, "piso"))
  pcont = pstart()
  Oblique.readRestart!(pcont, joinpath(dir, "piso"), 4)
  kSteps!(pcont, 4)
  @test pcont.U == pfull.U && any(!=(1.0e-3), kOwned(pfull))
end

# N ranks reproduce the serial run bit for bit on every owned cell: on the box
# under SSPRK3 and MUSCL-Hancock, a refined tree, and the finite-difference
# space at order 6; under PISO with Jacobi on the box under BDF2 and a refined
# tree. At order 2 the finite-difference space is the finite volumes' run.
@asfunction @testset "A decomposed run with the k-equation reproduces serial" begin
  field(x) = (300.0 + 30.0 * sin(5.0 * x[1] + 2.0 * x[2]), [70.0 * sin(6.0 * x[2]) + 20.0, -45.0 * cos(5.0 * x[1])],
              1.0e5, 4.0 + 2.0 * cos(3.0 * x[1] + x[2]))
  walls!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Union{Oblique.Zerograd, Oblique.Periodic} ||
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [30.0, 0.0]) :
                       k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
  end
  function compare(problem, scheme, whole, pieces; tEnd = 3.0e-4)
    g = whole()
    walls!(g)
    one = setKField!(testRun(problem, scheme, g; wsCells = 200), field)
    Oblique.sync!(one)
    tS  = Oblique.solve!(one, tEnd)
    ref = Dict(Oblique.domainCellId(g, c) => one.U[c, :] for c = 1 : g.nCells if Oblique.isOwned(g, c))
    grids, world = pieces()
    foreach(walls!, grids)
    integs = [setKField!(testRun(problem, scheme, p; wsCells = 200), field) for p in grids]
    times  = zeros(length(grids))
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      times[r] = Oblique.solve!(integs[r], tEnd)
    end
    @test all(t -> t == tS, times)
    @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(p, c)]
              for (r, p) in enumerate(grids) for c = 1 : p.nCells if Oblique.isOwned(p, c))
    return one
  end

  problem = kProblem(space = kSpace(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen()))
  for scheme in (Oblique.MUSCLHancock(), Oblique.SSPRK3()), (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    depth = Oblique.haloDepth(problem, scheme)
    compare(problem, scheme, () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]),
            () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [1.0, 1.0];
                                                               nRanks = nR, procs = procs, haloDepth = depth)))
  end
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5)
  compare(problem, Oblique.MUSCLHancock(), tree,
          () -> (g = tree(); Oblique.loopbackOctreeGrids(g, Oblique.mortonPartition(g, 3); haloDepth = 2)))

  fd6 = kProblem(space = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  dec(nR, procs, depth) = Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [1.0, 1.0]; nRanks = nR, procs = procs,
                                                     haloDepth = depth, periodic = (true, false))
  depth = Oblique.haloDepth(fd6, Oblique.SSPRK3())
  compare(fd6, Oblique.SSPRK3(), () -> Oblique.partitionedGrid(dec(1, (1, 1), depth), 0),
          () -> Oblique.loopbackGrids(dec(4, (2, 2), depth)))

  # The finite-difference space at order 2 is the finite volumes' run.
  fv = kProblem(space = Oblique.FiniteVolume(flux = Oblique.KEEPFlux(), reconstruction = Oblique.CellStates(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                         faceGradient = Oblique.Corrected(Oblique.CentralDifference(2))))
  fd2 = kProblem(space = Oblique.PointValueFD(order = 2, flux = Oblique.KEEPFlux()))
  run(p) = (g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]); walls!(g);
            i = setKField!(testRun(p, Oblique.SSPRK3(), g), field); Oblique.sync!(i); for _ = 1 : 6; Oblique.step!(i); end; i)
  a, b = run(fv), run(fd2)
  @test a.U == b.U && a.t == b.t

  # Under PISO with Jacobi.
  jacobi = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  p = kPisoProblem(mu = 1.0e-3)
  cavityOf(g) = (foreach(k -> Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall()),
                         (k for (k, gr) in g.boundaryGroup if !(gr.boundaryCondition isa Oblique.Periodic)));
                 r = kPisoRun(g, p, jacobi; cfl = 1.0); fill!(r.U, 0.0);
                 for c = 1 : g.nCells
                   x = Oblique.cellCentroid(g, c)
                   r.U[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
                   r.U[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
                   r.U[c, 4] = 1.0e-2 * (1 + x[1])
                 end; r)
  ptree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                           refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  for (whole, pieces) in ((() -> Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]),
                           () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0];
                                                                              nRanks = 2, procs = (2, 1),
                                                                              haloDepth = Oblique.haloDepth(p, jacobi)))),
                          (ptree, () -> (t = ptree(); Oblique.loopbackOctreeGrids(t, Oblique.mortonPartition(t, 3);
                                                                              haloDepth = Oblique.haloDepth(p, jacobi)))))
    one = kSteps!(cavityOf(whole()), 8)
    ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
    grids, world = pieces()
    integs = [cavityOf(gr) for gr in grids]
    Oblique.lockstep(world) do r
      kSteps!(integs[r], 8)
    end
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(gr, c)] for (r, gr) in enumerate(grids)
              for c in Oblique.ownedCells(gr))
    @test maximum(kOwned(one)) > 1.0e-2
  end
end

# The model's loops could run on a device: under 'CheckedExec' every body is
# admissible, allocates nothing and widens nothing in 'Float32', on the box, a
# cut tree and the finite-difference space, and under PISO on a refined tree
# with a dye and BDF2; under 'MirrorExec' nothing a body reads is the host's.
@asfunction @testset "The k-equation's loop bodies could run on a device" begin
  cutTree() = (g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4);
               Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1); names = Dict(Int8(1) => :body)); g)
  box() = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  function run(gridOf, space, scheme, exec; T = Float64, arena = n -> Oblique.Workspace(n; T = T))
    fluid   = Oblique.CompositeTransport(kFluid(mu = 2.0e-2), Oblique.FickianDiffusion(diffusivity = 5.0e-2))
    physics = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = fluid, passiveScalars = 1)
    g = gridOf()
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0, 0.0]) :
                       k == :left ? Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [30.0, 0.0],
                                              Z = [0.5], K = [3.0]) :
                       k == :right ? Oblique.Outlet(pressure = 1.0e5) : Oblique.NoSlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), scheme, g; exec = exec,
                     ws = arena(300 * max(g.nCells, g.nFaces)), control = Oblique.StepControl(cfl = 0.4))
    U0 = zeros(T, size(integ.U)...)
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      Oblique.setConservedFromPrimitive!(physics, U0, c, 1.2, [30.0 * sin(3.0 * x[2]), 10.0 * cos(4.0 * x[1])],
                                     300.0, Float64[]; Z = [0.5 + 0.3 * sin(5.0 * x[1])], K = [2.0 + x[1]])
    end
    copyto!(integ.U, U0)
    Oblique.sync!(integ)
    for _ = 1 : 3; Oblique.step!(integ); end
    return integ
  end
  for (gridOf, space, scheme) in ((box, kSpace(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen()),
                                   Oblique.MUSCLHancock()),
                                  (cutTree, kSpace(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen()),
                                   Oblique.MUSCLHancock()),
                                  (box, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()), Oblique.SSPRK3()))
    checked = Oblique.CheckedExec()
    integ   = run(gridOf, space, scheme, checked; T = Float32)
    rep     = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  space  = kSpace(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen())
  serial = run(box, space, Oblique.MUSCLHancock(), Oblique.SerialExec())
  ex     = Oblique.MirrorExec()
  mirror = run(box, space, Oblique.MUSCLHancock(), ex; arena = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U

  jacobi = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  t = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                     refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  for k in keys(t.boundaryGroup)
    Oblique.setBC!(t, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
  end
  checked = Oblique.CheckedExec()
  prun = kPisoRun(t, kPisoProblem(mu = 1.0e-3, passiveScalars = 1, diffusivity = 1.0e-3), jacobi;
                  cfl = 1.0, exec = checked, T = Float32)
  U0 = zeros(Float32, size(prun.U)...)
  for c = 1 : t.nCells
    x = Oblique.cellCentroid(t, c)
    U0[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
    U0[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
    U0[c, 4] = x[1] < 0.5
    U0[c, 5] = 1.0e-2
  end
  copyto!(prun.U, U0)
  kSteps!(prun, 3)
  rep = checked.report
  @test eltype(prun.U) === Float32 && all(isfinite, prun.U)
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

# ---------------------------------------------------------------------------
# The dynamic k-equation: both coefficients from the test filter's scale.

dkFluid(sgs = Oblique.DynamicKEquation(); mu = 1.0e-3) =
  Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.72, subgrid = sgs)

# On a linear velocity field in 3D, an axisymmetric contraction, the resolved
# stress the test filter sees is '(h^2 / 6) G G^T' and the test-scale energy
# 'h^2 a^2 / 2', so 'Ck' is 'sqrt(2) h / (12 Delta_t)': the stated 0.094 at the
# matching ratio, compressible and under PISO, and 'Ce' none, the strain being
# uniform. On 'u = a y^2' in 2D the strain varies and 'Ce' is its closed form,
# '2 nu Q Delta_t / K^(3/2)', 'Q = a^2 h^2 / 2' the strain's variance and
# 'K = a^2 (y^2 h^2 + 3 h^4 / 16) / 2', with no subgrid energy. A uniform stream
# has neither and runs as the fluid without a model.
@asfunction @testset "The dynamic k-equation's coefficients" begin
  m = Oblique.DynamicKEquation()
  @test (m.CkMax, m.CeMax, m.sigmak) == (0.5, 5.0, 1.0) && isbits(m) && Oblique.nModelScalars(m) == 1
  @test Oblique.withFloatType(Float32, m) isa Oblique.DynamicKEquation{Float32}
  @test_throws ErrorException Oblique.DynamicKEquation(CkMax = 0.0)
  @test_throws ErrorException Oblique.DynamicKEquation(CeMax = -1.0)
  grid = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0])
  @test occursin("model 1; float Float64; thermo IdealGas{Float64}; source NoSource; transport " *
                 "NewtonianFluid{Float64,ConstantViscosity{Float64},DynamicKEquation{Float64,CubeRootVolume," *
                 "FaceFilter{Nothing}}};", Oblique.equationSignature(testRun(kProblem(fluid = dkFluid()), Oblique.SSPRK3(), grid)))
  plain = testRun(kProblem(), Oblique.SSPRK3(), grid)
  @test occursin("no dynamic coefficient", refusalOf(() -> Oblique.dynamicCoefficient(plain)))

  matching = Oblique.FaceFilter(ratio = sqrt(2) / (12 * 0.094))
  inner3(g) = [c for c in Oblique.ownedCells(g) if all(0.25 < x < 0.75 for x in Oblique.cellCentroid(g, c))]
  for (tf, expect) in ((Oblique.FaceFilter(), sqrt(2) / (12 * sqrt(3))), (matching, 0.094))
    g = Oblique.CartesianGrid([8, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    foreach(k -> Oblique.setBC!(g, k, Oblique.SlipWall()), keys(g.boundaryGroup))
    integ = setKField!(testRun(kProblem(dim = 3, fluid = dkFluid(Oblique.DynamicKEquation(testFilter = tf))),
                               Oblique.SSPRK3(), g), x -> (300.0, 4.0 .* [-2x[1], x[2], x[3]], 1.0e5, 1.0))
    Oblique.sync!(integ)
    C, inner = Oblique.dynamicCoefficient(integ), inner3(g)
    @test length(inner) == 64
    @test maximum(abs.(C[inner, 1] .- expect)) < 1.0e-12
    @test maximum(abs, C[inner, 2]) < 1.0e-20

    p = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.2, viscosity = 0.01,
                                                   subgrid = Oblique.DynamicKEquation(testFilter = tf)),
                    Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    gp = Oblique.CartesianGrid([8, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    foreach(k -> Oblique.setBC!(gp, k, Oblique.SlipWall()), keys(gp.boundaryGroup))
    run = pisoRun(gp, p)
    for c = 1 : gp.nCells
      run.U[c, 1:3] .= 4.0 .* [-2, 1, 1] .* Oblique.valueLocation(gp, c)
      run.U[c, 4], run.U[c, 5] = 0.0, 1.0
    end
    @test maximum(abs.(Oblique.dynamicCoefficient(run)[inner3(gp), 1] .- expect)) < 1.0e-12
  end

  a, mu, h = 50.0, 1.0, 1 / 12
  g = Oblique.CartesianGrid([8, 12], [0.0, 0.0], [8 / 12, 1.0]; periodic = (true, false))
  foreach(k -> Oblique.setBC!(g, k, Oblique.SlipWall()), (:bottom, :top))
  integ = setKField!(testRun(kProblem(fluid = dkFluid(mu = mu)), Oblique.SSPRK3(), g),
                     x -> (300.0, [a * x[2]^2, 0.0], 1.0e5, 0.0))
  Oblique.sync!(integ)
  C = Oblique.dynamicCoefficient(integ)
  inner = [c for c in Oblique.ownedCells(g) if 2h < Oblique.cellCentroid(g, c)[2] < 1 - 2h]
  @test length(inner) == 8 * 8
  rho = 1.0e5 / (TEST_GAS.R * 300.0)
  for c in inner
    y = Oblique.cellCentroid(g, c)[2]
    K = a^2 * (y^2 * h^2 + 3 * h^4 / 16) / 2
    @test C[c, 2] ≈ 2 * (mu / rho) * (a^2 * h^2 / 2) * 2h / K^1.5 rtol = 1.0e-10
  end

  stream = setKField!(testRun(kProblem(fluid = dkFluid()), Oblique.SSPRK3(), Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0];
                                                                                  periodic = (true, true))),
                      x -> (300.0, [40.0, 10.0], 1.0e5, 3.0))
  Oblique.sync!(stream)
  @test all(iszero, Oblique.dynamicCoefficient(stream))
  U0 = copy(stream.U)
  for _ = 1 : 5; Oblique.step!(stream); end
  own = Oblique.ownedCells(stream.grid)
  L = Oblique.layout(stream.physics)
  @test stream.U[own, L.irho] == U0[own, L.irho] && stream.U[own, L.irhou] == U0[own, L.irhou]
end

# No backscatter: where the least squares give a negative 'Ck', the coefficient
# is clipped to zero, as the dynamic Smagorinsky coefficient is, so every cell's
# eddy viscosity is zero or more and exactly zero there, and the production
# never hands the subgrid energy back to the resolved flow. The run keeps
# 'rho E + rho k' and a positive energy.
@asfunction @testset "The dynamic k-equation's Ck is clipped at zero" begin
  problem = kProblem(fluid = dkFluid(mu = 1.0e-4))
  g = Oblique.partitionedGrid(Oblique.CartesianDecomposition([32, 32], [0.0, 0.0], [1.0, 1.0]; nRanks = 1,
                                                     periodic = (true, true),
                                                     haloDepth = Oblique.haloDepth(problem, Oblique.SSPRK3())), 0)
  integ = setKField!(testRun(problem, Oblique.SSPRK3(), g; cfl = 0.5),
                     x -> (300.0, 40 .* [sin(2pi * x[1]) * cos(2pi * x[2]) + 0.3 * sin(6pi * x[2]),
                                         -cos(2pi * x[1]) * sin(2pi * x[2])], 1.0e5,
                           2.0 * (1 + 0.5 * sin(2pi * x[1] + 1))))
  Oblique.sync!(integ)
  L = Oblique.layout(problem.physics)
  before = kTotals(integ)
  for _ = 1 : 20; Oblique.step!(integ); end
  after = kTotals(integ)
  @test abs(after[L.irhoEt] + after[L.irhoK[1]] - before[L.irhoEt] - before[L.irhoK[1]]) < 1.0e-14 * before[L.irhoEt]
  @test minimum(kOwned(integ)) > 0

  C  = Oblique.dynamicCoefficient(integ)
  ws = integ.data.ws
  mk = Oblique.mark!(ws)
  stage = Oblique.stageTransportFlux!(problem.physics.transport, zeros(Oblique.nComputedFaces(g), size(integ.U, 2)), g,
                                  integ.U, integ.V, 0.0, problem, ws, Oblique.SerialExec())
  E = Array(stage.eddy)
  Oblique.release!(ws, mk)
  own = Oblique.ownedCells(g)
  @test count(c -> C[c, 1] < 0, own) > 0.2 * length(own)
  @test all(c -> E[c] >= 0, own)
  @test all(c -> C[c, 1] >= 0 || E[c] == 0, own)
  @test count(c -> E[c] > 0, own) > 0.5 * length(own)
end

# N ranks reproduce the serial run bit for bit: the coefficients of each owned
# cell from the samples a piece holds, a halo cell's from its owner. On the box
# under SSPRK3 and MUSCL-Hancock, a refined tree, and under PISO with Jacobi on
# the box. A restart continues the run bit for bit, the coefficients a function
# of the state. Its loop bodies could run on a device.
@asfunction @testset "The dynamic k-equation decomposed, restarted and on a device" begin
  field(x) = (300.0 + 30.0 * sin(5.0 * x[1] + 2.0 * x[2]), [70.0 * sin(6.0 * x[2]) + 20.0, -45.0 * cos(5.0 * x[1])],
              1.0e5, 4.0 + 2.0 * cos(3.0 * x[1] + x[2]))
  walls!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Union{Oblique.Zerograd, Oblique.Periodic} ||
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [30.0, 0.0]) :
                       k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
  end
  problem = kProblem(fluid = dkFluid(), space = kSpace(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen()))
  function compare(scheme, whole, pieces)
    g = whole()
    walls!(g)
    one = setKField!(testRun(problem, scheme, g), field)
    Oblique.sync!(one)
    tS  = Oblique.solve!(one, 3.0e-4)
    ref = Dict(Oblique.domainCellId(g, c) => one.U[c, :] for c in Oblique.ownedCells(g))
    grids, world = pieces()
    foreach(walls!, grids)
    integs = [setKField!(testRun(problem, scheme, p), field) for p in grids]
    times  = zeros(length(grids))
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      times[r] = Oblique.solve!(integs[r], 3.0e-4)
    end
    @test all(t -> t == tS, times)
    @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(p, c)] for (r, p) in enumerate(grids)
              for c in Oblique.ownedCells(p))
  end
  for scheme in (Oblique.MUSCLHancock(), Oblique.SSPRK3())
    compare(scheme, () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]),
            () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [1.0, 1.0]; nRanks = 4,
                                                               procs = (2, 2),
                                                               haloDepth = Oblique.haloDepth(problem, scheme))))
  end
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5)
  compare(Oblique.MUSCLHancock(), tree,
          () -> (g = tree(); Oblique.loopbackOctreeGrids(g, Oblique.mortonPartition(g, 3); haloDepth = 2)))

  jacobi = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  p = kPisoProblem(mu = 1.0e-3, sgs = Oblique.DynamicKEquation())
  cavityOf(g) = (foreach(k -> Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall()),
                         keys(g.boundaryGroup));
                 r = kPisoRun(g, p, jacobi; cfl = 1.0); fill!(r.U, 0.0);
                 for c = 1 : g.nCells
                   x = Oblique.cellCentroid(g, c)
                   r.U[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
                   r.U[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
                   r.U[c, 4] = 1.0e-2 * (1 + x[1])
                 end; r)
  one = kSteps!(cavityOf(Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])), 8)
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0]; nRanks = 2,
                                                              procs = (2, 1), haloDepth = Oblique.haloDepth(p, jacobi)))
  integs = [cavityOf(gr) for gr in grids]
  Oblique.lockstep(world) do r
    kSteps!(integs[r], 8)
  end
  @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(gr, c)] for (r, gr) in enumerate(grids)
            for c in Oblique.ownedCells(gr))
  @test any(<(0), Oblique.dynamicCoefficient(one)[Oblique.ownedCells(one.grid), 1])

  dir = mktempdir()
  start() = (g = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.0, 0.5]); walls!(g);
             i = setKField!(testRun(problem, Oblique.SSPRK3(), g), field); Oblique.sync!(i); i)
  full = start()
  for _ = 1 : 8; Oblique.step!(full); end
  half = start()
  for _ = 1 : 4; Oblique.step!(half); end
  Oblique.writeRestart(half, joinpath(dir, "half"))
  cont = start()
  Oblique.readRestart!(cont, joinpath(dir, "half"), 4)
  for _ = 1 : 4; Oblique.step!(cont); end
  @test cont.U == full.U && cont.t == full.t

  checked = Oblique.CheckedExec()
  g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  walls!(g)
  dev = Oblique.init(problem, Oblique.MUSCLHancock(), g; exec = checked, ws = Oblique.Workspace(300 * g.nFaces; T = Float32),
                 control = Oblique.StepControl(cfl = 0.4))
  U0 = zeros(Float32, size(dev.U)...)
  for c = 1 : g.nCells
    T, u, P, k = field(Oblique.cellCentroid(g, c))
    Oblique.setConservedFromPrimitive!(problem.physics, U0, c, P / (TEST_GAS.R * T), u, T, Float64[]; K = [k])
  end
  copyto!(dev.U, U0)
  Oblique.sync!(dev)
  for _ = 1 : 3; Oblique.step!(dev); end
  t = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                     refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  foreach(k -> Oblique.setBC!(t, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall()),
          keys(t.boundaryGroup))
  prun = kPisoRun(t, p, jacobi; cfl = 1.0, exec = checked, T = Float32)
  P0 = zeros(Float32, size(prun.U)...)
  for c = 1 : t.nCells
    x = Oblique.cellCentroid(t, c)
    P0[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
    P0[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
    P0[c, 4] = 1.0e-2
  end
  copyto!(prun.U, P0)
  kSteps!(prun, 3)
  rep = checked.report
  @test eltype(dev.U) === Float32 && all(isfinite, dev.U) && all(isfinite, prun.U)
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end
