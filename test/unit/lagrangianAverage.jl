# The Lagrangian average of the dynamic coefficient: its numerator and
# denominator as two scalars of the state of the model's own, their relaxation
# toward the step's contractions as the second member of a source, their floor
# as the second member of a constraint, on both physics.

lagSgs(; theta = 1.5, CsMax = 0.5) =
  Oblique.DynamicSmagorinsky(CsMax = CsMax, average = Oblique.LagrangianAverage(theta = theta))
lagFluid(; mu = 1.0e-3, sgs = lagSgs()) =
  Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.72, subgrid = sgs)
lagSpace(; reconstruction = Oblique.BarthJespersen()) =
  Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = reconstruction,
                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), faceGradient = Oblique.Corrected())
lagProblem(; dim = 2, fluid = lagFluid(), space = lagSpace(), kw...) =
  Oblique.Problem(Oblique.NavierStokes(; dim = dim, thermo = TEST_GAS, transport = fluid, kw...), space)
dynamicFluidOf(sgs) = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0e-3), Pr = 0.72, subgrid = sgs)

# The gas's density at the tests' pressure and temperature.
const LAG_RHO = 1.0e5 / (TEST_GAS.R * 300.0)

# Each cell of a compressible run set to (T, u, P) at its value location and
# its averages to 'I(x)'.
function setLagField!(integ, field; I = x -> (0.0, 0.0))
  physics, g = integ.physics, integ.grid
  for c = 1 : g.nCells
    x = Oblique.valueLocation(g, c)
    T, u, P = field(x)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, P / (TEST_GAS.R * T), u, T, Float64[];
                                   K = collect(I(x)))
  end
  return integ
end

# The averages of the owned cells, a row each.
lagAverages(integ) = integ.V[Oblique.ownedCells(integ.grid), collect(Oblique.layout(integ.physics).iK)]

# The incompressible flow with the model, a cavity with a swirl in it, and steps.
lagPisoProblem(; sgs = lagSgs(), passiveScalars = 0, diffusivity = 0.0) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.2, viscosity = 0.01, subgrid = sgs,
                                             passiveScalars = passiveScalars, diffusivity = diffusivity),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     scalarConvection = Oblique.Upwind(), faceGradient = Oblique.Corrected(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

function lagCavity(g, problem, scheme; T = Float64, exec = Oblique.SerialExec())
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
  end
  integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * g.nCells; T = T), exec = exec,
                   control = Oblique.StepControl(cfl = 1.0))
  U0 = zeros(T, size(integ.U)...)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    U0[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
    U0[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
  end
  copyto!(integ.U, U0)
  return integ
end

lagSteps!(integ, n) = (Oblique.sync!(integ); for _ = 1 : n; Oblique.step!(integ); end; Oblique.sync!(integ); integ)

lagTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                           refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)

# The average: its factor, its two scalars after the passive ones on both
# physics, neither diffused, the conditions that state them, a no-slip wall
# that copies them, and a restart's signature, which names the average.
@asfunction @testset "The Lagrangian average: its scalars, its conditions and its signature" begin
  avg = Oblique.LagrangianAverage()
  @test avg.theta == 1.5 && Oblique.LagrangianAverage(theta = 3).theta === 3.0 && isbits(lagFluid())
  @test occursin("theta", refusalOf(() -> Oblique.LagrangianAverage(theta = 0.0)))
  @test Oblique.nModelScalars(lagSgs()) == 2 && Oblique.nModelScalars(Oblique.DynamicSmagorinsky()) == 0
  @test Oblique.withFloatType(Float32, lagSgs()).average === avg

  physics = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = lagFluid(), passiveScalars = 1)
  L = Oblique.layout(physics)
  @test L.irhoZ == 5:5 && L.irhoK == 6:7 && L.iZ == 7:7 && L.iK == 8:9 && Oblique.nVars(physics) == 7
  @test Oblique.nTransportGradients(physics.transport, physics) == 3
  ip = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.2, viscosity = 0.01, passiveScalars = 1,
                                      diffusivity = 1.0e-3, subgrid = lagSgs())
  Li = Oblique.layout(ip)
  @test Li.iZ == 4:4 && Li.iK == 5:6
  @test ip.diffusivity == SV{3,Float64}((1.0e-3, 0.0, 0.0)) && ip.Sct[1] == 0.7 && all(isinf, ip.Sct[2:3])

  grid = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0])
  sig  = Oblique.equationSignature(testRun(lagProblem(), Oblique.SSPRK3(), grid))
  @test occursin("scalars 2, passive 0, model 2;", sig)
  @test occursin("DynamicSmagorinsky{Float64,CubeRootVolume,FaceFilter{Nothing},LagrangianAverage}", sig)

  # An inflow states both averages, and one that does not is refused.
  open(bc) = (g = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0]);
              foreach(k -> Oblique.setBC!(g, k, k == :left ? bc : Oblique.SlipWall()), keys(g.boundaryGroup));
              Oblique.sync!(setLagField!(testRun(lagProblem(), Oblique.SSPRK3(), g), x -> (300.0, [10.0, 0.0], 1.0e5))))
  inflow(; kw...) = Oblique.Inlet(; pressure = 1.0e5, density = 1.2, velocity = [10.0, 0.0], kw...)
  @test occursin("K has 1", refusalOf(() -> open(inflow(K = [0.5]))))
  @test refusalOf(() -> open(inflow(K = [0.01, 1.0]))) == ""

  # A no-slip wall copies the averages, where it holds the subgrid energy at zero.
  g = Oblique.CartesianGrid([8, 4], [0.0, 0.0], [1.0, 0.5])
  foreach(k -> Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(temperature = 320.0) : Oblique.NoSlipWall()),
          keys(g.boundaryGroup))
  integ = setLagField!(testRun(lagProblem(), Oblique.SSPRK3(), g), x -> (300.0, [20.0 * x[2], 0.0], 1.0e5);
                       I = x -> (0.01 + 0.02 * x[1], 1.0 + x[2]))
  Oblique.sync!(integ)
  iK = collect(Oblique.layout(integ.physics).iK)
  for side in (:bottom, :top, :left), ib = 1 : g.boundaryGroup[side].nf
    grp = g.boundaryGroup[side]
    @test integ.V[grp.gcell[ib], iK] ≈ integ.V[grp.bcell[ib], iK] rtol = 1.0e-14
  end
  gp = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  run = lagCavity(gp, lagPisoProblem(), directPISO())
  run.U[:, 4] .= 0.01 .+ [Oblique.cellCentroid(gp, c)[1] for c = 1 : gp.nCells] ./ 10
  run.U[:, 5] .= 1.0
  Oblique.sync!(run)
  for side in (:bottom, :top), ib = 1 : gp.boundaryGroup[side].nf
    grp = gp.boundaryGroup[side]
    @test run.U[grp.gcell[ib], 4:5] == run.U[grp.bcell[ib], 4:5]
  end
  @test occursin("subgrid DynamicSmagorinsky{Float64,CubeRootVolume,FaceFilter{Nothing},LagrangianAverage};",
                 Oblique.equationSignature(run))
end

# The coefficient is the state's, 'I_LM / I_MM' clipped to [0, CsMax^2], and
# the eddy viscosity 'rho C Delta^2 |S|' from it; the step's contractions are
# the procedure's over the density squared, their ratio the unaveraged
# coefficient; the relaxation rate is '(I_LM I_MM)^(1/8) / (theta Delta)', no
# smaller than the floor's; and a stage's source moves each average toward its
# contraction at that rate.
@asfunction @testset "The Lagrangian average's coefficient, contractions and relaxation" begin
  avg = Oblique.LagrangianAverage()
  @test Oblique.lagrangianRate(avg, 0.03, 2.0, 5.0, 0.1) ≈ (0.06)^(1 / 8) / 0.15 rtol = 1.0e-15
  @test Oblique.lagrangianRate(avg, 0.0, 0.0, 5.0, 0.1) ≈ (1.0e-8 * 25.0)^(1 / 8) / 0.15 rtol = 1.0e-15
  @test Oblique.lagrangianRate(avg, -0.03, 2.0, 5.0, 0.1) == Oblique.lagrangianRate(avg, 0.0, 2.0, 5.0, 0.1)
  @test Oblique.lagrangianRate(avg, 0.0, 0.0, 0.0, 0.1) == 0.0
  @test Oblique.lagrangianCoefficient(-1.0, 2.0, 1.0) == 0.0 && Oblique.lagrangianCoefficient(0.0, 0.0, 0.0) == 0.0
  @test Oblique.lagrangianCoefficient(0.3, 2.0, 1.0) == 0.15
  # Averages of round-off where the strain is not: almost none, not their ratio.
  @test Oblique.lagrangianCoefficient(nextfloat(0.0), nextfloat(0.0), 1.0e4) < 1.0e-300

  # The eddy viscosity of stated averages on a linear velocity field.
  A    = [30.0 -80.0; 55.0 -12.0]
  grid = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.2, 1.0])
  foreach(k -> Oblique.setBC!(grid, k, Oblique.SlipWall()), keys(grid.boundaryGroup))
  ILM(x) = 0.3 * sin(7.0 * x[1]) * cos(3.0 * x[2])
  IMM(x) = 1.0 + x[1] * x[2]
  integ = setLagField!(testRun(lagProblem(), Oblique.SSPRK3(), grid), x -> (300.0, A * collect(x), 1.0e5);
                       I = x -> (ILM(x), IMM(x)))
  Oblique.sync!(integ)
  own  = Oblique.ownedCells(grid)
  E    = Oblique.eddyViscosity(integ)
  S2   = 2 * (A[1,1]^2 + A[2,2]^2 + 2 * ((A[1,2] + A[2,1]) / 2)^2)
  r    = [ILM(Oblique.valueLocation(grid, c)) / IMM(Oblique.valueLocation(grid, c)) for c in own]
  want = LAG_RHO .* clamp.(r, 0.0, 0.25) .* 0.1^2 .* sqrt(S2)
  @test maximum(abs.(E[own] .- want)) < 1.0e-12 * maximum(want)
  @test any(<(0), r) && any(>(0.25), r) && any(==(0.0), E[own])
  @test Oblique.dynamicCoefficient(integ)[own] ≈ [max(ILM(Oblique.valueLocation(grid, c)), 0.0) /
                                              IMM(Oblique.valueLocation(grid, c)) for c in own] rtol = 1.0e-14

  # The step's contractions on a field with a resolved stress, against the
  # unaveraged procedure, and a stage's source from them.
  field(x) = (300.0 + 30.0 * sin(5.0 * x[1]), [70.0 * sin(6.0 * x[2]), -45.0 * cos(5.0 * x[1])] .+ A * collect(x),
              1.0e5)
  integ = setLagField!(testRun(lagProblem(), Oblique.SSPRK3(), grid), field;
                       I = x -> (0.02 * (1 + sin(4.0 * x[2])), 3.0e4 * (1.5 + cos(3.0 * x[1]))))
  Oblique.sync!(integ)
  Oblique.stableTimeStep(integ)
  P = integ.data.cache.coefficient
  @test integ.data.cache isa Oblique.StepCoefficient && size(P) == (grid.nCells, 2)
  plain = setLagField!(testRun(lagProblem(fluid = dynamicFluidOf(Oblique.DynamicSmagorinsky(average = Oblique.NoAverage()))),
                               Oblique.SSPRK3(), grid), field)
  Oblique.sync!(plain)
  C0 = Oblique.dynamicCoefficient(plain)
  @test all(P[own, 2] .> 0) && any(<(0), P[own, 1]) && any(>(0), P[own, 1])
  @test maximum(abs.(P[own, 1] ./ P[own, 2] .- C0[own])) < 1.0e-12 * maximum(abs, C0[own])
  # Kinematic: twice the density, the same contractions.
  dense = setLagField!(testRun(lagProblem(), Oblique.SSPRK3(), grid), x -> (field(x)[1], field(x)[2], 2.0e5))
  Oblique.sync!(dense)
  Oblique.stableTimeStep(dense)
  @test maximum(abs.(dense.data.cache.coefficient[own, :] .- P[own, :])) < 1.0e-12 * maximum(abs, P[own, :])
  rhoOf(c) = integ.U[c, Oblique.layout(integ.physics).irho]

  physics = integ.physics
  L = Oblique.layout(physics)
  F = zeros(size(integ.U))
  S = Oblique.sourceArray(physics, integ.data.ws, grid.nCells)
  Oblique.rhs!(F, S, integ.U, integ.V, integ.t, 1.0e-6, integ.problem, grid, integ.data.ws, Oblique.SerialExec();
           fresh = true, cache = integ.data.cache)
  for c in own
    I = (integ.V[c, L.iK[1]], integ.V[c, L.iK[2]])
    r = rhoOf(c) * Oblique.lagrangianRate(avg, I[1], I[2], P[c, 2], 0.1)
    @test S[c, L.irhoK[1]] ≈ r * (P[c, 1] - I[1]) rtol = 1.0e-13
    @test S[c, L.irhoK[2]] ≈ r * (P[c, 2] - I[2]) rtol = 1.0e-13
    @test S[c, L.irho] == 0 && all(iszero, S[c, L.irhou]) && S[c, L.irhoEt] == 0
  end
end

# A laminar shear layer has no resolved stress the model reads, and a uniform
# stream no strain: from averages of zero the coefficient stays exactly zero
# through a step of the layer, whose conduction then turns it, and through every
# step of the stream; and under PISO a channel between periodic ends runs as it
# does without a model.
@asfunction @testset "What the Lagrangian average leaves alone" begin
  layer(x) = (300.0 + 50.0 * tanh((x[2] - 0.5) / 0.1), [80.0 * tanh((x[2] - 0.5) / 0.1), 0.0], 1.0e5)
  grid = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false))
  for k in keys(grid.boundaryGroup)
    grid.boundaryGroup[k].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(grid, k, Oblique.SlipWall())
  end
  integ = setLagField!(testRun(lagProblem(), Oblique.SSPRK3(), grid), layer)
  Oblique.sync!(integ)
  Oblique.step!(integ)
  Oblique.sync!(integ)
  @test all(iszero, lagAverages(integ)[:, 1]) && any(>(0), lagAverages(integ)[:, 2])
  @test all(iszero, Oblique.dynamicCoefficient(integ)) && all(iszero, Oblique.eddyViscosity(integ))

  stream = setLagField!(testRun(lagProblem(), Oblique.SSPRK3(), Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0];
                                                                              periodic = (true, true))),
                        x -> (300.0, [40.0, -15.0], 1.0e5))
  Oblique.sync!(stream)
  for _ = 1 : 5; Oblique.step!(stream); end
  @test all(iszero, lagAverages(stream)) && all(iszero, Oblique.eddyViscosity(stream))

  function channel(subgrid)
    g = Oblique.CartesianGrid([16, 8], [0.0, 0.0], [2.0, 1.0]; periodic = (true, false))
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
    Oblique.setBC!(g, :top, Oblique.NoSlipWall())
    p = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.1, subgrid = subgrid,
                                                   force = Oblique.UniformForce([0.8, 0.0])),
                    Oblique.PressureVelocityFV(faceGradient = Oblique.Corrected(), scalarConvection = Oblique.Upwind(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    run = pisoRun(g, p; cfl = 1.0, maxStep = 0.1)
    fill!(run.U, 0.0)
    for c = 1 : g.nCells
      y = Oblique.cellCentroid(g, c)[2]
      run.U[c, 1] = 4 * y * (1 - y)
    end
    return run
  end
  withModel = lagSteps!(channel(lagSgs()), 20)
  plain     = lagSteps!(channel(Oblique.NoSubgrid()), 20)
  @test maximum(abs, Oblique.dynamicCoefficient(withModel)) < 1.0e-12
  @test maximum(abs.(withModel.U[:, 1:3] .- plain.U)) < 1.0e-12
end

# In a run: a closed periodic box keeps mass, momentum and total energy to
# round-off, the source acting on the averages alone; the averages are never
# negative and leave zero; an explicit scheme keeps the step's contractions,
# which its stages read, and follows a regrid; a stage given no cache takes
# its own state's. Under PISO a memory far shorter than a step takes the
# averages to the step's contractions, so the coefficient is the unaveraged
# procedure's, clipped at zero.
@asfunction @testset "The Lagrangian average in a run" begin
  grid = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  vortex(x) = (300.0 + 15.0 * sin(2pi * x[1]) * sin(2pi * x[2]),
               60.0 .* [sin(2pi * x[1]) * cos(4pi * x[2]) + 0.3 * sin(6pi * x[2]), -cos(2pi * x[1]) * sin(2pi * x[2])] .+
               [20.0, 0.0], 1.0e5)
  integ = setLagField!(testRun(lagProblem(fluid = lagFluid(mu = 1.0e-4), space = lagSpace(reconstruction = Oblique.VanLeer())),
                               Oblique.SSPRK3(), grid), vortex)
  Oblique.sync!(integ)
  @test Oblique.haloDepth(integ.problem, Oblique.SSPRK3()) ==
        Oblique.haloDepth(lagProblem(fluid = dynamicFluidOf(Oblique.Smagorinsky())), Oblique.SSPRK3())
  totals() = [sum(integ.U[c, k] * Oblique.cellVolume(grid, c) for c in Oblique.ownedCells(grid)) for k = 1:size(integ.U, 2)]
  L = Oblique.layout(integ.problem.physics)
  before = totals()
  for _ = 1:20; Oblique.step!(integ); end
  Oblique.sync!(integ)
  after = totals()
  @test abs(after[L.irho] - before[L.irho]) < 1.0e-13 * before[L.irho]
  @test abs(after[L.irhoEt] - before[L.irhoEt]) < 1.0e-13 * before[L.irhoEt]
  @test maximum(abs, after[L.irhou] .- before[L.irhou]) < 1.0e-12 * LAG_RHO * 60.0
  I = lagAverages(integ)
  @test minimum(I) >= 0 && any(>(0), I[:, 1]) && all(>(0), I[:, 2])
  @test maximum(Oblique.eddyViscosity(integ)) > 0

  rate(cache) = (F = zeros(size(integ.U)); S = Oblique.sourceArray(integ.problem.physics, integ.data.ws, grid.nCells);
                 Oblique.rhs!(F, S, integ.U, integ.V, integ.t, 1.0e-6, integ.problem, grid, integ.data.ws,
                          Oblique.SerialExec(); fresh = true, cache = cache); (F, S))
  Oblique.stableTimeStep(integ)
  @test rate(integ.data.cache) == rate(Oblique.NoCache())

  # Through a regrid the averages are remapped and the contractions follow.
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, periodic = (true, true))
  ad   = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x, l) -> x[1] < 0.5), minLevel = 3,
                        maxLevel = 4, refineAbove = 0.5, coarsenBelow = 0.1, interval = 2)
  run  = setLagField!(testRun(lagProblem(fluid = lagFluid(mu = 1.0e-4)), Oblique.SSPRK3(), tree;
                              callbacks = (Oblique.Regrid(ad),)), vortex; I = x -> (0.01, 2.0e4))
  Oblique.sync!(run)
  n0 = tree.nCells
  for _ = 1:4; Oblique.step!(run); end
  @test tree.nCells != n0 && size(run.data.cache.coefficient, 1) == tree.nCells
  @test all(isfinite, run.U) && minimum(lagAverages(run)) >= 0

  # A memory far shorter than a step.
  g = Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0])
  quick = lagCavity(g, lagPisoProblem(sgs = lagSgs(theta = 1.0e-12)), directPISO())
  ref   = lagCavity(Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0]),
                    lagPisoProblem(sgs = Oblique.DynamicSmagorinsky(average = Oblique.NoAverage())), directPISO())
  Oblique.sync!(ref)
  C0 = Oblique.dynamicCoefficient(ref)
  lagSteps!(quick, 1)
  own = Oblique.ownedCells(g)
  @test any(<(0), C0[own]) && any(>(0), C0[own])
  @test maximum(abs.(Oblique.dynamicCoefficient(quick)[own] .- max.(C0[own], 0.0))) < 1.0e-6 * maximum(C0[own])
  lagSteps!(quick, 4)
  @test minimum(lagAverages(quick)) >= 0 && all(isfinite, quick.U)
end

# The averages are the state's, so N ranks reproduce the serial run bit for
# bit at the pointwise models' halo: on the box under SSPRK3 at 2 and 4 ranks,
# a refined tree and a skewed unstructured grid, the finite-difference space at
# order 6, and under PISO with Jacobi on the box, a refined tree and a skewed
# grid.
@asfunction @testset "A decomposed run with the Lagrangian average reproduces serial" begin
  field(x) = (300.0 + 30.0 * sin(5.0 * x[1] + 2.0 * x[2]),
              [70.0 * sin(6.0 * x[2]) + 20.0, -45.0 * cos(5.0 * x[1])], 1.0e5)
  start(x) = (0.01 * (1 + x[1]), 2.0e4)
  walls!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Union{Oblique.Zerograd, Oblique.Periodic} ||
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [30.0, 0.0]) :
                       k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
  end
  tEnd = 3.0e-4
  function compare(problem, scheme, whole, pieces)
    g = whole()
    walls!(g)
    one = setLagField!(testRun(problem, scheme, g; wsCells = 200), field; I = start)
    Oblique.sync!(one)
    tS  = Oblique.solve!(one, tEnd)
    @test maximum(Oblique.eddyViscosity(one)) > 0
    ref = Dict(Oblique.domainCellId(g, c) => one.U[c, :] for c = 1 : g.nCells if Oblique.isOwned(g, c))
    grids, world = pieces()
    foreach(walls!, grids)
    integs = [setLagField!(testRun(problem, scheme, p; wsCells = 200), field; I = start) for p in grids]
    times  = zeros(length(grids))
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      times[r] = Oblique.solve!(integs[r], tEnd)
    end
    @test all(t -> t == tS, times)
    @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(p, c)]
              for (r, p) in enumerate(grids) for c = 1 : p.nCells if Oblique.isOwned(p, c))
  end

  problem = lagProblem(fluid = lagFluid(mu = 2.0e-2))
  scheme  = Oblique.SSPRK3()
  depth   = Oblique.haloDepth(problem, scheme)
  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    compare(problem, scheme, () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]),
            () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [1.0, 1.0];
                                                               nRanks = nR, procs = procs, haloDepth = depth)))
  end
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5)
  compare(problem, Oblique.MUSCLHancock(), tree,
          () -> (g = tree(); Oblique.loopbackOctreeGrids(g, Oblique.mortonPartition(g, 3); haloDepth = 2)))
  compare(problem, Oblique.MUSCLHancock(), () -> skewedSquare(12),
          () -> (g = skewedSquare(12); Oblique.loopbackUnstructGrids(g, Oblique.bisectionPartition(g, 3); haloDepth = 2)))
  fd = Oblique.Problem(problem.physics, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  fdDepth = Oblique.haloDepth(fd, scheme)
  compare(fd, scheme, () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]),
          () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [1.0, 1.0];
                                                             nRanks = 4, procs = (2, 2), haloDepth = fdDepth)))

  jacobi = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  pp = lagPisoProblem()
  for (gridOf, piecesOf) in
      ((() -> Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]),
        d -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0];
                                                          nRanks = 4, procs = (2, 2), haloDepth = d))),
       (lagTree, d -> (t = lagTree(); Oblique.loopbackOctreeGrids(t, Oblique.mortonPartition(t, 3); haloDepth = d))),
       (() -> skewedSquare(10),
        d -> (s = skewedSquare(10); Oblique.loopbackUnstructGrids(s, Oblique.bisectionPartition(s, 3); haloDepth = d))))
    one = lagSteps!(lagCavity(gridOf(), pp, jacobi), 8)
    @test any(>(0), lagAverages(one)[:, 1]) && maximum(Oblique.eddyViscosity(one)) > 0
    ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
    grids, world = piecesOf(Oblique.haloDepth(pp, jacobi))
    integs = [lagCavity(p, pp, jacobi) for p in grids]
    Oblique.lockstep(world) do r
      lagSteps!(integs[r], 8)
    end
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(p, c)]
              for (r, p) in enumerate(grids) for c in Oblique.ownedCells(p))
    @test all(i.t == one.t for i in integs)
  end
end

# Stopped, written, read and continued, a run is the uninterrupted one bit for
# bit: compressible under SSPRK3, whose contractions are its state's, and under
# PISO with BDF2, whose previous level holds the averages.
@asfunction @testset "A run with the Lagrangian average continues from a restart" begin
  dir = mktempdir()
  problem = lagProblem()
  box() = (g = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.0, 0.5]);
           foreach(k -> Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [30.0, 0.0]) : Oblique.NoSlipWall()),
                   keys(g.boundaryGroup)); g)
  start() = (i = setLagField!(testRun(problem, Oblique.SSPRK3(), box()),
                              x -> (300.0, [30.0 * x[2] + 10.0 * sin(6x[1]), 5.0 * cos(5x[2])], 1.0e5));
             Oblique.sync!(i); i)
  full = start()
  for _ = 1 : 8; Oblique.step!(full); end
  half = start()
  for _ = 1 : 4; Oblique.step!(half); end
  Oblique.writeRestart(half, joinpath(dir, "half"))
  cont = start()
  Oblique.readRestart!(cont, joinpath(dir, "half"), 4)
  for _ = 1 : 4; Oblique.step!(cont); end
  @test cont.U == full.U && cont.t == full.t
  @test any(>(0), lagAverages(full)[:, 1])

  scheme = directPISO(timeDerivative = Oblique.BDF2())
  pstart() = lagCavity(Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0]), lagPisoProblem(), scheme)
  pfull = lagSteps!(pstart(), 8)
  phalf = lagSteps!(pstart(), 4)
  Oblique.writeRestart(phalf, joinpath(dir, "piso"))
  pcont = pstart()
  Oblique.readRestart!(pcont, joinpath(dir, "piso"), 4)
  lagSteps!(pcont, 4)
  @test pcont.U == pfull.U && any(>(0), lagAverages(pfull)[:, 1])
end

# The average's loops could run on a device: under 'CheckedExec' every body is
# admissible, allocates nothing and widens nothing in 'Float32', on the box in
# 3D, a skewed unstructured grid, a cut tree, the finite-difference space and
# under PISO on a refined tree; and under 'MirrorExec' nothing a body reads is
# the host's.
@asfunction @testset "The Lagrangian average's loop bodies could run on a device" begin
  cutTree() = begin
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1); names = Dict(Int8(1) => :body))
    g
  end
  function run(gridOf, space, exec; T = Float64, arena = n -> Oblique.Workspace(n; T = T))
    g = gridOf()
    D = length(Oblique.cellCentroid(g, 1))
    physics = Oblique.NavierStokes(dim = D, thermo = TEST_GAS, transport = lagFluid(mu = 2.0e-2))
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0; zeros(D - 1)]) :
                       k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), g; exec = exec,
                     ws = arena(300 * max(g.nCells, g.nFaces)), control = Oblique.StepControl(cfl = 0.4))
    U0 = zeros(T, size(integ.U)...)
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      u = [30.0 * sin(3.0 * x[2]), 10.0 * cos(4.0 * x[1]), 20.0 * sin(5.0 * x[1])][1:D]
      Oblique.setConservedFromPrimitive!(physics, U0, c, 1.2, u, 300.0, Float64[]; K = [0.01, 1.0e4])
    end
    copyto!(integ.U, U0)
    Oblique.sync!(integ)
    for _ = 1 : 3; Oblique.step!(integ); end
    return integ
  end
  clean(rep) = isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values) &&
               isempty(rep.widened) && isempty(Oblique.allocatingKernels(rep)) && Oblique.admissible(rep)
  space = lagSpace()
  for (gridOf, sp) in ((() -> Oblique.CartesianGrid([8, 6, 6], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]), space),
                       (() -> skewedSquare(10), space), (cutTree, space),
                       (() -> Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]),
                        Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())))
    checked = Oblique.CheckedExec()
    integ   = run(gridOf, sp, checked; T = Float32)
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test clean(checked.report)
  end

  jacobi  = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                     pressureSolver = Oblique.Jacobi(nSweeps = 200))
  checked = Oblique.CheckedExec()
  piso    = lagSteps!(lagCavity(lagTree(), lagPisoProblem(passiveScalars = 1, diffusivity = 1.0e-3), jacobi;
                                T = Float32, exec = checked), 3)
  @test eltype(piso.U) === Float32 && all(isfinite, piso.U) && clean(checked.report)

  box    = () -> Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  serial = run(box, space, Oblique.SerialExec())
  ex     = Oblique.MirrorExec()
  mirror = run(box, space, ex; arena = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end
