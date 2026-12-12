# Subgrid models: the slot in the transport model, the filter width, the eddy
# viscosity as a field, and what it adds to the stress, the heat flux, the
# scalars' fluxes and the step's limit.

lesFluid(; mu = 1.0e-3, Cs = 0.17, filter = Oblique.CubeRootVolume(), Pr = 0.7, Prt = 0.9) =
  Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = Pr, Prt = Prt,
                     subgrid = Oblique.Smagorinsky(Cs = Cs, filter = filter))

lesProblem(dim; fluid = lesFluid(), reconstruction = Oblique.BarthJespersen(), passiveScalars = 0) =
  Oblique.Problem(Oblique.NavierStokes(dim = dim, thermo = TEST_GAS, transport = fluid,
                               passiveScalars = passiveScalars),
              Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = reconstruction,
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                               faceGradient = Oblique.Corrected()))

# The gas's density at the tests' pressure and temperature.
const LES_RHO = 1.0e5 / (TEST_GAS.R * 300.0)

# Smagorinsky's kinematic eddy viscosity for a 2D velocity gradient 'A', row i
# the gradient of component i.
smagorinsky2D(Cs, delta, A) =
  (Cs * delta)^2 * sqrt(2 * (A[1,1]^2 + A[2,2]^2 + 2 * ((A[1,2] + A[2,1]) / 2)^2))

# The slot: a transport model carries a subgrid model or none, a composite its
# one member's; the model is a value a kernel holds, in the run's float type;
# and an equation without one is named as it was before it could carry one.
@asfunction @testset "The subgrid slot" begin
  plain = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0e-3), Pr = 0.7)
  les   = lesFluid()
  fick  = Oblique.FickianDiffusion(diffusivity = 1.0e-4)
  @test plain.subgrid === Oblique.NoSubgrid() && plain.Prt == 0.9 && fick.Sct == 0.7
  @test Oblique.subgridModel(Oblique.Inviscid()) === Oblique.NoSubgrid()
  @test Oblique.subgridModel(plain) === Oblique.NoSubgrid()
  @test Oblique.subgridModel(fick) === Oblique.NoSubgrid()
  @test Oblique.subgridModel(les) === les.subgrid
  @test Oblique.subgridModel(Oblique.CompositeTransport(plain, fick)) === Oblique.NoSubgrid()
  @test Oblique.subgridModel(Oblique.CompositeTransport(fick, les)) === les.subgrid

  @test isbits(les) && isbits(Oblique.CompositeTransport(fick, les))
  les32 = Oblique.withFloatType(Float32, Oblique.CompositeTransport(les, fick))
  @test les32.members[1].subgrid isa Oblique.Smagorinsky{Float32, Oblique.CubeRootVolume}
  @test les32.members[1].Prt isa Float32 && les32.members[2].Sct isa Float32

  @test_throws ErrorException Oblique.Smagorinsky(Cs = -0.1)
  @test_throws ErrorException Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0), Pr = 0.7, Prt = 0.0)
  @test_throws ErrorException Oblique.FickianDiffusion(diffusivity = 1.0, Sct = 0.0)
  twice = Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = TEST_GAS,
                                       transport = Oblique.CompositeTransport(les, lesFluid(Cs = 0.1))),
                      lesProblem(2).space)
  @test occursin("one member", refusalOf(() -> Oblique.checkProblem(twice, Oblique.MUSCLHancock())))

  grid = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  name(fluid; kw...) = Oblique.equationSignature(testRun(lesProblem(2; fluid = fluid, kw...),
                                                     Oblique.MUSCLHancock(), grid))
  @test occursin("transport NewtonianFluid{Float64,ConstantViscosity{Float64}};", name(plain))
  @test occursin("transport CompositeTransport{Tuple{NewtonianFluid{Float64,ConstantViscosity{Float64}}," *
                 "FickianDiffusion{Float64}}};", name(Oblique.CompositeTransport(plain, fick); passiveScalars = 1))
  @test occursin("NewtonianFluid{Float64,ConstantViscosity{Float64},Smagorinsky{Float64,CubeRootVolume}};",
                 name(les))
  @test occursin("Smagorinsky{Float64,MaxSpacing}", name(lesFluid(filter = Oblique.MaxSpacing())))

  integ = testRun(lesProblem(2; fluid = plain), Oblique.MUSCLHancock(), grid)
  @test occursin("no subgrid model", refusalOf(() -> Oblique.eddyViscosity(integ)))
end

# Smagorinsky's model is a function of the strain rate: its closed form in a
# shear and in a strain, zero in a rotation exactly, the same for a 2D gradient
# as for the 3D one it is embedded in, and in the float type of what it is
# given.
@asfunction @testset "Smagorinsky's model, pointwise" begin
  m = Oblique.Smagorinsky(Cs = 0.2)
  tensor(rows...) = Oblique.SmallMat{3,Float64}(map(r -> SV{3,Float64}(r), rows))
  delta, a = 0.05, 37.0
  shear    = tensor((0.0, a, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
  strain   = tensor((a, 0.0, 0.0), (0.0, -a / 2, 0.0), (0.0, 0.0, -a / 2))
  rotation = tensor((0.0, -a, 0.0), (a, 0.0, 0.3 * a), (0.0, -0.3 * a, 0.0))
  @test Oblique.eddyViscosity(m, shear, delta) ≈ (0.2 * delta)^2 * a rtol = 1.0e-14
  @test Oblique.eddyViscosity(m, strain, delta) ≈ (0.2 * delta)^2 * a * sqrt(3.0) rtol = 1.0e-14
  @test Oblique.eddyViscosity(m, rotation, delta) == 0.0
  @test Oblique.eddyViscosity(Oblique.Smagorinsky(Cs = 0.0), shear, delta) == 0.0

  A  = [3.0 -7.0; 2.0 5.0]
  g2 = Oblique.velocityGradientTensor((SV{2,Float64}((A[1,1], A[1,2])), SV{2,Float64}((A[2,1], A[2,2]))))
  @test g2 == tensor((A[1,1], A[1,2], 0.0), (A[2,1], A[2,2], 0.0), (0.0, 0.0, 0.0))
  @test Oblique.eddyViscosity(m, g2, delta) ≈ smagorinsky2D(0.2, delta, A) rtol = 1.0e-14
  g1 = Oblique.velocityGradientTensor((SV{1,Float64}((a,)),))
  @test Oblique.eddyViscosity(m, g1, delta) ≈ (0.2 * delta)^2 * a * sqrt(2.0) rtol = 1.0e-14

  m32 = Oblique.withFloatType(Float32, m)
  g32 = Oblique.SmallMat{3,Float32}(map(r -> SV{3,Float32}(r), ((0.0f0, 37.0f0, 0.0f0),
                                                           (0.0f0, 0.0f0, 0.0f0), (0.0f0, 0.0f0, 0.0f0))))
  @test Oblique.eddyViscosity(m32, g32, 0.05f0) isa Float32
  @test Oblique.eddyViscosity(m32, g32, 0.05f0) ≈ (0.2 * delta)^2 * a rtol = 1.0e-6
end

# The filter width is the mesh's own arithmetic: the root of the cell's volume,
# the uncut one where a body cuts the cell, or its largest spacing.
@asfunction @testset "The filter width" begin
  cube, widest = Oblique.CubeRootVolume(), Oblique.MaxSpacing()
  box = Oblique.CartesianGrid([8, 4], [0.0, 0.0], [1.0, 1.0])
  c   = findfirst(i -> Oblique.isOwned(box, i), 1 : box.nCells)
  @test Oblique.filterWidth(cube, Oblique.gridView(box), c) ≈ sqrt(1 / 32) rtol = 1.0e-15
  @test Oblique.filterWidth(widest, Oblique.gridView(box), c) ≈ 1 / 4 rtol = 1.0e-15

  box3 = Oblique.CartesianGrid([4, 4, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
  c3   = findfirst(i -> Oblique.isOwned(box3, i), 1 : box3.nCells)
  @test Oblique.filterWidth(cube, Oblique.gridView(box3), c3) ≈ cbrt(1 / 128) rtol = 1.0e-15
  @test Oblique.filterWidth(widest, Oblique.gridView(box3), c3) ≈ 1 / 4 rtol = 1.0e-15

  line = Oblique.CartesianGrid([10], [0.0], [1.0])
  @test Oblique.filterWidth(cube, Oblique.gridView(line), findfirst(i -> Oblique.isOwned(line, i), 1 : line.nCells)) ≈
        0.1 rtol = 1.0e-15

  # A cut cell, a sliver among them, has its uncut box's width under both.
  cut = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
  Oblique.embedBoundary!(cut, Oblique.Halfspace([0.39, 0.39], [cosd(30.0), sind(30.0)]);
                     names = Dict(Int8(1) => :wall))
  mesh  = Oblique.gridView(cut)
  cells = [k for k = 1 : cut.nCells if Oblique.isOwned(cut, k) && Oblique.isCutCell(cut, k)]
  @test length(cells) > 4
  @test minimum(Oblique.cellVolume(cut, k) for k in cells) < 0.1 / 256
  @test all(Oblique.filterWidth(cube, mesh, k) == 1 / 16 for k in cells)
  @test all(Oblique.filterWidth(widest, mesh, k) == 1 / 16 for k in cells)
end

# On a linear velocity field the least-squares gradient is exact, so the eddy
# viscosity is its closed form in every owned cell of every mesh: across a
# coarse-fine face, where the filter width changes with the cell, in a cut cell
# and on skewed quadrilaterals.
@asfunction @testset "The eddy viscosity of a linear velocity field, on every mesh" begin
  A = [30.0 -80.0; 55.0 -12.0]
  field(x) = (300.0, [A[1,1] * x[1] + A[1,2] * x[2], A[2,1] * x[1] + A[2,2] * x[2]], 1.0e5)
  cutTree() = begin
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(g, Oblique.Halfspace([0.39, 0.39], [cosd(30.0), sind(30.0)]);
                       names = Dict(Int8(1) => :wall), redistribute = false)
    g
  end
  for filter in (Oblique.CubeRootVolume(), Oblique.MaxSpacing()),
      (name, grid) in (("box", Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0])),
                       ("skewed", skewedSquare(8)),
                       ("refined tree", Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                                       refine = (x, l) -> x[1] < 0.5)),
                       ("cut tree", cutTree()))
    integ = testRun(lesProblem(2; fluid = lesFluid(filter = filter)), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, field)
    E    = Oblique.eddyViscosity(integ)
    mesh = Oblique.gridView(grid)
    own  = [c for c = 1 : grid.nCells if Oblique.isOwned(grid, c) && Oblique.cellVolume(grid, c) > 0]
    want = [LES_RHO * smagorinsky2D(0.17, Oblique.filterWidth(filter, mesh, c), A) for c in own]
    @test maximum(abs.(E[own] .- want) ./ want) < 1.0e-9
    @test all(iszero, E[[c for c = 1 : grid.nCells if !Oblique.isOwned(grid, c)]])
    name == "refined tree" && @test length(unique(round.(want; sigdigits = 10))) >= 2
  end
end

# The Taylor-Green field's subgrid dissipation at t = 0, the integral of the
# eddy viscosity times 2 S:S, has a closed form: 2 S:S is 4 cos^2 x cos^2 y, and
# the integral of |cos|^3 over a period is 8/3. The eddy viscosity the code
# computes, against the exact strain, converges on it at the gradient's second
# order.
@asfunction @testset "The Taylor-Green field's subgrid dissipation" begin
  Cs, U0 = 0.17, 40.0
  errs = map((16, 32, 64)) do N
    grid  = Oblique.CartesianGrid([N, N], [0.0, 0.0], [2pi, 2pi]; periodic = (true, true))
    integ = testRun(lesProblem(2), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, x -> (300.0, U0 .* [sin(x[1]) * cos(x[2]), -cos(x[1]) * sin(x[2])], 1.0e5))
    Oblique.sync!(integ)
    E   = Oblique.eddyViscosity(integ)
    eps = 0.0
    for c = 1 : grid.nCells
      Oblique.isOwned(grid, c) || continue
      x    = Oblique.cellCentroid(grid, c)
      eps += E[c] * (2 * U0 * cos(x[1]) * cos(x[2]))^2 * Oblique.cellVolume(grid, c)
    end
    exact = LES_RHO * (Cs * 2pi / N)^2 * 8 * U0^3 * (8 / 3)^2
    abs(eps - exact) / exact
  end
  @test errs[1] < 1.0e-1
  @test errs[1] / errs[2] > 3.5 && errs[2] / errs[3] > 3.5
end

# What the model leaves alone: a uniform stream adds exactly nothing on every
# mesh, a solid-body rotation has no eddy viscosity, and a model with a zero
# constant is the fluid without one bit for bit.
@asfunction @testset "A uniform stream, a rotation and a zero constant" begin
  for (name, grid) in (("box",     Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0])),
                       ("unstruct", smallUnstruct(8, 6)),
                       ("octree",  Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3,
                                                  maxLevel = 4, refine = (x,l) -> x[1] < 0.5)))
    integ = testRun(lesProblem(2), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, x -> (300.0, [40.0, -15.0], 1.0e5))
    _, F_f = viscousRate(integ)
    @test all(iszero, F_f)
    @test all(iszero, Oblique.eddyViscosity(integ))

    omega = 200.0
    setFlowField!(integ, x -> (300.0, omega .* [-(x[2] - 0.3), x[1] - 0.4], 1.0e5))
    @test maximum(Oblique.eddyViscosity(integ)) < 1.0e-10 * LES_RHO * 0.17^2 / 64 * omega
  end

  function run(fluid)
    grid = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    for k in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0, 0.0]) :
                          k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
    end
    integ = testRun(lesProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, x -> (300.0 + 20.0 * x[1], [50.0 * sin(6.0 * x[2]), 30.0 * sin(5.0 * x[1])], 1.0e5))
    Oblique.sync!(integ)
    for _ = 1 : 8; Oblique.step!(integ); end
    return integ
  end
  plain, zero, les = run(Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0e-3), Pr = 0.7)),
                     run(lesFluid(Cs = 0.0)), run(lesFluid())
  @test zero.U == plain.U && zero.t == plain.t
  @test les.U != plain.U && all(isfinite, les.U)
end

# The stress, the heat flux and the work with an eddy viscosity. In a uniform
# shear with a linear temperature the eddy viscosity is uniform, so a face
# between two cells carries the shear (mu + mu_t) gamma, the conduction
# (mu / Pr + mu_t / Prt) cp dT/dy and the stress's work, and a cell is heated
# at (mu + mu_t) gamma^2. On a no-slip wall the shear is the molecular one.
@asfunction @testset "The subgrid stress and heat flux, and the wall's shear" begin
  mu, Pr, Prt, gamma, b = 1.0e-3, 0.7, 0.9, 400.0, 30.0
  Lx, H = 0.5, 1.0
  grid  = Oblique.CartesianGrid([4, 16], [0.0, 0.0], [Lx, H]; periodic = (true, false))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(temperature = 300.0))
  Oblique.setBC!(grid, :top,    Oblique.NoSlipWall(velocity = [gamma * H, 0.0], temperature = 300.0 + b * H))
  problem = lesProblem(2; fluid = lesFluid(mu = mu, Pr = Pr, Prt = Prt))
  integ   = testRun(problem, Oblique.MUSCLHancock(), grid)
  L       = Oblique.layout(problem.physics)
  setFlowField!(integ, x -> (300.0 + b * x[2], [gamma * x[2], 0.0], 1.0e5))

  E   = Oblique.eddyViscosity(integ)
  own = [c for c = 1 : grid.nCells if Oblique.isOwned(grid, c)]
  rho(y) = 1.0e5 / (TEST_GAS.R * (300.0 + b * y))
  mut(y) = rho(y) * (0.17 * sqrt(Lx / 4 * H / 16))^2 * gamma
  @test all(abs(E[c] - mut(Oblique.cellCentroid(grid, c)[2])) < 1.0e-9 * E[c] for c in own)
  @test minimum(E[own]) > 20 * mu

  F, F_f = viscousRate(integ)
  checked = 0
  for f = 1 : Oblique.nComputedFaces(grid)
    cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
    (Oblique.isOwned(grid, cL) && Oblique.isOwned(grid, cR) && Oblique.faceNormal(grid, f)[2] == 1.0) || continue
    y     = Oblique.faceCentroid(grid, f)[2]
    muEff = mu + (E[cL] + E[cR]) / 2
    kEff  = (mu / Pr + (E[cL] + E[cR]) / 2 / Prt) * TEST_GAS.Cp
    @test F_f[f, L.irhou[1]] ≈ -muEff * gamma rtol = 1.0e-10
    @test F_f[f, L.irhoEt] ≈ -muEff * gamma * gamma * y - kEff * b rtol = 1.0e-10
    checked += 1
  end
  @test checked == 4 * 15

  # The wall's faces carry no eddy viscosity: each wall feels mu gamma over its
  # length, and the floor, the colder, takes the molecular conduction.
  top, bottom = Oblique.surfaceLoads(integ, :top), Oblique.surfaceLoads(integ, :bottom)
  @test bottom.force[1] ≈ mu * gamma * Lx rtol = 1.0e-9
  @test top.force[1] ≈ -mu * gamma * Lx rtol = 1.0e-9
  @test bottom.heat ≈ mu / Pr * TEST_GAS.Cp * b * Lx rtol = 1.0e-9

  # A slip wall's normal stress takes the cell's eddy viscosity as it takes the
  # molecular one.
  physics = problem.physics
  v       = Oblique.loadPrimitives(integ.V, own[1], physics)
  grads   = (SV{2,Float64}((3.0, -4.0)), SV{2,Float64}((60.0, 20.0)), SV{2,Float64}((-35.0, 80.0)))
  n       = SV{2,Float64}((0.6, 0.8))
  thick   = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu + 0.02), Pr = Pr)
  @test Oblique.slipWallTransportFlux(problem.physics.transport, physics, v, grads, n, 0.1, 0.02) ==
        Oblique.slipWallTransportFlux(thick, physics, v, grads, n, 0.1, nothing)
end

# Beside the fluid in a composite, Fick's law takes the eddy viscosity over its
# turbulent Schmidt number: a scalar linear across a uniform shear crosses each
# face at (rho D + mu_t / Sct) times its gradient.
@asfunction @testset "A scalar's subgrid flux" begin
  mu, D, Sct, gamma, s = 1.0e-3, 2.0e-4, 0.6, 400.0, 0.5
  fluid = Oblique.CompositeTransport(lesFluid(mu = mu), Oblique.FickianDiffusion(diffusivity = D, Sct = Sct))
  grid  = Oblique.CartesianGrid([4, 16], [0.0, 0.0], [0.5, 1.0]; periodic = (true, false))
  Oblique.setBC!(grid, :bottom, Oblique.SlipWall())
  Oblique.setBC!(grid, :top,    Oblique.SlipWall())
  problem = lesProblem(2; fluid = fluid, passiveScalars = 1)
  physics = problem.physics
  integ   = testRun(problem, Oblique.MUSCLHancock(), grid)
  L       = Oblique.layout(physics)
  for c = 1 : grid.nCells
    x = Oblique.cellCentroid(grid, c)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, LES_RHO, [gamma * x[2], 0.0], 300.0, Float64[];
                                   Z = [0.2 + s * x[2]])
  end
  Oblique.updatePrimitives!(physics, integ.U, integ.V, trues(grid.nCells), Oblique.SerialExec())
  E   = Oblique.eddyViscosity(integ)
  mut = LES_RHO * (0.17 * sqrt(0.125 / 16))^2 * gamma
  @test all(abs(E[c] - mut) < 1.0e-9 * mut for c = 1 : grid.nCells if Oblique.isOwned(grid, c))

  _, F_f = viscousRate(integ)
  checked = 0
  for f = 1 : Oblique.nComputedFaces(grid)
    cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
    (Oblique.isOwned(grid, cL) && Oblique.isOwned(grid, cR) && Oblique.faceNormal(grid, f)[2] == 1.0) || continue
    @test F_f[f, L.irhoZ[1]] ≈ -(LES_RHO * D + mut / Sct) * s rtol = 1.0e-9
    checked += 1
  end
  @test checked == 4 * 15

  u, v = Oblique.loadState(integ.U, 30, physics), Oblique.loadPrimitives(integ.V, 30, physics)
  fick = fluid.members[2]
  @test Oblique.transportDiffusivity(fick, physics, u, v, nothing) == D
  @test Oblique.transportDiffusivity(fick, physics, u, v, mut) ≈ D + mut / (Sct * u[L.irho]) rtol = 1.0e-14
end

# The explicit step's limit counts the eddy viscosity: in a uniform shear, where
# it is uniform, the step is that of a fluid whose molecular viscosity is the
# sum, the two Prandtl numbers alike, and far below the molecular fluid's.
@asfunction @testset "The step's limit with an eddy viscosity" begin
  mu, gamma = 1.0e-4, 2.0e4
  function stepOf(fluid)
    grid = Oblique.CartesianGrid([4, 16], [0.0, 0.0], [0.05, 0.2]; periodic = (true, false))
    Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
    Oblique.setBC!(grid, :top,    Oblique.NoSlipWall(velocity = [gamma * 0.2, 0.0]))
    integ = testRun(lesProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, x -> (300.0, [gamma * x[2], 0.0], 1.0e5))
    Oblique.sync!(integ)
    return Oblique.stableTimeStep(integ), integ
  end
  dtLes, integ = stepOf(lesFluid(mu = mu, Cs = 2.0, Pr = 0.8, Prt = 0.8))
  mut = LES_RHO * (2.0 * 0.0125)^2 * gamma
  @test mut > 100 * mu
  dtThick, _ = stepOf(Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu + mut), Pr = 0.8))
  dtPlain, _ = stepOf(Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.8))
  @test dtLes ≈ dtThick rtol = 1.0e-9
  @test dtLes < 0.5 * dtPlain
  # The limit leaves the arena as it found it.
  @test integ.data.ws.cursor == 0
end

# A vortex with the model on. On a periodic box the fluxes telescope: mass,
# momentum and total energy are kept to round-off. Between adiabatic no-slip
# walls, which do no work and pass no heat, mass and total energy are.
@asfunction @testset "Conservation with a subgrid model" begin
  vortex(x) = (300.0 + 15.0 * sin(2pi * x[1]) * sin(2pi * x[2]),
               60.0 .* [sin(2pi * x[1]) * cos(2pi * x[2]), -cos(2pi * x[1]) * sin(2pi * x[2])] .+ [20.0, 0.0],
               1.0e5)
  function totals(integ)
    g = integ.grid
    return [sum(integ.U[c, k] * Oblique.cellVolume(g, c) for c = 1 : g.nCells if Oblique.isOwned(g, c))
            for k = 1 : size(integ.U, 2)]
  end
  L = Oblique.layout(lesProblem(2).physics)

  grid  = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  integ = testRun(lesProblem(2; fluid = lesFluid(Cs = 0.5), reconstruction = Oblique.VanLeer()), Oblique.SSPRK3(), grid)
  setFlowField!(integ, vortex)
  Oblique.sync!(integ)
  @test maximum(Oblique.eddyViscosity(integ)) > 10 * 1.0e-3
  before = totals(integ)
  for _ = 1 : 20; Oblique.step!(integ); end
  after = totals(integ)
  @test abs(after[L.irho] - before[L.irho]) < 1.0e-13 * before[L.irho]
  @test abs(after[L.irhoEt] - before[L.irhoEt]) < 1.0e-13 * before[L.irhoEt]
  @test maximum(abs, after[L.irhou] .- before[L.irhou]) < 1.0e-12 * LES_RHO * 60.0

  grid = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  for k in keys(grid.boundaryGroup); Oblique.setBC!(grid, k, Oblique.NoSlipWall()); end
  integ = testRun(lesProblem(2; fluid = lesFluid(Cs = 0.5)), Oblique.MUSCLHancock(), grid)
  setFlowField!(integ, x -> (300.0, 60.0 .* [sin(pi * x[1])^2 * sin(2pi * x[2]),
                                               -sin(2pi * x[1]) * sin(pi * x[2])^2], 1.0e5))
  Oblique.sync!(integ)
  before = totals(integ)
  for _ = 1 : 20; Oblique.step!(integ); end
  after = totals(integ)
  @test abs(after[L.irho] - before[L.irho]) < 1.0e-13 * before[L.irho]
  @test abs(after[L.irhoEt] - before[L.irhoEt]) < 1.0e-13 * before[L.irhoEt]
end

# The eddy viscosity is computed wherever a face reads it, from gradients a
# piece computes itself, so N ranks reproduce the serial run bit for bit: on
# the box, a refined tree and a skewed unstructured grid, under both filter
# widths.
@asfunction @testset "A decomposed run with a subgrid model reproduces serial" begin
  field(x) = (300.0 + 30.0 * sin(5.0 * x[1] + 2.0 * x[2]),
              [70.0 * sin(6.0 * x[2]) + 20.0, -45.0 * cos(5.0 * x[1])], 1.0e5)
  walls!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Union{Oblique.Zerograd, Oblique.Periodic} ||
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [30.0, 0.0]) :
                       k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
  end
  tEnd = 3.0e-4

  function compare(problem, scheme, whole, pieces)
    g = whole()
    walls!(g)
    one = setFlowField!(testRun(problem, scheme, g; wsCells = 200), field)
    Oblique.sync!(one)
    tS  = Oblique.solve!(one, tEnd)
    ref = Dict(Oblique.domainCellId(g, c) => one.U[c, :] for c = 1 : g.nCells if Oblique.isOwned(g, c))
    grids, world = pieces()
    foreach(walls!, grids)
    integs = [setFlowField!(testRun(problem, scheme, p; wsCells = 200), field) for p in grids]
    times  = zeros(length(grids))
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      times[r] = Oblique.solve!(integs[r], tEnd)
    end
    @test all(t -> t == tS, times)
    @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(p, c)]
              for (r, p) in enumerate(grids) for c = 1 : p.nCells if Oblique.isOwned(p, c))
  end

  for filter in (Oblique.CubeRootVolume(), Oblique.MaxSpacing())
    problem = lesProblem(2; fluid = lesFluid(filter = filter))
    for scheme in (Oblique.MUSCLHancock(), Oblique.SSPRK3()), (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
      depth = Oblique.haloDepth(problem, scheme)
      compare(problem, scheme, () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]),
              () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [1.0, 1.0];
                                                                 nRanks = nR, procs = procs, haloDepth = depth)))
    end
    tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                            refine = (x, l) -> x[1] < 0.5)
    compare(problem, Oblique.MUSCLHancock(), tree,
            () -> (g = tree(); Oblique.loopbackOctreeGrids(g, Oblique.mortonPartition(g, 3); haloDepth = 2)))
    compare(problem, Oblique.MUSCLHancock(), () -> skewedSquare(12),
            () -> (g = skewedSquare(12); Oblique.loopbackUnstructGrids(g, Oblique.bisectionPartition(g, 3);
                                                                   haloDepth = 2)))
  end
end

# The finite-difference space carries the model too. At order 2 it is the finite
# volumes' run bit for bit. Above it each cell's own flux takes the cell's eddy
# viscosity: in a uniform shear a cell away from the walls is heated at
# (mu + mu_t) gamma^2 and its momentum is left alone, a model with a zero
# constant is the fluid without one bit for bit, and a decomposed run is the
# serial one.
@asfunction @testset "A subgrid model on the finite-difference space" begin
  fluid   = lesFluid(mu = 2.0e-5)
  physics = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = fluid)
  L       = Oblique.layout(physics)
  shearBox() = begin
    g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5e-3, 1.0e-3])
    for s in (:left, :right, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = 300.0)); end
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [30.0, 0.0], temperature = 350.0))
    g
  end
  function march(space, physics; steps = 12)
    g = shearBox()
    integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), g; cfl = 0.4)
    setFlowField!(integ, x -> (300.0 + 5.0e4 * x[2], [3.0e4 * x[2] + 8.0 * sin(2pi * x[1] / 1.5e-3), 0.0], 1.0e5))
    Oblique.sync!(integ)
    for _ = 1 : steps; Oblique.step!(integ); end
    return integ
  end

  fv = march(Oblique.FiniteVolume(flux = Oblique.KEEPFlux(), reconstruction = Oblique.CellStates(),
                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                              faceGradient = Oblique.Corrected(Oblique.CentralDifference(2))), physics)
  fd = march(Oblique.PointValueFD(order = 2, flux = Oblique.KEEPFlux()), physics)
  @test fd.U == fv.U && fd.t == fv.t && all(isfinite, fd.U)

  plain = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS,
                           transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-5), Pr = 0.7))
  zero  = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = lesFluid(mu = 2.0e-5, Cs = 0.0))
  for order in (4, 6)
    space = Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux())
    a, b, c = march(space, plain), march(space, zero), march(space, physics)
    @test a.U == b.U && a.t == b.t
    @test c.U != a.U && all(isfinite, c.U)
  end

  gamma = 3.0e4
  for order in (4, 6, 8)
    space   = Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux())
    problem = Oblique.Problem(physics, space)
    # Periodic along the stream, as the one-rank piece that reaches across.
    grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition(
      [16, 24], [0.0, 0.0], [1.0e-3, 1.5e-3]; nRanks = 1, procs = (1, 1), periodic = (true, false),
      haloDepth = Oblique.haloDepth(problem, Oblique.SSPRK3())))
    g = grids[1]
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [gamma * 1.5e-3, 0.0]))
    integ = testRun(problem, Oblique.SSPRK3(), g)
    setFlowField!(integ, x -> (300.0, [gamma * x[2], 0.0], 1.0e5))
    F_f = zeros(Oblique.nComputedFaces(g), size(integ.U, 2))
    Oblique.lockstep(world) do r
      Oblique.pointValueTransport!(fluid, space, F_f, g, integ.U, integ.V, 0.0, problem, integ.data.ws,
                               Oblique.SerialExec())
    end
    F = zeros(g.nCells, size(integ.U, 2))
    Oblique.fluxFaceToCell!(F, g, F_f)
    mut  = LES_RHO * (0.17 * 0.0625e-3)^2 * gamma
    deep = [c for c = 1 : g.nCells
            if Oblique.isOwned(g, c) && 0.5e-3 < Oblique.cellCentroid(g, c)[2] < 1.0e-3]
    @test length(deep) == 16 * 8
    @test maximum(abs, F[deep, L.irhoEt] .- (2.0e-5 + mut) * gamma^2) < 1.0e-8 * (2.0e-5 + mut) * gamma^2
    @test maximum(abs, F[deep, L.irhou]) < 1.0e-8 * (2.0e-5 + mut) * gamma / 0.0625e-3
  end

  space = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())
  problem, scheme = Oblique.Problem(physics, space), Oblique.SSPRK3()
  field(x) = (300.0 + 5.0e4 * x[2], [3.0e4 * x[2] + 8.0 * sin(2pi * x[1] / 1.5e-3), 0.0], 1.0e5)
  walls!(g) = (Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 300.0));
               Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [30.0, 0.0], temperature = 350.0)))
  dec(nR, procs) = Oblique.CartesianDecomposition([24, 16], [0.0, 0.0], [1.5e-3, 1.0e-3]; nRanks = nR, procs = procs,
                                              haloDepth = Oblique.haloDepth(problem, scheme),
                                              periodic = (true, false))
  function pieces(nR, procs)
    grids, world = Oblique.loopbackGrids(dec(nR, procs))
    foreach(walls!, grids)
    integs = [setFlowField!(testRun(problem, scheme, g; cfl = 0.4), field) for g in grids]
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      for _ = 1 : 8; Oblique.step!(integs[r]); end
    end
    return grids, integs
  end
  g1, i1 = pieces(1, (1, 1))
  ref = Dict(Oblique.globalCellId(g1[1], c) => i1[1].U[c, :] for c in Oblique.ownedCells(g1[1]))
  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    grids, integs = pieces(nR, procs)
    @test all(integs[r].t == i1[1].t for r = 1 : nR)
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
              for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end
end

# The model's loops could run on a device: under 'CheckedExec' every body is
# admissible, allocates nothing and widens nothing in 'Float32', on the box, a
# skewed unstructured grid, a cut tree and the finite-difference space, and
# under 'MirrorExec' nothing a body reads is the host's, the run the serial one.
@asfunction @testset "A subgrid model's loop bodies could run on a device" begin
  fvSpace   = lesProblem(2).space
  cutTree() = begin
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1); names = Dict(Int8(1) => :body))
    g
  end
  function run(gridOf, space, scheme, exec; T = Float64, arena = n -> Oblique.Workspace(n; T = T),
               filter = Oblique.CubeRootVolume())
    fluid   = Oblique.CompositeTransport(lesFluid(mu = 2.0e-2, filter = filter),
                                     Oblique.FickianDiffusion(diffusivity = 5.0e-2))
    physics = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = fluid, passiveScalars = 1)
    g = gridOf()
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0, 0.0]) :
                       k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), scheme, g; exec = exec,
                     ws = arena(300 * max(g.nCells, g.nFaces)), control = Oblique.StepControl(cfl = 0.4))
    U0 = zeros(T, size(integ.U)...)
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      Oblique.setConservedFromPrimitive!(physics, U0, c, 1.2, [30.0 * sin(3.0 * x[2]), 10.0 * cos(4.0 * x[1])],
                                     300.0, Float64[]; Z = [0.5 + 0.3 * sin(5.0 * x[1])])
    end
    copyto!(integ.U, U0)
    Oblique.sync!(integ)
    for _ = 1 : 3; Oblique.step!(integ); end
    return integ
  end

  box() = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  for (gridOf, space, scheme, filter) in
      ((box, fvSpace, Oblique.MUSCLHancock(), Oblique.CubeRootVolume()),
       (() -> skewedSquare(10), fvSpace, Oblique.SSPRK3(), Oblique.MaxSpacing()),
       (cutTree, fvSpace, Oblique.MUSCLHancock(), Oblique.MaxSpacing()),
       (box, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()), Oblique.SSPRK3(), Oblique.CubeRootVolume()))
    checked = Oblique.CheckedExec()
    integ   = run(gridOf, space, scheme, checked; T = Float32, filter = filter)
    rep     = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end

  serial = run(box, fvSpace, Oblique.MUSCLHancock(), Oblique.SerialExec())
  ex     = Oblique.MirrorExec()
  mirror = run(box, fvSpace, Oblique.MUSCLHancock(), ex; arena = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end

# ---------------------------------------------------------------------------
# The pointwise models beside Smagorinsky's: WALE, Vreman's and the Sigma model.

const LES_MODELS = (Oblique.Smagorinsky(), Oblique.WALE(), Oblique.Vreman(), Oblique.Sigma())

lesTensor(A) = Oblique.SmallMat{3,Float64}(ntuple(i -> SV{3,Float64}((A[i,1], A[i,2], A[i,3])), 3))

# Each model written with matrices, as its paper states it.
function modelByMatrices(m::Oblique.WALE, A, delta)
  S, G2 = (A + A') / 2, A * A
  Sd    = (G2 + G2') / 2 - tr(G2) / 3 * I
  return (m.Cw * delta)^2 * sum(abs2, Sd)^1.5 / (sum(abs2, S)^2.5 + sum(abs2, Sd)^1.25)
end
function modelByMatrices(m::Oblique.Vreman, A, delta)
  beta = delta^2 * A * A'
  return m.c * sqrt((tr(beta)^2 - tr(beta * beta)) / 2 / sum(abs2, A))
end
function modelByMatrices(m::Oblique.Sigma, A, delta)
  s = svdvals(A)
  return (m.Csigma * delta)^2 * s[3] * (s[1] - s[2]) * (s[2] - s[3]) / s[1]^2
end

# A velocity gradient with no structure, its size varying over four decades.
lesGradient(k) = [sin(1.3 * k * i + 2.1 * j + 0.7 * k * i * j) * 10.0^(mod(k, 5) - 2) for i = 1 : 3, j = 1 : 3]

# Each model's closed form: against its paper's matrices on gradients without
# structure, and by hand in a rotation, a strain and a 2D gradient embedded.
@asfunction @testset "WALE, Vreman's and the Sigma model, pointwise" begin
  wale, vreman, sigma = Oblique.WALE(), Oblique.Vreman(), Oblique.Sigma()
  delta = 0.03
  for m in (wale, vreman, sigma)
    worst = maximum(abs(Oblique.eddyViscosity(m, lesTensor(lesGradient(k)), delta) /
                        modelByMatrices(m, lesGradient(k), delta) - 1) for k = 1 : 500)
    @test worst < (m isa Oblique.Sigma ? 1.0e-8 : 1.0e-12)
  end

  omega    = 37.0
  rotation = [0.0 -omega 0.0; omega 0.0 0.0; 0.0 0.0 0.0]
  @test Oblique.eddyViscosity(wale, lesTensor(rotation), delta) ≈
        (0.325 * delta)^2 * (2 / 3)^(1 / 4) * omega rtol = 1.0e-13
  @test Oblique.eddyViscosity(vreman, lesTensor(rotation), delta) ≈ 0.07 * delta^2 * omega / sqrt(2) rtol = 1.0e-13
  strain = [3.0 0.0 0.0; 0.0 -2.0 0.0; 0.0 0.0 1.0] .* omega
  @test Oblique.eddyViscosity(sigma, lesTensor(strain), delta) ≈ (1.35 * delta)^2 * omega / 9 rtol = 1.0e-10

  A2 = [3.0 -7.0; 2.0 5.0]
  g2 = Oblique.velocityGradientTensor((SV{2,Float64}((A2[1,1], A2[1,2])), SV{2,Float64}((A2[2,1], A2[2,2]))))
  A3 = [A2 zeros(2); zeros(1, 3)]
  @test Oblique.eddyViscosity(wale, g2, delta) ≈ modelByMatrices(wale, A3, delta) rtol = 1.0e-13
  @test Oblique.eddyViscosity(vreman, g2, delta) ≈ modelByMatrices(vreman, A3, delta) rtol = 1.0e-13

  for m in (wale, vreman, sigma)
    @test isbits(m)
    @test Oblique.eddyViscosity(typeof(m)(0.0, m.filter), lesTensor(lesGradient(3)), delta) == 0.0
    @test Oblique.eddyViscosity(m, lesTensor(zeros(3, 3)), delta) == 0.0
  end
  @test_throws ErrorException Oblique.WALE(Cw = -1.0)
  @test_throws ErrorException Oblique.Vreman(c = -1.0)
  @test_throws ErrorException Oblique.Sigma(Csigma = -1.0)
end

# Where each model vanishes: all three in a pure shear, exactly, which
# Smagorinsky's does not; the Sigma model also in a solid-body rotation, in a
# flow of two dimensions and two components, exactly, and in an axisymmetric or
# an isotropic expansion; WALE in an isotropic expansion. WALE and Vreman's act
# in a rotation.
@asfunction @testset "Where the pointwise models vanish" begin
  smagorinsky, wale, vreman, sigma = LES_MODELS
  a, delta = 37.0, 0.03
  scale    = delta^2 * a
  of(m, A) = Oblique.eddyViscosity(m, lesTensor(A), delta)

  shear = [0.0 a 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
  @test of(smagorinsky, shear) > 1.0e-2 * scale
  @test of(wale, shear) == 0.0 && of(vreman, shear) == 0.0 && of(sigma, shear) == 0.0

  rotation = [0.0 -a 0.3a; a 0.0 -0.6a; -0.3a 0.6a 0.0]
  @test of(smagorinsky, rotation) == 0.0
  @test of(sigma, rotation) < 1.0e-10 * scale
  @test of(wale, rotation) > 1.0e-2 * scale && of(vreman, rotation) > 1.0e-3 * scale

  planar = [1.0 2.0 0.0; -3.0 0.5 0.0; 0.0 0.0 0.0] .* a
  @test of(sigma, planar) == 0.0
  @test of(wale, planar) > 1.0e-2 * scale && of(vreman, planar) > 1.0e-2 * scale

  isotropic = [a 0.0 0.0; 0.0 a 0.0; 0.0 0.0 a]
  @test of(sigma, isotropic) < 1.0e-6 * scale && of(wale, isotropic) < 1.0e-10 * scale
  @test of(vreman, isotropic) > 1.0e-2 * scale
  for axisymmetric in ([2a 0.0 0.0; 0.0 -a 0.0; 0.0 0.0 -a], [a 0.0 0.0; 0.0 a 0.0; 0.0 0.0 -2a],
                       [a 0.0 0.0; 0.0 3a 0.0; 0.0 0.0 a])
    @test of(sigma, axisymmetric) < 1.0e-6 * scale
  end
end

# Toward a wall the velocity along it is linear in the distance and the velocity
# to it quadratic. On the gradient of such a field the eddy viscosity falls as
# the cube of the distance under WALE and the Sigma model, as the distance under
# Vreman's, and not at all under Smagorinsky's.
@asfunction @testset "The pointwise models toward a wall" begin
  x, z = 0.3, 0.7
  nearWall(y) = [y * 1.1 * cos(x)  1.1 * sin(x) + 0.4  0.3 * y;
                 0.8 * y^2         2 * y * (0.8 * x + 0.5)  -0.6 * y^2;
                 0.2 * y           0.9 + 0.2 * x - 0.5 * z  -0.5 * y]
  exponent(m) = log10(Oblique.eddyViscosity(m, lesTensor(nearWall(1.0e-3)), 1.0) /
                      Oblique.eddyViscosity(m, lesTensor(nearWall(1.0e-4)), 1.0))
  smagorinsky, wale, vreman, sigma = LES_MODELS
  @test abs(exponent(smagorinsky)) < 1.0e-3
  @test abs(exponent(wale) - 3) < 1.0e-3
  @test abs(exponent(vreman) - 1) < 1.0e-3
  @test abs(exponent(sigma) - 3) < 1.0e-3
end

# No model gives a negative or a non-finite eddy viscosity, whatever the
# gradient, in either float type; and in 'Float32' each keeps the type.
@asfunction @testset "The pointwise models are never negative" begin
  for m in LES_MODELS, T in (Float64, Float32)
    mT = Oblique.withFloatType(T, m)
    @test typeof(mT).parameters[1] === T
    ok = true
    for k = 1 : 2000
      A  = lesGradient(k)
      k % 7 == 0 && (A[3, :] .= 0; A[:, 3] .= 0)        # a flow that does not vary along z
      k % 11 == 0 && (A = A - A')                       # a rotation
      g  = Oblique.SmallMat{3,T}(ntuple(i -> SV{3,T}((T(A[i,1]), T(A[i,2]), T(A[i,3]))), 3))
      nu = Oblique.eddyViscosity(mT, g, T(0.03))
      ok &= nu isa T && isfinite(nu) && nu >= 0
    end
    @test ok
  end
end

# Each model through the field: its closed form on a linear velocity field on
# the box and a refined tree, a restart's signature naming it, and its loop
# bodies admissible in 'Float32' in 3D.
@asfunction @testset "The pointwise models as a field" begin
  A = [30.0 -80.0; 55.0 -12.0]
  field(x) = (300.0, [A[1,1] * x[1] + A[1,2] * x[2], A[2,1] * x[1] + A[2,2] * x[2]], 1.0e5)
  A3 = [A zeros(2); zeros(1, 3)]
  fluidOf(m) = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0e-3), Pr = 0.7, subgrid = m)
  for m in (Oblique.WALE(), Oblique.Vreman(), Oblique.Sigma(filter = Oblique.MaxSpacing())),
      grid in (Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0]),
               Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5))
    integ = testRun(lesProblem(2; fluid = fluidOf(m)), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, field)
    E    = Oblique.eddyViscosity(integ)
    mesh = Oblique.gridView(grid)
    own  = [c for c = 1 : grid.nCells if Oblique.isOwned(grid, c)]
    if m isa Oblique.Sigma
      # A flow in two dimensions has none.
      @test all(iszero, E[own])
    else
      want = [LES_RHO * modelByMatrices(m, A3, Oblique.filterWidth(Oblique.filterStrategy(m), mesh, c)) for c in own]
      @test maximum(abs.(E[own] .- want) ./ want) < 1.0e-9
    end
    @test occursin(string(nameof(typeof(m)), "{Float64,", nameof(typeof(Oblique.filterStrategy(m))), "}"),
                   Oblique.equationSignature(integ))
  end

  for m in (Oblique.WALE(), Oblique.Vreman(), Oblique.Sigma())
    physics = Oblique.NavierStokes(dim = 3, thermo = TEST_GAS, transport = fluidOf(m))
    g = Oblique.CartesianGrid([8, 6, 6], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0, 0.0, 0.0]) :
                       k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
    end
    checked = Oblique.CheckedExec()
    integ = Oblique.init(Oblique.Problem(physics, lesProblem(3).space), Oblique.SSPRK3(), g; exec = checked,
                     ws = Oblique.Workspace(300 * max(g.nCells, g.nFaces); T = Float32),
                     control = Oblique.StepControl(cfl = 0.4))
    U0 = zeros(Float32, size(integ.U)...)
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      Oblique.setConservedFromPrimitive!(physics, U0, c, 1.2,
                                     [30.0 * sin(3.0 * x[2]), 10.0 * cos(4.0 * x[3]), 20.0 * sin(5.0 * x[1])],
                                     300.0, Float64[])
    end
    copyto!(integ.U, U0)
    Oblique.sync!(integ)
    @test maximum(Oblique.eddyViscosity(integ)) > 0
    for _ = 1 : 3; Oblique.step!(integ); end
    rep = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# ---------------------------------------------------------------------------
# The test filter and the dynamic Smagorinsky model.

dynamicFluid(; mu = 1.0e-3, average = Oblique.FilterAverage(), testFilter = Oblique.FaceFilter(),
             filter = Oblique.CubeRootVolume()) =
  Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.7,
                     subgrid = Oblique.DynamicSmagorinsky(filter = filter, testFilter = testFilter,
                                                      average = average))

# The owned cells 'layers' faces or more from every condition's face.
function cellsAwayFromConditions(grid, layers)
  mesh = Oblique.gridView(grid)
  near = [Oblique.isOwned(grid, c) &&
          any(Oblique.gradientCell(mesh, Oblique.cellFaceGeom(mesh, c, i)[1]) == 0 for i = 1:Oblique.nCellFaces(mesh, c))
          for c = 1:grid.nCells]
  for _ = 2:layers
    grown = copy(near)
    for c = 1:grid.nCells
      Oblique.isOwned(grid, c) || continue
      for i = 1:Oblique.nCellFaces(mesh, c)
        n = Oblique.gradientCell(mesh, Oblique.cellFaceGeom(mesh, c, i)[1])
        n > 0 && near[n] && (grown[c] = true)
      end
    end
    near = grown
  end
  return [c for c = 1:grid.nCells if Oblique.isOwned(grid, c) && !near[c]]
end

# The test filter's weights in owned cell c, written from the geometry: each
# face's area times the far cell's share of the linear interpolation, over the
# cell's faces' area; and the covariance of the samples' positions under them.
function filterWeights(grid, c)
  mesh = Oblique.gridView(grid)
  D    = length(Oblique.cellCentroid(grid, c))
  area = sum(Oblique.faceArea(mesh, Oblique.cellFace(mesh, c, i)[1]) for i = 1:Oblique.nCellFaces(mesh, c))
  cells, weights, offsets = Int[], Float64[], Vector{Float64}[]
  for i = 1:Oblique.nCellFaces(mesh, c)
    f, _ = Oblique.cellFace(mesh, c, i)
    L, R = Oblique.LCell(mesh, f), Oblique.RCell(mesh, f)
    n    = L == c ? R : L
    g    = Oblique.gradientCell(mesh, n)
    g > 0 || continue
    n_f  = Oblique.faceNormal(mesh, f)
    dL   = dot(Oblique.faceCentroid(mesh, f) - Oblique.valueLocation(mesh, L), n_f)
    dR   = dot(Oblique.valueLocation(mesh, R) - Oblique.faceCentroid(mesh, f), n_f)
    push!(cells, g)
    push!(weights, Oblique.faceArea(mesh, f) * (n == R ? dL : dR) / (dL + dR) / area)
    push!(offsets, collect(Oblique.valueLocation(mesh, n) - Oblique.valueLocation(mesh, c)))
  end
  m   = sum(w .* r for (w, r) in zip(weights, offsets); init = zeros(D))
  cov = sum(w .* (r * r') for (w, r) in zip(weights, offsets); init = zeros(D, D)) - m * m'
  return cells, weights, cov
end

# The filter is a correction about the cell's value: a uniform field passes
# exactly on every mesh, cut cells included. A linear one passes exactly on the
# box, uniform and graded, away from a condition, its samples symmetric about
# the cell. On the periodic box a Fourier mode is multiplied by the filter's
# transfer function, '1/2 + sum_d cos(k_d h) / (2 D)', exactly.
@asfunction @testset "The test filter" begin
  tf, exec = Oblique.FaceFilter(), Oblique.SerialExec()
  cutTree() = begin
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(g, Oblique.Halfspace([0.39, 0.39], [cosd(30.0), sind(30.0)]);
                       names = Dict(Int8(1) => :wall), redistribute = false)
    g
  end
  meshes = (("box", Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0])),
            ("graded box", Oblique.CartesianGrid([10, 8], [0.0, 0.0], [1.0, 1.0]; grading = (4.0, 0.25))),
            ("3D box", Oblique.CartesianGrid([6, 5, 4], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
            ("refined tree", Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                            refine = (x, l) -> x[1] < 0.5)),
            ("skewed", skewedSquare(8)),
            ("polyhedra", Oblique.readPolyMesh(foamFixture("polyhedra3D"))),
            ("cut tree", cutTree()))
  filtered(grid, W) = Oblique.testFilter!(zeros(grid.nCells, 2), tf, grid, W,
                                      Oblique.Workspace(20 * max(grid.nCells, grid.nFaces)), exec)
  for (name, grid) in meshes
    own = Oblique.ownedCells(grid)
    out = filtered(grid, fill(3.7, grid.nCells, 2))
    @test all(out[own, :] .== 3.7)
    @test all(iszero, out[setdiff(1:grid.nCells, own), :])
  end
  for (name, grid) in meshes[1:3]
    a = [0.7, -1.3, 2.1]
    W = [1.0 + sum(a[d] * Oblique.valueLocation(grid, c)[d] for d = 1:length(Oblique.cellCentroid(grid, c)))
         for c = 1:grid.nCells]
    out  = filtered(grid, [W W])
    away = cellsAwayFromConditions(grid, 1)
    @test length(away) > 4
    @test maximum(abs.(out[away, 1] .- W[away])) < 1.0e-14
  end

  for D = 2:3, k in ([3, 0, 0], [2, 3, 1])
    N    = 12
    grid = Oblique.CartesianGrid(fill(N, D), zeros(D), ones(D); periodic = ntuple(_ -> true, D))
    kv   = 2pi .* k[1:D]
    W    = [cos(dot(kv, Oblique.cellCentroid(grid, c)) + 0.4) for c = 1:grid.nCells]
    out  = filtered(grid, [W W])
    own  = Oblique.ownedCells(grid)
    G    = 1 / 2 + sum(cos(kv[d] / N) for d = 1:D) / (2D)
    @test maximum(abs.(out[own, 1] .- G .* W[own])) < 1.0e-14
  end
end

# The filter's width over the mesh's, measured from its weights: its variance
# per direction added to the mesh filter's. On a box of squares or cubes it is
# sqrt(1 + 6 / D), 2 in 2D and sqrt(3) in 3D, in every cell away from a
# condition; on a refined tree within a few per cent of it; on polyhedra spread
# about it; and a stated ratio is the ratio.
@asfunction @testset "The test filter's width" begin
  function ratios(grid, tf = Oblique.FaceFilter())
    mesh = Oblique.gridView(grid)
    D    = length(Oblique.cellCentroid(grid, 1))
    Wf   = Oblique.filterFaces!(tf, grid, Oblique.Workspace(20 * max(grid.nCells, grid.nFaces)), Oblique.SerialExec())
    map(cellsAwayFromConditions(grid, 1)) do c
      _, w, cov = filterWeights(grid, c)
      delta = Oblique.filterWidth(Oblique.CubeRootVolume(), mesh, c)
      area, offset, spread = 0.0, zeros(D), 0.0
      for i = 1:Oblique.nCellFaces(mesh, c)
        n, g, s, a, r = Oblique.faceFilterSample(mesh, Wf, c, i)
        area += a
        s > 0 || continue
        @test r == Oblique.valueLocation(mesh, n) - Oblique.valueLocation(mesh, c)
        offset .+= s .* r
        spread  += s * dot(r, r)
      end
      a2 = Oblique.testRatioSquared(tf, area, Oblique.SmallVec(offset...), spread, delta, D)
      tf isa Oblique.FaceFilter{Nothing} && @test a2 ≈ 1 + 12 * tr(cov) / (D * delta^2) rtol = 1.0e-12
      sqrt(a2)
    end
  end
  @test maximum(abs.(ratios(Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])) .- 2)) < 1.0e-13
  @test maximum(abs.(ratios(Oblique.CartesianGrid([5, 5, 5], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])) .- sqrt(3))) < 1.0e-13
  r = ratios(Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5, refine = (x, l) -> x[1] < 0.5))
  @test any(x -> abs(x - 2) > 0.01, r) && maximum(abs.(r .- 2)) < 0.07 * 2
  r = ratios(Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5))
  @test maximum(abs.(r .- sqrt(3))) < 0.05 * sqrt(3)
  r = ratios(Oblique.readPolyMesh(foamFixture("polyhedra3D")))
  @test minimum(r) > 1.4 && maximum(r) < 1.9
  @test all(ratios(Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0]), Oblique.FaceFilter(ratio = 2.5)) .== 2.5)
  @test_throws ErrorException Oblique.FaceFilter(ratio = 0.9)
end

# On a linear velocity field the resolved stress is the filter's covariance of
# the samples' positions contracted with the velocity gradient, 'G Cov G^T',
# and with the strain uniform 'M = 2 Delta^2 (1 - alpha^2) |S| S^d', so the
# coefficient has a closed form. An axisymmetric contraction makes the resolved
# stress a Smagorinsky stress exactly, 'L^d = C M': a field of a stated
# coefficient, which a test filter of the ratio that coefficient gives returns
# exactly, under either average. A general gradient gives the least-squares
# ratio, on the box and, cell by cell, on a refined tree.
@asfunction @testset "The dynamic coefficient of a linear velocity field" begin
  deviator(A) = A - tr(A) / 3 * I
  function closedForm(G, cov, delta, a2)
    S = (G + G') / 2
    L = G * cov * G'
    M = 2 * delta^2 * (1 - a2) * sqrt(2 * sum(abs2, S)) * deviator(S)
    return sum(L .* M), sum(M .* M)
  end
  field(G) = x -> (300.0, G[1:length(x), 1:length(x)] * collect(x), 1.0e5)
  box() = (g = Oblique.CartesianGrid([8, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
           foreach(k -> Oblique.setBC!(g, k, Oblique.SlipWall()), keys(g.boundaryGroup)); g)

  # A coefficient stated, 'C0 = 0.17^2', and the ratio at which the contraction's
  # resolved stress is its Smagorinsky stress: 'alpha^2 = 1 + 1 / (12 sqrt(12) C0)'
  # on a box of cubes, whose filter's variance per direction is h^2 / 6.
  C0 = 0.17^2
  tf = Oblique.FaceFilter(ratio = sqrt(1 + 1 / (12 * sqrt(12) * C0)))
  G  = 40.0 * Diagonal([-2.0, 1.0, 1.0])
  for average in (Oblique.FilterAverage(), Oblique.NoAverage())
    grid  = box()
    integ = testRun(lesProblem(3; fluid = dynamicFluid(average = average, testFilter = tf)),
                    Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, field(G))
    away = cellsAwayFromConditions(grid, 2)
    C    = Oblique.dynamicCoefficient(integ)
    @test length(away) == 64 && maximum(abs.(C[away] .- C0)) < 1.0e-12
    E    = Oblique.eddyViscosity(integ)
    @test maximum(abs.(E[away] .- LES_RHO * C0 / 64 * sqrt(2 * 6 * 40.0^2))) < 1.0e-12 * maximum(E)
  end

  # A general gradient at the filter's own ratio, sqrt(3).
  G = [30.0 -80.0 12.0; 55.0 -12.0 -20.0; -7.0 25.0 -18.0]
  grid  = box()
  integ = testRun(lesProblem(3; fluid = dynamicFluid()), Oblique.MUSCLHancock(), grid)
  setFlowField!(integ, field(G))
  lm, mm = closedForm(G, Matrix(I, 3, 3) / 8^2 / 6, 1 / 8, 3.0)
  away   = cellsAwayFromConditions(grid, 2)
  C      = Oblique.dynamicCoefficient(integ)
  @test abs(lm / mm) > 1.0e-3 && maximum(abs.(C[away] .- lm / mm)) < 1.0e-12

  # On a refined tree each cell has its own weights, variance and width.
  G2 = [30.0 -80.0; 55.0 -12.0]
  for average in (Oblique.NoAverage(), Oblique.FilterAverage())
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5)
    foreach(k -> Oblique.setBC!(grid, k, Oblique.SlipWall()), keys(grid.boundaryGroup))
    integ = testRun(lesProblem(2; fluid = dynamicFluid(average = average)), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, field([G2 zeros(2); zeros(1, 3)]))
    mesh  = Oblique.gridView(grid)
    G3    = [G2 zeros(2); zeros(1, 3)]
    contractions = Dict(map(cellsAwayFromConditions(grid, 1)) do c
      _, _, cov = filterWeights(grid, c)
      delta = Oblique.filterWidth(Oblique.CubeRootVolume(), mesh, c)
      c => closedForm(G3, [cov zeros(2); zeros(1, 3)], delta, 1 + 12 * tr(cov) / (2 * delta^2))
    end)
    C = Oblique.dynamicCoefficient(integ)
    if average isa Oblique.NoAverage
      cells = collect(keys(contractions))
      want  = [contractions[c][1] / contractions[c][2] for c in cells]
    else
      cells = cellsAwayFromConditions(grid, 2)
      want  = map(cells) do c
        nbrs, w, _ = filterWeights(grid, c)
        f(k) = contractions[c][k] + sum(w[i] * (contractions[nbrs[i]][k] - contractions[c][k]) for i in eachindex(w))
        f(1) / f(2)
      end
    end
    @test length(cells) > 10 && length(unique(round.(want; sigdigits = 8))) > 1
    @test maximum(abs.(C[cells] .- want)) < 1.0e-10 * maximum(abs, want)
  end
end

# What the coefficient leaves alone. A laminar parallel flow, a shear layer whose
# temperature varies across it, has none, exactly, on the box in 2D and 3D: the
# test filter resolves a stress along the flow alone, which the strain, across
# it alone, does not meet. A uniform stream and a solid-body rotation have no
# strain and so no coefficient. Where the coefficient is negative the eddy
# viscosity is zero; elsewhere it is 'rho C Delta^2 |S|'. A pointwise model has
# no coefficient to report.
@asfunction @testset "What the dynamic coefficient leaves alone" begin
  layer(D) = x -> (300.0 + 50.0 * tanh((x[2] - 0.5) / 0.1),
                   [80.0 * tanh((x[2] - 0.5) / 0.1); zeros(D - 1)], 1.0e5)
  for (D, grid) in ((2, Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false))),
                    (3, Oblique.CartesianGrid([8, 12, 6], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0];
                                          periodic = (true, false, false)))),
      average in (Oblique.FilterAverage(), Oblique.NoAverage())
    for k in keys(grid.boundaryGroup)
      grid.boundaryGroup[k].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(grid, k, Oblique.SlipWall())
    end
    integ = testRun(lesProblem(D; fluid = dynamicFluid(average = average)), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, layer(D))
    @test all(iszero, Oblique.dynamicCoefficient(integ))
    @test all(iszero, Oblique.eddyViscosity(integ))
  end

  for grid in (Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0]), skewedSquare(8),
               Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = (x, l) -> x[1] < 0.5))
    integ = testRun(lesProblem(2; fluid = dynamicFluid()), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, x -> (300.0, [40.0, -15.0], 1.0e5))
    _, F_f = viscousRate(integ)
    @test all(iszero, F_f)
    @test all(iszero, Oblique.dynamicCoefficient(integ)) && all(iszero, Oblique.eddyViscosity(integ))
    setFlowField!(integ, x -> (300.0, 200.0 .* [-(x[2] - 0.3), x[1] - 0.4], 1.0e5))
    @test maximum(Oblique.eddyViscosity(integ)) < 1.0e-10 * LES_RHO * 0.17^2 / 64 * 200.0
  end

  grid  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  integ = testRun(lesProblem(2; fluid = dynamicFluid()), Oblique.MUSCLHancock(), grid)
  for k in keys(grid.boundaryGroup); Oblique.setBC!(grid, k, Oblique.NoSlipWall()); end
  A = [30.0 -80.0; 55.0 -12.0]
  setFlowField!(integ, x -> (300.0 + 30.0 * sin(5.0 * x[1]), [70.0 * sin(6.0 * x[2]), -45.0 * cos(5.0 * x[1])] .+ A * collect(x), 1.0e5))
  C, E = Oblique.dynamicCoefficient(integ), Oblique.eddyViscosity(integ)
  own  = Oblique.ownedCells(grid)
  @test any(<(0), C[own]) && any(>(0), C[own])
  @test all(E[c] == 0 for c in own if C[c] <= 0) && all(E[c] > 0 for c in own if C[c] > 0)
  @test occursin("no dynamic coefficient",
                 refusalOf(() -> Oblique.dynamicCoefficient(testRun(lesProblem(2), Oblique.MUSCLHancock(), grid))))
end

# The dynamic model in a run: a restart's signature names it, its filters and
# its average; the halo is the pointwise models', the coefficient's neighbours'
# contractions and a halo cell's eddy viscosity coming from their owners; a
# closed periodic box keeps mass, momentum and total energy to round-off; the
# step's limit counts the eddy viscosity; an explicit scheme keeps the
# coefficient of the step's start, which its stages read, and follows a
# regrid; and a stage given no cache computes the coefficient of its own state.
@asfunction @testset "The dynamic Smagorinsky model in a run" begin
  grid = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  @test Oblique.haloDepth(lesProblem(2; fluid = dynamicFluid()), Oblique.SSPRK3()) ==
        Oblique.haloDepth(lesProblem(2), Oblique.SSPRK3())
  integ = testRun(lesProblem(2; fluid = dynamicFluid(mu = 1.0e-4), reconstruction = Oblique.VanLeer()),
                  Oblique.SSPRK3(), grid)
  @test occursin("ConstantViscosity{Float64},DynamicSmagorinsky{Float64,CubeRootVolume,FaceFilter{Nothing},FilterAverage}}",
                 Oblique.equationSignature(integ))
  vortex(x) = (300.0 + 15.0 * sin(2pi * x[1]) * sin(2pi * x[2]),
               60.0 .* [sin(2pi * x[1]) * cos(4pi * x[2]) + 0.3 * sin(6pi * x[2]), -cos(2pi * x[1]) * sin(2pi * x[2])] .+ [20.0, 0.0],
               1.0e5)
  setFlowField!(integ, vortex)
  Oblique.sync!(integ)
  @test maximum(Oblique.eddyViscosity(integ)) > 1.0e-4
  totals() = [sum(integ.U[c, k] * Oblique.cellVolume(grid, c) for c in Oblique.ownedCells(grid)) for k = 1:size(integ.U, 2)]
  L = Oblique.layout(integ.problem.physics)
  dtModel = Oblique.stableTimeStep(integ)
  before  = totals()
  for _ = 1:20; Oblique.step!(integ); end
  after = totals()
  @test abs(after[L.irho] - before[L.irho]) < 1.0e-13 * before[L.irho]
  @test abs(after[L.irhoEt] - before[L.irhoEt]) < 1.0e-13 * before[L.irhoEt]
  @test maximum(abs, after[L.irhou] .- before[L.irhou]) < 1.0e-12 * LES_RHO * 60.0

  plain = testRun(lesProblem(2; fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0e-4), Pr = 0.7),
                             reconstruction = Oblique.VanLeer()), Oblique.SSPRK3(), grid)
  setFlowField!(plain, vortex)
  Oblique.sync!(plain)
  setFlowField!(integ, vortex)
  Oblique.sync!(integ)
  @test Oblique.stableTimeStep(integ) < Oblique.stableTimeStep(plain)

  # The cache holds the step's start's coefficient, the procedure's own.
  @test integ.data.cache isa Oblique.StepCoefficient && Oblique.solverIterations(integ) == 0
  own = Oblique.ownedCells(grid)
  @test integ.data.cache.coefficient[own] == Oblique.dynamicCoefficient(integ)[own]
  @test plain.data.cache isa Oblique.NoCache
  rate(cache) = (F = zeros(size(integ.U)); S = Oblique.sourceArray(integ.problem.physics, integ.data.ws, grid.nCells);
                 Oblique.rhs!(F, S, integ.U, integ.V, integ.t, 1.0e-6, integ.problem, grid, integ.data.ws,
                          Oblique.SerialExec(); fresh = true, cache = cache); F)
  @test rate(integ.data.cache) == rate(Oblique.NoCache())

  # Through a regrid the coefficient follows the mesh.
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, periodic = (true, true))
  ad   = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x, l) -> x[1] < 0.5), minLevel = 3,
                        maxLevel = 4, refineAbove = 0.5, coarsenBelow = 0.1, interval = 2)
  run  = testRun(lesProblem(2; fluid = dynamicFluid(mu = 1.0e-4)), Oblique.SSPRK3(), tree;
                 callbacks = (Oblique.Regrid(ad),))
  setFlowField!(run, vortex)
  Oblique.sync!(run)
  n0 = tree.nCells
  for _ = 1:4; Oblique.step!(run); end
  @test tree.nCells != n0 && length(run.data.cache.coefficient) == tree.nCells
  @test all(isfinite, run.U)
end

# The coefficient reads its neighbours' contractions and a face its two cells'
# eddy viscosity, each a halo cell's from its owner, so N ranks reproduce the
# serial run bit for bit at the pointwise models' halo: on the box under
# MUSCL-Hancock and SSPRK3 at 2 and 4 ranks, a refined tree and a skewed
# unstructured grid, under both averages; and on the finite-difference space at
# order 6.
@asfunction @testset "A decomposed run with the dynamic model reproduces serial" begin
  field(x) = (300.0 + 30.0 * sin(5.0 * x[1] + 2.0 * x[2]),
              [70.0 * sin(6.0 * x[2]) + 20.0, -45.0 * cos(5.0 * x[1])], 1.0e5)
  walls!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Union{Oblique.Zerograd, Oblique.Periodic} ||
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [30.0, 0.0]) :
                       k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
  end
  tEnd = 3.0e-4
  function compare(problem, scheme, whole, pieces)
    g = whole()
    walls!(g)
    one = setFlowField!(testRun(problem, scheme, g; wsCells = 200), field)
    Oblique.sync!(one)
    tS  = Oblique.solve!(one, tEnd)
    @test maximum(Oblique.eddyViscosity(one)) > 0
    ref = Dict(Oblique.domainCellId(g, c) => one.U[c, :] for c = 1 : g.nCells if Oblique.isOwned(g, c))
    grids, world = pieces()
    foreach(walls!, grids)
    integs = [setFlowField!(testRun(problem, scheme, p; wsCells = 200), field) for p in grids]
    times  = zeros(length(grids))
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      times[r] = Oblique.solve!(integs[r], tEnd)
    end
    @test all(t -> t == tS, times)
    @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(p, c)]
              for (r, p) in enumerate(grids) for c = 1 : p.nCells if Oblique.isOwned(p, c))
  end

  for average in (Oblique.FilterAverage(), Oblique.NoAverage())
    problem = lesProblem(2; fluid = dynamicFluid(mu = 2.0e-2, average = average))
    for scheme in (Oblique.MUSCLHancock(), Oblique.SSPRK3()), (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
      depth = Oblique.haloDepth(problem, scheme)
      compare(problem, scheme, () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]),
              () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [1.0, 1.0];
                                                                 nRanks = nR, procs = procs, haloDepth = depth)))
    end
    tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                            refine = (x, l) -> x[1] < 0.5)
    compare(problem, Oblique.MUSCLHancock(), tree,
            () -> (g = tree(); Oblique.loopbackOctreeGrids(g, Oblique.mortonPartition(g, 3); haloDepth = 2)))
    compare(problem, Oblique.MUSCLHancock(), () -> skewedSquare(12),
            () -> (g = skewedSquare(12); Oblique.loopbackUnstructGrids(g, Oblique.bisectionPartition(g, 3);
                                                                   haloDepth = 2)))
  end

  fd     = Oblique.Problem(lesProblem(2; fluid = dynamicFluid(mu = 2.0e-2)).physics,
                       Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  scheme = Oblique.SSPRK3()
  depth  = Oblique.haloDepth(fd, scheme)
  compare(fd, scheme, () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]),
          () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [1.0, 1.0];
                                                             nRanks = 4, procs = (2, 2), haloDepth = depth)))
end

# The dynamic model's loops could run on a device: under 'CheckedExec' every
# body is admissible, allocates nothing and widens nothing in 'Float32', on the
# box in 3D, a skewed unstructured grid, a cut tree and the finite-difference
# space; and under 'MirrorExec' nothing a body reads is the host's.
@asfunction @testset "The dynamic model's loop bodies could run on a device" begin
  cutTree() = begin
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1); names = Dict(Int8(1) => :body))
    g
  end
  function run(gridOf, space, exec; T = Float64, arena = n -> Oblique.Workspace(n; T = T),
               average = Oblique.FilterAverage())
    g = gridOf()
    D = length(Oblique.cellCentroid(g, 1))
    physics = Oblique.NavierStokes(dim = D, thermo = TEST_GAS, transport = dynamicFluid(mu = 2.0e-2, average = average))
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
      Oblique.setConservedFromPrimitive!(physics, U0, c, 1.2, u, 300.0, Float64[])
    end
    copyto!(integ.U, U0)
    Oblique.sync!(integ)
    for _ = 1 : 3; Oblique.step!(integ); end
    return integ
  end
  fvSpace = lesProblem(2).space
  box3()  = Oblique.CartesianGrid([8, 6, 6], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
  for (gridOf, space, average) in
      ((box3, fvSpace, Oblique.FilterAverage()),
       (() -> skewedSquare(10), fvSpace, Oblique.NoAverage()),
       (cutTree, fvSpace, Oblique.FilterAverage()),
       (() -> Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]),
        Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()), Oblique.FilterAverage()))
    checked = Oblique.CheckedExec()
    integ   = run(gridOf, space, checked; T = Float32, average = average)
    rep     = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end

  box = () -> Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  serial = run(box, fvSpace, Oblique.SerialExec())
  ex     = Oblique.MirrorExec()
  mirror = run(box, fvSpace, ex; arena = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end
