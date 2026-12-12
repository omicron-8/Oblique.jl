# The solver on meshes OpenFOAM made: Euler and diffusion on hexahedra, prisms
# and polyhedra in 3D and across cyclic patches, against the box, against
# conservation, and against an exact solution.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# A 3D Euler run on an imported grid, its conditions attached first.
importedEuler(grid; scheme = Oblique.MUSCLHancock(), flux = Oblique.RoeFlux(),
              reconstruction = Oblique.BarthJespersen(), cfl = 0.3) =
  testRun(eulerProblem(3; flux = flux, reconstruction = reconstruction), scheme, grid; cfl = cfl)

# Gas at rest with a smooth bump of pressure and density at 'centre'.
function importedBump!(integ, centre)
  physics = integ.problem.physics
  R = Oblique.gasConstant(physics.thermo)
  for c = 1:integ.grid.nCells
    x = Oblique.cellCentroid(integ.grid, c)
    b = exp(-sum((x[d] - centre[d])^2 for d = 1:3) / 0.05)
    rho, p = 1.2 * (1 + 0.5b), 1.0e5 * (1 + b)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0, 0.0], p / (rho * R), Float64[])
  end
  Oblique.sync!(integ)
end

totals(integ) = [sum(integ.U[c, k] * Oblique.cellVolume(integ.grid, c) for c in Oblique.ownedCells(integ.grid))
                 for k = 1:size(integ.U, 2)]

@asfunction @testset "imported meshes: the 3D step size" begin
  # Six times the volume over the faces' total area: a cube's side on a cube,
  # and on any rectangular cell the size the first-order bound of three
  # dimensions takes, 3 / (1/a + 1/b + 1/c).
  g = Oblique.readPolyMesh(foamFixture("uniformBox3D"))
  dx = zeros(g.nCells)
  Oblique.deltaX!(g, dx)
  @test maximum(abs.(dx[1:g.nInteriorCells] .- 0.25)) <= 1.0e-15
  @test all(isinf, dx[g.nInteriorCells+1:end])
  g = Oblique.readPolyMesh(foamFixture("box3D"))
  dx = zeros(g.nCells)
  Oblique.deltaX!(g, dx)
  sizes(c) = [maximum(v[d] for v in vs) - minimum(v[d] for v in vs)
              for vs in ([Oblique.cellVertex(g, c, i) for i = 1:Oblique.nCellVerts(g, c)],) for d = 1:3]
  @test all(c -> isapprox(dx[c], 3 / sum(1 ./ sizes(c)); rtol = 1.0e-13), 1:g.nInteriorCells)
end

@asfunction @testset "imported meshes: a uniform stream stays uniform" begin
  # Each cell's faces close to round-off, so a uniform stream through zero-
  # gradient sides keeps its state to round-off on every cell shape.
  for name in ("box3D", "prisms3D", "polyhedra3D")
    g = Oblique.readPolyMesh(foamFixture(name))
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, Oblique.Zerograd())
    end
    integ   = importedEuler(g)
    physics = integ.problem.physics
    for c = 1:g.nCells
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [60.0, -25.0, 15.0], 290.0, Float64[])
    end
    Oblique.sync!(integ)
    U0 = copy(integ.U)
    for _ = 1:20
      Oblique.step!(integ, Inf)
    end
    own = Oblique.ownedCells(g)
    @test maximum(abs(integ.U[c, k] - U0[c, k]) / maximum(abs.(U0[:, k]))
                  for c in own, k = 1:size(U0, 2)) <= 1.0e-12
  end
end

@asfunction @testset "imported meshes: a blockMesh box is the box" begin
  # First order, so neither a stencil nor a limiter enters: the same cells, the
  # same fluxes and the same step, which the 3D step size makes a cube's side.
  run(grid) = begin
    for s in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, s, Oblique.SlipWall())
    end
    integ = importedEuler(grid; scheme = Oblique.EulerExplicit())
    importedBump!(integ, (0.6, 0.55, 0.45))
    for _ = 1:15
      Oblique.step!(integ, Inf)
    end
    Oblique.sync!(integ)
    integ
  end
  box = run(Oblique.CartesianGrid([6, 5, 4], [0.0, 0.0, 0.0], [1.5, 1.25, 1.0]))
  foam = run(Oblique.readPolyMesh(foamFixture("uniformBox3D")))
  @test isapprox(foam.t, box.t; rtol = 1.0e-14)
  key(g, c) = Tuple(round.(Int, 1000 .* Oblique.cellCentroid(g, c)))
  boxCell = Dict(key(box.grid, c) => c for c in Oblique.ownedCells(box.grid))
  worst = 0.0
  for c in Oblique.ownedCells(foam.grid), k = 1:size(box.U, 2)
    b = boxCell[key(foam.grid, c)]
    worst = max(worst, abs(foam.U[c, k] - box.U[b, k]) / maximum(abs.(box.U[:, k])))
  end
  @test worst <= 1.0e-12
end

@asfunction @testset "imported meshes: conservation on polyhedra" begin
  # A closed box of polyhedra conserves mass and energy to round-off whatever
  # the marching scheme, the flux and the multidimensional limiter.
  g = Oblique.readPolyMesh(foamFixture("polyhedra3D"))
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  runs = [(Oblique.EulerExplicit(), Oblique.RoeFlux(), Oblique.BarthJespersen()),
          (Oblique.MUSCLMidpoint(), Oblique.RoeFlux(), Oblique.BarthJespersen()),
          (Oblique.MUSCLHancock(), Oblique.RoeFlux(), Oblique.Venkatakrishnan(0.3)),
          (Oblique.MUSCLHancock(), Oblique.AUSMFlux(), Oblique.BarthJespersen()),
          (Oblique.MUSCLHancock(), Oblique.AUSMPlusFlux(), Oblique.BarthJespersen()),
          (Oblique.MUSCLHancock(), Oblique.SLAU2Flux(), Oblique.BarthJespersen()),
          (Oblique.MUSCLHancock(), Oblique.LaxFlux(), Oblique.BarthJespersen())]
  for (scheme, flux, reconstruction) in runs
    integ = importedEuler(g; scheme = scheme, flux = flux, reconstruction = reconstruction)
    importedBump!(integ, (0.3, 0.35, 0.3))
    before = totals(integ)
    for _ = 1:8
      Oblique.step!(integ, Inf)
    end
    after = totals(integ)
    L = Oblique.layout(integ.problem.physics)
    @test abs(after[L.irho] - before[L.irho]) <= 1.0e-13 * before[L.irho]
    @test abs(after[L.irhoEt] - before[L.irhoEt]) <= 1.0e-13 * before[L.irhoEt]
    @test all(isfinite, integ.U)
  end
end

@asfunction @testset "imported meshes: a cyclic square is the periodic box" begin
  # The unit square OpenFOAM made periodic both ways, against the doubly
  # periodic box of the same cells, each step landing on the same time: Euler at
  # first order, and implicit diffusion, whose periodic ghost rows the matrix
  # holds. The box's second order would read its corner ghosts, which no
  # condition fills.
  key(g, c) = Tuple(round.(Int, 48 .* Oblique.cellCentroid(g, c)))     # (6i - 3, 8j - 4)
  function worstDifference(foam, box)
    boxCell = Dict(key(box.grid, c) => c for c in Oblique.ownedCells(box.grid))
    return maximum(abs(foam.U[c, k] - box.U[boxCell[key(foam.grid, c)], k]) / maximum(abs.(box.U[:, k]))
                   for c in Oblique.ownedCells(foam.grid), k = 1:size(box.U, 2))
  end
  euler(grid) = begin
    integ   = testRun(eulerProblem(2; flux = Oblique.RoeFlux()), Oblique.EulerExplicit(), grid;
                      endPolicy = Oblique.LandOnEnd())
    physics = integ.problem.physics
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      rho = 1.2 * (1 + 0.2 * sin(2pi * x[1]) * cos(2pi * x[2]))
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [30.0, -10.0],
                                     1.0e5 / (287.0 * 1.2), Float64[])
    end
    Oblique.sync!(integ)
    for n = 1:12
      Oblique.step!(integ, n * 4.0e-5)
    end
    Oblique.sync!(integ)
    integ
  end
  diffusion(grid) = begin
    model = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
    integ = testRun(Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV()),
                    Oblique.ImplicitEuler(Oblique.DirectLU()), grid; fo = 50.0, endPolicy = Oblique.LandOnEnd())
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      integ.U[c, 1] = 300.0 + 20.0 * sin(2pi * x[1]) * cos(2pi * x[2])
    end
    Oblique.sync!(integ)
    for n = 1:6
      Oblique.step!(integ, n * 2.0e-3)
    end
    Oblique.sync!(integ)
    integ
  end
  box() = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  for run in (euler, diffusion)
    foam = run(Oblique.readPolyMesh(foamFixture("cyclic2D")))
    ref  = run(box())
    @test foam.t == ref.t
    @test worstDifference(foam, ref) <= 1.0e-13
  end
end

@asfunction @testset "imported meshes: conservation on periodic polyhedra" begin
  # Every side cyclic, nothing leaves the mesh: mass, each momentum and energy
  # are kept to round-off, and a uniform stream stays uniform.
  g = Oblique.readPolyMesh(foamFixture("cyclicCube4"))
  for (scheme, flux, reconstruction) in ((Oblique.MUSCLHancock(), Oblique.RoeFlux(), Oblique.BarthJespersen()),
                                  (Oblique.MUSCLMidpoint(), Oblique.SLAU2Flux(), Oblique.Venkatakrishnan(0.3)))
    integ   = importedEuler(g; scheme = scheme, flux = flux, reconstruction = reconstruction)
    physics = integ.problem.physics
    R = Oblique.gasConstant(physics.thermo)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      b = exp(-sum((x[d] - 0.5)^2 for d = 1:3) / 0.05)
      rho, p = 1.2 * (1 + 0.5b), 1.0e5 * (1 + b)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [40.0, -25.0, 15.0], p / (rho * R),
                                     Float64[])
    end
    Oblique.sync!(integ)
    before = totals(integ)
    for _ = 1:10
      Oblique.step!(integ, Inf)
    end
    after = totals(integ)
    @test all(abs(after[k] - before[k]) <= 1.0e-13 * abs(before[k]) for k = 1:length(before))
    @test all(isfinite, integ.U)

    for c = 1:g.nCells
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [60.0, -25.0, 15.0], 290.0, Float64[])
    end
    Oblique.sync!(integ)
    U0 = copy(integ.U)
    for _ = 1:10
      Oblique.step!(integ, Inf)
    end
    own = Oblique.ownedCells(g)
    @test maximum(abs(integ.U[c, k] - U0[c, k]) / maximum(abs.(U0[:, k]))
                  for c in own, k = 1:size(U0, 2)) <= 1.0e-12
  end
end

@asfunction @testset "imported meshes: diffusion second order on skewed polyhedra" begin
  # A decaying cosine mode in the unit cube, zero gradient on its walls, on three
  # refinements of polyhedra skewed throughout: the corrected face gradient
  # converges at second order and the two-point one does not converge.
  exact(x, t) = exp(-3pi^2 * t) * cos(pi * x[1]) * cos(pi * x[2]) * cos(pi * x[3])
  function l1Error(name, faceGradient; tEnd = 0.01)
    g = Oblique.readPolyMesh(foamFixture(name))
    Oblique.setBC!(g, :walls, Oblique.Zerograd())
    model = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
    integ = testRun(Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(faceGradient = faceGradient)),
                    Oblique.EulerExplicit(), g; fo = 0.4, endPolicy = Oblique.LandOnEnd(), wsCells = 100)
    for c = 1:g.nCells
      integ.U[c, 1] = exact(Oblique.cellCentroid(g, c), 0.0)
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, tEnd)
    return sum(abs(integ.U[c, 1] - exact(Oblique.cellCentroid(g, c), tEnd)) * Oblique.cellVolume(g, c)
               for c in Oblique.ownedCells(g)) / exp(-3pi^2 * tEnd)
  end
  meshes = ("dualCube4", "dualCube8", "dualCube16")
  corrected   = [l1Error(m, Oblique.Corrected()) for m in meshes]
  uncorrected = [l1Error(m, Oblique.Uncorrected()) for m in meshes]
  @test log2(corrected[2] / corrected[3]) >= 1.9
  @test log2(uncorrected[2] / uncorrected[3]) <= 0.5
  @test uncorrected[3] >= 5 * corrected[3]
end

# Each owned cell's state by its given number.
stateById(integ) = Dict(Oblique.domainCellId(integ.grid, c) => integ.U[c, :]
                        for c in Oblique.ownedCells(integ.grid))

@asfunction @testset "imported meshes: a renumbered mesh runs as given, bit for bit" begin
  # A renumbered cell keeps its geometry and the order of its faces and
  # stencils, so an explicit step adds the same terms in the same order and
  # equals the given order's bit for bit, cell by cell by 'domainCellId', in a
  # closed box of polyhedra and across cyclic patches; so does an implicit step
  # by Jacobi's fixed sweeps. A Krylov solve's dot products sum the cells in
  # their order, and agrees to round-off.
  function explicitRun(name, order, u)
    g = Oblique.readPolyMesh(foamFixture(name); cellOrder = order)
    for s in keys(g.boundaryGroup)
      g.boundaryGroup[s].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(g, s, Oblique.SlipWall())
    end
    integ   = importedEuler(g)
    physics = integ.problem.physics
    R = Oblique.gasConstant(physics.thermo)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      b = exp(-sum((x[d] - 0.4)^2 for d = 1:3) / 0.05)
      rho, p = 1.2 * (1 + 0.5b), 1.0e5 * (1 + b)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, u, p / (rho * R), Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:6
      Oblique.step!(integ, Inf)
    end
    return stateById(integ), integ.t
  end
  for (name, u) in (("polyhedra3D", [0.0, 0.0, 0.0]), ("cyclicCube4", [40.0, -25.0, 15.0]))
    given, tGiven = explicitRun(name, Oblique.GivenOrder(), u)
    for order in (Oblique.MortonOrder(), Oblique.ReverseCuthillMcKee())
      states, t = explicitRun(name, order, u)
      @test t === tGiven
      @test states == given
    end
  end

  function heat(order, solver)
    g = Oblique.readPolyMesh(foamFixture("dualCube8"); cellOrder = order)
    Oblique.setBC!(g, :walls, Oblique.FixedValue(1.0))
    integ = testRun(Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 2.0, rhoCapacity = 1.0)),
                                    Oblique.DiffusionFV(faceGradient = Oblique.Corrected())),
                    Oblique.ImplicitEuler(solver), g; fo = 4.0)
    for c = 1:g.nCells
      integ.U[c, 1] = exp(-sum((Oblique.cellCentroid(g, c)[d] - 0.4)^2 for d = 1:3) / 0.03)
    end
    Oblique.sync!(integ)
    for _ = 1:5
      Oblique.step!(integ, Inf)
    end
    return stateById(integ)
  end
  jacobi = heat(Oblique.GivenOrder(), Oblique.Jacobi(nSweeps = 40))
  @test heat(Oblique.MortonOrder(), Oblique.Jacobi(nSweeps = 40)) == jacobi
  krylov  = heat(Oblique.GivenOrder(), Oblique.BiCGStab())
  krylovM = heat(Oblique.MortonOrder(), Oblique.BiCGStab())
  @test maximum(abs(krylovM[k][1] - krylov[k][1]) for k in keys(krylov)) <=
        1.0e-12 * maximum(abs(v[1]) for v in values(krylov))
end
