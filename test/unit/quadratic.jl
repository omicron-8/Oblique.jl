# The quadratic reconstructions on every mesh in 2D and 3D: CENO, the quadratic
# switched to a limited linear one where it is not smooth, and CWENOZ, the
# quadratic blended with the sectors' linear fits by nonlinear weights.

# A quadratic q with Hessian H, and its exact average over a cell, q at the
# centroid plus H:M/2 over the cell's second moments.
const CENO_H2 = (1.0, 1.2, -0.8)
cenoQ2(x) = 0.3 + 0.7x[1] - 0.4x[2] + 0.5x[1]^2 - 0.8x[1] * x[2] + 0.6x[2]^2
const CENO_H3 = (1.0, 1.2, -0.7, -0.8, 0.3, 0.5)
cenoQ3(x) = 0.3 + 0.7x[1] - 0.4x[2] + 0.2x[3] + 0.5x[1]^2 + 0.6x[2]^2 - 0.35x[3]^2 -
            0.8x[1] * x[2] + 0.3x[1] * x[3] + 0.5x[2] * x[3]
function cenoAverage(grid::Oblique.Grid{D}, c) where {D}
  x, m = Oblique.valueLocation(grid, c), Oblique.cellSecondMoment(grid, c)
  H = D == 2 ? CENO_H2 : CENO_H3
  hm = sum(H[k] * m[k] * (k <= D ? 1 : 2) for k = 1:length(H))
  return (D == 2 ? cenoQ2(x) : cenoQ3(x)) + hm / 2
end
# A linear field, whose average is its value at the centroid.
cenoLinear(x) = 0.3 + 0.7x[1] - 0.4x[2] + (length(x) == 3 ? 0.2x[3] : 0.0)

cenoSpace(reconstruction; flux = Oblique.HLLCFlux(), faceQuadrature = Oblique.FaceCentroid()) =
  Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, faceQuadrature = faceQuadrature,
                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))

# The face states of a stage under 'reconstruction', for Burgers' equation
# holding the average of the quadratic, or of the linear field.
function cenoFaceStates(grid::Oblique.Grid{D}, reconstruction; linear = false) where {D}
  for s in keys(grid.boundaryGroup)
    grid.boundaryGroup[s].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(grid, s, Oblique.Zerograd())
  end
  problem = Oblique.Problem(Oblique.Burgers(direction = D == 2 ? [1.0, 0.5] : [1.0, 0.5, 0.3]),
                        cenoSpace(reconstruction; flux = Oblique.GodunovFlux()))
  integ = testRun(problem, Oblique.SSPRK3(), grid; cfl = 0.4)
  for c = 1:grid.nCells
    integ.U[c, 1] = !Oblique.hasRealState(grid, c) ? 0.0 :
                    linear ? cenoLinear(Oblique.valueLocation(grid, c)) : cenoAverage(grid, c)
  end
  Oblique.sync!(integ)
  nf = Oblique.nComputedFaces(grid)
  UL, UR = zeros(nf, 1), zeros(nf, 1)
  Oblique.reconstructStage!(problem.space.reconstruction, UL, UR, grid, nothing, integ.U, integ.V, 0.0,
                        false, problem, integ.data.ws, integ.exec)
  return UL, UR
end

# The worst face state of a cell that takes the fit, an owned one beside no
# condition, against the quadratic, or the linear field, at the face.
function cenoWorstFace(grid::Oblique.Grid{D}, UL, UR; linear = false) where {D}
  worst, n = 0.0, 0
  for f = 1:Oblique.nComputedFaces(grid)
    xf = Oblique.faceCentroid(grid, f)
    exact = linear ? cenoLinear(xf) : D == 2 ? cenoQ2(xf) : cenoQ3(xf)
    for (c, u) in ((Oblique.LCell(grid, f), UL[f, 1]), (Oblique.RCell(grid, f), UR[f, 1]))
      (Oblique.isOwned(grid, c) && !Oblique.cellHasBoundary(grid, c)) || continue
      worst = max(worst, abs(u - exact))
      n += 1
    end
  end
  return worst, n
end

# A blast in a box of slip walls under 'reconstruction', its state after
# 'steps' steps.
function cenoBlast(grid, reconstruction; steps = 20, exec = Oblique.SerialExec(), T = Float64,
                   faceQuadrature = Oblique.FaceCentroid())
  for s in keys(grid.boundaryGroup)
    grid.boundaryGroup[s].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  integ = Oblique.init(Oblique.Problem(physics, cenoSpace(reconstruction; faceQuadrature)), Oblique.SSPRK3(), grid;
                   ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces); T = T), exec = exec,
                   control = Oblique.StepControl(cfl = 0.4))
  for c = 1:grid.nCells
    r2 = sum(abs2, Oblique.cellCentroid(grid, c) .- [0.45, 0.5])
    p  = r2 < 0.08^2 ? 4.0e5 : 1.0e5 * (1 + 0.5 * exp(-r2 / 0.5))
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0 + 0.2 * exp(-r2 / 0.5), [0.0, 0.0],
                                   p / TEST_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:steps; Oblique.step!(integ, Inf); end
  return integ
end

cenoTree(level = 4) = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level, maxLevel = level + 1,
                                     refine = (x, l) -> sum(abs2, x .- 0.5) < 0.2^2)
function cenoSkewed(n = 16)
  vc = zeros(n + 1, n + 1, 2)
  for i = 0:n, j = 0:n
    vc[i + 1, j + 1, 1] = i / n + 0.15 / n * sin(6pi * j / n) * (0 < i < n)
    vc[i + 1, j + 1, 2] = j / n + 0.15 / n * sin(4pi * i / n) * (0 < j < n)
  end
  return Oblique.UnstructGrid(vc)
end

@asfunction @testset "CENO: a cell's second moments" begin
  # A box's and a tree's cells are rectangles, w^2/12 along each axis; the
  # unstructured grid's quadrilaterals of a square lattice are the same cells.
  box = Oblique.CartesianGrid([8, 4], [0.0, 0.0], [2.0, 1.0])
  c = findfirst(c -> Oblique.isOwned(box, c), 1:box.nCells)
  @test Oblique.cellSecondMoment(box, c) == Oblique.SmallVec(0.25^2 / 12, 0.25^2 / 12, 0.0)
  graded = Oblique.CartesianGrid([8, 4], [0.0, 0.0], [2.0, 1.0]; grading = (3.0, 1))
  for c in Oblique.ownedCells(graded)
    m, w = Oblique.cellSecondMoment(graded, c), Oblique.cellVertex(graded, c, 4) - Oblique.cellVertex(graded, c, 1)
    @test m[1] ≈ w[1]^2 / 12 rtol = 1e-14
    @test m[2] ≈ w[2]^2 / 12 rtol = 1e-14
    @test m[3] == 0
  end
  tree = cenoTree()
  @test all(Oblique.cellSecondMoment(tree, c) ==
            Oblique.SmallVec(Oblique.cellSize(tree, c)[1]^2 / 12, Oblique.cellSize(tree, c)[2]^2 / 12, 0.0)
            for c in Oblique.ownedCells(tree))
  vc = zeros(9, 5, 2)
  for i = 0:8, j = 0:4; vc[i + 1, j + 1, 1], vc[i + 1, j + 1, 2] = i / 4, j / 4; end
  quads = Oblique.UnstructGrid(vc)
  @test all(isapprox(Oblique.cellSecondMoment(quads, c), Oblique.SmallVec(0.25^2 / 12, 0.25^2 / 12, 0.0);
                     atol = 1e-17) for c in Oblique.ownedCells(quads))
end

@asfunction @testset "CENO: a quadratic reproduced exactly" begin
  # The averages of a quadratic over the cells, reconstructed at every face of
  # every cell that takes the fit: the quadratic's value there to round-off, on
  # the box, a graded box, a uniform and a refined tree, skewed
  # quadrilaterals, and in 3D on the box, a refined tree and OpenFOAM's
  # hexahedra, prisms and polyhedra. The limited linear reconstruction misses
  # it by the curvature.
  meshes = (("box", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])),
            ("graded box", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, 0.5))),
            ("uniform tree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)),
            ("refined tree", cenoTree), ("skewed quadrilaterals", cenoSkewed),
            ("box 3D", () -> Oblique.CartesianGrid([8, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
            ("refined tree 3D", () -> Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2, maxLevel = 4,
                                                     refine = (x, l) -> sum(abs2, x .- 0.5) < 0.12)),
            ("skewed3D", () -> Oblique.readPolyMesh(foamFixture("skewed3D"))),
            ("prisms3D", () -> Oblique.readPolyMesh(foamFixture("prisms3D"))),
            ("polyhedra3D", () -> Oblique.readPolyMesh(foamFixture("polyhedra3D"))))
  for (name, gridOf) in meshes
    @testset "$name" begin
      grid = gridOf()
      worst, n = cenoWorstFace(grid, cenoFaceStates(grid, Oblique.CENO())...)
      @test n > 50
      @test worst < 2.0e-15
      linear, _ = cenoWorstFace(grid, cenoFaceStates(gridOf(), Oblique.BarthJespersen())...)
      @test linear > 1.0e-4
    end
  end
end

@asfunction @testset "CENO: the fallback where nothing is smooth" begin
  # With a cutoff no fit reaches, every cell takes the fallback, and a blast
  # is the fallback's run bit for bit on the box, a refined tree and skewed
  # quadrilaterals. With a cutoff most fits reach it differs, and keeps the
  # mass: at the default, 4000, a fit needs some twenty cells across a feature,
  # and this blast's has a few.
  for gridOf in (() -> Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]), cenoTree, cenoSkewed)
    fallback = cenoBlast(gridOf(), Oblique.BarthJespersen())
    never    = cenoBlast(gridOf(), Oblique.CENO(cutoff = Inf))
    @test never.U == fallback.U
    ceno = cenoBlast(gridOf(), Oblique.CENO(cutoff = 10.0))
    g, L = ceno.grid, Oblique.layout(ceno.physics)
    own = Oblique.ownedCells(g)
    @test ceno.U[own, :] != fallback.U[own, :]
    mass(integ) = sum(integ.U[c, L.irho] * Oblique.cellVolume(g, c) for c in own)
    @test isapprox(mass(ceno), mass(fallback); rtol = 1e-13)
    @test all(ceno.V[c, L.iP] > 0 for c in own)
  end
end

@asfunction @testset "CENO: what it refuses, and its signature" begin
  line = Oblique.CartesianGrid([20], [0.0], [1.0])
  for s in keys(line.boundaryGroup); Oblique.setBC!(line, s, Oblique.Zerograd()); end
  euler1 = Oblique.Euler(dim = 1, thermo = TEST_GAS)
  @test occursin("only in 2D and 3D",
                 refusalOf(() -> testRun(Oblique.Problem(euler1, cenoSpace(Oblique.CENO())), Oblique.SSPRK3(), line)))
  box = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  for s in keys(box.boundaryGroup); Oblique.setBC!(box, s, Oblique.SlipWall()); end
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  @test occursin("keeps none from one stage to the next",
                 refusalOf(() -> testRun(Oblique.Problem(euler2, cenoSpace(Oblique.CENO())), Oblique.MUSCLHancock(), box)))
  @test_throws ErrorException Oblique.CENO(cutoff = 0)
  integ = testRun(Oblique.Problem(euler2, cenoSpace(Oblique.CENO())), Oblique.SSPRK3(), box)
  @test occursin("CENO", Oblique.equationSignature(integ))
  @test Oblique.haloDepth(Oblique.Problem(euler2, cenoSpace(Oblique.CENO())), Oblique.SSPRK3()) == 2
end

@asfunction @testset "CENO: on a cut mesh" begin
  # A cut cell and a cell whose stencil holds one take the fallback, a cut
  # cell its first order: a gas at rest around a cut cylinder stays at rest to
  # round-off.
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  L = Oblique.layout(physics)
  problem = Oblique.Problem(physics, cenoSpace(Oblique.CENO()))
  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5], 0.17); names = :body)
  for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
  integ = testRun(problem, Oblique.SSPRK3(), grid; cfl = 0.4)
  for c = 1:grid.nCells
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [0.0, 0.0], 1.0e5 / TEST_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:5; Oblique.step!(integ, Inf); end
  own = [c for c in Oblique.ownedCells(grid) if Oblique.cellVolume(grid, c) > 0]
  @test maximum(abs(integ.U[c, L.irho] - 1.0) for c in own) < 1.0e-13
end

@asfunction @testset "CENO: decomposed bit for bit" begin
  # The fit reads a stencil a face beyond each owned cell, so the halo is two;
  # the unstructured grid's halo cells take their moments from their owners.
  # Two and four ranks of the box, a refined tree and skewed quadrilaterals
  # equal the serial run on every owned cell, at a cutoff most fits reach.
  ceno = Oblique.CENO(cutoff = 10.0)
  serialOf(gridOf) = (integ = cenoBlast(gridOf(), ceno; steps = 10);
                      Dict(Oblique.globalCellId(integ.grid, c) => integ.U[c, :] for c in Oblique.ownedCells(integ.grid)))
  pieces = (
    (() -> Oblique.CartesianGrid([24, 20], [0.0, 0.0], [1.0, 1.0]),
     n -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([24, 20], [0.0, 0.0], [1.0, 1.0]; nRanks = n,
                                                       procs = n == 2 ? (2, 1) : (2, 2), haloDepth = 2))),
    (cenoTree, n -> Oblique.loopbackOctreeGrids(cenoTree(), Oblique.mortonPartition(cenoTree(), n); haloDepth = 2)),
    (cenoSkewed, n -> Oblique.loopbackUnstructGrids(cenoSkewed(), Oblique.bisectionPartition(cenoSkewed(), n);
                                                haloDepth = 2)))
  for (gridOf, cut) in pieces
    ref = serialOf(gridOf)
    for n in (2, 4)
      grids, world = cut(n)
      integs = Vector{Any}(undef, n)
      Oblique.lockstep(world) do r
        integs[r] = cenoBlast(grids[r], ceno; steps = 10)
      end
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)]
                for r = 1:n for c in Oblique.ownedCells(grids[r]))
    end
  end
end

@asfunction @testset "CENO: its loop bodies could run on a device" begin
  for (gridOf, T) in ((cenoTree, Float64), (cenoSkewed, Float32),
                      (() -> Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]), Float32))
    checked = Oblique.CheckedExec()
    integ = cenoBlast(gridOf(), Oblique.CENO(cutoff = 10.0); steps = 3, exec = checked, T = T)
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# The 2D meshes CWENOZ's reproduction runs on, each at two sizes.
const QUADRATIC_MESHES = (
  ("box", n -> Oblique.CartesianGrid([n, 3n ÷ 4], [0.0, 0.0], [1.0, 1.0])),
  ("graded box", n -> Oblique.CartesianGrid([n, 3n ÷ 4], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, 0.5))),
  ("uniform tree", n -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = round(Int, log2(n)))),
  ("refined tree", n -> cenoTree(round(Int, log2(n)))), ("skewed quadrilaterals", cenoSkewed))

@asfunction @testset "CWENOZ: a linear field exact, a quadratic at its order" begin
  # Every polynomial of the blend reproduces a linear field, so the blend does
  # whatever its weights, to round-off at every face of every cell that takes
  # it, on the box, a graded box, a uniform and a refined tree, skewed
  # quadrilaterals, and in 3D on the box, a refined tree and OpenFOAM's
  # hexahedra, prisms and polyhedra. A quadratic's averages the quadratic fit
  # reproduces and the sectors' linear fits do not; the weights leave the
  # linear ones by the global indicator over each sector's, second order in
  # the cell's length, so the error falls at fourth order, and at 16 cells is
  # a small share of the limited linear reconstruction's.
  for (name, gridOf) in QUADRATIC_MESHES
    @testset "$name" begin
      g = gridOf(16)
      worst, n = cenoWorstFace(g, cenoFaceStates(g, Oblique.CWENOZ(); linear = true)...; linear = true)
      @test n > 50
      @test worst < 2.0e-15
      coarse, _ = cenoWorstFace(gridOf(16), cenoFaceStates(gridOf(16), Oblique.CWENOZ())...)
      fine, _   = cenoWorstFace(gridOf(32), cenoFaceStates(gridOf(32), Oblique.CWENOZ())...)
      linear, _ = cenoWorstFace(gridOf(16), cenoFaceStates(gridOf(16), Oblique.BarthJespersen())...)
      @test coarse < linear / 20
      @test log2(coarse / fine) > 3.5
    end
  end
  for (name, gridOf) in (("box 3D", () -> Oblique.CartesianGrid([8, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
                         ("refined tree 3D", () -> Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2,
                                                                  maxLevel = 4,
                                                                  refine = (x, l) -> sum(abs2, x .- 0.5) < 0.12)),
                         ("skewed3D", () -> Oblique.readPolyMesh(foamFixture("skewed3D"))),
                         ("prisms3D", () -> Oblique.readPolyMesh(foamFixture("prisms3D"))),
                         ("polyhedra3D", () -> Oblique.readPolyMesh(foamFixture("polyhedra3D"))))
    @testset "$name" begin
      g = gridOf()
      worst, n = cenoWorstFace(g, cenoFaceStates(g, Oblique.CWENOZ(); linear = true)...; linear = true)
      @test n > 50
      @test worst < 2.0e-15
      quadratic, _ = cenoWorstFace(gridOf(), cenoFaceStates(gridOf(), Oblique.CWENOZ())...)
      linear, _    = cenoWorstFace(gridOf(), cenoFaceStates(gridOf(), Oblique.BarthJespersen())...)
      @test quadratic < linear / 5
    end
  end
end

@asfunction @testset "CWENOZ: a uniform state, conservation and the bounds" begin
  # A uniform state's every fit is zero, so on the box and a tree a gas at rest
  # stays exactly at rest, and on skewed quadrilaterals, whose faces' normals
  # sum to zero to round-off, at rest to round-off; a blast differs from the
  # fallback's, keeps its mass and stays positive, on the box, a refined tree
  # and skewed quadrilaterals.
  for gridOf in (() -> Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]), cenoTree, cenoSkewed)
    fallback = cenoBlast(gridOf(), Oblique.BarthJespersen())
    cweno    = cenoBlast(gridOf(), Oblique.CWENOZ())
    g, L = cweno.grid, Oblique.layout(cweno.physics)
    own = Oblique.ownedCells(g)
    @test cweno.U[own, :] != fallback.U[own, :]
    mass(integ) = sum(integ.U[c, L.irho] * Oblique.cellVolume(g, c) for c in own)
    @test isapprox(mass(cweno), mass(fallback); rtol = 1e-13)
    @test all(cweno.V[c, L.iP] > 0 for c in own)

    physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    function rest(reconstruction)
      g = gridOf()
      for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
      integ = testRun(Oblique.Problem(physics, cenoSpace(reconstruction)), Oblique.SSPRK3(), g)
      for c = 1:g.nCells
        Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [0.0, 0.0], 290.0, Float64[])
      end
      Oblique.sync!(integ)
      U0 = copy(integ.U)
      for _ = 1:3; Oblique.step!(integ, Inf); end
      return integ.U, U0, g
    end
    U, U0, g = rest(Oblique.CWENOZ())
    own = Oblique.ownedCells(g)
    if g isa Oblique.UnstructGrid
      @test maximum(abs, U[own, 2:3]) < 1e-12
    else
      @test U[own, :] == U0[own, :]
    end
  end
end

@asfunction @testset "CWENOZ: what it refuses, and its signature" begin
  line = Oblique.CartesianGrid([20], [0.0], [1.0])
  for s in keys(line.boundaryGroup); Oblique.setBC!(line, s, Oblique.Zerograd()); end
  euler1 = Oblique.Euler(dim = 1, thermo = TEST_GAS)
  @test occursin("only in 2D and 3D",
                 refusalOf(() -> testRun(Oblique.Problem(euler1, cenoSpace(Oblique.CWENOZ())), Oblique.SSPRK3(), line)))
  box = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  for s in keys(box.boundaryGroup); Oblique.setBC!(box, s, Oblique.SlipWall()); end
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  @test occursin("keeps none from one stage to the next",
                 refusalOf(() -> testRun(Oblique.Problem(euler2, cenoSpace(Oblique.CWENOZ())), Oblique.MUSCLHancock(), box)))
  @test_throws ErrorException Oblique.CWENOZ(centralWeight = 0)
  @test_throws ErrorException Oblique.CWENOZ(centralWeight = 1)
  @test_throws ErrorException Oblique.CWENOZ(power = 3)
  integ = testRun(Oblique.Problem(euler2, cenoSpace(Oblique.CWENOZ())), Oblique.SSPRK3(), box)
  @test occursin("CWENOZ", Oblique.equationSignature(integ))
  @test Oblique.haloDepth(Oblique.Problem(euler2, cenoSpace(Oblique.CWENOZ())), Oblique.SSPRK3()) == 2
end

@asfunction @testset "CWENOZ: on a cut mesh" begin
  # A cut cell and a cell whose stencil holds one take the fallback: a gas at
  # rest around a cut cylinder stays at rest to round-off.
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  L = Oblique.layout(physics)
  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5], 0.17); names = :body)
  for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
  integ = testRun(Oblique.Problem(physics, cenoSpace(Oblique.CWENOZ())), Oblique.SSPRK3(), grid; cfl = 0.4)
  for c = 1:grid.nCells
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [0.0, 0.0], 1.0e5 / TEST_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:5; Oblique.step!(integ, Inf); end
  own = [c for c in Oblique.ownedCells(grid) if Oblique.cellVolume(grid, c) > 0]
  @test maximum(abs(integ.U[c, L.irho] - 1.0) for c in own) < 1.0e-13
end

@asfunction @testset "CWENOZ: decomposed bit for bit" begin
  # The blend reads the fit's stencil a face beyond each owned cell, as CENO
  # does: two and four ranks of the box, a refined tree and skewed
  # quadrilaterals equal the serial run on every owned cell.
  cweno = Oblique.CWENOZ()
  serialOf(gridOf) = (integ = cenoBlast(gridOf(), cweno; steps = 10);
                      Dict(Oblique.globalCellId(integ.grid, c) => integ.U[c, :] for c in Oblique.ownedCells(integ.grid)))
  pieces = (
    (() -> Oblique.CartesianGrid([24, 20], [0.0, 0.0], [1.0, 1.0]),
     n -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([24, 20], [0.0, 0.0], [1.0, 1.0]; nRanks = n,
                                                       procs = n == 2 ? (2, 1) : (2, 2), haloDepth = 2))),
    (cenoTree, n -> Oblique.loopbackOctreeGrids(cenoTree(), Oblique.mortonPartition(cenoTree(), n); haloDepth = 2)),
    (cenoSkewed, n -> Oblique.loopbackUnstructGrids(cenoSkewed(), Oblique.bisectionPartition(cenoSkewed(), n);
                                                haloDepth = 2)))
  for (gridOf, cut) in pieces
    ref = serialOf(gridOf)
    for n in (2, 4)
      grids, world = cut(n)
      integs = Vector{Any}(undef, n)
      Oblique.lockstep(world) do r
        integs[r] = cenoBlast(grids[r], cweno; steps = 10)
      end
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)]
                for r = 1:n for c in Oblique.ownedCells(grids[r]))
    end
  end
end

@asfunction @testset "CWENOZ: its loop bodies could run on a device" begin
  for (gridOf, T) in ((cenoTree, Float64), (cenoSkewed, Float32),
                      (() -> Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]), Float32))
    checked = Oblique.CheckedExec()
    integ = cenoBlast(gridOf(), Oblique.CWENOZ(); steps = 3, exec = checked, T = T)
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# A face's second moments from its points, by triangles fanned about its first
# point, which 'faceSecondMoment' fans about the centroid: a polygon's, an
# edge's, and a box or leaf face's from its extent.
function faceMomentFromPoints(grid::Oblique.UnstructGrid{D}, f) where {D}
  mesh = grid.mesh
  pts  = [mesh.vertCoord[v, :] for v in Oblique.entries(mesh.faceVerts, f)]
  c    = collect(Oblique.faceCentroid(grid, f))
  D == 2 && return (q = pts[2] .- pts[1]; q * q' ./ 12)
  M, A = zeros(3, 3), 0.0
  n = collect(Oblique.faceNormal(grid, f))
  for k = 2:length(pts) - 1
    a, b, e = pts[1] .- c, pts[k] .- c, pts[k + 1] .- c
    u, w = b .- a, e .- a
    t = ((u[2] * w[3] - u[3] * w[2]) * n[1] + (u[3] * w[1] - u[1] * w[3]) * n[2] +
         (u[1] * w[2] - u[2] * w[1]) * n[3]) / 2
    s = a .+ b .+ e
    M .+= (t / 12) .* (a * a' .+ b * b' .+ e * e' .+ s * s')
    A += t
  end
  return M ./ A
end
momentMatrix(m, D) = D == 2 ? [m[1] m[3]; m[3] m[2]] : [m[1] m[4] m[5]; m[4] m[2] m[6]; m[5] m[6] m[3]]
# How far a face's points stand off the plane through its centroid, over its
# size: a warped face's moments depend on how it is cut into triangles, by up
# to 0.04 times this on OpenFOAM's polyhedra.
function faceWarp(grid::Oblique.UnstructGrid{D}, f) where {D}
  D == 2 && return 0.0
  mesh = grid.mesh
  c, n = collect(Oblique.faceCentroid(grid, f)), collect(Oblique.faceNormal(grid, f))
  return maximum(abs(Oblique.dot(mesh.vertCoord[v, :] .- c, n)) for v in Oblique.entries(mesh.faceVerts, f)) /
         sqrt(Oblique.faceArea(grid, f))
end

@asfunction @testset "Gauss points: the faces' moments and the rule" begin
  # A face's second moments: the box's and a leaf's from their extents, an
  # edge's and a polygon's from their points, on skewed quadrilaterals and
  # OpenFOAM's hexahedra, prisms and polyhedra, a warped face's to a tenth of
  # its warp, which is up to 11% of its size on the polyhedra, since its
  # moments depend on how it is cut into triangles. The
  # rule's points then hold the face's centroid and second moments in its
  # plane exactly, so it is exact for a quadratic along a plane face.
  for (name, grid) in (("box", Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.5, 1.0])),
                       ("graded box 3D", Oblique.CartesianGrid([5, 4, 3], zeros(3), ones(3); grading = (2.0, 1, 0.5))),
                       ("refined tree", cenoTree()),
                       ("refined tree 3D", Oblique.OctreeGrid(zeros(3), ones(3); level = 2, maxLevel = 3,
                                                          refine = (x, l) -> x[1] < 0.5)))
    @testset "$name" begin
      D = length(Oblique.faceCentroid(grid, 1))
      for f = 1:Oblique.nComputedFaces(grid)
        e, m = Oblique.faceExtent(grid, f), Oblique.faceSecondMoment(grid, f)
        @test all(m[k] == (k <= D ? e[k]^2 / 12 : 0.0) for k = 1:length(m))
      end
    end
  end
  for (name, grid) in (("skewed quadrilaterals", cenoSkewed()), ("skewed3D", Oblique.readPolyMesh(foamFixture("skewed3D"))),
                       ("prisms3D", Oblique.readPolyMesh(foamFixture("prisms3D"))),
                       ("polyhedra3D", Oblique.readPolyMesh(foamFixture("polyhedra3D"))))
    @testset "$name" begin
      D = length(Oblique.faceCentroid(grid, 1))
      worst, worstRule = 0.0, 0.0
      for f = 1:Oblique.nComputedFaces(grid)
        M = momentMatrix(Oblique.faceSecondMoment(grid, f), D)
        size2 = Oblique.faceArea(grid, f)^(2 / (D - 1))
        worst = max(worst, maximum(abs, M .- faceMomentFromPoints(grid, f)) / size2 - faceWarp(grid, f) / 10)
        r = Oblique.gaussOffsets(grid.mesh, f, Val(D))
        n = collect(Oblique.faceNormal(grid, f))
        P = [Float64(i == j) for i = 1:D, j = 1:D] .- n * n'
        mean   = sum(collect(q) for q in r) ./ length(r)
        spread = sum(collect(q) * collect(q)' for q in r) ./ length(r)
        worstRule = max(worstRule, (maximum(abs, mean) + maximum(abs, spread .- P * M * P)) / size2)
      end
      @test worst < 1e-14
      @test worstRule < 1e-14
    end
  end
end

# A density wave carried by a uniform stream across a periodic square, on a
# periodic box and tree that reach across through their halo, from exact cell
# averages: the density's L1 error under SSPRK3 and HLLC.
const WAVE_U = (50.0, 25.0)
waveSinc(h) = sin(pi * h) / (pi * h)
function waveAverage(g, c, t)
  m, x = Oblique.cellSecondMoment(g, c), Oblique.cellCentroid(g, c)
  return 1.0 + 0.2 * prod(waveSinc(sqrt(12 * m[d])) * sin(2pi * (x[d] - WAVE_U[d] * t)) for d = 1:2)
end
function waveError(g, reconstruction, quadrature; T = 0.0025)
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  integ = Oblique.init(Oblique.Problem(physics, cenoSpace(reconstruction; faceQuadrature = quadrature)), Oblique.SSPRK3(), g;
                   ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces)),
                   control = Oblique.StepControl(cfl = 0.4, endPolicy = Oblique.LandOnEnd()))
  for c = 1:g.nCells
    rho = waveAverage(g, c, 0.0)
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = rho, rho * WAVE_U[1], rho * WAVE_U[2]
    integ.U[c, 4] = 1.0e5 / (TEST_GAS.gamma - 1) + rho * (WAVE_U[1]^2 + WAVE_U[2]^2) / 2
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, T)
  own = Oblique.ownedCells(g)
  return sum(abs(integ.U[c, 1] - waveAverage(g, c, integ.t)) for c in own) / length(own)
end
wavePeriodicBox(n) = Oblique.partitionedGrid(Oblique.CartesianDecomposition([n, n], [0.0, 0.0], [1.0, 1.0]; nRanks = 1,
                                                                    periodic = (true, true), haloDepth = 2), 0)
wavePeriodicTree(n) = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = round(Int, log2(n)), periodic = (true, true))

@asfunction @testset "Gauss points: third order with a quadratic reconstruction" begin
  # One flux at a face's centroid holds a finite-volume scheme to second order
  # whatever it reconstructs; the mean of the fluxes at a face's Gauss points,
  # with CWENOZ, exact cell averages and SSPRK3, converges at third order: a
  # density wave carried across the periodic box and tree, 3.02 from 32 to 64
  # cells a side against the centroid's 2.54, falling to second.
  for (name, gridOf) in (("box", wavePeriodicBox), ("tree", wavePeriodicTree))
    @testset "$name" begin
      centroid = [waveError(gridOf(n), Oblique.CWENOZ(), Oblique.FaceCentroid()) for n in (32, 64)]
      gauss    = [waveError(gridOf(n), Oblique.CWENOZ(), Oblique.GaussPoints()) for n in (32, 64)]
      @test log2(gauss[1] / gauss[2]) > 2.85
      @test log2(centroid[1] / centroid[2]) < 2.7
      @test gauss[2] < centroid[2] / 1.4
    end
  end
end

@asfunction @testset "Gauss points: a uniform stream, what they refuse, their signature" begin
  # Where every point's states agree the face takes its centroid's flux bit for
  # bit, so a uniform stream on the periodic box and tree is exactly steady.
  # Gauss points read a quadratic reconstruction and are refused beside any
  # other, and a restart names them.
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  for g in (wavePeriodicBox(16), wavePeriodicTree(16))
    integ = testRun(Oblique.Problem(physics, cenoSpace(Oblique.CWENOZ(); faceQuadrature = Oblique.GaussPoints())),
                    Oblique.SSPRK3(), g)
    for c = 1:g.nCells
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [40.0, -30.0], 290.0, Float64[])
    end
    Oblique.sync!(integ)
    U0 = copy(integ.U)
    for _ = 1:3; Oblique.step!(integ, Inf); end
    own = Oblique.ownedCells(g)
    @test integ.U[own, :] == U0[own, :]
  end
  box = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  for s in keys(box.boundaryGroup); Oblique.setBC!(box, s, Oblique.SlipWall()); end
  @test occursin("GaussPoints takes each face's flux",
                 refusalOf(() -> testRun(Oblique.Problem(physics, cenoSpace(Oblique.BarthJespersen();
                                                                       faceQuadrature = Oblique.GaussPoints())),
                                         Oblique.SSPRK3(), box)))
  integ = testRun(Oblique.Problem(physics, cenoSpace(Oblique.CENO(); faceQuadrature = Oblique.GaussPoints())), Oblique.SSPRK3(), box)
  @test occursin("faceQuadrature GaussPoints", Oblique.equationSignature(integ))
  integ = testRun(Oblique.Problem(physics, cenoSpace(Oblique.CENO())), Oblique.SSPRK3(), box)
  @test !occursin("faceQuadrature", Oblique.equationSignature(integ))
end

@asfunction @testset "Gauss points: a blast, decomposed and on a device" begin
  # A blast keeps its mass and stays positive with the fluxes at Gauss points;
  # two and four ranks of a refined tree and skewed quadrilaterals equal the
  # serial run on every owned cell; and the loop bodies are admissible,
  # widening nothing in Float32.
  gauss = Oblique.GaussPoints()
  for gridOf in (cenoTree, cenoSkewed)
    centroid = cenoBlast(gridOf(), Oblique.CWENOZ())
    integ    = cenoBlast(gridOf(), Oblique.CWENOZ(); faceQuadrature = gauss)
    g, L = integ.grid, Oblique.layout(integ.physics)
    own = Oblique.ownedCells(g)
    mass(i) = sum(i.U[c, L.irho] * Oblique.cellVolume(g, c) for c in own)
    @test integ.U[own, :] != centroid.U[own, :]
    @test isapprox(mass(integ), mass(centroid); rtol = 1e-13)
    @test all(integ.V[c, L.iP] > 0 for c in own)
  end
  pieces = ((cenoTree, n -> Oblique.loopbackOctreeGrids(cenoTree(), Oblique.mortonPartition(cenoTree(), n); haloDepth = 2)),
            (cenoSkewed, n -> Oblique.loopbackUnstructGrids(cenoSkewed(), Oblique.bisectionPartition(cenoSkewed(), n);
                                                        haloDepth = 2)))
  for (gridOf, cut) in pieces
    serial = cenoBlast(gridOf(), Oblique.CWENOZ(); steps = 10, faceQuadrature = gauss)
    ref = Dict(Oblique.globalCellId(serial.grid, c) => serial.U[c, :] for c in Oblique.ownedCells(serial.grid))
    for n in (2, 4)
      grids, world = cut(n)
      integs = Vector{Any}(undef, n)
      Oblique.lockstep(world) do r
        integs[r] = cenoBlast(grids[r], Oblique.CWENOZ(); steps = 10, faceQuadrature = gauss)
      end
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)]
                for r = 1:n for c in Oblique.ownedCells(grids[r]))
    end
  end
  for (gridOf, T) in ((cenoTree, Float64), (cenoSkewed, Float32))
    checked = Oblique.CheckedExec()
    cenoBlast(gridOf(), Oblique.CWENOZ(); steps = 3, exec = checked, T = T, faceQuadrature = gauss)
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  # In 3D, on OpenFOAM's polyhedra, the four points' rule.
  poly = Oblique.readPolyMesh(foamFixture("polyhedra3D"))
  for s in keys(poly.boundaryGroup); Oblique.setBC!(poly, s, Oblique.SlipWall()); end
  physics3 = Oblique.Euler(dim = 3, thermo = TEST_GAS)
  checked = Oblique.CheckedExec()
  integ = Oblique.init(Oblique.Problem(physics3, cenoSpace(Oblique.CWENOZ(); faceQuadrature = gauss)), Oblique.SSPRK3(), poly;
                   ws = Oblique.Workspace(200 * max(poly.nCells, poly.nFaces); T = Float32), exec = checked,
                   control = Oblique.StepControl(cfl = 0.4))
  for c = 1:poly.nCells
    x = Oblique.cellCentroid(poly, c)
    Oblique.setConservedFromPrimitive!(physics3, integ.U, c, 1.0 + 0.2 * sin(3x[1]), [10.0, 0.0, 0.0],
                                   300.0 + 20 * cos(2x[2]), Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:2; Oblique.step!(integ, Inf); end
  rep = checked.report
  @test all(isfinite, integ.U)
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
  @test Oblique.admissible(rep)
end
