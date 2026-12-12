# The graded box: a 'CartesianGrid' whose axes take a grading, each axis a
# strategy holding its faces. Its geometry and its runs against the block mesh
# of the same grading; a uniform axis of it the box's arithmetic; its periodic
# seam and a uniform stream across it; its 1D limiters on a linear field;
# decomposed, restarted and written; what it refuses; and its loop bodies
# admissible on a device.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# Two sections along x, fine at both ends; a ratio of 5 along y; and the third
# axis graded the other way.
const BOX_SECTIONS = Oblique.Grading([(0.5, 0.5, 3.0), (0.5, 0.5, 1 / 3)])
boxGrading(D) = (BOX_SECTIONS, 5.0, 0.4)[1:D]

# One block of the box's corners and cells, graded as the box, its sides named
# as the box's in 2D.
function gradedBlock(x0, x1, n, grading)
  D = length(x0)
  patches = D == 2 ? [:left => [(4, 1)], :right => [(2, 3)], :bottom => [(1, 2)], :top => [(3, 4)]] :
                     Pair{Symbol,Vector{Vector{Int}}}[]
  return Oblique.UnstructGrid(Oblique.BlockMesh(boxCorners(x0, x1),
                                        [Oblique.MeshBlock(Tuple(1:2^D), n; grading = grading)];
                                        patches = patches))
end

# Every 1D limiter.
const BOX_LIMITERS = (Oblique.Minmod(), Oblique.Superbee(), Oblique.MC(), Oblique.Osher(), Oblique.VanAlbada(),
                      Oblique.VanLeer(), Oblique.Ospre(), Oblique.GenMinmod(1.5), Oblique.Unlimited())

# The lid-driven cavity at Re 100 from rest, eight steps under PISO with its
# pressure solved directly, each of 0.01: a Courant step reads a cell's size,
# which an unstructured mesh measures otherwise.
function boxCavity(g)
  Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
  for s in (:left, :right, :bottom)
    Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  integ = Oblique.init(problem, directPISO(), g; ws = Oblique.Workspace(200 * g.nCells),
                   control = Oblique.StepControl(cfl = 100.0, maxStep = 0.01))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  for _ = 1:8
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  return integ
end

# A run's owned rows in the box's order, which is a single block's.
boxRows(integ) = integ.U[Oblique.ownedCells(integ.grid), :]

function relativeGap(A, B)
  scale = maximum(abs.(B); dims = 1)
  return maximum(abs(A[i, k] - B[i, k]) / scale[k] for i in axes(A, 1), k in axes(A, 2) if scale[k] > 0)
end

@asfunction @testset "gradedBox: its geometry is the block mesh's" begin
  # Cell by cell in the box's order, every volume and centroid; face by face
  # between two cells, every area and distance; at the boundary each face's
  # spacing, which is the wall cell's width, the block mesh's ghost being its
  # mirror; and each cell's faces closing it exactly, opposite faces having one
  # area.
  for (x0, x1, n) in (([0.5], [2.0], (12,)), ([0.0, -1.0], [2.0, 0.5], (12, 10)),
                      ([0.0, 0.0, 0.0], [1.0, 2.0, 0.5], (6, 8, 5)))
    D   = length(x0)
    box = Oblique.CartesianGrid(collect(n), x0, x1; grading = boxGrading(D))
    bm  = gradedBlock(x0, x1, n, boxGrading(D))
    own = Oblique.ownedCells(box)
    L   = maximum(abs, [x0; x1])
    @test all(a -> a isa Oblique.GradedAxis, Oblique.gridView(box).axes)
    @test maximum(abs(bm.cellVolume[c] - Oblique.cellVolume(box, b)) for (c, b) in enumerate(own)) <=
          1.0e-14 * maximum(bm.cellVolume[1:prod(n)])
    @test maximum(maximum(abs, bm.cellCentroid[c, :] .- Oblique.cellCentroid(box, b))
                  for (c, b) in enumerate(own)) <= 1.0e-13 * L
    @test isapprox(sum(Oblique.cellVolume(box, c) for c in own), prod(x1 .- x0); rtol = 1.0e-14)

    index  = Dict(b => c for (c, b) in enumerate(own))
    across = Dict(minmax(Oblique.LCell(bm, f), Oblique.RCell(bm, f)) => f for f = 1:bm.nFaces)
    worstA, worstD, inner = 0.0, 0.0, 0
    for f = 1:box.nFaces
      cL, cR = Oblique.LCell(box, f), Oblique.RCell(box, f)
      haskey(index, cL) && haskey(index, cR) || continue
      g = across[minmax(index[cL], index[cR])]
      worstA = max(worstA, abs(Oblique.faceArea(box, f) - Oblique.faceArea(bm, g)))
      worstD = max(worstD, abs(Oblique.faceDistance(box, f) - Oblique.faceDistance(bm, g)))
      inner += 1
    end
    @test inner == sum(prod(n[a] - (a == d) for a = 1:D) for d = 1:D)
    @test worstA <= 1.0e-14 * L^(D - 1) && worstD <= 1.0e-13 * L

    # the boundary, by each face's cell and axis
    axisOf(n) = argmax(abs.(n))
    want = Dict((index[group.bcell[i]], Oblique.faceDirection(box, group.bface[i])) => group.dx[i]
                for group in values(box.boundaryGroup) for i in eachindex(group.bface))
    bound = [(bg.bcell[i], bg.bface[i], bg.dx[i]) for bg in values(bm.boundaryGroup)
             for i in eachindex(bg.bface)]
    @test length(want) == length(bound)
    @test maximum(abs(want[(c, axisOf(Oblique.faceNormal(bm, f)))] - dx) for (c, f, dx) in bound) <=
          1.0e-13 * L
    @test all(group.dx[i] == Oblique.faceDistance(box, group.bface[i])
              for group in values(box.boundaryGroup) for i in eachindex(group.bface))

    closing = maximum(maximum(abs, sum(Oblique.cellFace(box, c, i)[2] * Oblique.faceArea(box, first(Oblique.cellFace(box, c, i))) *
                                       Oblique.faceNormal(box, first(Oblique.cellFace(box, c, i))) for i = 1:2D))
                      for c in own)
    @test closing == 0.0

    dx = zeros(box.nCells)
    Oblique.deltaX!(box, dx)
    widths(c) = (v = Oblique.cellVertexes(box, c); vec(maximum(v; dims = 1) .- minimum(v; dims = 1)))
    @test maximum(abs(dx[c] - minimum(widths(c))) for c in own) <= 1.0e-14 * L
  end
end

@asfunction @testset "gradedBox: a uniform axis keeps the box's arithmetic" begin
  # A grading of one is the uniform box, field for field; along the uniform
  # axis of a box graded across, every coordinate and spacing is the uniform
  # box's bit for bit; a function places the faces at its values; and a
  # grading that is not one is refused.
  N, x0, x1 = [10, 8], [0.1, -0.3], [1.7, 0.9]
  uni = Oblique.CartesianGrid(N, x0, x1)
  for spec in (1, (1, 1), (1.0, Oblique.Grading(1.0)), (Oblique.Grading([(1, 1, 1)]), 1))
    g = Oblique.CartesianGrid(N, x0, x1; grading = spec)
    @test typeof(Oblique.gridView(g)) === typeof(Oblique.gridView(uni))
    @test sameGrid(g, uni)
  end

  gy = Oblique.CartesianGrid(N, x0, x1; grading = (1, 4.0))
  @test Oblique.gridView(gy).axes[1] isa Oblique.UniformAxis && Oblique.gridView(gy).axes[2] isa Oblique.GradedAxis
  @test all(Oblique.cellCentroid(gy, c)[1] === Oblique.cellCentroid(uni, c)[1] for c = 1:uni.nCells)
  @test all(Oblique.faceCentroid(gy, f)[1] === Oblique.faceCentroid(uni, f)[1] for f = 1:uni.nFaces)
  @test all(Oblique.cellVertex(gy, c, i)[1] === Oblique.cellVertex(uni, c, i)[1] for c = 1:uni.nCells, i = 1:4)
  @test all(Oblique.faceExtent(gy, f)[1] === Oblique.faceExtent(uni, f)[1] for f = 1:uni.nFaces)
  @test all(Oblique.faceDistance(gy, f) === Oblique.faceDistance(uni, f)
            for f = 1:uni.nFaces if Oblique.faceDirection(uni, f) == 1)
  @test gy.boundaryGroup[:left].dx == uni.boundaryGroup[:left].dx

  gf = Oblique.CartesianGrid(N, x0, x1; grading = (1, s -> s^2))
  @test Oblique.axisFaces(Oblique.gridView(gf).axes[2], N[2]) ==
        [i == N[2] ? x1[2] : x0[2] + (i / N[2])^2 * (x1[2] - x0[2]) for i = 0:N[2]]

  @test occursin("maps [0, 1] onto itself",
                 refusalOf(() -> Oblique.CartesianGrid(N, x0, x1; grading = (1, s -> 2s))))
  @test occursin("increasing order",
                 refusalOf(() -> Oblique.CartesianGrid(N, x0, x1; grading = (1, s -> s + 0.3 * sinpi(2s)))))
  @test occursin("a grading for each of its axes",
                 refusalOf(() -> Oblique.CartesianGrid(N, x0, x1; grading = (1, 2, 3))))
  @test occursin("is neither", refusalOf(() -> Oblique.CartesianGrid(N, x0, x1; grading = (1, "x"))))
end

@asfunction @testset "gradedBox: a periodic seam is one face from either side" begin
  # Across a graded periodic axis the ghosts stand for the cells across the
  # domain, so the two sides of the seam have one spacing exactly; and a
  # uniform stream across a doubly periodic graded box is exactly steady, each
  # cell's opposite faces having one area.
  g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, BOX_SECTIONS),
                        periodic = (true, true))
  for (a, b) in ((:left, :right), (:bottom, :top))
    A, B = g.boundaryGroup[a], g.boundaryGroup[b]
    @test [Oblique.faceDistance(g, f) for f in A.bface] == [Oblique.faceDistance(g, f) for f in B.bface]
    @test all(Oblique.cellVolume(g, A.gcell[i]) == Oblique.cellVolume(g, B.bcell[i]) for i in eachindex(A.gcell))
  end
  integ   = testRun(eulerProblem(2; reconstruction = Oblique.Minmod()), Oblique.MUSCLHancock(), g)
  physics = integ.problem.physics
  for c = 1:g.nCells
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [120.0, -70.0], 300.0, Float64[])
  end
  Oblique.sync!(integ)
  U0 = copy(integ.U)
  for _ = 1:10
    Oblique.step!(integ, Inf)
  end
  @test integ.U[Oblique.ownedCells(g), :] == U0[Oblique.ownedCells(g), :]
end

@asfunction @testset "gradedBox: a run is the block mesh's" begin
  # The same grading run on the box and on the block mesh: a blast under both
  # multidimensional limiters, implicit conduction, and the lid-driven cavity
  # under PISO, each within round-off of the other.
  x0, x1, n = [0.0, 0.0], [1.0, 1.0], (24, 20)
  grading = boxGrading(2)
  for reconstruction in (Oblique.BarthJespersen(), Oblique.Venkatakrishnan(0.3))
    a = openBlast(Oblique.CartesianGrid(collect(n), x0, x1; grading = grading), Oblique.FaceBoundary();
                  reconstruction = reconstruction, tEnd = 2.0e-4)
    b = openBlast(gradedBlock(x0, x1, n, grading), Oblique.FaceBoundary();
                  reconstruction = reconstruction, tEnd = 2.0e-4)
    @test a.step == b.step > 10
    @test isapprox(a.t, b.t; rtol = 1.0e-14)
    @test relativeGap(boxRows(a), b.U[1:prod(n), :]) <= 1.0e-12
  end

  heat = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 2.0, rhoCapacity = 1.0)), Oblique.DiffusionFV())
  function conduction(g)
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, Oblique.FixedValue(0.0))
    end
    integ = testRun(heat, Oblique.ImplicitEuler(Oblique.DirectLU()), g; fo = 5.0)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = exp(-((x[1] - 0.4)^2 + (x[2] - 0.6)^2) / 0.05)
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.01)
    return integ
  end
  a = conduction(Oblique.CartesianGrid(collect(n), x0, x1; grading = grading))
  b = conduction(gradedBlock(x0, x1, n, grading))
  @test a.step == b.step > 3
  @test relativeGap(boxRows(a), b.U[1:prod(n), :]) <= 1.0e-12

  a = boxCavity(Oblique.CartesianGrid(collect(n), x0, x1; grading = grading))
  b = boxCavity(gradedBlock(x0, x1, n, grading))
  @test a.step == b.step == 8
  @test maximum(abs, boxRows(a)[:, 1:2] .- b.U[1:prod(n), 1:2]) <= 1.0e-11
end

@asfunction @testset "gradedBox: its 1D limiters take each axis's spacing" begin
  # A field linear along each axis has its gradient for its slope under every
  # 1D limiter, at the cells beside the walls too, the spacing changing from
  # cell to cell; and a uniform axis of a graded box limits as the uniform box
  # does, bit for bit.
  g  = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 2.0]; grading = (BOX_SECTIONS, 6.0))
  nc = g.nCells
  ws = Oblique.Workspace(20 * nc)
  for reconstruction in BOX_LIMITERS
    problem = eulerProblem(2; reconstruction = reconstruction)
    U = [2.0 + k * (3.0 * Oblique.cellCentroid(g, c)[1] - 1.5 * Oblique.cellCentroid(g, c)[2]) for c = 1:nc, k = 1:4]
    s = zeros(nc, 4, 2)
    Oblique.buildSlopes!(reconstruction, s, g, U, copy(U), problem, ws, Oblique.SerialExec())
    own = Oblique.ownedCells(g)
    @test maximum(abs(s[c, k, 1] - 3.0 * k) for c in own, k = 1:4) <= 1.0e-11
    @test maximum(abs(s[c, k, 2] + 1.5 * k) for c in own, k = 1:4) <= 1.0e-11
  end

  uni = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 2.0])
  gy  = Oblique.CartesianGrid([14, 12], [0.0, 0.0], [1.0, 2.0]; grading = (1, 6.0))
  for reconstruction in BOX_LIMITERS
    problem = eulerProblem(2; reconstruction = reconstruction)
    U  = [sin(7.0 * Oblique.cellCentroid(uni, c)[1] + k) for c = 1:uni.nCells, k = 1:4]
    su = zeros(uni.nCells, 4, 2)
    sy = zeros(uni.nCells, 4, 2)
    Oblique.buildSlopes!(reconstruction, su, uni, U, copy(U), problem, ws, Oblique.SerialExec())
    Oblique.buildSlopes!(reconstruction, sy, gy,  U, copy(U), problem, ws, Oblique.SerialExec())
    @test su[:, :, 1] == sy[:, :, 1]
  end
end

@asfunction @testset "gradedBox: a 1D graded box is the duct of its faces" begin
  # Under every 1D limiter a closed tube on a graded 1D box is the tube on the
  # duct whose points are the box's faces, to round-off: the limiters take a
  # graded axis's spacing as a duct's.
  function tube(grid, reconstruction)
    for s in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, s, Oblique.SlipWall())
    end
    integ   = testRun(eulerProblem(1; reconstruction = reconstruction), Oblique.MUSCLHancock(), grid; cfl = 0.5)
    physics = integ.problem.physics
    R = Oblique.gasConstant(physics.thermo)
    for c = 1:grid.nCells
      rho, p = Oblique.cellCentroid(grid, c)[1] < 0.37 ? (4.0, 4.0e5) : (1.0, 1.0e5)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], p / (rho * R), Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:12
      Oblique.step!(integ, Inf)
    end
    Oblique.sync!(integ)
    return integ
  end
  leftToRight(integ) = integ.U[sort(Oblique.ownedCells(integ.grid);
                                    by = c -> Oblique.cellCentroid(integ.grid, c)[1]), :]
  box0 = Oblique.CartesianGrid([40], [0.0], [1.0]; grading = BOX_SECTIONS)
  X    = Oblique.axisFaces(Oblique.gridView(box0).axes[1], 40)
  for reconstruction in BOX_LIMITERS
    box  = tube(Oblique.CartesianGrid([40], [0.0], [1.0]; grading = BOX_SECTIONS), reconstruction)
    duct = tube(Oblique.UnstructGrid(X), reconstruction)
    @test isapprox(duct.t, box.t; rtol = 1.0e-14)
    @test relativeGap(leftToRight(box), leftToRight(duct)) <= 1.0e-12
  end
end

@asfunction @testset "gradedBox: decomposed bit for bit" begin
  # Each piece holds every axis's faces as far as its halo reaches, and a
  # decomposed run equals the serial one on every owned cell: Euler between
  # walls and across a periodic graded axis, and implicit conduction under
  # Jacobi, split along each axis and both.
  N, x0, x1 = [12, 10], [0.0, 0.0], [1.0, 0.8]
  grading = (BOX_SECTIONS, 4.0)
  scheme  = Oblique.MUSCLHancock()
  function euler(g, problem)
    for (k, gr) in g.boundaryGroup
      gr.boundaryCondition isa Union{Oblique.Zerograd,Oblique.Periodic} || Oblique.setBC!(g, k, Oblique.SlipWall())
    end
    integ   = testRun(problem, scheme, g; wsCells = 120)
    physics = integ.problem.physics
    R = Oblique.gasConstant(physics.thermo)
    for c = 1:g.nCells
      p = Oblique.cellCentroid(g, c)
      rho = 1.0 + 0.3 * sin(6.0 * p[1]) + 0.2 * cos(4.0 * p[2])
      P   = 1.0e5 * (1.0 + 0.3 * sin(3.0 * p[1] + 2.0 * p[2]))
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [90.0 * sin(2.0 * p[2]), -60.0 * cos(3.0 * p[1])],
                                     P / (rho * R), Float64[])
    end
    Oblique.sync!(integ)
    return integ
  end
  heatProblem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 2.0, rhoCapacity = 1.0)), Oblique.DiffusionFV())
  heatScheme  = Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 30))
  function heat(g, problem)
    for (k, gr) in g.boundaryGroup
      gr.boundaryCondition isa Oblique.Zerograd || Oblique.setBC!(g, k, Oblique.HeatTranCoef(h = 5.0, T_ambient = 1.0))
    end
    integ = testRun(problem, heatScheme, g; fo = 4.0)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = exp(-((x[1] - 0.4)^2 + (x[2] - 0.3)^2) / 0.05)
    end
    Oblique.sync!(integ)
    return integ
  end
  cases = (("Euler, Minmod",            eulerProblem(2; reconstruction = Oblique.Minmod()), scheme, euler, (false, false), 4.0e-4),
           ("Euler, Venkatakrishnan",   eulerProblem(2; reconstruction = Oblique.Venkatakrishnan(0.3)), scheme, euler, (false, false), 4.0e-4),
           ("Euler, periodic, VanLeer", eulerProblem(2; reconstruction = Oblique.VanLeer()), scheme, euler, (true, false), 4.0e-4),
           ("conduction, HeatTranCoef", heatProblem, heatScheme, heat, (false, false), 0.02))
  for (name, problem, sch, run, periodic, tEnd) in cases
    serial = run(Oblique.CartesianGrid(N, x0, x1; grading = grading, periodic = periodic), problem)
    tS = Oblique.solve!(serial, tEnd)
    @test serial.step > 3
    gs  = serial.grid
    ref = Dict(Oblique.globalCellId(gs, c) => serial.U[c, :] for c in Oblique.ownedCells(gs))
    for (nR, procs) in ((1, (1, 1)), (2, (2, 1)), (2, (1, 2)), (4, (2, 2)))
      @testset "$name, $nR ranks $procs" begin
        dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, grading = grading,
                                         haloDepth = Oblique.haloDepth(problem, sch), periodic = periodic)
        grids, world = Oblique.loopbackGrids(dec)
        integs = Vector{Any}(undef, nR)
        times  = zeros(nR)
        Oblique.lockstep(world) do r
          integs[r] = run(grids[r], problem)
          times[r]  = Oblique.solve!(integs[r], tEnd)
        end
        @test all(==(tS), times)
        @test sum(length(Oblique.ownedCells(g)) for g in grids) == prod(N)
        @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
                  for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
      end
    end
  end
end

@asfunction @testset "gradedBox: a restart continues and refuses another grading" begin
  # Stopped, written, read and continued, a blast on a graded box ends on the
  # uninterrupted run bit for bit, and the shared file is the pieces' bytes;
  # the file holds each graded axis's faces, and a box graded otherwise, or
  # uniform, refuses it.
  N, x0, x1 = [16, 12], [0.0, 0.0], [1.0, 1.0]
  function setup(grading; callbacks = ())
    g = Oblique.CartesianGrid(N, x0, x1; grading = grading)
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, Oblique.SlipWall())
    end
    integ = testRun(eulerProblem(2; reconstruction = Oblique.MC()), Oblique.MUSCLHancock(), g;
                    callbacks = callbacks)
    physics = integ.problem.physics
    R = Oblique.gasConstant(physics.thermo)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      rho, p = (x[1] - 0.4)^2 + (x[2] - 0.5)^2 < 0.04 ? (5.0, 1.0e6) : (1.2, 1.0e5)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], p / (rho * R), Float64[])
    end
    Oblique.sync!(integ)
    return integ
  end
  grading = (1, BOX_SECTIONS)
  mktempdir() do dir
    tMid, tEnd = 1.0e-4, 2.5e-4
    iA = setup(grading)
    tA = Oblique.solve!(iA, tEnd)
    iB = setup(grading; callbacks = (Oblique.Restart(dir),))
    Oblique.solve!(iB, tMid)
    n = Oblique.latestRestartStep(dir)
    @test n > 0
    Oblique.openRestartFile(Oblique.restartFileName(dir, n)) do f
      @test Oblique.restartInts(f, "grid.graded") == [0, 1]
      @test !Oblique.hasSection(f, "axis.1")
      @test Oblique.readSection(f, "axis.2") == Oblique.axisFaces(Oblique.gridView(iB.grid).axes[2], N[2])
    end
    iC = setup(grading)
    Oblique.readRestart!(iC, dir, n)
    @test iC.U == iB.U
    @test Oblique.solve!(iC, tEnd) === tA
    @test iC.U == iA.U

    shared = joinpath(dir, "shared")
    Oblique.writeRestart(iB, shared; shared = true)
    @test read(Oblique.restartFileName(shared, iB.step)) == read(Oblique.restartFileName(dir, n))

    @test occursin("graded otherwise along axis 2",
                   refusalOf(() -> Oblique.readRestart!(setup((1, 2.0)), dir, n)))
    @test occursin("uniform along it", refusalOf(() -> Oblique.readRestart!(setup(nothing), dir, n)))
    @test occursin("uniform along it",
                   refusalOf(() -> Oblique.openRestartFile(Oblique.restartFileName(dir, n)) do f
                                     Oblique.checkRestartGrid(f, setup(nothing).grid)
                                   end))
  end
  mktempdir() do dir
    iB = setup(nothing; callbacks = (Oblique.Restart(dir),))
    Oblique.solve!(iB, 1.0e-4)
    @test occursin("uniform along axis 2",
                   refusalOf(() -> Oblique.readRestart!(setup(grading), dir, Oblique.latestRestartStep(dir))))
  end
end

@asfunction @testset "gradedBox: the .vtr's coordinates are its faces" begin
  # The serial file's coordinates are each axis's faces, the pieces' tile
  # them, a stride's are every k:th face and a slice finds the cell holding its
  # plane on a graded axis.
  N, x0, x1 = [12, 9], [0.0, -1.0], [2.0, 1.0]
  grading = (BOX_SECTIONS, 3.0)
  g = Oblique.CartesianGrid(N, x0, x1; grading = grading)
  faces = [Oblique.axisFaces(Oblique.gridView(g).axes[d], N[d]) for d = 1:2]
  T = Float64[Oblique.cellCentroid(g, c)[1] + 10 * Oblique.cellCentroid(g, c)[2] for c = 1:g.nCells]
  mktempdir() do dir
    Oblique.outputVTK(g, "s", dir, [(name = "T", var = T)])
    named = readVTKNamed(joinpath(dir, "outs.vtr"))
    @test named["X"].vals == faces[1] && named["Y"].vals == faces[2]

    Oblique.outputVTK(g, "k", dir, [(name = "T", var = T)]; decimate = Oblique.Stride(4))
    named = readVTKNamed(joinpath(dir, "outk.vtr"))
    @test named["X"].vals == faces[1][[1, 5, 9, 13]]
    @test named["Y"].vals == faces[2][[1, 5, 9, 10]]

    at = 0.5 * (faces[2][7] + faces[2][8])
    Oblique.outputVTK(g, "p", dir, [(name = "T", var = T)]; decimate = Oblique.Slice(2, at))
    named = readVTKNamed(joinpath(dir, "outp.vtr"))
    @test named["Y"].vals == [0.5 * (faces[2][7] + faces[2][8])]
    @test named["T"].vals == [T[Oblique.cellOfGlobalIJK(g, Oblique.SmallVec(i, 7))] for i = 1:N[1]]

    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 4, procs = (2, 2), haloDepth = 2, grading = grading)
    grids, world = Oblique.loopbackGrids(dec)
    Oblique.lockstep(world) do r
      Tr = Float64[Oblique.cellCentroid(grids[r], c)[1] + 10 * Oblique.cellCentroid(grids[r], c)[2]
                   for c = 1:grids[r].nCells]
      Oblique.outputVTK(grids[r], "d", dir, [(name = "T", var = Tr)])
    end
    xs, ys = Float64[], Float64[]
    for r = 0:3
      named = readVTKNamed(joinpath(dir, "outd_$r.vtr"))
      for (d, X, all) in ((1, named["X"].vals, xs), (2, named["Y"].vals, ys))
        k = findfirst(==(X[1]), faces[d])
        @test k !== nothing && X == faces[d][k : k + length(X) - 1]
        append!(all, X)
      end
    end
    @test sort(unique(xs)) == faces[1] && sort(unique(ys)) == faces[2]
  end
end

@asfunction @testset "gradedBox: what a graded box refuses" begin
  # The schemes that weigh their cells as on even spacing, by name.
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (1, 3.0))
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  euler(; kw...) = Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS),
                               Oblique.FiniteVolume(; flux = Oblique.HLLCFlux(),
                                                gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), kw...))
  for (problem, scheme) in ((euler(reconstruction = Oblique.WENOZ()), Oblique.SSPRK3()),
                            (euler(reconstruction = Oblique.TENO()), Oblique.SSPRK3()),
                            (euler(reconstruction = Oblique.CellStates(),
                                   hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux(), sensor = Oblique.TENOSensor())),
                             Oblique.SSPRK3()),
                            (euler(reconstruction = Oblique.Minmod(), gradient = Oblique.CentralDifference(4)),
                             Oblique.MUSCLHancock()))
    @test occursin("this box is graded", refusalOf(() -> testRun(problem, scheme, g)))
  end
  heat = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                     Oblique.DiffusionFV(faceGradient = Oblique.CentralFace(4)))
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.FixedValue(0.0))
  end
  @test occursin("this box is graded", refusalOf(() -> testRun(heat, Oblique.EulerExplicit(), g; fo = 0.2)))

  g1 = Oblique.CartesianGrid([20], [0.0], [1.0]; grading = 2.0)
  for s in keys(g1.boundaryGroup)
    Oblique.setBC!(g1, s, Oblique.SlipWall())
  end
  @test occursin("Richtmyer's staggered step takes one spacing",
                 refusalOf(() -> testRun(eulerProblem(1; reconstruction = Oblique.Minmod()), Oblique.Richtmyer(), g1)))
end

@asfunction @testset "gradedBox: its loop bodies could run on a device" begin
  # Admissible, allocating nothing and widening nothing in Float32 under a 1D
  # limiter and a multidimensional one; nothing a body reads left on the host;
  # and the mirror's copy of the mesh, its graded axes in the mirror's storage,
  # runs the serial digits.
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (BOX_SECTIONS, 3.0))
  for reconstruction in (Oblique.Minmod(), Oblique.BarthJespersen())
    checked = Oblique.CheckedExec()
    integ   = openBlast(g, Oblique.FaceBoundary(); reconstruction = reconstruction, tEnd = 5.0e-5,
                        exec = checked, T = Float32)
    @test eltype(integ.U) === Float32
    rep = checked.report
    @test Oblique.nKernels(rep) > 5
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end

  m = Oblique.gridView(g, Oblique.bindDevice(Oblique.MirrorExec(), g))
  @test all(a -> a isa Oblique.GradedAxis{<:Oblique.MirrorArray}, m.axes)
  @test Base.return_types(Oblique.rebuildAdapted, (typeof(identity), typeof(Oblique.gridView(g)))) ==
        [typeof(Oblique.gridView(g))]

  serial = openBlast(Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (BOX_SECTIONS, 3.0)),
                     Oblique.FaceBoundary(); tEnd = 5.0e-5)
  gm = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (BOX_SECTIONS, 3.0))
  ex = Oblique.MirrorExec()
  mirror = openBlast(gm, Oblique.FaceBoundary(); tEnd = 5.0e-5, exec = ex,
                     ws = Oblique.Workspace(Oblique.mirrorArena(200 * max(gm.nCells, gm.nFaces))))
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end
