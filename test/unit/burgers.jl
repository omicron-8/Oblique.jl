# Burgers' equation, a physics written against the pointwise contract alone.
# Every row runs code Burgers did not write: the three mesh types, a regrid, a
# cut mesh, a decomposition and a restart. Its threaded row is in execution.jl
# and its device row in test/gputests.jl. The vector equation follows.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const BURGERS_DIRECTION = [1.0, 0.5]

burgersProblem(; direction = BURGERS_DIRECTION, reconstruction = Oblique.BarthJespersen()) =
  Oblique.Problem(Oblique.Burgers(direction = direction),
              Oblique.FiniteVolume(flux = Oblique.GodunovFlux(), reconstruction = reconstruction,
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# A bump of compact support, zero within a quarter of the box of every side, so
# no flux crosses the boundary before it arrives there and the total is
# conserved to round-off.
burgersBump(x) = (r2 = ((x[1] - 0.35)^2 + (x[2] - 0.4)^2) / 0.2^2; r2 < 1 ? (1 - r2)^2 : 0.0)

# The exact solution before the characteristics cross: u = u0(x - u*t*b), by
# fixed-point iteration, a contraction while t*max|grad(u0).b| < 1.
function burgersExact(x, t; direction = BURGERS_DIRECTION)
  u = burgersBump(x)
  for _ = 1:200
    u = burgersBump(x .- u * t .* direction)
  end
  return u
end

function burgersRun(grid; problem = burgersProblem(), cfl = 0.4, callbacks = (),
                    exec = Oblique.SerialExec(), initial = burgersBump)
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.Zerograd())
  end
  integ = testRun(problem, Oblique.MUSCLHancock(), grid; wsCells = 120, cfl = cfl,
                  endPolicy = Oblique.LandOnEnd(), callbacks = callbacks, exec = exec)
  for c = 1:grid.nCells
    integ.U[c, 1] = initial(Oblique.cellCentroid(grid, c))
  end
  return integ
end

burgersTotal(integ) = Oblique.globalSum(integ.grid,
  sum(integ.U[c, 1] * Oblique.cellVolume(integ.grid, c) for c = 1:integ.grid.nCells
      if Oblique.isOwned(integ.grid, c)))

# The error in the L1 norm, which a limiter clipping the peak does not dominate.
function burgersError(integ, t)
  g = integ.grid
  return sum(abs(integ.U[c, 1] - burgersExact(Oblique.cellCentroid(g, c), t)) * Oblique.cellVolume(g, c)
             for c = 1:g.nCells if Oblique.isOwned(g, c))
end

function unstructBox(n)
  vc = zeros(n + 1, n + 1, 2)
  for j = 1:n+1, i = 1:n+1
    vc[i, j, 1] = (i - 1) / n
    vc[i, j, 2] = (j - 1) / n
  end
  return Oblique.UnstructGrid(vc)
end

# Every owned cell of every rank against the serial run, by global identity: a
# leaf's key on a tree, which survives a repartition.
cellKey(g::Oblique.OctreeGrid, c) = Oblique.domainCellId(g, c)
cellKey(g, c) = Oblique.globalCellId(g, c)

function burgersSameAsSerial(grids, integs, iS)
  ref = Dict(cellKey(iS.grid, c) => iS.U[c, 1]
             for c = 1:iS.grid.nCells if Oblique.isOwned(iS.grid, c))
  nOwned, nSame = 0, 0
  for (g, integ) in zip(grids, integs), c = 1:g.nCells
    Oblique.isOwned(g, c) || continue
    nOwned += 1
    get(ref, cellKey(g, c), NaN) === integ.U[c, 1] && (nSame += 1)
  end
  return nOwned == length(ref) && nSame == nOwned
end

@asfunction @testset "Burgers' equation" begin
  T = 0.08       # before the characteristics cross, at about t = 0.15

  @testset "the flux is taken in the global frame" begin
    # A uniform state is steady whatever the face normals are, because the
    # normals of a closed cell sum to zero. On a cut mesh the wall faces have
    # arbitrary normals, so a flux that assumed the face frame would move it.
    # Round-off, not zero: fluxFaceToCell! multiplies by the aperture first.
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5], 0.23); names = :body)
    integ = burgersRun(grid; initial = x -> 0.8)
    Oblique.solve!(integ, 0.3)
    own = [c for c = 1:grid.nCells if Oblique.isOwned(grid, c)]
    @test maximum(abs.(integ.U[own, 1] .- 0.8)) < 1.0e-13
    @test integ.step > 20
  end

  @testset "every mesh type" begin
    # The same bump on a box, an unstructured mesh of the same box and a uniform
    # tree: each conserves its total and matches the exact solution, and the tree
    # is the box in another face order.
    runs = (box    = burgersRun(Oblique.CartesianGrid([64, 64], [0.0, 0.0], [1.0, 1.0])),
            unstr  = burgersRun(unstructBox(64)),
            octree = burgersRun(Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 6)))
    for integ in runs
      m0 = burgersTotal(integ)
      Oblique.solve!(integ, T)
      @test abs(burgersTotal(integ) - m0) < 1.0e-14 * m0
      @test burgersError(integ, T) < 2.0e-4          # measured 1.8e-4 on each
    end
    ref = Dict(Oblique.cellCentroid(runs.box.grid, c) => runs.box.U[c, 1]
               for c = 1:runs.box.grid.nCells if Oblique.isOwned(runs.box.grid, c))
    g   = runs.octree.grid
    @test maximum(abs(runs.octree.U[c, 1] - ref[Oblique.cellCentroid(g, c)])
                  for c = 1:g.nCells if Oblique.isOwned(g, c)) < 1.0e-14

    # Second order while the solution is smooth.
    coarse = burgersRun(Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0]))
    Oblique.solve!(coarse, T)
    @test log2(burgersError(coarse, T) / burgersError(runs.box, T)) > 1.9
  end

  @testset "through a regrid" begin
    # The mesh follows the bump. The remap conserves, so the total survives
    # every regrid, and the answer is as close as the uniform fine mesh's with
    # fewer than half its cells.
    L  = Oblique.LohnerCriterion(state -> view(state.V, :, 1); epsilon = 0.02)
    ad = Oblique.Adaptation(criterion = L, minLevel = 4, maxLevel = 6, refineAbove = 0.1,
                        coarsenBelow = 0.03, bufferLayers = 2, interval = 3)
    grid  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 6)
    integ = burgersRun(grid; callbacks = (Oblique.Regrid(ad),))
    # The criterion reads V, so the state is synced before each regrid.
    for _ = 1:2
      Oblique.sync!(integ)
      Oblique.regrid!(integ, ad)
      for c = 1:grid.nCells
        integ.U[c, 1] = burgersBump(Oblique.cellCentroid(grid, c))
      end
    end
    m0 = burgersTotal(integ)
    Oblique.solve!(integ, T)
    hist = Oblique.levelHistogram(grid)
    @test hist[5] > 0 && hist[7] > 0         # levels 4 and 6
    @test abs(burgersTotal(integ) - m0) < 1.0e-14 * m0
    @test burgersError(integ, T) < 2.0e-4          # uniform level 6: 1.83e-4
    @test grid.nInteriorCells < 4096 ÷ 2
  end

  @testset "a cut mesh" begin
    # The bump runs into a body. The wall is an ordinary boundary group, and a
    # Godunov flux with a limited reconstruction keeps the solution within its
    # initial bounds, small cells included, to a round-off that dividing by a
    # small cell's volume amplifies.
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 6)
    Oblique.embedBoundary!(grid, Oblique.Sphere([0.62, 0.52], 0.1); names = :body)
    integ = burgersRun(grid)
    Oblique.solve!(integ, 0.25)
    own = [c for c = 1:grid.nCells if Oblique.isOwned(grid, c)]
    @test all(isfinite, integ.U[own, 1])
    @test minimum(integ.U[own, 1]) > -1.0e-9
    @test maximum(integ.U[own, 1]) < 1.0 + 1.0e-9
  end

  @testset "decomposed, bit for bit" begin
    # A box, a tree that regrids and repartitions, and a cut tree, each on
    # several ranks against one.
    iS = burgersRun(Oblique.CartesianGrid([48, 48], [0.0, 0.0], [1.0, 1.0]))
    Oblique.solve!(iS, T)
    for nR in (2, 4)
      dec = Oblique.CartesianDecomposition([48, 48], [0.0, 0.0], [1.0, 1.0]; nRanks = nR,
                                       haloDepth = Oblique.haloDepth(burgersProblem(),
                                                                 Oblique.MUSCLHancock()))
      grids, world = Oblique.loopbackGrids(dec)
      integs = [burgersRun(g) for g in grids]
      Oblique.lockstep(world) do r
        Oblique.solve!(integs[r], T)
      end
      @test burgersSameAsSerial(grids, integs, iS)
    end

    L  = Oblique.LohnerCriterion(state -> view(state.V, :, 1); epsilon = 0.02)
    ad = Oblique.Adaptation(criterion = L, minLevel = 4, maxLevel = 6, refineAbove = 0.1,
                        coarsenBelow = 0.03, bufferLayers = 1, interval = 3)
    tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5, maxLevel = 6)
    iS = burgersRun(tree(); callbacks = (Oblique.Regrid(ad),))
    Oblique.solve!(iS, T)
    for nR in (2, 3)
      gg = tree()
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = 2)
      integs = [burgersRun(g; callbacks = (Oblique.Regrid(ad),)) for g in grids]
      Oblique.lockstep(world) do r
        Oblique.solve!(integs[r], T)
      end
      @test burgersSameAsSerial(grids, integs, iS)
    end

    body = Oblique.Sphere([0.62, 0.52], 0.1)
    gs   = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(gs, body; names = :body)
    iS = burgersRun(gs)
    Oblique.solve!(iS, 0.2)
    for nR in (2, 4)
      gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = 2)
      Oblique.lockstep(world) do r
        Oblique.embedBoundary!(grids[r], body; names = :body)
      end
      integs = [burgersRun(g) for g in grids]
      Oblique.lockstep(world) do r
        Oblique.solve!(integs[r], 0.2)
      end
      @test burgersSameAsSerial(grids, integs, iS)
    end
  end

  @testset "a restart continues it, and names it" begin
    # The run it continues stops at the same time, so the two take the same steps.
    grid() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    whole = burgersRun(grid())
    Oblique.solve!(whole, T / 2)
    Oblique.solve!(whole, T)

    dir  = mktempdir()
    half = burgersRun(grid())
    Oblique.solve!(half, T / 2)
    Oblique.writeRestart(half, dir)
    again = burgersRun(grid())
    Oblique.readRestart!(again, dir, half.step)
    Oblique.solve!(again, T)
    @test again.U == whole.U
    @test again.step == whole.step

    @test startswith(Oblique.equationSignature(whole), "Burgers; dim 2; float Float64")
    flow = testRun(eulerProblem(2), Oblique.MUSCLHancock(), grid())
    @test_throws Exception Oblique.readRestart!(flow, dir, half.step)
  end

  @testset "its loop bodies could run on a device" begin
    checked = Oblique.CheckedExec()
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(grid, Oblique.Sphere([0.62, 0.52], 0.1); names = :body)
    integ = burgersRun(grid; exec = checked)
    Oblique.solve!(integ, 0.02)
    rep = checked.report
    @test Oblique.nKernels(rep) > 10
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# Rusanov's flux and the central-upwind flux, from the flux and the one wave
# speed Burgers' equation states along a face normal. The bump does not change
# sign, so wherever a face's speeds have one sign the central-upwind flux is the
# upwind side's, Godunov's, bit for bit; the limited reconstruction dips below
# zero by 4.5e-11 at the bump's foot, where the two differ, and the run through
# the shock is Godunov's to 3.3e-14. Rusanov's damps at the faster of the two
# speeds: it conserves the total, keeps u within its initial range and is second
# order while the solution is smooth, its error 3% to 13% above Godunov's on
# burgers_2D.jl's study.
@asfunction @testset "Burgers' equation under Rusanov's and the central-upwind flux" begin
  problem(flux) = Oblique.Problem(Oblique.Burgers(direction = BURGERS_DIRECTION),
                              Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.BarthJespersen(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  grids = (() -> Oblique.CartesianGrid([64, 64], [0.0, 0.0], [1.0, 1.0]), () -> unstructBox(64),
           () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 6))
  for makeGrid in grids
    godunov = burgersRun(makeGrid())
    central = burgersRun(makeGrid(); problem = problem(Oblique.CentralUpwindFlux()))
    rusanov = burgersRun(makeGrid(); problem = problem(Oblique.RusanovFlux()))
    m0 = burgersTotal(rusanov)
    for integ in (godunov, central, rusanov)
      Oblique.solve!(integ, 0.3)                   # the characteristics cross at about 0.15
    end
    @test maximum(abs, central.U - godunov.U) < 1.0e-12 && central.step == godunov.step
    @test abs(burgersTotal(rusanov) - m0) < 1.0e-14 * m0
    own = [c for c = 1:rusanov.grid.nCells if Oblique.isOwned(rusanov.grid, c)]
    @test 0 <= minimum(rusanov.U[own, 1]) && maximum(rusanov.U[own, 1]) <= 1
  end

  T = 0.08
  coarse = burgersRun(Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0]);
                      problem = problem(Oblique.RusanovFlux()))
  fine   = burgersRun(Oblique.CartesianGrid([64, 64], [0.0, 0.0], [1.0, 1.0]);
                      problem = problem(Oblique.RusanovFlux()))
  godunov = burgersRun(Oblique.CartesianGrid([64, 64], [0.0, 0.0], [1.0, 1.0]))
  for integ in (coarse, fine, godunov); Oblique.solve!(integ, T); end
  @test log2(burgersError(coarse, T) / burgersError(fine, T)) > 1.9
  @test burgersError(fine, T) < 1.2 * burgersError(godunov, T)
end

# The vector Burgers equation, u_t + div(|u|^2/2 I) = 0 for a velocity that is
# a gradient. Its state is a vector, so its flux is taken in the face frame:
# the rotations every mesh's faces reach, which the scalar equation never meets.
vectorBurgersProblem(; reconstruction = Oblique.VanLeer(),
                     gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())) =
  Oblique.Problem(Oblique.VectorBurgers(dim = 2),
              Oblique.FiniteVolume(flux = Oblique.RusanovFlux(), reconstruction = reconstruction, gradient = gradient))

# The gradient of the periodic potential A sin(2 pi x) sin(2 pi y)/(2 pi).
const VB_AMPLITUDE = 0.2
vbVelocity0(x) = (VB_AMPLITUDE * cos(2pi * x[1]) * sin(2pi * x[2]),
                  VB_AMPLITUDE * sin(2pi * x[1]) * cos(2pi * x[2]))

# The exact solution before the characteristics cross: the velocity at the foot
# of its characteristic, u = u0(x - u*t), by fixed-point iteration, a
# contraction while 2 pi A t < 1.
function vbExact(x, t)
  u = vbVelocity0(x)
  for _ = 1:200
    u = vbVelocity0((x[1] - t * u[1], x[2] - t * u[2]))
  end
  return u
end

# A run with the conditions the caller attached.
function vbRun(grid; problem = vectorBurgersProblem(), exec = Oblique.SerialExec(),
               initial = vbVelocity0, T = Float64)
  integ = Oblique.init(problem, Oblique.MUSCLHancock(), grid;
                   ws = Oblique.Workspace(120 * max(grid.nCells, grid.nFaces); T = T),
                   control = Oblique.StepControl(cfl = 0.4, endPolicy = Oblique.LandOnEnd()),
                   exec = exec)
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2] = initial(Oblique.cellCentroid(grid, c))
  end
  return integ
end

vbOwned(grid) = [c for c = 1:grid.nCells if Oblique.isOwned(grid, c)]

vbMomentum(integ) = ntuple(k -> sum(integ.U[c, k] * Oblique.cellVolume(integ.grid, c)
                                    for c in vbOwned(integ.grid)), 2)

vbError(integ, t) = sum((abs(integ.U[c, 1] - vbExact(Oblique.cellCentroid(integ.grid, c), t)[1]) +
                         abs(integ.U[c, 2] - vbExact(Oblique.cellCentroid(integ.grid, c), t)[2])) *
                        Oblique.cellVolume(integ.grid, c) for c in vbOwned(integ.grid))

@asfunction @testset "the vector Burgers equation" begin
  T = 0.15       # the characteristics cross at about t = 0.8

  @testset "a uniform state is steady in every face frame" begin
    # A cut mesh's wall faces have arbitrary normals, so their frames are
    # rotations rather than swaps. Round-off, not zero: fluxFaceToCell!
    # multiplies by the aperture first.
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5], 0.23); names = :body)
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.Zerograd())
    end
    integ = vbRun(grid; initial = x -> (0.6, -0.3),
                  problem = vectorBurgersProblem(reconstruction = Oblique.BarthJespersen(),
                                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    Oblique.solve!(integ, 0.3)
    own = vbOwned(grid)
    @test maximum(abs.(integ.U[own, 1] .- 0.6)) < 1.0e-13
    @test maximum(abs.(integ.U[own, 2] .+ 0.3)) < 1.0e-13
    @test integ.step > 10
  end

  @testset "a velocity along one axis is Burgers' equation" begin
    # With u = u(x) and v = 0 the faces across y carry equal fluxes and the
    # faces across x carry no v, so v stays zero and every row alike, bit for
    # bit, and u is one-dimensional Burgers.
    grid  = Oblique.CartesianGrid([64, 4], [0.0, 0.0], [1.0, 0.0625]; periodic = (true, true))
    u0(x) = 0.5 + 0.2 * sin(2pi * x)
    integ = vbRun(grid; initial = x -> (u0(x[1]), 0.0))
    Oblique.solve!(integ, 0.3)
    own = vbOwned(grid)
    @test all(integ.U[own, 2] .=== 0.0)
    row = Dict(Oblique.cellCentroid(grid, c)[1] => integ.U[c, 1] for c in own)
    @test all(integ.U[c, 1] === row[Oblique.cellCentroid(grid, c)[1]] for c in own)
    exact(x) = (u = u0(x); for _ = 1:200; u = u0(x - 0.3u); end; u)
    @test maximum(abs(integ.U[c, 1] - exact(Oblique.cellCentroid(grid, c)[1]))
                  for c in own) < 3.0e-3      # measured 2.2e-3
  end

  @testset "second order before the shocks, momentum conserved" begin
    # On a periodic box each component is conserved, and the gradient of a
    # periodic potential has a zero mean, so the total stays zero.
    errors = map((32, 64)) do n
      grid  = Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
      integ = vbRun(grid)
      Oblique.solve!(integ, T)
      @test maximum(abs, vbMomentum(integ)) < 1.0e-15
      vbError(integ, T)
    end
    @test errors[2] < 2.0e-4                  # measured 1.75e-4
    @test log2(errors[1] / errors[2]) > 1.9    # measured 2.00
  end

  @testset "its signature names it" begin
    grid  = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
    integ = vbRun(grid)
    @test startswith(Oblique.equationSignature(integ), "VectorBurgers; dim 2; float Float64")
    @test occursin("flux RusanovFlux", Oblique.equationSignature(integ))
  end

  @testset "its loop bodies could run on a device, in Float32" begin
    checked = Oblique.CheckedExec()
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(grid, Oblique.Sphere([0.62, 0.52], 0.1); names = :body)
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.Zerograd())
    end
    integ = vbRun(grid; exec = checked, T = Float32,
                  problem = vectorBurgersProblem(reconstruction = Oblique.BarthJespersen(),
                                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    Oblique.solve!(integ, 0.02)
    rep = checked.report
    @test eltype(integ.U) === Float32
    @test Oblique.nKernels(rep) > 10
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end
