# The algebraic multigrid's hierarchy: the first level is the pressure operator
# with its ghost rows eliminated, each coarser level the one above summed over
# its aggregates, and a step re-weights every level from the operator's
# coefficients without building anything.

mgPhysics() = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01)

mgCoefficient(grid; phase = 0.0) =
  [1.0 + 0.5 * sin(3.0 * Oblique.faceCentroid(grid, f)[1] + 2.0 * Oblique.faceCentroid(grid, f)[2] + phase)
   for f = 1:Oblique.nComputedFaces(grid)]

function mgSkewed(n)
  vc = zeros(n + 1, n + 1, 2)
  for i = 1:n+1, j = 1:n+1
    xi, eta = (i - 1) / n, (j - 1) / n
    vc[i, j, 1] = xi + 0.05 * sin(pi * xi) * sin(2pi * eta)
    vc[i, j, 2] = eta + 0.05 * sin(pi * eta) * sin(2pi * xi)
  end
  return Oblique.UnstructGrid(vc)
end

mgWalls!(grid) = (for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.NoSlipWall()); end; grid)

function mgOpen!(grid; body = nothing)
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(grid, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
  body === nothing || Oblique.setBC!(grid, body, Oblique.NoSlipWall())
  return grid
end

# Four meshes: a box open at its ends, a tree graded to its walls and a skewed
# unstructured grid closed all round, whose pressure is pinned at one cell, and
# a cut cylinder, whose wall ghosts can serve two faces.
function mgGrids()
  body = Oblique.Sphere([0.7, 1.0], 0.2)
  cut  = Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = 5, maxLevel = 6,
                        refine = (x, l) -> abs(Oblique.signedDistance(body, x, 0.0)) < 0.25)
  Oblique.embedBoundary!(cut, body; names = :body, redistribute = false)
  return (("box", mgOpen!(Oblique.CartesianGrid([40, 32], [0.0, 0.0], [1.25, 1.0]))),
          ("graded tree",
           mgWalls!(Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5, maxLevel = 6,
                                   refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.1))),
          ("skewed unstructured", mgWalls!(mgSkewed(32))),
          ("cut cylinder", mgOpen!(cut; body = :body)))
end

mgOperator(grid; phase = 0.0) =
  Oblique.PressureOperator(mgPhysics(), Oblique.SerialExec(), grid, 3;
                       coef = mgCoefficient(grid; phase = phase), faceGradient = Oblique.Corrected())

mgProlongation(parent) = sparse(1:length(parent), parent, ones(length(parent)))

relativeTo(A, B) = maximum(abs, A - B) / maximum(abs, B)

# The first level is the Schur complement of the assembled operator's ghost
# rows, 'A_II - A_IG D_G^-1 A_GI', and each next level 'P' A P' of the one above,
# both to round-off, on every mesh. The levels coarsen by about four, down to
# the size asked for. Where no condition fixes the pressure, a constant is in
# every level's null space but in the pinned cell's row, which stays an
# aggregate of its own at every level.
@asfunction @testset "The hierarchy: the ghost rows eliminated, the levels Galerkin's" begin
  for (label, grid) in mgGrids()
    @testset "$label" begin
      op = mgOperator(grid)
      h  = Oblique.amgHierarchy(op; coarsest = 40)
      A  = Oblique.assembleOperator(op)
      I, G = h.cells, h.ghosts.cell
      @test A[G, G] == spdiagm(0 => diag(A)[G])
      S = A[I, I] - A[I, G] * spdiagm(0 => 1 ./ diag(A)[G]) * A[G, I]
      @test relativeTo(Oblique.levelMatrix(h.levels[1]), S) <= 1e-13

      for k = 1 : length(h.levels) - 1
        P = mgProlongation(h.levels[k].parent)
        @test relativeTo(Oblique.levelMatrix(h.levels[k+1]),
                         sparse(transpose(P)) * Oblique.levelMatrix(h.levels[k]) * P) <= 1e-13
      end
      sizes = [Oblique.nLevelRows(l) for l in h.levels]
      @test length(sizes) >= 4 && sizes[end] <= 40
      @test all(3.0 <= sizes[k] / sizes[k+1] <= 4.5 for k = 1 : length(sizes) - 2)
      @test isempty(h.levels[end].parent)

      if op.reference > 0
        r = findfirst(==(op.reference), I)
        for l in h.levels
          M   = Oblique.levelMatrix(l)
          rs  = M * ones(size(M, 1))
          @test maximum(abs(rs[i]) for i in eachindex(rs) if i != r) <=
                1e-13 * maximum(abs, nonzeros(M))
          @test rs[r] == 1.0
          isempty(l.parent) && break
          @test count(==(l.parent[r]), l.parent) == 1
          r = l.parent[r]
        end
      end
    end
  end
end

# Building a hierarchy costs what the mesh does: its allocations at 128^2 are
# about four times those at 64^2, where a quadratic step would make them
# sixteen.
@asfunction @testset "The hierarchy's build grows with the mesh" begin
  function built(n)
    g  = mgOpen!(Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]))
    op = mgOperator(g)
    Oblique.amgHierarchy(op)
    return @allocated Oblique.amgHierarchy(op)
  end
  @test built(128) <= 6 * built(64)
end

# A step re-weights the hierarchy from the operator's new coefficients: every
# level's values are a fresh hierarchy's bit for bit, the aggregates, which the
# geometry decides, do not move, and nothing is allocated.
@asfunction @testset "The hierarchy re-weighted: a fresh build's, allocating nothing" begin
  for (label, grid) in mgGrids()
    @testset "$label" begin
      op = mgOperator(grid)
      h  = Oblique.amgHierarchy(op)
      Oblique.reweight!(op, mgCoefficient(grid; phase = 1.3))
      Oblique.reweightHierarchy!(h, op)
      @test allocOf(() -> Oblique.reweightHierarchy!(h, op)) == 0
      fresh = Oblique.amgHierarchy(op)
      @test length(fresh.levels) == length(h.levels)
      @test all(a.nzval == b.nzval && a.parent == b.parent && a.colval == b.colval
                for (a, b) in zip(h.levels, fresh.levels))
      @test h.levels[1].nzval != Oblique.amgHierarchy(mgOperator(grid)).levels[1].nzval
    end
  end
end

# The rows are matched in the order of their keys, ties going to the lower key,
# and the aggregates are numbered in that order: the same matrix with its rows
# and keys permuted gives each row the same aggregate.
@asfunction @testset "Pairwise matching does not depend on the numbering" begin
  _, grid = mgGrids()[2]
  op = mgOperator(grid)
  h  = Oblique.amgHierarchy(op)
  M  = Oblique.levelMatrix(h.levels[1])
  keys = Oblique.aggregationKeys(op)[h.cells]
  csr(A) = (T = sparse(transpose(A)); (T.colptr, T.rowval, T.nzval))
  parent, n = Oblique.pairwiseMatching(csr(M)..., keys)
  @test maximum(count(==(a), parent) for a = 1:n) == 2
  for seed = 1:3
    p = sortperm([mod(7919 * i + 104729 * seed, 1_000_003) for i = 1:size(M, 1)])
    permuted, np = Oblique.pairwiseMatching(csr(M[p, p])..., keys[p])
    @test np == n && permuted == parent[p]
  end
end

# A system with a known answer on the operator's rows.
function mgSystem(op)
  A    = Oblique.assembleOperator(op)
  rows = collect(Oblique.rowsOf(op))
  xt   = zeros(size(A, 1))
  for c in rows
    xt[c] = sin(0.3 * c) + 0.1 * cos(1.7 * c)
  end
  b = zeros(size(A, 1))
  b[rows] .= (A * xt)[rows]
  return A, rows, xt, b
end

mgRelative(A, x, b, rows) = maximum(abs, (A * x - b)[rows]) / maximum(abs, b[rows])

# One V- or W-cycle preconditions 'BiCGStab' to a tolerance in about ten
# iterations on every mesh, where 'Jacobi' takes over a hundred, its ghost rows
# recovered exactly from their relations, and a smoother may be any solver
# that relaxes a level's matrix. Without the scaled coarse correction it takes
# about half as many again.
@asfunction @testset "AggregationAMG preconditions BiCGStab" begin
  for (label, grid) in mgGrids()
    @testset "$label" begin
      op = mgOperator(grid)
      A, rows, xt, b = mgSystem(op)
      ws = Oblique.Workspace(60 * size(A, 1))
      function iterations(pre)
        k = Oblique.BiCGStab(preconditioner = pre, tol = 1e-10, maxIter = 2000)
        x = zeros(size(A, 1))
        Oblique.solve!(x, k, Oblique.init(k), op, b, ws)
        @test mgRelative(A, x, b, rows) <= 1e-9
        @test maximum(abs(x[c] - xt[c]) for c in rows) <= 1e-6 * maximum(abs, xt)
        return Oblique.solverIterations(op)
      end
      v = iterations(Oblique.AggregationAMG(coarsest = 40))
      w = iterations(Oblique.AggregationAMG(cycle = Oblique.WCycle(), coarsest = 40))
      g = iterations(Oblique.AggregationAMG(smoother = Oblique.GaussSeidel(symmetric = true), coarsest = 40))
      u = iterations(Oblique.AggregationAMG(coarseCorrection = 1.0, coarsest = 40))
      j = iterations(Oblique.Jacobi())
      @test v <= 15 && w <= v && g <= 15
      @test u > v
      @test j >= 10 * v
    end
  end
end

# The iterations hold as the mesh is refined, where 'Jacobi''s grow.
@asfunction @testset "AggregationAMG's iterations hold as the mesh is refined" begin
  counts = Dict{String,Vector{Int}}("amg" => Int[], "jacobi" => Int[])
  for n in (32, 64, 128)
    grid = mgOpen!(Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]))
    op   = mgOperator(grid)
    A, rows, xt, b = mgSystem(op)
    ws = Oblique.Workspace(60 * size(A, 1))
    for (name, pre) in (("amg", Oblique.AggregationAMG()), ("jacobi", Oblique.Jacobi()))
      k = Oblique.BiCGStab(preconditioner = pre, tol = 1e-10, maxIter = 5000)
      x = zeros(size(A, 1))
      Oblique.solve!(x, k, Oblique.init(k), op, b, ws)
      push!(counts[name], Oblique.solverIterations(op))
    end
  end
  @test maximum(counts["amg"]) <= 12 && maximum(counts["amg"]) <= 1.5 * minimum(counts["amg"])
  @test counts["jacobi"][end] >= 2 * counts["jacobi"][1]
end

# Alone, a fixed number of cycles is a stationary iteration: unscaled, or as a
# W-cycle, it converges on every mesh at a rate a cycle well below one. A
# V-cycle's scaled correction can exceed what its smoother damps, and alone it
# diverged on the graded tree and the skewed grid.
@asfunction @testset "AggregationAMG alone: a stationary iteration" begin
  for (label, grid) in mgGrids()
    @testset "$label" begin
      op = mgOperator(grid)
      A, rows, xt, b = mgSystem(op)
      ws = Oblique.Workspace(60 * size(A, 1))
      for (s, bound) in ((Oblique.AggregationAMG(coarseCorrection = 1.0, coarsest = 40), 0.9),
                         (Oblique.AggregationAMG(cycle = Oblique.WCycle(), coarsest = 40), 0.7))
        cache, x = Oblique.init(s), zeros(size(A, 1))
        r = Float64[]
        for _ = 1:20
          Oblique.solve!(x, s, cache, op, b, ws)
          push!(r, mgRelative(A, x, b, rows))
        end
        @test (r[20] / r[10])^(1 / 10) <= bound
      end
      s = Oblique.AggregationAMG(coarseCorrection = 1.0, cycles = 40, coarsest = 40)
      x = zeros(size(A, 1))
      Oblique.solve!(x, s, Oblique.init(s), op, b, ws)
      @test Oblique.solverIterations(s) == 40
      @test mgRelative(A, x, b, rows) <= 1e-2
    end
  end
end

# The solver's cache follows its operator: a new step's coefficients re-weight
# the hierarchy once the cache is invalidated, and a new operator builds one;
# either way the answer is the new system's. A solve after the first allocates
# what does not grow with the mesh. A device runs every loop of a cycle, and
# refuses only a smoother that is host code.
@asfunction @testset "AggregationAMG follows its operator" begin
  _, grid = mgGrids()[2]
  op = mgOperator(grid)
  s  = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(coarsest = 40), tol = 1e-11)
  cache = Oblique.init(s)
  ws = Oblique.Workspace(60 * grid.nCells)
  A, rows, xt, b = mgSystem(op)
  x = zeros(grid.nCells)
  Oblique.solve!(x, s, cache, op, b, ws)
  h = cache.preconditioner.hierarchy

  Oblique.reweight!(op, mgCoefficient(grid; phase = 0.7))
  Oblique.invalidate!(cache)
  A2, _, xt2, b2 = mgSystem(op)
  fill!(x, 0.0)
  Oblique.solve!(x, s, cache, op, b2, ws)
  @test cache.preconditioner.hierarchy === h
  @test maximum(abs(x[c] - xt2[c]) for c in rows) <= 1e-7 * maximum(abs, xt2)

  other = mgOperator(grid; phase = 0.7)
  fill!(x, 0.0)
  Oblique.solve!(x, s, cache, other, b2, ws)
  @test cache.preconditioner.hierarchy !== h
  @test maximum(abs(x[c] - xt2[c]) for c in rows) <= 1e-7 * maximum(abs, xt2)

  function bytes(n)
    g  = mgOpen!(Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]))
    o  = mgOperator(g)
    bb = mgSystem(o)[4]
    p  = Oblique.AggregationAMG()
    c  = Oblique.init(p)
    w  = Oblique.Workspace(60 * g.nCells)
    y  = zeros(g.nCells)
    Oblique.solve!(y, p, c, o, bb, w)
    return allocOf(() -> Oblique.solve!(y, p, c, o, bb, w))
  end
  small, large = bytes(32), bytes(96)
  @test small == large <= 4096
  @test Oblique.deviceRefusal(Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG())) === nothing
  @test occursin("GaussSeidel",
                 Oblique.deviceRefusal(Oblique.AggregationAMG(smoother = Oblique.GaussSeidel())))
end

# PISO with its pressure solved by 'BiCGStab' and the multigrid, a V- or a
# W-cycle, or by conjugate gradients and the multigrid on the eliminated
# system, takes the steps 'DirectLU' takes, to the solve's tolerance: a lid
# cavity on a tree graded to its walls, its pressure pinned at one cell, and a
# stream past a cut cylinder, both under the corrected face gradient. A
# pressure solve takes about ten iterations, conjugate gradients' about
# twice as many, which precondition once an iteration where 'BiCGStab' does
# twice; and by flexible CG or GCR around the K-cycle.
@asfunction @testset "PISO with a multigrid pressure solve" begin
  problem = Oblique.Problem(mgPhysics(),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               faceGradient = Oblique.Corrected(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  function lidTree()
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5, maxLevel = 6,
                       refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.1)
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, s == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
    end
    return g
  end
  cylinder() = mgGrids()[4][2]
  function run(grid, pressureSolver; stream)
    integ = Oblique.init(problem, Oblique.PISO(pressureSolver = pressureSolver), grid;
                     ws = Oblique.Workspace(200 * grid.nCells), control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0)
    stream && (integ.U[:, 1] .= 1.0)
    Oblique.sync!(integ)
    for _ = 1:5; Oblique.step!(integ); end
    return integ
  end
  krylov(cycle) = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(cycle = cycle), tol = 1e-12,
                               norm = Oblique.ScaledMaxNorm())
  for (label, grid, stream) in (("lid cavity, graded tree", lidTree, false),
                                ("cut cylinder", cylinder, true))
    @testset "$label" begin
      direct = run(grid(), Oblique.DirectLU(); stream = stream)
      own    = Oblique.ownedCells(direct.grid)
      for cycle in (Oblique.VCycle(), Oblique.WCycle())
        amg = run(grid(), krylov(cycle); stream = stream)
        @test maximum(abs, amg.U[own, 1:2] .- direct.U[own, 1:2]) <= 1e-8
        @test Oblique.solverIterations(amg) <= 15
        cg = run(grid(), Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(cycle = cycle),
                                               tol = 1e-12, norm = Oblique.ScaledMaxNorm());
                 stream = stream)
        @test maximum(abs, cg.U[own, 1:2] .- direct.U[own, 1:2]) <= 1e-8
        @test Oblique.solverIterations(cg) <= 30
      end
      kcycle = Oblique.AggregationAMG(cycle = Oblique.KCycle())
      for flexible in (Oblique.FlexibleCG(preconditioner = kcycle, tol = 1e-12, norm = Oblique.ScaledMaxNorm()),
                       Oblique.GCR(preconditioner = kcycle, tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
        f = run(grid(), flexible; stream = stream)
        @test maximum(abs, f.U[own, 1:2] .- direct.U[own, 1:2]) <= 1e-8
        @test Oblique.solverIterations(f) <= 30
      end
    end
  end
end

# ---------------------------------------------------------------------------
# Decomposed: an aggregate never crosses ranks, each level has a halo of its
# own, and the coarsest level is solved whole on every rank.

# The conditions on the groups a piece has.
function mgOpenPiece!(g; body = nothing)
  haskey(g.boundaryGroup, :left)  && Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  haskey(g.boundaryGroup, :right) && Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom)
    haskey(g.boundaryGroup, s) && Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  body === nothing || (haskey(g.boundaryGroup, body) && Oblique.setBC!(g, body, Oblique.NoSlipWall()))
  return g
end

mgField(g, c) = (x = Oblique.cellCentroid(g, c); sin(3.0 * x[1]) + cos(2.0 * x[2]) + 0.3 * x[1] * x[2])

# Level k's rows' keys, the lowest cell identity in each.
function mgLevelKeys(h, op, k)
  keys = Oblique.aggregationKeys(op)[h.cells]
  for j = 2:k
    keys = Oblique.aggregateKeys(keys, h.levels[j-1].parent, Oblique.nLevelRows(h.levels[j]))
  end
  return keys
end

# Level k's entries, each named by its row's key and its column's, which for a
# halo column the level's own exchange brings.
function mgLevelEntries!(D, h, op, k)
  L = h.levels[k]
  v = zeros(L.width)
  v[1 : Oblique.nLevelRows(L)] .= mgLevelKeys(h, op, k)
  Oblique.exchangeOperatorHalo!(L, v, Oblique.Workspace(4 * L.width + 64))
  for i = 1 : Oblique.nLevelRows(L), e = L.rowptr[i] : L.rowptr[i+1] - 1
    key = (Int64(v[i]), Int64(v[L.colval[e]]))
    D[key] = get(D, key, 0.0) + L.nzval[e]
  end
  return D
end

const MG_BODY = Oblique.Sphere([0.7, 1.0], 0.2)
mgCutTree() = Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = 5, maxLevel = 6,
                             refine = (x, l) -> abs(Oblique.signedDistance(MG_BODY, x, 0.0)) < 0.25)
mgGradedTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5, maxLevel = 6,
                                refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.1)

# The pieces of 'mgGrids()''s meshes, built on 'nR' ranks in one process.
function mgDecomposed(label, nR)
  if label == "box"
    dec = Oblique.CartesianDecomposition([40, 32], [0.0, 0.0], [1.25, 1.0]; nRanks = nR,
                                     procs = nR == 4 ? (2, 2) : (nR, 1), haloDepth = 2)
    grids, world = Oblique.loopbackGrids(dec)
    foreach(g -> mgOpenPiece!(g), grids)
  elseif label == "graded tree"
    gg = mgGradedTree()
    grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = 2)
    foreach(mgWalls!, grids)
  elseif label == "skewed unstructured"
    gg = mgSkewed(32)
    grids, world = Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, nR); haloDepth = 2)
    foreach(mgWalls!, grids)
  else
    gg = mgCutTree()
    grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = 2)
    Oblique.lockstep(world) do r
      Oblique.embedBoundary!(grids[r], MG_BODY; names = :body, redistribute = false)
    end
    foreach(g -> mgOpenPiece!(g; body = :body), grids)
  end
  return grids, world
end

# The known field's system on a grid, solved by 'BiCGStab' with the multigrid:
# the iterations, and the error on the owned cells.
function mgSolveFor(g, op)
  A    = Oblique.assembleOperator(op)
  rows = collect(Oblique.rowsOf(op))
  xt   = [mgField(g, c) for c = 1:g.nCells]
  b    = zeros(g.nCells)
  b[rows] .= (A * xt)[rows]
  s = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(coarsest = 40), tol = 1e-10, maxIter = 500)
  x = zeros(g.nCells)
  Oblique.solve!(x, s, Oblique.init(s), op, b, Oblique.Workspace(60 * g.nCells))
  return Oblique.solverIterations(op), maximum(abs(x[c] - xt[c]) for c in Oblique.ownedCells(g))
end

# A decomposed hierarchy is the serial one a rank at a time: every rank builds
# the same number of levels, the first level's rows, each named by its cell and
# its columns by theirs, are the serial level's bit for bit, and each coarser
# level is Galerkin's sum of the one above over every rank's aggregates, to
# round-off. A solve preconditioned by it takes as many iterations as serially,
# where 'BlockLU''s grow with the ranks.
@asfunction @testset "A decomposed hierarchy, a rank at a time" begin
  for (label, nR, serial) in (("box", 4, () -> mgGrids()[1][2]),
                              ("graded tree", 4, () -> mgWalls!(mgGradedTree())),
                              ("skewed unstructured", 3, () -> mgGrids()[3][2]),
                              ("cut cylinder", 3, () -> mgGrids()[4][2]))
    @testset "$label, $nR ranks" begin
      gS = serial()
      oS = mgOperator(gS)
      hS = Oblique.amgHierarchy(oS; coarsest = 40)
      grids, world = mgDecomposed(label, nR)
      ops = Vector{Any}(undef, nR)
      hs  = Vector{Any}(undef, nR)
      Oblique.lockstep(world) do r
        ops[r] = mgOperator(grids[r])
        hs[r]  = Oblique.amgHierarchy(ops[r]; coarsest = 40)
      end
      levels = [length(h.levels) for h in hs]
      @test all(==(levels[1]), levels)

      function entries(k)
        D = Dict{Tuple{Int64,Int64},Float64}()
        Oblique.lockstep(world) do r
          mgLevelEntries!(D, hs[r], ops[r], k)
        end
        return D
      end
      @test entries(1) == mgLevelEntries!(Dict{Tuple{Int64,Int64},Float64}(), hS, oS, 1)
      for k = 1 : levels[1] - 1
        P = Dict{Int64,Int64}()
        for r = 1:nR
          keys = mgLevelKeys(hs[r], ops[r], k)
          next = mgLevelKeys(hs[r], ops[r], k + 1)
          for i in eachindex(keys)
            P[keys[i]] = next[hs[r].levels[k].parent[i]]
          end
        end
        G = Dict{Tuple{Int64,Int64},Float64}()
        for ((rk, ck), v) in entries(k)
          G[(P[rk], P[ck])] = get(G, (P[rk], P[ck]), 0.0) + v
        end
        D = entries(k + 1)
        @test keys(G) == keys(D)
        @test maximum(abs(D[key] - G[key]) for key in keys(D)) <=
              1e-13 * maximum(abs, values(D))
      end

      itS, _ = mgSolveFor(gS, oS)
      results = Vector{Any}(undef, nR)
      Oblique.lockstep(world) do r
        results[r] = mgSolveFor(grids[r], ops[r])
      end
      @test all(res[1] <= itS + 3 for res in results)
      @test all(res[2] <= 1e-7 for res in results)
    end
  end
end

# PISO decomposed, its pressure solved by 'BiCGStab' and the multigrid, with a
# damped Jacobi or a Chebyshev smoother, by conjugate gradients and the
# multigrid, or by flexible CG and the K-cycle with GCR for the momentum, or by
# flexible GMRES and the K-cycle with GMRES for the momentum, takes the serial
# run's steps to the solve's tolerance; solved by
# Chebyshev iteration alone at a fixed degree,
# which reduces nothing but a maximum, it takes them bit for bit. A lid cavity
# on a box and on a tree graded to its walls.
@asfunction @testset "PISO decomposed with a multigrid or Chebyshev pressure solve" begin
  problem = Oblique.Problem(mgPhysics(),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               faceGradient = Oblique.Corrected(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  amg(smoother) = Oblique.PISO(pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(smoother = smoother),
                                                         tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
  schemes = (("multigrid", amg(Oblique.Jacobi(nSweeps = 2, omega = 0.7)), 1e-8),
             ("multigrid, Chebyshev smoother", amg(Oblique.Chebyshev()), 1e-8),
             ("conjugate gradients, multigrid",
              Oblique.PISO(pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                              tol = 1e-12, norm = Oblique.ScaledMaxNorm())),
              1e-8),
             ("multigrid momentum",
              Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-12,
                                                     norm = Oblique.ScaledMaxNorm()),
                       pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                              tol = 1e-12, norm = Oblique.ScaledMaxNorm())),
              1e-8),
             ("GMRES momentum, flexible GMRES and the K-cycle",
              Oblique.PISO(momentumSolver = Oblique.GMRES(preconditioner = Oblique.Jacobi(), tol = 1e-12,
                                                  norm = Oblique.ScaledMaxNorm(),
                                                  orthogonalisation = Oblique.ClassicalGramSchmidt2()),
                       pressureSolver = Oblique.FlexibleGMRES(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                          tol = 1e-12, norm = Oblique.ScaledMaxNorm())),
              1e-8),
             ("GCR momentum, flexible CG and the K-cycle",
              Oblique.PISO(momentumSolver = Oblique.GCR(preconditioner = Oblique.Jacobi(), tol = 1e-12,
                                                norm = Oblique.ScaledMaxNorm()),
                       pressureSolver = Oblique.FlexibleCG(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                       tol = 1e-12, norm = Oblique.ScaledMaxNorm())),
              1e-8),
             ("Chebyshev alone", Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                                          pressureSolver = Oblique.Chebyshev(degree = 40, ratio = 400)), 0.0))
  depth = Oblique.haloDepth(problem, schemes[1][2])
  function cavity(g, scheme)
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, s == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
    end
    integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * g.nCells),
                     control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0)
    return integ
  end
  function march!(integ)
    Oblique.sync!(integ)
    for _ = 1:5
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
    return integ
  end
  boxPieces() = Oblique.loopbackGrids(Oblique.CartesianDecomposition([24, 24], [0.0, 0.0], [1.0, 1.0];
                                                             nRanks = 4, procs = (2, 2),
                                                             haloDepth = depth))
  treePieces() = (gg = mgGradedTree();
                  Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 4); haloDepth = depth))
  for (label, serial, pieces) in (("box", () -> Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]),
                                   boxPieces),
                                  ("graded tree", mgGradedTree, treePieces)),
      (name, scheme, tol) in schemes
    @testset "$label, $name" begin
      s   = march!(cavity(serial(), scheme))
      ref = Dict(Oblique.domainCellId(s.grid, c) => s.U[c, :] for c in Oblique.ownedCells(s.grid))
      grids, world = pieces()
      integs = [cavity(g, scheme) for g in grids]
      Oblique.lockstep(world) do r
        march!(integs[r])
      end
      worst = maximum(maximum(abs, integs[r].U[c, :] .- ref[Oblique.domainCellId(g, c)])
                      for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
      @test worst <= tol
      tol == 0.0 && @test all(integ.t == s.t for integ in integs)
    end
  end
end

# ---------------------------------------------------------------------------
# On a device: the hierarchy is built on the host and kept where the backend
# reads it, its values in the state's float type, and every loop of a
# re-weighting and a cycle is a loop form.

# PISO with a multigrid pressure solve, as 'BiCGStab''s preconditioner and alone
# at a fixed number of W-cycles, with Chebyshev iteration as its smoother and
# alone, with conjugate gradients on the eliminated system, with flexible CG
# and the K-cycle beside GCR for the momentum, with GMRES both ways, and with
# the multigrid for the momentum: every loop body is admissible on a device,
# allocates nothing and
# widens no float in 'Float32', on a tree graded to its walls with the
# corrected face gradient and, for the first two, on a cut cylinder, where a
# 'Float32' run also follows the 'Float64' one; the rest run in 'Float32',
# where a widened float would show.
@asfunction @testset "The multigrid: admissible on a device, and in Float32" begin
  problem = Oblique.Problem(mgPhysics(),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               faceGradient = Oblique.Corrected(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  function lidTree()
    g = mgGradedTree()
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, s == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
    end
    return g
  end
  schemes = (Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-5,
                                                     norm = Oblique.ScaledMaxNorm()),
                      pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                     tol = 1e-5, norm = Oblique.ScaledMaxNorm())),
             Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                      pressureSolver = Oblique.AggregationAMG(cycle = Oblique.WCycle(), cycles = 6)),
             Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                      pressureSolver = Oblique.AggregationAMG(smoother = Oblique.Chebyshev(),
                                                          cycle = Oblique.WCycle(), cycles = 6)),
             Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                      pressureSolver = Oblique.Chebyshev(degree = 40, ratio = 400)),
             Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                      pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(smoother = Oblique.Chebyshev()),
                                                             tol = 1e-5, norm = Oblique.ScaledMaxNorm())),
             Oblique.PISO(momentumSolver = Oblique.GCR(preconditioner = Oblique.Jacobi(), tol = 1e-5,
                                               norm = Oblique.ScaledMaxNorm()),
                      pressureSolver = Oblique.FlexibleCG(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                      tol = 1e-5, norm = Oblique.ScaledMaxNorm())),
             Oblique.PISO(momentumSolver = Oblique.GMRES(preconditioner = Oblique.Jacobi(), tol = 1e-5,
                                                 norm = Oblique.ScaledMaxNorm(),
                                                 orthogonalisation = Oblique.ClassicalGramSchmidt2()),
                      pressureSolver = Oblique.FlexibleGMRES(preconditioner = Oblique.AggregationAMG(),
                                                         tol = 1e-5, norm = Oblique.ScaledMaxNorm())),
             Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-5,
                                                    norm = Oblique.ScaledMaxNorm()),
                      pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                             tol = 1e-5, norm = Oblique.ScaledMaxNorm())))
  results = Dict{Tuple{DataType,Int},Vector{Float64}}()
  for T in (Float64, Float32), (k, scheme) in enumerate(schemes)
    T === Float64 && k > 2 && continue
    exec = Oblique.CheckedExec()
    for (grid, stream) in (k <= 2 ? ((lidTree(), false), (mgGrids()[4][2], true)) :
                                    ((lidTree(), false),))
      integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(200 * grid.nCells; T = T),
                       control = Oblique.StepControl(cfl = 1.0), exec = exec)
      fill!(integ.U, 0.0)
      stream && (integ.U[:, 1] .= 1)
      Oblique.sync!(integ)
      for _ = 1:3
        Oblique.step!(integ)
      end
      stream || (results[(T, k)] = Float64.(integ.U[Oblique.ownedCells(grid), 1]))
    end
    rep = exec.report
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  for k = 1:2
    @test maximum(abs, results[(Float32, k)] .- results[(Float64, k)]) < 1e-3
  end
end

# ---------------------------------------------------------------------------
# Chebyshev iteration: a polynomial in the Jacobi-preconditioned operator over
# an interval of its spectrum, its upper end Gershgorin's.

# Gershgorin's bound is at or above the largest real part of an eigenvalue of
# D^-1 M, for the pressure operator with its ghost rows and for every level of
# its hierarchy, on every mesh. On a symmetric level, the eliminated system of
# a box open at one end, a degree-k iteration from any guess reduces the error
# in the energy norm by no more than 1/T_k((b + a)/(b - a)) over the interval
# [a, b] that holds the spectrum, and by about that much: with the exact bounds,
# and with Gershgorin's in place of the upper one.
@asfunction @testset "Chebyshev: Gershgorin's bound, and the convergence its bounds predict" begin
  for (label, grid) in mgGrids()
    @testset "$label" begin
      op   = mgOperator(grid)
      rows = collect(Oblique.rowsOf(op))
      A    = Matrix(Oblique.assembleOperator(op)[rows, rows])
      @test maximum(real, eigvals(Diagonal(1 ./ diag(A)) * A)) <= Oblique.gershgorinBound(op) * (1 + 1e-12)
      h = Oblique.amgHierarchy(op; coarsest = 40)
      for L in h.levels
        M = Matrix(Oblique.levelMatrix(L))
        @test maximum(real, eigvals(Diagonal(1 ./ diag(M)) * M)) <= Oblique.gershgorinBound(L) * (1 + 1e-12)
      end
    end
  end

  op = mgOperator(mgGrids()[1][2])
  L  = Oblique.amgHierarchy(op; coarsest = 40).levels[1]
  M  = Matrix(Oblique.levelMatrix(L))
  @test M == M'
  Dh = Diagonal(1 ./ sqrt.(diag(M)))
  ev = eigvals(Symmetric(Dh * M * Dh))
  lo, hi = minimum(ev), maximum(ev)
  energy(x) = sqrt(dot(x, M * x))
  x0 = [sin(7.0 * i) + cos(3.0 * i^2) for i = 1:L.width]
  b  = zeros(L.width)
  ws = Oblique.Workspace(8 * L.width)
  for (upper, ratio) in ((hi, hi / lo), (Oblique.gershgorinBound(L), Oblique.gershgorinBound(L) / lo)),
      degree in (5, 10, 20, 40)
    s = Oblique.Chebyshev(degree = degree, upper = upper, ratio = ratio)
    x = copy(x0)
    Oblique.solve!(x, s, Oblique.init(s), L, b, ws)
    predicted = 1 / cosh(degree * acosh((upper + upper / ratio) / (upper - upper / ratio)))
    reduction = energy(x) / energy(x0)
    @test reduction <= predicted * (1 + 1e-8)
    @test reduction >= predicted / 4
  end
end

# The solver keeps its bound for the operator it was given until it is
# invalidated or handed another, as every cached solver does; a number given
# as the upper bound is used as it is, and a bound that is not one is refused.
@asfunction @testset "Chebyshev follows its operator" begin
  g  = mgGrids()[1][2]
  op = mgOperator(g)
  s  = Oblique.Chebyshev()
  c  = Oblique.init(s)
  x, b, ws = zeros(g.nCells), ones(g.nCells), Oblique.Workspace(8 * g.nCells)
  Oblique.solve!(x, s, c, op, b, ws)
  @test c.upper == Oblique.gershgorinBound(op) && c.operator === op
  other = mgOperator(g; phase = 1.0)
  Oblique.solve!(x, s, c, other, b, ws)
  @test c.operator === other && c.upper == Oblique.gershgorinBound(other)
  Oblique.invalidate!(c)
  @test !c.current
  fixed = Oblique.Chebyshev(upper = 2.5)
  cf = Oblique.init(fixed)
  Oblique.solve!(x, fixed, cf, op, b, ws)
  @test cf.upper == 2.5
  @test_throws ErrorException Oblique.Chebyshev(ratio = 1.0)
  @test_throws ErrorException Oblique.Chebyshev(degree = 0)
  @test_throws ErrorException Oblique.Chebyshev(upper = -1.0)
  @test Oblique.deviceRefusal(s) === nothing && Oblique.appliesGivenOperator(s)
end

# ---------------------------------------------------------------------------
# Conjugate gradients on the eliminated system.

# Conjugate gradients solve the pressure equation with its ghost rows
# eliminated, its first level the multigrid's own when that preconditions it,
# and recover the ghosts after: on every mesh and with every symmetric
# preconditioner the answer is the known field to the tolerance, its ghost
# rows hold, and a right-hand side zero but for its ghost rows gives the
# ghosts alone. With the multigrid it takes a third or less of the iterations
# it takes with a polynomial, and these fewer than with none.
@asfunction @testset "ConjugateGradient on the eliminated system" begin
  for (label, grid) in mgGrids()
    @testset "$label" begin
      op   = mgOperator(grid)
      A    = Oblique.assembleOperator(op)
      rows = collect(Oblique.rowsOf(op))
      xt   = [mgField(grid, c) for c = 1:grid.nCells]
      b    = zeros(grid.nCells)
      b[rows] .= (A * xt)[rows]
      its  = Dict{String,Int}()
      for (name, pre) in (("none", Oblique.NoPreconditioner()), ("Jacobi", Oblique.Jacobi()),
                          ("Chebyshev", Oblique.Chebyshev(degree = 4)),
                          ("Gauss-Seidel", Oblique.GaussSeidel(symmetric = true)),
                          ("multigrid", Oblique.AggregationAMG()),
                          ("multigrid W", Oblique.AggregationAMG(cycle = Oblique.WCycle())),
                          ("multigrid, Chebyshev", Oblique.AggregationAMG(smoother = Oblique.Chebyshev())))
        s = Oblique.ConjugateGradient(preconditioner = pre, tol = 1e-11, maxIter = 3000)
        x = zeros(grid.nCells)
        Oblique.solve!(x, s, Oblique.init(s), op, b, Oblique.Workspace(60 * grid.nCells))
        its[name] = Oblique.solverIterations(op)
        @test maximum(abs(x[c] - xt[c]) for c in Oblique.ownedCells(grid)) <= 1e-7
        @test maximum(abs, (A * x - b)[rows]) <= 1e-9 * maximum(abs, b)
      end
      @test its["multigrid"] <= 25 && its["multigrid W"] <= 25
      @test 3 * its["multigrid"] <= its["Chebyshev"] < its["none"]

      g0 = zeros(grid.nCells)
      for c in rows
        Oblique.isOwned(grid, c) || (g0[c] = b[c])
      end
      s = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(), tol = 1e-11)
      x = fill(1.0, grid.nCells)
      Oblique.solve!(x, s, Oblique.init(s), op, g0, Oblique.Workspace(60 * grid.nCells))
      @test maximum(abs, (A * x - g0)[rows]) <= 1e-9 * max(1.0, maximum(abs, g0))
    end
  end
end

# Conjugate gradients refuse what would make them something else: a
# preconditioner that is not symmetric, a forward Gauss-Seidel sweep, a Krylov
# method or a factorisation, as given or as the multigrid's smoother, by name
# when built; and a system that is not symmetric once its ghost rows are
# eliminated, the momentum's and implicit diffusion's, by name at its solve.
@asfunction @testset "ConjugateGradient refuses what is not symmetric" begin
  for pre in (Oblique.GaussSeidel(), Oblique.BiCGStab(), Oblique.DirectLU(),
              Oblique.AggregationAMG(smoother = Oblique.GaussSeidel()))
    @test_throws ErrorException Oblique.ConjugateGradient(preconditioner = pre)
  end
  for pre in (Oblique.GaussSeidel(symmetric = true), Oblique.Chebyshev(), Oblique.Jacobi(nSweeps = 3),
              Oblique.AggregationAMG(smoother = Oblique.GaussSeidel(symmetric = true)))
    @test Oblique.ConjugateGradient(preconditioner = pre) isa Oblique.ConjugateGradient
  end
  @test Oblique.deviceRefusal(Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG())) === nothing
  @test Oblique.deviceRefusal(Oblique.ConjugateGradient(preconditioner = Oblique.GaussSeidel(symmetric = true))) !== nothing

  problem = Oblique.Problem(mgPhysics(), Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, s == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
  end
  integ = Oblique.init(problem, Oblique.PISO(momentumSolver = Oblique.ConjugateGradient(), pressureSolver = Oblique.Jacobi()),
                   g; ws = Oblique.Workspace(200 * g.nCells), control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  err = try Oblique.step!(integ); nothing catch e; e end
  @test err isa ErrorException && occursin("ConvectionDiffusionOperator", err.msg)

  d = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  for s in keys(d.boundaryGroup); Oblique.setBC!(d, s, Oblique.FixedValue(1.0)); end
  heat = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)), Oblique.DiffusionFV())
  integ = Oblique.init(heat, Oblique.ImplicitEuler(Oblique.ConjugateGradient()), d;
                   ws = Oblique.Workspace(200 * d.nCells), control = Oblique.StepControl(fo = 5.0))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  err = try Oblique.step!(integ); nothing catch e; e end
  @test err isa ErrorException && occursin("DiffusionOperator", err.msg)
end

# A breakdown says which coefficient broke and what it was: conjugate gradients
# and their flexible form on a negative definite pressure operator meet
# (p, A p) < 0 at their first iteration.
@asfunction @testset "A breakdown names the coefficient that broke" begin
  g = mgOpen!(Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0]))
  op = Oblique.PressureOperator(mgPhysics(), Oblique.SerialExec(), g, 3; coef = fill(-1.0, Oblique.nComputedFaces(g)))
  b  = [sin(2.0 * c) for c = 1:g.nCells]
  for s in (Oblique.ConjugateGradient(preconditioner = Oblique.Jacobi()), Oblique.FlexibleCG(preconditioner = Oblique.Jacobi()))
    err = try
      Oblique.solve!(zeros(g.nCells), s, Oblique.init(s), op, b, Oblique.Workspace(40 * g.nCells)); nothing
    catch e
      e
    end
    @test err isa ErrorException && occursin("broke down at iteration 1", err.msg) &&
          occursin("(p, A p) is -", err.msg)
  end
end

# The cache keeps the eliminated system it built for the operator it was
# given, re-weights it once invalidated, so a re-weighted solve is a fresh
# cache's bit for bit, and builds another for another operator; with the
# multigrid it takes the multigrid's hierarchy and builds none of its own.
@asfunction @testset "ConjugateGradient follows its operator" begin
  g  = mgGrids()[2][2]
  op = mgOperator(g)
  b  = [Oblique.isOwned(g, c) ? sin(0.3 * c) : 0.0 for c = 1:g.nCells]
  ws = Oblique.Workspace(60 * g.nCells)
  s  = Oblique.ConjugateGradient(preconditioner = Oblique.Jacobi(), tol = 1e-10, maxIter = 3000)
  c  = Oblique.init(s)
  x  = zeros(g.nCells)
  Oblique.solve!(x, s, c, op, b, ws)
  h = c.hierarchy
  @test c.operator === op && length(h.levels) == 1

  Oblique.reweight!(op, mgCoefficient(g; phase = 0.7))
  Oblique.invalidate!(c)
  x .= 0.0
  Oblique.solve!(x, s, c, op, b, ws)
  @test c.hierarchy === h
  fresh = zeros(g.nCells)
  Oblique.solve!(fresh, s, Oblique.init(s), op, b, ws)
  @test x == fresh

  other = mgOperator(g; phase = 1.3)
  Oblique.solve!(x, s, c, other, b, ws)
  @test c.operator === other && c.hierarchy !== h

  amg = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(), tol = 1e-10)
  ca  = Oblique.init(amg)
  Oblique.solve!(x, amg, ca, op, b, ws)
  @test ca.hierarchy === nothing && ca.preconditioner.hierarchy !== nothing
end

# ---------------------------------------------------------------------------
# Flexible methods: flexible CG and GCR, and the K-cycle they make possible.

# Under a fixed symmetric preconditioner flexible CG is conjugate gradients:
# the same iterations and the same answer to the tolerance, on every mesh.
@asfunction @testset "FlexibleCG is conjugate gradients under a fixed preconditioner" begin
  for (label, grid) in mgGrids()
    op   = mgOperator(grid)
    A    = Oblique.assembleOperator(op)
    rows = collect(Oblique.rowsOf(op))
    b    = zeros(grid.nCells)
    b[rows] .= (A * [mgField(grid, c) for c = 1:grid.nCells])[rows]
    answers, its = Vector{Float64}[], Int[]
    for s in (Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(), tol = 1e-11),
              Oblique.FlexibleCG(preconditioner = Oblique.AggregationAMG(), tol = 1e-11))
      x = zeros(grid.nCells)
      Oblique.solve!(x, s, Oblique.init(s), op, b, Oblique.Workspace(60 * grid.nCells))
      push!(answers, x); push!(its, Oblique.solverIterations(op))
    end
    @test abs(its[1] - its[2]) <= 1
    @test maximum(abs, answers[1] .- answers[2]) <= 1e-8
  end
end

# A preconditioner that changes from one iteration to the next, the
# multigrid's K-cycle or an inner Krylov solve to a loose tolerance, leaves the
# flexible methods converging to the known field on every mesh: flexible CG on
# the eliminated system, GCR on the operator with its ghost rows. The methods
# that need a fixed one refuse it by name, and flexible CG refuses one that is
# not symmetric.
@asfunction @testset "Flexible methods under a preconditioner that changes" begin
  kcycle = Oblique.AggregationAMG(cycle = Oblique.KCycle())
  for (label, grid) in mgGrids()
    @testset "$label" begin
      op   = mgOperator(grid)
      A    = Oblique.assembleOperator(op)
      rows = collect(Oblique.rowsOf(op))
      xt   = [mgField(grid, c) for c = 1:grid.nCells]
      b    = zeros(grid.nCells)
      b[rows] .= (A * xt)[rows]
      inner = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-2, maxIter = 2000)
      for s in (Oblique.FlexibleCG(preconditioner = kcycle, tol = 1e-11),
                Oblique.GCR(preconditioner = kcycle, tol = 1e-11),
                Oblique.GCR(preconditioner = inner, tol = 1e-11))
        x = zeros(grid.nCells)
        Oblique.solve!(x, s, Oblique.init(s), op, b, Oblique.Workspace(80 * grid.nCells))
        @test maximum(abs(x[c] - xt[c]) for c in Oblique.ownedCells(grid)) <= 1e-7
        @test Oblique.solverIterations(op) <= (s.preconditioner === inner ? 40 : 25)
      end
    end
  end
  @test !Oblique.linearPreconditioner(kcycle) && Oblique.symmetricPreconditioner(kcycle)
  @test_throws ErrorException Oblique.ConjugateGradient(preconditioner = kcycle)
  @test_throws ErrorException Oblique.BiCGStab(preconditioner = kcycle)
  @test_throws ErrorException Oblique.BiCGStab(preconditioner = Oblique.BiCGStab())
  @test_throws ErrorException Oblique.FlexibleCG(preconditioner = Oblique.GaussSeidel())
  @test Oblique.GCR(preconditioner = Oblique.GaussSeidel()) isa Oblique.GCR
  @test Oblique.deviceRefusal(Oblique.FlexibleCG(preconditioner = kcycle)) === nothing
end

# GCR and GMRES need no symmetry: implicit diffusion with fixed-value walls,
# whose ghost rows make its system unsymmetric, PISO's momentum, and a passive
# scalar carried with it take the steps 'BiCGStab' takes, to the tolerance;
# GCR restarted every few directions or not, GMRES orthogonalising either way,
# restarted every few iterations or not, and flexibly.
@asfunction @testset "GCR and GMRES on systems that are not symmetric" begin
  cgs = Oblique.ClassicalGramSchmidt2()
  unsymmetric(tol, norm; maxIter = 2000) =
    (("GCR", Oblique.GCR(preconditioner = Oblique.Jacobi(), tol = tol, maxIter = maxIter, norm = norm)),
     ("GCR(3)", Oblique.GCR(preconditioner = Oblique.Jacobi(), restart = 3, tol = tol, maxIter = maxIter, norm = norm)),
     ("GMRES", Oblique.GMRES(preconditioner = Oblique.Jacobi(), tol = tol, maxIter = maxIter, norm = norm)),
     ("GMRES, classical twice", Oblique.GMRES(preconditioner = Oblique.Jacobi(), tol = tol, maxIter = maxIter,
                                          norm = norm, orthogonalisation = cgs)),
     ("GMRES(5)", Oblique.GMRES(preconditioner = Oblique.Jacobi(), restart = 5, tol = tol, maxIter = maxIter,
                            norm = norm)),
     ("FlexibleGMRES", Oblique.FlexibleGMRES(preconditioner = Oblique.Jacobi(), tol = tol, maxIter = maxIter,
                                         norm = norm)))
  heat = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                     Oblique.DiffusionFV())
  function heated(solver)
    g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 0.75])
    Oblique.setBC!(g, :left, Oblique.FixedValue(1.0))
    Oblique.setBC!(g, :bottom, Oblique.FixedValue(0.5))
    for side in (:right, :top); Oblique.setBC!(g, side, Oblique.Zerograd()); end
    integ = Oblique.init(heat, Oblique.ImplicitEuler(solver), g; ws = Oblique.Workspace(200 * g.nCells),
                     control = Oblique.StepControl(fo = 5.0))
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    for _ = 1:5; Oblique.step!(integ); end
    return integ
  end
  ref = heated(Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-12))
  own = Oblique.ownedCells(ref.grid)
  for (name, solver) in unsymmetric(1e-12, Oblique.MaxNorm())
    other = heated(solver)
    @test maximum(abs, other.U[own, 1] .- ref.U[own, 1]) <= 1e-9
  end

  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                       passiveScalars = 1, diffusivity = 1e-3),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  iZ = first(Oblique.layout(problem.physics).iZ)
  function cavity(momentum)
    g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, s == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
    end
    integ = Oblique.init(problem, Oblique.PISO(momentumSolver = momentum), g;
                     ws = Oblique.Workspace(260 * g.nCells), control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, iZ] = exp(-20 * ((x[1] - 0.5)^2 + (x[2] - 0.7)^2))
    end
    Oblique.sync!(integ)
    for _ = 1:5; Oblique.step!(integ); end
    return integ
  end
  ref = cavity(Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
  own = Oblique.ownedCells(ref.grid)
  for (name, solver) in unsymmetric(1e-12, Oblique.ScaledMaxNorm())
    other = cavity(solver)
    @test maximum(abs, other.U[own, [1, 2, iZ]] .- ref.U[own, [1, 2, iZ]]) <= 1e-9
  end
end

# GMRES on the pressure operator with its ghost rows: the known field on every
# mesh, the two orthogonalisations alike to an iteration, a short restart
# still converging; the flexible form around the K-cycle and an inner
# 'BiCGStab', which plain GMRES refuses by name, as 'BiCGStab' refuses GMRES.
@asfunction @testset "GMRES and its flexible form" begin
  cgs    = Oblique.ClassicalGramSchmidt2()
  kcycle = Oblique.AggregationAMG(cycle = Oblique.KCycle())
  inner  = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-2, maxIter = 2000)
  for (label, grid) in mgGrids()
    @testset "$label" begin
      op   = mgOperator(grid)
      A    = Oblique.assembleOperator(op)
      rows = collect(Oblique.rowsOf(op))
      xt   = [mgField(grid, c) for c = 1:grid.nCells]
      b    = zeros(grid.nCells)
      b[rows] .= (A * xt)[rows]
      its = Dict{String,Int}()
      for (name, s) in (("modified", Oblique.GMRES(preconditioner = Oblique.AggregationAMG(), tol = 1e-11)),
                        ("classical twice", Oblique.GMRES(preconditioner = Oblique.AggregationAMG(), tol = 1e-11,
                                                      orthogonalisation = cgs)),
                        ("restart 4", Oblique.GMRES(preconditioner = Oblique.AggregationAMG(), restart = 4,
                                                tol = 1e-11, maxIter = 1000)),
                        ("flexible, K-cycle", Oblique.FlexibleGMRES(preconditioner = kcycle, tol = 1e-11)),
                        ("flexible, BiCGStab", Oblique.FlexibleGMRES(preconditioner = inner, tol = 1e-11,
                                                                 orthogonalisation = cgs)))
        x = zeros(grid.nCells)
        Oblique.solve!(x, s, Oblique.init(s), op, b, Oblique.Workspace(120 * grid.nCells))
        its[name] = Oblique.solverIterations(op)
        @test maximum(abs(x[c] - xt[c]) for c in Oblique.ownedCells(grid)) <= 1e-7
        @test maximum(abs, (A * x - b)[rows]) <= 1e-9 * maximum(abs, b)
      end
      @test abs(its["modified"] - its["classical twice"]) <= 1
      @test its["modified"] <= 30
    end
  end
  @test_throws ErrorException Oblique.GMRES(preconditioner = kcycle)
  @test_throws ErrorException Oblique.GMRES(preconditioner = inner)
  @test_throws ErrorException Oblique.BiCGStab(preconditioner = Oblique.GMRES())
  @test Oblique.FlexibleGMRES(preconditioner = kcycle) isa Oblique.FlexibleGMRES
  @test_throws ErrorException Oblique.GMRES(restart = 0)
  @test Oblique.deviceRefusal(Oblique.GMRES(preconditioner = Oblique.GaussSeidel())) !== nothing
  @test Oblique.deviceRefusal(Oblique.FlexibleGMRES(preconditioner = kcycle)) === nothing
end

# ---------------------------------------------------------------------------
# The other operators: implicit diffusion's and the convection-diffusion
# operator of PISO's momentum and scalars, through the same hierarchy.

# A box, a tree, a skewed grid and a cut cylinder with heat conditions: a fixed
# temperature at the left end and on the body, insulated elsewhere.
function mgHeat!(grid)
  for s in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, s, s in (:left, :body) ? Oblique.FixedValue(s === :left ? 1.0 : 0.0) : Oblique.Zerograd())
  end
  return grid
end
mgHeatProblem(fg = Oblique.Uncorrected()) =
  Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
              Oblique.DiffusionFV(faceGradient = fg))

# A volumetric face flux turning about a point, inflow on some sides of every
# box, so the upwinded coefficients differ across the mesh.
function mgSwirl(grid; phase = 0.0)
  [begin
     x = Oblique.faceCentroid(grid, f); n = Oblique.faceNormal(grid, f)
     u = (0.5 - x[2] + phase, x[1] - 0.6)
     (u[1] * n[1] + u[2] * n[2]) * Oblique.faceArea(grid, f)
   end for f = 1:Oblique.nComputedFaces(grid)]
end
mgConvection(grid; form = Oblique.Advective(), phase = 0.0) =
  Oblique.ConvectionDiffusionOperator(mgPhysics(), Oblique.SerialExec(), grid, 1; rho = 1.0, gamma = 0.01,
                                  sigma = 10.0, flux = mgSwirl(grid; phase = phase), form = form)

# On every mesh the first level of the diffusion operator and of the
# convection-diffusion operator, in either form, is its system with the ghost
# rows eliminated, and each coarser level Galerkin's sum of the one above, to
# round-off; the convection-diffusion system is not symmetric, nor the
# diffusion one where the cells' volumes differ. A convection-diffusion hierarchy
# re-weighted for another flux is a fresh build's bit for bit, allocating
# nothing: the aggregates come from the faces' geometry, which the flux does
# not move.
@asfunction @testset "The other operators' hierarchies: eliminated, Galerkin's, re-weighted" begin
  for (label, grid) in mgGrids()
    @testset "$label" begin
      heatGrid = mgHeat!(deepcopy(grid))
      for op in (Oblique.DiffusionOperator(mgHeatProblem(), Oblique.SerialExec(), heatGrid, 1.0, 0.05),
                 mgConvection(grid), mgConvection(grid; form = Oblique.Conservative()))
        h = Oblique.amgHierarchy(op; coarsest = 40)
        A = Oblique.assembleOperator(op)
        I, G = h.cells, h.ghosts.cell
        S = A[I, I] - A[I, G] * spdiagm(0 => 1 ./ diag(A)[G]) * A[G, I]
        L1 = Oblique.levelMatrix(h.levels[1])
        @test relativeTo(L1, S) <= 1e-13
        op isa Oblique.ConvectionDiffusionOperator &&
          @test maximum(abs, L1 - L1') > 1e-8 * maximum(abs, L1)
        for k = 1 : length(h.levels) - 1
          P = mgProlongation(h.levels[k].parent)
          @test relativeTo(Oblique.levelMatrix(h.levels[k+1]),
                           sparse(transpose(P)) * Oblique.levelMatrix(h.levels[k]) * P) <= 1e-13
        end
        @test length(h.levels) >= 4
      end

      op = mgConvection(grid)
      h  = Oblique.amgHierarchy(op)
      Oblique.reweight!(op, 4.0, mgSwirl(grid; phase = 0.3))
      Oblique.reweightHierarchy!(h, op)
      @test allocOf(() -> Oblique.reweightHierarchy!(h, op)) == 0
      fresh = Oblique.amgHierarchy(op)
      @test all(a.nzval == b.nzval && a.parent == b.parent for (a, b) in zip(h.levels, fresh.levels))
    end
  end
end

# The multigrid preconditions the systems that are not symmetric: 'BiCGStab'
# and GMRES around it reach the known field on every mesh, for implicit
# diffusion at a large step and for convection-diffusion, in a third or less of
# the iterations around damped Jacobi, which on the cut cylinder's diffusion
# diverges; and conjugate gradients refuse both.
@asfunction @testset "The multigrid preconditions the systems that are not symmetric" begin
  for (label, grid) in mgGrids()
    @testset "$label" begin
      heatGrid = mgHeat!(deepcopy(grid))
      for (what, op, g) in (("diffusion", Oblique.DiffusionOperator(mgHeatProblem(), Oblique.SerialExec(),
                                                                heatGrid, 1.0, 1.0), heatGrid),
                            ("convection-diffusion", mgConvection(grid), grid))
        xt = [mgField(g, c) for c = 1:g.nCells]
        ws = Oblique.Workspace(120 * g.nCells)
        b  = zeros(g.nCells)
        Oblique.applyOperator!(b, xt, op, ws)
        its = Dict{String,Int}()
        for (name, s) in (("Jacobi", Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-11, maxIter = 3000,
                                                  norm = Oblique.ScaledMaxNorm())),
                          ("BiCGStab", Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-11,
                                                    norm = Oblique.ScaledMaxNorm())),
                          ("GMRES", Oblique.GMRES(preconditioner = Oblique.AggregationAMG(), tol = 1e-11,
                                              norm = Oblique.ScaledMaxNorm())))
          x = zeros(g.nCells)
          if name == "Jacobi"
            its[name] = try
              Oblique.solve!(x, s, Oblique.init(s), op, b, ws); Oblique.solverIterations(op)
            catch
              s.maxIter
            end
            continue
          end
          Oblique.solve!(x, s, Oblique.init(s), op, b, ws)
          its[name] = Oblique.solverIterations(op)
          @test maximum(abs(x[c] - xt[c]) for c in Oblique.ownedCells(g)) <= 1e-7
        end
        @test its["BiCGStab"] <= 16 && 3 * its["BiCGStab"] <= its["Jacobi"]
        @test its["GMRES"] <= 30
        s = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG())
        @test_throws ErrorException Oblique.solve!(zeros(g.nCells), s, Oblique.init(s), op, b, ws)
      end
    end
  end
end

# PISO with its momentum and a passive scalar preconditioned by the multigrid
# takes the steps damped Jacobi does, to the tolerance, on a tree graded to its
# walls and on a cut cylinder; implicit diffusion takes 'DirectLU''s, on a
# tree and with the corrected face gradient. A step's operators are re-weighted
# and its hierarchies with them.
@asfunction @testset "The multigrid for PISO's momentum and for implicit diffusion" begin
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                       passiveScalars = 1, diffusivity = 1e-3),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               faceGradient = Oblique.Corrected(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  iZ = first(Oblique.layout(problem.physics).iZ)
  function lidTree()
    g = mgGradedTree()
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, s == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
    end
    return g
  end
  function run(grid, momentum; stream)
    integ = Oblique.init(problem, Oblique.PISO(momentumSolver = momentum,
                                       pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                                              tol = 1e-12, norm = Oblique.ScaledMaxNorm())),
                     grid; ws = Oblique.Workspace(260 * grid.nCells), control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0)
    stream && (integ.U[:, 1] .= 1.0)
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      integ.U[c, iZ] = exp(-20 * ((x[1] - 0.5)^2 + (x[2] - 0.7)^2))
    end
    Oblique.sync!(integ)
    for _ = 1:4; Oblique.step!(integ); end
    return integ
  end
  function dyedCylinder()
    g = mgGrids()[4][2]
    Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [0.0]))
    return g
  end
  for (label, grid, stream) in (("graded tree", lidTree, false), ("cut cylinder", dyedCylinder, true))
    @testset "$label" begin
      ref = run(grid(), Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-12, maxIter = 2000,
                                     norm = Oblique.ScaledMaxNorm()); stream = stream)
      own = Oblique.ownedCells(ref.grid)
      for momentum in (Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-12,
                                    norm = Oblique.ScaledMaxNorm()),
                       Oblique.GMRES(preconditioner = Oblique.AggregationAMG(), tol = 1e-12,
                                 norm = Oblique.ScaledMaxNorm()))
        amg = run(grid(), momentum; stream = stream)
        @test maximum(abs, amg.U[own, [1, 2, iZ]] .- ref.U[own, [1, 2, iZ]]) <= 1e-8
      end
    end
  end

  function heated(solver, fg)
    g = mgHeat!(mgWalls!(mgGradedTree()))
    integ = Oblique.init(mgHeatProblem(fg), Oblique.ImplicitEuler(solver), g; ws = Oblique.Workspace(200 * g.nCells),
                     control = Oblique.StepControl(fo = 50.0))
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    for _ = 1:3; Oblique.step!(integ); end
    return integ
  end
  for fg in (Oblique.Uncorrected(), Oblique.Corrected())
    ref = heated(fg isa Oblique.Corrected ? Oblique.DirectLU(wide = true) : Oblique.DirectLU(), fg)
    own = Oblique.ownedCells(ref.grid)
    for solver in (Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-12, norm = Oblique.ScaledMaxNorm()),
                   Oblique.GMRES(preconditioner = Oblique.AggregationAMG(), tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
      amg = heated(solver, fg)
      @test maximum(abs, amg.U[own, 1] .- ref.U[own, 1]) <= 1e-9
      @test Oblique.solverIterations(amg) <= 20
    end
  end
end

# A decomposed diffusion hierarchy is the serial one a rank at a time, as the
# pressure's is: every rank builds the same levels, the first level's rows are
# the serial level's bit for bit, and each coarser level is Galerkin's across
# ranks to round-off; implicit diffusion with the multigrid takes the serial
# run's steps to the tolerance. Every loop body of it is admissible on a device
# and widens nothing in 'Float32'.
@asfunction @testset "The diffusion hierarchy decomposed, and on a device" begin
  gS = mgHeat!(mgWalls!(mgGradedTree()))
  oS = Oblique.DiffusionOperator(mgHeatProblem(), Oblique.SerialExec(), gS, 1.0, 0.05)
  hS = Oblique.amgHierarchy(oS; coarsest = 40)
  gg = mgGradedTree()
  grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 4); haloDepth = 2)
  foreach(g -> mgHeat!(mgWalls!(g)), grids)
  ops = Vector{Any}(undef, 4)
  hs  = Vector{Any}(undef, 4)
  Oblique.lockstep(world) do r
    ops[r] = Oblique.DiffusionOperator(mgHeatProblem(), Oblique.SerialExec(), grids[r], 1.0, 0.05)
    hs[r]  = Oblique.amgHierarchy(ops[r]; coarsest = 40)
  end
  @test all(length(h.levels) == length(hs[1].levels) for h in hs)
  D = Dict{Tuple{Int64,Int64},Float64}()
  Oblique.lockstep(world) do r
    mgLevelEntries!(D, hs[r], ops[r], 1)
  end
  @test D == mgLevelEntries!(Dict{Tuple{Int64,Int64},Float64}(), hS, oS, 1)

  heat = mgHeatProblem()
  scheme = Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-12,
                                          norm = Oblique.ScaledMaxNorm()))
  function march!(integ)
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    for _ = 1:3; Oblique.step!(integ); end
    Oblique.sync!(integ)
    return integ
  end
  s   = march!(Oblique.init(heat, scheme, mgHeat!(mgWalls!(mgGradedTree())); ws = Oblique.Workspace(200 * gS.nCells),
                        control = Oblique.StepControl(fo = 50.0)))
  ref = Dict(Oblique.domainCellId(s.grid, c) => s.U[c, 1] for c in Oblique.ownedCells(s.grid))
  pieces, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 4); haloDepth = Oblique.haloDepth(heat, scheme))
  integs = [Oblique.init(heat, scheme, mgHeat!(mgWalls!(g)); ws = Oblique.Workspace(200 * g.nCells),
                     control = Oblique.StepControl(fo = 50.0)) for g in pieces]
  Oblique.lockstep(world) do r
    march!(integs[r])
  end
  @test maximum(abs(integs[r].U[c, 1] - ref[Oblique.domainCellId(g, c)])
                for (r, g) in enumerate(pieces) for c in Oblique.ownedCells(g)) <= 1e-9

  for T in (Float64, Float32)
    exec = Oblique.CheckedExec()
    g = mgHeat!(mgWalls!(mgGradedTree()))
    integ = Oblique.init(heat, Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-5,
                                                          norm = Oblique.ScaledMaxNorm())),
                     g; ws = Oblique.Workspace(200 * g.nCells; T = T), control = Oblique.StepControl(fo = 50.0),
                     exec = exec)
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    for _ = 1:2; Oblique.step!(integ); end
    rep = exec.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep)) && Oblique.admissible(rep)
  end
end
