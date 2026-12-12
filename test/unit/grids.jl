# Grid construction, geometry accessors, stencils, the flux gather, the
# unstructured and blocked grids, and Morton ids.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
@asfunction @testset "Morton ids" begin
  @test Oblique.mortonBits(1) == 1
  @test Oblique.mortonBits(2) == 1        # coordinates 0..1
  @test Oblique.mortonBits(8) == 3        # coordinates 0..7
  @test Oblique.mortonBits(9) == 4

  # the documented 2D construction: code = y1 x1 y0 x0
  @test Oblique.mortonEncode(Oblique.SmallVec(0, 0), 2) == 0
  @test Oblique.mortonEncode(Oblique.SmallVec(1, 0), 2) == 1
  @test Oblique.mortonEncode(Oblique.SmallVec(0, 1), 2) == 2
  @test Oblique.mortonEncode(Oblique.SmallVec(3, 3), 2) == 15

  for N in ([8], [6, 5], [4, 3, 2])
    D    = length(N)
    grid = Oblique.CartesianGrid(N, zeros(D), ones(D))
    Ns   = Oblique.gridShape(grid)
    nb   = Oblique.mortonBits(maximum(Ns))

    ids = [Oblique.mortonId(grid, c) for c = 1:grid.nCells]

    # a global identifier is worthless if it is not unique
    @test length(unique(ids)) == grid.nCells

    # and it must name the cell's position: decode recovers the IJK index
    for c = 1:grid.nCells
      ijk = Oblique.ijkOfIndex(Ns, c)
      d   = Oblique.mortonDecode(ids[c], Val(D), nb)
      @test all(d[k] == ijk[k] - 1 for k = 1:D)
    end
  end

  # the self-similar Z on a 4x4 block
  g = Oblique.CartesianGrid([2, 2], [0.0, 0.0], [1.0, 1.0])
  row(j) = [Oblique.mortonId(g, Oblique.indexOfIJK(Oblique.gridShape(g), [i, j])) for i = 1:4]
  @test row(1) == [0, 1, 4, 5]
  @test row(2) == [2, 3, 6, 7]
  @test row(3) == [8, 9, 12, 13]
  @test row(4) == [10, 11, 14, 15]

  # a grid without an index layout falls back to the local index
  u = smallUnstruct(4, 3)
  @test [Oblique.mortonId(u, c) for c = 1:u.nCells] == collect(1:u.nCells)

  # no allocation on the per-cell path
  @test allocOf(() -> (s = 0; for c = 1:g.nCells; s += Oblique.mortonId(g, c); end; s)) == 0
end

# ---------------------------------------------------------------------------
@asfunction @testset "The implicit operator follows the mesh" begin
  # the ImplicitEuler factorisation must follow the mesh, not just dt. A regrid
  # keeps the grid and replaces its mesh, so the grid's identity cannot tell.
  grid = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for g in keys(grid.boundaryGroup); Oblique.setBC!(grid, g, Oblique.Zerograd()); end
  model   = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
  problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
  scheme  = Oblique.ImplicitEuler()
  integ   = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(20_000),
                     control = Oblique.StepControl(fo = 5.0))
  integ.U .= 300.0
  cache   = integ.data.cache
  step(s, dt) = Oblique.advance!(s, integ.data, grid, problem, integ.exec, dt, 0.0)
  @test isbits(scheme)                                 # the run holds it, not the scheme

  step(scheme, 1.0e-3)
  op1 = cache.operator
  A1  = cache.solver.factored
  @test op1.mesh === grid.mesh
  @test op1.grid === grid
  @test A1 !== nothing

  step(scheme, 1.0e-3)                                 # nothing changed
  @test cache.operator === op1                         # so the operator was reused
  @test cache.solver.factored === A1                   # and so was the factorisation

  grid.mesh = Oblique.withField(grid.mesh, :cellType, copy(grid.cellType))   # a new mesh
  step(scheme, 1.0e-3)
  @test cache.operator !== op1                         # must have been rebuilt
  @test cache.operator.mesh === grid.mesh
  @test cache.solver.factored !== A1                   # and refactorised with it

  # A new dt is the other thing that invalidates it, and the factors follow the
  # operator rather than testing dt themselves.
  op2 = cache.operator
  A2  = cache.solver.factored
  step(scheme, 2.0e-3)
  @test cache.operator !== op2
  @test cache.operator.kappa == 2.0e-3
  @test cache.solver.factored !== A2

  # A run built for this scheme refuses a step of another solver, whose cache it
  # does not hold.
  @test_throws ErrorException step(Oblique.ImplicitEuler(Oblique.BiCGStab()), 1.0e-3)
end

# ---------------------------------------------------------------------------
@asfunction @testset "CartesianGrid construction" begin
  cases = [([8],     [0.0],          [1.0]),
           ([6,4],   [0.0,0.0],      [1.0,2.0]),
           ([4,3,2], [0.0,0.0,0.0],  [1.0,1.0,1.0])]
  for (N, x0, x1) in cases
    grid = Oblique.CartesianGrid(N, x0, x1)
    D    = length(N)

    @test grid.dim == D
    @test grid.nCells == prod(N .+ 2)
    @test count(Oblique.notGhostFlags(grid)) == prod(N)
    @test all(grid.cellType[c] in (Oblique.INTERIOR, Oblique.GHOST) for c = 1:grid.nCells)  # no halo in serial
    @test length(grid.hasBoundary) == grid.nCells

    # S_stride must reproduce the linear index layout
    @test grid.S_stride[1] == 1
    for d = 2:D
      @test grid.S_stride[d] == prod(grid.S_N[1:d-1])
    end

    # cell +/- stride is the neighbour, consistent with indexOfIJK
    ijk = fill(2, D)
    c   = Oblique.indexOfIJK(grid.S_N, ijk)
    for d = 1:D
      ijkp = copy(ijk); ijkp[d] += 1
      @test Oblique.indexOfIJK(grid.S_N, ijkp) == c + grid.S_stride[d]
    end

    # every face has a distinct L and R cell, and area/volume are positive
    for f = 1:grid.nFaces
      @test Oblique.LCell(grid, f) != Oblique.RCell(grid, f)
      @test Oblique.faceArea(grid, f) > 0
    end
    @test Oblique.cellVolume(grid, 1) ≈ prod((x1 .- x0) ./ N)

    # hasBoundary marks exactly the interior cells owning a boundary face
    expected = falses(grid.nCells)
    for g in values(grid.boundaryGroup), ib = 1:g.nf
      expected[g.bcell[ib]] = true
    end
    @test grid.hasBoundary == expected
    @test all(Oblique.isNotGhost(grid, c) for c in findall(grid.hasBoundary))
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Geometry accessors" begin
  grid = Oblique.CartesianGrid([6,4], [0.0,0.0], [1.2, 0.8])

  # cellCentroid agrees with the matrix form
  cents = Oblique.cellCentroids(grid)
  for c = 1:grid.nCells
    @test collect(Oblique.cellCentroid(grid, c)) ≈ cents[c, :]
  end

  # cellVertex agrees with the matrix form, vertex for vertex
  for c in Oblique.notGhostCells(grid)
    V = Oblique.cellVertexes(grid, c)
    @test Oblique.nCellVerts(grid, c) == size(V, 1)
    for i = 1:Oblique.nCellVerts(grid, c)
      @test collect(Oblique.cellVertex(grid, c, i)) ≈ V[i, :]
    end
    # the cell centroid is the mean of its vertices
    mean = sum(Oblique.cellVertex(grid, c, i) for i = 1:Oblique.nCellVerts(grid, c)) /
           Oblique.nCellVerts(grid, c)
    @test collect(mean) ≈ collect(Oblique.cellCentroid(grid, c))
  end

  # a face centroid lies midway between the two cells it separates
  for f = 1:grid.nFaces
    cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
    mid = 0.5 .* (Oblique.cellCentroid(grid, cL) + Oblique.cellCentroid(grid, cR))
    @test collect(Oblique.faceCentroid(grid, f)) ≈ collect(mid)
  end

  @test collect(Oblique.gridShape(grid)) == grid.S_N
end

# ---------------------------------------------------------------------------
@asfunction @testset "Stencils" begin
  # The two call forms must agree: the one that returns the neighbourhood (a
  # SmallVec here, a CSR view on a FaceBasedGrid) and the one that fills a
  # caller's buffer, which is what 'grad' uses so that one loop body serves both
  # grid types.
  for N in ([8], [6,4], [4,3,3])
    grid = Oblique.CartesianGrid(N, zeros(length(N)), ones(length(N)))
    for kind in Oblique.STENCIL_KINDS
      buf = Vector{Int}(undef, Oblique.maxStencilSize(grid, kind))
      for c in Oblique.notGhostCells(grid)
        s = Oblique.stencil(grid, c, kind)
        n = Oblique.stencil!(buf, grid, c, kind)
        @test n == length(s)
        @test buf[1:n] == collect(s)
        @test all(1 .<= s .<= grid.nCells)
        @test !(c in s)                  # a cell is not its own neighbour
      end
    end
  end

  # The counts grid.jl documents, which were invisible while a kind was called
  # "3". Note the 3D row: WideNeighbours is 14 and not 26, because it is the
  # faces plus the CORNERS and omits the twelve edge-sharing neighbours.
  for (N, nFace, nCorner, nWide) in (([8], 2, 2, 2), ([6,4], 4, 4, 8),
                                     ([4,3,3], 6, 8, 14))
    grid = Oblique.CartesianGrid(N, zeros(length(N)), ones(length(N)))
    c    = first(Oblique.notGhostCells(grid))
    @test length(Oblique.stencil(grid, c, Oblique.FaceNeighbours()))   == nFace
    @test length(Oblique.stencil(grid, c, Oblique.CornerNeighbours())) == nCorner
    @test length(Oblique.stencil(grid, c, Oblique.WideNeighbours()))   == nWide
    # ... and the wide one really is the union of the other two, which is how
    # every grid here builds it and what the name now claims. Not asserted in
    # 1D, where the two halves DEGENERATE onto each other -- a cell's diagonal
    # neighbours are its face neighbours -- so all three kinds are the same two
    # cells and the union has each of them twice.
    length(N) == 1 && continue
    @test sort(collect(Oblique.stencil(grid, c, Oblique.WideNeighbours()))) ==
          sort(vcat(collect(Oblique.stencil(grid, c, Oblique.FaceNeighbours())),
                    collect(Oblique.stencil(grid, c, Oblique.CornerNeighbours()))))
  end

  # FaceNeighbours must be exactly that, in (-d1,+d1,-d2,+d2,...) order
  grid = Oblique.CartesianGrid([6,4], [0.0,0.0], [1.0,1.0])
  for c in Oblique.notGhostCells(grid)
    s = Oblique.stencil(grid, c, Oblique.FaceNeighbours())
    for d = 1:2
      @test s[2d-1] == c - grid.S_stride[d]
      @test s[2d]   == c + grid.S_stride[d]
    end
  end

  # A kind is a singleton, so it is a compile-time constant wherever it appears
  # and needs no 'Val' wrapper: this is what makes one 'stencil' method per
  # grid type enough, and it is only true if the length is inferred.
  @test Oblique.stencilSize(Val(3), Oblique.WideNeighbours()) === Val(14)
  @test isbits(Oblique.WideNeighbours())
end

# ---------------------------------------------------------------------------
@asfunction @testset "Cell faces and flux gather" begin
  # The reference implementation: the face-ordered scatter that fluxFaceToCell!
  # used before it was turned into a cell-ordered gather. Kept here so the two
  # can be compared directly.
  function scatterReference(grid, F_face, nv)
    F = zeros(grid.nCells, nv)
    for f = 1:grid.nFaces
      cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
      area   = Oblique.faceArea(grid, f)
      for k = 1:nv
        F[cL,k] -= F_face[f,k] * area
        F[cR,k] += F_face[f,k] * area
      end
    end
    for c = 1:grid.nCells, k = 1:nv
      F[c,k] /= Oblique.cellVolume(grid, c)
    end
    return F
  end

  for grid in (Oblique.CartesianGrid([7],     [0.0],         [1.0]),
               Oblique.CartesianGrid([6,5],   [0.0,0.0],     [1.0,0.8]),
               Oblique.CartesianGrid([4,3,3], [0.0,0.0,0.0], [1.0,1.0,1.0]),
               smallUnstruct(6,4))

    @testset "cellFace agrees with LCell/RCell" begin
      for c in Oblique.ownedCells(grid)
        for i = 1:Oblique.nCellFaces(grid, c)
          f, sgn = Oblique.cellFace(grid, c, i)
          @test 1 <= f <= grid.nFaces
          if sgn == -1
            @test Oblique.LCell(grid, f) == c     # subtracted from its L cell
          else
            @test Oblique.RCell(grid, f) == c     # added to its R cell
          end
        end
        # a cell must not list the same face twice
        fs = [Oblique.cellFace(grid, c, i)[1] for i = 1:Oblique.nCellFaces(grid, c)]
        @test length(unique(fs)) == length(fs)
      end
    end

    @testset "gather reproduces the scatter" begin
      nv = 3
      F_face = randn(grid.nFaces, nv)
      Fref   = scatterReference(grid, F_face, nv)
      Fgot   = zeros(grid.nCells, nv)
      Oblique.fluxFaceToCell!(Fgot, grid, F_face)

      # The gather must reproduce the scatter on every cell this rank OWNS.
      # It deliberately does not elsewhere: a ghost cell's residual is read by
      # nothing now that the advance is masked, so the gather leaves it zero
      # rather than doing the work of computing a value only a mistaken
      # diagnostic could observe.
      own   = Oblique.ownedCells(grid)
      scale = maximum(abs, Fref)
      @test maximum(abs, Fgot[own, :] .- Fref[own, :]) <= 1e-12 * scale

      rest = [c for c = 1:grid.nCells if !Oblique.isOwned(grid, c)]
      if !isempty(rest)
        @test all(iszero, Fgot[rest, :])
      end
    end

    @testset "a uniform face flux gathers to zero in the interior" begin
      # With the same flux on every face the net contribution to an interior
      # cell must cancel: what enters through one side leaves through the other.
      # This is the discrete conservation property the gather has to preserve.
      nv = 1
      F_face = ones(grid.nFaces, nv)
      F      = zeros(grid.nCells, nv)
      Oblique.fluxFaceToCell!(F, grid, F_face)
      interior = [c for c in Oblique.ownedCells(grid) if !Oblique.cellHasBoundary(grid, c)]
      if !isempty(interior)
        @test maximum(abs, F[interior, :]) < 1e-10
      end
    end
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Unstructured grid" begin
  grid = smallUnstruct(6, 4)
  @test grid.nInteriorCells == 24
  @test count(Oblique.notGhostFlags(grid)) == 24
  @test Oblique.ownedFlags(grid) == Oblique.notGhostFlags(grid)   # serial: no halo

  # geometry sanity
  @test all(grid.cellVolume[1:grid.nInteriorCells] .> 0)
  @test all(grid.faceArea .> 0)
  for f = 1:grid.nFaces
    @test norm(Oblique.faceNormal(grid, f)) ≈ 1.0
  end
  # total volume equals the domain area
  @test sum(grid.cellVolume[1:grid.nInteriorCells]) ≈ 1.0*0.5

  # deltaX! must use the true vertex separation, not just the x-extent
  dx = zeros(grid.nCells)
  Oblique.deltaX!(grid, dx)
  for c = 1:grid.nInteriorCells
    n = Oblique.nCellVerts(grid, c)
    d2 = 0.0
    for i = 1:n-1, j = i+1:n
      v = Oblique.cellVertex(grid, c, i) - Oblique.cellVertex(grid, c, j)
      d2 = max(d2, dot(v, v))
    end
    @test dx[c] ≈ grid.cellVolume[c] / sqrt(d2)
  end

  # the Euler solver runs on it
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4))
  space   = Oblique.FiniteVolume(flux = Oblique.AUSMFlux(), reconstruction = Oblique.BarthJespersen(),
                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  for g in keys(grid.boundaryGroup); Oblique.setBC!(grid, g, Oblique.SlipWall()); end
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.EulerExplicit(), grid;
                   ws = Oblique.Workspace(80*max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.2))
  L  = Oblique.layout(physics)
  th = physics.thermo
  rho, P = 1.2, 1.0e5
  T = P/(th.R*rho)
  integ.U[:, L.irho]   .= rho
  integ.U[:, L.irhoEt] .= rho*th.Cv*T
  integ.U[:, L.irhou]  .= 0.0
  integ.U[1:5, L.irhoEt] .*= 1.5           # a blob to drive some flow
  Oblique.sync!(integ)

  m0 = sum(integ.U[Oblique.ownedFlags(grid), L.irho])
  for _ = 1:5; Oblique.solve!(integ, integ.t + 1.0); end
  m1 = sum(integ.U[Oblique.ownedFlags(grid), L.irho])
  @test all(isfinite, integ.U)
  @test abs((m1-m0)/m0) < 1e-10
  @test integ.data.ws.cursor == 0
end

# ---------------------------------------------------------------------------
@asfunction @testset "Blocked (picture-style) grid" begin
  # A rectangular hole in the middle, marked :wall.
  markers = fill(:none, 10, 8)
  markers[1,:] .= :wall; markers[end,:] .= :wall
  markers[:,1] .= :wall; markers[:,end] .= :wall
  markers[5:6, 4:5] .= :wall
  grid, mrk = Oblique.CartesianGridBlocked([10,8], [0.0,0.0], [1.0,0.8], markers)

  @test :wall in keys(grid.boundaryGroup)
  @test !(:left in keys(grid.boundaryGroup))     # outer groups are cleared
  @test count(Oblique.notGhostFlags(grid)) == count(==(:none), markers)
  @test Oblique.ownedFlags(grid) == Oblique.notGhostFlags(grid)   # serial: no halo
  @test length(mrk) == grid.nCells

  # every boundary face of the group separates an active cell from a blocked one
  g = grid.boundaryGroup[:wall]
  for ib = 1:g.nf
    @test Oblique.isNotGhost(grid, g.bcell[ib])
    @test !Oblique.isNotGhost(grid, g.gcell[ib])
  end

  # hasBoundary must include cells next to the interior hole, not just the rim.
  # This is what the index-range test used to miss.
  @test any(grid.hasBoundary[g.bcell[ib]] for ib = 1:g.nf)
  @test all(grid.hasBoundary[g.bcell[ib]] for ib = 1:g.nf)

  # the shape must not touch the outer edge
  bad = fill(:none, 6, 6)
  @test_throws ErrorException Oblique.CartesianGridBlocked([6,6], [0.0,0.0], [1.0,1.0], bad)
end
