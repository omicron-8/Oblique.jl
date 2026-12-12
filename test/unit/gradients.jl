# Cell gradients.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
@asfunction @testset "Cell gradients" begin
  # Worst error in grad(U) for the linear field 2.5x - 1.25y + 3, over the cells
  # a gradient is actually read on. 'interiorOnly' drops the cells that touch a
  # physical boundary: their neighbourhood includes ghosts, which hold whatever
  # the (absent) boundary condition left there, and no scheme is claimed to be
  # exact against that.
  function linearFieldError(gs, grid; interiorOnly = false)
    cents = [Oblique.cellCentroid(grid, c) for c = 1:grid.nCells]
    U = [2.5*cents[c][1] - 1.25*cents[c][2] + 3.0 for c = 1:grid.nCells]
    G, gfail = Oblique.grad(gs, grid, U)
    @test Oblique.succeeded(gfail)
    worst = 0.0
    for c in Oblique.notGhostCells(grid)
      interiorOnly && Oblique.cellHasBoundary(grid, c) && continue
      worst = max(worst, abs(G[c,1] - 2.50), abs(G[c,2] + 1.25))
    end
    return worst
  end

  @testset "LeastSquares is exact for a linear field" begin
    # On any mesh whose stencil spans D independent directions -- which is the
    # property everything downstream rests on: 'LimitedLinear' prolongation is
    # second order because of it, and freestream preservation through a regrid
    # is exactly 0.0 because a uniform field's least-squares gradient is exactly
    # zero. Both grid types, both stencil kinds, boundary cells included, and
    # weighted by inverse distance alike.
    for grid in (Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0]),
                 smallUnstruct(8,6))
      for kind in (Oblique.FaceNeighbours(), Oblique.WideNeighbours())
        @test linearFieldError(Oblique.LeastSquares(kind), grid) < 1e-10
        @test linearFieldError(Oblique.WeightedLeastSquares(kind), grid) < 1e-10
      end
    end
  end

  @testset "weighted least squares holds a long thin cell's short derivative" begin
    # Cells 30 times as tall as wide on a box graded along x, and a field
    # linear in x and quadratic in y: the derivative across a cell's short
    # side is the field's own, 2.0 everywhere. Unweighted, the neighbours 30
    # widths away carry the curvature along y into it where the grading makes
    # the stencil lopsided; weighted by inverse distance each neighbour counts
    # as a difference quotient, and the near ones decide it (measured 0.34
    # unweighted, 1.2e-3 weighted).
    mesh = Oblique.BlockMesh([0.0 0.0; 3.0 0.0; 3.0 30.0; 0.0 30.0],
                         [Oblique.MeshBlock((1, 2, 3, 4), (24, 10); grading = (8.0, 1.0))])
    grid = Oblique.UnstructGrid(mesh)
    U    = [2.0 * x[1] + 0.05 * x[2]^2 for x in (Oblique.cellCentroid(grid, c) for c = 1:grid.nCells)]
    int  = [c for c in Oblique.ownedCells(grid) if !Oblique.cellHasBoundary(grid, c)]
    err(gs) = maximum(abs(Oblique.grad(gs, grid, U)[1][c, 1] - 2.0) for c in int)
    @test err(Oblique.WeightedLeastSquares(Oblique.WideNeighbours())) < 0.01
    @test err(Oblique.LeastSquares(Oblique.WideNeighbours())) > 0.1
  end

  @testset "a face where the value is stated joins the fit" begin
    # 'faces' marks the faces where a condition states the value: each is a
    # neighbour at its centroid holding the mean of the cell and its ghost. A
    # linear field stays exact, and for x^2 the cells beside the right side,
    # whose fit along x is one-sided without the face, come nearer its slope:
    # their error is 0.32 to 0.56 of the one-sided fit's.
    for grid in (Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0]), smallUnstruct(8,6))
      grp    = grid.boundaryGroup[:right]
      stated = fill(false, grid.nFaces)
      stated[grp.bface] .= true
      real   = Oblique.realStateMask(grid)
      gs     = Oblique.WeightedLeastSquares(Oblique.WideNeighbours())
      for (p, dpdx, exact) in ((x -> 1.0 + 2.5x[1] - 1.25x[2], x -> 2.5, true),
                               (x -> x[1]^2, x -> 2x[1], false))
        U = [p(Oblique.valueLocation(grid, c)) for c = 1:grid.nCells]
        for (i, g) in enumerate(grp.gcell)
          U[g] = 2p(Oblique.faceCentroid(grid, grp.bface[i])) - U[grp.bcell[i]]
        end
        cells = Oblique.ownedMask(grid)
        G1, _ = Oblique.grad(gs, grid, U; cells = cells, neighbours = real, faces = stated)
        G0, _ = Oblique.grad(gs, grid, U; cells = cells, neighbours = real)
        err(G, c) = abs(G[c,1] - dpdx(Oblique.valueLocation(grid, c)))
        if exact
          @test maximum(err(G1, c) for c in Oblique.ownedCells(grid)) < 1e-12
        else
          @test all(err(G1, c) < 0.6 * err(G0, c) for c in grp.bcell)
        end
      end
    end
  end

  @testset "GreenGauss is exact only where the mesh is uniform" begin
    # It is the divergence theorem with U_f the arithmetic mean, so it is exact
    # exactly where that mean is the face value of a linear field: where the
    # face centroid is midway between the two cell centroids. A uniform mesh
    # qualifies; a coarse-fine interface does not, and refining does not help,
    # because the mesh does not become uniform there.
    uniformC = Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0])
    @test linearFieldError(Oblique.GreenGauss(), uniformC, interiorOnly = true) < 1e-10

    uniformO = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3)
    @test linearFieldError(Oblique.GreenGauss(), uniformO, interiorOnly = true) < 1e-10

    # ... and at a coarse-fine interface it is not, at either resolution, while
    # LeastSquares is exact at both. This is the measurement that makes the
    # choice of default a fact rather than a preference.
    errGG, errLS = Float64[], Float64[]
    for level in (3, 4)
      g = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = level, maxLevel = level+2,
                         refine = (x, l) -> x[1] < 0.5)
      push!(errGG, linearFieldError(Oblique.GreenGauss(), g, interiorOnly = true))
      push!(errLS, linearFieldError(Oblique.LeastSquares(Oblique.WideNeighbours()), g,
                                    interiorOnly = true))
    end
    @test all(<(1e-10), errLS)          # exact at a hanging interface
    @test all(>(0.5),   errGG)          # and not: 0.9375 at both levels, which
    @test errGG[2] ≈ errGG[1]           # is 37% of the gradient and does not
                                        # shrink at all when the mesh is halved
  end

  @testset "where a cell's value lives" begin
    # 'valueLocation' is 'cellCentroid' for every cell of every grid that has no
    # body in it -- the same function, not merely the same number.
    for grid in (Oblique.CartesianGrid([6,5], [0.0,0.0], [1.0,1.0]),
                 smallUnstruct(6,5),
                 Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3))
      @test all(c -> Oblique.valueLocation(grid, c) === Oblique.cellCentroid(grid, c),
                1:grid.nCells)
    end

    # On a cut mesh it is the centroid of the FLUID region, which is what a
    # volume average is a point value at. Checked against brute-force quadrature
    # on a sub-lattice, not against another formula.
    grid = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3)
    nrm  = [cosd(30.0), sind(30.0)] ./ 1.0
    nrm  = nrm ./ sqrt(sum(nrm.^2))
    body = Oblique.Halfspace(nrm, [0.37, 0.41])
    Oblique.embedBoundary!(grid, body; names = Dict(Int8(1) => :wall),
                       redistribute = false)
    cut, M = grid.cut, 300
    worstC, moved, inside = 0.0, 0, true
    for k = 1:length(cut)
      c  = cut.cutCell[k]
      xc = Oblique.cellCentroid(grid, c)
      h  = Oblique.cellSize(grid, c)
      sx = sy = 0.0; n = 0
      for i = 1:M, j = 1:M
        px = xc[1] - h[1]/2 + h[1]*(i-0.5)/M
        py = xc[2] - h[2]/2 + h[2]*(j-0.5)/M
        if Oblique.signedDistance(body, Oblique.SmallVec(px, py), 0.0) >= 0
          sx += px; sy += py; n += 1
        end
      end
      n == 0 && continue
      got = Oblique.valueLocation(grid, c)
      worstC = max(worstC, abs(got[1] - sx/n)/h[1], abs(got[2] - sy/n)/h[2])
      got === Oblique.cellCentroid(grid, c) || (moved += 1)
      # the centroid of a subset of the box is in the box, always
      inside &= all(d -> abs(got[d] - xc[d]) <= 0.5*h[d] + 1e-12, 1:2)
    end
    @test worstC < 2.0e-4          # the quadrature's own error at M = 300
    @test moved  == length(cut)    # every cut cell's value moved off the box
    @test inside
  end

  @testset "the gradient at a face" begin
    # The split reproduces a linear field's normal derivative
    # EXACTLY, on every grid type, at a coarse-fine interface and on a cut cell.
    # Exactly, because nothing about the mesh enters the algebra -- the two-point
    # term cancels out of the correction -- provided 'd' joins the points where
    # the values actually live.
    # The cell gradient comes from 'grad', so this tests the two COMPOSED,
    # which is what a caller actually gets. 'grad' fits its system against
    # 'valueLocation' offsets, where the values live, so the composition is
    # exact on a cut mesh too; fitted against 'cellCentroid' offsets it would
    # difference values at the fluid centroid against the box's.
    function linearFaceError(grid; D = 2, cutOnly = false)
      g0 = D == 2 ? [2.5, -1.25] : [2.5, -1.25, 0.75]
      U  = [sum(g0[d]*Oblique.valueLocation(grid, c)[d] for d = 1:D) + 3.0
            for c = 1:grid.nCells]
      G, fail = Oblique.grad(Oblique.LeastSquares(Oblique.WideNeighbours()), grid, U)
      bad = Oblique.succeeded(fail) ? 0 : fail.cell   # a rank-deficient neighbourhood
      worst, nf = 0.0, 0
      for f = 1:grid.nFaces
        Oblique.isWallFace(grid, f) && continue
        cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
        (Oblique.isNotGhost(grid, cL) && Oblique.isNotGhost(grid, cR)) || continue
        (cL == bad || cR == bad) && continue
        if cutOnly
          (grid.cut.cutIndex[cL] > 0 || grid.cut.cutIndex[cR] > 0) || continue
        end
        nf += 1
        fg = Oblique.faceGradient(grid, f, G)
        n  = Oblique.faceNormal(grid, f)
        worst = max(worst, abs(Oblique.normalDerivative(fg, U[cR] - U[cL]) -
                               sum(g0[d]*n[d] for d = 1:D)))
      end
      return worst, nf
    end

    for (name, grid, D) in
        (("Cartesian 2D",   Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0]), 2),
         ("Cartesian 3D",   Oblique.CartesianGrid([5,4,4], zeros(3), ones(3)),  3),
         ("Unstructured",   smallUnstruct(8,6),                             2),
         ("Octree uniform", Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level=3),  2),
         ("Octree refined", Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3,
                              maxLevel = 5, refine = (x,l) -> x[1] < 0.5),  2))
      @testset "$name" begin
        w, nf = linearFaceError(grid; D = D)
        @test nf > 0
        @test w < 1.0e-13
      end
    end

    # ... and on a CUT mesh, which is the case that needs 'valueLocation': the
    # values live at the fluid centroids and the box centroids are O(h) away.
    # This is where that offset's error originates, at a single face.
    for D in (2, 3), level in (3, 4)
      grid = Oblique.OctreeGrid(zeros(D), ones(D); level = level)
      nv   = D == 2 ? [cosd(30.0), sind(30.0)] : [cosd(30.0), sind(30.0), 0.3]
      nv   = nv ./ sqrt(sum(nv.^2))
      Oblique.embedBoundary!(grid, Oblique.Halfspace(nv, fill(0.39, D));
                         names = Dict(Int8(1) => :wall), redistribute = false)
      w, nf = linearFaceError(grid; D = D, cutOnly = true)
      @test nf > 0
      @test w < 1.0e-12
    end

    # The correction is EXACTLY zero where the face is orthogonal -- 'd' parallel
    # to 'n' makes 'n - d/(d.n)' vanish componentwise. That is every face of a
    # uniform mesh, and it is why the deferred form costs nothing there and why
    # an assembled solver's wide rows, only where the correction bites, are a
    # small set on an octree and not on a general mesh.
    for grid in (Oblique.CartesianGrid([6,5], [0.0,0.0], [1.0,1.0]),
                 Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3))
      G = randn(grid.nCells, 2)
      allZero = true
      for f = 1:grid.nFaces
        allZero &= Oblique.faceGradient(grid, f, G).corr === 0.0
      end
      @test allZero
    end

    # and the two halves really are a split of the whole
    let grid = Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0])
      G  = randn(grid.nCells, 2)
      fg = Oblique.faceGradient(grid, 1, G)
      @test Oblique.normalDerivative(fg, 3.0) === fg.w * 3.0 + fg.corr
    end
  end

  @testset "a neighbourhood that determines no gradient" begin
    # A cut cell can be left with a single stencil neighbour, and one neighbour
    # cannot determine a 2D gradient however the fit is written. Unguarded, that
    # produces 'r/det(M)' with BOTH zero on a uniform field -- a NaN where the
    # right answer is exactly '0.0'.
    #
    # The mesh is chosen for that property and the first assertions are that it
    # still has it, so this stops being a test of nothing if the geometry or the
    # stencil ever changes. The oblique, off-lattice offset matters: a body on a
    # lattice plane produces no such cell.
    body = Oblique.Halfspace([cosd(30.0), sind(30.0)], [0.37, 0.41])
    for level in (3, 4, 5)
      grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level)
      Oblique.embedBoundary!(grid, body; names = Dict(Int8(1) => :wall),
                         redistribute = false)
      gs = Oblique.LeastSquares(Oblique.FaceNeighbours())

      # It is REPORTED and not repaired silently: a rank-deficient stencil on a
      # mesh with no body in it is a broken mesh, and the report is the only
      # thing that says so -- 'buildSlopes!' and the prolongation both raise on
      # it, collectively.
      _, fail = Oblique.grad(gs, grid, collect(1.0:grid.nCells))
      @test !Oblique.succeeded(fail)
      @test fail.code === Oblique.SINGULAR_GRADIENT
      @test length(Oblique.stencil(grid, fail.cell, Oblique.FaceNeighbours())) < 2

      # ... and the ANSWER is defined: exactly zero, so a uniform field gives a
      # gradient of exactly zero everywhere INCLUDING there, and nothing can
      # carry a NaN into a reconstruction, a prolongation or a Krylov solve.
      G, f2 = Oblique.grad(gs, grid, fill(3.5, grid.nCells))
      @test !Oblique.succeeded(f2)
      @test all(isfinite, G)
      @test maximum(abs, G) === 0.0
    end
  end

  @testset "a collinear stencil is singular in either float type" begin
    # Offsets on one line determine no 2D gradient. The normal matrix's
    # determinant is then zero up to its own rounding, which in Float32 is
    # about 3e-8 of the scale here: above the 1e-10 Float64 is held to.
    for T in (Float64, Float32), (a, b) in ((0.1, 0.3), (0.13, 0.37))
      d = [Oblique.SmallVec(T(a) * k, T(b) * k) for k = 1:3]
      M = sum(Oblique.SmallVec(x[1]*x[1], x[1]*x[2], x[2]*x[1], x[2]*x[2]) for x in d)
      @test !Oblique.normalMatrixUsable(M, Oblique.normalMatrixDet(M, Val(2)), Val(2))
    end
  end

  @testset "both give a constant field a zero gradient" begin
    # GreenGauss gets this from sum_f A_f n_f == 0 -- the same closure identity
    # the cut-cell geometry makes exact per cut cell -- and LeastSquares from dU
    # being zero.
    for grid in (Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0]),
                 Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3))
      for gs in (Oblique.LeastSquares(Oblique.WideNeighbours()),
                 Oblique.WeightedLeastSquares(Oblique.WideNeighbours()), Oblique.GreenGauss())
        G, gfail = Oblique.grad(gs, grid, fill(7.0, grid.nCells))
        @test Oblique.succeeded(gfail)
        int = [c for c in Oblique.notGhostCells(grid) if !Oblique.cellHasBoundary(grid, c)]
        @test maximum(abs, G[int, :]) < 1e-12
      end
    end
  end

  @testset "one traversal for several variables" begin
    # The multi-variable form must reproduce the per-variable calls BIT FOR
    # BIT: it is the same operations on the same operands in the same order, so
    # a difference is a defect and not a tolerance. Both of its branches are
    # exercised -- a grid that COMPUTES its geometry takes the fused traversal
    # and one that STORES it loops -- and the gate is the same for either.
    grids = (Oblique.CartesianGrid([9,7], [0.0,0.0], [1.0,0.8]),
             Oblique.CartesianGrid([5,4,3], [0.0,0.0,0.0], [1.0,0.8,0.6]),
             Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3),
             Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2, maxLevel = 4,
                            refine = (x, l) -> x[1] < 0.45),
             smallUnstruct(10, 8))

    # Both branches really are reached, or this tests one of them twice.
    @test Oblique.computedGeometry(grids[1])
    @test Oblique.computedGeometry(grids[3])
    @test !Oblique.computedGeometry(grids[5])

    for grid in grids
      D, nc, nv = grid.dim, grid.nCells, 4
      U = [sin(2.3*Oblique.cellCentroid(grid,c)[1] + 0.7*v) +
           1.9*Oblique.cellCentroid(grid,c)[end]^2 - 0.4*v*Oblique.cellCentroid(grid,c)[1]
           for c = 1:nc, v = 1:nv]
      msk = grid.needsGradient

      for gs in (Oblique.LeastSquares(Oblique.WideNeighbours()),
                 Oblique.LeastSquares(Oblique.FaceNeighbours()),
                 Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                 Oblique.GreenGauss())
        Gm = zeros(nc, nv, D)
        G1 = zeros(nc, D)
        Oblique.grad!(Gm, gs, grid, U; cells = msk)
        biggest = 0.0
        for v = 1:nv
          fill!(G1, 0.0)
          Oblique.grad!(G1, gs, grid, view(U, :, v); cells = msk)
          for c = 1:nc, d = 1:D
            @test G1[c,d] === Gm[c,v,d]
            biggest = max(biggest, abs(G1[c,d]))
          end
        end
        @test biggest > 0.0                      # not vacuous
      end
    end

    # The fused traversal's right-hand sides come from the arena, so it allocates
    # nothing PER CELL -- the standard the rest of the hot path is held to, and
    # not the same claim as zero: what is left is 'alloc!' returning a view,
    # which every arena user has always paid once per call. So the gate compares
    # two meshes twelve times apart rather than asserting a number, which is
    # what would catch a right-hand side that went to the heap per cell. 'nv' is
    # a run-time value and cannot size a 'SmallVec', which is the whole reason
    # the scratch exists.
    function gradBytes(gs, level)
      grid = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = level)
      nc, D, nv = grid.nCells, grid.dim, 4
      U   = [Float64(c + 3v) for c = 1:nc, v = 1:nv]
      Gm  = zeros(nc, nv, D)
      ws  = Oblique.Workspace(16 * nc * nv * D)
      b   = allocOf(() -> Oblique.grad!(Gm, gs, grid, U;
                                   cells = grid.needsGradient, ws = ws))
      return b, ws.cursor
    end
    for gs in (Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.GreenGauss())
      small, cursorS = gradBytes(gs, 3)      #   96 cells
      big,   cursorB = gradBytes(gs, 5)      # 1152 cells
      @test small == big                     # nothing scales with the mesh
      @test small < 256
      @test cursorS == 0 && cursorB == 0     # and it gives the arena back
    end
  end
end
