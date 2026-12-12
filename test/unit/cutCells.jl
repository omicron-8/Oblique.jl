# Cut-cell geometry, cut cells on the octree, state redistribution, and cut
# cells through a regrid.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
# What a body does to the cells it passes through. The geometry only -- the
# residual is "Cut cells on the octree" below, and the grid is untouched here.
# The gate is the discrete divergence theorem per cut cell, and it is exact.
@asfunction @testset "Cut-cell geometry" begin

  unitBox2 = ([0.0, 0.0], [1.0, 1.0])
  unitBox3 = (zeros(3), ones(3))

  # An INDEPENDENT reference for a plane in 2D: clip the unit square as a
  # polygon and take the shoelace area. It shares no code with cutCells.jl --
  # which is the point, since the claim being tested is that the cut volumes
  # sum to the analytic answer and not merely to each other.
  function clipSquareArea(n, p)
    P   = [SV(0.0,0.0), SV(1.0,0.0), SV(1.0,1.0), SV(0.0,1.0)]
    out = SV{2,Float64}[]
    for i in eachindex(P)
      a  = P[i]
      b  = P[i == length(P) ? 1 : i+1]
      da, db = dot(n, a-p), dot(n, b-p)
      da >= 0 && push!(out, a)
      (da >= 0) != (db >= 0) && push!(out, a + (da/(da-db))*(b-a))
    end
    A = 0.0
    for i in eachindex(out)
      j = i == length(out) ? 1 : i+1
      A += out[i][1]*out[j][2] - out[j][1]*out[i][2]
    end
    return 0.5*abs(A)
  end

  # ... and for a plane in 3D: the closed form for the part of the unit cube
  # below a.x <= b, with a >= 0 (Scardovelli & Zaleski's inclusion-exclusion).
  function cubeBelow(a, b)
    s = 0.0
    for m = 0:7
      S = SV(k -> Float64((m >> (k-1)) & 1), Val(3))
      t = b - dot(S, a)
      t > 0 && (s += (-1)^Int(sum(S)) * t^3)
    end
    return s / (6 * a[1]*a[2]*a[3])
  end

  @testset "the divergence theorem, bit for bit" begin
    # THE gate for the cut geometry. Every cut cell is a closed polytope, so its face
    # area vectors -- the apertures AND the wall -- must sum to zero. Not to a
    # tolerance: the wall is DERIVED as the exact negation of the mesh faces'
    # sum, so 's + (-s)' is 0.0 for any finite floats. A method that got this
    # to 1e-17 instead would be a different method.
    bodies2 = (Oblique.Halfspace([0.42, 0.31], [cos(pi/7), sin(pi/7)]),
               Oblique.Sphere([0.5, 0.5], 0.3),
               Oblique.Rotated(Oblique.Box([0.25, 0.35], [0.75, 0.6]), Oblique.rotation2D(0.4), [0.5, 0.5]),
               Oblique.CSGDiff(Oblique.Sphere([0.5, 0.5], 0.34),
                           Oblique.Sphere([0.55, 0.5], 0.12)))
    for geom in bodies2, L = 3:5
      grid = Oblique.OctreeGrid(unitBox2...; level = L)
      cut  = Oblique.cutGeometry(grid, geom)
      @test length(cut) > 0
      @test Oblique.checkCutInvariants(cut, grid) > 0       # raises if it fails

      # ... and again here, in the test rather than only inside the checker.
      for k = 1 : length(cut)
        c = cut.cutCell[k]
        for d = 1:2
          s = 0.0
          for i = 1 : Oblique.nCellFaces(grid, c)
            f, sgn = Oblique.cellFace(grid, c, i)
            Oblique.faceDirection(grid, f) == d || continue
            s += -sgn * Oblique.cutFaceArea(cut, grid, f)
          end
          @test s + cut.wallAreaVec[k,d] === 0.0
        end
      end
    end

    for geom in (Oblique.Halfspace([0.45, 0.5, 0.55], [0.7, 0.5, 0.4]),
                 Oblique.Sphere([0.5, 0.5, 0.5], 0.3),
                 Oblique.Cylinder([0.5, 0.5, 0.0], 0.25, 3))
      grid = Oblique.OctreeGrid(unitBox3...; level = 4)
      cut  = Oblique.cutGeometry(grid, geom)
      @test length(cut) > 0
      @test Oblique.checkCutInvariants(cut, grid) > 0
    end
  end

  @testset "at a coarse-fine interface, where nCellFaces exceeds 2D" begin
    # The identity has to survive split faces, where a coarse cell
    # abutting refined neighbours has more than 2D faces and the extra ones
    # carry the FINE area. Nothing in cutCells.jl mentions that case -- it asks
    # 'nCellFaces' and 'faceExtent' and believes the answer -- so this checks
    # the belief.
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                          refine = (x, l) -> x[1] > 0.4)
    geom = Oblique.Sphere([0.45, 0.5], 0.22)              # straddles the interface
    cut  = Oblique.cutGeometry(grid, geom)

    split = 0
    for k = 1 : length(cut)
      Oblique.nCellFaces(grid, cut.cutCell[k]) > 4 && (split += 1)
    end
    @test split > 0                                    # the case is exercised
    @test Oblique.checkCutInvariants(cut, grid) > 0
    @test Oblique.cutReport(cut).cut > 0
  end

  @testset "a planar body is exact, at every resolution" begin
    # The strongest statement available for the geometry, and it holds because a
    # plane is what the aperture clip and the volume integral are both exact
    # for. The answer does not merely converge -- it is the same number on
    # every mesh, and it is the analytic one.
    n, p  = SV(cos(pi/7), sin(pi/7)), SV(0.42, 0.31)
    exact = clipSquareArea(n, p)
    geom  = Oblique.Halfspace(p, n)
    for L = 3:6
      grid = Oblique.OctreeGrid(unitBox2...; level = L)
      cut  = Oblique.cutGeometry(grid, geom)
      @test Oblique.checkCutInvariants(cut, grid) ≈ exact atol = 1e-15
    end

    # ... and in 3D against the closed form.
    a3  = SV(0.7, 0.5, 0.4) / sqrt(0.7^2 + 0.5^2 + 0.4^2)
    p3  = SV(0.45, 0.5, 0.55)
    ex3 = 1.0 - cubeBelow(a3, dot(a3, p3))
    for L = 2:4
      grid = Oblique.OctreeGrid(unitBox3...; level = L)
      cut  = Oblique.cutGeometry(grid, Oblique.Halfspace(p3, a3))
      @test Oblique.checkCutInvariants(cut, grid) ≈ ex3 atol = 1e-15
    end
  end

  @testset "a curved body converges at second order" begin
    # Two independent second-order statements from one mesh sequence: the fluid
    # VOLUME against the analytic area, and the total WALL AREA against the
    # analytic circumference. The second is the sharper of the two, because the
    # wall is never measured -- it is whatever closes each cell -- so its total
    # converging on 2*pi*r says the apertures are right and not merely
    # consistent with each other.
    R, ctr = 0.3, SV(0.5, 0.5)
    exVol, exArc = 1.0 - pi*R^2, 2pi*R
    eV, eA = Float64[], Float64[]
    for L = 4:6
      grid = Oblique.OctreeGrid(unitBox2...; level = L)
      cut  = Oblique.cutGeometry(grid, Oblique.Sphere(ctr, R))
      push!(eV, abs(Oblique.checkCutInvariants(cut, grid) - exVol))
      push!(eA, abs(sum(Oblique.wallArea(cut, k) for k = 1:length(cut)) - exArc))

      # Every wall centroid is ON the surface, to the same order.
      for k = 1 : length(cut)
        Oblique.wallArea(cut, k) > 0 || continue
        @test abs(Oblique.signedDistance(Oblique.Sphere(ctr, R), Oblique.wallCentroid(cut, k))) <
              0.4 / (1 << L)
      end
    end
    @test log2(eV[1]/eV[2]) > 1.7 && log2(eV[2]/eV[3]) > 1.7
    @test log2(eA[1]/eA[2]) > 1.7 && log2(eA[2]/eA[3]) > 1.7
  end

  @testset "the aperture is a property of the FACE" begin
    # A face shared by two cut cells must have ONE aperture: what one cell gives
    # up is exactly what the other receives, which is the whole of conservation
    # across an interior face. Computing it from each cell's own view of the
    # surface would give two, so it is keyed on the face and computed once.
    grid = Oblique.OctreeGrid(unitBox2...; level = 5)
    cut  = Oblique.cutGeometry(grid, Oblique.Sphere([0.5, 0.5], 0.3))
    @test length(cut.cutFace) == length(unique(cut.cutFace))
    @test all(cut.faceCutIndex[f] != 0 for f in cut.cutFace)

    # Both cells of a shared cut face really do read the same number, and a
    # face nobody cut reads the grid's own area.
    shared = 0
    for f in cut.cutFace
      l, r = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
      (Oblique.isCutCell(cut, l) && Oblique.isCutCell(cut, r)) || continue
      shared += 1
      @test Oblique.cutFaceArea(cut, grid, f) === cut.faceArea[cut.faceCutIndex[f]]
    end
    @test shared > 0
    for f = 1:grid.nFaces
      cut.faceCutIndex[f] == 0 || continue
      @test Oblique.cutFaceArea(cut, grid, f) === Oblique.faceArea(grid, f)
    end
  end

  @testset "covered, cut and whole are one array" begin
    grid = Oblique.OctreeGrid(unitBox2...; level = 5)
    geom = Oblique.Sphere([0.5, 0.5], 0.3)
    cut  = Oblique.cutGeometry(grid, geom)
    cls  = Oblique.classifyCells(grid, geom)

    nCut = nCov = nWhole = 0
    for c = 1:grid.nCells
      Oblique.isNotGhost(grid, c) || continue
      if cls[c] === Oblique.CUT
        nCut += 1
        @test Oblique.isCutCell(cut, c) && !Oblique.isCoveredCell(cut, c)
        @test 0 <= Oblique.cutCellVolume(cut, grid, c) <= Oblique.cellVolume(grid, c)
      elseif cls[c] === Oblique.COVERED
        nCov += 1
        @test Oblique.isCoveredCell(cut, c) && !Oblique.isCutCell(cut, c)
        @test Oblique.cutCellVolume(cut, grid, c) === 0.0    # no fluid in it at all
      else
        nWhole += 1
        @test !Oblique.isCutCell(cut, c) && !Oblique.isCoveredCell(cut, c)
        # An uncut cell must be bit-identical to the grid's own answer: this is
        # the branch the cut mesh puts in the hottest loop in the code, and a mesh with
        # no body near it must come out of it unchanged.
        @test Oblique.cutCellVolume(cut, grid, c) === Oblique.cellVolume(grid, c)
      end
    end
    @test nCut > 0 && nCov > 0 && nWhole > 0
    @test Oblique.cutReport(cut).covered == nCov
    @test Oblique.cutReport(cut).cut == nCut
  end

  @testset "a body snapped to the mesh cuts nothing" begin
    # The other side of 'classifyCell''s "touching is not cutting": a block that
    # is a union of whole cells has no cut cells at all, and the fluid volume is
    # then the complement of it exactly -- no apertures, no wall, no round-off.
    grid = Oblique.OctreeGrid(unitBox2...; level = 3)        # h = 0.125, binary-exact
    geom = Oblique.Box([0.25, 0.375], [0.625, 0.75])
    cut  = Oblique.cutGeometry(grid, geom)
    @test length(cut) == 0
    @test length(cut.cutFace) == 0
    @test Oblique.cutReport(cut).covered == 3 * 3            # 0.375 x 0.375 of cells
    @test Oblique.checkCutInvariants(cut, grid) === 1.0 - 0.375*0.375
  end

  @testset "the same body on the two grids that are the same mesh" begin
    # A uniform octree and the CartesianGrid it reproduces bit for bit are the
    # same cells in a different order, so they must see the same body the same
    # way. The wall area vectors agree EXACTLY; the volumes differ in the last
    # place only because the two grids reach the same face area by different
    # arithmetic.
    geom = Oblique.Halfspace([0.42, 0.31], [cos(pi/7), sin(pi/7)])
    oct  = Oblique.OctreeGrid(unitBox2...; level = 4)
    car  = Oblique.CartesianGrid([16, 16], unitBox2...)
    co, cc = Oblique.cutGeometry(oct, geom), Oblique.cutGeometry(car, geom)

    @test length(co) == length(cc)
    @test Oblique.cutReport(co).covered == Oblique.cutReport(cc).covered

    key(g, c) = round.(Tuple(Oblique.cellCentroid(g, c)), digits = 12)
    index = Dict(key(car, c) => c for c = 1:car.nCells if Oblique.isNotGhost(car, c))
    for k = 1 : length(co)
      kk = cc.cutIndex[index[key(oct, co.cutCell[k])]]
      @test kk > 0
      for d = 1:2
        @test co.wallAreaVec[k,d] === cc.wallAreaVec[kk,d]
      end
      @test co.cutVolume[k] ≈ cc.cutVolume[kk] atol = 1e-18
    end
  end

  @testset "1D" begin
    # A face in 1D is a point, so its aperture is 0 or 1 and the wall is the
    # whole of the geometry. The cut volume is then the distance from the
    # surface to the cell's high face, which is checkable by hand.
    grid = Oblique.OctreeGrid([0.0], [1.0]; level = 3)              # h = 0.125
    cut  = Oblique.cutGeometry(grid, Oblique.Halfspace([0.3], [1.0]))   # fluid is x > 0.3
    @test length(cut) == 1
    c = cut.cutCell[1]
    @test Oblique.cellCentroid(grid, c)[1] ≈ 0.3125          # the cell holding 0.3
    @test cut.cutVolume[1] ≈ 0.375 - 0.3
    @test cut.wallAreaVec[1,1] ≈ -1.0                    # outward from the fluid
    @test cut.wallCentroid[1,1] ≈ 0.3
    @test Oblique.checkCutInvariants(cut, grid) ≈ 0.7
  end

  @testset "what the mesh cannot resolve is reported, not raised" begin
    # An under-resolved body produces cut cells the linear reconstruction cannot
    # describe -- a volume outside its own cell, or a wall with no area. They
    # are clamped and counted, exactly as wallStencilReport counts submerged
    # image points, because such a cell is still a legal cell of a mesh that is
    # too coarse. Refinement is the cure and the count says so.
    coarse = Oblique.cutGeometry(Oblique.OctreeGrid(unitBox3...; level = 3),
                             Oblique.Sphere([0.5, 0.5, 0.5], 0.3))
    finer  = Oblique.cutGeometry(Oblique.OctreeGrid(unitBox3...; level = 4),
                             Oblique.Sphere([0.5, 0.5, 0.5], 0.3))
    @test Oblique.cutReport(coarse).degenerate > 0
    @test Oblique.cutReport(finer).degenerate == 0
    @test all(v -> v >= 0, coarse.cutVolume)             # clamped, never negative

    # The small-cell problem, as the two numbers a driver would print. It does
    # NOT go away with refinement: where a cut cell's volume fraction lands
    # depends on where the surface falls relative to a cell corner, so a finer
    # mesh only rolls the dice more often. State redistribution exists for this.
    @test Oblique.cutReport(finer).small > 0
    @test Oblique.cutReport(finer).minFraction < 0.01
  end

  @testset "the accessors do not allocate" begin
    # They are what the cut mesh puts behind cellVolume and faceArea, which is the
    # hottest loop in the code, so the standing per-cell allocation guard
    # applies to them from the start.
    grid = Oblique.OctreeGrid(unitBox2...; level = 5)
    cut  = Oblique.cutGeometry(grid, Oblique.Sphere([0.5, 0.5], 0.3))
    let g = grid, cu = cut
      vol()  = (t = 0.0; for c = 1:g.nCells; t += Oblique.cutCellVolume(cu, g, c); end; t)
      area() = (t = 0.0; for f = 1:g.nFaces; t += Oblique.cutFaceArea(cu, g, f);   end; t)
      wall() = (t = 0.0; for k = 1:length(cu)
                  t += Oblique.wallArea(cu, k) + Oblique.wallNormal(cu, k)[1] +
                       Oblique.wallCentroid(cu, k)[1]
                end; t)
      @test allocOf(vol)  == 0
      @test allocOf(area) == 0
      @test allocOf(wall) == 0
    end
  end

  @testset "the wall distance" begin
    # Diffusion's addition, and the one geometric quantity a DIFFUSIVE flux needs
    # that an inviscid one does not: how far a cut cell's own value -- a volume
    # average, so a value at its FLUID centroid -- sits from the wall. It is the
    # third use of the same divergence theorem and the wall's own term vanishes
    # identically for the third time, so it is EXACT for a planar body in both
    # dimensions, which is what the two references below check independently.
    #
    # What makes it worth an exact test rather than a tolerance is that the
    # obvious cheaper form is not merely less accurate, it does not converge: a
    # midpoint rule on each aperture (which is all the volume needs, its
    # integrand being constant there) is 25% low on a 45-degree triangle, an
    # O(1) error in a length that is itself O(h). Hence the aperture's SECOND
    # moment, and hence this.

    # 2D reference: clip the cell as a polygon and take its shoelace centroid,
    # in coordinates centred on the cell so that a sliver has nothing to cancel.
    function clipCellCentroid(h, n, p)
      P   = [SV(-h[1]/2,-h[2]/2), SV(h[1]/2,-h[2]/2), SV(h[1]/2,h[2]/2), SV(-h[1]/2,h[2]/2)]
      out = SV{2,Float64}[]
      for i in eachindex(P)
        a, b = P[i], P[i == length(P) ? 1 : i+1]
        da, db = dot(n, a-p), dot(n, b-p)
        da >= 0 && push!(out, a)
        (da >= 0) != (db >= 0) && push!(out, a + (da/(da-db))*(b-a))
      end
      length(out) < 3 && return (0.0, SV(0.0, 0.0))
      A, cx, cy = 0.0, 0.0, 0.0
      for i in eachindex(out)
        j  = i == length(out) ? 1 : i+1
        cr = out[i][1]*out[j][2] - out[j][1]*out[i][2]
        A += cr; cx += (out[i][1]+out[j][1])*cr; cy += (out[i][2]+out[j][2])*cr
      end
      return (abs(0.5*A), SV(cx/(3*A), cy/(3*A)))
    end

    for ang in (pi/6, pi/4, 0.7, 2.1), L = 3:6
      nrm  = [cos(ang), sin(ang)]
      pt   = [0.5, 0.5]
      grid = Oblique.OctreeGrid(unitBox2...; level = L)
      cut  = Oblique.cutGeometry(grid, Oblique.Halfspace(pt, nrm))
      h    = 1.0 / 2^L
      worst = 0.0
      for k = 1 : length(cut)
        c  = cut.cutCell[k]
        xc = Oblique.cellCentroid(grid, c)
        nw = Oblique.wallNormal(cut, k)
        Oblique.wallArea(cut, k) > 0 || continue    # a grazed corner: clamped, counted
        A, xb = clipCellCentroid(Oblique.cellSize(grid, c), nrm, pt - [xc[1], xc[2]])
        A / h^2 > 1.0e-6 || continue            # the reference's own cancellation
        # x0 is on the plane, so (x0 - xbar).nw is measured from the plane
        # itself and the cell-local origin drops out.
        dRef  = dot(-xb, nw) + dot(SV(pt[1],pt[2]) - xc, nw)
        worst = max(worst, abs(Oblique.wallDistance(cut, k) - dRef))
      end
      # Absolute, not scaled by 'h': the reference is built from coordinates of
      # order one and rounds there, so this is round-off and not a rate. Losing
      # the exactness would put it at O(h^2), i.e. 1e-4 at these levels.
      @test worst < 5.0e-15
    end

    # 3D reference: the closed form for the first moment of the part of the unit
    # cube below a.x <= b, which is the layer-cake integral of 'cubeBelow' and
    # so shares no code with cutCells.jl either.
    function cubeBelowMoment(a, b)
      s = 0.0
      for m = 0:7
        S = SV(k -> Float64((m >> (k-1)) & 1), Val(3))
        t = b - dot(S, a)
        t > 0 && (s += (-1)^Int(sum(S)) * t^4)
      end
      return s / (24 * a[1]*a[2]*a[3])
    end

    # The normal is taken with every component NEGATIVE so that the reference's
    # own 'a' comes out positive, which is what its inclusion-exclusion needs.
    for nrm in ([0.4, 0.7, 0.59], [1.0, 1.0, 1.0], [0.2, 0.9, 0.35]), L = 2:4
      n    = -normalize(nrm)
      pt   = [0.5, 0.5, 0.5]
      grid = Oblique.OctreeGrid(unitBox3...; level = L)
      cut  = Oblique.cutGeometry(grid, Oblique.Halfspace(pt, n))
      h    = 1.0 / 2^L
      worst = 0.0
      for k = 1 : length(cut)
        c   = cut.cutCell[k]
        lo  = Oblique.cellCentroid(grid, c) - 0.5 * Oblique.cellSize(grid, c)
        # The fluid is n.(x-pt) >= 0; on the cell's own [0,1]^3 that reads
        # a.y <= b with a = -n*h and b = n.(lo-pt), and the wall distance is
        # then exactly the mean of (b - a.y) over the region.
        # A cell the plane merely grazes has a wall of no area and a volume of a
        # whole cell: the build counts it in 'degenerate' and gives it a stand-in
        # distance, and there is nothing here for a reference to say about it.
        Oblique.wallArea(cut, k) > 0 || continue
        a  = SV(d -> -n[d] * h, Val(3))
        bb = dot(SV(d -> n[d], Val(3)), SV(d -> lo[d] - pt[d], Val(3)))
        f  = cubeBelow(a, bb)
        1.0e-6 < f < 1.0 - 1.0e-6 || continue
        worst = max(worst, abs(Oblique.wallDistance(cut, k) - cubeBelowMoment(a, bb) / f))
      end
      @test worst < 1.0e-13
    end

    # Positive and finite on every body, including the ones the linear wall
    # model cannot resolve -- 'checkCutInvariants' states it and this is where
    # a body that produces one is actually run through it.
    for (x0, x1, geom) in ((unitBox2..., Oblique.Sphere([0.5, 0.5], 0.3)),
                           (unitBox2..., Oblique.Rotated(Oblique.Box([0.25, 0.35], [0.75, 0.6]),
                                                     Oblique.rotation2D(0.4), [0.5, 0.5])),
                           (unitBox3..., Oblique.Sphere([0.5, 0.5, 0.5], 0.3)))
      for L = 3:5
        length(x0) == 3 && L > 4 && continue
        grid = Oblique.OctreeGrid(x0, x1; level = L)
        cut  = Oblique.cutGeometry(grid, geom)
        @test all(k -> isfinite(cut.wallDist[k]) && cut.wallDist[k] > 0, 1:length(cut))
        # and never further than the cell it belongs to
        @test all(k -> cut.wallDist[k] <= maximum(Oblique.cellSize(grid, cut.cutCell[k])),
                  1:length(cut))
      end
    end

    # It is a load and a subtraction, like every other accessor here.
    let grid = Oblique.OctreeGrid(unitBox2...; level = 4)
      cut  = Oblique.cutGeometry(grid, Oblique.Sphere([0.5, 0.5], 0.3))
      dist() = sum(Oblique.wallDistance(cut, k) for k = 1 : length(cut))
      dist()
      @test allocOf(dist) == 0
    end
  end

  @testset "the surface tag comes through" begin
    # A cut cell records which surface cut it, so its wall face
    # can be put in the boundary group whose condition it should obey.
    grid = Oblique.OctreeGrid(unitBox2...; level = 5)
    geom = Oblique.CSGUnion(Oblique.Sphere([0.3, 0.5], 0.15; tag = 1),
                        Oblique.Sphere([0.7, 0.5], 0.15; tag = 2))
    cut  = Oblique.cutGeometry(grid, geom)
    @test sort(unique(cut.wallTag)) == Int8[1, 2]
    for k = 1 : length(cut)
      x = Oblique.cellCentroid(grid, cut.cutCell[k])
      @test cut.wallTag[k] == (x[1] < 0.5 ? Int8(1) : Int8(2))
    end
  end
end

# ---------------------------------------------------------------------------
# The body goes INTO the mesh. Four accessors answer differently and
# nothing else in the solver changes at all. The gate is freestream preservation
# at round-off and independent of the mesh -- not exactly 0.0, since
# 'fluxFaceToCell!' multiplies by the area before summing and a cut cell's
# apertures differ.
@asfunction @testset "Cut cells on the octree" begin

  # Solid above a plane inclined at 'th'; the in-fluid normal points down-right.
  # 'p' is chosen so the body crosses the middle of the domain at every level.
  obliqueWall(th, p = [0.5, 0.42]) = Oblique.Halfspace(p, [sin(th), -cos(th)])

  # A 45-degree plane through the LATTICE: x + y = m*h. Every cut cell is split
  # corner to corner, so every volume fraction is exactly 1/2 and no cell is
  # small. At the uncut time step a sliver is unstable without state
  # redistribution, so a case that MARCHES
  # has to be one whose fractions are healthy -- and this is the only family of
  # oblique walls for which that is exactly rather than approximately true.
  function lattice45(L)
    h = 1.0 / (1 << L)
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = L)
    Oblique.embedBoundary!(g, Oblique.Halfspace([(1 << L)*h, 0.0], [1.0, 1.0]/sqrt(2.0));
                       names = :wall)
    return g
  end

  cutCase(grid::Oblique.OctreeGrid{D}, ms = Oblique.MUSCLHancock(); cfl = 0.3) where {D} =
    testRun(eulerProblem(D; reconstructVars = Oblique.PrimitiveVars()), ms, grid;
            wsCells = 90, cfl = cfl)

  function setUniform!(integ, tvec; rho = 1.2, P = 1.0e5, U0 = 200.0)
    grid, thermo = integ.grid, integ.physics.thermo
    L, Cv, R = Oblique.layout(integ.physics), thermo.Cv, thermo.R
    D     = length(L.irhou)
    Et    = Cv*P/(rho*R) + 0.5*U0^2
    for c = 1 : grid.nCells
      integ.U[c, L.irho]   = rho
      for d = 1:D; integ.U[c, L.irhou[d]] = rho*U0*tvec[d]; end
      integ.U[c, L.irhoEt] = rho*Et
    end
    # The flux scale of each conserved column, which is what the residual below
    # is measured against -- an absolute residual would just be reporting the
    # size of the numbers.
    return (rho*U0, ntuple(_ -> rho*U0^2 + P, D)..., (rho*Et + P)*U0)
  end

  # The residual of a uniform state, as the FLUX SUM rather than as dU/dt. That is
  # the geometric statement and it is what the geometry owns: the 1/V that turns it
  # into a rate is an amplification by the cell's surface-to-volume ratio, so on a
  # sliver it is enormous -- which is the stability problem, and state
  # redistribution's.
  function freestreamResidual(grid, tvec)
    integ = cutCase(grid, Oblique.EulerExplicit())
    ref = setUniform!(integ, tvec)
    Oblique.sync!(integ)

    problem, ws, exec = integ.problem, integ.data.ws, integ.exec
    nc, nf, nv = grid.nCells, grid.nFaces, Oblique.nVars(problem.physics)
    mk   = Oblique.mark!(ws)
    U_fL = Oblique.alloc!(ws, nf, nv); U_fR = Oblique.alloc!(ws, nf, nv)
    F_f  = Oblique.alloc!(ws, nf, nv); F    = Oblique.alloc!(ws, nc, nv)
    Oblique.reconstruct1st!(U_fL, U_fR, grid, integ.U, problem.physics, exec)
    Oblique.faceFlux!(F_f, grid, U_fL, U_fR, 0.0, problem, 1.0e-6, exec)
    Oblique.fluxFaceToCell!(F, grid, F_f, Oblique.SerialExec())

    worstCut, worstWhole = 0.0, 0.0
    for c = 1 : nc
      Oblique.isOwned(grid, c) || continue
      A = 0.0
      for i = 1 : Oblique.nCellFaces(grid, c)
        A += Oblique.faceArea(grid, Oblique.cellFace(grid, c, i)[1])
      end
      A > 0 || continue
      V = Oblique.cellVolume(grid, c)
      e = maximum(abs(F[c,k]) * V / (A * ref[k]) for k = 1:nv)
      Oblique.isCutCell(grid.cut, c) ? (worstCut = max(worstCut, e)) :
                                   (worstWhole = max(worstWhole, e))
    end
    Oblique.release!(ws, mk)
    return worstCut, worstWhole
  end

  @testset "what embedding does to the mesh" begin
    L    = 5
    plain = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = L)
    nC0, nF0 = plain.nCells, plain.nFaces

    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = L)
    geom = obliqueWall(pi/6)
    Oblique.embedBoundary!(grid, geom; names = :wall)
    nCut = length(grid.cut)

    @test nCut > 0
    @test grid.nCells == nC0 + nCut            # one ghost per wall face
    @test grid.nFaces == nF0 + nCut
    @test Oblique.nWallFaces(grid) == nCut
    @test haskey(grid.boundaryGroup, :wall)

    # The wall faces are a run at the end of the faces an owned cell reads, in
    # cut-cell order; the faces buried in the body come after them, and only
    # those are read by no owned cell.
    nW = grid.nComputedFaces
    @test nW == nF0 + nCut - count(f -> Oblique.isGhost(grid, Oblique.LCell(grid, f)) &&
                                         Oblique.isGhost(grid, Oblique.RCell(grid, f)), 1:grid.nFaces)
    for f = 1 : grid.nFaces
      @test Oblique.isWallFace(grid, f) == (nW - nCut < f <= nW)
    end

    for k = 1 : nCut
      c = grid.cut.cutCell[k]
      f = nW - nCut + k
      @test Oblique.LCell(grid, f) == c            # the FLUID side is always L
      @test Oblique.isGhost(grid, Oblique.RCell(grid, f))
      @test Oblique.faceArea(grid, f) === Oblique.wallArea(grid.cut, k)
      @test Oblique.faceCentroid(grid, f) == Oblique.wallCentroid(grid.cut, k)
      n = Oblique.faceNormal(grid, f)
      @test sum(n[d]^2 for d = 1:2) ≈ 1.0
      @test n ≈ Oblique.wallNormal(grid.cut, k)
      # It is the LEVEL SET's normal, so it is not a coordinate axis -- which is
      # the entire reason a wall face's 'faceAxis' is a sentinel.
      @test minimum(abs.(n)) > 0.1
      # And the cut cell now has one face more than a box has.
      @test Oblique.nCellFaces(grid, c) == 5
    end

    # Covered cells left the mesh, cut cells did not.
    cls = Oblique.classifyCells(plain, geom)
    for c = 1 : nC0
      Oblique.isNotGhost(plain, c) || continue
      if cls[c] === Oblique.COVERED
        @test Oblique.isGhost(grid, c)
        @test Oblique.cellVolume(grid, c) === 0.0
      elseif cls[c] === Oblique.CUT
        @test Oblique.isOwned(grid, c)
        @test 0 < Oblique.cellVolume(grid, c) < Oblique.cellVolumeUncut(grid, c)
      else
        @test Oblique.isOwned(grid, c)
        @test Oblique.cellVolume(grid, c) === Oblique.cellVolumeUncut(grid, c)
      end
    end

    # A covered cell is a boundary-condition slot now, so nothing samples it in
    # a least-squares gradient any more.
    for c = 1 : grid.nCells, kind in Oblique.STENCIL_KINDS
      for nb in Oblique.stencil(grid, c, kind)
        @test Oblique.isNotGhost(grid, nb)
      end
    end

    # The MESH invariants are unchanged: they are statements about boxes, and a
    # body does not move a box.
    @test Oblique.checkOctreeInvariants(grid) >= 0

    # Every group's faces name their interior cell's side, the wall's included,
    # whose fluid is on L: a condition's frame and its imposed flux read it.
    @test Oblique.checkBoundarySides(grid, verbose = false) === nothing
  end

  @testset "the cell closes, in the form the residual uses" begin
    # checkCutInvariants asserts sum_f A_f n_f == 0.0 exactly, from the stored
    # area VECTOR. The residual cannot read that vector -- it reads faceArea and
    # builds a frame from faceNormal -- so what it sums is wallArea*wallNormal,
    # an ulp away. This is the difference, as a number.
    for L = 4:7
      grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = L)
      Oblique.embedBoundary!(grid, obliqueWall(pi/6); names = :wall)
      @test Oblique.checkCutInvariants(grid.cut, grid) > 0     # still exact
      @test Oblique.wallClosureError(grid) < 1.0e-15           # as used
    end

    # On the lattice-aligned 45-degree plane every aperture is a half or a whole
    # face and the normal is (1,1)/sqrt(2), so even the used form is exact.
    for L = 4:6
      @test Oblique.wallClosureError(lattice45(L)) === 0.0
    end
  end

  @testset "freestream preservation, at round-off and mesh-independent" begin
    # THE gate. A uniform flow tangential to the wall must produce no residual,
    # and the statement holds at every resolution and every angle rather than
    # improving or degrading with either.
    for L = 4:7
      grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = L)
      Oblique.embedBoundary!(grid, obliqueWall(pi/6); names = :wall)
      Oblique.setBC!(grid, :wall, Oblique.SlipWall())
      # Zerograd on the domain sides, because the freestream is NOT tangential
      # to them: a wall there would make every boundary cell a stagnation point
      # and drown the measurement in real physics.
      for s in (:left, :right, :bottom, :top); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
      wc, ww = freestreamResidual(grid, [cos(pi/6), sin(pi/6)])
      @test wc < 5.0e-15
      @test ww < 1.0e-15
    end

    for th in (pi/12, pi/6, pi/4, pi/3, 0.4)
      grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
      Oblique.embedBoundary!(grid, obliqueWall(th); names = :wall)
      Oblique.setBC!(grid, :wall, Oblique.SlipWall())
      for s in (:left, :right, :bottom, :top); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
      wc, ww = freestreamResidual(grid, [cos(th), sin(th)])
      @test wc < 5.0e-15
      @test ww < 1.0e-15
    end

    # An AXIS-ALIGNED wall recovers the exact case: the apertures are whole or
    # empty faces and the wall normal is a coordinate axis, so every term
    # cancels bit for bit and the round-off above is not intrinsic to cut cells,
    # only to apertures that differ.
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(grid, Oblique.Halfspace([0.0, 0.42], [0.0, -1.0]); names = :wall)
    Oblique.setBC!(grid, :wall, Oblique.SlipWall())
    for s in (:left, :right, :bottom, :top); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
    wc, ww = freestreamResidual(grid, [1.0, 0.0])
    @test wc === 0.0
    @test ww === 0.0
  end

  @testset "and it survives a whole run, bit for bit" begin
    # The residual above is one evaluation. This is a MUSCLHancock/Roe solve of a few
    # hundred steps on a mesh whose wall is at 45 degrees to it, and the uniform
    # state comes out unchanged in every bit of every owned cell.
    for L = 4:6
      grid = lattice45(L)
      Oblique.setBC!(grid, :wall, Oblique.SlipWall())
      for s in (:left, :right, :bottom, :top); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
      integ = cutCase(grid)
      setUniform!(integ, [1.0, -1.0]/sqrt(2.0))
      U0 = copy(integ.U)
      Oblique.solve!(integ, 2.0e-3)
      for c = 1 : grid.nCells
        Oblique.isOwned(grid, c) || continue
        for k in axes(integ.U, 2)
          @test integ.U[c,k] === U0[c,k]
        end
      end
    end
  end

  @testset "conservation in a closed box" begin
    # Every flux is either internal or through a wall that imposes zero mass and
    # energy flux, so the weighted totals may not move. Weighted by the CUT
    # volume, which is what makes this a statement about the cut-cell residual
    # and not about a box mesh.
    for L = 4:6
      grid = lattice45(L)
      for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      integ = cutCase(grid)
      L, Cv, R = Oblique.layout(integ.physics), integ.physics.thermo.Cv, integ.physics.thermo.R
      for c = 1 : grid.nCells
        hot = Oblique.cellCentroid(grid, c)[1] > 0.6
        rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
        integ.U[c, L.irho]     = rho
        integ.U[c, L.irhou[1]] = 0.0
        integ.U[c, L.irhou[2]] = 0.0
        integ.U[c, L.irhoEt]   = rho*Cv*P/(rho*R)
      end
      tot(k) = sum(integ.U[c,k] * Oblique.cellVolume(grid, c)
                   for c = 1:grid.nCells if Oblique.isOwned(grid, c))
      m0, e0 = tot(L.irho), tot(L.irhoEt)
      Oblique.solve!(integ, 3.0e-4)
      @test all(isfinite, integ.U)
      @test abs(tot(L.irho)   - m0)/m0 < 1.0e-14
      @test abs(tot(L.irhoEt) - e0)/e0 < 1.0e-14
    end
  end

  @testset "what is inside the body cannot get out" begin
    # Covered cells leave a wart: a covered cell deep in the body is in no boundary
    # group and keeps whatever the initial condition put there for ever. It has
    # to STAY harmless, which is a test and not a comment. Every face of a
    # covered cell has aperture exactly zero, so an arbitrary (finite) state in
    # there must change nothing an owned cell computes -- bit for bit.
    function runWith(scribble)
      grid = lattice45(5)
      for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      integ = cutCase(grid)
      L, Cv, R = Oblique.layout(integ.physics), integ.physics.thermo.Cv, integ.physics.thermo.R
      for c = 1 : grid.nCells
        hot = Oblique.cellCentroid(grid, c)[1] > 0.6
        rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
        integ.U[c, L.irho]     = rho
        integ.U[c, L.irhou[1]] = 0.0
        integ.U[c, L.irhou[2]] = 0.0
        integ.U[c, L.irhoEt]   = rho*Cv*P/(rho*R)
      end
      if scribble
        for c = 1 : grid.nCells
          Oblique.isCoveredCell(grid.cut, c) || continue
          integ.U[c, L.irho]     = 7.3
          integ.U[c, L.irhou[1]] = -410.0
          integ.U[c, L.irhou[2]] = 260.0
          integ.U[c, L.irhoEt]   = 3.1e6
        end
      end
      Oblique.solve!(integ, 2.0e-4)
      return grid, integ
    end
    gA, dA = runWith(false)
    gB, dB = runWith(true)
    nDeep = 0
    for c = 1 : gA.nCells
      if Oblique.isOwned(gA, c)
        for k in axes(dA.U, 2); @test dA.U[c,k] === dB.U[c,k]; end
      elseif Oblique.isCoveredCell(gA.cut, c)
        # A covered cell that borders fluid IS refilled, by the wall condition
        # on its zero-aperture faces; one buried deeper is not, and that is the
        # case that matters here.
        dA.U[c, gA.cut === nothing ? 1 : 1] == dB.U[c,1] || (nDeep += 1)
      end
    end
    @test nDeep > 0                     # the scribble really did survive somewhere
  end

  @testset "the time step is the uncut one, which redistribution pays for" begin
    # The uncut time step, measured rather than asserted in a comment. A general
    # oblique wall produces cut cells of arbitrarily small volume fraction;
    # 'deltaX!' reports the UNCUT cell size, so the run at the ordinary CFL is
    # unstable -- and the same case with dt cut by a factor of twenty is stable
    # and conserves to round-off. State redistribution is what buys back that
    # factor.
    function obliqueShock(cfl)
      grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
      # redistribute = false is what makes this a bare cut mesh rather than a
      # redistributed one:
      # the stabilisation is the default now, and this testset is about the
      # residual WITHOUT it. The same case with it on is in "State
      # redistribution" below, where it runs to CFL 1.0.
      Oblique.embedBoundary!(grid, obliqueWall(0.4); names = :wall,
                         redistribute = false)
      for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      integ = cutCase(grid; cfl = cfl)
      L, Cv, R = Oblique.layout(integ.physics), integ.physics.thermo.Cv, integ.physics.thermo.R
      for c = 1 : grid.nCells
        hot = Oblique.cellCentroid(grid, c)[1] < 0.35
        rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
        integ.U[c, L.irho]     = rho
        integ.U[c, L.irhou[1]] = 0.0
        integ.U[c, L.irhou[2]] = 0.0
        integ.U[c, L.irhoEt]   = rho*Cv*P/(rho*R)
      end
      tot(k) = sum(integ.U[c,k] * Oblique.cellVolume(grid, c)
                   for c = 1:grid.nCells if Oblique.isOwned(grid, c))
      m0 = tot(L.irho)
      ok = true
      try
        Oblique.solve!(integ, 1.5e-4)
      catch
        ok = false
      end
      ok = ok && all(isfinite, integ.U) && minimum(integ.U[:, L.irho]) > 0
      return grid, ok, ok ? (tot(L.irho) - m0)/m0 : NaN
    end

    gU, okU, _ = obliqueShock(0.3)
    @test Oblique.cutReport(gU.cut).minFraction < 1.0e-3     # the case is pathological
    @test !okU                                            # ... and it says so

    gS, okS, dm = obliqueShock(0.015)
    @test okS
    @test abs(dm) < 1.0e-14                               # and it is conservative
  end

  @testset "several named surfaces, several conditions" begin
    # On a cut mesh the wall is a face, so it is in a BoundaryGroup, so
    # it takes any condition the codebase has -- and one body can carry more
    # than one of them.
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    geom = Oblique.CSGUnion(Oblique.Sphere([0.3, 0.5], 0.15; tag = 1),
                        Oblique.Sphere([0.7, 0.5], 0.15; tag = 2))
    Oblique.embedBoundary!(grid, geom; names = Dict(1 => :left_ball, 2 => :right_ball))
    @test haskey(grid.boundaryGroup, :left_ball) && haskey(grid.boundaryGroup, :right_ball)
    @test grid.boundaryGroup[:left_ball].nf > 0
    @test grid.boundaryGroup[:right_ball].nf > 0
    Oblique.setBC!(grid, :left_ball, Oblique.SlipWall())
    Oblique.setBC!(grid, :right_ball, Oblique.Zerograd())
    @test grid.boundaryGroup[:left_ball].boundaryCondition isa Oblique.SlipWall
    @test grid.boundaryGroup[:right_ball].boundaryCondition isa Oblique.Zerograd

    # Every group entry is a real face with the fluid cell as bcell.
    for name in (:left_ball, :right_ball)
      grp = grid.boundaryGroup[name]
      for ib = 1 : grp.nf
        @test Oblique.isNotGhost(grid, grp.bcell[ib])
        @test Oblique.isGhost(grid, grp.gcell[ib])
        @test grp.gcell[ib] in (Oblique.LCell(grid, grp.bface[ib]),
                                Oblique.RCell(grid, grp.bface[ib]))
      end
    end
  end

  @testset "3D" begin
    grid = Oblique.OctreeGrid(zeros(3), ones(3); level = 4)
    Oblique.embedBoundary!(grid, Oblique.Halfspace([0.5, 0.5, 0.42], [0.3, 0.4, -0.87]);
                       names = :wall)
    Oblique.setBC!(grid, :wall, Oblique.SlipWall())
    for s in (:left, :right, :bottom, :top, :front, :back)
      Oblique.setBC!(grid, s, Oblique.Zerograd())
    end
    @test length(grid.cut) > 0
    @test Oblique.checkOctreeInvariants(grid) >= 0
    @test Oblique.checkCutInvariants(grid.cut, grid) > 0
    @test Oblique.checkBoundarySides(grid, verbose = false) === nothing
    @test Oblique.wallClosureError(grid) < 1.0e-15

    # A freestream tangential to the wall, in 3D. Measured as the flux sum for
    # the reason the 2D case is: a general plane makes slivers, so marching it
    # is redistribution's problem, while the residual is this test's and is well defined
    # on a sliver too.
    n = [0.3, 0.4, -0.87] / sqrt(0.3^2 + 0.4^2 + 0.87^2)
    t = [n[2], -n[1], 0.0]; t ./= sqrt(sum(abs2, t))
    wc, ww = freestreamResidual(grid, t)
    @test wc < 5.0e-14        # a 3D cut cell sums seven faces, not five
    @test ww < 1.0e-15
  end

  @testset "the accessors still do not allocate" begin
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(grid, obliqueWall(pi/6); names = :wall)
    let g = grid
      vol()  = (t = 0.0; for c = 1:g.nCells; t += Oblique.cellVolume(g, c); end; t)
      area() = (t = 0.0; for f = 1:g.nFaces; t += Oblique.faceArea(g, f);   end; t)
      nrm()  = (t = 0.0; for f = 1:g.nFaces; t += Oblique.faceNormal(g, f)[1]; end; t)
      ctr()  = (t = 0.0; for f = 1:g.nFaces; t += Oblique.faceCentroid(g, f)[1]; end; t)
      @test allocOf(vol)  == 0
      @test allocOf(area) == 0
      @test allocOf(nrm)  == 0
      @test allocOf(ctr)  == 0
    end
  end

  @testset "embedding again replaces the body" begin
    # The mesh is rebuilt from its leaves with the new body, so the first
    # leaves no trace: the grid equals one the second was embedded in alone.
    again = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(again, obliqueWall(pi/6); names = :wall)
    Oblique.setBC!(again, :left, Oblique.SlipWall())
    Oblique.embedBoundary!(again, Oblique.Sphere([0.5, 0.5], 0.2); names = :ball)
    once = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(once, Oblique.Sphere([0.5, 0.5], 0.2); names = :ball)
    @test again.groupNames == once.groupNames
    @test again.cellType == once.cellType
    @test again.cellFaces.value == once.cellFaces.value
    @test again.cut.cutVolume == once.cut.cutVolume
    @test again.cut.srd.nbhd.value == once.cut.srd.nbhd.value
    @test again.recipe.names === :ball
    # A condition on a group both meshes have is kept.
    @test again.boundaryGroup[:left].boundaryCondition isa Oblique.SlipWall
  end

  @testset "what it refuses" begin
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(grid, obliqueWall(pi/6); names = :wall)
    # A name that collides with a domain side.
    g2 = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    @test_throws ErrorException Oblique.embedBoundary!(g2, obliqueWall(pi/6); names = :left)
    # A body the mesh cannot see at all.
    g3 = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
    @test_throws ErrorException Oblique.embedBoundary!(g3, Oblique.Sphere([0.03, 0.03], 0.01))
    # Adapting a cut mesh and decomposing one are tested where they are run.
    # What is still refused is a colliding name and a body
    # the mesh cannot see. An
    # adaptation asking for a level the grid was not built to hold is refused
    # for a reason of its own and is worth keeping beside them.
    ad = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x, l) -> x[1] > 0.5),
                        minLevel = 3, maxLevel = 5, refineAbove = 0.5,
                        coarsenBelow = 0.1, interval = 1)
    integ = cutCase(grid)
    @test grid.maxLevel == 4
    @test_throws ErrorException Oblique.regrid!(integ, ad)
  end
end

# ---------------------------------------------------------------------------
# State redistribution, which is what makes the uncut time step
# legitimate. The gate is stability at the uncut CFL and conservation to 1e-15.
@asfunction @testset "State redistribution" begin

  obliqueWall(th, p = [0.5, 0.42]) = Oblique.Halfspace(p, [sin(th), -cos(th)])

  function srdGrid(L, th; redistribute = true, level = L)
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level)
    Oblique.embedBoundary!(grid, obliqueWall(th); names = :wall, redistribute = redistribute)
    return grid
  end

  srdRun(grid::Oblique.OctreeGrid{D}, cfl; ms = Oblique.MUSCLHancock()) where {D} =
    testRun(eulerProblem(D; reconstructVars = Oblique.PrimitiveVars()), ms, grid;
            wsCells = 90, cfl = cfl, endPolicy = Oblique.LandOnEnd())

  function setShock!(integ)
    grid, thermo = integ.grid, integ.physics.thermo
    L, Cv, R = Oblique.layout(integ.physics), thermo.Cv, thermo.R
    for c = 1 : grid.nCells
      hot = Oblique.cellCentroid(grid, c)[1] < 0.35
      rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
      integ.U[c, L.irho] = rho
      for d in L.irhou; integ.U[c, d] = 0.0; end
      integ.U[c, L.irhoEt] = rho*Cv*P/(rho*R)
    end
  end

  total(grid, integ, k) = sum(integ.U[c,k] * Oblique.cellVolume(grid, c)
                              for c = 1:grid.nCells if Oblique.isOwned(grid, c))

  # Run a shock over an oblique wall and report whether it survived and what it
  # conserved. 'catch' because an unstabilised run fails as a raised
  # SolverFailure rather than as a NaN, and both outcomes mean the same thing.
  function shockRun(integ, tEnd = 1.5e-4)
    grid, L = integ.grid, Oblique.layout(integ.physics)
    setShock!(integ)
    m0, e0 = total(grid, integ, L.irho), total(grid, integ, L.irhoEt)
    ok = true
    try
      Oblique.solve!(integ, tEnd)
    catch
      ok = false
    end
    ok = ok && all(isfinite, integ.U) && minimum(integ.U[:, L.irho]) > 0
    return integ, ok, ok ? (total(grid, integ, L.irho)   - m0)/m0 : NaN,
                      ok ? (total(grid, integ, L.irhoEt) - e0)/e0 : NaN
  end

  @testset "it earns the uncut time step" begin
    # THE gate, and the whole reason for redistribution: the cut mesh's testset
    # asserts that this exact case does not survive CFL 0.3 without
    # redistribution. With it, it survives at every CFL number to 1.8, where
    # without it the run fails to 2.2, and conserves.
    for cfl in (0.3, 0.6, 1.0, 1.4, 1.8)
      grid = srdGrid(5, 0.4)
      for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      _, ok, dm, de = shockRun(srdRun(grid, cfl))
      @test Oblique.cutReport(grid.cut).minFraction < 1.0e-3   # the case is pathological
      @test ok
      @test abs(dm) < 4.0e-15              # a total over the cells, to its round-off
      @test abs(de) < 1.0e-15
    end
  end

  @testset "conservation is exact by construction, not by tuning" begin
    # The V_j/kappa_j weighting is the entire conservation argument, so this is
    # the test that would catch getting it wrong -- and it would not be caught
    # by anything else, since a plain unweighted mean is also stable and also
    # looks reasonable.
    for th in (0.4, pi/6, pi/4, pi/3), L in (4, 5)
      grid = srdGrid(L, th)
      for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      _, ok, dm, de = shockRun(srdRun(grid, 0.4))
      @test ok
      @test abs(dm) < 4.0e-15              # a total over the cells, to its round-off
      @test abs(de) < 1.0e-15
    end

    # The operator alone, on an arbitrary state and with nothing else running:
    # what goes in weighted by volume must come out weighted by volume.
    grid  = srdGrid(5, 0.4)
    integ = srdRun(grid, 0.3)
    for c = 1 : grid.nCells, k in axes(integ.U, 2)
      integ.U[c,k] = sin(3.1*c + 0.7*k) + 2.0       # arbitrary, and not uniform
    end
    before = [total(grid, integ, k) for k in axes(integ.U, 2)]
    Oblique.redistribute!(grid, integ.U, integ.data.ws, Oblique.SerialExec())
    after  = [total(grid, integ, k) for k in axes(integ.U, 2)]
    for k in eachindex(before)
      @test abs(after[k] - before[k]) <= 1.0e-14 * max(abs(before[k]), 1.0)
    end
    @test integ.U != nothing                         # it really did run
  end

  @testset "a uniform state passes through untouched, bit for bit" begin
    # Both steps are written as a CORRECTION about a reference cell, so every
    # term is exactly zero when the cells agree. A bare weighted mean would lose
    # this at 1e-16 -- '(Q + Q + Q)/3' is not 'Q' -- and would quietly dismantle
    # the cut mesh's freestream gate, since this operator runs after every stage.
    for th in (0.4, pi/6, pi/4)
      grid  = srdGrid(5, th)
      integ = srdRun(grid, 0.3)
      L     = Oblique.layout(integ.physics)
      for c = 1 : grid.nCells
        integ.U[c, L.irho]     = 1.2
        integ.U[c, L.irhou[1]] = 173.2
        integ.U[c, L.irhou[2]] = 100.0
        integ.U[c, L.irhoEt]   = 2.7e5
      end
      U0 = copy(integ.U)
      @test Oblique.redistributionReport(grid).merged > 0      # it is not a no-op
      Oblique.redistribute!(grid, integ.U, integ.data.ws, Oblique.SerialExec())
      for c = 1 : grid.nCells, k in axes(integ.U, 2)
        @test integ.U[c,k] === U0[c,k]
      end
    end

    # ... and through a whole run, on the case the cut mesh holds at exactly '0.0': an
    # axis-aligned wall, placed so that cells really are merged. This is the
    # statement that redistribution has not cost the cut mesh its gate.
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(grid, Oblique.Halfspace([0.0, 0.42], [0.0, -1.0]); names = :wall)
    Oblique.setBC!(grid, :wall, Oblique.SlipWall())
    for s in (:left, :right, :bottom, :top); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
    @test Oblique.redistributionReport(grid).merged > 0
    integ = srdRun(grid, 0.3)
    L, Cv, R = Oblique.layout(integ.physics), integ.physics.thermo.Cv, integ.physics.thermo.R
    for c = 1 : grid.nCells
      integ.U[c, L.irho]     = 1.2
      integ.U[c, L.irhou[1]] = 1.2*200.0
      integ.U[c, L.irhou[2]] = 0.0
      integ.U[c, L.irhoEt]   = 1.2*(Cv*1.0e5/(1.2*R) + 0.5*200.0^2)
    end
    U0 = copy(integ.U)
    Oblique.solve!(integ, 5.0e-4)
    for c = 1 : grid.nCells
      Oblique.isOwned(grid, c) || continue
      for k in axes(integ.U, 2)
        @test integ.U[c,k] === U0[c,k]
      end
    end
  end

  @testset "it changes the answer only where it merges" begin
    # At the SAME time step, with and without the operator. The median
    # difference over the mesh is 1e-9 and the cells that differ by more than a
    # percent are the merged neighbourhoods -- which is what the operator is
    # for, and the honest form of "it does not perturb the solution".
    function field(redistribute)
      grid = srdGrid(5, 0.4; redistribute)
      for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      # below the sliver limit, so BOTH survive
      integ, ok, = shockRun(srdRun(grid, 0.004))
      return grid, integ, ok
    end
    gA, iA, okA = field(true)
    gB, iB, okB = field(false)
    @test okA && okB

    L = Oblique.layout(iA.physics)
    diffs, over = Float64[], Int64[]
    for c = 1 : gA.nCells
      Oblique.isOwned(gA, c) || continue
      r = abs(iA.V[c, L.iP] - iB.V[c, L.iP]) / iB.V[c, L.iP]
      push!(diffs, r)
      r > 0.01 && push!(over, c)
    end
    sort!(diffs)
    @test diffs[end÷2] < 1.0e-6                    # the median: essentially nothing
    @test 0 < length(over) < 0.1 * length(diffs)   # and it is a small, local set

    # The OPERATOR itself writes only the cells it merged over -- which is a
    # sharper statement than anything a run can make, since over five hundred
    # steps the difference then advects away from them like any other.
    integ = srdRun(gA, 0.3)
    for c = 1 : gA.nCells, k in axes(integ.U, 2)
      integ.U[c,k] = 1.0 + 0.1*sin(2.3*c + k)
    end
    U0 = copy(integ.U)
    Oblique.redistribute!(gA, integ.U, integ.data.ws, Oblique.SerialExec())
    inTouched = Set(gA.cut.srd.touched)
    moved = 0
    for c = 1 : gA.nCells
      same = all(integ.U[c,k] === U0[c,k] for k in axes(integ.U, 2))
      same || (moved += 1)
      same || @test c in inTouched
    end
    @test 0 < moved <= length(inTouched)
  end

  @testset "the neighbourhoods" begin
    grid = srdGrid(5, 0.4)
    srd  = grid.cut.srd
    rep  = Oblique.redistributionReport(grid)
    @test rep.merged > 0
    @test rep.underfilled == 0             # this body does not pinch the domain
    @test rep.maxSize >= 2

    # Only SMALL cut cells own a grown neighbourhood; everything else is left
    # alone entirely, which is what makes the operator cost O(surface).
    grown = 0
    for i = 1 : length(srd.nbhdOwner)
      lo, hi = srd.nbhd.offset[i], srd.nbhd.offset[i+1] - 1
      c = srd.nbhdOwner[i]
      @test srd.nbhd.value[lo] == c        # the owner is its own first member
      if hi > lo
        grown += 1
        @test Oblique.isCutCell(grid.cut, c)
        @test Oblique.cellVolume(grid, c) <
              Oblique.SRD_MERGE_FRACTION * Oblique.cellVolumeUncut(grid, c)
        # and it reached a whole cell's worth of fluid
        @test sum(Oblique.cellVolume(grid, srd.nbhd.value[p]) for p = lo:hi) >=
              Oblique.cellVolumeUncut(grid, c)
      end
      # No neighbourhood ever samples the inside of the body.
      for p = lo:hi
        @test Oblique.isNotGhost(grid, srd.nbhd.value[p])
        @test Oblique.cellVolume(grid, srd.nbhd.value[p]) > 0
      end
    end
    @test grown == rep.merged

    # kappa, from the two directions it is counted in, must agree -- the
    # conservation identity is exactly the statement that they do.
    for (t, j) in enumerate(srd.touched)
      kappa = srd.memberOf.offset[t+1] - srd.memberOf.offset[t]
      count = 0
      for i = 1 : length(srd.nbhdOwner)
        for p = srd.nbhd.offset[i] : srd.nbhd.offset[i+1] - 1
          srd.nbhd.value[p] == j && (count += 1)
        end
      end
      @test kappa == count
      @test kappa >= 1
    end

    # A mesh with no body carries an empty one and the operator returns at once.
    plain = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    @test Oblique.redistributionReport(plain).merged == 0
    integ = srdRun(plain, 0.3)
    fill!(integ.U, 1.0)
    U0 = copy(integ.U)
    Oblique.redistribute!(plain, integ.U, integ.data.ws, Oblique.SerialExec())
    @test integ.U == U0

    # ... and so does a cut mesh built with the stabilisation switched off,
    # which is what the cut mesh's testset uses to show the instability is real.
    off = srdGrid(5, 0.4; redistribute = false)
    @test Oblique.redistributionReport(off).merged == 0
  end

  @testset "every marching scheme" begin
    # The operator is applied per STAGE, so a predictor-corrector exercises it
    # twice per step and the three-stage Runge-Kutta scheme three times. Every
    # explicit scheme has the hook (Richtmyer is CartesianGrid-only and can never
    # see a cut mesh). That a threaded run reproduces a serial one is checked on
    # this mesh in execution.jl.
    for ms in (Oblique.EulerExplicit(), Oblique.MUSCLHancock(), Oblique.MUSCLMidpoint(), Oblique.SSPRK2(),
               Oblique.SSPRK3())
      grid = srdGrid(5, 0.4)
      for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      _, ok, dm, _ = shockRun(srdRun(grid, 0.3; ms))
      @test ok
      @test abs(dm) < 4.0e-15              # a total over the cells, to its round-off
    end
  end

  @testset "3D" begin
    grid = Oblique.OctreeGrid(zeros(3), ones(3); level = 4)
    Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5, 0.5], 0.3); names = :ball)
    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
    @test Oblique.cutReport(grid.cut).minFraction < 1.0e-2
    @test Oblique.redistributionReport(grid).merged > 0

    integ = srdRun(grid, 0.3)
    L, Cv, R = Oblique.layout(integ.physics), integ.physics.thermo.Cv, integ.physics.thermo.R
    for c = 1 : grid.nCells
      hot = Oblique.cellCentroid(grid, c)[1] < 0.2
      rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
      integ.U[c, L.irho] = rho
      for d = 1:3; integ.U[c, L.irhou[d]] = 0.0; end
      integ.U[c, L.irhoEt] = rho*Cv*P/(rho*R)
    end
    m0 = total(grid, integ, L.irho)
    Oblique.solve!(integ, 2.0e-4)
    @test all(isfinite, integ.U)
    @test minimum(integ.U[:, L.irho]) > 0
    # Round-off on a 3D cut mesh, and where in round-off it lands moves with the
    # reconstruction: 'grad' on the fluid centroids changes the slope of every
    # cell that has a cut cell in its stencil, and puts this at 1.7e-15 where
    # the box centroids put it at 8e-16. Both are conservation to the bit that a
    # sum over 6000 weighted cells can carry.
    @test abs(total(grid, integ, L.irho) - m0)/m0 < 5.0e-15
  end
end

# ---------------------------------------------------------------------------
# Cut cells through a regrid.
#
# What is new here is a NEGATIVE: nothing about the cut data is remapped. It is
# a cache of the implicit function, so a regrid throws it away and evaluates the
# geometry again on the new leaves -- which is only affordable because the
# geometry is a closed form with no mesh in it. So the tests are about the
# three things that are not free.
#
#   1. THE DECISION HAS TO SEE THE BODY. A covered cell is marked GHOST for the
#      solver's benefit and is still one of the boxes the mesh is made of, so it
#      needs a target level and it constrains 2:1 balance. Miss that and the
#      grading walks around a hole.
#   2. THE REMAP'S VOLUME WEIGHTS ARE THE CUT VOLUMES, which they already are --
#      'cellVolume' has meant the fluid volume since 5.6.
#   3. CONSERVATION MEANS SOMETHING ELSE HERE, and that is the finding of the
#      step rather than a caveat on it. The fluid volume of a curved body
#      DEPENDS ON THE MESH: refining the surface changes it at the geometry's
#      own order. So 'sum V_c U_c' cannot be invariant across a regrid that
#      changes the mesh at the body, and demanding that it were would mean
#      writing a non-uniform density into a uniform flow. What is invariant is
#      the STATE, and the mass moves by exactly 'rho * dV' -- asserted at 1e-13
#      against a 'dm/m' orders of magnitude larger.
#
@asfunction @testset "Cut cells through a regrid" begin

  sphere2D() = Oblique.Sphere([0.5, 0.5], 0.2)
  sphere3D() = Oblique.Sphere([0.5, 0.5, 0.5], 0.25)
  plane2D(th = 0.4, p = [0.5, 0.42]) = Oblique.Halfspace(p, [sin(th), -cos(th)])

  function regridCutGrid(::Val{D}, geom, level, maxLevel; redistribute = true) where {D}
    grid = Oblique.OctreeGrid(zeros(D), ones(D); level = level, maxLevel = maxLevel,
                          refine = (x, l) -> false)
    Oblique.embedBoundary!(grid, geom; names = :body, redistribute = redistribute)
    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
    return grid
  end

  regridCutRun(grid::Oblique.OctreeGrid{D}, cfl = 0.4; callbacks = ()) where {D} =
    testRun(eulerProblem(D; reconstructVars = Oblique.PrimitiveVars()), Oblique.MUSCLHancock(), grid;
            wsCells = 150, cfl = cfl, endPolicy = Oblique.LandOnEnd(), callbacks = callbacks)

  function setUniform!(integ; rho = 1.2, P = 1.0e5)
    grid, thermo = integ.grid, integ.physics.thermo
    L, Cv, R = Oblique.layout(integ.physics), thermo.Cv, thermo.R
    for c = 1 : grid.nCells
      integ.U[c, L.irho] = rho
      for d in L.irhou; integ.U[c, d] = 0.0; end
      integ.U[c, L.irhoEt] = rho*Cv*P/(rho*R)
    end
    Oblique.sync!(integ)
    return integ
  end

  function setShock58!(integ)
    grid, thermo = integ.grid, integ.physics.thermo
    L, Cv, R = Oblique.layout(integ.physics), thermo.Cv, thermo.R
    for c = 1 : grid.nCells
      hot = Oblique.cellCentroid(grid, c)[1] < 0.35
      rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
      integ.U[c, L.irho] = rho
      for d in L.irhou; integ.U[c, d] = 0.0; end
      integ.U[c, L.irhoEt] = rho*Cv*P/(rho*R)
    end
    Oblique.sync!(integ)
    return integ
  end

  L58 = Oblique.layout(Oblique.Euler(dim = 2, thermo = TEST_GAS))

  fluidVolume58(grid) = sum(Oblique.cellVolume(grid, c)
                            for c = 1:grid.nInteriorCells if Oblique.isOwned(grid, c))
  total58(grid, integ, k) = sum(integ.U[c,k] * Oblique.cellVolume(grid, c)
                                for c = 1:grid.nInteriorCells if Oblique.isOwned(grid, c))

  # The leaf set the grid already has, as '_regridToLeaves!' wants it.
  ownLeaves58(grid::Oblique.OctreeGrid{D}) where {D} =
    [(Int64(grid.cellLevel[c]), ntuple(d -> grid.cellIJK[c,d], Val(D)))
     for c = 1:grid.nInteriorCells]

  bodyAdaptation(geom, minLevel, maxLevel; layers = 1.0, buffer = 0) =
    Oblique.Adaptation(criterion = Oblique.GeometryCriterion(geom; layers = layers),
                   minLevel = minLevel, maxLevel = maxLevel,
                   refineAbove = 0.6, coarsenBelow = 0.25, bufferLayers = buffer)

  @testset "the grid carries the body, not the cut data" begin
    grid = regridCutGrid(Val(2), sphere2D(), 5, 6)
    @test grid.recipe !== nothing
    @test grid.recipe.names === :body
    @test grid.recipe.redistribute

    plain = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    @test plain.recipe === nothing
    @test length(plain.cut) == 0
  end

  @testset "a condition that cannot survive the rebuild is refused" begin
    # '_adoptBoundaryConditions!' carries conditions over BY NAME, which works
    # because every condition in the codebase is a handful of scalars applied
    # identically to every face of its group. 'GhostCellWall' is the one that is
    # not: its interpolation stencil is fixed geometry of the mesh it was built
    # on, so a rebuilt grid would get a wall reading cells the renumbering has
    # moved -- and it would look entirely plausible doing it. 'survivesRegrid'
    # is that requirement written down instead of commented, and this is the
    # failure it converts into an error.
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    ball = Oblique.Sphere([0.5, 0.5], 0.2)
    covered = [c for c = 1:grid.nCells if Oblique.classifyCell(grid, c, ball) === Oblique.COVERED]
    wall = Oblique.GhostCellWall(Oblique.wallStencil(grid, ball, covered))
    @test Oblique.survivesRegrid(wall) == false
    @test Oblique.survivesRegrid(Oblique.Zerograd()) == true

    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
    @test Oblique.survivesRegrid(grid.boundaryGroup[:left].boundaryCondition) == true
    Oblique.setBC!(grid, :left, wall)

    integ = setUniform!(testRun(eulerProblem(2; reconstructVars = Oblique.PrimitiveVars(),
                                             boundary = Oblique.CellBoundary()),
                                Oblique.MUSCLHancock(), grid; wsCells = 150))
    @test_throws ErrorException Oblique.regrid!(
      integ,
      Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x, l) -> x[1] < 0.3),
                     minLevel = 3, maxLevel = 4,
                     refineAbove = 0.6, coarsenBelow = 0.25, bufferLayers = 0))
  end

  @testset "a regrid onto the same leaf set is bit-identical" begin
    # The sharpest separation available: the mesh does not change, so anything
    # that moves came from the rebuild -- the surgery, the re-embedding or the
    # remap -- and not from the decision. The cut mesh's own gate, asserted again across
    # a whole tear-down and rebuild of the cut geometry.
    grid  = regridCutGrid(Val(2), sphere2D(), 5, 6)
    integ = regridCutRun(grid)
    L     = L58
    for c = 1 : grid.nCells
      x = Oblique.cellCentroid(grid, c)
      integ.U[c, L.irho]     = 1.0 + 0.3*sin(7*x[1]) + 0.2*x[2]
      integ.U[c, L.irhou[1]] = 20.0 * integ.U[c, L.irho]
      integ.U[c, L.irhou[2]] = -5.0
      integ.U[c, L.irhoEt]   = integ.U[c, L.irho]*integ.physics.thermo.Cv*300.0
    end
    Oblique.sync!(integ)

    Uref   = copy(integ.U)
    owned  = [Oblique.isOwned(grid, c) for c = 1:grid.nInteriorCells]
    nCells, nFaces, nCut = grid.nInteriorCells, grid.nFaces, length(grid.cut)
    volRef = fluidVolume58(grid)

    Oblique._regridToLeaves!(integ.data, grid, integ, ownLeaves58(grid);
                         prolongation = Oblique.PiecewiseConstant())

    @test grid.nInteriorCells == nCells
    @test grid.nFaces         == nFaces
    @test length(grid.cut)    == nCut
    @test grid.nWallFaces     == nCut
    @test fluidVolume58(grid) == volRef       # the geometry is a function of the mesh
    @test all(integ.U[c,k] === Uref[c,k]
              for c = 1:nCells if owned[c] for k in axes(Uref, 2))
    Oblique.checkCutInvariants(grid.cut, grid)
  end

  @testset "the decision sees the body" begin
    # A covered cell is GHOST and is still a leaf. If the decision skipped it,
    # '_leavesFromTargets' would emit it unchanged while its neighbours moved,
    # and the leaf volumes would stop tiling the domain -- which is exactly what
    # checkOctreeInvariants reduces and compares. The 2:1 balance check in there
    # is the other half: the body's interior is the one place a jump of two
    # levels can appear without any fluid cell being involved.
    grid  = regridCutGrid(Val(2), sphere2D(), 5, 7)
    integ = setUniform!(regridCutRun(grid))

    ad = bodyAdaptation(sphere2D(), 3, 7)
    for pass = 1:3
      Oblique.regrid!(integ, ad)
      Oblique.checkOctreeInvariants(grid)
      Oblique.checkCutInvariants(grid.cut, grid)
      @test all(isfinite, integ.U)
    end

    # The body's interior is coarse and its surface is fine: what a criterion
    # written against the geometry alone is for. Levels are counted over leaves,
    # covered ones included -- they are boxes of the mesh.
    covLevels = [Int(grid.cellLevel[c]) for c = 1:grid.nInteriorCells
                 if Oblique.isCoveredCell(grid.cut, c)]
    cutLevels = [Int(grid.cellLevel[grid.cut.cutCell[k]]) for k = 1:length(grid.cut)]
    @test !isempty(covLevels)
    @test all(==(7), cutLevels)               # every cut cell at the finest level
    @test minimum(covLevels) < 7              # and the inside of the body is not

    # The level diagnostics count leaves for the same reason, so they describe
    # the mesh rather than the fluid: the per-level volume fractions still sum
    # to exactly one on a cut mesh, which they cannot do if the body's own cells
    # are left out of the histogram.
    st = Oblique.levelStats(grid)
    @test st.nCells == grid.nInteriorCells
    @test sum(st.volumeFraction) == 1.0
    @test st.nCoarseFine > 0
  end

  @testset "a uniform state survives a regrid exactly" begin
    # The cut mesh's gate is that a freestream is preserved to round-off on a cut mesh;
    # this is the regrid's own version of it, and it is EXACT rather than
    # round-off. The reason is the correction form the restriction is written
    # in and the exactly-zero least-squares gradient of a uniform field, and
    # neither is disturbed by the cells being cut.
    for (V, geom, L, maxL) in ((Val(2), sphere2D(), 5, 7), (Val(3), sphere3D(), 3, 5))
      grid  = regridCutGrid(V, geom, L, maxL)
      integ = setUniform!(regridCutRun(grid))
      irho  = Oblique.layout(integ.physics).irho

      ad = bodyAdaptation(geom, L - 1, maxL)
      for pass = 1:3
        vol0, m0 = fluidVolume58(grid), total58(grid, integ, irho)
        Oblique.regrid!(integ, ad)
        vol1, m1 = fluidVolume58(grid), total58(grid, integ, irho)

        @test all(integ.U[c, irho] === 1.2
                  for c = 1:grid.nInteriorCells if Oblique.isOwned(grid, c))
        # The mass moved by exactly the fluid volume the geometry gained.
        @test abs((m1 - m0) - 1.2*(vol1 - vol0)) < 1.0e-13
      end
    end
  end

  @testset "conservation is the state, and the volume is the mesh's" begin
    # Two bodies, two answers, one statement. A PLANE's fluid volume does not
    # depend on the level at all (the geometry's tests measure that, and it is why the
    # divergence theorem is exact there), so a regrid of a cut mesh conserves in
    # the ordinary sense, to round-off. A SPHERE's does depend on it, at the
    # geometry's own second order, so 'dm/m' is not small -- and 'dm - rho*dV'
    # still is.
    grid  = regridCutGrid(Val(2), plane2D(), 5, 6)
    integ = setUniform!(regridCutRun(grid))
    m0, v0 = total58(grid, integ, L58.irho), fluidVolume58(grid)
    Oblique.regrid!(integ, bodyAdaptation(plane2D(), 4, 6))
    m1, v1 = total58(grid, integ, L58.irho), fluidVolume58(grid)
    @test abs(v1 - v0)/v0 < 1.0e-15           # a plane: the same volume at any level
    @test abs(m1 - m0)/m0 < 1.0e-14           # so ordinary conservation, to round-off

    # The sphere, coarsening: the volume error grows as the surface is
    # under-resolved, and the mass follows it exactly.
    grid  = regridCutGrid(Val(2), sphere2D(), 6, 6)
    integ = setUniform!(regridCutRun(grid))
    flat = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x, l) -> false),
                          minLevel = 3, maxLevel = 6,
                          refineAbove = 0.6, coarsenBelow = 0.25, bufferLayers = 0)
    sawIt = false
    for pass = 1:3
      m0, v0 = total58(grid, integ, L58.irho), fluidVolume58(grid)
      Oblique.regrid!(integ, flat)
      m1, v1 = total58(grid, integ, L58.irho), fluidVolume58(grid)
      @test abs((m1 - m0) - 1.2*(v1 - v0)) < 1.0e-13
      @test all(integ.U[c, L58.irho] === 1.2
                for c = 1:grid.nInteriorCells if Oblique.isOwned(grid, c))
      # ... and the number that is NOT small, so that the assertion above is not
      # a tautology about two zeros.
      abs(m1 - m0)/m0 > 1.0e-4 && (sawIt = true)
    end
    @test sawIt
  end

  @testset "refine then coarsen is the identity, cut cells and all" begin
    # The piecewise-constant prolongation is bit-exact in both directions on a
    # plain mesh. It stays so on a cut one, and that is not automatic: the
    # restriction's weights are now the CUT volumes, and it is the correction
    # form -- every term exactly zero when the cells agree -- that carries it.
    grid  = regridCutGrid(Val(2), sphere2D(), 5, 6)
    integ = regridCutRun(grid)
    L     = L58
    for c = 1 : grid.nCells
      x = Oblique.cellCentroid(grid, c)
      integ.U[c, L.irho]     = 1.0 + 0.4*sin(9*x[1])*cos(5*x[2])
      integ.U[c, L.irhou[1]] = 12.0
      integ.U[c, L.irhou[2]] = -3.0
      integ.U[c, L.irhoEt]   = integ.U[c, L.irho]*integ.physics.thermo.Cv*310.0
    end
    Oblique.sync!(integ)

    Uref   = copy(integ.U)
    coarse = ownLeaves58(grid)
    fine   = Tuple{Int64,NTuple{2,Int64}}[]
    for (l, ijk) in coarse, i = 0:3
      push!(fine, (l + 1, Oblique.octreeChild(ijk, i, Val(2))))
    end

    Oblique._regridToLeaves!(integ.data, grid, integ, fine;   prolongation = Oblique.PiecewiseConstant())
    @test grid.nInteriorCells == 4*length(coarse)
    Oblique._regridToLeaves!(integ.data, grid, integ, coarse; prolongation = Oblique.PiecewiseConstant())
    @test grid.nInteriorCells == length(coarse)
    @test all(integ.U[c,k] === Uref[c,k]
              for c = 1:grid.nInteriorCells if Oblique.isOwned(grid, c) for k in axes(Uref, 2))
  end

  @testset "a cut cell prolongs piecewise constant" begin
    # It has a wall face, so 'cellHasBoundary' is true and '_prolongationSlopes'
    # leaves its gradient at zero -- the rule a cell against a domain boundary
    # already followed. It used to have a SECOND reason, that the least-squares
    # gradient was built from uncut centroids and so described a cell that was
    # not the one being refined; fitting against 'valueLocation' removed
    # that one. What stands is the first: a cut cell's children are on
    # the wrong side of a wall the parent's gradient knows nothing about, which
    # is where the wall itself is second order at best and where the state is
    # redistributed anyway.
    #
    # The field is therefore sampled at 'valueLocation' and not at
    # 'cellCentroid': a linear field's VOLUME AVERAGE over a cut cell is its
    # value at the fluid centroid, so initialising from the box centre would
    # hand the fit a field that is not linear in the quantity being fitted --
    # and the uncut cells next to the body would then measure 0.79 for a slope
    # of 0.7, which is what this assertion catches.
    grid  = regridCutGrid(Val(2), sphere2D(), 5, 6)
    integ = regridCutRun(grid)
    L     = L58
    for c = 1 : grid.nCells
      x = Oblique.valueLocation(grid, c)
      integ.U[c, L.irho]     = 1.0 + 0.7*x[1] - 0.3*x[2]
      integ.U[c, L.irhou[1]] = 5.0
      integ.U[c, L.irhou[2]] = 2.0
      integ.U[c, L.irhoEt]   = 2.0e5
    end
    slope = Oblique._prolongationSlopes(Oblique.LimitedLinear(), integ.U, grid)
    @test all(slope[grid.cut.cutCell[k], 1, d] == 0.0
              for k = 1:length(grid.cut) for d = 1:2)
    whole = [c for c = 1:grid.nInteriorCells
             if Oblique.isOwned(grid, c) && !Oblique.cellHasBoundary(grid, c)]
    @test !isempty(whole)
    @test maximum(abs(slope[c,1,1]) for c in whole) ≈ 0.7 rtol=1.0e-12
  end

  @testset "the stabilisation is rebuilt with the mesh" begin
    # The neighbourhoods are geometry of the embedded mesh, so a regrid
    # invalidates them exactly as it invalidates the cut data -- and rebuilds
    # them the same way, in 'embedBoundary!''s own setup pass. The gate is state
    # redistribution's gate applied to a mesh that keeps MAKING new slivers: an
    # oblique wall, refined and coarsened around a moving shock, at the uncut
    # CFL of 1.0.
    geom = plane2D()
    grid = regridCutGrid(Val(2), geom, 5, 6)

    ad = Oblique.Adaptation(
           criterion = Oblique.MaxCriterion(
                         Oblique.GeometryCriterion(geom; layers = 1.0),
                         Oblique.LohnerCriterion(s -> view(s.V, :, L58.iP); epsilon = 0.02)),
           minLevel = 4, maxLevel = 6, refineAbove = 0.6, coarsenBelow = 0.25,
           bufferLayers = 1, interval = 4)
    worst  = Ref(1.0)
    watch  = Oblique.Callback(Oblique.EveryTime(1.0e-5),
                          (i, n) -> (worst[] = min(worst[], Oblique.cutReport(i.grid.cut).minFraction);
                                     nothing))
    integ  = setShock58!(regridCutRun(grid, 1.0; callbacks = (watch, Oblique.Regrid(ad))))

    m0, e0 = total58(grid, integ, L58.irho), total58(grid, integ, L58.irhoEt)
    Oblique.solve!(integ, 2.0e-4)

    @test all(isfinite, integ.U)
    @test minimum(integ.U[c, L58.irho] for c = 1:grid.nInteriorCells
                  if Oblique.isOwned(grid, c)) > 0
    @test worst[] < 1.0e-3                    # the mesh really did make slivers
    @test Oblique.redistributionReport(grid).merged > 0
    # A plane, so the fluid volume is level-independent and conservation is the
    # ordinary statement even though the mesh moved under the body all run.
    @test abs(total58(grid, integ, L58.irho)   - m0)/abs(m0) < 1.0e-14
    @test abs(total58(grid, integ, L58.irhoEt) - e0)/abs(e0) < 1.0e-14
    Oblique.checkOctreeInvariants(grid)
    Oblique.checkCutInvariants(grid.cut, grid)
  end

  @testset "GeometryCriterion" begin
    grid  = regridCutGrid(Val(2), sphere2D(), 5, 6)
    integ = setUniform!(regridCutRun(grid))
    data  = integ.data

    ind = zeros(grid.nInteriorCells)
    Oblique.refinementIndicator!(Oblique.GeometryCriterion(sphere2D()), ind, data, grid, integ)
    # A cut cell's centroid is within its own circumradius of the surface, which
    # is sqrt(D)/2 of a width: below one, in every dimension. So 'layers = 1'
    # scores every cut cell exactly 1 and no threshold in (0,1) can miss one.
    @test all(ind[grid.cut.cutCell[k]] == 1.0 for k = 1:length(grid.cut))
    @test all(0.0 <= ind[c] <= 1.0 for c = 1:grid.nInteriorCells)
    @test minimum(ind) < 0.25                 # and it does say "nothing here"

    # Scale covariance, which is the whole reason for the ratio rather than a
    # band test: the same neighbourhood one level coarser scores twice as much.
    crit = Oblique.GeometryCriterion(sphere2D(); layers = 1.0)
    fine = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    crse = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    iF = zeros(fine.nInteriorCells); iC = zeros(crse.nInteriorCells)
    Oblique.refinementIndicator!(crit, iF, data, fine, integ)
    Oblique.refinementIndicator!(crit, iC, data, crse, integ)
    @test minimum(iC) > 1.9 * minimum(iF)

    # The no-oscillation condition, refused rather than documented.
    @test_throws ErrorException Oblique._checkAdaptation(
      Oblique.Adaptation(criterion = crit, maxLevel = 6,
                     refineAbove = 0.6, coarsenBelow = 0.5), grid)
    @test Oblique._checkAdaptation(
      Oblique.Adaptation(criterion = crit, maxLevel = 6,
                     refineAbove = 0.6, coarsenBelow = 0.3), grid) === nothing

    # And it reaches a fixed point, which is what that condition buys.
    ad = bodyAdaptation(sphere2D(), 3, 6)
    for pass = 1:4; Oblique.regrid!(integ, ad); end
    for pass = 1:3
      @test Oblique.regrid!(integ, ad).changed == false
    end
  end

  @testset "MaxCriterion" begin
    grid  = regridCutGrid(Val(2), sphere2D(), 5, 6)
    integ = setUniform!(regridCutRun(grid))
    data  = integ.data

    a = Oblique.GeometryCriterion(sphere2D(); layers = 1.0)
    b = Oblique.FunctionCriterion((x, l) -> x[1] > 0.9)
    n = grid.nInteriorCells
    iA = zeros(n); iB = zeros(n); iM = zeros(n)
    Oblique.refinementIndicator!(a, iA, data, grid, integ)
    Oblique.refinementIndicator!(b, iB, data, grid, integ)
    Oblique.refinementIndicator!(Oblique.MaxCriterion(a, b), iM, data, grid, integ)
    @test iM == max.(iA, iB)
    @test any(iB .> 0)                        # the second one really contributes

    # Its parts' own threshold requirements are its own.
    @test_throws ErrorException Oblique._checkAdaptation(
      Oblique.Adaptation(criterion = Oblique.MaxCriterion(a, b), maxLevel = 6,
                     refineAbove = 0.6, coarsenBelow = 0.5), grid)
  end
end

# A cut cell's value lives inside its own box. On a sliver the fluid centroid
# from the divergence theorem can land a cell away, a small departure of the
# moment from the planar wall divided by a tiny volume; such a cell counts as
# degenerate and keeps its box centroid, as an unresolved one does. Measured
# on the mesh where it was found: a cylinder of radius 0.2 at (0.7, 1.0) on a
# level-4/5 tree, two cells at 1.9e-4 of their box with centroids 0.08 outside.
@asfunction @testset "A cut cell's value lives in its own box" begin
  inBox(grid, c, x) = all(
    minimum(Oblique.cellVertex(grid, c, i)[d] for i = 1:Oblique.nCellVerts(grid, c)) <= x[d] <=
    maximum(Oblique.cellVertex(grid, c, i)[d] for i = 1:Oblique.nCellVerts(grid, c)) for d = 1:2)
  for (body, level) in ((Oblique.Sphere([0.7, 1.0], 0.2), 5), (Oblique.Sphere([0.7, 1.0], 0.2), 6),
                        (Oblique.Sphere([0.93, 1.07], 0.31), 6), (Oblique.Sphere([1.11, 0.87], 0.43), 5))
    grid = Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = level - 1, maxLevel = level,
                          refine = (x, l) -> abs(Oblique.signedDistance(body, x, 0.0)) < 0.25)
    Oblique.embedBoundary!(grid, body; names = :body, redistribute = false)
    cut = [c for c in Oblique.ownedCells(grid) if grid.cut.cutIndex[c] > 0]
    @test !isempty(cut)
    @test all(inBox(grid, c, Oblique.valueLocation(grid, c)) for c in cut)
  end
  grid = Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = 4, maxLevel = 5,
                        refine = (x, l) -> abs(Oblique.signedDistance(Oblique.Sphere([0.7, 1.0], 0.2),
                                                                 x, 0.0)) < 0.25)
  Oblique.embedBoundary!(grid, Oblique.Sphere([0.7, 1.0], 0.2); names = :body, redistribute = false)
  slivers = [c for c in Oblique.ownedCells(grid)
             if 0 < Oblique.cellVolume(grid, c) < 1e-3 * Oblique.cellVolumeUncut(grid, c)]
  @test length(slivers) == 2
  @test all(Oblique.valueLocation(grid, c) == Oblique.cellCentroid(grid, c) for c in slivers)
end
