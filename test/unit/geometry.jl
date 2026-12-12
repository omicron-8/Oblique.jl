# Implicit and sampled geometry, classification, the staircase, and the
# ghost-cell wall.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
@asfunction @testset "Implicit geometry" begin
  # A body is phi(x) < 0, grad(phi) points out of the solid.

  sph = Oblique.Sphere([0.0, 0.0], 1.0)
  box = Oblique.Box([-1.0, -2.0], [1.0, 2.0])
  hsp = Oblique.Halfspace([0.0, 0.0], [1.0, 1.0])
  cyl = Oblique.Cylinder([0.5, 0.5, 0.5], 0.25, 3)
  bx3 = Oblique.Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])

  @testset "the primitives are exact signed distances" begin
    # Outside, inside, and on the surface, against hand-computed values.
    @test Oblique.signedDistance(sph, SV(2.0, 0.0)) ==  1.0
    @test Oblique.signedDistance(sph, SV(1.0, 0.0)) ==  0.0
    @test Oblique.signedDistance(sph, SV(0.0, 0.0)) == -1.0

    @test Oblique.signedDistance(box, SV(2.0, 3.0)) ≈ sqrt(2.0)     # past a corner
    @test Oblique.signedDistance(box, SV(2.0, 0.0)) ==  1.0         # past a face
    @test Oblique.signedDistance(box, SV(0.0, 0.0)) == -1.0         # nearest face is x
    @test Oblique.signedDistance(box, SV(0.0, 1.9)) ≈ -0.1          # nearest face is y

    @test Oblique.signedDistance(hsp, SV(1.0, 1.0)) ≈ sqrt(2.0)
    @test Oblique.signedDistance(hsp, SV(0.0, 0.0)) == 0.0
    @test Oblique.signedDistance(hsp, SV(-1.0, -1.0)) ≈ -sqrt(2.0)

    # A cylinder ignores its axis coordinate entirely.
    @test Oblique.signedDistance(cyl, SV(0.5, 1.0, 0.9)) ≈ 0.25
    @test Oblique.signedDistance(cyl, SV(0.5, 1.0, -7.0)) ≈ 0.25

    # The boundary belongs to the SOLID, so that a surface landing exactly on a
    # cell face classifies the same way wherever it is asked.
    @test Oblique.isInside(sph, SV(1.0, 0.0))
    @test !Oblique.isInside(sph, SV(1.0 + eps(1.0), 0.0))
  end

  @testset "everything is isbits, including a nested tree" begin
    # A closure cannot be captured in a GPU kernel, so a body holds none.
    plate = Oblique.Rotated(Oblique.Box([0.0, 0.0], [1.0, 0.2]), Oblique.rotation2D(pi/6), [0.5, 0.1])
    holes = Oblique.CSGUnion(Oblique.Sphere([0.3, 0.1], 0.05; tag = 2),
                         Oblique.Sphere([0.7, 0.1], 0.05; tag = 3))
    scene = Oblique.CSGUnion(Oblique.CSGDiff(plate, holes),
                         Oblique.Tagged(Oblique.CSGIntersect(Oblique.Halfspace([2.0, 0.0], [-1.0, 0.3]),
                                                     Oblique.Halfspace([2.0, 0.0], [-1.0, -0.3])), 4),
                         Oblique.Translated(Oblique.Sphere([0.0, 0.0], 0.1), [3.0, 0.0]))

    for g in (sph, box, hsp, cyl, bx3, plate, holes, scene,
              Oblique.CSGComplement(bx3), Oblique.Tagged(sph, 9))
      @test isbits(g)
    end

    # ... and evaluating one allocates nothing, on either recursion. The tree is
    # five deep and mixes every combinator, so this is the real case and not a
    # single primitive.
    x2, x3 = SV(0.31, 0.42), SV(0.31, 0.42, 0.53)
    @test allocOf(() -> Oblique.signedDistance(scene, x2)) == 0
    @test allocOf(() -> Oblique.probe(scene, x2).distance) == 0
    @test allocOf(() -> Oblique.signedDistance(Oblique.CSGComplement(bx3), x3)) == 0
    @test allocOf(() -> Oblique.probe(bx3, x3).tag) == 0
    @test allocOf(() -> Oblique.surfaceNormal(cyl, x3)) == 0

    # Type stability: a Float64 geometry answers with a Float64 and an Int8.
    @test typeof(Oblique.signedDistance(scene, x2)) == Float64
    @test typeof(Oblique.surfaceTag(scene, x2)) == Int8
    @test typeof(Oblique.surfaceNormal(scene, x2)) == Oblique.SmallVec{2,Float64}
  end

  @testset "normals are unit and agree with the gradient" begin
    # |grad phi| = 1 is the defining property of a signed distance, and the
    # analytic normal must be that gradient. Checked against central differences
    # away from any join, where both are well defined.
    function fdgrad(g, x; h = 1e-6)
      D = length(x)
      return SV(d -> (Oblique.signedDistance(g, SV(i -> x[i] + (i == d)*h, Val(D))) -
                      Oblique.signedDistance(g, SV(i -> x[i] - (i == d)*h, Val(D)))) / (2h),
                Val(D))
    end
    cases = ((sph, SV(0.7, 0.3)), (sph, SV(1.6, -0.9)),
             (box, SV(0.3, 0.4)), (box, SV(1.7, 2.4)), (box, SV(1.7, 0.4)),
             (hsp, SV(0.2, -0.9)),
             (cyl, SV(0.9, 0.7, 0.2)), (bx3, SV(0.3, 0.4, 0.45)))
    for (g, x) in cases
      n = Oblique.surfaceNormal(g, x)
      @test sqrt(dot(n, n)) ≈ 1.0
      @test maximum(abs.(n .- fdgrad(g, x))) < 1e-7
    end
  end

  @testset "the CSG sign is exact" begin
    # The magnitude of a constructive distance is only a bound near a join, but
    # the SIGN is exact everywhere -- which is the half that classification and
    # the volume fractions read, so it is the half that gets an exact test.
    a = Oblique.Box([0.0, 0.0], [1.0, 1.0])
    b = Oblique.Sphere([1.0, 1.0], 0.6)
    inA(x) = Oblique.signedDistance(a, x) <= 0
    inB(x) = Oblique.signedDistance(b, x) <= 0

    # Off the surfaces, where "inside" is a set and the identities are exact.
    # The sample grid deliberately lands on the box's own faces, so the filter
    # is doing real work rather than papering over a tolerance.
    for xi in range(-0.5, 2.0, length = 41), yi in range(-0.5, 2.0, length = 41)
      x = SV(xi, yi)
      (Oblique.signedDistance(a, x) == 0 || Oblique.signedDistance(b, x) == 0) && continue
      @test Oblique.isInside(Oblique.CSGUnion(a, b), x)      == (inA(x) || inB(x))
      @test Oblique.isInside(Oblique.CSGIntersect(a, b), x)  == (inA(x) && inB(x))
      @test Oblique.isInside(Oblique.CSGDiff(a, b), x)       == (inA(x) && !inB(x))
      @test Oblique.isInside(Oblique.CSGComplement(a), x)    == !inA(x)
    end

    # ON a surface the solid is CLOSED: phi <= 0. That is a deliberate choice --
    # it makes a body whose surface lands exactly on a cell face classify the
    # same way wherever it is asked, which a strict inequality would leave to
    # whichever side the arithmetic fell. The price, stated here rather than
    # discovered later, is that the surface belongs to a body AND to its
    # complement, so complementation is an exact set complement only off it.
    onFace = SV(0.0, 0.5)
    @test Oblique.signedDistance(a, onFace) == 0.0
    @test Oblique.isInside(a, onFace)
    @test Oblique.isInside(Oblique.CSGComplement(a), onFace)
    # Nothing downstream reads this: a classifier works from the cell's corners
    # and its volume fraction, and a cell whose corners all sit exactly on the
    # surface is degenerate for reasons that have nothing to do with the tie.
  end

  @testset "a transform moves the body and nothing else" begin
    # Translated: the same field, shifted.
    s = Oblique.Sphere([0.0, 0.0], 1.0)
    t = Oblique.Translated(s, [3.0, -2.0])
    for xi in range(-1, 1, length = 9), yi in range(-1, 1, length = 9)
      x = SV(xi, yi)
      @test Oblique.signedDistance(t, x + SV(3.0, -2.0)) == Oblique.signedDistance(s, x)
    end

    # Rotated: a rotation preserves distance, so the rotated body reports at Rx
    # exactly what the original reports at x. To round-off, not to a tolerance
    # chosen to make it pass.
    b     = Oblique.Box([0.0, 0.0], [1.0, 0.2])
    R, c  = Oblique.rotation2D(pi/6), SV(0.5, 0.1)
    rb    = Oblique.Rotated(b, R, c)
    worst = 0.0
    for xi in range(-1, 2, length = 21), yi in range(-1, 2, length = 21)
      x  = SV(xi, yi)
      xr = SV(i -> sum(ntuple(j -> R[i][j]*(x[j] - c[j]), Val(2))), Val(2)) + c
      worst = max(worst, abs(Oblique.signedDistance(rb, xr) - Oblique.signedDistance(b, x)))
    end
    @test worst < 1e-14

    # The normal turns with the body.
    n0 = Oblique.surfaceNormal(b,  SV(0.5, 0.5))                    # +y face, so +e_y
    n1 = Oblique.surfaceNormal(rb, SV(i -> sum(ntuple(j -> R[i][j]*(SV(0.5,0.5)[j] - c[j]), Val(2))), Val(2)) + c)
    @test n0 ≈ SV(0.0, 1.0)
    @test n1 ≈ SV(-sin(pi/6), cos(pi/6))

    # 3D: a rotation about z by pi/2 takes +x to +y.
    R3 = Oblique.rotation3D([0.0, 0.0, 1.0], pi/2)
    @test Oblique.SmallVec(i -> sum(ntuple(j -> R3[i][j]*SV(1.0,0.0,0.0)[j], Val(3))), Val(3)) ≈
          SV(0.0, 1.0, 0.0)
  end

  @testset "tags follow the winning primitive" begin
    # Drill a hole in a box: the outside wall and the hole's wall are
    # different named surfaces, and nothing was written to make that happen --
    # the tag is whichever leaf won the min/max that computed the distance.
    drilled = Oblique.CSGDiff(Oblique.Box([0.0, 0.0], [1.0, 1.0]; tag = 1),
                          Oblique.Sphere([0.5, 0.5], 0.2; tag = 2))
    @test Oblique.tagsUsed(drilled) == Int8[1, 2]
    @test Oblique.surfaceTag(drilled, SV(0.5, 0.02)) == 1     # near the box's own wall
    @test Oblique.surfaceTag(drilled, SV(0.5, 0.31)) == 2     # in the hole
    @test Oblique.isInside(drilled, SV(0.5, 0.02))            # solid
    @test !Oblique.isInside(drilled, SV(0.5, 0.5))            # the hole is fluid

    # distanceTag agrees with the two wrappers and costs one traversal.
    d, tg = Oblique.distanceTag(drilled, SV(0.5, 0.31))
    @test d == Oblique.signedDistance(drilled, SV(0.5, 0.31))
    @test tg == Oblique.surfaceTag(drilled, SV(0.5, 0.31))

    # The default tag is 1, so a one-surface geometry never mentions tags.
    @test Oblique.tagsUsed(sph) == Int8[1]

    # Tagged names a whole subtree and OVERRIDES what is under it, so the parts
    # are invisible: a nacelle built from six primitives is one named surface.
    wrapped = Oblique.Tagged(drilled, 5)
    @test Oblique.tagsUsed(wrapped) == Int8[5]
    @test Oblique.surfaceTag(wrapped, SV(0.5, 0.31)) == 5
    @test Oblique.signedDistance(wrapped, SV(0.5, 0.31)) ==
          Oblique.signedDistance(drilled, SV(0.5, 0.31))

    # A transform is not a tag: it passes its body's through.
    @test Oblique.tagsUsed(Oblique.Translated(drilled, [1.0, 0.0])) == Int8[1, 2]
    @test Oblique.tagsUsed(Oblique.CSGComplement(drilled)) == Int8[1, 2]

    # Ties break towards the first operand, deterministically -- the property a
    # decomposed run needs, since the two ranks must agree.
    twin = Oblique.CSGUnion(Oblique.Sphere([0.0, 0.0], 1.0; tag = 3),
                        Oblique.Sphere([0.0, 0.0], 1.0; tag = 4))
    @test Oblique.surfaceTag(twin, SV(2.0, 0.0)) == 3
    @test Oblique.surfaceTag(Oblique.CSGIntersect(Oblique.Sphere([0.0, 0.0], 1.0; tag = 3),
                                          Oblique.Sphere([0.0, 0.0], 1.0; tag = 4)),
                         SV(2.0, 0.0)) == 3
  end

  @testset "malformed geometry is refused at construction" begin
    # Each of these is silent if it is not caught here: a wrong magnitude, a
    # mismatched dimension or a tag with no name would surface much later as a
    # bad interpolation or a KeyError building the boundary groups.
    @test_throws ErrorException Oblique.Halfspace([0.0, 0.0], [0.0, 0.0])        # zero normal
    @test_throws ErrorException Oblique.Halfspace([0.0, 0.0], [1.0, 0.0, 0.0])   # length mismatch
    @test_throws ErrorException Oblique.Sphere([0.0, 0.0], -1.0)                 # negative radius
    @test_throws ErrorException Oblique.Box([1.0, 0.0], [0.0, 1.0])              # hi below lo
    @test_throws ErrorException Oblique.Cylinder([0.0, 0.0], 1.0, 3)             # axis out of range
    @test_throws ErrorException Oblique.Sphere([0.0, 0.0], 1.0; tag = 0)         # tag out of range
    @test_throws ErrorException Oblique.Sphere([0.0, 0.0], 1.0; tag = 999)
    @test_throws ErrorException Oblique.CSGUnion(sph, cyl)                       # 2D with 3D
    @test_throws ErrorException Oblique.CSGDiff(sph, bx3)
    @test_throws ErrorException Oblique.Translated(sph, [1.0, 0.0, 0.0])         # wrong D
    # A shear is not a rotation, and a signed distance does not survive one.
    @test_throws ErrorException Oblique.Rotated(box, SV(SV(2.0, 0.0), SV(0.0, 1.0)), [0.0, 0.0])
    @test_throws ErrorException Oblique.Rotated(box, SV(SV(1.0, 1.0), SV(0.0, 1.0)), [0.0, 0.0])
  end

  @testset "an unimplemented geometry says so" begin
    # The fallback names the type rather than raising a MethodError, the same
    # choice buildSlopes!(::OneDLimiter, ...) makes for a grid it cannot serve.
    @test_throws ErrorException Oblique.signedDistance(NotAGeometry(), SV(0.0, 0.0), 0.0)
    @test_throws ErrorException Oblique.probe(NotAGeometry(), SV(0.0, 0.0), 0.0)
    @test_throws ErrorException Oblique.tagsUsed(NotAGeometry())
  end
end

# ---------------------------------------------------------------------------
# An implicit body classified against a mesh, and the staircase that
# classification can already drive. The gate is bit-identity against the marker
# array CartesianGridBlocked has always taken.
@asfunction @testset "Embedded geometry: classification and the staircase" begin

  # The case the "Blocked (picture-style) grid" testset above builds by hand:
  # a blocked rim and a rectangular post in the middle. dx = dy = 0.1, so both
  # are exactly unions of whole cells and a centroid never lands on a face.
  N, x0, x1 = [10, 8], [0.0, 0.0], [1.0, 0.8]
  rim  = Oblique.CSGComplement(Oblique.Box([0.1, 0.1], [0.9, 0.7]))
  post = Oblique.Box([0.4, 0.3], [0.6, 0.5])
  geom = Oblique.CSGUnion(rim, post)

  refMarkers = fill(:none, 10, 8)
  refMarkers[1, :] .= :wall; refMarkers[end, :] .= :wall
  refMarkers[:, 1] .= :wall; refMarkers[:, end] .= :wall
  refMarkers[5:6, 4:5] .= :wall

  @testset "a snapped body reproduces the hand-written markers" begin
    grid0 = Oblique.CartesianGrid(N, x0, x1)
    @test Oblique.markersFromGeometry(grid0, geom; names = :wall) == refMarkers
  end

  @testset "and the grid built from it is bit-identical" begin
    # Same constructor, same arguments, markers from two different sources. The
    # failure this excludes is a half-cell offset in the classification, which
    # nothing else would notice until a cut volume came out wrong.
    gA, mA = Oblique.CartesianGridBlocked(N, x0, x1, refMarkers)
    gB, mB = Oblique.CartesianGridBlocked(N, x0, x1, geom; names = :wall)

    @test gA.cellType   == gB.cellType
    @test gA.hasBoundary == gB.hasBoundary
    @test gA.needsGradient  == gB.needsGradient
    @test mA == mB
    @test keys(gA.boundaryGroup) == keys(gB.boundaryGroup)
    for k in keys(gA.boundaryGroup)
      a, b = gA.boundaryGroup[k], gB.boundaryGroup[k]
      @test a.nf == b.nf
      @test a.bcell == b.bcell
      @test a.gcell == b.gcell
      @test a.bface == b.bface
      @test a.normalDirection == b.normalDirection
      @test a.dx == b.dx
    end

    # ... and a solve on the two is bit-identical, which is the statement the
    # structural comparison is standing in for.
    function blockedRun(grid)
      physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4))
      space   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                 reconstructVars = Oblique.PrimitiveVars())
      for g in keys(grid.boundaryGroup); Oblique.setBC!(grid, g, Oblique.SlipWall()); end
      integ = Oblique.init(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid;
                       ws = Oblique.Workspace(90 * max(grid.nCells, grid.nFaces)),
                       control = Oblique.StepControl(cfl = 0.2))
      L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
      for c = 1 : grid.nCells
        hot = Oblique.cellCentroid(grid, c)[1] < 0.5
        rho = hot ? 4.0 : 1.0
        P   = hot ? 4.0e5 : 1.0e5
        integ.U[c, L.irho]   = rho
        integ.U[c, L.irhoEt] = rho * Cv * P/(rho*R)
      end
      integ.U[:, L.irhou] .= 0.0
      Oblique.solve!(integ, 6.0e-5)
      return integ.U
    end
    UA, UB = blockedRun(gA), blockedRun(gB)
    @test all(isfinite, UA)
    @test UA == UB                      # bit for bit, not to a tolerance
  end

  @testset "one body, several named surfaces" begin
    # Named surfaces end to end: the rim and the post are one geometry and two groups,
    # which multiple BODIES could not express -- unioning overlapping bodies
    # would create spurious interior faces.
    tagged = Oblique.CSGUnion(Oblique.CSGComplement(Oblique.Box([0.1, 0.1], [0.9, 0.7]; tag = 1)),
                          Oblique.Box([0.4, 0.3], [0.6, 0.5]; tag = 2))
    g, _ = Oblique.CartesianGridBlocked(N, x0, x1, tagged;
                                    names = Dict(1 => :duct, 2 => :post))
    @test sort(collect(keys(g.boundaryGroup))) == [:duct, :post]
    # The active region is 8 x 6 cells, so the rim contributes 2*8 + 2*6 faces
    # and the 2 x 2 post its perimeter of 8.
    @test g.boundaryGroup[:duct].nf == 28
    @test g.boundaryGroup[:post].nf == 8

    # The two groups take different conditions, which is the point of naming.
    Oblique.setBC!(g, :duct, Oblique.Zerograd())
    Oblique.setBC!(g, :post, Oblique.SlipWall())
    @test g.boundaryGroup[:duct].boundaryCondition isa Oblique.Zerograd
    @test g.boundaryGroup[:post].boundaryCondition isa Oblique.SlipWall

    # Blocking is by CENTROID, so the marked set is exactly the same as when the
    # two surfaces shared one name -- naming changes the groups, not the shape.
    grid0 = Oblique.CartesianGrid(N, x0, x1)
    mk = Oblique.markersFromGeometry(grid0, tagged; names = Dict(1 => :duct, 2 => :post))
    @test (mk .!== :none) == (refMarkers .!== :none)
  end

  @testset "classification" begin
    # A BINARY-EXACT grid: 8 cells over [0,1] gives dx = 0.125, so k*dx is exact
    # and a body written on those coordinates really is snapped. On the 0.1
    # spacing above it would not be -- 3*0.1 = 0.30000000000000004 is strictly
    # inside a face written as 0.3 -- and the cell below would be CUT by 4e-17,
    # correctly. See the note in embeddedGeometry.jl.
    grid = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
    snap = Oblique.Box([0.375, 0.25], [0.625, 0.5])     # exactly cells 4:5 x 3:4
    IJ(i, j) = Oblique.indexOfIJK(Oblique.gridShape(grid), SV(i + 1, j + 1))   # skip the ghost ring

    # Touching is NOT cutting. A snapped body has phi = 0 on the shared
    # vertices; a cell whose interior is entirely fluid must still come out
    # UNCOVERED, or the body would be wrapped in a ring of spurious cut cells
    # whose volume fraction is 1.
    @test Oblique.classCounts(grid, snap).cut == 0
    @test Oblique.classCounts(grid, snap).covered == 4                  # the 2 x 2 block
    @test Oblique.classifyCell(grid, IJ(4, 3), snap) == Oblique.COVERED     # in the block
    @test Oblique.classifyCell(grid, IJ(3, 3), snap) == Oblique.UNCOVERED   # sharing a face
    @test Oblique.classifyCell(grid, IJ(1, 1), snap) == Oblique.UNCOVERED   # far away

    # A body that is NOT snapped does cut, and the three classes partition the
    # grid however the body is placed.
    sph = Oblique.Sphere([0.5, 0.4], 0.15)
    cnt = Oblique.classCounts(grid, sph)
    @test cnt.cut > 0
    @test cnt.uncovered + cnt.cut + cnt.covered == grid.nCells

    # The rigorous half: a CSG tree of exact signed distances is 1-Lipschitz, so
    # phi(centroid) > circumradius settles a cell with no sampling at all. Check
    # the bound is actually what decides, by finding a cell it applies to.
    far = IJ(1, 1)
    @test Oblique.signedDistance(sph, Oblique.cellCentroid(grid, far)) >
          Oblique.cellCircumradius(grid, far)
    @test Oblique.classifyCell(grid, far, sph) == Oblique.UNCOVERED

    # Grid-generic: nCellVerts / cellVertex / cellCentroid is all it needs.
    oct = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    ocnt = Oblique.classCounts(oct, Oblique.Sphere([0.5, 0.5], 0.25))
    @test ocnt.uncovered + ocnt.cut + ocnt.covered == oct.nCells
    @test ocnt.cut > 0 && ocnt.covered > 0

    # ... and in 3D.
    g3 = Oblique.CartesianGrid([8, 8, 8], zeros(3), ones(3))
    c3 = Oblique.classCounts(g3, Oblique.Sphere([0.5, 0.5, 0.5], 0.3))
    @test c3.uncovered + c3.cut + c3.covered == g3.nCells
    @test c3.covered > 0

    # No per-cell allocation, the standing requirement for anything that runs
    # over every cell.
    let gg = grid, ss = sph
      sweep() = (n = 0; for c = 1:gg.nCells
                   n += Int(Oblique.classifyCell(gg, c, ss) === Oblique.CUT) end; n)
      @test allocOf(sweep) == 0
      @test allocOf(() -> Oblique.cellCircumradius(gg, 7)) == 0
    end
  end

  @testset "a body the mesh cannot see" begin
    # The limitation, demonstrated rather than described: a feature smaller than
    # a cell sits between the samples and is missed entirely. The Lipschitz
    # exclusions cannot help -- they only ever say "definitely not cut" -- so
    # resolution is the cure, and the same requirement applies to a staircase or
    # a cut cell however the classification is done.
    # Placed away from the cell centroid AND from every vertex, so no sample
    # falls in it. (At the centroid it would be caught, the centroid being one
    # of the samples -- which is a reason to sample it and not only the corners.)
    coarse = Oblique.CartesianGrid([8, 8], zeros(2), ones(2))
    speck  = Oblique.Sphere([0.03, 0.03], 0.01)
    @test Oblique.classifyCell(coarse, Oblique.indexOfIJK(Oblique.gridShape(coarse), SV(2, 2)), speck) ==
          Oblique.UNCOVERED
    @test Oblique.classCounts(coarse, speck).cut == 0
    @test Oblique.classCounts(coarse, speck).covered == 0     # invisible

    fine = Oblique.CartesianGrid([128, 128], zeros(2), ones(2))
    @test Oblique.classCounts(fine, speck).cut > 0            # resolved
    @test Oblique.classCounts(fine, speck).covered > 0
  end

  @testset "surface names are checked against the geometry" begin
    two = Oblique.CSGUnion(Oblique.Sphere([0.3, 0.4], 0.1; tag = 1),
                       Oblique.Sphere([0.7, 0.4], 0.1; tag = 2))
    @test Oblique.surfaceNameTable(two, Dict(1 => :a, 2 => :b)) == Dict(Int8(1) => :a, Int8(2) => :b)
    @test Oblique.surfaceNameTable(two, :both) == Dict(Int8(1) => :both, Int8(2) => :both)
    @test Oblique.surfaceNameTable(two, [:a, :b]) == Dict(Int8(1) => :a, Int8(2) => :b)

    # A tag with no name is an error here, naming the tag -- not a KeyError part
    # way through building the groups, and not a surface silently inheriting
    # another one's boundary condition.
    @test_throws ErrorException Oblique.surfaceNameTable(two, Dict(1 => :a))
    @test_throws ErrorException Oblique.surfaceNameTable(two, [:a])
    # :none means "this cell stays active" and cannot name a surface.
    @test_throws ErrorException Oblique.surfaceNameTable(two, :none)
    @test_throws ErrorException Oblique.surfaceNameTable(two, Dict(1 => :a, 2 => :none))
  end

  @testset "the existing checks still apply to a body" begin
    # CartesianGridBlocked refuses a shape that leaves an active cell against
    # the outer edge, and it makes no difference where the markers came from.
    open = Oblique.Sphere([0.5, 0.4], 0.1)          # leaves the whole rim active
    @test_throws ErrorException Oblique.CartesianGridBlocked(N, x0, x1, open; names = :ball)
  end
end

# ---------------------------------------------------------------------------
# The ghost-cell embedded wall. Sharp but not conservative -- both
# halves are measured here, against 'SlipWall' on the same mesh.

# ---------------------------------------------------------------------------
# A body with no closed form.
#
# 'SampledGeometry' is the second 'ImplicitGeometry' implementation, and the
# whole claim is that it is a DROP-IN one: nothing downstream --
# classification, the staircase, the ghost-cell wall, cut cells, the regrid, the
# decomposition -- gained a line for it. So most of what is checked here is that
# the same questions get the same answers, plus the three things that are
# genuinely different: the accuracy is now the SAMPLES' as well as the mesh's,
# the Lipschitz constant is not 1, and the type is not 'isbits'.
@asfunction @testset "Sampled geometry" begin

  disc()   = Oblique.Sphere([0.5, 0.5], 0.3)
  sphere() = Oblique.Sphere([0.5, 0.5, 0.5], 0.3)
  box2     = ([-0.1, -0.1], [1.1, 1.1])
  box3     = (fill(-0.1, 3), fill(1.1, 3))

  @testset "what it refuses" begin
    # Each of these is a way to hand it a field it cannot answer from, and each
    # is refused at construction rather than producing a plausible wrong number.
    @test_throws ErrorException Oblique.sampleGeometry(Oblique.Sphere([0.5,0.5], 0.6),
                                                   [0.0,0.0], [1.0,1.0], 33)
    @test_throws ErrorException Oblique.SampledGeometry(ones(5,5), [0.0,0.0], [0.0,1.0])
    @test_throws ErrorException Oblique.SampledGeometry(ones(1,5), [0.0,0.0], [1.0,1.0])
    @test_throws ErrorException Oblique.SampledGeometry(ones(5,5), [0.0],     [1.0,1.0])
    @test_throws ErrorException Oblique.SampledGeometry(ones(5,5), [0.0,0.0], [1.0,1.0];
                                                    tags = fill(Int8(1), 4, 5))
    @test_throws ErrorException Oblique.SampledGeometry(ones(5,5), [0.0,0.0], [1.0,1.0];
                                                    tags = fill(Int8(0), 5, 5))

    # The border check is the one worth a word: outside the sampled box the
    # field is extended by distance FROM the box, which is right only when the
    # surface is inside it. A body reaching the edge silently breaks that, so it
    # is refused with the offending sample named -- the same requirement
    # 'pictureToGrid' and 'CartesianGridBlocked' already make of a shape.
    e = try Oblique.sampleGeometry(Oblique.Sphere([0.5,0.5], 0.6), [0.0,0.0], [1.0,1.0], 33)
        catch err; sprint(showerror, err) end
    @test occursin("reaches the edge", e)
  end

  @testset "it converges to the body it was sampled from" begin
    # THE accuracy statement, and it has to be made in two parts because a
    # signed distance field is not smooth everywhere: it has a kink on the
    # MEDIAL AXIS (for a disc, the centre), where no interpolant of any order
    # can do better than first. Away from there -- and in particular NEAR THE
    # SURFACE, which is the only place a cut cell or a ghost cell reads -- the
    # multilinear interpolant is second order in the SAMPLE spacing.
    geom = disc()
    near, far, all = Float64[], Float64[], Float64[]
    for n in (17, 33, 65)
      sg = Oblique.sampleGeometry(geom, box2..., n)
      wn, wf, wa = 0.0, 0.0, 0.0
      for i = 0:200, j = 0:200
        x  = SV(-0.1 + 1.2*i/200, -0.1 + 1.2*j/200)
        ex = Oblique.signedDistance(geom, x)
        e  = abs(Oblique.signedDistance(sg, x) - ex)
        wa = max(wa, e)
        abs(ex) < 0.05 && (wn = max(wn, e))
        hypot(x[1]-0.5, x[2]-0.5) >= 0.08 && (wf = max(wf, e))
      end
      push!(near, wn); push!(far, wf); push!(all, wa)
    end
    for i = 2:3
      @test near[i-1] / near[i] > 3.5      # 4.0 measured: second order
      @test far[i-1]  / far[i]  > 3.5      # 3.7, 4.0
      @test all[i-1]  / all[i]  > 1.8      # 2.0: the medial axis, first order
    end
    @test near[end] < 2.0e-4

    # The NORMAL is one order down, as differentiating a second-order
    # interpolant must be, and it is measured rather than hoped for -- it is
    # what the ghost-cell wall's image point is built from.
    nrm = Float64[]
    for n in (17, 33, 65)
      sg = Oblique.sampleGeometry(geom, box2..., n)
      w  = 0.0
      for i = 0:200, j = 0:200
        x = SV(-0.1 + 1.2*i/200, -0.1 + 1.2*j/200)
        p = Oblique.probe(geom, x)
        abs(p.distance) < 0.05 || continue
        q = Oblique.probe(sg, x)
        w = max(w, norm(collect(q.normal) - collect(p.normal)))
      end
      push!(nrm, w)
    end
    for i = 2:3
      @test 1.7 < nrm[i-1] / nrm[i] < 2.4  # 2.0 measured: first order
    end
    # ... and it is still a UNIT vector, whatever the interpolant's gradient was
    let sg = Oblique.sampleGeometry(geom, box2..., 33)
      for i = 0:40, j = 0:40
        n = Oblique.probe(sg, SV(-0.1 + 1.2*i/40, -0.1 + 1.2*j/40)).normal
        @test abs(sqrt(dot(n, n)) - 1.0) < 1.0e-12
      end
    end
  end

  @testset "the Lipschitz constant is measured, not assumed" begin
    # The one hypothesis the whole classification rests on, and the one this
    # type breaks. A multilinear interpolant's gradient is bounded by the norm
    # of the per-axis difference-quotient maxima, which for a perfectly sampled
    # exact SDF is exactly sqrt(D) -- so a sampled body classified with L = 1
    # would call cells near the surface UNCOVERED on some meshes, silently.
    for (D, geom, bx) in ((1, Oblique.Sphere([0.5], 0.3), ([-0.1], [1.1])),
                          (2, disc(),   box2),
                          (3, sphere(), box3))
      sg = Oblique.sampleGeometry(geom, bx..., 17)
      @test Oblique.lipschitzConstant(sg) ≈ sqrt(D) rtol=1e-9
      @test Oblique.lipschitzConstant(geom) === 1.0
    end

    # ... and it propagates through a tree, which is where forgetting it would
    # have cost nothing to write and everything to find.
    sg = Oblique.sampleGeometry(disc(), box2..., 17)
    bx = Oblique.Box([0.05, 0.05], [0.95, 0.95])
    @test Oblique.lipschitzConstant(Oblique.CSGDiff(bx, sg))       ≈ sqrt(2)
    @test Oblique.lipschitzConstant(Oblique.CSGUnion(sg, bx))      ≈ sqrt(2)
    @test Oblique.lipschitzConstant(Oblique.CSGIntersect(bx, sg))  ≈ sqrt(2)
    @test Oblique.lipschitzConstant(Oblique.CSGComplement(sg))     ≈ sqrt(2)
    @test Oblique.lipschitzConstant(Oblique.Tagged(sg, 3))         ≈ sqrt(2)
    @test Oblique.lipschitzConstant(Oblique.Translated(sg, [0.1, 0.0])) ≈ sqrt(2)
    @test Oblique.lipschitzConstant(Oblique.Rotated(sg, Oblique.rotation2D(0.3), [0.5, 0.5])) ≈ sqrt(2)
    @test Oblique.lipschitzConstant(Oblique.CSGDiff(bx, Oblique.Sphere([0.5,0.5], 0.2))) === 1.0

    # A field that is not a distance function at all reports what it is: this
    # one is 4*phi, so it changes four times as fast and says so.
    let g = disc()
      steep = Oblique.SampledGeometry([4 * Oblique.signedDistance(g, SV(x, y))
                                   for x in range(-0.1, 1.1, 33),
                                       y in range(-0.1, 1.1, 33)],
                                  [-0.1, -0.1], [1.1, 1.1])
      @test Oblique.lipschitzConstant(steep) ≈ 4 * sqrt(2) rtol=1e-9
    end
  end

  @testset "classification agrees with the exact body" begin
    # The proof path and the sampling path both, on a mesh fine enough that the
    # samples resolve the surface. This is the statement that makes everything
    # downstream a drop-in.
    geom = disc()
    sg   = Oblique.sampleGeometry(geom, box2..., 129)
    for L = 3:6
      grid = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = L)
      ce   = Oblique.classifyCells(grid, geom)
      cs   = Oblique.classifyCells(grid, sg)
      @test all(ce[c] === cs[c] for c = 1:grid.nCells if Oblique.isNotGhost(grid, c))
    end
    let grid = Oblique.OctreeGrid(zeros(3), ones(3); level = 4)
      ce = Oblique.classifyCells(grid, sphere())
      cs = Oblique.classifyCells(grid, Oblique.sampleGeometry(sphere(), box3..., 65))
      @test all(ce[c] === cs[c] for c = 1:grid.nCells if Oblique.isNotGhost(grid, c))
    end

    # ... and the staircase built from it is the same array, the classification's
    # gate asked of the new implementation.
    for n in (65, 129)
      g1 = Oblique.CartesianGrid([40,40], [0.0,0.0], [1.0,1.0])
      g2 = Oblique.CartesianGrid([40,40], [0.0,0.0], [1.0,1.0])
      m1 = Oblique.markersFromGeometry(g1, Oblique.Sphere([0.5,0.5], 0.2); names = :cyl)
      m2 = Oblique.markersFromGeometry(g2, Oblique.sampleGeometry(Oblique.Sphere([0.5,0.5], 0.2),
                                                          [-0.05,-0.05], [1.05,1.05], n);
                                   names = :cyl)
      @test m1 == m2
      @test count(x -> x !== :none, m1) > 0
    end
  end

  @testset "tags, nearest-neighboured" begin
    # The tags are a second sampled field, Int8, and NOT
    # interpolated, because the average of tag 1 and tag 2 is not a tag.
    body = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere([0.3,0.5], 0.12), 1),
                        Oblique.Tagged(Oblique.Sphere([0.7,0.5], 0.12), 2))
    sg   = Oblique.sampleGeometry(body, [0.0,0.0], [1.0,1.0], 129; tags = true)
    @test Oblique.tagsUsed(sg) == Oblique.tagsUsed(body) == Int8[1, 2]
    bad = 0
    for i = 0:200, j = 0:200
      x = SV(i/200, j/200)
      abs(Oblique.signedDistance(body, x)) < 0.06 || continue
      Oblique.surfaceTag(sg, x) == Oblique.surfaceTag(body, x) || (bad += 1)
    end
    @test bad == 0                       # anywhere near either surface

    # Without a tag field every surface is the default, which is what a
    # single-surface body wants and what keeps 'names = :body' working.
    @test Oblique.tagsUsed(Oblique.sampleGeometry(body, [0.0,0.0], [1.0,1.0], 65)) == Int8[1]
    @test Oblique.surfaceTag(Oblique.sampleGeometry(disc(), box2..., 33), SV(0.5, 0.9)) == Int8(1)
    # ... and it can be overridden, so a sampled body can join a tagged tree.
    let sg7 = Oblique.SampledGeometry([Oblique.signedDistance(disc(), SV(x, y))
                                   for x in range(-0.1, 1.1, 33),
                                       y in range(-0.1, 1.1, 33)],
                                  [-0.1,-0.1], [1.1,1.1]; tag = 7)
      @test Oblique.tagsUsed(sg7) == Int8[7]
      @test Oblique.surfaceTag(sg7, SV(0.5, 0.9)) == Int8(7)
    end
  end

  @testset "it is not isbits, and it allocates nothing anyway" begin
    # The one property of a body this type gives up, stated here rather than left to
    # be discovered: an array is a pointer. What isbits was actually protecting --
    # that evaluation allocates nothing, so a kernel can run it -- is intact, and
    # the array type is a parameter so a device array substitutes.
    sg2 = Oblique.sampleGeometry(disc(),   box2..., 17; tags = true)
    sg3 = Oblique.sampleGeometry(sphere(), box3..., 17)
    @test !isbits(sg2)
    @test isbits(Oblique.Sphere([0.5,0.5], 0.3))       # every closed form still is
    @test sg2.phi isa Matrix{Float64}              # ... and the type is a parameter

    x2, x3 = SV(0.37, 0.61), SV(0.37, 0.61, 0.43)
    @test allocOf(() -> Oblique.signedDistance(sg2, x2)) == 0
    @test allocOf(() -> Oblique.probe(sg2, x2).distance) == 0
    @test allocOf(() -> Oblique.surfaceTag(sg2, x2))     == 0
    @test allocOf(() -> Oblique.signedDistance(sg3, x3)) == 0
    @test allocOf(() -> Oblique.surfaceNormal(sg3, x3))  == 0
    # in a tree, which is how a sampled part of a compound body is evaluated
    let tree = Oblique.CSGDiff(Oblique.Box([0.05,0.05], [0.95,0.95]), sg2)
      @test allocOf(() -> Oblique.signedDistance(tree, x2)) == 0
      @test allocOf(() -> Oblique.probe(tree, x2).distance) == 0
    end
  end

  @testset "outside the sampled box" begin
    # The extension is 'phi(clamp(x)) + |x - clamp(x)|': continuous across the
    # boundary, correctly signed, and never smaller than the distance to the box
    # -- so a point outside is never mistaken for one inside the body, which is
    # the only thing anything downstream asks there.
    geom = disc()
    sg   = Oblique.sampleGeometry(geom, box2..., 65)
    for x in (SV(-3.0, 0.5), SV(0.5, 4.0), SV(-2.0, -2.0), SV(1.1 + 1e-9, 0.5))
      v = Oblique.signedDistance(sg, x)
      @test v > 0
      @test v >= Oblique.signedDistance(geom, x) - 1e-9    # an over-estimate, never under
    end
    # continuity at the seam
    for y in (0.0, 0.3, 0.77)
      a = Oblique.signedDistance(sg, SV(1.1 - 1e-9, y))
      b = Oblique.signedDistance(sg, SV(1.1 + 1e-9, y))
      @test abs(a - b) < 1.0e-8
    end
  end

  @testset "the resolution limit, demonstrated" begin
    # The same limitation the classification has, one level up: a feature
    # thinner than the SAMPLE spacing can fall entirely between the samples, and
    # is then not in the FIELD at all -- so no mesh however fine will find it,
    # and refining the samples is the only cure, exactly as refining the mesh is
    # for the other. Shown rather than described, and the middle of the sweep is
    # worth as much as the ends: the body does not appear all at once.
    #
    # The slab is deliberately at an awkward y. On 0.49 -- 0.51 every lattice
    # tried here puts a sample exactly on the mid-plane, and the body is then
    # never lost at all: a demonstration of undersampling has to avoid being a
    # demonstration of lucky alignment.
    thin = Oblique.Box([0.2, 0.5123], [0.8, 0.5323])      # 0.02 thick, off-lattice
    grid = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 6)
    nExact = Oblique.classCounts(grid, thin).cut
    @test nExact == 82

    counts = [Oblique.classCounts(grid,
                Oblique.sampleGeometry(thin, [-0.1,-0.1], [1.1,1.1], n)).cut
              for n in (17, 33, 49, 97, 241)]
    @test counts[1] == 0                 # h = 0.075: no sample is inside it
    @test counts[2] == 0                 # h = 0.0375, still twice too coarse
    @test 0 < counts[3] < nExact         # h = 0.025: 74 of 82 -- partly there
    @test counts[4] == nExact            # h = 0.0125
    @test counts[5] == nExact
  end

  @testset "cut geometry from a sampled body" begin
    # Everything the cut-cell geometry's tests assert, asked of the new
    # implementation, plus the one question only it raises: how the answer
    # converges in the SAMPLE spacing with the mesh held fixed. Both the volume
    # and the wall area are second order there, which is the same rate they
    # measure in the mesh spacing.
    geom = disc()
    ref  = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 6)
    cutE = Oblique.cutGeometry(ref, geom)
    Vex  = sum(Oblique.cutCellVolume(cutE, ref, c) for c = 1:ref.nCells
               if Oblique.isNotGhost(ref, c))
    Aex  = sum(Oblique.wallArea(cutE, k) for k = 1:length(cutE))

    eV, eA = Float64[], Float64[]
    for n in (33, 65, 129)
      sg   = Oblique.sampleGeometry(geom, box2..., n)
      grid = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 6)
      cut  = Oblique.cutGeometry(grid, sg)
      @test length(cut) == length(cutE)            # the same cells are cut
      V = sum(Oblique.cutCellVolume(cut, grid, c) for c = 1:grid.nCells
              if Oblique.isNotGhost(grid, c))
      push!(eV, abs(V - Vex))
      push!(eA, abs(sum(Oblique.wallArea(cut, k) for k = 1:length(cut)) - Aex))
    end
    for i = 2:3
      @test eV[i-1] / eV[i] > 3.5                  # 4.07, 4.02 measured
      @test eA[i-1] / eA[i] > 3.0                  # 3.69, 4.40
    end

    # ... and the exact properties are untouched, because they are statements
    # about the apertures and not about where they came from.
    for L = 3:5, n in (33, 65)
      sg   = Oblique.sampleGeometry(geom, box2..., n)
      grid = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = L)
      cut  = Oblique.cutGeometry(grid, sg)
      @test Oblique.checkCutInvariants(cut, grid) > 0  # sum_f A_f n_f == 0.0 exactly
      @test length(cut) > 0
    end
    let grid = Oblique.OctreeGrid(zeros(3), ones(3); level = 4)
      cut = Oblique.cutGeometry(grid, Oblique.sampleGeometry(sphere(), box3..., 65))
      @test Oblique.checkCutInvariants(cut, grid) > 0
    end
  end

  @testset "a solve, a regrid and a decomposition, with no new code" begin
    geom = Oblique.Sphere([0.45, 0.28], 0.15)
    sg   = Oblique.sampleGeometry(geom, [-0.05,-0.05], [1.05,0.65], (221, 177))
    physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4))
    problem = Oblique.Problem(physics,
                          Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    L = Oblique.layout(physics)
    function embed!(g, body)
      Oblique.embedBoundary!(g, body; names = :body)
      for s in (:body, :left, :right, :top, :bottom); Oblique.setBC!(g, s, Oblique.SlipWall()); end
      return g
    end
    run(g; adapt = nothing) =
      Oblique.init(problem, Oblique.MUSCLHancock(), g; ws = Oblique.Workspace(200 * g.nCells),
               control = Oblique.StepControl(cfl = 0.4),
               callbacks = adapt === nothing ? () : (Oblique.Regrid(adapt),))
    function runOn(g)
      integ = run(g)
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, L.irho]     = x[1] < 0.3 ? 2.0 : 1.0
        integ.U[c, L.irhou[1]] = 0.0
        integ.U[c, L.irhou[2]] = 0.0
        integ.U[c, L.irhoEt]   = (x[1] < 0.3 ? 3.0e5 : 1.0e5) / 0.4
      end
      t = Oblique.solve!(integ, 2.0e-4)
      return integ, t
    end

    # The sampled body and the exact one give the same MESH -- the same cells
    # cut, the same time-step sequence -- and a solution differing only by the
    # sampling error, which is the whole claim of the step.
    gE = embed!(Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 5), geom)
    gS = embed!(Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 5), sg)
    @test length(gE.cut) == length(gS.cut)
    dE, tE = runOn(gE)
    dS, tS = runOn(gS)
    # The same number of steps, and end times agreeing to the sampling error --
    # NOT to the bit. 'getTimeStep' reads the wave speeds, which read the
    # solution, which differs from the exact body's by the interpolation error;
    # a sampled body is the same body only as accurately as it was sampled, and
    # that is the honest form of this test.
    @test abs(tE - tS) / tE < 5.0e-5     # 1.2e-5 measured
    @test all(isfinite, dS.U)
    worst = maximum(abs(dE.U[c,1] - dS.U[c,1]) for c = 1:gE.nCells if Oblique.isOwned(gE, c))
    @test worst < 5.0e-3                            # 5.0e-4 measured, on a range of 1

    # A regrid re-embeds a sampled body exactly as it re-embeds a CSG one: the
    # grid carries the 'EmbeddedBody' recipe and the array rides along in it.
    # 'GeometryCriterion' works on it too, being written against 'phi' alone.
    let g = embed!(Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 4, maxLevel = 5), sg)
      ad = Oblique.Adaptation(criterion = Oblique.GeometryCriterion(sg; layers = 1.0),
                          maxLevel = 5, minLevel = 3, refineAbove = 0.6,
                          coarsenBelow = 0.25, bufferLayers = 1, interval = 2)
      d = run(g; adapt = ad)
      for c = 1:g.nCells
        d.U[c, L.irho] = 1.2; d.U[c, L.irhou[1]] = 0.0
        d.U[c, L.irhou[2]] = 0.0; d.U[c, L.irhoEt] = 1.0e5 / 0.4
      end
      n0 = g.nInteriorCells
      Oblique.solve!(d, 3.0e-4)
      @test g.nInteriorCells > n0                   # it did refine at the body
      @test length(g.cut) > 0                       # ... and re-embedded
      Oblique.checkOctreeInvariants(g)
      # Freestream preservation through the regrid, on a body that is now an
      # array rather than a formula. ROUND-OFF and not exactly, which is not a
      # weakening: a MARCHED freestream on a mesh a CURVED
      # body cuts is round-off, because 'fluxFaceToCell!' multiplies by the area
      # before summing and a cut cell's apertures differ. Density survives one
      # order better than the rest -- its flux is 'rho*u.n' and the momentum
      # rows drift first -- so it held at '===' until the drift in 'rhou'
      # (measured 1e-13 here) tipped one cell of six hundred by a single ulp.
      # The EXACT statements about a uniform state live where they are exact:
      # over a regrid alone and through a run on an AXIS-ALIGNED cut mesh,
      # where the apertures do not differ. Both still assert '==='.
      @test maximum(abs(d.U[c, L.irho] - 1.2)
                    for c = 1:g.nCells if Oblique.isOwned(g, c)) < 1.0e-14
    end

    # Decomposed, the geometry a rank computes is the serial one restricted, to
    # the BIT -- the geometry is a function of the body alone, and a replicated
    # read-only array keeps that: every rank evaluates the same interpolant at
    # the same point.
    function build(comm, rank, nR)
      tree = Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 4)
      g = comm === nothing ? tree :
          Oblique.partitionedOctreeGrid(tree, Oblique.mortonPartition(tree, nR), rank;
                                    haloDepth = 2, comm = comm, nRanks = nR)
      return embed!(g, sg)
    end
    serial = build(nothing, 0, 1)
    ref = Dict{Int64,NTuple{3,Float64}}()
    for k = 1:length(serial.cut)
      c = serial.cut.cutCell[k]
      ref[Oblique.domainCellId(serial, c)] =
        (serial.cut.cutVolume[k], Oblique.wallArea(serial.cut, k),
         Oblique.wallDistance(serial.cut, k))
    end
    @test length(ref) > 0
    for nR in (2, 3, 4)
      world = Oblique.LoopbackWorld(nR)
      seen = Ref(0); worst = Ref(0.0)
      Oblique.lockstep(world) do r
        g = build(Oblique.LoopbackComm(world, r-1), r-1, nR)
        for k = 1:length(g.cut)
          c = g.cut.cutCell[k]
          Oblique.isOwned(g, c) || continue
          seen[] += 1
          v = ref[Oblique.domainCellId(g, c)]
          worst[] = max(worst[],
                        abs(g.cut.cutVolume[k]        - v[1]),
                        abs(Oblique.wallArea(g.cut, k)    - v[2]),
                        abs(Oblique.wallDistance(g.cut, k) - v[3]))
        end
      end
      @test seen[]  == length(ref)
      @test worst[] === 0.0
    end
  end

  @testset "the ghost-cell wall reads it too" begin
    # The other embedded wall, and it needs 'probe' and nothing else -- so a
    # sampled body works there for the same reason it works everywhere else.
    for body in (Oblique.Sphere([0.5,0.5], 0.2),
                 Oblique.sampleGeometry(Oblique.Sphere([0.5,0.5], 0.2),
                                    [-0.05,-0.05], [1.05,1.05], 161))
      inside = Oblique.CSGComplement(body)     # flow INSIDE the disc: the rim is the
      grid, _ = Oblique.CartesianGridBlocked([40,40], [0.0,0.0], [1.0,1.0],
                                         inside; names = :cyl)
      wall = Oblique.GhostCellWall(grid.boundaryGroup[:cyl], grid, inside)
      rep  = Oblique.wallStencilReport(wall)
      @test grid.boundaryGroup[:cyl].nf > 0
      @test rep.fallback  == 0
      @test rep.submerged == 0
    end
  end
end

@asfunction @testset "Ghost-cell embedded wall" begin

  # A closed channel inclined at 30 degrees. The two long walls are the embedded
  # surface; the end caps are axis-aligned and are named separately, which is
  # the surface tags doing real work -- one body, two conditions.
  TH   = pi/6
  nrm  = SV(-sin(TH), cos(TH))
  tvec = SV(cos(TH), sin(TH))
  chan(capTag) = Oblique.CSGUnion(
      Oblique.Halfspace([0.5,  0.30], [ nrm[1],  nrm[2]]; tag = 1),
      Oblique.Halfspace([0.5,  0.62], [-nrm[1], -nrm[2]]; tag = 1),
      Oblique.Halfspace([0.10, 0.5 ], [ 1.0, 0.0];        tag = capTag),
      Oblique.Halfspace([0.90, 0.5 ], [-1.0, 0.0];        tag = capTag))

  N, x0, x1 = [40, 40], [0.0, 0.0], [1.0, 1.0]
  names2 = Dict(1 => :wall, 2 => :cap)

  # The ghost-cell wall and the staircase are compared under the boundary
  # reconstruction the ghost-cell wall takes.
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4))
  problem = Oblique.Problem(physics,
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                         reconstructVars = Oblique.PrimitiveVars(),
                                         boundary = Oblique.CellBoundary()))
  L = Oblique.layout(physics)

  makeGrid(geom, names) = first(Oblique.CartesianGridBlocked(N, x0, x1, geom; names = names))

  # Once the grid's conditions are attached.
  makeRun(grid) = Oblique.init(problem, Oblique.MUSCLHancock(), grid;
                           ws = Oblique.Workspace(90 * max(grid.nCells, grid.nFaces)),
                           control = Oblique.StepControl(cfl = 0.4))

  # A physical, spatially LINEAR conserved state. Every COMPONENT of U must be
  # linear in x, which is stricter than it looks: writing the momentum as
  # rho*(a + b*x) would make it a product of two linear functions, hence
  # quadratic, and the interpolation would then be exact only to O(h^2) -- which
  # is the right answer to the wrong question.
  linU(x) = SV(1.2   + 0.30*x[1] - 0.20*x[2],
                   48.0  + 9.00*x[1],
                  -30.0  + 7.00*x[2],
                   2.6e5 + 1.10e4*x[1] - 6.0e3*x[2])

  @testset "the interpolation stencil" begin
    geom = chan(2)
    grid = makeGrid(geom, names2)
    g = grid.boundaryGroup[:wall]
    bd = Oblique.GhostCellWall(g, grid, geom)
    s  = bd.imagePoints
    rep = Oblique.wallStencilReport(bd)

    # One entry per COVERED cell that borders fluid, not per face.
    @test length(s) == length(unique(g.gcell))
    @test length(s) < g.nf                     # so cells really do share faces
    @test rep.cells == length(s)
    @test rep.linear == length(s)              # every fit was well posed here
    @test rep.fallback == 0
    @test rep.meanStencil > 4.0

    for k = 1 : length(s)
      lo, hi = s.offset[k], s.offset[k+1] - 1
      @test hi >= lo
      # It reads only real cells, never another covered one -- which is what
      # makes the fill order-independent.
      for p = lo:hi; @test Oblique.isNotGhost(grid, s.cell[p]); end
      # The nearest cell is first: it is the reference the correction form uses.
      xIP = Oblique.cellCentroid(grid, s.gcell[k]) +
            2.0 * s.wallDist[k] * SV(s.normal[k,1], s.normal[k,2])
      d0 = Oblique.cellCentroid(grid, s.cell[lo]) - xIP
      for p = lo:hi
        dp = Oblique.cellCentroid(grid, s.cell[p]) - xIP
        @test dot(d0, d0) <= dot(dp, dp) + 1e-14
      end
      # Linear consistency: the weights sum to one and annihilate the offsets.
      @test sum(s.weight[lo:hi]) ≈ 1.0
      mom = SV(0.0, 0.0)
      for p = lo:hi
        mom = mom + s.weight[p] * (Oblique.cellCentroid(grid, s.cell[p]) - xIP)
      end
      @test maximum(abs.(mom)) < 1e-13
      # The normal is the wall's, and the image point is outside the solid.
      @test SV(s.normal[k,1], s.normal[k,2]) ≈ nrm || SV(s.normal[k,1], s.normal[k,2]) ≈ -nrm
      @test s.wallDist[k] > 0
    end
  end

  @testset "what the interpolation reproduces" begin
    geom = chan(2)
    grid = makeGrid(geom, names2)
    bd = Oblique.GhostCellWall(grid.boundaryGroup[:wall], grid, geom)
    s  = bd.imagePoints

    # A UNIFORM field must come back BIT FOR BIT. That is why the interpolation
    # is written as a correction to the nearest cell rather than as a bare
    # weighted sum: the weights only sum to one to round-off, and a freestream
    # that does not reproduce itself is one the wall slowly eats.
    uni = fill(7.25, grid.nCells)
    @test Oblique.interpolateToImagePoints(s, uni) == fill(7.25, length(s))

    # A LINEAR field must come back to round-off. This is the property inverse
    # distance weighting would not have, and the reason the wall is second order.
    f(x) = 3.0 + 2.0*x[1] - 5.0*x[2]
    lin  = [f(Oblique.cellCentroid(grid, c)) for c = 1:grid.nCells]
    got  = Oblique.interpolateToImagePoints(s, lin)
    for k = 1 : length(s)
      xIP = Oblique.cellCentroid(grid, s.gcell[k]) +
            2.0 * s.wallDist[k] * SV(s.normal[k,1], s.normal[k,2])
      @test got[k] ≈ f(xIP) atol=1e-12
    end
  end

  @testset "the reflection is a slip wall" begin
    geom = chan(2)
    grid = makeGrid(geom, names2)
    bd = Oblique.GhostCellWall(grid.boundaryGroup[:wall], grid, geom)
    s  = bd.imagePoints
    U, V = zeros(grid.nCells, L.nv), zeros(grid.nCells, L.np)
    ex = Oblique.SerialExec()

    for c = 1 : grid.nCells
      u = linU(Oblique.cellCentroid(grid, c))
      for j = 1:4; U[c,j] = u[j]; end
    end
    Oblique.updatePrimitives!(physics, U, V, Oblique.notGhostMask(grid), ex)
    Oblique.evaluateBoundary!(bd, grid.boundaryGroup[:wall], U, V, 0.0, physics, grid, ex)

    # For a linear state the ghost cell must hold the EXACT analytic mirror:
    # scalars copied, the normal momentum negated, the tangential kept.
    for k = 1 : length(s)
      n   = SV(s.normal[k,1], s.normal[k,2])
      xIP = Oblique.cellCentroid(grid, s.gcell[k]) + 2.0 * s.wallDist[k] * n
      want = linU(xIP)
      m    = SV(want[2], want[3])
      m    = m - 2.0*dot(m, n)*n
      g    = s.gcell[k]
      @test U[g, L.irho]   ≈ want[1] rtol=1e-10
      @test U[g, L.irhou[1]] ≈ m[1]  rtol=1e-10 atol=1e-9
      @test U[g, L.irhou[2]] ≈ m[2]  rtol=1e-10 atol=1e-9
      @test U[g, L.irhoEt] ≈ want[4] rtol=1e-10
      # A reflection preserves |u|^2, so the energy and hence the pressure are
      # untouched -- which is why doing this in conserved variables needs no
      # thermodynamics at all.
      mi = SV(want[2], want[3])
      @test dot(m, m) ≈ dot(mi, mi) rtol=1e-12
    end

    # No allocation per ghost cell: this runs every step.
    let b = bd, gg = grid, pp = physics, UU = U, VV = V, grp = grid.boundaryGroup[:wall]
      @test allocOf(() -> Oblique.evaluateBoundary!(b, grp, UU, VV, 0.0, pp, gg, ex)) == 0
    end
  end

  # A uniform flow ALONG the wall, run for a while. This is the gate.
  function freestreamDrift(kind)
    geom = chan(2)
    grid = makeGrid(geom, names2)
    kind === :ghost ? Oblique.GhostCellWall(grid.boundaryGroup[:wall], grid, geom) :
                      Oblique.setBC!(grid, :wall, Oblique.SlipWall())
    Oblique.setBC!(grid, :cap, Oblique.Zerograd())
    integ = makeRun(grid)
    U, th = integ.U, physics.thermo

    rho, P, spd = 1.2, 1.0e5, 200.0
    U[:, L.irho]     .= rho
    U[:, L.irhou[1]] .= rho*spd*tvec[1]
    U[:, L.irhou[2]] .= rho*spd*tvec[2]
    U[:, L.irhoEt]   .= rho*(th.Cv*P/(rho*th.R) + 0.5*spd^2)
    U0 = copy(U)
    Oblique.solve!(integ, 4.0e-4)
    own = Oblique.ownedFlags(grid)
    return maximum(abs, U[own,:] .- U0[own,:]), all(isfinite, U)
  end

  @testset "a tangential freestream is preserved exactly" begin
    dGhost, okG = freestreamDrift(:ghost)
    dStair, okS = freestreamDrift(:stair)
    @test okG && okS

    # EXACTLY zero, not to a tolerance. The interpolation returns the uniform
    # state bit for bit, u.n is exactly zero so the reflection is the identity,
    # and a uniform state has zero residual because a closed cell's face areas
    # and normals sum to zero.
    @test dGhost == 0.0

    # 'SlipWall' on the same mesh imposes the STAIRCASE's normal at every face and
    # so cannot carry this flow at all. The gap is the whole point of the ghost-cell wall.
    @test dStair > 1.0e4
  end

  @testset "... and it is not conservative, which is the price" begin
    # A closed box, so nothing can leave and any change in the total is leakage
    # through the body. Stated as a measurement rather than a caveat: 'SlipWall'
    # conserves EXACTLY because it imposes the flux; the ghost-cell wall lets the
    # ordinary Riemann solver compute a face flux that is not zero.
    function drift(kind)
      geom = chan(1)                       # caps are wall too: a closed box
      grid = makeGrid(geom, :wall)
      kind === :ghost ? Oblique.GhostCellWall(grid.boundaryGroup[:wall], grid, geom) :
                        Oblique.setBC!(grid, :wall, Oblique.SlipWall())
      integ = makeRun(grid)
      Cv, R = physics.thermo.Cv, physics.thermo.R
      for c = 1 : grid.nCells
        x   = Oblique.cellCentroid(grid, c)
        hot = (x[1]-0.35)^2 + (x[2]-0.38)^2 < 0.09^2
        rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
        integ.U[c, L.irho]   = rho
        integ.U[c, L.irhoEt] = rho*Cv*P/(rho*R)
      end
      integ.U[:, L.irhou] .= 0.0
      own = Oblique.ownedFlags(grid)
      m0  = sum(integ.U[own, L.irho])
      Oblique.solve!(integ, 3.0e-4)
      return (sum(integ.U[own, L.irho]) - m0)/m0, all(isfinite, integ.U),
             minimum(integ.V[own, L.iP])
    end

    mStair, okS, pS = drift(:stair)
    mGhost, okG, pG = drift(:ghost)
    @test okS && okG
    @test pS > 0 && pG > 0
    @test mStair == 0.0                    # a flux-imposed wall conserves exactly
    @test mGhost != 0.0                    # and this one does not
    @test abs(mGhost) < 1.0e-2             # ... but by a truncation error, not a bug
  end

  @testset "the machinery is grid-generic" begin
    # There is no blocked OCTREE (an octree takes cut cells instead), but
    # the image points and their weights need only cellCentroid, stencil and
    # isNotGhost, so they build on any grid.
    oct  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    ball = Oblique.Sphere([0.5, 0.5], 0.2)
    covered = [c for c = 1:oct.nCells if Oblique.classifyCell(oct, c, ball) === Oblique.COVERED]
    @test !isempty(covered)
    s = Oblique.wallStencil(oct, ball, covered)
    @test length(s) == length(covered)
    uni = fill(-3.5, oct.nCells)
    @test Oblique.interpolateToImagePoints(s, uni) == fill(-3.5, length(s))
  end

  @testset "an empty group is refused" begin
    # A geometry that blocks nothing gives a group with no faces, and a wall
    # with no cells is a silent no-op rather than an error unless it is caught.
    geom = chan(2)
    grid = makeGrid(geom, names2)
    # a rank that does not reach the left side keeps an empty ':left'
    dec = Oblique.CartesianDecomposition([8, 4], [0.0, 0.0], [1.0, 1.0]; nRanks = 2, haloDepth = 1)
    empty = Oblique.partitionedGrid(dec, 1).boundaryGroup[:left]
    @test empty.nf == 0
    @test_throws ErrorException Oblique.GhostCellWall(empty, grid, geom)
  end

  @testset "three surfaces, three conditions, one body" begin
    # The shape examples/cylinder_shock_walls_2D.jl is built on, shrunk to a
    # test: a tube whose walls the mesh fits, an inlet at one end, and a
    # cylinder in the middle that it does not fit -- one CSG tree, three tags.
    #
    # What this covers that the testsets above do not is the DRIVER
    # combination: an 'Inlet' on a blocked-cell group (which is neither an
    # outer boundary nor an embedded one, and had no coverage), a plain 'SlipWall'
    # and a 'GhostCellWall' all filling ghosts in the same call, and the two
    # wall treatments swapped with nothing else changed.
    W, R = 0.05, 0.10
    tube() = Oblique.CSGUnion(
        Oblique.Halfspace([W,     0.0], [ 1.0,  0.0]; tag = 1),      # the inlet end
        Oblique.Halfspace([1.0-W, 0.0], [-1.0,  0.0]; tag = 2),
        Oblique.Halfspace([0.0,     W], [ 0.0,  1.0]; tag = 2),
        Oblique.Halfspace([0.0, 1.0-W], [ 0.0, -1.0]; tag = 2),
        Oblique.Sphere([0.45, 0.5], R;                 tag = 3))
    names3 = Dict(1 => :inlet, 2 => :tube, 3 => :cyl)

    function tubeRun(cylWall::Symbol)
      geom = tube()
      grid = makeGrid(geom, names3)
      Oblique.setBC!(grid, :inlet, Oblique.Inlet(pressure = 4.5e5, density = 2.6667,
                                         velocity = [467.7, 0.0]))
      Oblique.setBC!(grid, :tube, Oblique.SlipWall())
      cylWall === :ghost ? Oblique.GhostCellWall(grid.boundaryGroup[:cyl], grid, geom) :
                           Oblique.setBC!(grid, :cyl, Oblique.SlipWall())
      integ = makeRun(grid)
      Cv, Rg = physics.thermo.Cv, physics.thermo.R
      for c = 1 : grid.nCells
        hot = Oblique.cellCentroid(grid, c)[1] < 0.25
        rho, u, P = hot ? (2.6667, 467.7, 4.5e5) : (1.0, 0.0, 1.0e5)
        integ.U[c, L.irho]     = rho
        integ.U[c, L.irhou[1]] = rho * u
        integ.U[c, L.irhou[2]] = 0.0
        integ.U[c, L.irhoEt]   = rho * (Cv * P/(rho*Rg) + 0.5*u^2)
      end
      m0 = Oblique.reduceSum(grid, integ.U, L.irho)
      # The actual final time, not the requested one: whole steps do not land
      # on it, and the inlet's admitted mass has to be counted over the time
      # that was really marched.
      t = Oblique.solve!(integ, 3.0e-4)
      return grid, integ, m0, t
    end

    gGrid, gData, gM0, gT = tubeRun(:ghost)
    sGrid, sData, sM0, sT = tubeRun(:staircase)

    @test sort(collect(keys(gGrid.boundaryGroup))) == [:cyl, :inlet, :tube]
    @test gGrid.boundaryGroup[:inlet].boundaryCondition isa Oblique.Inlet
    @test gGrid.boundaryGroup[:tube ].boundaryCondition isa Oblique.SlipWall
    @test gGrid.boundaryGroup[:cyl  ].boundaryCondition isa Oblique.GhostCellWall
    @test sGrid.boundaryGroup[:cyl  ].boundaryCondition isa Oblique.SlipWall

    # Every inlet face is normal to x: the leftmost solid column has no fluid
    # above or below it, so the tag never leaks onto a y-face. If it did, the
    # inlet would be blowing sideways.
    for ib = 1 : gGrid.boundaryGroup[:inlet].nf
      d = Oblique.cellCentroid(gGrid, gGrid.boundaryGroup[:inlet].gcell[ib]) -
          Oblique.cellCentroid(gGrid, gGrid.boundaryGroup[:inlet].bcell[ib])
      @test abs(d[2]) < 1e-14
    end

    @test all(isfinite, gData.U) && all(isfinite, sData.U)
    @test minimum(gData.U[:, L.irho]) > 0.0
    @test Oblique.reduceMax(gGrid, gData.V, L.iP) > 1.0e6     # it reflected

    # The two runs differ, and only at the cylinder: the wall treatment is the
    # single thing that changed.
    @test gData.U != sData.U

    # And they differ in the way the walls' comparison measures. The staircase is exactly
    # conservative; the ghost-cell wall is not, and the leak is small.
    mDot = 2.6667 * 467.7 * gGrid.boundaryGroup[:inlet].nf * gGrid.C_dx[2] /
           prod(gGrid.C_dx)
    balOf(grid, integ, m0, t) =
      (Oblique.reduceSum(grid, integ.U, L.irho) - m0 - mDot*t) / m0
    @test abs(balOf(sGrid, sData, sM0, sT)) < 1.0e-12
    @test balOf(gGrid, gData, gM0, gT) != 0.0
    @test abs(balOf(gGrid, gData, gM0, gT)) < 1.0e-2
  end
end
