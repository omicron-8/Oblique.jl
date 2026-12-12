# The octree grid and its regrid.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
# The octree grid: the tree, no adaptivity.
#
# Two halves, deliberately kept apart: does the grid satisfy its own invariants,
# and does the solver work on it. The first is checkable directly and sharply --
# areas, volumes and levels are exact integers-times-powers-of-two -- which is
# the property to exploit rather than inferring everything
# from a solver result.
# ---------------------------------------------------------------------------
@asfunction @testset "Octree grid" begin

  @testset "tree identity" begin
    # The packed (code, level) identity is injective ACROSS levels, which raw
    # Morton codes are not: code 0 is a different cell at every level. This is
    # the cross-level comparison that is easy to get wrong.
    for D in (2, 3)
      ids = Set{Int64}()
      for level = 0:3, code = 0 : (1 << (D*level)) - 1
        push!(ids, Oblique.octreeId(code, level, Val(D)))
      end
      @test length(ids) == sum(1 << (D*l) for l = 0:3)     # no collisions at all
      # ...because a level-L id lands in [2^(D*L), 2^(D*(L+1))), and those
      # ranges are disjoint. Stated directly so the reason survives the test.
      for level = 0:3
        lo, hi = Int64(1) << (D*level), Int64(1) << (D*(level+1))
        @test all(lo <= Oblique.octreeId(code, level, Val(D)) < hi
                  for code = 0 : (1 << (D*level)) - 1)
      end
    end
    @test Oblique.octreeId(0, 1, Val(2)) != Oblique.octreeId(0, 2, Val(2))

    # Children in index order are children in Morton order, which is what lets
    # the depth-first build emit leaves already sorted.
    for D in (2, 3)
      parent = ntuple(d -> Int64(1), D)
      keys_  = [Oblique.mortonEncode(Oblique.SmallVec(Oblique.octreeChild(parent, i, Val(D))), 3)
                for i = 0 : (1 << D) - 1]
      @test issorted(keys_)
    end

    # A child's code really is the parent's shifted up by D bits.
    for D in (2, 3), i = 0 : (1 << D) - 1
      parent = ntuple(d -> Int64(d), D)
      pc = Oblique.mortonEncode(Oblique.SmallVec(parent), 2)
      cc = Oblique.mortonEncode(Oblique.SmallVec(Oblique.octreeChild(parent, i, Val(D))), 3)
      @test cc >> D == pc
      @test cc & ((1 << D) - 1) == i
    end
  end

  # A uniformly refined tree is the equivalent CartesianGrid. Not merely close:
  # rootSize/2^level and (x1-x0)/N are the same division of the same operands, so
  # the geometry comes out bit for bit and only the face ORDER differs.
  @testset "uniform tree reproduces CartesianGrid geometry" begin
    for (x0, x1, level) in (([0.0,0.0], [1.0,0.6], 3),
                            ([-0.5,0.25], [1.5,1.25], 2),
                            ([0.0,0.0,0.0], [1.0,1.0,1.0], 2),
                            ([0.0,0.0,0.0], [2.0,1.0,0.5], 2))
      D  = length(x0)
      n  = 1 << level
      go = Oblique.OctreeGrid(x0, x1; level = level)
      gc = Oblique.CartesianGrid(fill(n, D), x0, x1)

      @test go.nInteriorCells == n^D
      @test go.nInteriorCells == count(c -> Oblique.isOwned(gc, c), 1:gc.nCells)
      @test go.nFaces == gc.nFaces

      co = sort([Tuple(Oblique.cellCentroid(go, c)) for c = 1:go.nInteriorCells])
      cc = sort([Tuple(Oblique.cellCentroid(gc, c)) for c = 1:gc.nCells if Oblique.isOwned(gc, c)])
      @test co == cc                                   # bit for bit

      vo = sort([Oblique.cellVolume(go, c) for c = 1:go.nInteriorCells])
      vc = sort([Oblique.cellVolume(gc, c) for c = 1:gc.nCells if Oblique.isOwned(gc, c)])
      @test vo == vc

      @test sort(unique(Oblique.faceArea(go, f)     for f = 1:go.nFaces)) ==
            sort(unique(Oblique.faceArea(gc, f)     for f = 1:gc.nFaces))
      @test sort(unique(Oblique.faceDistance(go, f) for f = 1:go.nFaces)) ==
            sort(unique(Oblique.faceDistance(gc, f) for f = 1:gc.nFaces))

      dxo = zeros(go.nCells); Oblique.deltaX!(go, dxo)
      dxc = zeros(gc.nCells); Oblique.deltaX!(gc, dxc)
      @test unique(dxo) == unique(dxc)

      # every cell has 2*D faces when nothing is refined
      @test all(c -> Oblique.nCellFaces(go, c) == 2*D, 1:go.nInteriorCells)
      Oblique.checkBoundarySides(go, verbose = false)
    end
  end

  @testset "invariants" begin
    trees = (("uniform 2D",  Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 3)),
             ("refined 2D",  Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3, maxLevel = 4,
                               refine = (x,l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.09)),
             ("two levels",  Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 2, maxLevel = 4,
                               refine = (x,l) -> l < 3 ? x[1] < 0.5 : x[1] < 0.25)),
             # a 3-level jump the criterion asks for and 2:1 balance grades down
             ("balanced collar", Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2, maxLevel = 5,
                               refine = (x,l) -> (x[1]-0.3)^2 + (x[2]-0.7)^2 < 0.01)),
             ("uniform 3D",  Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 2)),
             ("refined 3D",  Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 2, maxLevel = 3,
                               refine = (x,l) -> x[1] < 0.5)),
             ("collar 3D",   Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 1, maxLevel = 3,
                               refine = (x,l) -> x[1] < 0.3)))

    for (name, g) in trees
      @testset "$name" begin
        D = g.dim
        @test Oblique.checkOctreeInvariants(g) >= 0

        # every face has one L and one R, and the lower-coordinate cell is L --
        # which is what makes the normal +e_d and the cheap face frame correct
        for f = 1:g.nFaces
          cL, cR = Oblique.LCell(g, f), Oblique.RCell(g, f)
          d = g.faceAxis[f]
          @test cL != cR
          @test Oblique.cellCentroid(g, cL)[d] < Oblique.cellCentroid(g, cR)[d]
          @test Oblique.faceNormal(g, f)[d] == 1.0
        end

        # the leaves tile the domain
        @test sum(Oblique.cellVolume(g, c) for c = 1:g.nInteriorCells) ≈
              prod(g.rootSize[d] for d = 1:D)

        # ghost cells: exactly one per boundary face, mirrored a full cell out
        @test g.nBoundaryCells == g.nBoundaryFaces
        @test count(c -> Oblique.isGhost(g, c), 1:g.nCells) == g.nBoundaryCells
        for group in values(g.boundaryGroup), ib = 1:group.nf
          b, gh = group.bcell[ib], group.gcell[ib]
          @test Oblique.isOwned(g, b) && Oblique.isGhost(g, gh)
          @test group.dx[ib] ≈ Oblique.faceDistance(g, group.bface[ib])
          @test norm(Oblique.cellCentroid(g, gh) - Oblique.cellCentroid(g, b)) ≈ group.dx[ib]
        end
        Oblique.checkBoundarySides(g, verbose = false)

        # identity is unique over the leaves, and absent for ghosts
        ids = [Oblique.domainCellId(g, c) for c = 1:g.nInteriorCells]
        @test length(unique(ids)) == g.nInteriorCells
        @test all(c -> Oblique.domainCellId(g, c) == -1, g.nInteriorCells+1:g.nCells)

        # leaves are stored in Morton order
        @test issorted([Oblique.mortonId(g, c) for c = 1:g.nInteriorCells])

        # cellVertex agrees with the matrix form, and the vertices bound the cell
        for c = 1:min(g.nInteriorCells, 40)
          V = Oblique.cellVertexes(g, c)
          @test Oblique.nCellVerts(g, c) == size(V, 1) == 1 << D
          for i = 1:size(V, 1)
            @test collect(Oblique.cellVertex(g, c, i)) ≈ V[i,:]
          end
          mean = sum(Oblique.cellVertex(g, c, i) for i = 1:size(V,1)) / size(V,1)
          @test all(k -> mean[k] ≈ Oblique.cellCentroid(g, c)[k], 1:D)
        end

        # stencils hold real cells only, and never the cell itself
        for kind in Oblique.STENCIL_KINDS, c = 1:g.nInteriorCells
          s = Oblique.stencil(g, c, kind)
          @test all(cc -> Oblique.isNotGhost(g, cc), s)
          @test !(c in s)
        end
      end
    end
  end

  # The sub-face identity of a split face, checked where it actually bites. This is
  # the enabler for conservation without a refluxing pass, so it is checked as
  # geometry rather than inferred from a conserved total.
  @testset "split faces" begin
    g = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3, maxLevel = 4,
                       refine = (x,l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.09)
    @test Oblique.checkOctreeInvariants(g) > 0        # the case is not degenerate

    # a coarse cell facing refined neighbours has more than 2*D faces
    @test any(c -> Oblique.nCellFaces(g, c) > 2*g.dim, 1:g.nInteriorCells)

    # every coarse-fine face is owned by the FINE cell and carries the FINE area
    nCF = 0
    for f = 1:g.nFaces
      cL, cR = Oblique.LCell(g, f), Oblique.RCell(g, f)
      g.cellLevel[cL] == g.cellLevel[cR] && continue
      nCF += 1
      fine = g.cellLevel[cL] > g.cellLevel[cR] ? cL : cR
      @test g.faceOwner[f] == fine
      h = Oblique.cellSize(g, fine)
      d = g.faceAxis[f]
      @test Oblique.faceArea(g, f) == prod(h[k] for k = 1:g.dim if k != d)
      # the fine face's centroid lies ON the shared plane
      @test Oblique.faceCentroid(g, f)[d] ≈ Oblique.cellCentroid(g, fine)[d] +
            (g.faceOwner[f] == cL ? 0.5 : -0.5) * h[d]
    end
    @test nCF > 0

    # 3D too, where a split face is 4 sub-faces rather than 2
    g3 = Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 2, maxLevel = 3,
                        refine = (x,l) -> x[1] < 0.5)
    @test Oblique.checkOctreeInvariants(g3) > 0
    @test any(c -> Oblique.nCellFaces(g3, c) == 2*3 + 3, 1:g3.nInteriorCells)
  end

  # 2:1 balance is ENFORCED rather than required. The criterion says
  # where the solution wants resolution; the transition layers that implies are
  # the mesh's business, so whatever is asked for, what gets built is balanced.
  # Three properties carry that claim: the result is balanced, it is never
  # coarser than the criterion asked for anywhere, and an already balanced
  # request is left exactly alone.
  @testset "2:1 balance is enforced" begin
    # One quadrant driven straight to level 4 while the other three would stay
    # at level 1: a 3-level jump, which a builder without balance would refuse.
    crit = (x,l) -> x[1] < 0.5 && x[2] < 0.5
    g = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 1, maxLevel = 4, refine = crit)
    @test Oblique.checkOctreeInvariants(g) > 0          # and the case is not degenerate
    for f = 1:g.nFaces
      @test abs(g.cellLevel[Oblique.LCell(g,f)] - g.cellLevel[Oblique.RCell(g,f)]) <= 1
    end

    # The collar is graded, one level at a time, and nothing is left at the two
    # coarsest levels: all three remaining quadrants touch the refined one.
    @test Oblique.levelHistogram(g) == [0, 0, 8, 16, 64]
    @test maximum(g.cellLevel[1:g.nInteriorCells]) == 4     # maxLevel still respected

    # The criterion is a lower bound on refinement and never an upper one. This
    # criterion is inherited by a cell's children, so any leaf whose own centroid
    # satisfies it would have been split again had it not already hit maxLevel.
    for c = 1:g.nInteriorCells
      @test !crit(Oblique.cellCentroid(g, c), g.cellLevel[c]) || g.cellLevel[c] == 4
    end

    # The enforcement itself, at the level it is written: a fixed point over the
    # leaf list, adding cells and never removing them. The last two arguments are
    # (x0, rootSize), which coincide here because the box starts at the origin.
    req = Oblique._octreeLeaves(Val(2), 1, 4, crit,
                            Oblique.SmallVec([0.0,0.0]), Oblique.SmallVec([1.0,1.0]))
    bal, added, sweeps = Oblique._balanceLeaves(req, 4, Val(2))
    @test length(req) == 67                       # 64 at level 4 + three quadrants
    @test length(bal) == length(req) + added
    @test sweeps == 3                             # one per level of the collar
    @test issorted([Oblique.octreeSortKey(Oblique.mortonEncode(Oblique.SmallVec(ijk), Int(l)),
                                      l, 4, Val(2)) for (l, ijk) in bal])

    # Nothing was coarsened: every balanced leaf sits inside a requested leaf,
    # which can only be true if the requested one was the same or coarser.
    reqKeys = Set(Oblique.octreeKey(ijk, Int(l), Val(2)) for (l, ijk) in req)
    for (l, ijk) in bal
      @test any(up -> Oblique.octreeKey(ntuple(d -> ijk[d] >> (Int(l) - up), 2), up,
                                    Val(2)) in reqKeys, Int(l) : -1 : 0)
    end

    # ...and it is a fixed point: re-running it on its own output changes nothing.
    @test Oblique._balanceLeaves(bal, 4, Val(2))[2] == 0

    # An already balanced request must come out untouched, or the enforcement is
    # refining cells nobody asked to refine.
    for (lv, mx, r) in ((2, 3, (x,l) -> x[1] < 0.5),
                        (3, 3, (x,l) -> true),
                        (2, 4, (x,l) -> l < 3 ? x[1] < 0.5 : x[1] < 0.25))
      req2 = Oblique._octreeLeaves(Val(2), lv, mx, r,
                               Oblique.SmallVec([0.0,0.0]), Oblique.SmallVec([1.0,0.6]))
      @test Oblique._balanceLeaves(req2, mx, Val(2))[2] == 0
    end

    # 3D, where a collar cell is added on 6 sides rather than 4.
    #
    # It is also the case that says what balance is a statement ABOUT. The
    # four level-1 cells at x > 0.5 face the level-1 box at x < 0.5, and that box
    # holds level-3 leaves -- but only in its own far half, at x < 0.25. What
    # they actually face is the level-2 layer at 0.25 < x < 0.5, one level finer,
    # and a two-level jump behind a conforming neighbour is not something a face
    # can be split across. So they stay at level 1, and 2:1 balance means what
    # checkOctreeInvariants checks: a bound on the levels across a FACE.
    g3 = Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 1, maxLevel = 3,
                        refine = (x,l) -> x[1] < 0.3)
    @test Oblique.checkOctreeInvariants(g3) > 0
    for f = 1:g3.nFaces
      @test abs(g3.cellLevel[Oblique.LCell(g3,f)] - g3.cellLevel[Oblique.RCell(g3,f)]) <= 1
    end
    @test Oblique.levelHistogram(g3) == [0, 4, 16, 128]
    @test sum(Oblique.cellVolume(g3, c) for c = 1:g3.nInteriorCells) ≈ 1.0
    # and the mesh does hold the two-level jump the sentence above describes,
    # so the case is not vacuous
    @test any(c -> g3.cellLevel[c] == 1, 1:g3.nInteriorCells) &&
          any(c -> g3.cellLevel[c] == 3, 1:g3.nInteriorCells)
  end

  # Which cells are ADJACENT, as opposed to which cells the stencil names. The
  # regrid's buffer is the one caller and it needs the relation to read the
  # same in both directions, which the stencil does not at a coarse-fine
  # interface.
  @testset "cellsAdjacent" begin
    for (nm, g) in (("uniform 2D", Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3)),
                    ("refined 2D", Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2,
                        maxLevel = 5, refine = (x,l) -> x[1] < 0.3 && x[2] < 0.3)),
                    ("refined 3D", Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0];
                        level = 2, maxLevel = 4, refine = (x,l) -> x[1]+x[2]+x[3] < 0.8)))
      @testset "$nm" begin
        n     = g.nInteriorCells
        stenc = [[nb for nb in Oblique.stencil(g, c, Oblique.WideNeighbours()) if nb <= n] for c = 1:n]

        # Symmetric where it matters: within the stencil, adjacency reads the
        # same from both ends. That is what lets the buffer be evaluated as a
        # pull -- the only direction a rank can evaluate for its own cells.
        @test all(c -> all(nb -> !Oblique.cellsAdjacent(g, c, nb) ||
                                 (c in stenc[nb] && Oblique.cellsAdjacent(g, nb, c)),
                           stenc[c]), 1:n)

        # Every face neighbour is adjacent, by construction.
        @test all(c -> all(i -> begin
                    nbr, _, _ = Oblique.cellFaceGeom(g, c, i)
                    !Oblique.isNotGhost(g, nbr) || Oblique.cellsAdjacent(g, c, nbr)
                  end, 1:Oblique.nCellFaces(g, c)), 1:n)

        # A cell is not adjacent to itself, and adjacency implies the stencil
        # named it (the stencil is a superset, never a subset).
        @test all(c -> !Oblique.cellsAdjacent(g, c, c), 1:n)
      end
    end

    # The over-inclusion the filter removes, stated directly: on a refined mesh
    # the widest stencil names cells the asking cell does not touch at all.
    g = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2, maxLevel = 5,
                       refine = (x,l) -> x[1] < 0.3 && x[2] < 0.3)
    n = g.nInteriorCells
    @test any(c -> any(nb -> nb <= n && !Oblique.cellsAdjacent(g, c, nb),
                       Oblique.stencil(g, c, Oblique.WideNeighbours())), 1:n)
    # ...and on a uniform one it names exactly the cells it touches.
    gu = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3)
    @test all(c -> all(nb -> Oblique.cellsAdjacent(gu, c, nb),
                       Oblique.stencil(gu, c, Oblique.WideNeighbours())), 1:gu.nInteriorCells)
  end

  # The acceptance test for the tree. Same physics, same schemes, on the two
  # grids; the face ordering differs so the sums differ in the last digits, which
  # is why this is a tolerance rather than a bit comparison.
  @testset "solver matches CartesianGrid to round-off" begin
    x0, x1 = [0.0, 0.0], [1.0, 0.6]
    tEnd   = 6.0e-4

    function initU!(g, physics, U)
      L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
      for c = 1:g.nCells
        p   = Oblique.cellCentroid(g, c)
        rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*p[2])
        P   = 1.0e5*(1.0 + 0.30*sin(3.0*p[1] + 2.0*p[2]))
        u, v = 90.0*sin(2.0*p[2]), -60.0*cos(3.0*p[1])
        U[c, L.irho]     = rho
        U[c, L.irhou[1]] = rho*u
        U[c, L.irhou[2]] = rho*v
        U[c, L.irhoEt]   = rho*(Cv*P/(rho*R) + 0.5*(u^2 + v^2))
      end
    end

    function runOn(g, problem, scheme)
      for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
      integ = testRun(problem, scheme, g)
      initU!(g, problem.physics, integ.U)
      t = Oblique.solve!(integ, tEnd)
      return integ, t
    end

    weighted(g, data, k) =
      sum(data.U[c,k] * Oblique.cellVolume(g,c) for c = 1:g.nCells if Oblique.isOwned(g,c))

    for (name, scheme, reconstruction, gradient, flux) in (
          ("EulerExplicit + Roe",                  Oblique.EulerExplicit(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux()),
          ("MUSCLHancock + Venkatakrishnan + Roe", Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux()),
          ("MUSCLHancock + BarthJespersen + AUSM", Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.AUSMFlux()),
          ("EulerExplicit + Lax",                  Oblique.EulerExplicit(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.LaxFlux()))
      @testset "$name" begin
        problem = eulerProblem(2; flux = flux, reconstruction = reconstruction, gradient = gradient)
        L = Oblique.layout(problem.physics)

        gc = Oblique.CartesianGrid([8, 8], x0, x1);  dc, tc = runOn(gc, problem, scheme)
        go = Oblique.OctreeGrid(x0, x1; level = 3);  dof, to = runOn(go, problem, scheme)

        @test all(isfinite, dof.U)
        @test to ≈ tc rtol = 1e-14          # dt is a min over the same dx set

        key(p) = (round(p[1], digits = 12), round(p[2], digits = 12))
        ref = Dict{Any,Vector{Float64}}()
        for c = 1:gc.nCells
          Oblique.isOwned(gc, c) && (ref[key(Oblique.cellCentroid(gc, c))] = dc.U[c,:])
        end

        worst, scale = 0.0, 0.0
        for c = 1:go.nCells
          Oblique.isOwned(go, c) || continue
          r = ref[key(Oblique.cellCentroid(go, c))]
          worst = max(worst, maximum(abs, dof.U[c,:] .- r))
          scale = max(scale, maximum(abs, r))
        end
        @test worst / scale < 1.0e-13       # round-off, not a scheme difference

        # and the conserved totals agree, which the pointwise test does not imply
        for k in (L.irho, L.irhoEt)
          @test weighted(go, dof, k) ≈ weighted(gc, dc, k) rtol = 1e-12
        end
      end
    end
  end

  # Conservation across a coarse-fine interface, with no refluxing pass. The
  # coarse cell receives exactly the sum of what the fine cells give up because
  # it is literally the same set of face fluxes with opposite signs.
  @testset "conservation across split faces" begin
    for (nm, g) in (("2D", Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3, maxLevel = 4,
                            refine = (x,l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.09)),
                    # two coarse-fine interfaces in series, built by the balance
                    # enforcement rather than by the criterion
                    ("collar", Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2, maxLevel = 4,
                            refine = (x,l) -> (x[1]-0.3)^2 + (x[2]-0.7)^2 < 0.02)),
                    ("3D", Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 2, maxLevel = 3,
                            refine = (x,l) -> x[1] < 0.5)))
      @testset "$nm" begin
        D  = g.dim
        for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end     # closed box
        integ = testRun(eulerProblem(D; reconstruction = Oblique.Venkatakrishnan(0.3)),
                        Oblique.MUSCLHancock(), g)
        L, Cv, R = Oblique.layout(integ.physics), TEST_GAS.Cv, TEST_GAS.R
        # Every component, including the third in 3D: the state is undef memory,
        # so a component left unwritten is a NaN, not a zero.
        for c = 1:g.nCells
          p   = Oblique.cellCentroid(g, c)
          rho = 1.0 + 0.3*sin(6p[1]) + 0.2*cos(4p[2])
          P   = 1.0e5*(1.0 + 0.3*sin(3p[1] + 2p[2]))
          vel = ntuple(d -> 60.0*sin(2.0*d*p[d] + d), D)
          integ.U[c, L.irho] = rho
          for d = 1:D; integ.U[c, L.irhou[d]] = rho*vel[d]; end
          integ.U[c, L.irhoEt] = rho*(Cv*P/(rho*R) + 0.5*sum(v^2 for v in vel))
        end
        tot(k) = sum(integ.U[c,k]*Oblique.cellVolume(g,c) for c = 1:g.nCells if Oblique.isOwned(g,c))
        m0, e0 = tot(L.irho), tot(L.irhoEt)
        Oblique.solve!(integ, 3.0e-4)
        @test all(isfinite, integ.U)
        @test abs(tot(L.irho)   - m0) / abs(m0) < 1.0e-14
        @test abs(tot(L.irhoEt) - e0) / abs(e0) < 1.0e-14
      end
    end
  end

  # Freestream preservation: the sharpest single check that the interface areas,
  # normals and orientations are right. A uniform state on a deliberately
  # non-uniform mesh stays uniform EXACTLY, not to a tolerance.
  @testset "freestream preservation" begin
    cases = (("uniform",     () -> Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3)),
             ("refined disc",() -> Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3, maxLevel = 4,
                                     refine = (x,l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.09)),
             ("two levels",  () -> Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 2, maxLevel = 4,
                                     refine = (x,l) -> l < 3 ? x[1] < 0.5 : x[1] < 0.25)),
             # The mesh 2:1 balance built rather than the one the criterion
             # described: the same gate, on a mesh nobody
             # hand-graded. Two coarse-fine interfaces in series, one of which
             # exists only because the enforcement put it there.
             ("balanced collar", () -> Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2, maxLevel = 4,
                                     refine = (x,l) -> (x[1]-0.3)^2 + (x[2]-0.7)^2 < 0.02)),
             ("3D refined",  () -> Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 2, maxLevel = 3,
                                     refine = (x,l) -> x[1] < 0.5)),
             ("3D collar",   () -> Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 1, maxLevel = 3,
                                     refine = (x,l) -> x[1] < 0.3)))

    for (nm, mk) in cases, (sn, scheme, lim, st) in
          (("EulerExplicit",     Oblique.EulerExplicit(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours())),
           ("MUSCLHancock",      Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours())),
           ("MUSCLHancock + BJ", Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours())))
      @testset "$nm, $sn" begin
        g = mk()
        D = g.dim
        for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
        integ = testRun(eulerProblem(D; reconstruction = lim, gradient = st), scheme, g)
        L, Cv, R = Oblique.layout(integ.physics), TEST_GAS.Cv, TEST_GAS.R
        rho, P = 1.2, 1.0e5
        vel = D == 2 ? (100.0, 40.0) : (100.0, 40.0, -25.0)
        for c = 1:g.nCells
          integ.U[c, L.irho] = rho
          for d = 1:D; integ.U[c, L.irhou[d]] = rho*vel[d]; end
          integ.U[c, L.irhoEt] = rho*(Cv*P/(rho*R) + 0.5*sum(v^2 for v in vel))
        end
        U0 = copy(integ.U)
        Oblique.solve!(integ, 3.0e-4)
        drift = maximum(abs(integ.U[c,k] - U0[c,k])
                        for c = 1:g.nCells if Oblique.isOwned(g,c) for k in axes(U0, 2))
        @test drift == 0.0
      end
    end
  end

  # The 1D TVD limiters' default ratio needs a left/right neighbour pair along
  # an axis, which a cell facing two refined neighbours does not have. Same
  # situation as UnstructGrid, and refused the same way, when the run is built,
  # the message naming the ratio a tree can take.
  @testset "1D limiters are refused" begin
    g  = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    for lim in (Oblique.Minmod(), Oblique.Superbee(), Oblique.VanAlbada())
      msg = refusalOf(() -> testRun(eulerProblem(2; reconstruction = lim,
                                                 gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())),
                                    Oblique.MUSCLHancock(), g))
      @test occursin(string(nameof(typeof(lim)), "()"), msg)
      @test occursin("ratio = UpwindGradient()", msg)
    end
  end

  # Geometry is computed, not stored, so every accessor has to stay off the heap
  # -- the same regression guard the other grid types carry.
  @testset "no per-cell allocation" begin
    allocOf(f) = (f(); @allocated f())
    for g in (Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 3, maxLevel = 4,
                             refine = (x,l) -> x[1] < 0.5),
              Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 2))
      nc, nf = g.nCells, g.nFaces
      @test allocOf(() -> (s=0.0; for c=1:nc; s += Oblique.cellCentroid(g,c)[1]; end; s)) == 0
      @test allocOf(() -> (s=0.0; for c=1:nc; s += Oblique.cellVolume(g,c);      end; s)) == 0
      @test allocOf(() -> (s=0.0; for c=1:nc; s += Oblique.cellSize(g,c)[1];     end; s)) == 0
      @test allocOf(() -> (s=0.0; for f=1:nf; s += Oblique.faceArea(g,f);        end; s)) == 0
      @test allocOf(() -> (s=0.0; for f=1:nf; s += Oblique.faceCentroid(g,f)[1]; end; s)) == 0
      @test allocOf(() -> (s=0.0; for f=1:nf; s += Oblique.faceNormal(g,f)[1];   end; s)) == 0
      @test allocOf(() -> (s=0.0; for f=1:nf; s += Oblique.faceDistance(g,f);    end; s)) == 0
      @test allocOf(() -> (s=0.0; for c=1:nc, i=1:Oblique.nCellVerts(g,c);
                                   s += Oblique.cellVertex(g,c,i)[1]; end; s)) == 0
      @test allocOf(() -> (s=0.0; for c=1:nc, i=1:Oblique.nCellFaces(g,c)
                                   _, a, d = Oblique.cellFaceGeom(g,c,i); s += a+d; end; s)) == 0
    end
  end

  @testset "output" begin
    g = Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 2, maxLevel = 3,
                       refine = (x,l) -> x[1] < 0.5)
    rho = Float64[Float64(c) for c = 1:g.nCells]
    mktempdir() do dir
      Oblique.outputVTK(g, 0.0, dir, [(var = rho, name = "rho")])
      @test readdir(dir) == ["out0.0.vtu"]
      # the arrays are binary, so the counts come from the XML header
      # and the values through the reader
      s = vtkHeaderText(joinpath(dir, "out0.0.vtu"))
      d = readVTKNamed(joinpath(dir, "out0.0.vtu"))

      nOwned = g.nInteriorCells
      @test occursin("NumberOfCells=\"$nOwned\"", s)
      @test occursin("NumberOfPoints=\"$(nOwned * 4)\"", s)   # points are per cell
      @test length(findall("<CellData>", s)) == 1             # one block per piece
      @test haskey(d, "level")                                # always written
      @test haskey(d, "rho")
      # VTK_PIXEL, whose corner order is the bit order cellVertex uses
      @test all(==(0x08), d["types"].vals)

      g3 = Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 1)
      Oblique.outputVTK(g3, 1.0, dir)
      s3 = vtkHeaderText(joinpath(dir, "out1.0.vtu"))
      @test all(==(0x0b), readVTKNamed(joinpath(dir, "out1.0.vtu"))["types"].vals)
      @test occursin("NumberOfPoints=\"$(8 * 8)\"", s3)
    end
  end

  # Level diagnostics. What an adaptive mesh costs is
  # not visible in the mesh: dt comes from the finest cell anywhere,
  # so the saving is in cells only, and the level histogram alone overstates how
  # refined a mesh is -- one coarse cell is 2^D fine ones per level of the jump.
  @testset "level diagnostics" begin
    g = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2, maxLevel = 3,
                       refine = (x,l) -> x[1] < 0.5)
    h = Oblique.levelHistogram(g)
    @test length(h) == g.maxLevel + 1
    @test sum(h) == g.nInteriorCells
    @test h[3] == 8 && h[4] == 32        # half the box at level 2, half at 3

    st = Oblique.levelStats(g)
    @test st.counts == h
    @test (st.minLevel, st.maxLevel) == (2, 3)
    @test st.nCells == g.nInteriorCells
    # Half the domain at each level, though 80% of the CELLS are at level 3 --
    # which is the whole reason the volume fraction is reported beside the count.
    @test sum(st.volumeFraction) ≈ 1.0
    @test st.volumeFraction[3] ≈ 0.5 && st.volumeFraction[4] ≈ 0.5
    @test st.nUniform == 64                      # 8 x 8 at level 3
    @test st.cellSaving ≈ 64 / 40
    # 40 cells advanced at level 3's dt, against 8/2 + 32 they would need if
    # each level ran at its own limit.
    @test st.subcyclingFactor ≈ 40 / (8*0.5 + 32)
    # The interface down the middle: four coarse cells, each meeting two fine
    # ones, and a split face is counted once -- on the fine side that owns it.
    @test st.nCoarseFine == 8

    # A uniform mesh is the degenerate case of every one of those.
    u  = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3)
    su = Oblique.levelStats(u)
    @test su.minLevel == su.maxLevel == 3
    @test su.nCoarseFine == 0
    @test su.cellSaving == 1.0
    @test su.subcyclingFactor == 1.0

    # 3D, where the volume fraction and the cell count part company hardest.
    g3 = Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 1, maxLevel = 3,
                        refine = (x,l) -> x[1] < 0.3)
    s3 = Oblique.levelStats(g3)
    @test s3.maxLevel == 3
    @test sum(s3.volumeFraction) ≈ 1.0
    @test s3.nUniform == 512
    @test s3.nCoarseFine > 0

    # The report prints what the stats hold, and returns them.
    io = IOBuffer()
    rs = Oblique.levelReport(g, io = io, name = "test mesh")
    s  = String(take!(io))
    @test rs.nCells == st.nCells
    @test occursin("test mesh: 40 cells, levels 2:3", s)
    @test occursin("level  3", s)
    @test occursin("uniform at level 3 would be 64 cells", s)
    @test count(==('\n'), s) == 5                # header, two levels, two totals
  end
end

# ---------------------------------------------------------------------------
# regrid!: refinement that follows the solution.
#
# Split in three: the criterion, the
# flags and the leaf set are one question, the REMAP is another, and the grid
# invariants after a regrid are a third. Keeping them apart is what makes "the
# remap is wrong" and "the adaptivity is wrong" distinguishable failures, which
# they are otherwise very hard to tell apart.
# ---------------------------------------------------------------------------
@asfunction @testset "Octree regrid" begin

  # A closed box of Euler equations on a tree, with a smooth initial state.
  # Returns the grid, the run and its variable layout.
  function regridCase(; level = 3, maxLevel = 5, D = 2, uniformState = false,
                        scheme = Oblique.MUSCLHancock(), refine = nothing)
    x0 = fill(0.0, D)
    x1 = D == 2 ? [1.0, 1.0] : [1.0, 1.0, 1.0]
    g  = Oblique.OctreeGrid(x0, x1; level = level, maxLevel = maxLevel, refine = refine)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    integ = testRun(eulerProblem(D; reconstruction = Oblique.Venkatakrishnan(0.3)), scheme, g)
    L, Cv, R = Oblique.layout(integ.physics), TEST_GAS.Cv, TEST_GAS.R
    for c = 1:g.nCells
      p   = Oblique.cellCentroid(g, c)
      rho = uniformState ? 1.2 : 1.0 + 0.3*sin(6p[1]) + 0.2*cos(4p[2])
      P   = uniformState ? 1.0e5 : 1.0e5*(1.0 + 0.3*sin(3p[1] + 2p[2]))
      vel = ntuple(d -> uniformState ? 50.0*d : 60.0*sin(2.0*d*p[d] + d), D)
      integ.U[c, L.irho] = rho
      for d = 1:D; integ.U[c, L.irhou[d]] = rho*vel[d]; end
      integ.U[c, L.irhoEt] = rho*(Cv*P/(rho*R) + 0.5*sum(v^2 for v in vel))
    end
    Oblique.sync!(integ)
    return g, integ, L
  end

  # The conserved total, weighted by volume, which is the only meaningful total
  # on a mesh with more than one cell size.
  weighted(g, integ, k) =
    sum(integ.U[c,k]*Oblique.cellVolume(g,c) for c = 1:g.nCells if Oblique.isOwned(g,c))

  # The grid's own leaf set, in the form the builder takes. Used to drive a
  # regrid that changes nothing.
  ownLeaves(g::Oblique.OctreeGrid{D}) where {D} =
    Tuple{Int64,NTuple{D,Int64}}[(g.cellLevel[c], ntuple(d -> g.cellIJK[c,d], D))
                                 for c = 1:g.nInteriorCells]

  # An Adaptation that refines wherever 'f' says so, with no buffer and no
  # hysteresis, so a test gets exactly the mesh it asked for. The prolongation
  # is named by every caller that depends on it: the default is the
  # limited-linear one and several tests below are about the difference.
  forcing(f; maxLevel, minLevel = 0, prolongation = Oblique.LimitedLinear()) =
    Oblique.Adaptation(criterion = Oblique.FunctionCriterion(f), maxLevel = maxLevel,
                   minLevel = minLevel, refineAbove = 0.5, coarsenBelow = 0.5,
                   bufferLayers = 0, interval = 1, prolongation = prolongation)

  @testset "criteria" begin
    g, integ, _ = regridCase()
    data = integ.data
    ind = zeros(g.nInteriorCells)

    # A user function is asked about the cell's own centroid and level, exactly
    # as the static build's 'refine' is -- so the same predicate drives both.
    Oblique.refinementIndicator!(Oblique.FunctionCriterion((x,l) -> x[1] + 10*l),
                             ind, data, g, integ)
    @test all(c -> ind[c] == Oblique.cellCentroid(g,c)[1] + 10*g.cellLevel[c],
              1:g.nInteriorCells)
    # a Bool criterion works, because false and true straddle any threshold pair
    Oblique.refinementIndicator!(Oblique.FunctionCriterion((x,l) -> x[1] < 0.5), ind, data, g, integ)
    @test all(v -> v == 0.0 || v == 1.0, ind)

    # The jump criterion is normalised by the largest jump anywhere, so its
    # indicator is 1 at the sharpest feature and dimensionless everywhere.
    step = [Oblique.cellCentroid(g,c)[1] < 0.5 ? 0.0 : 1.0 for c = 1:g.nCells]
    Oblique.refinementIndicator!(Oblique.JumpCriterion(s -> step), ind, data, g, integ)
    @test maximum(ind) == 1.0
    @test minimum(ind) == 0.0
    # ...and it is 1 exactly at the cells touching the discontinuity
    for c = 1:g.nInteriorCells
      x = Oblique.cellCentroid(g,c)[1]
      h = Oblique.cellSize(g,c)[1]
      @test (ind[c] == 1.0) == (abs(x - 0.5) < h)
    end
    # a uniform field has nothing to resolve, and that is a statement about the
    # flow rather than a division by zero
    Oblique.refinementIndicator!(Oblique.JumpCriterion(s -> fill(3.0, g.nCells)),
                             ind, data, g, integ)
    @test all(iszero, ind)

    # Löhner measures SMOOTHNESS: a linear field has no second difference at
    # all, whatever its slope, so the indicator vanishes away from the boundary
    # (where a cell sees fewer neighbours and the sum is one-sided).
    lin = [3.0 + 2.0*Oblique.cellCentroid(g,c)[1] - Oblique.cellCentroid(g,c)[2] for c = 1:g.nCells]
    Oblique.refinementIndicator!(Oblique.LohnerCriterion(s -> lin), ind, data, g, integ)
    interiorOnly = [c for c = 1:g.nInteriorCells if !Oblique.cellHasBoundary(g, c)]
    @test !isempty(interiorOnly)
    @test maximum(ind[interiorOnly]) < 1e-14
    # and it is near 1 at a discontinuity, where the second difference is the
    # same size as the first
    Oblique.refinementIndicator!(Oblique.LohnerCriterion(s -> step, epsilon = 0.0),
                             ind, data, g, integ)
    @test maximum(ind) ≈ 1.0
    # epsilon filters noise: a ripple of relative amplitude below it must not
    # read as a discontinuity, though it has second and first differences of the
    # same size and scores 1 without one
    ripple = [1.0 + 1.0e-4*(-1.0)^c for c = 1:g.nCells]
    Oblique.refinementIndicator!(Oblique.LohnerCriterion(s -> ripple, epsilon = 0.0),
                             ind, data, g, integ)
    @test maximum(ind) > 0.9
    Oblique.refinementIndicator!(Oblique.LohnerCriterion(s -> ripple, epsilon = 0.01),
                             ind, data, g, integ)
    @test maximum(ind) < 0.05

    # A criterion that implements nothing names itself rather than failing as a
    # MethodError somewhere inside the regrid.
    @test_throws ErrorException Oblique.refinementIndicator!(MadeUpCriterion(), ind, data, g, integ)
  end

  @testset "flags, buffer and the leaf set" begin
    g, integ, _ = regridCase(level = 3, maxLevel = 5)
    data = integ.data
    n = g.nInteriorCells

    # The hysteresis band: a cell between the two thresholds keeps its level.
    # With one threshold it would refine, be better resolved, coarsen, and
    # refine again -- and be remapped on every regrid for nothing.
    ind = [0.9, 0.5, 0.1, fill(0.5, n-3)...]
    ad  = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> 0.0),
                         maxLevel = 5, refineAbove = 0.8, coarsenBelow = 0.2,
                         bufferLayers = 0)
    fl = Oblique._regridFlags(ind, g, ad, data.ws)
    @test fl[1] === Oblique.REFINE
    @test fl[2] === Oblique.KEEP
    @test fl[3] === Oblique.COARSEN

    # The buffer grows the refined set by whole layers of ADJACENT cells, and
    # overwrites COARSEN: a cell beside a shock must not be coarsened however
    # smooth the solution looks from where it stands. Adjacent and not "in the
    # stencil": on a uniform mesh the two are the same set, and where they are
    # not it is the stencil that is larger ('cellsAdjacent').
    ind0 = zeros(n); ind0[1] = 1.0
    for layers in (0, 1, 2)
      ad = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> 0.0),
                          maxLevel = 5, refineAbove = 0.8, coarsenBelow = 0.2,
                          bufferLayers = layers)
      fl = Oblique._regridFlags(ind0, g, ad, data.ws)
      want = Set([1])
      for _ = 1:layers
        for c in collect(want), nb in Oblique.stencil(g, c, Oblique.WideNeighbours())
          Oblique.cellsAdjacent(g, c, nb) && push!(want, nb)
        end
      end
      @test Set(findall(f -> f === Oblique.REFINE, fl)) == want
      @test all(c -> fl[c] === Oblique.COARSEN, setdiff(1:n, want))
    end

    # The flags become one TARGET LEVEL per cell, which is the representation
    # the 2:1 balance and the decomposed decision are both written in, and
    # the leaf set follows from it. One cell refined is 2^D - 1 more cells; a
    # complete sibling group coarsened is 2^D - 1 fewer.
    ad = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> 0.0), maxLevel = 5)
    leafSet(fl, a = ad) = begin
      t, gf, nR, nC = Oblique._targetLevels(g, fl, a)
      lv, ow = Oblique._leavesFromTargets(g, t)
      @test all(ow)                       # serial: every leaf is this rank's
      (lv, nR, nC)
    end

    fl = fill(Oblique.KEEP, n); fl[5] = Oblique.REFINE
    leaves, nRef, nCoa = leafSet(fl)
    @test (nRef, nCoa) == (1, 0)
    @test length(leaves) == n + 3

    fl = fill(Oblique.KEEP, n); fl[1:4] .= Oblique.COARSEN     # cells 1:4 are one node
    leaves, nRef, nCoa = leafSet(fl)
    @test (nRef, nCoa) == (0, 1)
    @test length(leaves) == n - 3

    # Half a node cannot be coarsened: every sibling has to agree.
    fl = fill(Oblique.KEEP, n); fl[1:3] .= Oblique.COARSEN
    @test leafSet(fl)[3] == 0
    fl = fill(Oblique.KEEP, n); fl[2:5] .= Oblique.COARSEN     # four cells, not one node
    @test leafSet(fl)[3] == 0

    # ...nor may it cross the level limits.
    ad0 = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> 0.0),
                         maxLevel = 3, minLevel = 3)
    @test leafSet(fill(Oblique.REFINE, n), ad0)[2] == 0
    @test leafSet(fill(Oblique.COARSEN, n), ad0)[3] == 0

    # The result is still Morton ordered with no sort, which is what the builder
    # asserts: a parent's children take the parent's slot, and a coarsened
    # group's parent takes the slot of its first child, whose sort key it shares.
    fl = fill(Oblique.KEEP, n); fl[1:4] .= Oblique.COARSEN; fl[9] = Oblique.REFINE
    leaves, _, _ = leafSet(fl)
    @test issorted([Oblique.octreeSortKey(Oblique.mortonEncode(Oblique.SmallVec(ijk), Int(l)),
                                      l, g.maxLevel, Val(2)) for (l, ijk) in leaves])

    # The two 2:1 balance enforcements are the same rule written twice, once
    # over a bare leaf list (the static build) and once over the target levels
    # (the regrid, so that it can be relaxed a sweep at a time with an exchange
    # between sweeps). They have to agree on every input, so check that they do
    # rather than trusting the derivation.
    for trial = 1:40
      fl = [rand() < 0.25 ? Oblique.REFINE : rand() < 0.5 ? Oblique.COARSEN : Oblique.KEEP
            for _ = 1:n]
      t, gf, _, _ = Oblique._targetLevels(g, fl, ad)
      lv0, _      = Oblique._leavesFromTargets(g, t)
      Oblique._balanceTargets!(t, gf, g, data.ws)
      lvT, _      = Oblique._leavesFromTargets(g, t)
      @test lvT == Oblique._balanceLeaves(lv0, Int(g.maxLevel), Val(2))[1]
    end

    @test Oblique._sameLeaves(g, ownLeaves(g))
    @test !Oblique._sameLeaves(g, leaves)
  end

  @testset "Adaptation is validated" begin
    g, integ, _ = regridCase(level = 2, maxLevel = 3)
    crit = Oblique.FunctionCriterion((x,l) -> 1.0)
    bad(; kw...) = Oblique.regrid!(integ, Oblique.Adaptation(; criterion = crit, kw...))
    @test_throws ErrorException bad(maxLevel = 4)                  # above the grid's
    @test_throws ErrorException bad(maxLevel = 2, minLevel = 3)
    @test_throws ErrorException bad(maxLevel = 3, refineAbove = 0.1, coarsenBelow = 0.9)
    @test_throws ErrorException bad(maxLevel = 3, bufferLayers = -1)
    @test_throws ErrorException bad(maxLevel = 3, interval = 0)

    # A partition that claims two ranks over a serial communicator is
    # inconsistent, and the regrid raises rather than running on it; the
    # decomposed regrid is "Octree regrid, decomposed" in octreeParallel.jl.
    g.partition = Oblique.Partition(Oblique.SerialComm(), 0, 2, Oblique.HaloNeighbour[], 1,
                                g.partition.globalCell)
    @test_throws ErrorException bad(maxLevel = 3)
  end

  # The remap, on its own, with the PIECEWISE-CONSTANT prolongation -- the one
  # that is exact in both directions, so every claim here can be an equality
  # rather than a tolerance. The limited-linear prolongation is a
  # different trade and has its own testset below.
  #
  # Conservation is non-negotiable and trivially checkable, so it is checked
  # directly rather than inferred from a run.
  @testset "conservative remap" begin
    const_ = Oblique.PiecewiseConstant()
    for D in (2, 3)
      @testset "$(D)D" begin
        g, integ, L = regridCase(D = D, level = D == 2 ? 3 : 2, maxLevel = 5)
        m0, e0, p0 = weighted(g, integ, L.irho), weighted(g, integ, L.irhoEt),
                     weighted(g, integ, L.irhou[1])
        n0 = g.nInteriorCells

        # refine everywhere: piecewise-constant prolongation
        st = Oblique.regrid!(integ, forcing((x,l) -> 1.0, maxLevel = D == 2 ? 4 : 3,
                                        prolongation = const_))
        @test st.changed && st.nCoarsened == 0
        @test g.nInteriorCells == n0 * (1 << D)
        @test Oblique.checkOctreeInvariants(g) >= 0
        # round-off in the sum over a few thousand cells, and nothing else: the
        # remap itself adds no error term
        @test abs(weighted(g, integ, L.irho)   - m0)/abs(m0) < 1e-14
        @test abs(weighted(g, integ, L.irhoEt) - e0)/abs(e0) < 1e-14
        @test abs(weighted(g, integ, L.irhou[1]) - p0)/abs(p0) < 1e-14

        # ...and back. Refine-then-coarsen is the EXACT identity for a
        # piecewise-constant prolongation: every child carries its parent's
        # value, and the restriction averages a set of equal values as a
        # correction to the first of them, so every term is exactly zero.
        Ufine = copy(integ.U)
        st = Oblique.regrid!(integ, forcing((x,l) -> 0.0, maxLevel = 5,
                                        prolongation = const_))
        @test st.changed && st.nRefined == 0
        @test g.nInteriorCells == n0
        @test weighted(g, integ, L.irho)   == m0
        @test weighted(g, integ, L.irhoEt) == e0

        # the fine values were the parent's, so coming back is bit for bit
        _, iRef, _ = regridCase(D = D, level = D == 2 ? 3 : 2, maxLevel = 5)
        @test integ.U[1:g.nInteriorCells, :] == iRef.U[1:g.nInteriorCells, :]
        @test maximum(abs, Ufine) > 0        # and the intermediate was real
      end
    end
  end

  # Limited-linear prolongation. Restriction has no
  # choice to make -- the volume-weighted mean is the only conservative answer --
  # so everything here is about the other direction: what a cell the regrid has
  # just CREATED inherits from the cell it came from.
  #
  # Four properties, and they are the whole specification: it is second order
  # (a linear field comes through exactly), it is bounded (a discontinuity
  # produces no new extremum), it is conservative (to round-off, where the
  # constant prolongation is exact), and it costs none of the exactness the
  # earlier steps were built on (freestream, and a regrid that changes nothing).
  @testset "limited-linear prolongation" begin
    linear = Oblique.LimitedLinear()
    const_ = Oblique.PiecewiseConstant()

    @test Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> 0.0),
                         maxLevel = 3).prolongation isa Oblique.LimitedLinear

    # A LINEAR field is reproduced exactly, which is the entire accuracy claim:
    # the least-squares gradient is exact for one, the limiter cannot clip it
    # (no child centroid leaves the neighbourhood range), and the child is
    # evaluated at its own centre.
    #
    # Except against a physical boundary, where the slope is deliberately zero:
    # that cell's stencil reaches into ghosts holding a boundary condition
    # rather than a sample of the solution, and buildSlopes! drops those for the
    # same reason. Those children get the parent's value, exactly.
    @testset "a linear field, $(D)D" for D in (2, 3)
      g, integ, L = regridCase(D = D, level = D == 2 ? 3 : 2, maxLevel = 5)
      f(p) = 2.0 + 0.1*p[1] - 0.05*p[2]
      for c = 1:g.nCells
        integ.U[c, L.irho] = f(Oblique.cellCentroid(g, c))
      end
      # remember which old cell each new one will come from, and its value
      oldCent  = [Oblique.cellCentroid(g, c)       for c = 1:g.nInteriorCells]
      oldBnd   = [Oblique.cellHasBoundary(g, c)    for c = 1:g.nInteriorCells]
      oldRho   = [integ.U[c, L.irho]           for c = 1:g.nInteriorCells]

      Oblique.regrid!(integ, forcing((x,l) -> 1.0, maxLevel = D == 2 ? 4 : 3,
                                 prolongation = linear))

      nIn, nBnd = 0, 0
      for c = 1:g.nInteriorCells
        p   = Oblique.cellCentroid(g, c)
        old = argmin([sum((oldCent[o][d] - p[d])^2 for d = 1:D)
                      for o = 1:length(oldCent)])
        if oldBnd[old]
          @test integ.U[c, L.irho] == oldRho[old]      # constant, bit for bit
          nBnd += 1
        else
          @test isapprox(integ.U[c, L.irho], f(p); atol = 1e-12)
          nIn += 1
        end
      end
      @test nIn > 0 && nBnd > 0                        # both cases occurred
    end

    # ...and on a field that is smooth but not linear it is second order, which
    # is a statement about how the error FALLS and not about how big it is. So
    # it is measured that way: the same refinement on two base meshes, the error
    # against the analytic field, and the rate between them.
    #
    # The error is taken over the cells whose parent was NOT against a boundary,
    # since the others were prolonged constant by the rule above and would
    # otherwise dominate the average on a coarse mesh -- 28 of 64 cells of an
    # 8 x 8 mesh touch the boundary, which says more about the mesh than about
    # the prolongation.
    @testset "second order beats first" begin
      f(p) = 2.0 + sin(3p[1]) * cos(2p[2])

      errOf(pro, level) = begin
        g, integ, L = regridCase(level = level, maxLevel = level + 2)
        for c = 1:g.nCells
          integ.U[c, L.irho] = f(Oblique.cellCentroid(g, c))
        end
        oldCent = [Oblique.cellCentroid(g, c)    for c = 1:g.nInteriorCells]
        oldBnd  = [Oblique.cellHasBoundary(g, c) for c = 1:g.nInteriorCells]

        Oblique.regrid!(integ, forcing((x,l) -> 1.0, maxLevel = level + 1,
                                   prolongation = pro))

        err, n = 0.0, 0
        for c = 1:g.nInteriorCells
          p = Oblique.cellCentroid(g, c)
          o = argmin([sum((oldCent[k][d] - p[d])^2 for d = 1:2)
                      for k = 1:length(oldCent)])
          oldBnd[o] && continue
          err += abs(integ.U[c, L.irho] - f(p))
          n   += 1
        end
        err / n
      end

      eL3, eL4 = errOf(linear, 3), errOf(linear, 4)
      eC3, eC4 = errOf(const_, 3), errOf(const_, 4)

      # An order of magnitude better on the same mesh: 4.3e-3 against 4.7e-2.
      @test eL3 < 0.2 * eC3
      @test eC3 > 0.0
      # ...and the reason it is, stated as the rate. Halving the cell size
      # halves the constant prolongation's error and quarters this one.
      @test 0.8 < log2(eC3/eC4) < 1.2
      @test 1.8 < log2(eL3/eL4) < 2.2
    end

    # Bounded. Refining across a discontinuity must not put a value into the new
    # cells that was not already in the neighbourhood it came from -- an
    # unlimited linear prolongation does, at exactly the moment the mesh refines
    # to capture a shock, and a negative density is one way that shows up.
    @testset "no new extremum at a discontinuity" begin
      g, integ, L = regridCase(level = 3, maxLevel = 5)
      for c = 1:g.nCells
        integ.U[c, L.irho] = Oblique.cellCentroid(g, c)[1] < 0.5 ? 1.0 : 5.0
      end
      lo = minimum(integ.U[c, L.irho] for c = 1:g.nInteriorCells)
      hi = maximum(integ.U[c, L.irho] for c = 1:g.nInteriorCells)
      Oblique.regrid!(integ, forcing((x,l) -> 1.0, maxLevel = 4, prolongation = linear))
      @test minimum(integ.U[c, L.irho] for c = 1:g.nInteriorCells) >= lo
      @test maximum(integ.U[c, L.irho] for c = 1:g.nInteriorCells) <= hi
    end

    # Conservative, to round-off. The constant prolongation is exact instead,
    # and the difference is not a defect in either: the corrections cancel in
    # pairs mathematically, but fl(U+d) + fl(U-d) is not fl(2U).
    @testset "conservation, $(D)D" for D in (2, 3)
      g, integ, L = regridCase(D = D, level = D == 2 ? 3 : 2, maxLevel = 5)
      m0, e0 = weighted(g, integ, L.irho), weighted(g, integ, L.irhoEt)
      n0     = g.nInteriorCells

      Oblique.regrid!(integ, forcing((x,l) -> 1.0, maxLevel = D == 2 ? 4 : 3,
                                 prolongation = linear))
      @test g.nInteriorCells == n0 * (1 << D)
      @test abs(weighted(g, integ, L.irho)   - m0)/abs(m0) < 1e-14
      @test abs(weighted(g, integ, L.irhoEt) - e0)/abs(e0) < 1e-14

      # refine-then-coarsen is no longer the exact identity it is for the
      # constant prolongation -- the children carry a slope and the restriction
      # averages it away -- but it is the identity to round-off, and the total
      # still is.
      _, iRef, _ = regridCase(D = D, level = D == 2 ? 3 : 2, maxLevel = 5)
      Oblique.regrid!(integ, forcing((x,l) -> 0.0, maxLevel = 5, prolongation = linear))
      @test g.nInteriorCells == n0
      @test abs(weighted(g, integ, L.irho) - m0)/abs(m0) < 1e-14
      @test maximum(abs, integ.U[1:n0,:] - iRef.U[1:n0,:]) < 1e-9 * maximum(abs, iRef.U)
    end

    # A regrid that changes nothing is still bit-identical: a new cell at the
    # SAME level as the old one covering it is copied and never reconstructed,
    # so the prolongation cannot reach it however it is written.
    @testset "an unchanged cell is still copied" begin
      g, integ, _ = regridCase(level = 3, maxLevel = 4,
                               refine = (x,l) -> x[1] < 0.5)
      U0 = copy(integ.U)
      Oblique._regridToLeaves!(integ.data, g, integ, ownLeaves(g), prolongation = linear)
      @test integ.U == U0
    end
  end

  # A regrid onto the grid's OWN leaf set. The rebuild is not skipped here --
  # _regridToLeaves! is called directly -- so this is the test that separates a
  # broken remap from a broken criterion: everything downstream of the leaf set
  # runs, and the answer has to come back untouched.
  @testset "a regrid that changes nothing changes nothing" begin
    g, integ, _ = regridCase(level = 3, maxLevel = 4,
                             refine = (x,l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.09)
    U0, V0  = copy(integ.U), copy(integ.V)
    nc, nf  = g.nCells, g.nFaces
    L0, R0  = copy(g.LCell), copy(g.RCell)
    ids0    = [Oblique.domainCellId(g, c) for c = 1:g.nInteriorCells]
    mesh0   = g.mesh

    Oblique._regridToLeaves!(integ.data, g, integ, ownLeaves(g))

    @test integ.U == U0                     # bit for bit
    @test integ.V == V0
    @test (g.nCells, g.nFaces) == (nc, nf)
    @test g.LCell == L0 && g.RCell == R0
    @test [Oblique.domainCellId(g, c) for c = 1:g.nInteriorCells] == ids0
    @test g.mesh !== mesh0                  # it did happen

    # and a run from here is bit-identical to a run that never regridded
    _, iRef, _ = regridCase(level = 3, maxLevel = 4,
                            refine = (x,l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.09)
    Oblique.solve!(integ, 2.0e-4)
    Oblique.solve!(iRef,  2.0e-4)
    @test integ.U == iRef.U

    # The regrid! entry point reaches the same answer by skipping the work, and
    # says so rather than reporting a rebuild that did not happen. An indicator
    # inside the hysteresis band is what asks for no change: it is neither above
    # the refine threshold nor below the coarsen one.
    st = Oblique.regrid!(integ,
           Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> 0.5),
                          maxLevel = 4, refineAbove = 0.8, coarsenBelow = 0.2,
                          bufferLayers = 0))
    @test st.changed == false
    @test integ.U == iRef.U
  end

  # Everything the grid derives from its connectivity has to be derived again.
  @testset "the rebuilt grid is a whole grid" begin
    g, integ, _ = regridCase(level = 3, maxLevel = 4)
    data  = integ.data
    wsLen = length(data.ws.data)
    Oblique.setBC!(g, :left, Oblique.Zerograd())          # a condition that is not SlipWall

    st = Oblique.regrid!(integ,
           forcing((x,l) -> (x[1]-0.3)^2 + (x[2]-0.3)^2 < 0.04, maxLevel = 4))
    @test st.changed
    @test Oblique.checkOctreeInvariants(g, verbose = false) > 0
    Oblique.checkBoundarySides(g, verbose = false)

    # the caller's boundary conditions are the caller's, and are carried over by
    # name -- which is why the groups are named rather than numbered
    @test g.boundaryGroup[:left].boundaryCondition isa Oblique.Zerograd
    @test g.boundaryGroup[:right].boundaryCondition isa Oblique.SlipWall
    @test all(gr -> gr.nf > 0, values(g.boundaryGroup))

    # the derived per-cell flags describe the NEW mesh
    @test length(g.hasBoundary) == g.nCells
    @test length(g.needsGradient)  == g.nCells
    @test any(c -> Oblique.cellHasBoundary(g, c), 1:g.nInteriorCells)
    @test all(c -> Oblique.cellNeedsGradient(g, c), 1:g.nInteriorCells)   # serial: all of them
    @test length(g.partition.globalCell) == g.nCells
    @test issorted([Oblique.mortonId(g, c) for c = 1:g.nInteriorCells])

    # the solution arrays follow the cell count, and the arena grows with it --
    # it is sized in units of max(nCells, nFaces)
    @test size(data.U) == (g.nCells, Oblique.nVars(integ.physics))
    @test size(data.V) == (g.nCells, Oblique.nPrims(integ.physics))
    @test length(data.ws.data) > wsLen
    @test data.ws.cursor == 0

    # nothing is left undefined: the ghosts hold their boundary condition
    @test all(isfinite, data.U)
    @test all(isfinite, data.V)

    # and the solver runs on it. Mass is NOT conserved here and must not be
    # asserted to be: :left is a Zerograd, so the box is open on that side --
    # which is the point of setting it, since it is the condition being carried
    # over. Conservation on a closed box is checked above.
    Oblique.solve!(integ, 2.0e-4)
    @test all(isfinite, data.U)
  end

  # A regrid builds a new mesh and hands it to the domain the caller holds. The
  # old mesh is left as it was, since a mesh is immutable and something may
  # still hold it; the handles name the held domain, the revision moves, and a
  # backend's copy follows the new mesh the next time a loop asks for it.
  @testset "a regrid replaces the mesh and keeps the domain" begin
    g, integ, _ = regridCase(level = 3, maxLevel = 4)
    ex   = Oblique.bindDevice(Oblique.MirrorExec(), g)
    m0   = g.mesh
    v0   = Oblique.gridView(g, ex)
    n0   = m0.nCells
    L0   = copy(m0.LCell)
    rev0 = g.bcRevision

    st = Oblique.regrid!(integ,
           forcing((x,l) -> (x[1]-0.3)^2 + (x[2]-0.3)^2 < 0.04, maxLevel = 4))
    @test st.changed
    @test g.mesh !== m0
    @test g.nCells != n0
    @test m0.nCells == n0 && m0.LCell == L0         # the old mesh is untouched
    @test g.bcRevision > rev0
    @test all(h -> h.domain === g, values(g.boundaryGroup))

    v1 = Oblique.gridView(g, ex)
    @test v1 !== v0
    @test ex.device.source === g.mesh
    @test v1.nCells == g.nCells
    @test !Oblique.hostBacked(v1.LCell)                 # a copy, not the host's array
    @test Oblique.gridView(g, ex) === v1                # made once, then kept
  end

  # Freestream preservation THROUGH a regrid. The remap of a uniform state must
  # be exactly uniform -- in both directions, which is why the restriction is
  # written as a correction rather than as a bare weighted mean -- and the
  # solver must then keep it uniform across the coarse-fine interfaces the
  # regrid just created. Exactly 0.0, not to a tolerance.
  @testset "freestream preservation through a regrid" begin
    # The middle case both refines and coarsens in one regrid: it starts on a
    # mesh refined in the left half and asks for the opposite, so the restriction
    # is exercised on a mesh that still has coarse-fine interfaces afterwards.
    for (nm, D, start, crit) in (
          ("2D refine",             2, nothing,
                                       (x,l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.09),
          # ...and it asks for the refinement in a QUARTER rather than the half
          # it starts refined in, so the mesh still has coarse-fine interfaces
          # afterwards. Coarsening one half by a level while refining the other
          # to the same level would leave a uniform mesh, and a freestream test
          # on a uniform mesh proves nothing about an interface.
          ("2D refine and coarsen", 2, (x,l) -> x[1] < 0.5, (x,l) -> x[1] > 0.75),
          ("3D refine",             3, nothing, (x,l) -> x[1] < 0.5)),
        # Both prolongations, because the limited-linear one is the case that
        # could plausibly break this: it survives because the least-squares
        # gradient of a uniform field is exactly zero -- every du in the normal
        # equations is 0.0 -- so the correction it adds is exactly 0.0 too.
        pro in (Oblique.LimitedLinear(), Oblique.PiecewiseConstant())
      @testset "$nm, $(nameof(typeof(pro)))" begin
        g, integ, _ = regridCase(D = D, level = D == 2 ? (start === nothing ? 3 : 2) : 2,
                                 maxLevel = 4, refine = start, uniformState = true)
        for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
        U0 = integ.U[1,:]

        st = Oblique.regrid!(integ,
               forcing(crit, maxLevel = D == 2 ? (start === nothing ? 4 : 3) : 3,
                             minLevel = D == 2 ? 2 : 1, prolongation = pro))
        @test st.changed
        @test Oblique.checkOctreeInvariants(g) > 0        # and there ARE split faces
        @test length(unique(g.cellLevel[1:g.nInteriorCells])) > 1
        start === nothing || @test st.nRefined > 0 && st.nCoarsened > 0
        @test maximum(abs(integ.U[c,k] - U0[k])
                      for c = 1:g.nCells if Oblique.isOwned(g,c) for k in eachindex(U0)) == 0.0

        Oblique.solve!(integ, 2.0e-4)
        @test maximum(abs(integ.U[c,k] - U0[k])
                      for c = 1:g.nCells if Oblique.isOwned(g,c) for k in eachindex(U0)) == 0.0
      end
    end
  end

  # The whole thing, driven from run! -- a mesh that follows a moving feature
  # rather than bracketing where it will go, which is the entire point of the
  # step. A blast wave in a closed box: the mesh has to refine ahead of the
  # shock and coarsen behind it, and mass and energy have to survive every one
  # of those remaps.
  @testset "a mesh that follows the solution" begin
    g  = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 4, maxLevel = 6)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    problem = eulerProblem(2; reconstruction = Oblique.Venkatakrishnan(0.3))
    L, Cv, R = Oblique.layout(problem.physics), TEST_GAS.Cv, TEST_GAS.R

    ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
                        minLevel = 4, maxLevel = 6,
                        refineAbove = 0.2, coarsenBelow = 0.05,
                        bufferLayers = 2, interval = 4)

    nCells = Int[]
    meshes = Any[]
    diag   = Oblique.Callback(Oblique.EveryTime(3.0e-5),
                          (i, n) -> (push!(nCells, i.grid.nInteriorCells);
                                     push!(meshes, i.grid.mesh)))
    integ  = testRun(problem, Oblique.MUSCLHancock(), g; wsCells = 80, cfl = 0.3,
                     callbacks = (diag, Oblique.Regrid(ad)))
    for c = 1:g.nCells
      p      = Oblique.cellCentroid(g, c)
      r      = sqrt((p[1]-0.5)^2 + (p[2]-0.5)^2)
      rho, P = r <= 0.1 ? (1.0, 1.0e6) : (0.125, 1.0e5)
      integ.U[c, L.irho]   = rho
      integ.U[c, L.irhou] .= 0.0
      integ.U[c, L.irhoEt] = rho*Cv*P/(rho*R)
    end
    Oblique.sync!(integ)

    tot(k) = sum(integ.U[c,k]*Oblique.cellVolume(g,c) for c = 1:g.nCells if Oblique.isOwned(g,c))
    m0, e0 = tot(L.irho), tot(L.irhoEt)

    t = Oblique.solve!(integ, 1.5e-4)

    @test t >= 1.5e-4
    @test all(isfinite, integ.U)
    @test Oblique.checkOctreeInvariants(g) > 0
    # the mesh moved, and it did so more than once
    @test length(unique(objectid, meshes)) > 2
    @test length(unique(nCells)) > 1
    # it refined, but nowhere near everywhere: a uniform level-6 mesh is 4096
    @test maximum(nCells) < 4096
    @test maximum(g.cellLevel[1:g.nInteriorCells]) == 6
    @test minimum(g.cellLevel[1:g.nInteriorCells]) == 4
    # and every remap along the way was conservative
    @test abs(tot(L.irho)   - m0)/abs(m0) < 1e-13
    @test abs(tot(L.irhoEt) - e0)/abs(e0) < 1e-13

    # The shock is inside the refined region and the far field is not: that is
    # what the criterion was asked for, and it is the property a static mesh
    # could only get by bracketing the whole path in advance.
    shockR = 0.0
    for c = 1:g.nInteriorCells
      p = Oblique.cellCentroid(g, c)
      integ.V[c, L.iP] > 2.0e5 && (shockR = max(shockR, sqrt((p[1]-0.5)^2 + (p[2]-0.5)^2)))
    end
    @test shockR > 0.1
    for c = 1:g.nInteriorCells
      p = Oblique.cellCentroid(g, c)
      r = sqrt((p[1]-0.5)^2 + (p[2]-0.5)^2)
      abs(r - shockR) < 0.02 && @test g.cellLevel[c] >= 5
      r > shockR + 0.25      && @test g.cellLevel[c] == 4
    end
  end
end
