# Cut cells on N ranks.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
# Cut cells on N ranks.
#
# The gate is the one every parallel step in this codebase has been held to: an
# N-rank run reproduces the serial one BIT FOR BIT on every owned cell. Almost
# all of it is free, for a simple reason: the geometry is a closed
# form with no mesh in it, so every rank computes the same classification, the
# same apertures and the same wall for the cells it holds, with no
# communication. Four things were not free, and each has its own testset here.
#
#   1. THE DERIVED GEOMETRY. A cut cell's VOLUME and its wall AREA VECTOR are
#      sums over the cell's whole face list, and a halo cell's face list
#      stops at the seam. Measured: 4 to 312 cells per rank came out wrong
#      before '_adoptHaloCutGeometry!', which takes them from the owner.
#   2. KAPPA. State redistribution weights a cell by 'V_j/kappa_j', and
#      'kappa_j' counts neighbourhoods rooted beyond what a rank can see.
#      Computed exactly on owned cells and exchanged -- an INTEGER, so the
#      round trip is exact and the order is irrelevant. It is the only message
#      the setup sends, and with it the requirement is 'haloDepth >= 2k'
#      instead of '4k'.
#   3. THE OPERATOR'S OWN HALO. 'advance!' updates owned cells and stops, so
#      when 'redistribute!' averages over a neighbourhood that crosses a seam
#      it is reading a stage-old value. One 'exchangeHalo!' per stage.
#   4. WHICH RANK OWNS A COVERED LEAF. A covered cell is GHOST, which
#      loses the answer; the covered marker carries it instead (-1 owned, -2
#      halo), and without it 'checkOctreeInvariants' counts a covered halo cell
#      on two ranks and the leaf volumes sum to more than the domain.
#
# ---------------------------------------------------------------------------
@asfunction @testset "Cut cells, decomposed" begin

  sphere59()  = Oblique.Sphere([0.5, 0.5], 0.2)
  ball59()    = Oblique.Sphere([0.5, 0.5, 0.5], 0.25)
  oblique59(th = 0.37) = Oblique.Halfspace([0.5, 0.42], [sin(th), -cos(th)])
  # x + y = 16h at level 5: every volume fraction is exactly one half, so the
  # mesh is cut everywhere along the diagonal and nothing is a sliver.
  lattice59() = Oblique.Halfspace([0.5, 0.0], [1.0, 1.0] ./ sqrt(2.0))

  problem59(D) = eulerProblem(D; reconstructVars = Oblique.PrimitiveVars())
  L59 = Oblique.layout(problem59(2).physics)

  run59(grid::Oblique.OctreeGrid{D}; cfl = 0.4, callbacks = ()) where {D} =
    testRun(problem59(D), Oblique.MUSCLHancock(), grid; wsCells = 220, cfl = cfl,
            endPolicy = Oblique.LandOnEnd(), callbacks = callbacks)

  # Written against the centroid, so a piece of a decomposition gets exactly the
  # values the whole grid has, halo cells included.
  function shock59!(integ)
    grid, thermo = integ.grid, integ.physics.thermo
    L, Cv, R = Oblique.layout(integ.physics), thermo.Cv, thermo.R
    for c = 1 : grid.nCells
      hot = Oblique.cellCentroid(grid, c)[1] < 0.3
      rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
      integ.U[c, L.irho] = rho
      for d in L.irhou; integ.U[c, d] = 0.0; end
      integ.U[c, L.irhoEt] = rho*Cv*P/(rho*R)
    end
    return integ
  end

  function uniform59!(integ; rho = 1.2, P = 1.0e5)
    grid, thermo = integ.grid, integ.physics.thermo
    L, Cv, R = Oblique.layout(integ.physics), thermo.Cv, thermo.R
    for c = 1 : grid.nCells
      integ.U[c, L.irho] = rho
      for d in L.irhou; integ.U[c, d] = 0.0; end
      integ.U[c, L.irhoEt] = rho*Cv*P/(rho*R)
    end
    return integ
  end

  serialCut59(::Val{D}, geom, level; maxLevel = level, redistribute = true) where {D} =
    begin
      g = Oblique.OctreeGrid(zeros(D), ones(D); level = level, maxLevel = maxLevel,
                         refine = (x, l) -> false)
      Oblique.embedBoundary!(g, geom; names = :body, redistribute = redistribute)
      for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
      g
    end

  # N ranks of the same case, embedded inside a lockstep because embedBoundary!
  # is a COLLECTIVE on a decomposed grid (it reduces the growth depth and
  # exchanges kappa).
  function ranksCut59(::Val{D}, geom, level, nR;
                      maxLevel = level, haloDepth = 2, redistribute = true) where {D}
    gg = Oblique.OctreeGrid(zeros(D), ones(D); level = level, maxLevel = maxLevel,
                        refine = (x, l) -> false)
    grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR);
                                           haloDepth = haloDepth)
    Oblique.lockstep(world) do r
      Oblique.embedBoundary!(grids[r], geom; names = :body, redistribute = redistribute)
    end
    for g in grids
      for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
    end
    return grids, world
  end

  # Every owned cell of every rank against the serial answer, keyed on the leaf
  # identity: after a repartition a rank's cells are not the ones it started
  # with, and the identity is the only thing that survives.
  function compare59(grids, integs, gs, iS)
    ref = Dict{Int64,Vector{Float64}}()
    for c = 1:gs.nInteriorCells
      Oblique.isOwned(gs, c) && (ref[Oblique.domainCellId(gs, c)] = iS.U[c, :])
    end
    nBad, nCmp, ids = 0, 0, Int64[]
    for (r, g) in enumerate(grids)
      for c = 1:g.nInteriorCells
        Oblique.isOwned(g, c) || continue
        id = Oblique.domainCellId(g, c)
        push!(ids, id)
        haskey(ref, id) || (nBad += 1; continue)
        nCmp += 1
        for k in axes(integs[r].U, 2)
          integs[r].U[c,k] === ref[id][k] || (nBad += 1)
        end
      end
    end
    return (bad = nBad, compared = nCmp,
            partitions = length(unique(ids)) == length(ids) && length(ids) == length(ref))
  end

  @testset "the local cut geometry is the serial one restricted" begin
    # The one thing a rank cannot compute for itself. Asserted on EVERY local
    # cell and not only the owned ones, because a halo cut cell's volume is what
    # the redistribution weights it by -- so a wrong one here is a wrong answer
    # on the owned cell next to it, which is a much harder failure to read.
    for (V, geom, L) in ((Val(2), sphere59(),  5),
                         (Val(2), oblique59(), 6),
                         (Val(3), ball59(),    4))
      D  = V === Val(2) ? 2 : 3
      gs = serialCut59(V, geom, L)
      vol  = Dict(Oblique.domainCellId(gs, c) => Oblique.cellVolume(gs, c)
                  for c = 1:gs.nInteriorCells if Oblique.isNotGhost(gs, c))
      wall = Dict(Oblique.domainCellId(gs, gs.cut.cutCell[k]) => gs.cut.wallAreaVec[k,:]
                  for k = 1:length(gs.cut))

      for nR in (2, 4)
        grids, _ = ranksCut59(V, geom, L, nR)
        nHalo, badV, badW = 0, 0, 0
        for g in grids, c = 1:g.nInteriorCells
          Oblique.isNotGhost(g, c) || continue
          id = Oblique.domainCellId(g, c)
          Oblique.isOwned(g, c) || (nHalo += 1)
          Oblique.cellVolume(g, c) === vol[id] || (badV += 1)
          if Oblique.isCutCell(g.cut, c)
            g.cut.wallAreaVec[g.cut.cutIndex[c], :] == wall[id] || (badW += 1)
          end
        end
        @test nHalo > 0                     # the case really has a seam
        @test badV == 0
        @test badW == 0
      end
    end
  end

  @testset "a covered leaf belongs to exactly one rank" begin
    # 'checkOctreeInvariants' reduces the leaf volumes and compares them to the
    # domain, which is the sharpest statement that the owned sets PARTITION the
    # mesh rather than merely cover it. A covered cell is GHOST, so 'isOwned'
    # cannot answer for it and the covered marker does (-1 owned, -2 halo);
    # counting one on both sides of a seam is what this catches.
    for (V, geom, L) in ((Val(2), sphere59(), 5), (Val(3), ball59(), 4))
      for nR in (2, 3)
        grids, world = ranksCut59(V, geom, L, nR)
        Oblique.lockstep(world) do r
          Oblique.checkOctreeInvariants(grids[r])
          Oblique.checkCutInvariants(grids[r].cut, grids[r])
        end
        covered = sum(count(c -> Oblique.isOwnedCovered(g.cut, c), 1:g.nInteriorCells)
                      for g in grids)
        gs = serialCut59(V, geom, L)
        @test covered == count(c -> Oblique.isCoveredCell(gs.cut, c), 1:gs.nInteriorCells)
        @test covered > 0

        # The level diagnostics count leaves for the same reason, so they too
        # have to see a covered cell on exactly one rank: the per-level volume
        # fractions are reduced and must still sum to one.
        Oblique.lockstep(world) do r
          st = Oblique.levelStats(grids[r])
          r == 1 && (@test st.nCells == gs.nInteriorCells)
          r == 1 && (@test sum(st.volumeFraction) == 1.0)
        end
      end
    end
  end

  @testset "a static cut run reproduces serial, bit for bit" begin
    # Three bodies, deliberately: the LATTICE plane has no sliver at all, so it
    # tests the cut residual with the redistribution asleep; the SPHERE and the
    # OBLIQUE plane have fractions of 1e-5 and 1e-6, so the merging
    # neighbourhoods are doing real work and most of them straddle a seam at
    # some rank count.
    cases = ((Val(2), lattice59(), 5, 6.0e-5, (2, 3, 4)),
             (Val(2), sphere59(),  5, 8.0e-5, (2, 3, 4, 8)),
             (Val(2), oblique59(), 6, 4.0e-5, (2, 4, 16)),
             (Val(3), ball59(),    4, 1.0e-4, (2, 3, 4)))

    for (V, geom, L, tEnd, ranks) in cases
      gs = serialCut59(V, geom, L)
      iS = shock59!(run59(gs))
      Oblique.solve!(iS, tEnd)
      @test all(isfinite, iS.U)

      for nR in ranks
        grids, world = ranksCut59(V, geom, L, nR)
        integs = [shock59!(run59(g)) for g in grids]
        Oblique.lockstep(world) do r
          Oblique.solve!(integs[r], tEnd)
        end
        res = compare59(grids, integs, gs, iS)
        @test res.bad == 0
        @test res.compared == count(c -> Oblique.isOwned(gs, c), 1:gs.nInteriorCells)
        @test res.partitions
      end
    end
  end

  @testset "an ADAPTIVE cut run reproduces serial, bit for bit" begin
    # The whole stack at once: cut cells, the redistribution, a mesh that
    # rebuilds itself around both the shock and the body, and a repartition that
    # hands cells between ranks while it does. Every one of them had to be
    # decomposition-independent for this to come out identical.
    geom = Oblique.Sphere([0.5, 0.5], 0.15)
    ad() = Oblique.Adaptation(
             criterion = Oblique.MaxCriterion(
                           Oblique.GeometryCriterion(geom; layers = 1.0),
                           Oblique.LohnerCriterion(s -> view(s.V, :, L59.iP);
                                               epsilon = 0.02)),
             minLevel = 4, maxLevel = 6, refineAbove = 0.6, coarsenBelow = 0.25,
             bufferLayers = 1, interval = 3)
    tEnd = 5.0e-4

    adaptiveRun(g) = shock59!(run59(g; cfl = 0.5, callbacks = (Oblique.Regrid(ad()),)))

    gs = serialCut59(Val(2), geom, 5; maxLevel = 6)
    iS = adaptiveRun(gs)
    m0 = gs.mesh
    Oblique.solve!(iS, tEnd)
    @test gs.mesh !== m0                 # the mesh really did move
    @test all(isfinite, iS.U)

    for nR in (2, 3, 4)
      grids, world = ranksCut59(Val(2), geom, 5, nR; maxLevel = 6)
      integs = [adaptiveRun(g) for g in grids]
      Oblique.lockstep(world) do r
        Oblique.solve!(integs[r], tEnd)
        Oblique.checkOctreeInvariants(grids[r])
      end
      res = compare59(grids, integs, gs, iS)
      @test res.bad == 0
      @test res.compared == count(c -> Oblique.isOwned(gs, c), 1:gs.nInteriorCells)
      @test res.partitions
      # and the body came back into every rebuilt piece
      @test sum(length(g.cut) for g in grids) >= length(gs.cut)
    end
  end

  @testset "a rank whose piece misses the body" begin
    # Ordinary, and the same situation as a rank that touches none of a named
    # domain side: the group is created empty so that the driver's code is the
    # same everywhere. What is an error is a body that cuts nothing ANYWHERE,
    # which is a collective question and not the local one it looks like.
    geom = Oblique.Sphere([0.25, 0.25], 0.06)
    grids, world = ranksCut59(Val(2), geom, 5, 8)
    empties = count(g -> length(g.cut) == 0, grids)
    @test empties > 0
    @test all(g -> haskey(g.boundaryGroup, :body), grids)
    @test sum(length(g.cut) for g in grids) > 0

    # It still runs, and it still matches.
    gs = serialCut59(Val(2), geom, 5)
    iS = shock59!(run59(gs))
    Oblique.solve!(iS, 6.0e-5)
    integs = [shock59!(run59(g)) for g in grids]
    Oblique.lockstep(world) do r
      Oblique.solve!(integs[r], 6.0e-5)
    end
    @test compare59(grids, integs, gs, iS).bad == 0

    # A body outside the domain altogether is refused, on every rank together.
    gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    far, world2 = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 2); haloDepth = 2)
    @test_throws Exception Oblique.lockstep(world2) do r
      Oblique.embedBoundary!(far[r], Oblique.Sphere([5.0, 5.0], 0.2); names = :body)
    end
  end

  @testset "the halo has to be deep enough, and says so" begin
    # The requirement 'haloDepth >= 2k', with 'k' the growth depth measured and
    # reduced. It is checked rather than assumed, because a halo one step too
    # shallow does not fail loudly: the neighbourhoods simply come out different
    # near a seam and the answer is quietly not the serial one.
    geom = sphere59()
    @test Oblique.redistributionReport(serialCut59(Val(2), geom, 5)).layers == 1

    gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    g1, w1 = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 3); haloDepth = 1)
    @test_throws Exception Oblique.lockstep(w1) do r
      Oblique.embedBoundary!(g1[r], geom; names = :body)
    end

    # Depth 2 is enough for every body measured, and it is what a second-order
    # scheme already asks for.
    grids, _ = ranksCut59(Val(2), geom, 5, 3; haloDepth = 2)
    @test sum(Oblique.redistributionReport(g).merged for g in grids) > 0

    # A body that really does need 'k = 2', so the rule is exercised rather than
    # only its k = 1 instance. Refused at depth 2, and at depth 4 it does not
    # merely run -- it reproduces serial bit for bit, which is what makes '2k'
    # a sufficient condition and not just a plausible one.
    deep = Oblique.Halfspace([0.5, 0.42], [sin(0.80), -cos(0.80)])
    @test Oblique.redistributionReport(serialCut59(Val(2), deep, 5)).layers == 2

    gg3 = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    g3, w3 = Oblique.loopbackOctreeGrids(gg3, Oblique.mortonPartition(gg3, 3); haloDepth = 2)
    @test_throws Exception Oblique.lockstep(w3) do r
      Oblique.embedBoundary!(g3[r], deep; names = :body)
    end

    gs = serialCut59(Val(2), deep, 5)
    iS = shock59!(run59(gs))
    Oblique.solve!(iS, 6.0e-5)
    for nR in (2, 3)
      gr, wd = ranksCut59(Val(2), deep, 5, nR; haloDepth = 4)
      ii = [shock59!(run59(g)) for g in gr]
      Oblique.lockstep(wd) do r
        Oblique.solve!(ii[r], 6.0e-5)
      end
      @test compare59(gr, ii, gs, iS).bad == 0
    end

    # And with the redistribution off there is no requirement at all: the cut
    # residual reads nothing but its own cell's faces.
    gg2 = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    g2, w2 = Oblique.loopbackOctreeGrids(gg2, Oblique.mortonPartition(gg2, 3); haloDepth = 1)
    Oblique.lockstep(w2) do r
      Oblique.embedBoundary!(g2[r], geom; names = :body, redistribute = false)
    end
    @test sum(length(g.cut) for g in g2) > 0
  end

  @testset "freestream and conservation, decomposed" begin
    # The axis-aligned wall is the case the cut mesh holds at exactly '0.0': the two
    # apertures normal to an axis are equal, so 'A*F - A*F' cancels bit for bit.
    # A decomposition must not disturb that, and the closed-box totals are the
    # other half -- reduced over ranks, so they are sums of the same numbers in
    # a different order and land at round-off rather than exactly.
    # Half a cell off the mesh, or the plane falls on a face and cuts nothing.
    geom = Oblique.Halfspace([0.5, 0.375 + 0.5/32], [0.0, -1.0])
    gs   = serialCut59(Val(2), geom, 5)
    iS   = uniform59!(run59(gs))
    Oblique.solve!(iS, 4.0e-5)
    @test all(iS.U[c, L59.irho] === 1.2
              for c = 1:gs.nInteriorCells if Oblique.isOwned(gs, c))

    for nR in (2, 3)
      grids, world = ranksCut59(Val(2), geom, 5, nR)
      integs = [uniform59!(run59(g)) for g in grids]
      m0 = zeros(nR); e0 = zeros(nR); m1 = zeros(nR); e1 = zeros(nR)
      Oblique.lockstep(world) do r
        g, d = grids[r], integs[r]
        Oblique.sync!(d)
        m0[r] = Oblique.reduceSum(g, d.U, L59.irho)
        e0[r] = Oblique.reduceSum(g, d.U, L59.irhoEt)
        Oblique.solve!(d, 4.0e-5)
        m1[r] = Oblique.reduceSum(g, d.U, L59.irho)
        e1[r] = Oblique.reduceSum(g, d.U, L59.irhoEt)
      end
      # exactly the freestream, on every rank
      @test all(integs[r].U[c, L59.irho] === 1.2
                for r = 1:nR for c = 1:grids[r].nInteriorCells
                if Oblique.isOwned(grids[r], c))
      @test abs(m1[1] - m0[1])/m0[1] < 1.0e-14
      @test abs(e1[1] - e0[1])/e0[1] < 1.0e-14
    end
  end
end
