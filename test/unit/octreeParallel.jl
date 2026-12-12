# The octree and its regrid on N ranks.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
# A static octree on N ranks.
#
# The gate is the decomposed box's, re-run on a tree: an N-rank run reproduces
# the serial one BIT FOR BIT on every owned cell. That is a sharper claim than
# a comparison with the box could make -- a uniform tree only matches CartesianGrid to
# round-off, the face ordering differing -- and it is available here because the
# reference is the same tree, built by the same builder, on the same root box.
#
# Everything it rests on was already in place, which is what makes the step
# small: the leaves are stored in Morton order, so a rank's local leaf
# array is the global one RESTRICTED and every cell's faces and stencils come
# out in the same relative order; the geometry is arithmetic in the global root
# box, so it is bit-identical with nothing to correct (unlike the Cartesian
# case, which had to overwrite C_dx by hand); and the halo is the closure of the
# owned set under the solver's own stencil, which is grid-agnostic.
#
# So the tests below check, in order: that the pieces are the tree restricted,
# that the halo lists pair up, that an exchange fills them, and only then that a
# whole run reproduces serial -- plus the negative half, a halo one layer
# shallower, without which the gate would pass for any over-estimate of depth.
# ---------------------------------------------------------------------------
@asfunction @testset "Octree decomposition" begin

  # The trees every part of this testset runs on. Uniform (nothing coarse-fine
  # to get wrong), a mild refinement, a three-level jump the balance enforcement
  # grades into a collar -- so a seam can fall inside the collar -- and a 3D
  # case, where a split face is 4 sub-faces rather than 2.
  octreeCases = (
    ("uniform 2D",      () -> Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 3)),
    ("refined 2D",      () -> Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 3, maxLevel = 4,
                                refine = (x,l) -> (x[1]-0.45)^2 + (x[2]-0.28)^2 < 0.05)),
    ("3-level jump 2D", () -> Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 2, maxLevel = 5,
                                refine = (x,l) -> (x[1]-0.3)^2 + (x[2]-0.2)^2 < 0.01)),
    ("refined 3D",      () -> Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,0.5]; level = 2,
                                maxLevel = 3, refine = (x,l) -> x[1] < 0.5)))

  @testset "Morton split" begin
    gg = Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 3, maxLevel = 4,
                        refine = (x,l) -> x[1] < 0.45)
    # It is the block split of the leaf array, moved onto sibling boundaries.
    # The first half of that is the point of Morton order: the leaves are
    # already on the curve, so the partition needs no reordering at all.
    @test Oblique.mortonPartition(gg, 4) == Oblique.siblingAligned(gg, Oblique.blockPartition(gg, 4))
    for nR in (1, 2, 3, 4, 7)
      owner = Oblique.mortonPartition(gg, nR)
      @test length(owner) == gg.nInteriorCells
      @test sort(unique(owner)) == collect(0:nR-1)
      # contiguous on the curve, and still equal to within a sibling group at
      # each end: the block split is equal to within one cell and the alignment
      # moves each cut by at most 2^D - 1
      counts = [count(==(r), owner) for r = 0:nR-1]
      @test maximum(counts) - minimum(counts) <= 1 + 2*(2^2 - 1)
      @test issorted(owner)
      @test Oblique.isSiblingAligned(gg, owner)
    end
  end

  # The regrid's one constraint on the partitioner. A regrid may coarsen a node
  # only if all 2^D of its children agree, so a rank holding some of them cannot
  # answer -- and the failure is silent, which is why it is settled here rather
  # than worked around in the regrid.
  @testset "sibling alignment" begin
    gg = Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 3, maxLevel = 5,
                        refine = (x,l) -> (x[1]-0.3)^2 + (x[2]-0.2)^2 < 0.02)
    n = gg.nInteriorCells

    # It is a real constraint on this mesh: an equal split cuts a node.
    @test !Oblique.isSiblingAligned(gg, Oblique.blockPartition(gg, 3))
    @test !Oblique.isSiblingAligned(gg, Oblique.bisectionPartition(gg, 4))

    for part in (Oblique.blockPartition, Oblique.bisectionPartition), nR in (2, 3, 4)
      owner = Oblique.siblingAligned(gg, part(gg, nR))
      @test Oblique.isSiblingAligned(gg, owner)
      @test Oblique.siblingAligned(gg, owner) == owner            # idempotent
      @test sort(unique(owner)) == collect(0:nR-1)            # nobody emptied
      if part === Oblique.blockPartition
        # A contiguous split stays contiguous -- the remap wants an interval of
        # the curve -- and each of its nR-1 cuts moves by less than a node.
        @test issorted(owner)
        @test count(c -> owner[c] != part(gg, nR)[c], 1:n) < (nR - 1) * 2^2
      end
    end

    # And it is checked rather than assumed: the one place that holds both the
    # whole tree and the whole owner array refuses a split through a node.
    @test_throws ErrorException Oblique.partitionedOctreeGrid(
      gg, Oblique.blockPartition(gg, 3), 0; haloDepth = 2)
    @test Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, 3), 0;
                                    haloDepth = 2) isa Oblique.OctreeGrid
  end

  @testset "structure" begin
    for (nm, build) in octreeCases, nR in (1, 2, 3, 4), hd in (1, 2)
      @testset "$nm, $nR ranks, halo $hd" begin
        gg    = build()
        owner = Oblique.mortonPartition(gg, nR)
        grids, world = Oblique.loopbackOctreeGrids(gg, owner; haloDepth = hd)
        @test length(grids) == nR

        # The invariants are COLLECTIVE now (they reduce the leaf volume, which
        # is false per rank), so every rank has to reach them, and the split
        # count they return is the whole mesh's -- the same number the serial
        # tree gives.
        nSplit = zeros(Int, nR)
        Oblique.lockstep(world) do r
          nSplit[r] = Oblique.checkOctreeInvariants(grids[r])
        end
        @test all(==(Oblique.checkOctreeInvariants(gg)), nSplit)

        # global id -> global leaf, to look a local cell up in the whole tree
        gOf = Dict(Oblique.domainCellId(gg, c) => c for c = 1:gg.nInteriorCells)
        ownedOnce = zeros(Int, gg.nInteriorCells)

        # The per-cell and per-face comparisons below are folded into one flag
        # each rather than asserted item by item: there are thousands of them per
        # rank and a green count of that size says nothing a single flag does
        # not. A failure still names the case, the rank count and the halo depth.
        for (r, g) in enumerate(grids)
          @test Oblique.nRanks(g) == nR && Oblique.myRank(g) == r-1
          @test g.partition.haloDepth == hd
          @test g.maxLevel == gg.maxLevel
          @test g.nCells == g.nInteriorCells + g.nBoundaryCells
          # Morton order survives the restriction, which is what the builder
          # requires and what the remap's interval overlap rests on.
          @test issorted([Oblique.mortonId(g, c) for c = 1:g.nInteriorCells])

          sameCell = true
          for c = 1:g.nInteriorCells
            id = Oblique.domainCellId(g, c)
            if !haskey(gOf, id)
              sameCell = false
              continue
            end
            gc = gOf[id]
            # owned or halo, never a BC slot; and the same geometry BIT for bit,
            # every accessor being arithmetic in the global root box that both
            # grids were given
            sameCell &= Oblique.isNotGhost(g, c)
            sameCell &= g.cellLevel[c] == gg.cellLevel[gc]
            sameCell &= Tuple(Oblique.cellCentroid(g, c)) == Tuple(Oblique.cellCentroid(gg, gc))
            sameCell &= Oblique.cellVolume(g, c) == Oblique.cellVolume(gg, gc)
            Oblique.isOwned(g, c) && (ownedOnce[gc] += 1)
          end
          @test sameCell

          # An owned cell has exactly the faces it has in the whole tree, in the
          # same ORDER, and the same stencils. That is the statement bit-identity
          # actually needs: fluxFaceToCell! sums a cell's faces in this order and
          # grad sums a stencil in stencil order, so preserving the order
          # preserves the arithmetic (the unstructured partition rests on the
          # same argument).
          sameFaces = true
          for c = 1:g.nInteriorCells
            Oblique.isOwned(g, c) || continue
            gc = gOf[Oblique.domainCellId(g, c)]
            if Oblique.nCellFaces(g, c) != Oblique.nCellFaces(gg, gc)
              sameFaces = false
              continue
            end
            sameFaces &= Oblique.cellHasBoundary(g, c) == Oblique.cellHasBoundary(gg, gc)
            for i = 1:Oblique.nCellFaces(g, c)
              fl, sl = Oblique.cellFace(g,  c,  i)
              fG, sG = Oblique.cellFace(gg, gc, i)
              sameFaces &= sl == sG
              sameFaces &= Oblique.faceArea(g, fl)     == Oblique.faceArea(gg, fG)
              sameFaces &= Oblique.faceDistance(g, fl) == Oblique.faceDistance(gg, fG)
              sameFaces &= Tuple(Oblique.faceNormal(g, fl)) == Tuple(Oblique.faceNormal(gg, fG))
              nl = Oblique.LCell(g, fl)  + Oblique.RCell(g, fl)  - c
              nG = Oblique.LCell(gg, fG) + Oblique.RCell(gg, fG) - gc
              sameFaces &= Oblique.domainCellId(g, nl) == Oblique.domainCellId(gg, nG)
            end
            for kind in Oblique.STENCIL_KINDS
              sameFaces &= [Oblique.domainCellId(g,  x) for x in Oblique.stencil(g,  c,  kind)] ==
                           [Oblique.domainCellId(gg, x) for x in Oblique.stencil(gg, gc, kind)]
            end
          end
          @test sameFaces
        end

        # The owned sets PARTITION the leaves: each one owned exactly once.
        @test all(==(1), ownedOnce)

        # Halo lists: every halo cell arrives from exactly one neighbour, and a
        # pair's send and recv lists name the same cells in the same order. They
        # are built independently on the two ranks and never compared at run
        # time, so this is the one place that can catch a mismatch.
        for (r, g) in enumerate(grids)
          arriving = Int64[]
          pairsOK  = true
          for n in g.partition.neighbour
            peer = grids[n.rank + 1]
            back = filter(p -> p.rank == r-1, peer.partition.neighbour)
            @test length(back) == 1
            pairsOK &= [Oblique.domainCellId(g, c)    for c in n.recvCells] ==
                       [Oblique.domainCellId(peer, c) for c in back[1].sendCells]
            pairsOK &= all(c -> !Oblique.isOwned(g, c) && Oblique.isNotGhost(g, c), n.recvCells)
            pairsOK &= all(c -> Oblique.isOwned(peer, c), back[1].sendCells)
            append!(arriving, n.recvCells)
          end
          @test pairsOK
          halo = [c for c = 1:g.nInteriorCells if !Oblique.isOwned(g, c)]
          @test sort(arriving) == sort(halo)
        end
      end
    end
  end

  # One rank must give back the tree itself, cell for cell and face for face --
  # not merely an equivalent mesh. Without it the bit-identity comparison below
  # would be checking the one-rank path against itself.
  @testset "one rank reproduces the whole tree" begin
    for (nm, build) in octreeCases
      @testset "$nm" begin
        gg = build()
        g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, 1), 0; haloDepth = 2)
        @test g.nCells == gg.nCells && g.nFaces == gg.nFaces
        @test g.nInteriorCells == gg.nInteriorCells
        @test g.cellLevel == gg.cellLevel
        @test g.cellIJK   == gg.cellIJK
        @test g.LCell == gg.LCell && g.RCell == gg.RCell
        @test g.faceAxis == gg.faceAxis && g.faceOwner == gg.faceOwner
        @test g.cellType == gg.cellType
        @test g.domainCell == gg.domainCell
        @test isempty(g.partition.neighbour)
        @test sort(collect(keys(g.boundaryGroup))) == sort(collect(keys(gg.boundaryGroup)))
      end
    end
  end

  # A bare exchange, with no solver around it: the sharpest test of the lists,
  # since a wrong one shows as a wrong number rather than as a wrong answer four
  # steps later.
  @testset "halo exchange" begin
    for (nm, build) in octreeCases, nR in (2, 3, 4)
      gg    = build()
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = 2)
      wss   = [Oblique.Workspace(40 * max(g.nCells, g.nFaces)) for g in grids]
      # each cell holds its own global id, so a filled halo cell is checkable
      # against what it stands for and a missed one stays at zero
      arrays = [Float64[Oblique.isOwned(g, c) ? Float64(Oblique.domainCellId(g, c)) : 0.0
                        for c = 1:g.nCells] for g in grids]

      Oblique.exchangeAll!(grids, world, arrays, wss)

      @test all(enumerate(grids)) do (r, g)
        all(c -> arrays[r][c] == Float64(Oblique.domainCellId(g, c)), 1:g.nInteriorCells)
      end
      @test all(ws -> ws.cursor == 0 && ws.depth == 0, wss)
    end
  end

  # ------------------------------------------------------------------ gate ---
  #
  # The decomposed box's acceptance test, on a tree. run!, advance!, faceFlux!
  # and the boundary conditions are the serial ones; nothing here is a parallel
  # copy of anything.

  tEndO = 6.0e-4

  function octreeInitial!(g, physics, U, D)
    L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
    for c = 1:g.nCells
      p   = Oblique.cellCentroid(g, c)
      rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*p[2]) +
            (D == 3 ? 0.15*sin(5.0*p[3]) : 0.0)
      P   = 1.0e5*(1.0 + 0.30*sin(3.0*p[1] + 2.0*p[2]))
      U[c, L.irho]     = rho
      U[c, L.irhou[1]] =  rho*90.0*sin(2.0*p[2])
      U[c, L.irhou[2]] = -rho*60.0*cos(3.0*p[1])
      D == 3 && (U[c, L.irhou[3]] = rho*70.0*sin(2.0*p[1] + p[3]))
      v2 = sum((U[c, L.irhou[d]]/rho)^2 for d = 1:D)
      U[c, L.irhoEt] = rho*(Cv*P/(rho*R) + 0.5*v2)
    end
  end

  octreeWalls!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Oblique.Zerograd || Oblique.setBC!(g, k, Oblique.SlipWall())
  end

  # (worst difference, owned cell count, all end times equal to serial's)
  function octreeRun(build, problem, scheme, D, nR;
                     haloDepth = Oblique.haloDepth(problem, scheme),
                     partition = Oblique.mortonPartition, checkHalo = true)
    gs = build(); octreeWalls!(gs)
    iS = testRun(problem, scheme, gs); octreeInitial!(gs, problem.physics, iS.U, D)
    tS = Oblique.solve!(iS, tEndO)
    ref = Dict{Int64,Vector{Float64}}()
    for c = 1:gs.nCells
      Oblique.isOwned(gs, c) && (ref[Oblique.domainCellId(gs, c)] = iS.U[c, :])
    end

    gg    = build()
    grids, world = Oblique.loopbackOctreeGrids(gg, partition(gg, nR); haloDepth = haloDepth)
    foreach(octreeWalls!, grids)
    integs = [testRun(problem, scheme, g; checkHalo = checkHalo) for g in grids]
    for (r, g) in enumerate(grids)
      octreeInitial!(g, problem.physics, integs[r].U, D)
    end
    times = zeros(nR)
    Oblique.lockstep(world) do r
      times[r] = Oblique.solve!(integs[r], tEndO)
    end

    worst, nOwned = 0.0, 0
    for (r, g) in enumerate(grids), c = 1:g.nCells
      Oblique.isOwned(g, c) || continue
      nOwned += 1
      worst = max(worst, maximum(abs, integs[r].U[c, :] .- ref[Oblique.domainCellId(g, c)]))
    end
    return (worst = worst, nOwned = nOwned, nSerial = gs.nInteriorCells,
            timeOK = all(t -> t == tS, times), integs = integs, ref = ref)
  end

  @testset "bit-identity: a partitioned run reproduces serial" begin
    # The 1D limiters do not exist on a tree by design, so every
    # case here is a multidimensional one -- which is also what makes this the
    # only decomposed coverage grad/buildSlopes!(::MultiDLimiter) has.
    cases2D = (("EulerExplicit + BarthJespersen",       Oblique.EulerExplicit(), Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux()),
               ("MUSCLHancock + Venkatakrishnan",       Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux()),
               ("MUSCLHancock + BarthJespersen + AUSM", Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.AUSMFlux()),
               ("MUSCLHancock + BarthJespersen + AUSM+", Oblique.MUSCLHancock(), Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.AUSMPlusFlux()),
               ("MUSCLHancock + Venkatakrishnan + SLAU2", Oblique.MUSCLHancock(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.SLAU2Flux()),
               ("MUSCLHancock + BarthJespersen + HLLC", Oblique.MUSCLHancock(), Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux()),
               ("MUSCLHancock + Venkatakrishnan + HLLC-LM", Oblique.MUSCLHancock(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCLMFlux()),
               ("MUSCLHancock + BarthJespersen + central-upwind", Oblique.MUSCLHancock(), Oblique.BarthJespersen(), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.CentralUpwindFlux()))

    for (nm, build) in octreeCases
      D = nm == "refined 3D" ? 3 : 2
      for (cn, scheme, reconstruction, gradient, flux) in cases2D
        problem = eulerProblem(D; flux = flux, reconstruction = reconstruction, gradient = gradient)
        @testset "$nm, $cn" begin
          for nR in (1, 2, 3, 4)
            res = octreeRun(build, problem, scheme, D, nR)
            @test res.nOwned == res.nSerial       # the pieces partition the tree
            @test res.timeOK                      # dt came from a global min
            @test res.worst == 0.0                # bit for bit, not to a tolerance
            @test all(i -> i.data.ws.cursor == 0 && i.data.ws.depth == 0, res.integs)
          end
        end
      end
    end

    # Any partitioner will do: the halo is derived from the stencil, not from
    # the shape of the split. bisectionPartition knows nothing about
    # trees and needs nothing added for one -- beyond siblingAligned, which is
    # about the regrid rather than about the transport.
    @testset "bisectionPartition" begin
      problem = eulerProblem(2; reconstruction = Oblique.Venkatakrishnan(0.3))
      for nR in (2, 3, 4)
        res = octreeRun(octreeCases[2][2], problem, Oblique.MUSCLHancock(), 2, nR;
                        partition = (g, n) -> Oblique.siblingAligned(g, Oblique.bisectionPartition(g, n)))
        @test res.nOwned == res.nSerial
        @test res.worst == 0.0
      end
    end
  end

  # The negative half, and the reason the gate above means anything: a halo one
  # layer shallower than the scheme declares must NOT reproduce serial. Without
  # it the suite would pass for any over-estimate of haloDepth.
  @testset "one layer shallower diverges" begin
    problem = eulerProblem(2; gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    scheme  = Oblique.MUSCLHancock()
    @test Oblique.haloDepth(problem, scheme) == 2
    for nR in (2, 4)
      # refused, and then shown to be a real divergence and not a precaution
      @test_throws ErrorException octreeRun(octreeCases[2][2], problem, scheme, 2, nR;
                                            haloDepth = 1)
      @test octreeRun(octreeCases[2][2], problem, scheme, 2, nR;
                      haloDepth = 1, checkHalo = false).worst > 0.0
    end
  end

  @testset "level diagnostics are decomposition-independent" begin
    gg = Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 3, maxLevel = 4,
                        refine = (x,l) -> x[1] < 0.45)
    ref = Oblique.levelStats(gg)
    for nR in (2, 3, 4)
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = 2)
      sts = Vector{Any}(undef, nR)
      Oblique.lockstep(world) do r
        sts[r] = Oblique.levelStats(grids[r])
      end
      # counted over OWNED cells and reduced, so every rank sees the whole mesh
      # -- including nCoarseFine, which is counted on the face's owner precisely
      # so that a split interface is counted once and on one rank.
      for st in sts
        @test st.counts      == ref.counts
        @test st.nCells      == ref.nCells
        @test st.nCoarseFine == ref.nCoarseFine
        @test st.cellSaving  == ref.cellSaving
      end
    end
  end

  # Each rank writes its own .vtu piece and rank 0 the .pvtu master naming them.
  # The master has to declare the arrays the PIECES declare, 'level' included --
  # it was handed the caller's list instead, which nothing could notice while an
  # octree was serial-only.
  @testset "output" begin
    gg  = Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 3, maxLevel = 4,
                         refine = (x,l) -> x[1] < 0.45)
    dir = mktempdir()
    try
      nR = 3
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = 1)
      Oblique.lockstep(world) do r
        g   = grids[r]
        ids = Float64[Oblique.isGhost(g, c) ? -1.0 : Float64(Oblique.domainCellId(g, c))
                      for c = 1:g.nCells]
        Oblique.outputVTK(g, 0.0, dir, [(name = "id", var = ids)])
      end

      @test sort(readdir(dir)) ==
            sort(vcat("out0.0.pvtu", ["out0.0_$r.vtu" for r = 0:nR-1]))

      master = read(joinpath(dir, "out0.0.pvtu"), String)
      @test occursin("Name=\"level\"", master)
      @test occursin("Name=\"id\"", master)

      # the pieces tile the mesh exactly once
      total = 0
      for r = 0:nR-1
        piece = read(joinpath(dir, "out0.0_$r.vtu"), String)
        m = match(r"NumberOfCells=\"(\d+)\"", piece)
        total += parse(Int, m.captures[1])
      end
      @test total == gg.nInteriorCells
    finally
      rm(dir, recursive = true, force = true)
    end
  end

  @testset "what it refuses" begin
    gg = Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 2)

    # more ranks than leaves leaves somebody with nothing to do
    owner = Oblique.mortonPartition(gg, 4)
    @test_throws ErrorException Oblique.partitionedOctreeGrid(gg, owner, 4; haloDepth = 1)
    @test_throws ErrorException Oblique.partitionedOctreeGrid(gg, owner[1:end-1], 0;
                                                          haloDepth = 1, nRanks = 4)
    @test_throws ErrorException Oblique.partitionedOctreeGrid(gg, owner, 0; haloDepth = 0)

    # and the global tree has to BE global: cutting a piece out of a piece would
    # silently lose the cells the first cut dropped
    g = Oblique.partitionedOctreeGrid(gg, owner, 0; haloDepth = 1,
                                  comm = Oblique.LoopbackComm(Oblique.LoopbackWorld(4), 0))
    @test_throws ErrorException Oblique.partitionedOctreeGrid(g, Oblique.mortonPartition(g, 2), 0;
                                                          haloDepth = 1)

    # A regrid on a decomposed grid is a COLLECTIVE: the decision, the
    # gather of the new leaf set and the migration are all collectives, so one
    # rank calling it alone is a hang under MPI and is refused here.
    ad = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> false), maxLevel = 2)
    grids, _ = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 2); haloDepth = 1)
    integ = testRun(eulerProblem(2; gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())),
                    Oblique.EulerExplicit(), grids[1])
    @test_throws ErrorException Oblique.regrid!(integ, ad)
  end
end

# ---------------------------------------------------------------------------
# The mesh DECISION on N ranks.
#
# The gate is sharper than the solver's: not "the same answer to a tolerance"
# but the same LEAF SET, as a list of (level, ijk) pairs. Everything between the
# indicator and that list has to be decomposition-independent -- the criterion,
# the thresholds, the buffer, the sibling test for coarsening and the 2:1
# balance fixed point -- and each of them fails in its own way, so the test
# drives all of them at once and compares the one thing they all feed.
#
# The second half of the testset builds that leaf set, remaps the solution
# onto it and hands the cells to their new owners -- an adaptive run on N
# ranks against the serial one, bit for bit.
# ---------------------------------------------------------------------------
@asfunction @testset "Octree regrid, decomposed" begin

  problemOf(D) = eulerProblem(D; reconstruction = Oblique.Venkatakrishnan(0.3))

  # The same analytic state on any mesh, written against the centroid so that a
  # piece of a decomposition gets exactly the values the whole grid has, halo
  # cells included -- which is the point, and the reason shock_tube_3D.jl makes the
  # same choice. A sync is a collective, so the caller runs it inside a
  # lockstep where the ranks can meet.
  function fillState!(integ)
    g, physics = integ.grid, integ.physics
    L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
    D = length(L.irhou)
    for c = 1:g.nCells
      p   = Oblique.cellCentroid(g, c)
      rho = 1.0 + 0.3*sin(6p[1]) + 0.2*cos(4p[2])
      P   = 1.0e5*(1.0 + 0.3*sin(3p[1] + 2p[2]))
      vel = ntuple(d -> 60.0*sin(2.0*d*p[d] + d), D)
      integ.U[c, L.irho] = rho
      for d = 1:D; integ.U[c, L.irhou[d]] = rho*vel[d]; end
      integ.U[c, L.irhoEt] = rho*(Cv*P/(rho*R) + 0.5*sum(v^2 for v in vel))
    end
    return integ
  end

  function runFor(g, problem; scheme = Oblique.MUSCLHancock(), callbacks = (), checkHalo = true)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    fillState!(testRun(problem, scheme, g; callbacks = callbacks, checkHalo = checkHalo))
  end

  build(D, kw, refine) =
    Oblique.OctreeGrid(fill(0.0, D), fill(1.0, D);
                   level = kw.level, maxLevel = kw.maxLevel, refine = refine)

  # Run the decision on nR ranks and return the owned leaves concatenated in
  # rank order, plus every rank's reported statistics.
  function decideOn(gg, problem, ad, nR, hd; partition = Oblique.mortonPartition)
    grids, world = Oblique.loopbackOctreeGrids(gg, partition(gg, nR); haloDepth = hd)
    # a decision takes no step, so a halo too shallow to march is allowed here
    integs = [runFor(grids[r], problem; checkHalo = false) for r = 1:nR]
    out    = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      lv, ow, st = Oblique._regridLeaves(integs[r].data, grids[r], integs[r], ad)
      out[r] = (lv[ow], st)
    end
    return reduce(vcat, [out[r][1] for r = 1:nR]), [out[r][2] for r = 1:nR]
  end

  function decideSerially(gg, problem, ad)
    i = runFor(gg, problem)
    Oblique.sync!(i)
    return Oblique._regridLeaves(i.data, gg, i, ad)
  end

  cases = (("uniform 2D",  2, (level = 4, maxLevel = 6), nothing),
           ("refined 2D",  2, (level = 3, maxLevel = 6),
                              (x,l) -> (x[1]-0.4)^2 + (x[2]-0.6)^2 < 0.05),
           ("jump 2D",     2, (level = 2, maxLevel = 6),
                              (x,l) -> x[1] < 0.25 && x[2] < 0.25),
           ("refined 3D",  3, (level = 2, maxLevel = 4),
                              (x,l) -> x[1] + x[2] + x[3] < 0.9))

  # One of each kind of criterion: one that normalises by a global max
  # (JumpCriterion), one that reduces nothing at all (LohnerCriterion), and one
  # that ignores the solution entirely.
  crits = (("Lohner P", L -> Oblique.LohnerCriterion(s -> view(s.V, :, L.iP),
                                                 epsilon = 0.01)),
           ("Jump rho", L -> Oblique.JumpCriterion(s -> view(s.U, :, L.irho))),
           ("Function", L -> Oblique.FunctionCriterion((x,l) -> x[1] < 0.5 ? 1.0 : 0.0)))

  @testset "the leaf set does not depend on the rank count" begin
    for (nm, D, kw, refine) in cases, (cn, mk) in crits, buf in (0, 1, 2)
      problem = problemOf(D)
      ad = Oblique.Adaptation(criterion = mk(Oblique.layout(problem.physics)), maxLevel = kw.maxLevel,
                          minLevel = 1, refineAbove = 0.35, coarsenBelow = 0.15,
                          bufferLayers = buf)

      want, ownedS, stS = decideSerially(build(D, kw, refine), problem, ad)

      @testset "$nm, $cn, buffer $buf" begin
        @test all(ownedS)                   # serial: every leaf is this rank's

        gg = build(D, kw, refine)
        for nR in (1, 2, 3, 4), hd in (1, 2)
          got, sts = decideOn(gg, problem, ad, nR, hd)
          # The Morton split is an interval of the curve, so concatenating the
          # ranks' owned leaves in rank order is already the global leaf order.
          # Nothing is sorted here: a mismatch of order would be a real one.
          @test got == want && all(st -> st == stS, sts)
        end

        # Any partitioner, once it is sibling-aligned. bisectionPartition cuts
        # the curve into pieces that are not intervals of it, so the leaves come
        # back in a different order and only the SET can be compared -- which is
        # the whole claim anyway.
        for nR in (2, 3, 4)
          got, sts = decideOn(gg, problem, ad, nR, 2;
                              partition = (g, n) -> Oblique.siblingAligned(g,
                                            Oblique.bisectionPartition(g, n)))
          @test sort(got) == sort(want) && all(st -> st == stS, sts)
        end
      end
    end
  end

  # The three collectives, shown to be load-bearing rather than assumed to be.
  # Each is a place where a rank left to its own local view would answer
  # differently, and the test says so by measuring that local view.
  @testset "what the exchanges are for" begin
    gg = build(2, (level = 3, maxLevel = 6),
               (x,l) -> (x[1]-0.4)^2 + (x[2]-0.6)^2 < 0.05)
    problem = problemOf(2)
    L = Oblique.layout(problem.physics)
    ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
                        maxLevel = 6, minLevel = 1, refineAbove = 0.35,
                        coarsenBelow = 0.15, bufferLayers = 2)
    ad1 = Oblique.Adaptation(criterion = ad.criterion, maxLevel = 6, minLevel = 1,
                         refineAbove = 0.35, coarsenBelow = 0.15, bufferLayers = 1)

    grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 4);
                                           haloDepth = 2)
    integs = [runFor(grids[r], problem) for r = 1:4]

    staleHalo = false
    ownedMoved = false
    bufferCrossed = false
    sweeps = Int[]

    Oblique.lockstep(world) do r
      g, integ = grids[r], integs[r]
      data = integ.data
      Oblique.sync!(integ)

      # 1. THE INDICATOR. A criterion reads a cell's face neighbours, and the
      #    outermost halo layer does not have all of them -- so a rank's own
      #    answer there is wrong, and one exchange is what makes it right.
      ind = zeros(Float64, g.nInteriorCells)
      Oblique.refinementIndicator!(ad.criterion, ind, data, g, integ)
      before = copy(ind)
      Oblique.exchangeHalo!(g, ind, data.ws, Oblique.SerialExec())
      any(c -> ind[c] != before[c], 1:g.nInteriorCells) && (staleHalo = true)
      any(c -> Oblique.isOwned(g, c) && ind[c] != before[c], 1:g.nInteriorCells) &&
        (ownedMoved = true)

      # 2. THE BUFFER. Two layers rather than one has to reach further, or the
      #    per-layer exchange has nothing to carry.
      f1 = Oblique._regridFlags(ind, g, ad1, data.ws)
      f2 = Oblique._regridFlags(ind, g, ad,  data.ws)
      any(c -> Oblique.isOwned(g, c) && f1[c] !== f2[c], 1:g.nInteriorCells) &&
        (bufferCrossed = true)

      # 3. 2:1 BALANCE, which terminates on globalOr: every rank leaves the loop
      #    on the same iteration or one of them is left in a collective alone.
      push!(sweeps, Oblique._regridLeaves(data, g, integ, ad)[3].nSweeps)
    end

    @test staleHalo
    @test !ownedMoved                       # an exchange never rewrites an owned cell
    @test bufferCrossed
    @test length(unique(sweeps)) == 1
  end

  # A case that exercises what the gate above only covers incidentally: a
  # criterion that coarsens a lot, so whole nodes have to be recognised on one
  # rank, and a three-level jump, so the balance runs several sweeps.
  @testset "coarsening and a graded collar" begin
    mesh() = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2, maxLevel = 6,
                            refine = (x,l) -> x[1] < 0.2 && x[2] < 0.2)
    problem = problemOf(2)
    ad = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> x[1] < 0.5 ? 1.0 : 0.0),
                        maxLevel = 6, minLevel = 0, refineAbove = 0.5,
                        coarsenBelow = 0.5, bufferLayers = 0)

    want, _, stS = decideSerially(mesh(), problem, ad)
    @test stS.nRefined > 0 && stS.nCoarsened > 0 && stS.nBalance > 0
    @test stS.nSweeps > 1                   # the fixed point really iterates

    gg = mesh()
    for nR in (2, 3, 4)
      got, sts = decideOn(gg, problem, ad, nR, 2)
      @test got == want && all(st -> st == stS, sts)
    end
  end

  # ...and the mesh a decomposed decision asks for is one the builder accepts,
  # which is the other half of "the leaf set is right": it has to be 2:1
  # balanced and Morton ordered as a WHOLE, not rank by rank.
  @testset "the decided leaf set builds" begin
    gg = build(2, (level = 3, maxLevel = 6),
               (x,l) -> (x[1]-0.4)^2 + (x[2]-0.6)^2 < 0.05)
    problem = problemOf(2)
    L = Oblique.layout(problem.physics)
    ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
                        maxLevel = 6, minLevel = 1, refineAbove = 0.35,
                        coarsenBelow = 0.15, bufferLayers = 1)

    leaves, _ = decideOn(gg, problem, ad, 3, 2)
    g = Oblique.buildOctree(Val(2), leaves, 6, gg.x0, gg.x1)
    @test g.nInteriorCells == length(leaves)
    @test Oblique.checkOctreeInvariants(g) > 0
  end

  # ------------------------------------------------------------------ gate ---
  #
  # The mesh is now REBUILT decomposed, not merely decided. The gate is
  # the sharp one and the static grids' -- an N-rank run
  # reproduces the serial one bit for bit on every owned cell -- with the mesh
  # rebuilt, the solution remapped and the cells handed to new owners several
  # times along the way. Nothing here is a tolerance.
  #
  # A regrid is compared through the DOMAIN CELL ID rather than through a cell
  # index, because after a repartition a rank's cells are not the ones it started
  # with. That the ids match at all is half the claim: the owned sets still
  # partition the same leaf set the serial run built.

  # One adaptive run serially and one on nR ranks, compared cell by cell.
  function adaptiveRun(D, kw, refine, problem, scheme, ad, tEnd, nR;
                       partition = Oblique.mortonPartition, haloDepth = nothing)
    hd = haloDepth === nothing ? Oblique.haloDepth(problem, scheme) : haloDepth
    run(g) = runFor(g, problem; scheme = scheme, callbacks = (Oblique.Regrid(ad),))

    gs = build(D, kw, refine)
    n0 = gs.nInteriorCells
    iS = run(gs)
    tS = Oblique.solve!(iS, tEnd)
    ref = Dict{Int64,Vector{Float64}}()
    for c = 1:gs.nCells
      Oblique.isOwned(gs, c) && (ref[Oblique.domainCellId(gs, c)] = iS.U[c, :])
    end

    gg = build(D, kw, refine)
    grids, world = Oblique.loopbackOctreeGrids(gg, partition(gg, nR); haloDepth = hd)
    integs = [run(g) for g in grids]
    times  = zeros(nR)
    splits = zeros(Int, nR)
    Oblique.lockstep(world) do r
      times[r] = Oblique.solve!(integs[r], tEnd)
      # A collective, and the mesh it checks is the one the regrid built.
      splits[r] = Oblique.checkOctreeInvariants(grids[r])
    end

    worst, seen, aligned = 0.0, Int64[], true
    counts = Int[]
    for (r, g) in enumerate(grids)
      n = 0
      for c = 1:g.nCells
        Oblique.isOwned(g, c) || continue
        n += 1
        id = Oblique.domainCellId(g, c)
        push!(seen, id)
        worst = max(worst, haskey(ref, id) ?
                    maximum(abs, integs[r].U[c, :] .- ref[id]) : Inf)
      end
      push!(counts, n)
    end

    return (worst = worst, nOwned = length(seen), nSerial = gs.nInteriorCells, n0 = n0,
            unique = length(unique(seen)) == length(seen),
            timeOK = all(t -> t == tS, times), counts = counts,
            splits = splits, integs = integs, grids = grids, serial = gs)
  end

  @testset "an adaptive run reproduces serial, decomposed" begin
    # Both prolongations: the piecewise-constant one is bit-exact in both
    # directions and the limited-linear one reads the old cell's whole
    # neighbourhood, which is the half that has to be computed BEFORE the cell
    # moves and on the rank that owns it.
    runs = (("MUSCLHancock + Venkatakrishnan, limited linear",
             Oblique.MUSCLHancock(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.LimitedLinear()),
            ("EulerExplicit + BarthJespersen, piecewise constant",
             Oblique.EulerExplicit(), Oblique.BarthJespersen(), Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.PiecewiseConstant()))

    for (nm, D, kw, refine) in (cases[2], cases[4]), (cn, scheme, lim, st, pro) in runs
      problem = eulerProblem(D; reconstruction = lim, gradient = st)
      L = Oblique.layout(problem.physics)
      ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
                          maxLevel = kw.maxLevel, minLevel = 2, refineAbove = 0.25,
                          coarsenBelow = 0.10, bufferLayers = 1, interval = 2,
                          prolongation = pro)
      @testset "$nm, $cn" begin
        for nR in (1, 2, 3, 4)
          res = adaptiveRun(D, kw, refine, problem, scheme, ad, 3.0e-4, nR)
          @test res.worst == 0.0                  # bit for bit, not to a tolerance
          @test res.nSerial != res.n0             # the mesh really did move
          @test res.nOwned == res.nSerial         # the pieces partition the mesh
          @test res.unique                        # ...and do not overlap
          @test res.timeOK                        # every dt came from a global min
          @test all(==(res.splits[1]), res.splits)
          @test all(i -> i.data.ws.cursor == 0 && i.data.ws.depth == 0, res.integs)

          # The load follows the mesh: an equal cut of the new curve, to within
          # the sibling groups the alignment moves -- not the split the run
          # started from, which the refinement has long since unbalanced.
          nR > 1 && @test maximum(res.counts) - minimum(res.counts) <= 1 + 2*(2^D - 1)
          for g in res.grids
            @test Oblique.nRanks(g) == nR
          end
        end
      end
    end

    # The partition the run STARTS from need not be a Morton one; the one it
    # continues with is, the repartition being an equal cut of the curve.
    @testset "a bisection start ends up on the curve" begin
      problem = problemOf(2)
      L = Oblique.layout(problem.physics)
      ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
                          maxLevel = 6, minLevel = 2, refineAbove = 0.25,
                          coarsenBelow = 0.10, bufferLayers = 1, interval = 2)
      nm, D, kw, refine = cases[2]
      for nR in (2, 3, 4)
        res = adaptiveRun(D, kw, refine, problem, Oblique.MUSCLHancock(), ad, 3.0e-4, nR;
                          partition = (g, n) -> Oblique.siblingAligned(g, Oblique.bisectionPartition(g, n)))
        @test res.worst == 0.0
        @test res.nOwned == res.nSerial && res.unique
      end
    end
  end

  # What the repartition actually did, rather than only that it left the answer
  # alone: cells changed hands, every rank agrees on the statistics, and a regrid
  # that changes nothing changes nothing on any rank.
  @testset "what the repartition moves" begin
    # A criterion with a fixed point one pass away, so that "changed" and "not
    # changed" can both be asked of the same mesh: everything below y = 1/4 to
    # maxLevel and nothing else, which from a uniform level 4 is one pass.
    #
    # Below y rather than left of x, and that is not arbitrary: a refinement
    # SYMMETRIC about the median of the curve moves no cells at all on two ranks,
    # the cut landing on the same cell it did before. A region at the START of the
    # curve pushes every later cell along it and so moves cells on any rank count,
    # which is what this testset is here to watch.
    nm, D, kw, refine = cases[1]
    problem = problemOf(D)
    ad = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> x[2] < 0.25 ? 1.0 : 0.0),
                        maxLevel = 5, minLevel = 4, refineAbove = 0.5,
                        coarsenBelow = 0.5, bufferLayers = 0)

    for nR in (2, 3, 4)
      gg = build(D, kw, refine)
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR);
                                             haloDepth = Oblique.haloDepth(problem, Oblique.MUSCLHancock()))
      integs = [runFor(g, problem) for g in grids]
      stats = Vector{Any}(undef, nR)
      Oblique.lockstep(world) do r
        Oblique.sync!(integs[r])
        stats[r] = Oblique.regrid!(integs[r], ad)
      end

      # Every field of the report is a global count, so every rank reports the
      # same one -- nMoved included, being a sum of integers and therefore exact.
      @test all(s -> s == stats[1], stats)
      @test stats[1].changed && stats[1].nMoved > 0
      @test stats[1].nCells == sum(count(c -> Oblique.isOwned(g, c), 1:g.nInteriorCells)
                                   for g in grids)
      # The whole mesh, not this rank's share -- and the pieces still tile it.
      @test all(g -> g.nInteriorCells < stats[1].nCells, grids)

      # A second regrid, with nothing left to ask for, is the no-op branch: every
      # rank has to take it together (globalAnd) and it must leave both the mesh
      # and the solution exactly as they are.
      before = [copy(i.U) for i in integs]
      again  = Vector{Any}(undef, nR)
      Oblique.lockstep(world) do r
        again[r] = Oblique.regrid!(integs[r], ad)
      end
      @test all(s -> s == again[1], again)
      @test !again[1].changed && again[1].nMoved == 0
      @test all(r -> integs[r].U == before[r], 1:nR)
    end
  end

  # The two exact properties the tree rests on, through a repartition:
  # a uniform state must survive it bit for bit (freestream preservation),
  # and the conserved total must not move beyond round-off. The first is
  # the sharper statement -- it says the remap invented nothing anywhere,
  # including in the cells that changed rank.
  @testset "freestream and conservation through a repartition" begin
    nm, D, kw, refine = cases[2]
    problem = problemOf(D)
    L = Oblique.layout(problem.physics)

    for pro in (Oblique.LimitedLinear(), Oblique.PiecewiseConstant()), nR in (2, 3, 4)
      ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
                          maxLevel = kw.maxLevel, minLevel = 2, refineAbove = 0.25,
                          coarsenBelow = 0.10, bufferLayers = 1, prolongation = pro)
      gg = build(D, kw, refine)
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR);
                                             haloDepth = Oblique.haloDepth(problem, Oblique.MUSCLHancock()))
      integs = [runFor(g, problem) for g in grids]

      # A uniform state, and a mesh decision driven by something other than it:
      # a Lohner indicator on a constant field asks for nothing at all.
      for (r, g) in enumerate(grids), c = 1:g.nCells
        integs[r].U[c, L.irho]     = 1.2
        integs[r].U[c, L.irhou[1]] = 1.2 * 30.0
        for d = 2:D; integs[r].U[c, L.irhou[d]] = 0.0; end
        integs[r].U[c, L.irhoEt]   = 1.2 * (problem.physics.thermo.Cv*300.0 + 0.5*30.0^2)
      end
      adF = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> x[1] < 0.5 ? 1.0 : 0.0),
                           maxLevel = kw.maxLevel, minLevel = 2, refineAbove = 0.5,
                           coarsenBelow = 0.5, bufferLayers = 0, prolongation = pro)

      worst = zeros(nR)
      mass  = zeros(nR)
      Oblique.lockstep(world) do r
        Oblique.sync!(integs[r])
        m0 = Oblique.reduceSum(grids[r], integs[r].U .* [Oblique.cellVolume(grids[r], c)
                                                     for c = 1:grids[r].nCells], L.irho)
        Oblique.regrid!(integs[r], adF)
        g, d = grids[r], integs[r]
        m1 = Oblique.reduceSum(g, d.U .* [Oblique.cellVolume(g, c) for c = 1:g.nCells], L.irho)
        w = 0.0
        for c = 1:g.nCells
          Oblique.isOwned(g, c) || continue
          w = max(w, abs(d.U[c, L.irho] - 1.2), abs(d.U[c, L.irhou[1]] - 1.2*30.0))
        end
        worst[r] = w
        mass[r]  = abs(m1 - m0) / m0
      end

      @test maximum(worst) == 0.0             # exactly, not to a tolerance
      @test maximum(mass)  < 1.0e-14
    end
  end
end

# ---------------------------------------------------------------------------
# A periodic tree: the cells across a periodic side are copies of
# the leaves they mirror, moved by the root box, which the halo exchange fills
# on any rank count, one included. A uniform periodic tree is the periodic
# box's one-rank piece to round-off; an adaptive one following a pulse across
# its side stays 2:1 balanced across it, and 2 and 3 ranks reproduce the serial
# run bit for bit through regrids that repartition; a body reaching the
# periodic halo is refused; and a periodic run continues from a restart bit
# for bit.
@asfunction @testset "A periodic tree" begin
  problem = eulerProblem(2; reconstruction = Oblique.BarthJespersen())
  physics = problem.physics
  pulse(x) = exp(-((x[1] - 0.9)^2 + (x[2] - 0.5)^2) / 0.005)
  function start(grid; callbacks = ())
    for (k, gr) in grid.boundaryGroup
      gr.boundaryCondition isa Oblique.UndefBoundaryCondition && Oblique.setBC!(grid, k, Oblique.SlipWall())
    end
    integ = testRun(problem, Oblique.MUSCLHancock(), grid; wsCells = 400, callbacks = callbacks)
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2 * (1 + 0.5 * pulse(x)), [150.0, -20.0],
                                     1.0e5 / (287.0 * 1.2), Float64[])
    end
    Oblique.sync!(integ)
    return integ
  end
  byId(integ) = Dict(Oblique.domainCellId(integ.grid, c) => integ.U[c, :] for c in Oblique.ownedCells(integ.grid))

  @testset "a uniform tree is the periodic box" begin
    for per in ((true, true), (true, false))
      tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, periodic = per)
      box  = Oblique.partitionedGrid(Oblique.CartesianDecomposition([8, 8], [0.0, 0.0], [1.0, 1.0];
                                   nRanks = 1, periodic = per, haloDepth = 2), 0)
      @test [h.rank for h in tree.partition.neighbour] == [0]
      @test Oblique._nRootLeaves(tree) == 64
      @test count(==(Oblique.HALO), tree.cellType) == count(==(Oblique.HALO), box.cellType)
      @test all(tree.boundaryGroup[s].nf == 0 && tree.boundaryGroup[s].boundaryCondition isa Oblique.Periodic
                for s in (per[2] ? (:left, :right, :bottom, :top) : (:left, :right)))
      roots = Set(Oblique.domainCellId(tree, c) for c = 1:64)
      @test all(Oblique.domainCellId(tree, c) in roots for c = 65:tree.nInteriorCells)
      @test Oblique.checkOctreeInvariants(tree) == 0
      a, b = start(tree), start(box)
      for _ = 1:10
        Oblique.step!(a, Inf); Oblique.step!(b, Inf)
      end
      Oblique.sync!(a); Oblique.sync!(b)
      @test isapprox(a.t, b.t; rtol = 1.0e-14)
      key(g, c) = Tuple(round.(Int, 16 .* Oblique.cellCentroid(g, c)))
      bc = Dict(key(box, c) => c for c in Oblique.ownedCells(box))
      @test maximum(abs(a.U[c, k] - b.U[bc[key(tree, c)], k]) / maximum(abs.(b.U[:, k]))
                    for c in Oblique.ownedCells(tree), k = 1:4) <= 1.0e-14
    end
  end

  # the mesh follows the pulse across the side at x = 1 = 0, serial and on ranks
  adapt = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.U, :, 1)), minLevel = 3,
                         maxLevel = 5, refineAbove = 0.04, coarsenBelow = 0.01, interval = 1)
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5, periodic = (true, true),
                          refine = (x, l) -> pulse(x) > 0.2)
  march!(integ) = for _ = 1:10
    Oblique.step!(integ, Inf)
    Oblique.regrid!(integ, adapt)
  end
  serial = start(tree())
  march!(serial)
  Oblique.sync!(serial)
  ref = byId(serial)
  g   = serial.grid
  @test Oblique.checkOctreeInvariants(g) > 0
  @test any(Oblique.cellCentroid(g, c)[1] < 0.1 && g.cellLevel[c] == 5 for c in Oblique.ownedCells(g))
  for nR in (2, 3)
    @testset "adaptive, $nR ranks" begin
      t1 = tree()
      grids, world = Oblique.loopbackOctreeGrids(t1, Oblique.mortonPartition(t1, nR); haloDepth = 2)
      integs = Vector{Any}(undef, nR)
      Oblique.lockstep(world) do r
        integs[r] = start(grids[r])
        march!(integs[r])
        Oblique.sync!(integs[r])
        Oblique.checkOctreeInvariants(integs[r].grid)
      end
      @test all(ig.t == serial.t for ig in integs)
      @test sum(length(Oblique.ownedCells(ig.grid)) for ig in integs) == length(ref)
      @test all(ig.U[c, :] == ref[Oblique.domainCellId(ig.grid, c)]
                for ig in integs for c in Oblique.ownedCells(ig.grid))
    end
  end

  # 2:1 balance holds across a periodic side: cells refined to level 5 against
  # x = 1 bring every cell touching x = 0 to level 4, in the constructor.
  edge = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 2, maxLevel = 5, periodic = (true, false),
                        refine = (x, l) -> x[1] > 0.8)
  @test Oblique.checkOctreeInvariants(edge) > 0
  atZero = [edge.cellLevel[c] for c = 1:Oblique._nRootLeaves(edge) if Oblique.cellCentroid(edge, c)[1] < 1 / 16]
  @test !isempty(atZero) && all(==(4), atZero)

  # a body kept clear of the periodic halo embeds; one reaching it is refused
  body = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, periodic = (true, false))
  @test Oblique.embedBoundary!(body, Oblique.Sphere([0.5, 0.5], 0.2); names = :cyl) === body
  near = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, periodic = (true, false))
  @test occursin("reaches the halo across a periodic side",
                 sprint(showerror, try Oblique.embedBoundary!(near, Oblique.Sphere([0.97, 0.5], 0.1);
                                                          names = :cyl); "" catch e; e end))

  # stopped, written, rebuilt from its keys and continued: the uninterrupted run
  mktempdir() do dir
    half = start(tree())
    for _ = 1:5
      Oblique.step!(half, Inf)
      Oblique.regrid!(half, adapt)
    end
    Oblique.writeRestart(half, dir)
    n = Oblique.latestRestartStep(dir)
    g2 = Oblique.restartGrid(dir, n)
    @test any(g2.periodic) && [h.rank for h in g2.partition.neighbour] == [0]
    cont = start(g2)
    Oblique.readRestart!(cont, dir, n)
    for _ = 1:5
      Oblique.step!(cont, Inf)
      Oblique.regrid!(cont, adapt)
    end
    Oblique.sync!(cont)
    @test cont.t == serial.t
    @test byId(cont) == ref
  end
end
