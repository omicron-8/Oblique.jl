# Communicators, partitions, the halo exchange, and decomposed runs on the
# static grids against serial.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
@asfunction @testset "Communicator" begin
  c = Oblique.SerialComm()
  @test Oblique.nRanks(c) == 1
  @test Oblique.myRank(c) == 0

  # every collective is the identity for one rank
  @test Oblique.globalMin(c, 3.5) == 3.5
  @test Oblique.globalMax(c, 3.5) == 3.5
  @test Oblique.globalSum(c, 3.5) == 3.5
  @test Oblique.globalAnd(c, true) == true
  @test Oblique.globalOr(c, false) == false
  @test Oblique.barrier(c) === nothing

  # and they are reachable through a grid, which is how the solver calls them
  for grid in (Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0]), smallUnstruct(4, 3))
    @test Oblique.communicator(grid) isa Oblique.SerialComm
    @test Oblique.nRanks(grid) == 1
    @test Oblique.myRank(grid) == 0
    @test Oblique.globalMin(grid, 2.0) == 2.0
    @test Oblique.globalMax(grid, 2.0) == 2.0
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Collective failure reporting" begin
  f0 = Oblique.SolverFailure()
  @test Oblique.succeeded(f0)
  @test f0.count == 0

  f1 = Oblique.recordFailure(f0, Oblique.NEGATIVE_PRESSURE, 17, -3.5)
  @test !Oblique.succeeded(f1)
  @test f1.cell == 17 && f1.value == -3.5 && f1.count == 1

  # a later failure is counted but does not displace the reported one
  f2 = Oblique.recordFailure(f1, Oblique.NEGATIVE_PRESSURE, 42, -1.0)
  @test f2.cell == 17 && f2.count == 2

  # an earlier one does, so the report does not depend on how the loop was split
  f3 = Oblique.recordFailure(f2, Oblique.NEGATIVE_PRESSURE, 5, -9.0)
  @test f3.cell == 5 && f3.count == 3

  @test occursin("negative pressure", Oblique.describeFailure(f3))
  @test occursin("17", Oblique.describeFailure(f1))
  @test Oblique.describeFailure(f0) == "no failure"

  # recording must not allocate: it happens inside per-cell loops
  function sweep(n)
    f = Oblique.SolverFailure()
    for c = 1:n
      if c % 3 == 0
        f = Oblique.recordFailure(f, Oblique.NEGATIVE_DENSITY, c, -1.0 * c)
      end
    end
    return f
  end
  sweep(10)
  @test allocOf(() -> sweep(10_000)) == 0
  @test sweep(9).count == 3

  # checkFailure is the only thing that raises, and it is a no-op when clean
  grid = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  @test Oblique.checkFailure(grid, f0) === nothing
  err = try; Oblique.checkFailure(grid, f3, "the time step"); nothing
        catch e; e end
  @test err isa ErrorException
  @test occursin("the time step", err.msg)
  @test occursin("negative pressure", err.msg)
  @test occursin("3 cells affected", err.msg)

  # and the solver reaches it: a negative-pressure state must be reported this
  # way rather than raised from inside the cell loop
  s = shockTube(scheme = Oblique.EulerExplicit(), flux = Oblique.RoeFlux(),
                reconstruction = Oblique.Minmod(), dim = 1, nSteps = 1)
  integ, sg = s.integ, s.integ.grid
  physics, exec = integ.physics, Oblique.SerialExec()
  integ.U[6, Oblique.layout(physics).irhoEt] = -1.0e6      # wreck one cell's total energy
  Oblique.updatePrimitives!(physics, integ.U, integ.V, Oblique.notGhostMask(sg), exec)

  dt, fail = Oblique.getTimeStep(physics, integ.U, integ.V, Oblique.gridView(sg), Oblique.ownedMask(sg),
                             integ.control.fraction, exec)
  @test !Oblique.succeeded(fail)
  @test fail.cell == 6                       # the loop kept going and reported it
  @test isfinite(dt)                         # other cells were still scanned

  err2 = try; Oblique.checkFailure(sg, fail, "the time step"); nothing
         catch e; e end
  @test err2 isa ErrorException
  @test occursin("cell 6", err2.msg)
end

# ---------------------------------------------------------------------------
# A state driven to a negative pressure fails on every rank together: its sound
# speed is NaN, as a device's square root gives it, and the step's collective
# check reports the pressure on the rank holding the cell and the failure on
# the other. The host's square root raised a 'DomainError' on the rank
# holding the cell, here in the ghost of the 'Inlet' beside it, and left the
# other rank waiting in the step's collective, which under MPI is a hang.
@asfunction @testset "A negative pressure fails every rank together" begin
  problem = eulerProblem(2)
  scheme  = Oblique.SSPRK2()
  dec = Oblique.CartesianDecomposition([16, 8], [0.0, 0.0], [1.0, 1.0]; nRanks = 2, procs = (2, 1),
                                   haloDepth = Oblique.haloDepth(problem, scheme))
  grids, world = Oblique.loopbackGrids(dec)
  errs = fill("", 2)
  Oblique.lockstep(world) do r
    g = grids[r]
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k === :left ? Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [50.0, 0.0]) :
                       k === :right ? Oblique.Outlet(pressure = 1.0e5) : Oblique.SlipWall())
    end
    integ = testRun(problem, scheme, g; wsCells = 120)
    L = Oblique.layout(integ.physics)
    for c = 1:g.nCells
      Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, 1.2, [50.0, 0.0], 1.0e5 / (1.2 * TEST_GAS.R), Float64[])
    end
    if r == 1
      own = Oblique.ownedCells(g)
      c = own[argmin([Oblique.cellCentroid(g, c)[1] + 1e-3 * Oblique.cellCentroid(g, c)[2] for c in own])]
      integ.U[c, L.irhoEt] = -1.0e6
    end
    errs[r] = try
      Oblique.sync!(integ)
      Oblique.step!(integ)
      "stepped"
    catch e
      sprint(showerror, e)
    end
  end
  @test all(e -> occursin("Solver failure in the time step", e), errs)
  @test occursin("negative pressure", errs[1]) && occursin("another rank", errs[2])
end

# ---------------------------------------------------------------------------
@asfunction @testset "Partition" begin
  for (nm, grid) in (("Cartesian", Oblique.CartesianGrid([6,5], [0.0,0.0], [1.0,1.0])),
                     ("Unstruct",  smallUnstruct(5, 4)))
    @testset "$nm" begin
      p = grid.partition

      # a grid nobody has decomposed is a one-rank run that owns everything
      @test p.rank == 0
      @test p.nRanks == 1
      @test p.haloDepth == 0
      @test isempty(p.neighbour)
      @test !Oblique.isDecomposed(grid)
      @test !Oblique.isDecomposed(p)
      @test Oblique.haloSendCount(p) == 0
      @test Oblique.haloRecvCount(p) == 0

      # the communicator is now reached through the partition, and the serial
      # collectives must still be the identity
      @test Oblique.communicator(grid) isa Oblique.SerialComm
      @test Oblique.nRanks(grid) == 1
      @test Oblique.globalMin(grid, 2.0) == 2.0

      # Every cell has an entry, but a global id names a cell of the DOMAIN:
      # a ghost cell is a boundary-condition slot, not a cell, and gets -1.
      # This is not the same thing as mortonId, which is a local ordering key
      # over this grid's own padded index space.
      @test length(p.globalCell) == grid.nCells
      for c = 1:grid.nCells
        @test Oblique.globalCellId(grid, c) == Oblique.domainCellId(grid, c)
        @test Oblique.isGhost(grid, c) == (Oblique.globalCellId(grid, c) == -1)
      end
      # a global identifier is worthless if it is not unique
      real = [id for (c, id) in enumerate(p.globalCell) if Oblique.isNotGhost(grid, c)]
      @test length(unique(real)) == length(real)
      @test length(real) == count(c -> Oblique.isNotGhost(grid, c), 1:grid.nCells)
    end
  end

  # the blocked constructor rewrites cellType and the boundary groups; the
  # partition must survive that, since global identity does not depend on
  # whether a cell is blocked
  markers = fill(:none, 8, 8)
  markers[1, :] .= :wall; markers[end, :] .= :wall
  markers[:, 1] .= :wall; markers[:, end] .= :wall
  bgrid, _ = Oblique.CartesianGridBlocked([8,8], [0.0,0.0], [1.0,1.0], markers)
  @test length(bgrid.partition.globalCell) == bgrid.nCells
  @test Oblique.communicator(bgrid) isa Oblique.SerialComm
  @test !Oblique.isDecomposed(bgrid)

  @testset "HaloNeighbour" begin
    n = Oblique.HaloNeighbour(3)
    @test n.rank == 3
    @test Oblique.nSend(n) == 0 && Oblique.nRecv(n) == 0

    # send and recv lists are matched pairwise, so the counts a rank exchanges
    # with one neighbour need not be equal, but each list is its own order
    m = Oblique.HaloNeighbour(1, [4, 5, 6], [11, 12, 13])
    @test Oblique.nSend(m) == 3 && Oblique.nRecv(m) == 3

    part = Oblique.Partition(Oblique.SerialComm(), 0, 2, [m, Oblique.HaloNeighbour(2, [7], [14])],
                         2, Int64[])
    @test Oblique.isDecomposed(part)
    @test Oblique.haloSendCount(part) == 4
    @test Oblique.haloRecvCount(part) == 4
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Cartesian decomposition" begin

  @testset "splitRange and rank numbering" begin
    # an uneven split gives the remainder to the first pieces, and the pieces
    # must tile the range exactly
    for (n, p) in ((12,4), (13,4), (10,3), (7,7), (5,1))
      los = [Oblique.splitRange(n, p, i)[1] for i = 0:p-1]
      his = [Oblique.splitRange(n, p, i)[2] for i = 0:p-1]
      @test los[1] == 1 && his[end] == n
      @test all(los[i+1] == his[i] + 1 for i = 1:p-1)
      @test maximum(his .- los) - minimum(his .- los) <= 1     # balanced
    end

    dec = Oblique.CartesianDecomposition([12,12], [0.0,0.0], [1.0,1.0]; nRanks=6, haloDepth=1)
    @test prod(dec.procs) == 6
    for r = 0:5
      @test Oblique.rankOfCoords(dec, Oblique.rankCoords(dec, r)) == r
    end
  end

  # A one-rank decomposition must reproduce the plain constructor exactly.
  # This is what allows a one-rank parallel run to be compared bit for bit
  # against a serial one.
  @testset "one rank reproduces the plain constructor" begin
    for (N, x0, x1) in (([10,8], [0.0,0.0], [1.0,0.8]), ([16], [0.0], [2.0]))
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks=1, haloDepth=2)
      gp  = Oblique.partitionedGrid(dec, 0)
      g0  = Oblique.CartesianGrid(N, x0, x1)
      for f in fieldnames(typeof(g0.mesh))
        f in (:patches, :halo) && continue         # compared by content below
        @test getfield(gp.mesh, f) == getfield(g0.mesh, f)
      end
      @test (gp.halo.sendCells, gp.halo.recvCells) == (g0.halo.sendCells, g0.halo.recvCells)
      for (name, g) in g0.boundaryGroup
        p = gp.boundaryGroup[name]
        @test (p.bcell, p.gcell, p.bface, p.normalDirection, p.dx, p.ghostRep) ==
              (g.bcell, g.gcell, g.bface, g.normalDirection, g.dx, g.ghostRep)
      end
      @test sort(collect(keys(gp.boundaryGroup))) == sort(collect(keys(g0.boundaryGroup)))
      @test count(c -> Oblique.isOwned(gp, c), 1:gp.nCells) == prod(N)
      @test !any(gp.cellType[c] == Oblique.HALO for c = 1:gp.nCells)
    end
  end

  # Bit-for-bit decomposition rests on this: a partitioned grid's geometry must
  # be bit-identical to the serial grid's, not merely close. It is not automatic
  # - the local box gives (x1Loc-x0Loc)/nLoc, which differs from (x1-x0)/N in
  # the last bit, and every derived quantity inherits that. S_ijkOffset plus the
  # global x0/dx is what makes the accessors evaluate the same expression on the
  # same operands.
  @testset "partitioned geometry is bit-identical to serial" begin
    for (N, x0, x1, nR, hd) in (([12,12], [0.0,0.0], [1.0,1.0], 4, 2),
                                ([13,11], [0.0,0.0], [1.3,1.1], 6, 2),
                                ([20],    [0.0],     [1.0],     3, 2))
      gs  = Oblique.CartesianGrid(N, x0, x1)
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks=nR, haloDepth=hd)

      ref = Dict{Int64,Int}()
      for c = 1:gs.nCells
        Oblique.isNotGhost(gs, c) && (ref[Oblique.globalCellId(gs, c)] = c)
      end

      for r = 0:nR-1
        gp = Oblique.partitionedGrid(dec, r)
        @test gp.C_dx         == gs.C_dx           # exactly, not approximately
        @test gp.C_faceArea   == gs.C_faceArea
        @test gp.C_cellVolume == gs.C_cellVolume

        for c = 1:gp.nCells
          Oblique.isNotGhost(gp, c) || continue
          cs = ref[Oblique.globalCellId(gp, c)]
          @test Oblique.cellCentroid(gp, c) == Oblique.cellCentroid(gs, cs)
          @test Oblique.cellVolume(gp, c)   == Oblique.cellVolume(gs, cs)
        end
      end
    end
  end

  @testset "decomposition invariants" begin
    cases = (([10,8],  [0.0,0.0],     [1.0,0.8],     2, 2),
             ([12,12], [0.0,0.0],     [1.0,1.0],     4, 2),
             ([12,12], [0.0,0.0],     [1.0,1.0],     4, 1),
             ([13,11], [0.0,0.0],     [1.3,1.1],     6, 2),   # uneven split
             ([20],    [0.0],         [1.0],         3, 2),
             ([8,6,4], [0.0,0.0,0.0], [1.0,1.0,1.0], 8, 1))

    for (N, x0, x1, nR, hd) in cases
      @testset "$(Tuple(N)) on $nR ranks, halo $hd" begin
        dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks=nR, haloDepth=hd)
        gs  = [Oblique.partitionedGrid(dec, r) for r = 0:nR-1]

        # every global cell owned by exactly one rank, and all of them covered
        owners = Dict{Int64,Int}()
        for (r, g) in enumerate(gs), c = 1:g.nCells
          if Oblique.isOwned(g, c)
            id = Oblique.globalCellId(g, c)
            @test !haskey(owners, id)          # no cell owned twice
            owners[id] = r-1
          end
        end
        @test length(owners) == prod(N)

        for (r, g) in enumerate(gs)
          # halo cells are exactly what the neighbours send, each once
          halo = Set(c for c = 1:g.nCells if g.cellType[c] == Oblique.HALO)
          got  = Int64[]
          for n in g.partition.neighbour; append!(got, n.recvCells); end
          @test length(got) == length(unique(got))
          @test Set(got) == halo

          # the pair of lists must describe the same cells in the same order,
          # or a pack on one side lands in the wrong place on the other
          for n in g.partition.neighbour
            back = filter(m -> m.rank == r-1, gs[n.rank+1].partition.neighbour)
            @test length(back) == 1
            @test [Oblique.globalCellId(g, c) for c in n.recvCells] ==
                  [Oblique.globalCellId(gs[n.rank+1], c) for c in back[1].sendCells]
          end

          # a partition seam must never look like a physical boundary to an
          # owned cell -- that is the whole reason the local grid is built on
          # the grown box
          for nm in keys(g.boundaryGroup)
            startswith(String(nm), "interface_") || continue
            grp = g.boundaryGroup[nm]
            for ib = 1:grp.nf
              @test !Oblique.isOwned(g, grp.bcell[ib])
            end
          end

          # the named sides still exist on every rank, empty where the rank has
          # no such physical boundary, so driver code can apply a BC blindly
          for nm in (:left, :right, :bottom, :top)
            length(N) >= 2 || continue
            @test haskey(g.boundaryGroup, nm)
          end
        end
      end
    end
  end

  @testset "rejects impossible decompositions" begin
    @test_throws ErrorException Oblique.CartesianDecomposition([4,4], [0.0,0.0], [1.0,1.0];
                                                           nRanks=4, procs=[3,2], haloDepth=1)
    @test_throws ErrorException Oblique.CartesianDecomposition([2,2], [0.0,0.0], [1.0,1.0];
                                                           nRanks=9, haloDepth=1)
    dec = Oblique.CartesianDecomposition([8,8], [0.0,0.0], [1.0,1.0]; nRanks=4, haloDepth=1)
    @test_throws ErrorException Oblique.partitionedGrid(dec, 4)
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Halo exchange" begin

  @testset "undecomposed grid: no-op, no allocation" begin
    grid = Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0])
    ws   = Oblique.Workspace(10_000)
    A    = rand(grid.nCells, 3)
    B    = copy(A)
    Oblique.exchangeHalo!(grid, A, ws, Oblique.SerialExec())      # warm up
    @test A == B
    @test allocOf(() -> Oblique.exchangeHalo!(grid, A, ws, Oblique.SerialExec())) == 0
    @test ws.cursor == 0 && ws.depth == 0
  end

  @testset "a partition with neighbours but no transport is an error" begin
    # SerialComm cannot move anything; saying so beats silently doing nothing
    grid = Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0])
    grid.partition.neighbour = [Oblique.HaloNeighbour(1, [3], [4])]
    ws = Oblique.Workspace(1000)
    @test_throws ErrorException Oblique.exchangeHalo!(grid, zeros(grid.nCells, 2), ws,
                                                  Oblique.SerialExec())
  end

  # Give every cell a value that identifies it uniquely and globally. A halo
  # cell holding the right number can then only have come from the right owner:
  # a swapped pair, a reversed list or an off-by-one all show up.
  stamp(id, k) = 1000.0*id + 0.5*k

  cases = (([10,8],  [0.0,0.0],     [1.0,0.8],     2, 2),
           ([12,12], [0.0,0.0],     [1.0,1.0],     4, 2),
           ([12,12], [0.0,0.0],     [1.0,1.0],     4, 1),
           ([13,11], [0.0,0.0],     [1.3,1.1],     6, 2),   # uneven split
           ([20],    [0.0],         [1.0],         3, 2),
           ([8,6,4], [0.0,0.0,0.0], [1.0,1.0,1.0], 8, 1))

  for (N, x0, x1, nR, hd) in cases
    @testset "$(Tuple(N)) on $nR ranks, halo $hd" begin
      nv  = 3
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks=nR, haloDepth=hd)
      grids, world = Oblique.loopbackGrids(dec)

      arrays = [zeros(g.nCells, nv) for g in grids]
      wss    = [Oblique.Workspace(200_000) for _ in grids]
      for (r, g) in enumerate(grids), c = 1:g.nCells, k = 1:nv
        arrays[r][c,k] = Oblique.isOwned(g, c) ? stamp(Oblique.globalCellId(g,c), k) : -999.0
      end

      Oblique.exchangeAll!(grids, world, arrays, wss)

      nHalo = 0
      for (r, g) in enumerate(grids), c = 1:g.nCells
        if g.cellType[c] == Oblique.HALO
          nHalo += 1
          for k = 1:nv
            @test arrays[r][c,k] == stamp(Oblique.globalCellId(g,c), k)
          end
        elseif Oblique.isOwned(g, c)
          # the exchange must not touch what this rank owns
          for k = 1:nv
            @test arrays[r][c,k] == stamp(Oblique.globalCellId(g,c), k)
          end
        end
      end
      @test nHalo > 0                      # the case would be vacuous otherwise

      # every buffer taken from the arena was given back
      @test all(w.cursor == 0 for w in wss)
      @test all(w.depth  == 0 for w in wss)
    end
  end
end

# ---------------------------------------------------------------------------
# A periodic box on one rank is its own neighbour: SerialComm copies each send
# list to its receive list, the empty periodic sides say 'Periodic', and a
# factorised solve folds the halo the rank owns onto its cells. Before the
# fold, 'DirectLU' solved with the halo held at zero, off by 135 on an
# amplitude of 9.2.
@asfunction @testset "A one-rank periodic box is its own neighbour" begin
  N, x0, x1 = [8, 6], [0.0, 0.0], [1.0, 1.0]
  model   = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
  problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
  function diffusion(grid, solver)
    for (k, gr) in grid.boundaryGroup
      grid.bcs[gr.index] isa Oblique.UndefBoundaryCondition && Oblique.setBC!(grid, k, Oblique.Zerograd())
    end
    integ = testRun(problem, Oblique.ImplicitEuler(solver), grid; fo = 50.0, endPolicy = Oblique.LandOnEnd())
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      integ.U[c, 1] = 300.0 + 20.0 * sin(2pi * x[1]) * cos(2pi * x[2])
    end
    Oblique.sync!(integ)
    for n = 1:4
      Oblique.step!(integ, n * 2.0e-3)
    end
    return Dict(Oblique.globalCellId(grid, c) => integ.U[c, 1] for c in Oblique.ownedCells(grid))
  end
  oneRank(per) = Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = 1, periodic = per,
                                                                haloDepth = 2), 0)
  for per in ((true, true), (true, false))
    g = oneRank(per)
    @test g.partition.comm isa Oblique.SerialComm && length(g.partition.neighbour) == 1
    sides = per[2] ? (:left, :right, :bottom, :top) : (:left, :right)
    @test all(g.boundaryGroup[s].nf == 0 && g.boundaryGroup[s].boundaryCondition isa Oblique.Periodic
              for s in sides)
    A = [Oblique.isOwned(g, c) ? 1000.0 * Oblique.globalCellId(g, c) + k : -1.0 for c = 1:g.nCells, k = 1:2]
    Oblique.exchangeHalo!(g, A, Oblique.Workspace(1000), Oblique.SerialExec())
    @test count(==(Oblique.HALO), g.cellType) > 0
    @test all(A[c, k] == 1000.0 * Oblique.globalCellId(g, c) + k
              for c = 1:g.nCells, k = 1:2 if g.cellType[c] == Oblique.HALO)

    for solver in (Oblique.DirectLU(), Oblique.BlockLU(), Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-13))
      serial = diffusion(Oblique.CartesianGrid(N, x0, x1; periodic = per), solver)
      one    = diffusion(oneRank(per), solver)
      @test maximum(abs(one[k] - serial[k]) for k in keys(serial)) <=
            1.0e-12 * maximum(abs, values(serial))
    end
  end
end

# ---------------------------------------------------------------------------
# A pass's cells shared across ranks. The plan pairs the ranks above the mean
# with those below in rank order, no rank both sending and receiving, and
# leaves every rank at the mean; nothing within the tolerance or on one rank.
# A sending rank keeps its first owned cells and sends its last; a balanced
# run, or 'KeepCells', moves nothing; rows sent across arrive in rank order
# and come back as they went.
@asfunction @testset "Sharing a pass's cells across ranks" begin
  @test Oblique.sharingPlan([10, 1, 1, 0], 0.05) == [(0, 1, 2.0), (0, 2, 2.0), (0, 3, 3.0)]
  @test Oblique.sharingPlan([5, 1, 5, 1], 0.0) == [(0, 1, 2.0), (2, 3, 2.0)]
  @test isempty(Oblique.sharingPlan([100, 104, 98, 98], 0.05))
  @test !isempty(Oblique.sharingPlan([100, 104, 98, 98], 0.03))
  @test isempty(Oblique.sharingPlan([7], 0.0))
  @test isempty(Oblique.sharingPlan([3, 3, 3], 0.0))
  loads = [17, 3, 9, 1, 12, 0, 8]
  plan  = Oblique.sharingPlan(loads, 0.0)
  @test isempty(intersect(Set(p[1] for p in plan), Set(p[2] for p in plan)))
  @test all(0:length(loads)-1) do r
    moved = sum((p[3] for p in plan if p[2] == r); init = 0.0) - sum((p[3] for p in plan if p[1] == r); init = 0.0)
    isapprox(loads[r + 1] + moved, sum(loads) / length(loads); atol = 1e-12)
  end
  @test Oblique.ShareCells().tolerance == 0.05
  @test_throws ErrorException Oblique.ShareCells(tolerance = -0.1)

  serial = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  @test Oblique.shareCells(Oblique.ShareCells(tolerance = 0.0), serial, rand(serial.nCells)) === nothing

  dec = Oblique.CartesianDecomposition([8, 4], [0.0, 0.0], [1.0, 1.0]; nRanks = 2, procs = (2, 1), haloDepth = 1)
  grids, world = Oblique.loopbackGrids(dec)
  shares, even, rows = Vector{Any}(undef, 2), Vector{Any}(undef, 2), Vector{Any}(undef, 2)
  Oblique.lockstep(world) do r
    g = grids[r]
    shares[r] = Oblique.shareCells(Oblique.ShareCells(), g, fill(r == 1 ? 4.0 : 1.0, g.nCells))
    even[r]   = Oblique.shareCells(Oblique.ShareCells(), g, fill(2.0, g.nCells))
    # Rank r - 1 sends r values to rank 0 and 3 - r to rank 1, each naming its
    # sender, its receiver and its place, the counts first, as a share sends them,
    # and the values back where they came from.
    comm   = Oblique.communicator(g)
    counts = [r, 3 - r]
    sent   = [100.0 * r + 10.0 * d + i for d = 1:2 for i = 1:counts[d]]
    from   = zeros(Int, 2)
    Oblique.allToAll!(comm, from, [1, 1], counts, [1, 1])
    got    = zeros(sum(from))
    Oblique.allToAll!(comm, got, from, sent, counts)
    back   = zeros(length(sent))
    Oblique.allToAll!(comm, back, counts, got, from)
    rows[r] = (got = got, from = from, back = back == sent)
  end
  owned = [Oblique.ownedCells(g) for g in grids]
  # 64 and 16 against a mean of 40: rank 0 sends six cells of 4 to rank 1.
  @test shares[1].last == owned[1][10] && shares[1].nKept == 10 && shares[1].sent[2] == reverse(owned[1][11:16]) &&
        isempty(shares[1].sent[1])
  @test shares[2].last == owned[2][end] && shares[2].nKept == length(owned[2]) && all(isempty, shares[2].sent)
  # The kept cells' order is every cell to the last kept, the loop skipping the
  # cells a rank does not own.
  @test Oblique.cellOrder(grids[1], shares[1], zeros(grids[1].nCells), Oblique.SerialExec(), 9) == 1:owned[1][10]
  @test all(isnothing, even)
  @test Oblique.shareCells(Oblique.KeepCells(), grids[1], fill(4.0, grids[1].nCells)) === nothing
  @test rows[1].got == [111.0, 211.0, 212.0] && rows[1].from == [1, 2]
  @test rows[2].got == [121.0, 122.0, 221.0] && rows[2].from == [2, 1]
  @test rows[1].back && rows[2].back
end

# ---------------------------------------------------------------------------
# The halo depth a scheme declares must be exactly what it needs: enough that a
# partitioned residual equals the serial one bit for bit, and not more than
# needed. The second half matters as much as the first -- a test that only
# checks "deep enough" passes for any over-estimate, and would not notice a
# scheme whose declared depth is right by accident.
@asfunction @testset "Halo depth is exactly sufficient" begin

  function initial!(g, physics, U)
    L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
    for c = 1:g.nCells
      p = Oblique.cellCentroid(g, c)
      rho = 1.0 + 0.3*sin(3p[1]) + 0.2*cos(5p[2])
      P   = 1.0e5*(1.0 + 0.25*cos(2p[1] + 3p[2]))
      u   = 60.0*sin(p[2]); v = -35.0*cos(p[1])
      U[c,L.irho]      = rho
      U[c,L.irhou[1]]  = rho*u
      U[c,L.irhou[2]]  = rho*v
      U[c,L.irhoEt]    = rho*(Cv*P/(rho*R) + 0.5*(u^2+v^2))
    end
  end

  # what an owned cell is advanced by: reconstruct -> flux -> gather
  function residual!(F, g, problem, scheme, U, V, ws)
    nf, nv, nc = g.nFaces, Oblique.nVars(problem.physics), g.nCells
    exec = Oblique.SerialExec()
    m = Oblique.mark!(ws)
    U_fL = Oblique.alloc!(ws, nf, nv); U_fR = Oblique.alloc!(ws, nf, nv)
    F_f  = Oblique.alloc!(ws, nf, nv); slope = Oblique.alloc!(ws, nc, nv, g.dim)
    if scheme isa Oblique.EulerExplicit
      Oblique.reconstruct1st!(U_fL, U_fR, g, U, problem.physics, exec)
    else
      Oblique.reconstruct2nd!(U_fL, U_fR, g, slope, U, V, false, problem, ws, exec)
    end
    Oblique.faceFlux!(F_f, g, U_fL, U_fR, 0.0, problem, 1.0e-6, exec)
    Oblique.fluxFaceToCell!(F, g, F_f)
    Oblique.release!(ws, m)
  end

  function residualGap(N, x0, x1, problem, scheme, nRanks, haloDepth)
    physics = problem.physics
    nv, np  = Oblique.nVars(physics), Oblique.nPrims(physics)
    gs = Oblique.CartesianGrid(N, x0, x1)
    Us = zeros(gs.nCells, nv); Vs = zeros(gs.nCells, np); Fs = zeros(gs.nCells, nv)
    ws = Oblique.Workspace(400_000)
    initial!(gs, physics, Us)
    for k in keys(gs.boundaryGroup); Oblique.setBC!(gs, k, Oblique.SlipWall()); end
    Oblique.updateState!(gs, Us, Vs, 0.0, physics, ws, Oblique.SerialExec())
    residual!(Fs, gs, problem, scheme, Us, Vs, ws)
    ref = Dict{Int64,Vector{Float64}}()
    for c = 1:gs.nCells
      Oblique.isOwned(gs, c) && (ref[Oblique.globalCellId(gs, c)] = Fs[c,:])
    end

    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks=nRanks, haloDepth=haloDepth)
    grids, world = Oblique.loopbackGrids(dec)
    Up = [zeros(g.nCells, nv) for g in grids]
    Vp = [zeros(g.nCells, np) for g in grids]
    Fp = [zeros(g.nCells, nv) for g in grids]
    wss = [Oblique.Workspace(400_000) for _ in grids]
    for (r, g) in enumerate(grids)
      tmp = zeros(g.nCells, nv); initial!(g, physics, tmp)
      for c = 1:g.nCells, k = 1:nv
        Up[r][c,k] = Oblique.isOwned(g, c) ? tmp[c,k] : -1.0e8
      end
      for (k, gr) in g.boundaryGroup                 # leave interface groups
        gr.boundaryCondition isa Oblique.Zerograd || Oblique.setBC!(g, k, Oblique.SlipWall())
      end
    end
    # Both halves have collectives in them -- updateState! exchanges, and a
    # multidimensional limiter calls checkFailure -- so the ranks run together.
    Oblique.lockstep(world) do r
      Oblique.updateState!(grids[r], Up[r], Vp[r], 0.0, physics, wss[r], Oblique.SerialExec())
      residual!(Fp[r], grids[r], problem, scheme, Up[r], Vp[r], wss[r])
    end

    worst = 0.0
    for (r, g) in enumerate(grids), c = 1:g.nCells
      Oblique.isOwned(g, c) || continue
      worst = max(worst, maximum(abs, Fp[r][c,:] .- ref[Oblique.globalCellId(g, c)]))
    end
    return worst, maximum(abs, Fs)
  end

  N, x0, x1 = [12,12], [0.0,0.0], [1.0,1.0]
  cases = (("MUSCLHancock + Minmod",          Oblique.MUSCLHancock(),  Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours())),
           ("MUSCLHancock + Venkatakrishnan", Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours())),
           ("MUSCLMidpoint + Minmod",         Oblique.MUSCLMidpoint(), Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours())),
           ("EulerExplicit",                  Oblique.EulerExplicit(), Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours())))

  for (nm, sch, lim, st) in cases
    @testset "$nm" begin
      problem = eulerProblem(2; reconstruction = lim, gradient = st)
      hd = Oblique.haloDepth(problem, sch)
      @test hd >= 1

      for nR in (2, 4)
        # at the declared depth the partitioned residual IS the serial one
        gap, scale = residualGap(N, x0, x1, problem, sch, nR, hd)
        @test gap == 0.0

        # one layer shallower it is not, by a wide margin -- so the number is
        # a requirement, not a safe over-estimate
        short, _ = residualGap(N, x0, x1, problem, sch, nR, hd-1)
        @test short > 1e-6 * scale
      end
    end
  end

  # A periodic boundary is not a physical boundary: the cells across it are real
  # cells of the domain, so the scheme must stay second order there. The serial
  # path used to drop to first order, because the periodic ghost has no
  # neighbour on its outward side and so could not COMPUTE a slope -- but it
  # does not need to compute one, it is a copy of an interior cell and takes
  # that cell's slope. No example covers this: both periodic examples run
  # EulerExplicit, which builds no slopes at all, which is how it survived.
  @testset "periodic boundaries stay second order" begin
    problem = eulerProblem(2; reconstruction = Oblique.Minmod(), gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    physics = problem.physics
    nv, np  = Oblique.nVars(physics), Oblique.nPrims(physics)
    N, x0, x1 = [12,12], [0.0,0.0], [1.0,1.0]

    g  = Oblique.CartesianGrid(N, x0, x1; periodic = (true, false))
    U  = zeros(g.nCells, nv); V = zeros(g.nCells, np)
    ws = Oblique.Workspace(400_000)
    initial!(g, physics, U)
    Oblique.setBC!(g, :bottom, Oblique.SlipWall()); Oblique.setBC!(g, :top, Oblique.SlipWall())
    Oblique.updateState!(g, U, V, 0.0, physics, ws, Oblique.SerialExec())

    # A periodic pairing must not register as a physical boundary. The two ends
    # of the column are excluded: those cells also touch the SlipWall at top and
    # bottom, and are marked for that reason, correctly.
    lg = g.boundaryGroup[:left]
    @test lg.nf > 2
    @test all(!Oblique.cellHasBoundary(g, lg.bcell[ib]) for ib = 2:lg.nf-1)
    @test Oblique.cellHasBoundary(g, lg.bcell[1])        # corner: touches the SlipWall
    @test Oblique.cellHasBoundary(g, lg.bcell[end])
    # and its ghosts must be marked as copies of real cells
    @test all(Oblique.periodicImage(g, lg.gcell[ib]) == g.boundaryGroup[:right].bcell[ib]
              for ib = 1:lg.nf)
    @test all(Oblique.hasRealState(g, lg.gcell[ib]) for ib = 1:lg.nf)

    # the ghost's slope is the mirrored cell's, and is genuinely nonzero --
    # otherwise "second order at the seam" would pass vacuously
    m     = Oblique.mark!(ws)
    slope = Oblique.alloc!(ws, g.nCells, nv, g.dim)
    slope .= 0.0
    Oblique.buildSlopes!(problem.space.reconstruction, slope, g, U, V, problem, ws, Oblique.SerialExec())
    Oblique.copyPeriodicSlopes!(slope, g, Oblique.SerialExec())
    nonzero = 0
    for ib = 1:lg.nf
      gc, mc = lg.gcell[ib], g.boundaryGroup[:right].bcell[ib]
      for var = 1:nv, d = 1:g.dim
        @test slope[gc, var, d] == slope[mc, var, d]
        slope[gc, var, d] != 0.0 && (nonzero += 1)
      end
    end
    @test nonzero > 0
    Oblique.release!(ws, m)
  end

  @testset "a scheme must declare its depth" begin
    @test_throws ErrorException Oblique.haloDepth(UndeclaredScheme(), nothing, 1)
    @test_throws ErrorException Oblique.computesGradient(UndeclaredScheme())
    # ...and what it keeps between steps, which the data struct is built with.
    @test_throws ErrorException Oblique.init(UndeclaredScheme(), nothing, nothing,
                                         Oblique.SerialExec())
  end

  # Two is the floor for any scheme that builds slopes, and the reason is not the
  # reconstruction -- it is the gradient. gradientCellMask selects the owned cells
  # and their face neighbours, and a face neighbour's own stencil reaches one
  # further still. At halo 1 that last layer is not in the local mesh, so the
  # gradient would be built from a truncated stencil. EulerExplicit is the only
  # scheme allowed to declare 1, and it earns that by reconstructing to first
  # order and never calling grad at all.
  @testset "a slope-building scheme needs a halo of at least 2" begin
    lim = Oblique.Minmod()
    for gs in (Oblique.GreenGauss(),
               (Oblique.LeastSquares(k) for k in Oblique.STENCIL_KINDS)...)
      @test Oblique.haloDepth(Oblique.EulerExplicit(), lim, gs) == 1
      for scheme in (Oblique.MUSCLHancock(), Oblique.MUSCLMidpoint(), Oblique.Richtmyer())
        @test Oblique.haloDepth(scheme, lim, gs) >= 2
      end
    end
  end

  # 'Richtmyer' steps on shifted index ranges of a serial box, which a halo
  # would put among its rows, and a decomposed box is refused by name, on every
  # rank.
  @testset "Richtmyer refuses a decomposed box" begin
    tube = eulerProblem(1; flux = Oblique.LaxFlux(), reconstruction = Oblique.CellStates())
    grids, _ = Oblique.loopbackGrids(Oblique.CartesianDecomposition([20], [0.0], [1.0]; nRanks = 2,
                                                            haloDepth = 2))
    for g in grids
      for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
      msg = try testRun(tube, Oblique.Richtmyer(), g); "" catch e sprint(showerror, e) end
      @test occursin("Richtmyer", msg) && occursin("decomposed", msg)
    end
  end

  # A halo is measured in CLOSURE STEPS of the grid's own adjacency,
  # which is deliberately not the equation's stencil, and 'stencilReach' is the
  # bridge between the two units. A second-order scheme's depth is now derived
  # from it rather than written down, so the reach being right is what stands
  # between a wider stencil and a silent seam.
  @testset "a stencil kind must declare its reach, and the reach must be true" begin
    @test_throws ErrorException Oblique.stencilReach(UndeclaredKind())

    # The derivation, spelled out: 1 for the face-neighbour layer whose slope is
    # read, plus how far building a slope there reaches. The scheme
    # owns the stencil, so the question is put to the GRADIENT.
    @test_throws ErrorException Oblique.gradientReach(UndeclaredGradient())
    for k in Oblique.STENCIL_KINDS
      @test Oblique.gradientReach(Oblique.LeastSquares(k)) == Oblique.stencilReach(k)
      @test Oblique.haloDepth(Oblique.MUSCLHancock(), Oblique.Minmod(), Oblique.LeastSquares(k)) ==
            1 + Oblique.stencilReach(k)
    end
    # GreenGauss reads the face neighbour and no more, so it declares 1 without
    # naming a stencil at all -- which is the whole reason the stencil moved out
    # of the equation and onto the scheme at 6.4.
    @test Oblique.gradientReach(Oblique.GreenGauss()) == 1
    @test Oblique.haloDepth(Oblique.MUSCLHancock(), Oblique.Minmod(), Oblique.GreenGauss()) == 2

    # ... and the reach is a FACT about each kind, not a convention. On a
    # FaceBasedGrid one closure step is 'adjacentCells!', which unions the face
    # neighbours with every stored stencil; on a CartesianGrid the halo box grows
    # by one in each direction, so one step is a Chebyshev ball of radius 1.
    # Every kind must lie inside 'stencilReach' of those.
    for grid in (smallUnstruct(6, 5),
                 Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3),
                 Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2, maxLevel = 4,
                                refine = (x, l) -> x[1] < 0.5))
      buf   = Int[]
      # The loops below check ONE closure step, so they are a test of the reach
      # only while every kind declares 1. If a wider kind is added this has to
      # grow a BFS; the assertion here is what will say so.
      @test all(k -> Oblique.stencilReach(k) == 1, Oblique.STENCIL_KINDS)
      inside = true
      for kind in Oblique.STENCIL_KINDS, c = 1:grid.nInteriorCells
        step1  = Set(Oblique.adjacentCells!(buf, grid, c))
        inside &= all(nb -> nb in step1, Oblique.stencil(grid, c, kind))
      end
      @test inside
    end

    for N in ([8], [6,4], [4,3,3])
      grid = Oblique.CartesianGrid(N, zeros(length(N)), ones(length(N)))
      D    = length(N)
      inside = true
      for kind in Oblique.STENCIL_KINDS, c in Oblique.notGhostCells(grid)
        ijk = Oblique.ijkOfIndex(Oblique.gridShape(grid), c)
        for nb in Oblique.stencil(grid, c, kind)
          nijk    = Oblique.ijkOfIndex(Oblique.gridShape(grid), nb)
          inside &= maximum(abs(nijk[d] - ijk[d]) for d = 1:D) <=
                    Oblique.stencilReach(kind)
        end
      end
      @test inside
    end
  end

  # The same two questions, put to the scheme that READS a cell
  # gradient rather than to the one that computes it.
  @testset "a face-gradient scheme must declare what it reads" begin
    # The two answers to what a caller does with the correction, and both are
    # legitimate -- which is why this is a type and not a flag. The cell scheme
    # rides ON the face scheme, the same rule one level up, and 'Uncorrected'
    # carries none because it reads none.
    @test Oblique.computesGradient(Oblique.Uncorrected()) === false
    @test Oblique.computesGradient(Oblique.Corrected())   === true
    @test Oblique.Corrected().gradient isa Oblique.LeastSquares{Oblique.WideNeighbours}
    @test Oblique.gradientScheme(Oblique.Corrected(Oblique.GreenGauss())) isa Oblique.GreenGauss
    for k in Oblique.STENCIL_KINDS
      @test Oblique.gradientReach(Oblique.Corrected(Oblique.LeastSquares(k))) ==
            Oblique.stencilReach(k)
    end

    @test_throws ErrorException Oblique.computesGradient(UndeclaredFaceGradient())
    @test_throws ErrorException Oblique.gradientReach(UndeclaredFaceGradient())

    # A run's halo requirement follows from it, and the MARCHING scheme is
    # not what decides: both of diffusion's schemes call one operator, so the
    # depth is the larger of the two requirements and the correction is charged
    # to the operator that reads it rather than to the scheme that calls it.
    cp(fg) = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                         Oblique.DiffusionFV(faceGradient = fg))
    for sch in (Oblique.EulerExplicit(), Oblique.ImplicitEuler())
      @test Oblique.gradientHaloDepth(cp(Oblique.Uncorrected()), sch) == 0
      @test Oblique.haloDepth(cp(Oblique.Uncorrected()), sch)         == 1
      @test Oblique.gradientHaloDepth(cp(Oblique.Corrected()), sch)   == 2
      @test Oblique.haloDepth(cp(Oblique.Corrected()), sch)           == 2
    end
  end
end

# ---------------------------------------------------------------------------
# The acceptance test for the whole decomposition: an N-rank run must
# reproduce the serial run BIT FOR BIT on every owned cell, after many steps and
# not merely for one residual.
#
# Bit-identity rather than a tolerance, because the failure this is looking for
# does not announce itself as a large error. An insufficient halo, a seam that
# the limiter mistakes for a physical boundary, a cell advanced by the wrong
# rank -- all of them show up first in the last few digits at the seam and grow
# from there. A tolerance test passes for a while and then fails somewhere that
# has nothing to do with the cause.
#
# It is also, and for the same reason, the halo-depth test: nothing here says
# what haloDepth should be, it is taken from the scheme, so a scheme that
# under-declares fails here.
@asfunction @testset "Bit-identity: a partitioned run reproduces serial" begin

  # Structure in both directions and no symmetry to hide an axis mix-up. Written
  # against the CENTROID rather than the index, so every rank computes the same
  # bits for the same physical cell -- which the partitioned-geometry testset
  # above establishes.
  function initialU!(g, physics, U)
    L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
    for c = 1:g.nCells
      p   = Oblique.cellCentroid(g, c)
      rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*p[2])
      P   = 1.0e5*(1.0 + 0.30*sin(3.0*p[1] + 2.0*p[2]))
      u   =  90.0*sin(2.0*p[2])
      v   = -60.0*cos(3.0*p[1])
      U[c, L.irho]     = rho
      U[c, L.irhou[1]] = rho*u
      U[c, L.irhou[2]] = rho*v
      U[c, L.irhoEt]   = rho*(Cv*P/(rho*R) + 0.5*(u^2 + v^2))
    end
  end

  # SlipWall everywhere a physical boundary remains. On a partitioned grid the
  # interface groups already carry Zerograd and the named group of a side that
  # is not on the domain edge is empty, so this is the same call on every rank.
  function applyWalls!(g)
    for (k, gr) in g.boundaryGroup
      gr.boundaryCondition isa Oblique.Zerograd || Oblique.setBC!(g, k, Oblique.SlipWall())
    end
  end

  N, x0, x1 = [12, 12], [0.0, 0.0], [1.0, 0.6]   # not square: dx differs per axis
  tEnd = 6.0e-4                                   # a handful of steps

  # The serial reference, keyed on global id so a rank can look up its own cells.
  function serialReference(problem, scheme)
    g = Oblique.CartesianGrid(N, x0, x1)
    applyWalls!(g)
    integ = testRun(problem, scheme, g; wsCells = 120)
    initialU!(g, problem.physics, integ.U)
    t = Oblique.solve!(integ, tEnd)

    ref = Dict{Int64,Vector{Float64}}()
    for c = 1:g.nCells
      Oblique.isOwned(g, c) && (ref[Oblique.globalCellId(g, c)] = integ.U[c, :])
    end
    return ref, t, g, integ
  end

  # Same run, decomposed. The integrator, advance! and the boundary conditions
  # are the ones the serial run used -- nothing here is a parallel copy of the solver.
  function partitionedRun(problem, scheme, nR, procs)
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                     haloDepth = Oblique.haloDepth(problem, scheme))
    grids, world = Oblique.loopbackGrids(dec)
    foreach(applyWalls!, grids)
    integs = [testRun(problem, scheme, g; wsCells = 120) for g in grids]
    for (r, g) in enumerate(grids)
      initialU!(g, problem.physics, integs[r].U)
    end

    times = zeros(nR)
    Oblique.lockstep(world) do r
      times[r] = Oblique.solve!(integs[r], tEnd)
    end
    return grids, integs, times
  end

  cases = (
    ("EulerExplicit + Roe",                    Oblique.EulerExplicit(), Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  Oblique.ConservedVars()),
    ("MUSCLHancock + Minmod + Roe",            Oblique.MUSCLHancock(),  Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  Oblique.ConservedVars()),
    ("MUSCLHancock + Venkatakrishnan + Roe",   Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(),  Oblique.ConservedVars()),
    ("MUSCLMidpoint + VanAlbada + AUSM",       Oblique.MUSCLMidpoint(), Oblique.VanAlbada(),          Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.AUSMFlux(), Oblique.ConservedVars()),
    ("MUSCLHancock + Minmod + Roe, primitive", Oblique.MUSCLHancock(),  Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  Oblique.PrimitiveVars()),
    ("MUSCLHancock + Venkatakrishnan + AUSM+", Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.AUSMPlusFlux(), Oblique.ConservedVars()),
    ("MUSCLMidpoint + VanAlbada + SLAU2, primitive", Oblique.MUSCLMidpoint(), Oblique.VanAlbada(),    Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.SLAU2Flux(), Oblique.PrimitiveVars()),
    ("MUSCLHancock + Venkatakrishnan + HLLC",  Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), Oblique.ConservedVars()),
    ("MUSCLHancock + Minmod + HLLC-LM, primitive", Oblique.MUSCLHancock(), Oblique.Minmod(),          Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.HLLCLMFlux(), Oblique.PrimitiveVars()),
    ("MUSCLMidpoint + VanAlbada + central-upwind", Oblique.MUSCLMidpoint(), Oblique.VanAlbada(),      Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.CentralUpwindFlux(), Oblique.ConservedVars()),
    ("EulerExplicit + Rusanov",                Oblique.EulerExplicit(), Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RusanovFlux(), Oblique.ConservedVars()),
    ("SSPRK3 + Venkatakrishnan + HLLC-LM",     Oblique.SSPRK3(),        Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCLMFlux(), Oblique.ConservedVars()),
    ("SSPRK2 + Minmod + SLAU2, primitive",     Oblique.SSPRK2(),        Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.SLAU2Flux(), Oblique.PrimitiveVars()),
    ("SSPRK3 + CellStates + HLLC, a halo of 1", Oblique.SSPRK3(),       Oblique.CellStates(),         Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), Oblique.ConservedVars()),
    ("SSPRK3 + CellStates + KEEP",             Oblique.SSPRK3(),        Oblique.CellStates(),         Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.KEEPFlux(), Oblique.ConservedVars()),
    ("SSPRK3 + CellStates + Ranocha",          Oblique.SSPRK3(),        Oblique.CellStates(),         Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RanochaFlux(), Oblique.ConservedVars()),
    ("LSRK4 + Venkatakrishnan + HLLC",         Oblique.LSRK4(),         Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), Oblique.ConservedVars()),
    ("LSRK3 + CellStates + KEEP",              Oblique.LSRK3(),         Oblique.CellStates(),         Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.KEEPFlux(), Oblique.ConservedVars()),
  )

  # 1 rank proves the machinery is inert when it should be. The rest split in
  # each direction and in both, which is what separates "the halo works" from
  # "the halo works along x".
  splits = ((1, (1,1)), (2, (2,1)), (2, (1,2)), (3, (3,1)), (3, (1,3)),
            (4, (4,1)), (4, (1,4)), (4, (2,2)))

  for (name, scheme, reconstruction, gradient, flux, rv) in cases
    @testset "$name" begin
      problem = eulerProblem(2; flux = flux, reconstruction = reconstruction, gradient = gradient,
                             reconstructVars = rv)

      ref, tSerial, gs, iS = serialReference(problem, scheme)
      @test all(isfinite, iS.U)
      @test length(ref) == prod(N)

      # the reference must actually have moved, or every comparison below is
      # a comparison of the initial data with itself
      moved = 0
      for c = 1:gs.nCells
        Oblique.isOwned(gs, c) || continue
        p   = Oblique.cellCentroid(gs, c)
        rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*p[2])
        iS.U[c, Oblique.layout(problem.physics).irho] != rho && (moved += 1)
      end
      @test moved > prod(N) ÷ 2

      for (nR, procs) in splits
        @testset "$nR ranks $(procs)" begin
          grids, integs, times = partitionedRun(problem, scheme, nR, procs)

          # every rank must have taken the same steps: dt comes from a global
          # min, so a differing end time means the reduction did not happen
          @test all(t -> t == tSerial, times)

          worst = 0.0
          nOwned = 0
          for (r, g) in enumerate(grids), c = 1:g.nCells
            Oblique.isOwned(g, c) || continue
            nOwned += 1
            u = integs[r].U[c, :]
            worst = max(worst, maximum(abs, u .- ref[Oblique.globalCellId(g, c)]))
          end
          @test nOwned == prod(N)          # the pieces partition the domain
          @test worst == 0.0               # bit for bit, not to a tolerance

          # the arena was left as it was found on every rank
          @test all(i -> i.data.ws.cursor == 0 && i.data.ws.depth == 0, integs)
        end
      end
    end
  end

  # A halo one layer shallower than the scheme asks for must NOT reproduce
  # serial. Without this the test above would pass for any over-estimate of
  # haloDepth, and would not notice a scheme whose declared depth is right by
  # accident. (The single-residual version of this check is in "Halo depth is
  # exactly sufficient"; this is the same statement about a whole run.)
  #
  # There are TWO statements to make and they say different things. Building
  # the run REFUSES a halo this shallow -- that is 'checkGradientHalo', and it is
  # what a user meets. 'checkHalo = false' steps around the refusal to show that
  # the refusal is not merely cautious: the answer really would have been wrong.
  # Same shape, and same reason, as 'embedBoundary!(...; redistribute = false)'.
  @testset "one layer shallower diverges" begin
    problem = eulerProblem(2; reconstruction = Oblique.Minmod(), gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    scheme  = Oblique.MUSCLHancock()
    ref, _, _, _ = serialReference(problem, scheme)

    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 4, procs = (2,2),
                                     haloDepth = Oblique.haloDepth(problem, scheme) - 1)
    grids, world = Oblique.loopbackGrids(dec)
    foreach(applyWalls!, grids)
    # it is refused, and the message names the depth to rebuild with
    @test_throws ErrorException testRun(problem, scheme, grids[1]; wsCells = 120)

    integs = [testRun(problem, scheme, g; wsCells = 120, checkHalo = false) for g in grids]
    for (r, g) in enumerate(grids)
      initialU!(g, problem.physics, integs[r].U)
    end
    Oblique.lockstep(world) do r
      Oblique.solve!(integs[r], tEnd)
    end

    worst = 0.0
    for (r, g) in enumerate(grids), c = 1:g.nCells
      Oblique.isOwned(g, c) || continue
      worst = max(worst, maximum(abs, integs[r].U[c, :] .- ref[Oblique.globalCellId(g, c)]))
    end
    @test worst > 0.0
  end

  # A halo must not reach past its neighbour: neighbourOffsets stops at +/-1, so
  # a rank owning fewer cells than the halo is deep cannot supply it.
  @testset "halo deeper than a rank is wide is refused" begin
    @test_throws ErrorException Oblique.CartesianDecomposition([6, 6], [0.0,0.0], [1.0,1.0];
                                                           nRanks = 4, procs = (4,1),
                                                           haloDepth = 2)
  end

  # A collective must be met by every rank. Two ranks calling different ones is
  # an MPI deadlock; here it has to raise instead, and say which two.
  @testset "diverging ranks are caught, not hung" begin
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 2, haloDepth = 1)
    grids, world = Oblique.loopbackGrids(dec)

    @test_throws ErrorException Oblique.lockstep(world) do r
      r == 1 ? Oblique.globalMin(grids[r], 1.0) : Oblique.globalMax(grids[r], 1.0)
    end

    # and a rank that simply stops while the others wait
    grids2, world2 = Oblique.loopbackGrids(dec)
    @test_throws ErrorException Oblique.lockstep(world2) do r
      r == 1 && return
      Oblique.globalMin(grids2[r], 1.0)
    end
  end
end

# ---------------------------------------------------------------------------
# The same statement in 3D.
#
# Worth its own testset rather than another split of the 2D one, because 3D is
# where the neighbour list stops being a formality: neighbourOffsets returns
# 3^D-1 offsets, so a rank has 8 neighbours in 2D but 26 in 3D -- 6 through
# faces, 12 through EDGES and 8 through CORNERS. An edge or corner neighbour
# shares no face with this rank at all, and is reached only because the halo box
# is a Chebyshev ball; a decomposition that enumerated face neighbours
# only would pass every 2D test that splits in one direction at a time and then
# leave a diagonal seam here. The (2,2,2) split below is the case that has all
# three kinds at once.
# ---------------------------------------------------------------------------
@asfunction @testset "Bit-identity in 3D" begin

  N, x0, x1 = [6, 6, 8], [0.0, 0.0, 0.0], [0.6, 0.6, 1.0]   # dx differs per axis
  tEnd = 3.0e-4

  function initialU3!(g, physics, U)
    L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
    for c = 1:g.nCells
      p   = Oblique.cellCentroid(g, c)
      rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*p[2]) + 0.15*sin(5.0*p[3])
      P   = 1.0e5*(1.0 + 0.30*sin(3.0*p[1] + 2.0*p[2] - 4.0*p[3]))
      u   =  90.0*sin(2.0*p[2])
      v   = -60.0*cos(3.0*p[1])
      w   =  70.0*sin(2.0*p[1] + p[3])
      U[c, L.irho]     = rho
      U[c, L.irhou[1]] = rho*u
      U[c, L.irhou[2]] = rho*v
      U[c, L.irhou[3]] = rho*w
      U[c, L.irhoEt]   = rho*(Cv*P/(rho*R) + 0.5*(u^2 + v^2 + w^2))
    end
  end

  applyWalls3!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Oblique.Zerograd || Oblique.setBC!(g, k, Oblique.SlipWall())
  end

  function serialReference3(problem, scheme)
    g = Oblique.CartesianGrid(N, x0, x1)
    applyWalls3!(g)
    integ = testRun(problem, scheme, g; wsCells = 120)
    initialU3!(g, problem.physics, integ.U)
    t = Oblique.solve!(integ, tEnd)

    ref = Dict{Int64,Vector{Float64}}()
    for c = 1:g.nCells
      Oblique.isOwned(g, c) && (ref[Oblique.globalCellId(g, c)] = integ.U[c, :])
    end
    return ref, t, g, integ
  end

  cases = (
    ("EulerExplicit + Roe",                  Oblique.EulerExplicit(), Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux()),
    ("MUSCLHancock + Minmod + Roe",          Oblique.MUSCLHancock(),  Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux()),
    ("MUSCLHancock + Venkatakrishnan + Roe", Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux()),
  )

  # One rank; each axis alone; two axes; and all three at once, which is the only
  # one of these that gives a rank a corner neighbour.
  splits = ((1, (1,1,1)), (2, (2,1,1)), (2, (1,2,1)), (2, (1,1,2)),
            (4, (2,2,1)), (4, (1,2,2)), (8, (2,2,2)))

  for (name, scheme, reconstruction, gradient, flux) in cases
    @testset "$name" begin
      problem = eulerProblem(3; flux = flux, reconstruction = reconstruction, gradient = gradient)

      ref, tSerial, gs, iS = serialReference3(problem, scheme)
      @test all(isfinite, iS.U)
      @test length(ref) == prod(N)

      # the reference must have moved, or every comparison below is vacuous
      moved = 0
      for c = 1:gs.nCells
        Oblique.isOwned(gs, c) || continue
        p   = Oblique.cellCentroid(gs, c)
        rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*p[2]) + 0.15*sin(5.0*p[3])
        iS.U[c, Oblique.layout(problem.physics).irho] != rho && (moved += 1)
      end
      @test moved > prod(N) ÷ 2

      for (nR, procs) in splits
        @testset "$nR ranks $(procs)" begin
          dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                           haloDepth = Oblique.haloDepth(problem, scheme))
          grids, world = Oblique.loopbackGrids(dec)
          foreach(applyWalls3!, grids)
          integs = [testRun(problem, scheme, g; wsCells = 120) for g in grids]
          for (r, g) in enumerate(grids)
            initialU3!(g, problem.physics, integs[r].U)
          end

          times = zeros(nR)
          Oblique.lockstep(world) do r
            times[r] = Oblique.solve!(integs[r], tEnd)
          end
          @test all(t -> t == tSerial, times)

          worst  = 0.0
          nOwned = 0
          for (r, g) in enumerate(grids), c = 1:g.nCells
            Oblique.isOwned(g, c) || continue
            nOwned += 1
            worst = max(worst, maximum(abs, integs[r].U[c, :] .- ref[Oblique.globalCellId(g, c)]))
          end
          @test nOwned == prod(N)
          @test worst == 0.0
          @test all(i -> i.data.ws.cursor == 0 && i.data.ws.depth == 0, integs)
        end
      end
    end
  end

  # The 26 neighbours are actually there. A (2,2,2) split makes every rank a
  # corner of the box, so each one sees all 7 others: 3 through faces, 3 through
  # edges and 1 through the diagonal corner.
  @testset "a 2x2x2 split gives every rank 7 neighbours" begin
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 8, procs = (2,2,2),
                                     haloDepth = 2)
    grids, _ = Oblique.loopbackGrids(dec)
    @test all(g -> length(g.partition.neighbour) == 7, grids)

    # and what one sends, the peer expects
    for g in grids, nb in g.partition.neighbour
      back = only(filter(p -> p.rank == g.partition.rank,
                         grids[nb.rank + 1].partition.neighbour))
      @test Oblique.nSend(nb) == Oblique.nRecv(back)
      @test Oblique.nRecv(nb) == Oblique.nSend(back)
    end
  end

  # 3D output: extents are point indices in all three directions, and the pieces
  # must tile the whole box.
  @testset "3D output extents tile the domain" begin
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 8, procs = (2,2,2),
                                     haloDepth = 1)
    grids, world = Oblique.loopbackGrids(dec)
    dir = mktempdir()
    Oblique.lockstep(world) do r
      Oblique.outputVTK(grids[r], 0.0, dir)
    end
    files = sort(readdir(dir))
    @test "out0.0.pvtr" in files
    @test length(files) == 9                       # master + 8 pieces
    master = read(joinpath(dir, "out0.0.pvtr"), String)
    @test occursin("WholeExtent=\"0 6 0 6 0 8\"", master)
    @test count(==("<Piece"), split(master)) == 8
    rm(dir, recursive = true, force = true)
  end
end

# ---------------------------------------------------------------------------
# The same decomposition on an unstructured mesh. Everything except
# the builder was already grid-agnostic, so what is being tested here is the
# builder -- the closure that defines the halo, the renumbering, and the send/
# recv lists that have no closed form to fall back on.
#
# The acceptance test is the same one the box is held to: an
# N-rank run reproduces the serial run bit for bit on every owned cell.
@asfunction @testset "Unstructured decomposition" begin

  gg = smallUnstruct(8, 6)

  function initialU!(g, physics, U)
    L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
    for c = 1:g.nCells
      p   = Oblique.cellCentroid(g, c)
      rho = 1.0 + 0.30*sin(9.0*p[1]) + 0.20*cos(7.0*p[2])
      P   = 1.0e5*(1.0 + 0.30*sin(5.0*p[1] + 4.0*p[2]))
      u   =  90.0*sin(4.0*p[2])
      v   = -60.0*cos(5.0*p[1])
      U[c, L.irho]     = rho
      U[c, L.irhou[1]] = rho*u
      U[c, L.irhou[2]] = rho*v
      U[c, L.irhoEt]   = rho*(Cv*P/(rho*R) + 0.5*(u^2 + v^2))
    end
  end

  applyWalls!(g) = for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end

  partitioners = ("block" => Oblique.blockPartition, "bisection" => Oblique.bisectionPartition)
  tEnd = 3.0e-4

  # --- The assignments themselves -----------------------------------------
  @testset "partition assignments" begin
    for (nm, f) in partitioners, nR in (1, 2, 3, 4, 5)
      owner = f(gg, nR)
      @test length(owner) == gg.nInteriorCells
      @test extrema(owner) == (0, nR-1)              # every rank gets something
      @test all(0 .<= owner .< nR)
    end

    # bisection must beat a block split on compactness, which is the only
    # reason to have it: halo traffic scales with the surface of a subdomain
    nHalo(f, nR) = sum(length(Oblique.haloCellsOf(gg, f(gg, nR), r, 2)) for r = 0:nR-1)
    @test nHalo(Oblique.bisectionPartition, 4) < nHalo(Oblique.blockPartition, 4)

    # and a partition read from a file is the way a real partitioner gets used
    mktempdir() do dir
      file = joinpath(dir, "part.txt")
      open(file, "w") do io
        println(io, "# one rank id per interior cell")
        for r in Oblique.blockPartition(gg, 3); println(io, r); end
      end
      @test Oblique.readPartition(file, gg.nInteriorCells) == Oblique.blockPartition(gg, 3)
      @test_throws ErrorException Oblique.readPartition(file, gg.nInteriorCells + 1)
    end
  end

  # --- Structure -----------------------------------------------------------
  @testset "structure" begin
    for (nm, f) in partitioners, nR in (1, 2, 3, 4), hd in (1, 2)
      @testset "$nm, $nR ranks, halo $hd" begin
        owner = f(gg, nR)
        grids, world = Oblique.loopbackUnstructGrids(gg, owner; haloDepth = hd)

        # every global cell owned by exactly one rank, and all of them covered
        owners = Dict{Int64,Int}()
        for (r, g) in enumerate(grids), c = 1:g.nCells
          Oblique.isOwned(g, c) || continue
          id = Oblique.domainCellId(g, c)
          @test !haskey(owners, id)
          owners[id] = r
        end
        @test length(owners) == gg.nInteriorCells

        # cell layout is [ owned | halo | ghost ], and nInteriorCells covers
        # exactly the cells that carry real state
        for g in grids
          types = g.cellType
          @test issorted(types, by = t -> t === Oblique.INTERIOR ? 1 : t === Oblique.HALO ? 2 : 3)
          @test count(t -> t !== Oblique.GHOST, types) == g.nInteriorCells
        end

        # geometry of a shared cell must be identical, not merely close: it is
        # copied from the same global mesh, and bit-for-bit decomposition rests on that
        for (r, g) in enumerate(grids), c = 1:g.nCells
          Oblique.isNotGhost(g, c) || continue
          gc = Oblique.domainCellId(g, c)
          @test Oblique.cellCentroid(g, c) == Oblique.cellCentroid(gg, gc)
          @test Oblique.cellVolume(g, c)   == Oblique.cellVolume(gg, gc)
        end

        # send and recv lists must be mutual and refer to the same global cells
        # in the same order -- there is no handshake, so this is the only thing
        # keeping them aligned
        for (r, g) in enumerate(grids)
          for n in g.partition.neighbour
            back = filter(p -> p.rank == r-1, grids[n.rank+1].partition.neighbour)
            @test length(back) == 1
            @test length(back[1].sendCells) == length(n.recvCells)
            for k in eachindex(n.recvCells)
              @test Oblique.domainCellId(g, n.recvCells[k]) ==
                    Oblique.domainCellId(grids[n.rank+1], back[1].sendCells[k])
            end
            @test all(c -> g.cellType[c] === Oblique.HALO,     n.recvCells)
            @test all(c -> g.cellType[c] === Oblique.INTERIOR, n.sendCells)
          end
        end

        # a partition seam is not a physical boundary: no boundary group may
        # contain a face between two real cells
        for g in grids, group in values(g.boundaryGroup), ib = 1:group.nf
          @test Oblique.isGhost(g, group.gcell[ib])
        end

        # every group's bcell/gcell must agree with the face's own L/R and with
        # the sign it declares -- the renumbering could break that silently
        for g in grids
          @test Oblique.checkBoundarySides(g, verbose=false) === nothing
        end

        # The invariant that lets the outermost halo layer be left incomplete:
        # every cell whose gradient is COMPUTED has its complete global stencil,
        # so the partitioned gradient equals the serial one wherever one exists
        # at all. The outer halo layer is truncated and is deliberately not
        # computed -- see gradientCellMask in grid.jl.
        #
        # It needs haloDepth >= 2: the mask reaches the depth-1 cells and their
        # stencils reach depth 2. That is not a limitation, it is the reason
        # every scheme that builds slopes declares 2 (pinned in "Halo depth is
        # exactly sufficient"). At halo 1 the only scheme is EulerExplicit, which
        # reconstructs to first order and never calls grad, so there is nothing
        # to guarantee -- hence the skip, which is a statement and not a
        # convenience.
        if hd >= 2
          for (r, g) in enumerate(grids), c = 1:g.nCells, kind in Oblique.STENCIL_KINDS
            Oblique.cellNeedsGradient(g, c) || continue
            @test length(Oblique.stencil(g, c, kind)) ==
                  length(Oblique.stencil(gg, Oblique.domainCellId(g, c), kind))
          end

          # ... and the same statement made on the VALUES rather than on the
          # stencil lengths, which is the whole claim: a gradient is never
          # exchanged, so a decomposed one has to come out BIT FOR BIT equal to
          # the serial one everywhere it is read, from the halo alone. Equal
          # lengths is a proxy for that; this is the thing itself, and it is
          # what says whether the corrected diffusion's deeper halo is deep enough.
          for gs in (Oblique.LeastSquares(Oblique.WideNeighbours()),
                     Oblique.LeastSquares(Oblique.FaceNeighbours()),
                     Oblique.GreenGauss())
            fld(g, c) = (x = Oblique.cellCentroid(g, c);
                         sin(3.1*x[1]) + 0.7*x[2]^2 - 0.4*x[1]*x[2])
            Ug = [fld(gg, c) for c = 1:gg.nCells]
            Gg, _ = Oblique.grad(gs, gg, Ug)
            for (r, g) in enumerate(grids)
              Ul = [fld(g, c) for c = 1:g.nCells]
              Gl, _ = Oblique.grad(gs, g, Ul, cells = g.needsGradient)
              for c = 1:g.nCells
                Oblique.cellNeedsGradient(g, c) || continue
                gc = Oblique.domainCellId(g, c)
                for d = 1:size(Gl, 2)
                  @test Gl[c,d] === Gg[gc,d]
                end
              end
            end
          end
        end

        # and the mask is exactly "owned, or a face neighbour of one" -- narrower
        # than "not a ghost" as soon as the halo is deeper than one layer
        for (r, g) in enumerate(grids)
          @test all(c -> !Oblique.isOwned(g, c) || Oblique.cellNeedsGradient(g, c), 1:g.nCells)
          @test all(c -> !Oblique.cellNeedsGradient(g, c) || Oblique.isNotGhost(g, c), 1:g.nCells)
          if nR > 1 && hd > 1
            @test count(c -> Oblique.cellNeedsGradient(g, c), 1:g.nCells) <
                  count(c -> Oblique.isNotGhost(g, c),     1:g.nCells)
          end
        end
      end
    end
  end

  # --- The exchange --------------------------------------------------------
  @testset "halo exchange" begin
    stamp(id, k) = 1000.0*id + 0.5*k
    for (nm, f) in partitioners, nR in (2, 3, 4), hd in (1, 2)
      owner  = f(gg, nR)
      grids, world = Oblique.loopbackUnstructGrids(gg, owner; haloDepth = hd)
      arrays = [zeros(g.nCells, 3) for g in grids]
      wss    = [Oblique.Workspace(60_000) for _ in grids]
      for (r, g) in enumerate(grids), c = 1:g.nCells, k = 1:3
        arrays[r][c,k] = Oblique.isOwned(g, c) ? stamp(Oblique.domainCellId(g,c), k) : -999.0
      end

      Oblique.exchangeAll!(grids, world, arrays, wss)

      nHalo = 0
      for (r, g) in enumerate(grids), c = 1:g.nCells
        g.cellType[c] === Oblique.HALO || continue
        nHalo += 1
        for k = 1:3
          @test arrays[r][c,k] == stamp(Oblique.domainCellId(g,c), k)
        end
      end
      @test nHalo > 0
      @test all(w -> w.cursor == 0 && w.depth == 0, wss)
    end
  end

  # --- Bit-identity of a whole run ----------------------------------------
  cases = (("EulerExplicit + Venkatakrishnan",  Oblique.EulerExplicit(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours())),
           ("MUSCLHancock + Venkatakrishnan",   Oblique.MUSCLHancock(),   Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours())),
           ("MUSCLHancock + BarthJespersen",    Oblique.MUSCLHancock(),   Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours())))

  for (name, scheme, reconstruction, gradient) in cases
    @testset "$name" begin
      problem = eulerProblem(2; reconstruction = reconstruction, gradient = gradient)
      hd = Oblique.haloDepth(problem, scheme)

      applyWalls!(gg)
      iS = testRun(problem, scheme, gg)
      initialU!(gg, problem.physics, iS.U)
      tSerial = Oblique.solve!(iS, tEnd)
      @test all(isfinite, iS.U)

      ref = Dict{Int64,Vector{Float64}}()
      for c = 1:gg.nCells
        Oblique.isOwned(gg, c) && (ref[Oblique.domainCellId(gg, c)] = iS.U[c, :])
      end
      @test length(ref) == gg.nInteriorCells

      function runPartitioned(owner, haloDepth; checkHalo = true)
        grids, world = Oblique.loopbackUnstructGrids(gg, owner; haloDepth = haloDepth)
        foreach(applyWalls!, grids)
        integs = [testRun(problem, scheme, g; checkHalo = checkHalo) for g in grids]
        for (r, g) in enumerate(grids)
          initialU!(g, problem.physics, integs[r].U)
        end
        times = zeros(length(grids))
        Oblique.lockstep(world) do r
          times[r] = Oblique.solve!(integs[r], tEnd)
        end

        worst, nOwned = 0.0, 0
        for (r, g) in enumerate(grids), c = 1:g.nCells
          Oblique.isOwned(g, c) || continue
          nOwned += 1
          worst = max(worst, maximum(abs, integs[r].U[c, :] .- ref[Oblique.domainCellId(g, c)]))
        end
        return worst, nOwned, times, integs
      end

      for (nm, f) in partitioners, nR in (1, 2, 3, 4)
        @testset "$nm, $nR ranks" begin
          worst, nOwned, times, integs = runPartitioned(f(gg, nR), hd)
          @test all(t -> t == tSerial, times)     # dt came from a global min
          @test nOwned == gg.nInteriorCells
          @test worst == 0.0                      # bit for bit
          @test all(i -> i.data.ws.cursor == 0 && i.data.ws.depth == 0, integs)
        end
      end

      # and one layer shallower must NOT reproduce it, or the test above would
      # pass for any over-estimate of haloDepth. Building the run refuses such a
      # halo outright; 'checkHalo = false' is how the divergence is still shown
      # to be real rather than merely feared.
      if hd > 1
        @test_throws ErrorException runPartitioned(Oblique.blockPartition(gg, 4), hd - 1)
        worst, _, _, _ = runPartitioned(Oblique.blockPartition(gg, 4), hd - 1;
                                        checkHalo = false)
        @test worst > 0.0
      end
    end
  end

end

# ---------------------------------------------------------------------------
# Meshes OpenFOAM made, decomposed: polyhedra cut by bisection and by the owner
# OpenFOAM's decomposePar chose, and periodic polyhedra, cyclic on every side,
# whose serial grid is its one-rank piece, by blocks, by bisection and by
# OpenFOAM's owner, the cells across a corner of two pairs and of three
# included. Every owned cell reproduces the serial run bit for bit, Euler and
# implicit diffusion under Jacobi alike, and so does a renumbered mesh's.
@asfunction @testset "Imported meshes decomposed" begin
  problem = eulerProblem(3; reconstruction = Oblique.BarthJespersen())
  scheme  = Oblique.MUSCLHancock()
  function initial!(g, integ)
    physics = integ.problem.physics
    R = Oblique.gasConstant(physics.thermo)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      b = exp(-sum((x[d] - 0.5)^2 for d = 1:3) / 0.05)
      rho, p = 1.2 * (1 + 0.5b), 1.0e5 * (1 + b)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [40.0, -25.0, 15.0], p / (rho * R),
                                     Float64[])
    end
  end
  walls!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Oblique.Periodic || Oblique.setBC!(g, k, Oblique.SlipWall())
  end
  foam(name) = g -> Oblique.readCellDecomposition(foamFixture(name))
  owners = ("cyclicCube4" => [("block, 2",      g -> Oblique.blockPartition(g, 2)),
                              ("block, 4",      g -> Oblique.blockPartition(g, 4)),
                              ("bisection, 2",  g -> Oblique.bisectionPartition(g, 2)),
                              ("bisection, 4",  g -> Oblique.bisectionPartition(g, 4))],
            "dualCube8"   => [("bisection, 3",  g -> Oblique.bisectionPartition(g, 3)),
                              ("OpenFOAM's, 3", foam("dualCube8"))],
            "cyclicCube8" => [("OpenFOAM's, 4", foam("cyclicCube8"))])
  tEnd = 2.0e-4
  for (name, cuts) in owners
    gg = Oblique.readPolyMesh(foamFixture(name))
    walls!(gg)
    serial = testRun(problem, scheme, gg)
    initial!(gg, serial)
    tSerial = Oblique.solve!(serial, tEnd)
    ref = Dict(Oblique.domainCellId(gg, c) => serial.U[c, :] for c in Oblique.ownedCells(gg))
    @test serial.step > 3
    for (label, ownerOf) in cuts
      @testset "$name, $label" begin
        owner = ownerOf(gg)
        nR    = maximum(owner) + 1
        grids, world = Oblique.loopbackUnstructGrids(gg, owner; haloDepth = Oblique.haloDepth(problem, scheme))
        foreach(walls!, grids)
        integs = [testRun(problem, scheme, g) for g in grids]
        times  = zeros(nR)
        Oblique.lockstep(world) do r
          initial!(grids[r], integs[r])
          times[r] = Oblique.solve!(integs[r], tEnd)
        end
        @test all(==(tSerial), times)
        @test sum(length(Oblique.ownedCells(g)) for g in grids) == length(ref)
        @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
                  for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
      end
    end
  end

  @testset "implicit diffusion, Jacobi, OpenFOAM's 3 ranks" begin
    dProblem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 2.0, rhoCapacity = 1.0)),
                           Oblique.DiffusionFV(faceGradient = Oblique.Corrected()))
    dScheme  = Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 40))
    function heat(g)
      Oblique.setBC!(g, :walls, Oblique.FixedValue(1.0))
      integ = testRun(dProblem, dScheme, g; fo = 4.0)
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 1] = exp(-sum((x[d] - 0.4)^2 for d = 1:3) / 0.03)
      end
      return integ
    end
    gg     = Oblique.readPolyMesh(foamFixture("dualCube8"))
    serial = heat(gg)
    Oblique.solve!(serial, 5 * Oblique.stableTimeStep(serial))
    ref = Dict(Oblique.domainCellId(gg, c) => serial.U[c, 1] for c in Oblique.ownedCells(gg))
    grids, world = Oblique.loopbackUnstructGrids(gg, Oblique.readCellDecomposition(foamFixture("dualCube8"));
                                             haloDepth = Oblique.haloDepth(dProblem, dScheme))
    integs = [heat(g) for g in grids]
    Oblique.lockstep(world) do r
      Oblique.solve!(integs[r], serial.t)
    end
    @test all(ig.step == serial.step for ig in integs)
    @test all(integs[r].U[c, 1] === ref[Oblique.domainCellId(g, c)]
              for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end

  # A renumbered mesh's pieces keep its order and its cells' given numbers, so
  # its decomposed run is the given order's serial one.
  @testset "cyclicCube8 renumbered, bisection, 3" begin
    gg = Oblique.readPolyMesh(foamFixture("cyclicCube8"))
    walls!(gg)
    serial = testRun(problem, scheme, gg)
    initial!(gg, serial)
    tSerial = Oblique.solve!(serial, 2.0e-4)
    ref = Dict(Oblique.domainCellId(gg, c) => serial.U[c, :] for c in Oblique.ownedCells(gg))
    for order in (Oblique.MortonOrder(), Oblique.ReverseCuthillMcKee())
      gm = Oblique.readPolyMesh(foamFixture("cyclicCube8"); cellOrder = order)
      grids, world = Oblique.loopbackUnstructGrids(gm, Oblique.bisectionPartition(gm, 3);
                                                   haloDepth = Oblique.haloDepth(problem, scheme))
      foreach(walls!, grids)
      integs = [testRun(problem, scheme, g) for g in grids]
      times  = zeros(3)
      Oblique.lockstep(world) do r
        initial!(grids[r], integs[r])
        times[r] = Oblique.solve!(integs[r], 2.0e-4)
      end
      @test all(==(tSerial), times)
      @test sum(length(Oblique.ownedCells(g)) for g in grids) == length(ref)
      @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
                for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
    end
  end
end

# ---------------------------------------------------------------------------
# A decomposed case read rank by rank: each rank reads its own 'processor<N>'
# piece, and its grid is the one 'partitionedUnstructGrid' cuts from the whole
# mesh by OpenFOAM's owner of each cell, every array of its mesh, its groups
# and its halo lists bit for bit. The cavity's quarters across a diagonal meet
# at one point, which no processor patch names and the shared points find.

@asfunction @testset "A decomposed case read rank by rank" begin
  for (name, depths) in (("decomposed2D", (1, 2, 3)), ("decomposed3D", (1, 2)))
    whole = Oblique.readPolyMesh(foamFixture(name))
    owner = Oblique.readCellDecomposition(foamFixture(name))
    for hd in depths
      grids, _ = Oblique.loopbackDecomposedPolyMesh(foamFixture(name); haloDepth = hd)
      cut, _   = Oblique.loopbackUnstructGrids(whole, owner; haloDepth = hd)
      @test length(grids) == 4
      @test all(r -> sameGrid(grids[r], cut[r]), 1:4)
    end
  end

  # the cavity's quarters across a diagonal exchange, with no patch between them
  pieces = [Oblique.readPolyMeshData(joinpath(foamFixture("decomposed2D"), "processor$k")) for k = 0:3]
  joined = Set((p.myProcNo, p.neighbProcNo) for m in pieces for p in m.patches
               if p.type === :processor)
  grids, _ = Oblique.loopbackDecomposedPolyMesh(foamFixture("decomposed2D"); haloDepth = 2)
  @test (0, 3) in Set((g.partition.rank, n.rank) for g in grids for n in g.partition.neighbour)
  @test !((0, 3) in joined)

  # a run on the pieces is the serial run on the whole mesh, bit for bit
  problem, scheme = eulerProblem(3), Oblique.MUSCLHancock()
  function pulse(g)
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, Oblique.SlipWall())
    end
    integ   = testRun(problem, scheme, g)
    physics = integ.problem.physics
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      b = exp(-sum((x[d] - 0.4)^2 for d = 1:3) / 0.05)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2 * (1 + 0.5b), [40.0, -25.0, 15.0],
                                     1.0e5 * (1 + b) / (1.2 * (1 + 0.5b) * Oblique.gasConstant(physics.thermo)),
                                     Float64[])
    end
    return integ
  end
  serial = pulse(Oblique.readPolyMesh(foamFixture("decomposed3D")))
  tEnd   = Oblique.solve!(serial, 2.0e-4)
  ref    = Dict(Oblique.domainCellId(serial.grid, c) => serial.U[c, :] for c in Oblique.ownedCells(serial.grid))
  grids, world = Oblique.loopbackDecomposedPolyMesh(foamFixture("decomposed3D");
                                                haloDepth = Oblique.haloDepth(problem, scheme))
  integs = [pulse(g) for g in grids]
  times  = zeros(4)
  Oblique.lockstep(world) do r
    times[r] = Oblique.solve!(integs[r], tEnd)
  end
  @test serial.step > 3 && all(==(tEnd), times)
  @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
            for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))

  # what a rank refuses, every rank refuses together
  refusal(f) = try (f(); "") catch e; sprint(showerror, e) end
  function everyRank(case, n; kw...)
    world = Oblique.LoopbackWorld(n)
    msgs  = fill("", n)
    Oblique.lockstep(world) do r
      msgs[r] = refusal(() -> Oblique.readDecomposedPolyMesh(case; haloDepth = 2,
                                                         comm = Oblique.LoopbackComm(world, r - 1), kw...))
    end
    return msgs
  end
  @test all(occursin("is decomposed into 4 pieces, and the run has 3 ranks", m)
            for m in everyRank(foamFixture("decomposed2D"), 3))
  @test all(occursin("is 2D, one cell thick between 'empty' patches, and 3D was asked for", m)
            for m in everyRank(foamFixture("decomposed2D"), 4; dim = 3))
  case = joinpath(mktempdir(), "case")
  cp(foamFixture("decomposed2D"), case)
  rm(joinpath(case, "processor2", "constant", "polyMesh", "cellProcAddressing"))
  msgs = everyRank(case, 4)
  @test occursin("has no file 'cellProcAddressing'", msgs[3])
  @test all(occursin("another rank refused its piece", msgs[r]) for r in (1, 2, 4))
  case = joinpath(mktempdir(), "case")
  cp(foamFixture("decomposed2D"), case)
  boundary = joinpath(case, "processor1", "constant", "polyMesh", "boundary")
  write(boundary, replace(read(boundary, String), "type            wall;" =>
        "type cyclic; neighbourPatch movingWall; transform translational; separation (0 0 0);";
        count = 1))
  msgs = everyRank(case, 4)
  @test occursin("patch 'movingWall' is cyclic; a periodic case is read whole", msgs[2])
  @test all(occursin("another rank refused its piece", msgs[r]) for r in (1, 3, 4))
end

# ---------------------------------------------------------------------------
# A face-based builder numbers the faces an owned cell reads first, so a face
# loop stops at nComputedFaces: what follows is buried in a body or lies between
# two halo cells, and nothing reads it. The order of every list is the reference
# set's and the bit-identity tests' to hold; this holds the split itself.
@asfunction @testset "The faces an owned cell reads come first" begin
  function split(g)
    m    = g.mesh
    nc   = Oblique.nComputedFaces(g)
    owns = f -> Oblique.isOwned(m, Oblique.LCell(m, f)) || Oblique.isOwned(m, Oblique.RCell(m, f))
    return nc < g.nFaces &&                                  # something is skipped
           all(owns, 1:nc) && !any(owns, nc+1:g.nFaces) &&
           all(c -> !Oblique.isOwned(m, c) ||
                    all(i -> first(Oblique.cellFace(m, c, i)) <= nc, 1:Oblique.nCellFaces(m, c)),
               1:g.nCells)
  end

  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                        refine = (x, l) -> x[1] < 0.4)
  grids, _ = Oblique.loopbackOctreeGrids(tree, Oblique.mortonPartition(tree, 4); haloDepth = 2)
  @test all(split, grids)

  body = Oblique.Sphere([0.5, 0.5], 0.3; tag = 1)
  cut  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(cut, body; names = :body)
  @test split(cut)
  grids, world = Oblique.loopbackOctreeGrids(Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5),
                                         Oblique.mortonPartition(cut, 4); haloDepth = 2)
  Oblique.lockstep(world) do r
    Oblique.embedBoundary!(grids[r], body; names = :body)
  end
  @test all(split, grids)

  gg = smallUnstruct(8, 6)
  @test Oblique.nComputedFaces(gg) == gg.nFaces                # serial: every face is read
  grids, _ = Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, 4); haloDepth = 2)
  @test all(split, grids)
  @test Oblique.nComputedFaces(Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])) == 40
end
