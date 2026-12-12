# The restart format, and runs that are stopped, written, read back and
# continued.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
# The restart FORMAT.
#
# What a restart file is FOR -- write, read, continue, and get the run that was
# interrupted, bit for bit -- is the second half of this file. The first is
# everything the format itself promises, and that is more than it looks:
#
#   * the container round-trips, every section, exactly;
#   * the key is 'domainCellId', ascending and unique, and on an octree it IS the
#     mesh -- 'octreeUnkey' gets the leaf set back out of it;
#   * the PIECES OF A DECOMPOSED RUN REASSEMBLE INTO THE SERIAL FILE, bit for
#     bit, at 2, 3 and 4 ranks, which the key makes statable at all;
#   * every way of handing the reader a file it must not accept is refused with a
#     message naming what is wrong.
#
# The last is why a binary format gets this much test. Its characteristic failure
# is not an exception: it is a directory pointing at plausible bytes, which comes
# back as a solution rather than as an error -- the same shape of defect the
# VTK writer's ascii encoding exists to catch on the output side.
#
# A top-level function, for the reason given at '@asfunction' in common.jl.
function _restartTests()
@testset "restart format" begin

  # A run whose state is a function of the CENTROID, so it is the same field
  # however the box is cut -- the rule shock_tube_3D.jl states for a parallel
  # driver, and what makes the reassembly test below mean anything. The run is
  # also what names the equation a file is written with.
  function stateFor(g, D = 2; flux = Oblique.RoeFlux())
    integ = Oblique.init(eulerProblem(D; flux = flux), Oblique.MUSCLHancock(), g;
                     ws = Oblique.Workspace(65 * max(g.nCells, g.nFaces, 3), T = Float64),
                     control = Oblique.StepControl(cfl = 0.2))
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      for v in axes(integ.U, 2)
        integ.U[c, v] = 1.0e5 + 1.0e4 * sin(3.1 * x[1] + 1.7 * x[2] + 0.9 * v)
      end
    end
    return integ
  end

  msgOf(f) = try
    f()
    ""
  catch e
    sprint(showerror, e)
  end

  # --- the container ---------------------------------------------------------
  #
  # Sections are addressed by NAME and their offsets and lengths are measured
  # rather than predicted, so what the directory says has to agree with where the
  # bytes are. Reading back through it is the only way to see that it does.
  @testset "the container round-trips" begin
    mktempdir() do dir
      p = joinpath(dir, "c.obq")
      w = Oblique.createRestartFile(p)
      ints = Int64[3, -1, 1 << 40, 0]
      flts = Float64[0.0, -0.0, 1/3, nextfloat(1.0)]
      Oblique.writeSection!(w, "ints", ints)
      Oblique.writeSection!(w, "flts", flts)
      Oblique.writeSection!(w, "pairs", Float64, [1, 2, 3], 2, (i, k) -> 10i + k)
      Oblique.writeSection!(w, "text", Vector{UInt8}(codeunits("hello")))
      Oblique.closeRestartFile!(w)

      Oblique.openRestartFile(p) do f
        @test [s.name for s in f.sections] == ["ints", "flts", "pairs", "text"]
        @test Oblique.readSection(f, "ints") == ints
        @test all(Oblique.readSection(f, "flts") .=== flts)          # -0.0 included
        @test Oblique.readRecords(f, "pairs") == [11.0 21.0 31.0; 12.0 22.0 32.0]
        @test Oblique.hasSection(f, "pairs") && !Oblique.hasSection(f, "nope")
        @test String(UInt8.(Oblique.readSection(f, "text"))) == "hello"
        @test Oblique.restartSection(f, "pairs").ncomp == 2
        @test Oblique.restartSection(f, "pairs").count == 3
        # the directory describes the layout the file actually has: each payload
        # begins where the previous one ended, and the first at the preamble
        pos = Oblique.RESTART_PREAMBLE
        for s in f.sections
          @test s.offset == pos
          pos += s.nbytes
        end
        last = Oblique.restartSection(f, "text")
        @test pos == last.offset + last.nbytes
      end

      # a section written twice is refused, before anything is on disk twice
      w2 = Oblique.createRestartFile(joinpath(dir, "dup.obq"))
      Oblique.writeSection!(w2, "a", Int64[1])
      @test_throws ErrorException Oblique.writeSection!(w2, "a", Int64[2])
      close(w2.fid)
    end
  end

  # --- what it holds, on a CartesianGrid -------------------------------------
  @testset "state, key and scalars come back exactly" begin
    mktempdir() do dir
      g  = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [2.0, 1.5])
      d  = stateFor(g)
      nv = Oblique.nVars(d.physics)
      t  = 0.001234567890123456
      p  = Oblique.restartFileName(dir, 12)
      @test basename(p) == "restart12.obq"
      Oblique.writeRestartFile(p, g, d.U, t, 12; equation = d)

      Oblique.openRestartFile(p) do f
        cells = Oblique.restartOrder(g)
        @test Oblique.restartTime(f) === t            # %.17g round-trips a Float64
        @test Oblique.restartStep(f) == 12
        @test Oblique.restartDim(f) == 2
        @test Oblique.restartVariables(f) == nv
        @test Oblique.restartCellCount(f) == length(cells)
        @test Oblique.restartGridKind(f) == "CartesianGrid"
        # the report names every section the directory holds, with its size
        report = sprint(io -> Oblique.restartReport(f; io = io))
        @test all(s -> occursin(s.name, report) && occursin(string(s.nbytes), report),
                  f.sections)
        @test Oblique.restartInts(f, "grid.N") == [8, 6]
        @test Oblique.restartFloats(f, "grid.x0") == [0.0, 0.0]
        @test Oblique.restartFloats(f, "grid.x1") == [2.0, 1.5]

        keys = Oblique.restartKeys(f)
        @test keys == [Oblique.domainCellId(g, c) for c in cells]
        @test issorted(keys) && allunique(keys)
        @test length(keys) == 48                       # the interior; a ghost
        @test all(!Oblique.isGhost(g, c) for c in cells)   # ...is not in the file

        # the state, transposed: the file is record-per-cell so that a shared
        # file's writer can seek to one, and every value is the same BIT it was
        # in U
        U = Oblique.restartState(f)
        @test size(U) == (nv, length(cells))
        @test all(U[v, i] === d.U[cells[i], v]
                  for i in eachindex(cells), v = 1 : nv)

        Oblique.checkRestartGrid(f, g)
        Oblique.checkRestartEquation(f, d)
        @test occursin("48 cells", sprint(show, f))

        # The equation is named by what it computes: its layout, float type and
        # strategies, with no module prefix and no execution backend.
        sig = Oblique.restartInfo(f, "signature")
        @test sig == Oblique.equationSignature(d)
        @test startswith(sig, "Euler; dim 2; scalars 0; float Float64; ")
        @test !occursin("Exec", sig) && !occursin("Oblique.", sig)
        @test Oblique.restartInfo(f, "equation", nothing) === nothing
      end
    end
  end

  # A file from before signatures names its equation by Julia type, the backend
  # included. No equation of this version has that type, so it is refused, and
  # the message says why.
  @testset "a file from before signatures" begin
    mktempdir() do dir
      g     = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [2.0, 1.5])
      d     = stateFor(g)
      nv    = Oblique.nVars(d.physics)
      cells = Oblique.restartOrder(g)
      kv, _ = Oblique._restartInfoBlock(g, nv, Float64, length(cells), 0.5, 3,
                                    nothing, nothing, 0)
      push!(kv, "equation" => "Main.Oblique.FlowEqn{2, 0, Float64, Main.Oblique.SerialExec}")
      p = joinpath(dir, "old.obq")
      w = Oblique.createRestartFile(p)
      Oblique.writeSection!(w, "info", Vector{UInt8}(codeunits(Oblique._infoText(kv))))
      Oblique.writeSection!(w, "key",   Int64,   cells, 1,  (c, _) -> Oblique.domainCellId(g, c))
      Oblique.writeSection!(w, "state", Float64, cells, nv, (c, k) -> d.U[c, k])
      Oblique.closeRestartFile!(w)

      Oblique.openRestartFile(p) do f
        @test Oblique.restartInfo(f, "signature", nothing) === nothing
        @test occursin("before equations had signatures",
                       msgOf(() -> Oblique.checkRestartEquation(f, d)))
      end
    end
  end

  # --- the key IS the mesh, on an octree -------------------------------------
  #
  # A factor of twenty-four: a leaf costs eight bytes here against the 192
  # the .vtu's points-per-cell layout spends on the same statement in 3D. That is
  # only true if the eight bytes really do carry the leaf, which is what
  # 'octreeUnkey' is checked for.
  @testset "an octree's mesh is its key array" begin
    @test Oblique.octreeUnkey(Oblique.octreeKey((0,), 0, Val(1)), Val(1)) == ((0,), 0)
    for D in (1, 2, 3), l = 0 : 5
      n = 1 << l
      for _ = 1 : 8
        ijk = ntuple(_ -> rand(0 : n-1), D)
        @test Oblique.octreeUnkey(Oblique.octreeKey(ijk, l, Val(D)), Val(D)) == (ijk, l)
      end
    end
    @test_throws ErrorException Oblique.octreeUnkey(0, Val(2))

    mktempdir() do dir
      g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 6,
                          refine = (x, l) -> x[1] < 0.5)
      d  = stateFor(g)
      p  = Oblique.restartFileName(dir, 1)
      Oblique.writeRestartFile(p, g, d.U, 0.5, 1; equation = d)

      Oblique.openRestartFile(p) do f
        cells = Oblique.restartOrder(g)
        @test Oblique.restartSection(f, "key").nbytes == 8 * length(cells)     # 8 B a leaf
        @test Oblique.restartInts(f, "grid.maxLevel") == [6]
        @test Oblique.restartFloats(f, "grid.x1") == [1.0, 1.0]

        leaves = [Oblique.octreeUnkey(k, Val(2)) for k in Oblique.restartKeys(f)]
        want   = Set((ntuple(dd -> g.cellIJK[c, dd], 2), Int(g.cellLevel[c]))
                     for c in cells)
        @test Set(leaves) == want
        @test length(leaves) == length(want)     # ...and it is a mesh, not a bag
        @test any(l -> l[2] != 4, leaves)        # the mesh really is non-uniform
        Oblique.checkRestartGrid(f, g)
      end
    end
  end

  # --- a body is recorded as ANSWERS, never as itself ----------------
  @testset "the body is verified, not serialised" begin
    mktempdir() do dir
      geom = Oblique.CSGDiff(Oblique.Box(Oblique.SmallVec(0.1, 0.1), Oblique.SmallVec(0.9, 0.9);
                                 tag = 1),
                         Oblique.Sphere(Oblique.SmallVec(0.5, 0.5), 0.2; tag = 2))
      g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
      Oblique.embedBoundary!(g, geom;
                         names = Dict(Int8(1) => :outer, Int8(2) => :hole),
                         redistribute = false)
      d = stateFor(g)
      p = Oblique.restartFileName(dir, 2)
      Oblique.writeRestartFile(p, g, d.U, 0.5, 2; equation = d, geometry = geom)

      Oblique.openRestartFile(p) do f
        # A covered cell is a GHOST and holds no solution, but it is
        # still a leaf of the tree and the key array is what carries the tree.
        # So the file names the owned LEAVES: more cells than the solver
        # advances, and some of them of zero fluid volume.
        cells   = Oblique.restartOrder(g)
        covered = count(c -> Oblique.isOwnedCovered(g.cut, c), 1 : g.nInteriorCells)
        @test length(cells) < g.nCells
        @test covered > 0
        @test length(cells) == count(c -> Oblique.isOwned(g, c), 1 : g.nCells) + covered
        @test count(c -> Oblique.cellVolume(g, c) == 0.0, cells) == covered

        pr = Oblique.restartProbes(f)
        @test length(pr.points) == Oblique.RESTART_PROBES
        @test length(pr.distance) == Oblique.RESTART_PROBES
        @test any(x -> x < 0, pr.distance) && any(x -> x > 0, pr.distance)
        @test Set(pr.tag) == Set(Int64[1, 2])        # both surfaces are sampled
        @test all(all(0.0 .<= x .<= 1.0) for x in pr.points)

        # the same body passes EXACTLY -- no tolerance
        Oblique.checkRestartGeometry(f, geom)
        # ...and one moved by a hundredth of a cell does not
        moved = Oblique.CSGDiff(Oblique.Box(Oblique.SmallVec(0.1, 0.1), Oblique.SmallVec(0.9, 0.9);
                                    tag = 1),
                            Oblique.Sphere(Oblique.SmallVec(0.5, 0.5), 0.2 + 6.0e-4;
                                       tag = 2))
        @test occursin("different body",
                       msgOf(() -> Oblique.checkRestartGeometry(f, moved)))
        # a surface RENAMED is caught by the tag, the distance being unchanged
        retagged = Oblique.CSGDiff(Oblique.Box(Oblique.SmallVec(0.1, 0.1),
                                       Oblique.SmallVec(0.9, 0.9); tag = 1),
                               Oblique.Sphere(Oblique.SmallVec(0.5, 0.5), 0.2; tag = 3))
        @test occursin("different surface tag",
                       msgOf(() -> Oblique.checkRestartGeometry(f, retagged)))
      end
    end
  end

  # --- the pieces of a decomposed run reassemble into the serial file --------
  #
  # The rank-count gate below, without a reader: each rank writes its OWNED
  # cells under their GLOBAL keys, so sorting the union by key has to give the
  # serial file's arrays back -- the same numbers in the same order, bit for bit.
  # What it is really checking is that the key names the same physical cell
  # whoever holds it.
  @testset "per-rank pieces reassemble bit for bit" begin
    mktempdir() do dir
      N, x0, x1 = [16, 12], [0.0, 0.0], [1.6, 1.2]
      gs = Oblique.CartesianGrid(N, x0, x1)
      ps = joinpath(dir, "serial.obq")
      ds = stateFor(gs)
      nv = Oblique.nVars(ds.physics)
      Oblique.writeRestartFile(ps, gs, ds.U, 0.25, 7; equation = ds)
      Ks, Ss = Oblique.openRestartFile(ps) do f
        (Oblique.restartKeys(f), Oblique.restartState(f))
      end

      for (np, procs) in ((2, (2,1)), (3, (3,1)), (4, (2,2)))
        dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = np, procs = procs,
                                         haloDepth = 2)
        grids, world = Oblique.loopbackGrids(dec)
        Oblique.lockstep(world) do r
          dr = stateFor(grids[r])
          Oblique.writeRestartFile(joinpath(dir, "p$(np)_$(r-1).obq"), grids[r],
                               dr.U, 0.25, 7; equation = dr)
        end
        K = Int64[]
        S = Matrix{Float64}(undef, nv, 0)
        for r = 0 : np-1
          k, s = Oblique.openRestartFile(joinpath(dir, "p$(np)_$(r).obq")) do f
            (Oblique.restartKeys(f), Oblique.restartState(f))
          end
          append!(K, k)
          S = hcat(S, s)
        end
        perm = sortperm(K)
        @test K[perm] == Ks                          # the same cells, once each
        @test all(S[v, perm[i]] === Ss[v, i]
                  for i in eachindex(Ks), v = 1 : nv)
      end
    end
  end

  # --- everything it must refuse ---------------------------------------------
  #
  # Written as damage done to a file that IS good, so each case differs from a
  # readable one in exactly one way. That is what makes the message attributable:
  # a reader that refused everything would pass this testset too, which is why the
  # good file is opened first as the control.
  @testset "what it refuses" begin
    mktempdir() do dir
      g  = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [2.0, 1.5])
      d  = stateFor(g)
      p  = joinpath(dir, "good.obq")
      Oblique.writeRestartFile(p, g, d.U, 0.25, 3; equation = d)
      good = read(p)
      @test msgOf(() -> Oblique.openRestartFile(close, p)) == ""      # the control

      damaged(name, bytes) = (q = joinpath(dir, name); write(q, bytes); q)

      # not one of ours
      @test occursin("not an Oblique restart file",
                     msgOf(() -> Oblique.openRestartFile(
                       damaged("alien.obq", vcat(b"NOTOBQ\r\n", good[9:end])))))

      # ...and the one corruption a magic number can be made to name itself
      @test occursin("line ending has been translated",
                     msgOf(() -> Oblique.openRestartFile(
                       damaged("crlf.obq", vcat(good[1:6], b"\n", good[8:end])))))

      # a job killed while writing
      @test occursin("truncated",
                     msgOf(() -> Oblique.openRestartFile(
                       damaged("short.obq", good[1 : end-40]))))

      # ...and the commoner form of the same accident: the preamble is patched
      # LAST, so a file whose directory was never written says so itself
      part = joinpath(dir, "part.obq")
      close(Oblique.createRestartFile(part).fid)
      @test occursin("no directory", msgOf(() -> Oblique.openRestartFile(part)))

      # one bit, in the payload: the length is still right, so nothing but the
      # checksum can see it -- and the sections that were not touched still read
      st = Oblique.openRestartFile(f -> Oblique.restartSection(f, "state"), p)
      flipped = copy(good)
      flipped[st.offset + 9] = xor(flipped[st.offset + 9], 0x01)
      Oblique.openRestartFile(damaged("flip.obq", flipped)) do f
        @test Oblique.restartKeys(f) == Oblique.openRestartFile(Oblique.restartKeys, p)
        @test occursin("fails its checksum", msgOf(() -> Oblique.restartState(f)))
      end

      # a version from the future
      newer = copy(good)
      newer[9] = UInt8(Oblique.RESTART_VERSION + 1)
      @test occursin("this build reads up to",
                     msgOf(() -> Oblique.openRestartFile(damaged("future.obq", newer))))

      # things that are not there
      @test occursin("has no section", msgOf(() -> Oblique.openRestartFile(p) do f
                                               Oblique.readSection(f, "nope") end))
      @test occursin("records no", msgOf(() -> Oblique.openRestartFile(p) do f
                                           Oblique.restartInfo(f, "nope") end))
      @test occursin("does not exist",
                     msgOf(() -> Oblique.openRestartFile(joinpath(dir, "nofile.obq"))))

      # a different equation, a different mesh, a different grid TYPE
      d2 = stateFor(g; flux = Oblique.AUSMFlux())
      @test occursin("equation's behaviour", msgOf(() -> Oblique.openRestartFile(p) do f
                                                Oblique.checkRestartEquation(f, d2) end))
      g2 = Oblique.CartesianGrid([8, 7], [0.0, 0.0], [2.0, 1.5])
      @test occursin("owned ones", msgOf(() -> Oblique.openRestartFile(p) do f
                                           Oblique.checkRestartGrid(f, g2) end))
      go = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
      @test occursin("was written from a", msgOf(() -> Oblique.openRestartFile(p) do f
                                                  Oblique.checkRestartGrid(f, go) end))
      # and a 3D file against a 2D grid
      g3d = Oblique.CartesianGrid([4, 4, 4], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
      d3  = stateFor(g3d, 3)
      p3  = joinpath(dir, "three.obq")
      Oblique.writeRestartFile(p3, g3d, d3.U, 0.0, 0; equation = d3)
      @test occursin("3D and the grid is 2D",
                     msgOf(() -> Oblique.openRestartFile(p3) do f
                             Oblique.checkRestartGrid(f, g) end))

      # THE ONE IT CANNOT SEE, stated rather than left to be discovered: the key
      # set is a statement about the mesh's TOPOLOGY, so a box of the same shape
      # in a different place passes it. What catches that is the info block, which
      # is why the mesh's coordinates are in the file at all.
      g3 = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [2.0, 1.6])
      Oblique.openRestartFile(p) do f
        @test msgOf(() -> Oblique.checkRestartGrid(f, g3)) == ""
        @test Oblique.restartFloats(f, "grid.x1") != [2.0, 1.6]
      end

      # a malformed info entry is refused at WRITE time, not read time
      @test_throws ErrorException Oblique._infoText(["a" => "one\ntwo"])
      @test_throws ErrorException Oblique._infoText(["a=b" => "one"])
    end
  end

  # A newer solver started from older data: a file whose equation is named
  # differently is refused, and read when the run is told not to check it, which
  # prints both names. What the override does not skip is what decides whether
  # the file's cells can be read into this run at all.
  @testset "the equation check can be overridden" begin
    mktempdir() do dir
      g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [2.0, 1.5])
      for side in keys(g.boundaryGroup)
        Oblique.setBC!(g, side, Oblique.SlipWall())
      end
      d = stateFor(g)
      Oblique.sync!(d)
      Oblique.writeRestart(d, dir)

      d2 = stateFor(g; flux = Oblique.AUSMFlux())
      fill!(d2.U, 0.0)
      @test occursin("equation's behaviour", msgOf(() -> Oblique.readRestart!(d2, dir, 0)))

      log = joinpath(dir, "log.txt")
      open(log, "w") do io
        redirect_stdout(() -> Oblique.readRestart!(d2, dir, 0; checkEquation = false), io)
      end
      said = read(log, String)
      @test occursin("not checked", said)
      @test occursin("flux RoeFlux", said) && occursin("flux AUSMFlux", said)
      own = [Oblique.isOwned(g, c) for c = 1 : g.nCells]
      @test d2.U[own, :] == d.U[own, :]

      reacting = Oblique.Problem(Oblique.Euler(dim = 2, nScalars = 1,
                                       thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0,
                                                                        gamma_u = 1.4,
                                                                        Q = 1.0e6)),
                             Oblique.FiniteVolume(flux = Oblique.RoeFlux(),
                                              reconstruction = Oblique.BarthJespersen(),
                                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
      d3 = testRun(reacting, Oblique.MUSCLHancock(), g)
      @test occursin("variables per cell", msgOf(() ->
                       redirect_stdout(() -> Oblique.readRestart!(d3, dir, 0; checkEquation = false),
                                       devnull)))
    end
  end

  # --- the scalars are text, and text is exact -------------------------------
  #
  # The whole info block rests on '%.17g' round-tripping a Float64, which is the
  # same fact the VTK writer's ascii encoding rests on. Checked on the values that would
  # break it if it did not.
  @testset "the scalars survive being text" begin
    for x in (0.0, -0.0, 1.0, nextfloat(1.0), prevfloat(1.0), 0.1, 1/3,
              1e-300, 5e-324, 1.7976931348623157e308, Float64(pi),
              -2.2250738585072014e-308, 1.0e5 + 1.0e4 * sin(3.1))
      @test parse(Float64, Oblique._infoNum(x)) === x
    end
    @test Oblique._infoNum(7) == "7"
    @test Oblique._infoVec([1, 2, 3]) == "1 2 3"
  end

  # --- domainBox, which the probes are placed in -----------------------------
  #
  # The two grids that store their box answer from it; the generic method reduces
  # over the owned cells' vertices, and on a mesh whose box IS stored the two have
  # to agree -- which is the only way to check the reduction at all.
  @testset "domainBox" begin
    g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [2.0, 1.5])
    @test Oblique.domainBox(g) == (Oblique.SmallVec(0.0, 0.0), Oblique.SmallVec(2.0, 1.5))
    lo, hi = invoke(Oblique.domainBox, Tuple{Oblique.Grid{2}}, g)
    @test lo ≈ Oblique.SmallVec(0.0, 0.0) && hi ≈ Oblique.SmallVec(2.0, 1.5)

    o = Oblique.OctreeGrid([-1.0, 0.5], [1.0, 2.5]; level = 3)
    @test Oblique.domainBox(o) == (Oblique.SmallVec(-1.0, 0.5), Oblique.SmallVec(1.0, 2.5))
    lo, hi = invoke(Oblique.domainBox, Tuple{Oblique.Grid{2}}, o)
    @test lo ≈ Oblique.SmallVec(-1.0, 0.5) && hi ≈ Oblique.SmallVec(1.0, 2.5)

    u = smallUnstruct()              # the grid that has only the generic method
    lo, hi = Oblique.domainBox(u)
    @test lo ≈ Oblique.SmallVec(0.0, 0.0) && hi ≈ Oblique.SmallVec(1.0, 0.5)
  end

  # --- an UnstructGrid stores no mesh, and says so ---------------------------
  @testset "an unstructured mesh is checked, not stored" begin
    mktempdir() do dir
      u  = smallUnstruct()
      d  = stateFor(u)
      p  = joinpath(dir, "u.obq")
      Oblique.writeRestartFile(p, u, d.U, 0.0, 0; equation = d)
      Oblique.openRestartFile(p) do f
        @test Oblique.restartGridKind(f) == "UnstructGrid"
        @test !haskey(f.info, "grid.N")       # nothing about the mesh is stored
        Oblique.checkRestartGrid(f, smallUnstruct())   # rebuilding it IS the check
        @test occursin("owned ones",
                       msgOf(() -> Oblique.checkRestartGrid(f, smallUnstruct(6, 5))))
      end
    end
  end
end
end

# ---------------------------------------------------------------------------
# What a restart file is FOR.
#
# The container above can only say that it round-trips. The gate here
# is the one that distinguishes a complete format from a plausible one: stop a
# run, write it, rebuild the problem, read it and carry on -- and get the run
# that was never interrupted, BIT FOR BIT. A lost digit does not announce
# itself; it comes back as a slightly different solution.
#
# Three things the gate is stated on, in order of what they add:
#
#   * a static CartesianGrid, where the driver rebuilds the mesh and the file
#     only has to check it;
#   * an ADAPTIVE octree, where the file rebuilds the mesh, because a leaf set
#     that followed the solution cannot be re-derived from the script. That is
#     'restartGrid', and it needs no mesh section: the key array IS the mesh;
#   * a CUT mesh, which is where the key array turned out to name more cells
#     than the solver advances. A covered cell is a GHOST and holds no
#     solution, but it is still a leaf of the tree -- and the tree is what the
#     keys have to carry, so the file names the owned LEAVES and not the owned
#     fluid cells. Rebuilding a cut mesh from the fluid keys alone fails inside
#     the builder, which is how this was found.
#
# The same gate then holds across a change of rank count: an N-rank run
# restarted on M ranks, for every N and M, has to reproduce the serial run on
# every owned cell. Nothing in the writer does anything for this -- each rank
# writes its own cells under their GLOBAL keys, which name a cell whoever
# holds it.
#
# A top-level function, for the reason given at '@asfunction' in common.jl.
function _restartRunTests()
@testset "restart, and continue" begin

  scheme = Oblique.MUSCLHancock()
  problemRun(; reconstruction = Oblique.BarthJespersen()) = eulerProblem(2; reconstruction = reconstruction)
  L = Oblique.layout(problemRun().physics)

  runOn(g; reconstruction = Oblique.BarthJespersen(), T = Float64, callbacks = ()) =
    Oblique.init(problemRun(; reconstruction), scheme, g;
             ws = Oblique.Workspace(90 * max(g.nCells, g.nFaces, 8), T = T),
             control = Oblique.StepControl(cfl = 0.3), callbacks = callbacks)

  wallsOn!(g) = for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end

  # Written against the centroid, so no decomposition and no rebuild of the
  # mesh can change the field it sets.
  function blastOn!(integ; centre = (0.5, 0.5), radius = 0.2)
    g, th = integ.grid, TEST_GAS
    for c = 1 : g.nCells
      x   = Oblique.cellCentroid(g, c)
      hot = (x[1]-centre[1])^2 + (x[2]-centre[2])^2 < radius^2
      rho = hot ? 1.0   : 0.125
      P   = hot ? 1.0e6 : 1.0e5
      integ.U[c, L.irho]   = rho
      integ.U[c, L.irhou] .= 0.0
      integ.U[c, L.irhoEt] = rho * th.Cv * P / (rho * th.R)
    end
    return integ
  end

  # Every owned cell's state, keyed by identity: the only form in which two
  # runs on different rank counts are comparable at all.
  function byKey(integ)
    grid = integ.grid
    out  = Dict{Int64,Vector{Float64}}()
    for c = 1 : grid.nCells
      Oblique.isOwned(grid, c) || continue
      out[Oblique.domainCellId(grid, c)] = [integ.U[c, v] for v in axes(integ.U, 2)]
    end
    return out
  end

  # isequal, not ==, so that -0.0 and 0.0 stay the different numbers they are:
  # the claim is bit identity and not agreement to a tolerance.
  sameState(a, b) =
    keys(a) == keys(b) && all(isequal(a[k], b[k]) for k in keys(a))

  msgOf(f) = try
    f()
    ""
  catch e
    sprint(showerror, e)
  end

  # --- a static mesh: write, read, continue ----------------------------------
  #
  # The driver rebuilds the grid from its own script, so all the file has to do
  # is carry U, the time and the step -- and 'checkRestartGrid' confirms that
  # the script produced the same mesh.
  @testset "a continued run is the run that was interrupted" begin
    mktempdir() do dir
      N, x0, x1 = [16, 12], [0.0, 0.0], [1.6, 1.2]
      tMid, tEnd = 1.5e-5, 4.0e-5

      setup = function(; callbacks = ())
        g = Oblique.CartesianGrid(N, x0, x1)
        wallsOn!(g)
        return blastOn!(runOn(g; callbacks); centre = (0.8, 0.6))
      end

      iA = setup()
      tA = Oblique.solve!(iA, tEnd)

      iB = setup(callbacks = (Oblique.Restart(dir),))
      tB = Oblique.solve!(iB, tMid)
      n = Oblique.latestRestartStep(dir)
      @test n > 0
      @test Oblique.restartPieces(dir, n) == [Oblique.restartFileName(dir, n)]

      iC = setup()
      Oblique.openRestartFile(f -> Oblique.checkRestartGrid(f, iC.grid), Oblique.restartFileName(dir, n))
      r = Oblique.readRestart!(iC, dir, n)
      @test r.time === tB                     # %.17g round-trips a Float64
      @test r.step == n
      @test iC.t === r.time && iC.step == r.step    # and the run's clock is set
      # U is back exactly, and V, the ghosts and the halo are consistent with it
      @test sameState(byKey(iB), byKey(iC))
      @test all(iB.V[c,k] === iC.V[c,k] for c = 1:iB.grid.nCells, k in axes(iB.V, 2))

      tC = Oblique.solve!(iC, tEnd)
      @test tC === tA
      @test sameState(byKey(iA), byKey(iC))
    end
  end

  # --- an adaptive mesh: the file rebuilds the MESH too ----------------------
  #
  # This is the case restart exists for and the one that decides the format. A
  # leaf set that followed the solution is not in any script, so 'restartGrid'
  # builds it back out of the key array -- 8 bytes a leaf, no mesh section --
  # and the continued run has to regrid on the steps the interrupted one would
  # have, which is what 'startStep' carries across.
  @testset "an adaptive mesh comes back out of the key array" begin
    mktempdir() do dir
      base, cap = 3, 5
      tMid, tEnd = 2.0e-5, 5.0e-5

      adapt() = Oblique.Adaptation(
        criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
        minLevel = base, maxLevel = cap, refineAbove = 0.05, coarsenBelow = 0.01,
        bufferLayers = 1, interval = 2, prolongation = Oblique.LimitedLinear())
      venkat = Oblique.Venkatakrishnan(0.3)

      start = function(extra = ())
        g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = base, maxLevel = cap)
        wallsOn!(g)
        ad = adapt()
        integ = blastOn!(runOn(g; reconstruction = venkat, callbacks = (Oblique.Regrid(ad), extra...)))
        Oblique.sync!(integ)
        for _ = 1 : (cap - base)
          Oblique.regrid!(integ, ad)
          blastOn!(integ)
          Oblique.sync!(integ)
        end
        return integ
      end

      iA = start()
      gA = iA.grid
      tA = Oblique.solve!(iA, tEnd)

      iB = start((Oblique.Restart(dir),))
      gB = iB.grid
      tB = Oblique.solve!(iB, tMid)
      n = Oblique.latestRestartStep(dir)

      # The mesh, from the keys alone. Not a tolerance: the same leaf set in the
      # same order, and a tree whose own invariants hold.
      gC  = Oblique.restartGrid(dir, n)
      @test gC.nInteriorCells == gB.nInteriorCells
      @test all(Oblique.domainCellId(gC, c) === Oblique.domainCellId(gB, c)
                for c = 1 : gC.nInteriorCells)
      @test Oblique.checkOctreeInvariants(gC) > 0        # a refined mesh, not a uniform one
      @test gC.maxLevel == gB.maxLevel && gC.x0 == gB.x0 && gC.x1 == gB.x1

      wallsOn!(gC)
      iC = runOn(gC; reconstruction = venkat, callbacks = (Oblique.Regrid(adapt()),))
      r  = Oblique.readRestart!(iC, dir, n)
      @test r.time === tB
      @test sameState(byKey(iB), byKey(iC))

      tC = Oblique.solve!(iC, tEnd)
      @test tC === tA
      @test gC.nInteriorCells == gA.nInteriorCells
      @test sameState(byKey(iA), byKey(iC))

      # The step count the file carries is what aligns the continued run's
      # regrids with the interrupted run's, and it matters exactly when the stop
      # did not land on a multiple of the interval. Both halves are a statement
      # about what it does, and which one runs is decided by where the stop fell.
      gD  = Oblique.restartGrid(dir, n)
      wallsOn!(gD)
      iD  = runOn(gD; reconstruction = venkat, callbacks = (Oblique.Regrid(adapt()),))
      rD  = Oblique.readRestart!(iD, dir, n)
      iD.step = 0                                  # the count started again
      Oblique.solve!(iD, tEnd)
      if rD.step % adapt().interval == 0
        @test sameState(byKey(iA), byKey(iD))
      else
        @test !sameState(byKey(iA), byKey(iD))
      end
    end
  end

  # --- a cut mesh: the file names LEAVES, not fluid cells --------------------
  #
  # A covered cell is a ghost, so it is not owned and carries no
  # solution -- but it is still a leaf of the tree, and the key array is how the
  # tree survives. Writing only the fluid cells produces a file whose keys are
  # not a tiling, and 'restartGrid' fails inside the mesh builder rather than
  # returning a mesh with holes in it.
  @testset "a cut mesh restarts, and the keys are its leaves" begin
    mktempdir() do dir
      geom()   = Oblique.Sphere([0.5, 0.5], 0.17; tag = 1)
      names    = Dict(Int8(1) => :body)
      tMid, tEnd = 8.0e-6, 2.5e-5

      setup = function(; body = geom(), callbacks = ())
        gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
        Oblique.embedBoundary!(gg, body; names = names)
        wallsOn!(gg)
        return runOn(gg; callbacks)
      end

      iA = blastOn!(setup(); centre = (0.15, 0.5), radius = 0.12)
      Oblique.sync!(iA)
      tA = Oblique.solve!(iA, tEnd)

      iB = blastOn!(setup(callbacks = (Oblique.Restart(dir),)); centre = (0.15, 0.5),
                    radius = 0.12)
      gB = iB.grid
      Oblique.sync!(iB)
      Oblique.solve!(iB, tMid)
      n = Oblique.latestRestartStep(dir)

      # The file names every leaf this rank owns, which is more than it advances.
      nCovered = count(c -> Oblique.isOwnedCovered(gB.cut, c), 1 : gB.nInteriorCells)
      nOwned   = count(c -> Oblique.isOwned(gB, c), 1 : gB.nCells)
      @test nCovered > 0
      @test length(Oblique.restartOrder(gB)) == nOwned + nCovered
      @test Oblique.openRestartFile(Oblique.restartCellCount, Oblique.restartFileName(dir, n)) ==
            nOwned + nCovered

      # so the tree comes back whole, and the body is re-embedded on it rather
      # than stored (the cut geometry is a pure function of the body).
      gC  = Oblique.restartGrid(dir, n)
      @test gC.nInteriorCells == gB.nInteriorCells
      Oblique.embedBoundary!(gC, geom(); names = names)
      wallsOn!(gC)
      @test length(gC.cut) == length(gB.cut)
      iC = runOn(gC)
      Oblique.readRestart!(iC, dir, n)
      tC = Oblique.solve!(iC, tEnd)
      @test tC === tA
      @test sameState(byKey(iA), byKey(iC))

      # A body that is not the one the solution was computed against is refused
      # by the probe record, and a mesh with no body at all by its absence.
      iD = setup(body = Oblique.Sphere([0.5, 0.5], 0.18; tag = 1))
      @test occursin("written against a different body",
                     msgOf(() -> Oblique.readRestart!(iD, dir, n)))

      gE = Oblique.restartGrid(dir, n)
      wallsOn!(gE)
      @test occursin("this grid has none",
                     msgOf(() -> Oblique.readRestart!(runOn(gE), dir, n)))
    end
  end

  # --- the interval, and what the solver layer refuses -----------------------
  @testset "periodic output, and what it refuses" begin
    mktempdir() do dir
      g  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.2, 1.0])
      wallsOn!(g)

      # 'interval' counts steps, and a run always leaves a file at its last one.
      sub = joinpath(dir, "series")
      d   = blastOn!(runOn(g; callbacks = (Oblique.Restart(sub; interval = 2),)))
      Oblique.solve!(d, 2.0e-4)
      last = Oblique.latestRestartStep(sub)
      steps = sort([Oblique.openRestartFile(Oblique.restartStep, joinpath(sub, f))
                    for f in readdir(sub)])
      @test steps == unique(steps)
      @test all(s % 2 == 0 for s in steps if s != last)
      @test last in steps && length(steps) >= 2

      # Each file holds the state at its own step, so an earlier one continues
      # to the same place as a later one.
      mid = steps[max(1, length(steps) - 1)]
      g2  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.2, 1.0])
      wallsOn!(g2)
      d2  = runOn(g2)
      Oblique.readRestart!(d2, sub, mid)
      Oblique.solve!(d2, 2.0e-4)
      @test sameState(byKey(d), byKey(d2))

      # A problem whose type parameters select different behaviour.
      @test occursin("equation's behaviour",
                     msgOf(() -> Oblique.readRestart!(runOn(g; reconstruction = Oblique.Venkatakrishnan(0.3)),
                                                  sub, mid)))

      # A different float type: a continuation may not change precision.
      @test occursin("may not change precision",
                     msgOf(() -> Oblique.readRestart!(runOn(g; T = Float32), sub, mid)))

      # A mesh the file does not name every cell of.
      big = Oblique.CartesianGrid([14, 10], [0.0, 0.0], [1.4, 1.0])
      wallsOn!(big)
      @test occursin("owned cells",
                     msgOf(() -> Oblique.readRestart!(runOn(big), sub, mid)))

      # A mesh the file names too FEW cells of is the same statement read the
      # other way: the coverage count is reduced across ranks before it is
      # compared, so it holds decomposed as well.
      small = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.2, 0.8])
      wallsOn!(small)
      @test occursin("not the same domain",
                     msgOf(() -> Oblique.readRestart!(runOn(small), sub, mid)))

      # A grid whose mesh is the driver's script is not rebuilt from the file.
      @test occursin("not determined by the solution",
                     msgOf(() -> Oblique.restartGrid(sub, mid)))

      # And a directory with nothing in it says so rather than returning an
      # empty list to something that would then divide by it.
      empty = joinpath(dir, "empty")
      mkpath(empty)
      @test occursin("holds no restart file", msgOf(() -> Oblique.latestRestartStep(empty)))
      @test occursin("no file for step", msgOf(() -> Oblique.restartPieces(empty, 3)))
    end
  end

  # --- the restart is not the Euler equation's ------------------------------
  #
  # Diffusion has its own time-step rule and the same integrator and callbacks.
  # Its run also carries a cached factorisation, so a continuation on a rebuilt
  # mesh builds its own rather than answering with the interrupted run's matrix.
  @testset "a diffusion run restarts too" begin
    mktempdir() do dir
      setup = function(; callbacks = ())
        problem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 20.0,
                                                                  rhoCapacity = 3.0e6)),
                              Oblique.DiffusionFV())
        g  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [0.12, 0.10])
        for k in keys(g.boundaryGroup)
          Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
        end
        Oblique.setBC!(g, :left, Oblique.FixedValue(900.0))
        integ = Oblique.init(problem, Oblique.ImplicitEuler(Oblique.DirectLU()), g;
                         ws = Oblique.Workspace(80 * g.nCells),
                         control = Oblique.StepControl(fo = 5.0), callbacks = callbacks)
        fill!(integ.U, 300.0)
        return integ
      end

      iA = setup()
      tA = Oblique.solve!(iA, 60.0)

      iB = setup(callbacks = (Oblique.Restart(dir),))
      Oblique.solve!(iB, 20.0)
      n = Oblique.latestRestartStep(dir)

      iC = setup()
      Oblique.readRestart!(iC, dir, n)
      tC = Oblique.solve!(iC, 60.0)
      gA = iA.grid
      @test tC === tA
      @test maximum(iA.U) > 300.0                  # the wall did reach the mesh
      @test all(iA.U[c,1] === iC.U[c,1] for c = 1 : gA.nCells if Oblique.isOwned(gA, c))
    end
  end

  # --- the same gate across a change of rank count ---------------------------
  #
  # The writer does nothing for this. Every rank sorts its OWN cells by a key it
  # computes locally and writes its own file; the reader takes the cells it owns
  # from whichever piece holds them. So an N-rank run restarts on M ranks for
  # any N and M, and what it produces is the serial run, bit for bit, on every
  # owned cell -- which is the only statement about a decomposed solution this
  # codebase makes anywhere.
  @testset "a restart crosses rank counts" begin
    mktempdir() do dir
      N, x0, x1  = [16, 12], [0.0, 0.0], [1.6, 1.2]
      tMid, tEnd = 1.5e-5, 4.0e-5
      splits = Dict(1 => (1,1), 2 => (2,1), 3 => (3,1), 4 => (2,2))
      decFor(np) = Oblique.CartesianDecomposition(N, x0, x1; nRanks = np,
                                              procs = splits[np],
                                              haloDepth = Oblique.haloDepth(problemRun(), scheme))

      # the reference, undecomposed and straight through
      g0  = Oblique.CartesianGrid(N, x0, x1)
      wallsOn!(g0)
      i0  = blastOn!(runOn(g0); centre = (0.8, 0.6))
      Oblique.solve!(i0, tEnd)
      want = byKey(i0)

      for nWrite in (1, 2, 3, 4)
        sub = joinpath(dir, "w$nWrite")
        gsW, wW = Oblique.loopbackGrids(decFor(nWrite))
        foreach(wallsOn!, gsW)
        isW = [blastOn!(runOn(g; callbacks = (Oblique.Restart(sub),)); centre = (0.8, 0.6))
               for g in gsW]
        Oblique.lockstep(wW) do r
          Oblique.solve!(isW[r], tMid)
        end
        n = Oblique.latestRestartStep(sub)
        @test length(Oblique.restartPieces(sub, n)) == nWrite

        for nRead in (1, 2, 3, 4)
          gsR, wR = Oblique.loopbackGrids(decFor(nRead))
          foreach(wallsOn!, gsR)
          isR = [runOn(g) for g in gsR]
          Oblique.lockstep(wR) do r
            Oblique.readRestart!(isR[r], sub, n)
            Oblique.solve!(isR[r], tEnd)
          end
          got = Dict{Int64,Vector{Float64}}()
          for r = 1 : nRead
            merge!(got, byKey(isR[r]))
          end
          @test sameState(want, got)
        end
      end
    end
  end

  # The same on a mesh OpenFOAM made, periodic on every side, cut by
  # OpenFOAM's owner and by bisection: the copies across a pair are halo cells,
  # written by no rank, and a rank count is a cut like any other.
  @testset "an imported periodic mesh restarts on another rank count and cell order" begin
    mktempdir() do dir
      problem3 = eulerProblem(3; reconstruction = Oblique.BarthJespersen())
      run3(g; callbacks = ()) =
        Oblique.init(problem3, scheme, g; ws = Oblique.Workspace(90 * max(g.nCells, g.nFaces)),
                 control = Oblique.StepControl(cfl = 0.3), callbacks = callbacks)
      function pulse!(integ)
        g, physics = integ.grid, integ.problem.physics
        for c = 1 : g.nCells
          x = Oblique.cellCentroid(g, c)
          b = exp(-sum((x[d] - 0.3)^2 for d = 1:3) / 0.04)
          Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2 * (1 + 0.5b), [60.0, 30.0, -20.0],
                                         1.0e5 * (1 + b) / (1.2 * (1 + 0.5b) * TEST_GAS.R),
                                         Float64[])
        end
        return integ
      end
      tMid, tEnd = 1.0e-4, 2.5e-4
      gg = Oblique.readPolyMesh(foamFixture("cyclicCube8"))
      i0 = pulse!(run3(gg))
      Oblique.solve!(i0, tEnd)
      want = byKey(i0)
      ownerFor(np) = np == 4 ? Oblique.readCellDecomposition(foamFixture("cyclicCube8")) :
                               Oblique.bisectionPartition(gg, np)
      piecesFor(np) = Oblique.loopbackUnstructGrids(gg, ownerFor(np);
                                                haloDepth = Oblique.haloDepth(problem3, scheme))

      for nWrite in (1, 4)
        sub = joinpath(dir, "w$nWrite")
        gsW, wW = piecesFor(nWrite)
        isW = [pulse!(run3(g; callbacks = (Oblique.Restart(sub),))) for g in gsW]
        Oblique.lockstep(wW) do r
          Oblique.solve!(isW[r], tMid)
        end
        n = Oblique.latestRestartStep(sub)
        @test n > 0 && length(Oblique.restartPieces(sub, n)) == nWrite
        for nRead in (1, 3, 4)
          nRead == nWrite && continue
          gsR, wR = piecesFor(nRead)
          isR = [run3(g) for g in gsR]
          Oblique.lockstep(wR) do r
            Oblique.readRestart!(isR[r], sub, n)
            Oblique.solve!(isR[r], tEnd)
          end
          got = Dict{Int64,Vector{Float64}}()
          for r = 1 : nRead
            merge!(got, byKey(isR[r]))
          end
          @test sameState(want, got)
        end
      end

      # A file holds each cell under its given number in any cell order, so a
      # run on the mesh renumbered continues the given order's file as the
      # given order's run does.
      sub = joinpath(dir, "w1")
      n   = Oblique.latestRestartStep(sub)
      for order in (Oblique.MortonOrder(), Oblique.ReverseCuthillMcKee())
        im = run3(Oblique.readPolyMesh(foamFixture("cyclicCube8"); cellOrder = order))
        Oblique.readRestart!(im, sub, n)
        Oblique.solve!(im, tEnd)
        @test sameState(want, byKey(im))
      end
    end
  end

  # --- a change of rank count on the mesh that needs it ----------------------
  #
  # An adaptive octree is where a restart is worth having and where the leaf set
  # has to come out of the file. Decomposed, the pieces are read by ranks that
  # do not hold the cells that wrote them, and the tree is rebuilt from the
  # union of their keys before the new split is cut.
  @testset "an adaptive octree restarts on another rank count" begin
    mktempdir() do dir
      base, cap  = 3, 5
      tMid, tEnd = 2.0e-5, 5.0e-5
      venkat = Oblique.Venkatakrishnan(0.3)
      adapt() = Oblique.Adaptation(
        criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
        minLevel = base, maxLevel = cap, refineAbove = 0.05, coarsenBelow = 0.01,
        bufferLayers = 1, interval = 2, prolongation = Oblique.LimitedLinear())
      runO(g; extra = ()) =
        runOn(g; reconstruction = venkat, callbacks = (Oblique.Regrid(adapt()), extra...))

      tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = base, maxLevel = cap)
      cut(t, np) = Oblique.loopbackOctreeGrids(t, Oblique.mortonPartition(t, np);
                     haloDepth = Oblique.haloDepth(problemRun(reconstruction = venkat), scheme))

      # np pieces, initialised and adapted to the initial condition.
      function pieces(t, np; extra = () -> ())
        gs, world = cut(t, np)
        foreach(wallsOn!, gs)
        is = [blastOn!(runO(g; extra = extra())) for g in gs]
        ad = adapt()
        Oblique.lockstep(world) do r
          Oblique.sync!(is[r])
        end
        for _ = 1 : (cap - base)
          Oblique.lockstep(world) do r
            Oblique.regrid!(is[r], ad)
            blastOn!(is[r])
            Oblique.sync!(is[r])
          end
        end
        return gs, is, world
      end

      gs0, is0, w0 = pieces(tree(), 1)
      Oblique.lockstep(w0) do r
        Oblique.solve!(is0[r], tEnd)
      end
      want = byKey(is0[1])

      for nWrite in (1, 3)
        sub = joinpath(dir, "o$nWrite")
        gsW, isW, wW = pieces(tree(), nWrite; extra = () -> (Oblique.Restart(sub),))
        Oblique.lockstep(wW) do r
          Oblique.solve!(isW[r], tMid)
        end
        n  = Oblique.latestRestartStep(sub)
        ps = Oblique.restartPieces(sub, n)
        @test length(ps) == nWrite

        for nRead in (1, 2, 4)
          rest = Oblique.restartGrid(ps)           # the union of the pieces' keys
          gsR, wR = cut(rest, nRead)
          foreach(wallsOn!, gsR)
          isR  = [runO(g) for g in gsR]
          Oblique.lockstep(wR) do r
            Oblique.readRestart!(isR[r], ps)
            Oblique.solve!(isR[r], tEnd)
          end
          got = Dict{Int64,Vector{Float64}}()
          for r = 1 : nRead
            merge!(got, byKey(isR[r]))
          end
          @test sameState(want, got)
        end
      end
    end
  end

  # --- a cut mesh, decomposed, restarted on another rank count --------------
  #
  # The case the restart exists for, and the one that puts every part of it
  # in one run: a body, a decomposition, a tree rebuilt from the pieces and
  # a change of rank count. A covered leaf belongs to exactly one rank (its
  # '-1'/'-2' marker), so it is named by exactly one piece and the union of the
  # keys is a tiling again.
  @testset "a decomposed cut run restarts on another rank count" begin
    mktempdir() do dir
      body()     = Oblique.Sphere([0.5, 0.5], 0.17; tag = 1)
      names      = Dict(Int8(1) => :body)
      tMid, tEnd = 2.0e-5, 5.0e-5
      tree()     = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)

      # 'embedBoundary!' is a collective on a decomposed grid, and the halo it
      # needs is the body's rather than the scheme's.
      function pieces(t, np)
        gs, world = Oblique.loopbackOctreeGrids(t, Oblique.mortonPartition(t, np);
                      haloDepth = Oblique.embeddedHaloDepth(problemRun(), scheme))
        Oblique.lockstep(world) do r
          Oblique.embedBoundary!(gs[r], body(); names = names)
        end
        for g in gs; wallsOn!(g); end
        return gs, world
      end

      gs0, w0 = pieces(tree(), 1)
      is0 = [blastOn!(runOn(g); centre = (0.1, 0.5)) for g in gs0]
      Oblique.lockstep(w0) do r
        Oblique.sync!(is0[r])
        Oblique.solve!(is0[r], tEnd)
      end
      want = byKey(is0[1])
      @test length(gs0[1].cut) > 0

      for nWrite in (1, 3)
        sub = joinpath(dir, "c$nWrite")
        gsW, wW = pieces(tree(), nWrite)
        isW = [blastOn!(runOn(g; callbacks = (Oblique.Restart(sub),)); centre = (0.1, 0.5))
               for g in gsW]
        Oblique.lockstep(wW) do r
          Oblique.sync!(isW[r])
          Oblique.solve!(isW[r], tMid)
        end
        ps = Oblique.restartPieces(sub, Oblique.latestRestartStep(sub))
        @test length(ps) == nWrite

        for nRead in (1, 2, 4)
          gsR, wR = pieces(Oblique.restartGrid(ps), nRead)
          isR = [runOn(g) for g in gsR]
          Oblique.lockstep(wR) do r
            Oblique.readRestart!(isR[r], ps)
            Oblique.solve!(isR[r], tEnd)
          end
          got = Dict{Int64,Vector{Float64}}()
          for r = 1 : nRead
            merge!(got, byKey(isR[r]))
          end
          @test sameState(want, got)
        end
      end
    end
  end

  # --- one shared file, and it is the serial file -----------------------------
  #
  # The gate is not "it reads back": it is 'cmp'. A shared file holds the bytes a
  # one-rank run would have written, so the rank count that produced it is not
  # in it anywhere -- which is the condition a single file must meet, and
  # the only thing that makes one worth more than N.
  #
  # What it costs is that the file's order is NOT the partition's: cells ascend
  # by 'domainCellId' and a rank owns a stretch of the Morton curve, so a rank's
  # cells land in a few separate runs of the file. Each run is one write at a
  # computed offset, and no state is communicated at all.
  @testset "a shared file is the serial file, byte for byte" begin
    mktempdir() do dir
      N, x0, x1 = [16, 12], [0.0, 0.0], [1.6, 1.2]
      splits = Dict(1 => (1,1), 2 => (2,1), 3 => (3,1), 4 => (2,2))

      hd = Oblique.haloDepth(problemRun(), scheme)
      gs = Oblique.CartesianGrid(N, x0, x1)
      is = blastOn!(runOn(gs); centre = (0.8, 0.6))
      ref = joinpath(dir, "serial.obq")
      Oblique.writeRestartFile(ref, gs, is.U, 0.25, 7; equation = is)
      want = read(ref)

      for np in (1, 2, 3, 4)
        dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = np, procs = splits[np],
                                         haloDepth = hd)
        grids, world = Oblique.loopbackGrids(dec)
        isp = [blastOn!(runOn(g); centre = (0.8, 0.6)) for g in grids]
        p = joinpath(dir, "shared$np.obq")
        Oblique.lockstep(world) do r
          Oblique.writeRestartFileShared(p, grids[r], isp[r].U, 0.25, 7; equation = isp[r])
        end
        @test read(p) == want
      end

      # ...and a rank writes a handful of stretches rather than one per cell,
      # which is what makes an offset write worth doing at all.
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 4, procs = (2,2),
                                       haloDepth = hd)
      grids, world = Oblique.loopbackGrids(dec)
      runs = zeros(Int, 4)
      owned = zeros(Int, 4)
      Oblique.lockstep(world) do r
        cells = Oblique.restartOrder(grids[r])
        keys  = Int64[Oblique.domainCellId(grids[r], c) for c in cells]
        order = Oblique.restartGlobalOrder(grids[r], keys)
        runs[r]  = length(Oblique._restartRuns(order.index))
        owned[r] = length(cells)
      end
      @test sum(owned) == prod(N)
      @test all(1 .<= runs .<= 8)          # stretches, not cells
    end
  end

  # --- the same on the meshes that need it ------------------------------------
  #
  # A refined octree and a cut mesh, because those are where the file's order
  # and the partition's differ most: the key is an identity that packs a coarse
  # cell below its own children, while 'mortonPartition' cuts the Morton curve,
  # so a rank's cells come out as one run per level it holds.
  @testset "a shared octree file, cut and refined" begin
    mktempdir() do dir
      body()  = Oblique.Sphere([0.5, 0.5], 0.17; tag = 1)
      names   = Dict(Int8(1) => :body)
      tree()  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                               refine = (p, l) -> p[1] < 0.5)
      gs = tree()
      Oblique.embedBoundary!(gs, body(); names = names)
      wallsOn!(gs)
      is = blastOn!(runOn(gs); centre = (0.15, 0.5), radius = 0.12)
      ref = joinpath(dir, "serial.obq")
      Oblique.writeRestartFile(ref, gs, is.U, 0.5, 3; equation = is, geometry = body())
      want = read(ref)
      @test length(gs.cut) > 0

      for np in (1, 2, 3, 4)
        t = tree()
        grids, world = Oblique.loopbackOctreeGrids(t, Oblique.mortonPartition(t, np);
                         haloDepth = Oblique.embeddedHaloDepth(problemRun(), scheme))
        Oblique.lockstep(world) do r
          Oblique.embedBoundary!(grids[r], body(); names = names)
        end
        for g in grids; wallsOn!(g); end
        isp = [blastOn!(runOn(g); centre = (0.15, 0.5), radius = 0.12) for g in grids]
        p = joinpath(dir, "shared$np.obq")
        Oblique.lockstep(world) do r
          Oblique.writeRestartFileShared(p, grids[r], isp[r].U, 0.5, 3;
                                     equation = isp[r], geometry = body())
        end
        @test read(p) == want
      end
    end
  end

  # --- the read still checks every byte it passes ----------------------------
  #
  # A shared file is the whole domain, so 'readRestart!' streams the state and
  # keeps its own cells instead of materialising it -- one block rather than one
  # file. What that must not cost is the checksum, which still covers the WHOLE
  # section, because the pass reads all of it.
  @testset "a streamed read still fails on a flipped bit" begin
    mktempdir() do dir
      g  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.2, 1.0])
      wallsOn!(g)
      d  = blastOn!(runOn(g))
      p  = Oblique.restartFileName(dir, 4)
      Oblique.writeRestartFile(p, g, d.U, 0.25, 4; equation = d)
      @test msgOf(() -> Oblique.readRestart!(runOn(g), p)) == ""               # control

      st  = Oblique.openRestartFile(f -> Oblique.restartSection(f, "state"), p)
      bad = joinpath(dir, "bad.obq")
      raw = read(p)
      raw[st.offset + 1] ⊻= 0x01            # one bit, inside the payload
      write(bad, raw)
      @test filesize(bad) == filesize(p)
      @test occursin("fails its checksum",
                     msgOf(() -> Oblique.readRestart!(runOn(g), bad)))
    end
  end

  # --- the layout, and what it refuses ---------------------------------------
  @testset "the shared layout is a permutation, and refuses a shared cell" begin
    mktempdir() do dir
      N, x0, x1 = [12, 10], [0.0, 0.0], [1.2, 1.0]
      hd = Oblique.haloDepth(problemRun(), scheme)
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 3, procs = (3,1),
                                       haloDepth = hd)
      grids, world = Oblique.loopbackGrids(dec)

      # Every global position is claimed exactly once, which is the whole of
      # what makes the disjoint writes disjoint.
      got = [Int64[] for _ = 1:3]
      tot = zeros(Int, 3)
      Oblique.lockstep(world) do r
        cells = Oblique.restartOrder(grids[r])
        keys  = Int64[Oblique.domainCellId(grids[r], c) for c in cells]
        order = Oblique.restartGlobalOrder(grids[r], keys)
        got[r] = order.index
        tot[r] = order.total
        @test issorted(order.index)
      end
      @test all(t -> t == prod(N), tot)
      @test sort!(vcat(got...)) == collect(1:prod(N))

      # A key two ranks both claim has no layout, and BOTH of them say so --
      # the refusal is reached after the gathers, so no rank is left in one.
      msgs = ["", ""]
      dec2 = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 2, procs = (2,1),
                                        haloDepth = hd)
      g2, w2 = Oblique.loopbackGrids(dec2)
      mine = [Int64[1, 2, 3], Int64[3, 4, 5]]
      Oblique.lockstep(w2) do r
        msgs[r] = msgOf(() -> Oblique.restartGlobalOrder(g2[r], mine[r]))
      end
      @test all(m -> occursin("belongs to one rank", m), msgs)
    end
  end

  # --- run! writes one file, and a run continues from it ---------------------
  #
  # The rank-count gate again, through a shared file: the reader needs nothing for it,
  # because there is nothing about the file to tell apart from a serial one.
  @testset "a run restarts from a shared file" begin
    mktempdir() do dir
      N, x0, x1  = [16, 12], [0.0, 0.0], [1.6, 1.2]
      tMid, tEnd = 1.5e-5, 4.0e-5
      splits = Dict(1 => (1,1), 2 => (2,1), 3 => (3,1), 4 => (2,2))
      decFor(np) = Oblique.CartesianDecomposition(N, x0, x1; nRanks = np,
                                              procs = splits[np],
                                              haloDepth = Oblique.haloDepth(problemRun(), scheme))

      g0  = Oblique.CartesianGrid(N, x0, x1)
      wallsOn!(g0)
      i0 = blastOn!(runOn(g0); centre = (0.8, 0.6))
      Oblique.solve!(i0, tEnd)
      want = byKey(i0)

      for nWrite in (1, 3)
        sub = joinpath(dir, "s$nWrite")
        gsW, wW = Oblique.loopbackGrids(decFor(nWrite))
        foreach(wallsOn!, gsW)
        isW = [blastOn!(runOn(g; callbacks = (Oblique.Restart(sub; shared = true),));
                        centre = (0.8, 0.6)) for g in gsW]
        Oblique.lockstep(wW) do r
          Oblique.solve!(isW[r], tMid)
        end
        n = Oblique.latestRestartStep(sub)
        # One file, and it carries no rank in its name because it holds no rank.
        @test Oblique.restartPieces(sub, n) == [Oblique.restartFileName(sub, n)]
        @test length(filter(f -> endswith(f, ".obq"), readdir(sub))) == 1

        for nRead in (1, 2, 4)
          gsR, wR = Oblique.loopbackGrids(decFor(nRead))
          foreach(wallsOn!, gsR)
          isR = [runOn(g) for g in gsR]
          Oblique.lockstep(wR) do r
            Oblique.readRestart!(isR[r], sub, n)
            Oblique.solve!(isR[r], tEnd)
          end
          got = Dict{Int64,Vector{Float64}}()
          for r = 1 : nRead
            merge!(got, byKey(isR[r]))
          end
          @test sameState(want, got)
        end
      end
    end
  end
end
end
@asfunction _restartTests()
@asfunction _restartRunTests()
