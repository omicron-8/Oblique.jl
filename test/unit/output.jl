# VTK output: the writers, the encodings, precision and series, decimated
# output, and one gathered file.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
# The arrays are raw binary in an appended section,
# optionally deflated, and the ASCII encoding survives as a third spelling of the
# SAME array descriptions.
#
# That third spelling is what this testset is for, and it is why ':ascii' was
# kept rather than deleted. A binary encoding has nothing to check it against on
# its own: the numbers are not readable, and a wrong offset produces a picture
# instead of an error. Writing the file every way from one description and
# demanding that they hold the same numbers EXACTLY is a gate none of them could
# state alone -- and it is exact, not approximate, because '%.17g' round-trips a
# Float64 and deflate is lossless, so a difference of one bit has somewhere to
# show up.
#
# A top-level function, for the reason given at '@asfunction' in common.jl -- it
# builds five grids.
function _vtkEncodingTests()
@testset "VTK encodings" begin

  ENCS = (:binary, :compressed, :ascii)

  # Write the same thing every way, check each file's own structure, and require
  # that they agree. Every assertion here holds of every file the writers
  # produce, so it is stated once rather than per grid type.
  function allEncodings(write!, ext)
    got = Dict{Symbol,Vector{NamedTuple}}()
    mktempdir() do dir
      for e in ENCS
        write!(dir, String(e), e)
        f      = joinpath(dir, "out$(e).$ext")
        got[e] = readVTKArrays(f)
        hdr    = vtkHeaderText(f)

        # the one attribute whose absence is invisible until an array exceeds 4 GB
        @test occursin("header_type=\"UInt64\"", hdr)
        @test occursin("compressor=\"vtkZLibDataCompressor\"", hdr) == (e === :compressed)

        if e === :ascii
          @test vtkAppendedLayout(f) === nothing     # no payload at all
          @test !occursin("format=\"appended\"", hdr)
        else
          @test !occursin("format=\"ascii\"", hdr)
          @test occursin("<AppendedData encoding=\"raw\">", String(read(f)))
          # the declared offsets are the running total of what precedes them...
          lay = vtkAppendedLayout(f)
          @test lay.offsets == cumsum(vcat(0, lay.lengths))[1:end-1]
          # ...the payload ends where the file does: nothing hidden between two
          # arrays, nothing left over after the last...
          @test lay.start + lay.offsets[end] + lay.lengths[end] +
                length("\n  </AppendedData>\n</VTKFile>\n") == lay.nbytes + 1
          # ...and every offset is the fixed width the back-patch writes into
          @test all(length(m.captures[1]) == Oblique.VTK_OFFSET_WIDTH
                    for m in eachmatch(r"offset=\"(\d+)\"/>", hdr))
        end
      end
    end

    B = got[:binary]
    for e in (:compressed, :ascii)
      A = got[e]
      @test [(x.name, x.ncomp) for x in B] == [(x.name, x.ncomp) for x in A]
      @test all(typeof(B[i].vals) == typeof(A[i].vals) for i in eachindex(B))
      @test all(B[i].vals == A[i].vals for i in eachindex(B))          # EXACTLY
    end
    return B
  end

  named(B) = Dict(a.name => a for a in B if !isempty(a.name))

  @testset "a bad encoding is refused" begin
    g = Oblique.CartesianGrid([4, 3], [0.0, 0.0], [1.0, 1.0])
    mktempdir() do dir
      @test_throws ErrorException Oblique.outputVTK(g, 0.0, dir; encoding = :bianry)
    end
  end

  @testset "rectilinear" begin
    N, x0, x1 = [7, 5], [0.0, 0.0], [1.4, 1.0]
    g   = Oblique.CartesianGrid(N, x0, x1)
    idf = Float64[Oblique.isGhost(g, c) ? -1.0 : Float64(Oblique.domainCellId(g, c)) for c = 1:g.nCells]
    # a value with a full mantissa, so the ascii path has 17 digits to get right
    vel = Float64[10.0*c + k + 0.1234567890123456 for c = 1:g.nCells, k = 1:2]

    B = allEncodings("vtr") do dir, t, e
      Oblique.outputVTK(g, t, dir, [(name = "id", var = idf)],
                                [(name = "U",  var = vel)]; encoding = e)
    end
    d   = named(B)
    own = [Oblique.cellOfGlobalIJK(g, (i, j)) for j = 1:N[2] for i = 1:N[1]]

    @test d["id"].vals == idf[own]                       # the array that went in
    @test d["U"].vals  == vcat([[vel[c,1], vel[c,2], 0.0] for c in own]...)
    @test d["X"].vals  == [x0[1] + (x1[1]-x0[1])/N[1]*i for i = 0:N[1]]
    @test d["Z"].vals  == [0.0]                          # 2D: one point in z
  end

  @testset "unstructured" begin
    ug  = smallUnstruct(6, 4)
    uid = Float64[Oblique.isGhost(ug, c) ? -1.0 : Float64(Oblique.domainCellId(ug, c))
                  for c = 1:ug.nCells]

    B = allEncodings("vtu") do dir, t, e
      Oblique.outputVTK(ug, t, dir, [(name = "id", var = uid)]; encoding = e)
    end
    d     = named(B)
    cells = [c for c = 1:ug.nCells if Oblique.isOwned(ug, c)]

    @test B[1].vals == vcat([[ug.vertCoord[v,1], ug.vertCoord[v,2], 0.0]
                             for v = 1:ug.nVerts]...)    # the unnamed Points array
    @test d["connectivity"].vals ==
          Int64[v - 1 for c in cells for v in Oblique.entries(ug.cellVerts, c)]
    @test d["offsets"].vals[end] == length(d["connectivity"].vals)
    @test all(==(0x09), d["types"].vals)                 # VTK_QUAD, as a UInt8
    @test d["id"].vals == uid[cells]
  end

  @testset "octree" begin
    g   = Oblique.OctreeGrid([0.0,0.0], [1.0,0.6]; level = 2, maxLevel = 3,
                         refine = (x, l) -> x[1] < 0.5)
    rho = Float64[sqrt(Float64(c)) for c = 1:g.nCells]

    B = allEncodings("vtu") do dir, t, e
      Oblique.outputVTK(g, t, dir, [(var = rho, name = "rho")]; encoding = e)
    end
    d     = named(B)
    cells = [c for c = 1:g.nCells if Oblique.isOwned(g, c)]

    @test d["rho"].vals   == rho[cells]
    @test d["level"].vals == Float64[g.cellLevel[c] for c in cells]
    @test all(==(0x08), d["types"].vals)                 # VTK_PIXEL
    # points per cell, in cell-then-corner order -- which is what makes the
    # connectivity the identity permutation rather than a list to be built
    @test d["connectivity"].vals == collect(0 : 4*length(cells) - 1)
    @test B[1].vals == vcat([[Oblique.cellVertex(g,c,i)[1], Oblique.cellVertex(g,c,i)[2], 0.0]
                             for c in cells for i = 1:4]...)

    g3 = Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 1)
    B3 = allEncodings("vtu") do dir, t, e
      Oblique.outputVTK(g3, t, dir; encoding = e)
    end
    d3 = named(B3)
    @test all(==(0x0b), d3["types"].vals)                # VTK_VOXEL
    @test length(B3[1].vals) == 3 * 8 * 8                # 8 cells, 8 corners each
  end

  # Deflate works in fixed 32768-byte blocks, so everything above -- where the
  # largest array is a few KB -- exercises the one-block case only. The block
  # table, the PARTIAL last block, and the offsets of every array that follows a
  # multi-block one need a mesh with several.
  #
  # The mesh is REFINED rather than uniform for a reason worth stating: a uniform
  # level-6 tree has 4096 cells, and 4096*4*3*8 bytes is exactly 12 blocks -- so
  # a uniform mesh at any level tests the full-block path twice and the partial
  # one never. This one has 2368 cells and 6.94 blocks of points, which is what
  # makes 'lastBlockSize' load-bearing here; get it wrong and the tail of the
  # points array decodes to something else, which the exact comparison sees.
  @testset "arrays spanning many blocks" begin
    g   = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 5, maxLevel = 6,
                         refine = (x, l) -> x[1] < 0.45)
    rho = Float64[1.0 + 0.1*sin(0.017*c) for c = 1:g.nCells]

    B = allEncodings("vtu") do dir, t, e
      Oblique.outputVTK(g, t, dir, [(var = rho, name = "rho")]; encoding = e)
    end
    cells = [c for c = 1:g.nCells if Oblique.isOwned(g, c)]
    nb    = length(B[1].vals) * 8
    @test length(B[1].vals) == 3 * 4 * length(cells)
    @test nb > 6 * Oblique.VTK_BLOCK_BYTES                 # several blocks...
    @test mod(nb, Oblique.VTK_BLOCK_BYTES) != 0            # ...and the last is partial
    @test named(B)["rho"].vals == rho[cells]
    @test B[1].vals == vcat([[Oblique.cellVertex(g,c,i)[1], Oblique.cellVertex(g,c,i)[2], 0.0]
                             for c in cells for i = 1:4]...)
  end
end
end

# ---------------------------------------------------------------------------
# Single-precision visualisation arrays, and a '.pvd'
# collection so a run opens as one time series.
#
# The precision gate is not "is it smaller" -- it is that 'Float32' is a
# LOSSY choice made deliberately, so what the file holds must be exactly
# 'Float32.(what went in)' and nothing subtler, in all three encodings; and that
# the mesh it cannot represent is REFUSED rather than written wrong. A Float32
# coordinate on a domain far from the origin does not look wrong in a picture,
# it moves a cell.
function _vtkPrecisionAndSeriesTests()
@testset "VTK precision and series" begin

  @testset "single precision" begin
    N, x0, x1 = [7, 5], [0.0, 0.0], [1.4, 1.0]
    g   = Oblique.CartesianGrid(N, x0, x1)
    idf = Float64[Oblique.isGhost(g, c) ? -1.0 : Float64(Oblique.domainCellId(g, c)) for c = 1:g.nCells]
    vel = Float64[10.0*c + k + 0.1234567890123456 for c = 1:g.nCells, k = 1:2]
    own = [Oblique.cellOfGlobalIJK(g, (i, j)) for j = 1:N[2] for i = 1:N[1]]

    mktempdir() do dir
      arrays = NamedTuple[]
      for e in (:binary, :compressed, :ascii)
        Oblique.outputVTK(g, "s$e", dir, [(name = "id", var = idf)],
                                      [(name = "U",  var = vel)];
                       encoding = e, precision = :single)
        f = joinpath(dir, "outs$e.vtr")
        d = readVTKNamed(f)

        # declared, stored and read back as Float32 -- not merely rounded
        @test occursin("type=\"Float32\" Name=\"id\"", vtkHeaderText(f))
        @test eltype(d["id"].vals) === Float32
        @test eltype(d["X"].vals)  === Float32
        # ...and EXACTLY the rounding of what went in, which is the whole claim
        @test d["id"].vals == Float32.(idf[own])
        @test d["U"].vals  == Float32.(vcat([[vel[c,1], vel[c,2], 0.0] for c in own]...))
        push!(arrays, (enc = e, a = readVTKArrays(f)))
      end
      # the three encodings still agree with each other at single precision:
      # %.9g round-trips a Float32 exactly, so this stays == and not isapprox
      A = [x.a for x in arrays]
      @test all(A[1][i].vals == A[2][i].vals == A[3][i].vals for i in eachindex(A[1]))

      Oblique.outputVTK(g, "d", dir, [(name = "id", var = idf)], [(name = "U", var = vel)])
      @test filesize(joinpath(dir, "outsbinary.vtr")) < filesize(joinpath(dir, "outd.vtr"))
    end
  end

  # A master declares no format and no offset, so it is the same file whichever
  # ENCODING its pieces use -- but it does declare the TYPE, so it is not the
  # same file at a different precision. This is the piece/master contract that
  # has been broken once here already.
  @testset "a master declares the pieces' precision" begin
    N, x0, x1 = [8, 6], [0.0, 0.0], [1.6, 1.2]
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 4, procs = (2,2), haloDepth = 2)
    grids, world = Oblique.loopbackGrids(dec)
    mktempdir() do dir
      Oblique.lockstep(world) do r
        f = Float64[Float64(c) for c = 1:grids[r].nCells]
        Oblique.outputVTK(grids[r], 0.0, dir, [(name = "f", var = f)]; precision = :single)
      end
      master = read(joinpath(dir, "out0.0.pvtr"), String)
      @test occursin("<PDataArray type=\"Float32\" Name=\"f\"/>", master)
      @test occursin("<PDataArray type=\"Float32\" Name=\"X\"/>", master)   # and the coords
      @test !occursin("Float64", master)
      # the pieces agree with what the master says they are
      for r = 0:3
        @test occursin("type=\"Float32\" Name=\"f\"",
                       vtkHeaderText(joinpath(dir, "out0.0_$r.vtr")))
      end
    end

    ug = smallUnstruct(6, 4)
    grids2, world2 = Oblique.loopbackUnstructGrids(ug, Oblique.blockPartition(ug, 3); haloDepth = 1)
    mktempdir() do dir
      Oblique.lockstep(world2) do r
        f = Float64[Float64(c) for c = 1:grids2[r].nCells]
        Oblique.outputVTK(grids2[r], 0.0, dir, [(name = "f", var = f)]; precision = :single)
      end
      master = read(joinpath(dir, "out0.0.pvtu"), String)
      @test occursin("<PDataArray type=\"Float32\" Name=\"f\"/>", master)
      @test occursin("<PDataArray type=\"Float32\" NumberOfComponents=\"3\"/>", master)
      @test !occursin("Float64", master)
    end
  end

  @testset "a mesh single precision cannot resolve is refused" begin
    mktempdir() do dir
      # the SAME mesh, once at the origin and once a million units away: the
      # cell is 1/256 wide either way, and Float32's spacing out there is 0.12
      near = Oblique.CartesianGrid([256,256], [0.0, 0.0], [1.0, 1.0])
      far  = Oblique.CartesianGrid([256,256], [1.0e6, 1.0e6], [1.0e6 + 1, 1.0e6 + 1])

      @test_throws ErrorException Oblique.outputVTK(far, 0.0, dir; precision = :single)
      Oblique.outputVTK(near, 1.0, dir; precision = :single)     # fine at the origin
      Oblique.outputVTK(far,  2.0, dir; precision = :double)     # fine in double
      @test isfile(joinpath(dir, "out1.0.vtr"))
      @test isfile(joinpath(dir, "out2.0.vtr"))

      @test_throws ErrorException Oblique.outputVTK(near, 3.0, dir; precision = :flat32)
    end
  end

  # A '.pvd' names every output with its TIME, which is what makes a directory of
  # files one series. It carries the physical time and not the filename tag,
  # because every driver in this repository passes the step number as the tag.
  @testset "a .pvd collection" begin
    mktempdir() do dir
      pvd = Oblique.PVDCollection(dir, "run")
      g   = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 2)
      for (k, t) in enumerate((0.0, 0.25, 0.5))
        rho = Float64[Float64(c) + t for c = 1:g.nCells]
        Oblique.outputVTK(g, k - 1, dir, [(name = "rho", var = rho)];
                       collection = pvd, timestep = t)
      end
      txt = read(Oblique.pvdFile(pvd), String)
      @test length(collect(eachmatch(r"<DataSet ", txt))) == 3
      @test all(occursin("timestep=\"$t", txt) for t in ("0", "0.25", "0.5"))
      # every file it names exists, and is the one a viewer should open
      files = [m.captures[1] for m in eachmatch(r"file=\"([^\"]+)\"", txt)]
      @test files == ["out0.vtu", "out1.vtu", "out2.vtu"]
      @test all(isfile(joinpath(dir, f)) for f in files)
      # ...and it is rewritten whole each time, so a killed run still has one
      @test occursin("</Collection>", txt)
    end

    # decomposed: the series names the MASTER, not this rank's piece, and only
    # rank 0 writes it
    N, x0, x1 = [8, 6], [0.0, 0.0], [1.6, 1.2]
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 4, procs = (2,2), haloDepth = 2)
    grids, world = Oblique.loopbackGrids(dec)
    mktempdir() do dir
      pvds = [Oblique.PVDCollection(dir, "run") for _ = 1:4]
      for k = 1:2
        Oblique.lockstep(world) do r
          f = Float64[Float64(c) for c = 1:grids[r].nCells]
          Oblique.outputVTK(grids[r], k - 1, dir, [(name = "f", var = f)];
                         collection = pvds[r], timestep = 0.5 * (k - 1))
        end
      end
      @test isfile(joinpath(dir, "run.pvd"))
      txt = read(joinpath(dir, "run.pvd"), String)
      @test [m.captures[1] for m in eachmatch(r"file=\"([^\"]+)\"", txt)] ==
            ["out0.pvtr", "out1.pvtr"]
      @test length(pvds[1].entries) == 2          # rank 0 collected them...
      @test all(isempty(pvds[r].entries) for r = 2:4)   # ...and nobody else did
    end
  end
end
end

# ---------------------------------------------------------------------------
# Decimated output.
#
# The gate comes out exact rather than to a
# tolerance: a capped dump EQUALS the restriction of the full one -- the same
# restriction a regrid does, so the assertion is against '_remapCells!' itself
# rather than against a second implementation of the same average. That is what
# the reuse buys. What a cap must not be is a filter: dropping the leaves below
# a level leaves holes, and a picture with holes in it is a different mesh.
#
# A top-level function, for the reason given at '@asfunction' in common.jl: it
# builds a dozen grids.
function _decimationTests()
@testset "decimated output" begin

  # Two scalars and a vector, so the component order of the gathered table is
  # exercised rather than assumed, and a field with structure in it so a wrong
  # weight cannot pass by symmetry.
  function fieldsOn(g, D)
    n = g.nCells
    T = Float64[0.0 for _ = 1:n]
    P = Float64[0.0 for _ = 1:n]
    V = zeros(n, D)
    for c = 1:n
      p = Oblique.cellCentroid(g, c)
      T[c] = 10 * p[1] + p[2] + 0.3 * sin(17 * p[1]) * cos(11 * p[2])
      P[c] = 1.0e5 + 3 * p[1] * p[2]
      for d = 1:D
        V[c,d] = p[d] - 0.5
      end
    end
    return [(var = T, name = "T"), (var = P, name = "P")], [(var = V, name = "u")]
  end

  # The restricted arrays as one matrix, in the order '_capComponents!' uses.
  function capMatrix(g, L, sc, vc)
    cap    = Oblique._cappedLeaves(g, Oblique.LevelCap(L), sc, vc)
    sl, vl = Oblique._restrictedLists(g, cap, sc, vc)
    nv     = length(sc) + size(vc[1].var, 2)
    got    = Matrix{Float64}(undef, length(cap.level), nv)
    for k in eachindex(sc)
      got[:,k] = sl[k+1].var                       # sl[1] is the cap's own levels
    end
    for k = 1 : size(vc[1].var, 2)
      got[:, length(sc)+k] = vl[1].var[:,k]
    end
    return cap, got
  end

  # The same fields as one matrix over the grid's cells, for '_remapCells!'.
  function cellMatrix(g, sc, vc)
    U = Matrix{Float64}(undef, g.nCells, length(sc) + size(vc[1].var, 2))
    for k in eachindex(sc)
      U[:,k] = sc[k].var
    end
    for k = 1 : size(vc[1].var, 2)
      U[:, length(sc)+k] = vc[1].var[:,k]
    end
    return U
  end

  # A capped cell's identity, which is what a decomposed dump is matched by.
  capKeys(cap, D) =
    Int64[Oblique.octreeKey(ntuple(d -> cap.ijk[i,d], D), cap.level[i], D)
          for i in eachindex(cap.level)]

  ownedLeaves(g) = Int64[c for c = 1:g.nInteriorCells if Oblique._ownsLeaf(g, c)]
  fluidVolume(g) = sum(c -> Oblique.cellVolume(g, c), 1:g.nInteriorCells)
  msgOf(f) = try (f(); "") catch e; sprint(showerror, e) end

  # --- the gate ---------------------------------------------------------------
  @testset "a capped dump is the restriction of the full one" begin
    for (D, g) in ((Val(2), Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 6,
                                           refine = (p, l) -> p[1] < 0.5 && p[2] < 0.6)),
                   (Val(3), Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2,
                                           maxLevel = 4, refine = (p, l) -> p[1]+p[2] < 0.7)))
      sc, vc = fieldsOn(g, g.dim)
      U      = cellMatrix(g, sc, vc)
      owned  = ownedLeaves(g)

      # The scan groups the leaves by watching the capped identity change, which
      # is only a grouping because the leaves are STORED in Morton order.
      @test issorted(Int64[Oblique.mortonId(g, c) for c in owned])

      for L = g.maxLevel : -1 : 0
        cap, got = capMatrix(g, L, sc, vc)
        n        = length(cap.level)
        want     = Matrix{Float64}(undef, n, size(U, 2))
        Oblique._remapCells!(want, U, g, cap.level, cap.ijk, n, nothing)
        @test got == want                                  # bit for bit
        @test all(<=(L), cap.level)
        @test length(capKeys(cap, D)) == length(unique(capKeys(cap, D)))
        @test sort(cap.member) == owned    # every leaf in exactly one capped cell
      end

      # A cap at the finest level is the mesh itself, cell for cell...
      cap, got = capMatrix(g, g.maxLevel, sc, vc)
      @test length(cap.level) == length(owned)
      @test got == U[owned, :]

      # ...and coarsening all the way leaves one cell, holding the mean.
      cap0, got0 = capMatrix(g, 0, sc, vc)
      @test length(cap0.level) == 1
      @test got0[1,1] ≈ sum(c -> Oblique.cellVolume(g, c) * sc[1].var[c],
                            1:g.nInteriorCells) / fluidVolume(g)
    end
  end

  # A uniform field restricts to ITSELF -- exactly, not to round-off. That is
  # what the correction form about the first covering leaf is for, and it is the
  # same statement the regrid's restriction makes.
  @testset "a uniform field survives a cap" begin
    g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                        refine = (p, l) -> p[1] < 0.5)
    sc = [(var = fill(7.25, g.nCells), name = "T")]
    for L in (5, 4, 3, 2)
      cap   = Oblique._cappedLeaves(g, Oblique.LevelCap(L), sc, [])
      sl, _ = Oblique._restrictedLists(g, cap, sc, [])
      @test all(x -> x === 7.25, sl[2].var)
    end
  end

  # --- a cut mesh -------------------------------------------------------------
  #
  # The weights are the FLUID volumes, a covered leaf weighs exactly nothing,
  # and a capped cell with no fluid at all is not a cell of the picture -- which
  # is what the undecimated dump says about a covered cell too.
  @testset "a capped dump of a cut mesh" begin
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 6,
                       refine = (p, l) -> abs(hypot(p[1]-0.5, p[2]-0.5) - 0.22) < 0.1)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.22; tag = 1);
                       names = Dict(Int8(1) => :body), redistribute = false)
    @test count(c -> Oblique.isCoveredCell(g.cut, c), 1:g.nInteriorCells) > 0

    sc, vc = fieldsOn(g, 2)
    U      = cellMatrix(g, sc, vc)
    for L in (6, 5, 4, 3)
      cap, got = capMatrix(g, L, sc, vc)
      n        = length(cap.level)
      want     = Matrix{Float64}(undef, n, size(U, 2))
      Oblique._remapCells!(want, U, g, cap.level, cap.ijk, n, nothing)
      @test got == want
      @test all(i -> sum(j -> Oblique.cellVolume(g, Int(cap.member[j])), cap.range[i]) > 0.0,
                eachindex(cap.range))
      @test length(cap.member) < length(ownedLeaves(g)) || L == 6
    end

    # Coarsest of all: one cell, and its value is the fluid mean of the domain.
    cap, got = capMatrix(g, 0, sc, vc)
    @test got[1,1] ≈ sum(c -> Oblique.cellVolume(g, c) * sc[1].var[c],
                         1:g.nInteriorCells) / fluidVolume(g)
    @test fluidVolume(g) < prod(g.rootSize)      # the body really is in there
  end

  # --- decomposed -------------------------------------------------------------
  #
  # The file's cells are not the partition's: a capped cell can cover leaves on
  # two ranks, so the rank holding its lowest corner writes it and the others
  # send theirs. Doing it that way rather than by partial sums is what this test
  # is for -- the merged order is the serial order, so the value is the serial
  # VALUE, bit for bit, on any rank count and any partition.
  @testset "a capped dump is the same on every rank count" begin
    tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 6,
                            refine = (p, l) -> p[1] < 0.5 && p[2] < 0.6)
    scatter(t, n) = Int64[(c - 1) % n for c = 1:t.nInteriorCells]
    merged = 0

    for L in (6, 4, 3)
      g0        = tree()
      s0, v0    = fieldsOn(g0, 2)
      cap0, ref = capMatrix(g0, L, s0, v0)
      want      = Dict(k => ref[i,:] for (i, k) in enumerate(capKeys(cap0, Val(2))))

      for np in (2, 3, 4), owned in (:morton, :scattered)
        t     = tree()
        owner = owned === :morton ? Oblique.mortonPartition(t, np) :
                                    Oblique.siblingAligned(t, scatter(t, np))
        grids, world = Oblique.loopbackOctreeGrids(t, owner; haloDepth = 1)
        got = Dict{Int64,Vector{Float64}}()
        Oblique.lockstep(world) do r
          s, v     = fieldsOn(grids[r], 2)
          cap, mat = capMatrix(grids[r], L, s, v)
          merged  += count(i -> any(<(0), view(cap.member, cap.range[i])),
                           eachindex(cap.range))
          for (i, k) in enumerate(capKeys(cap, Val(2)))
            haskey(got, k) && error("two ranks wrote the capped cell ", k)
            got[k] = mat[i,:]
          end
        end
        @test keys(got) == keys(want)
        @test all(got[k] == want[k] for k in keys(want))      # bit for bit
      end
    end
    @test merged > 0            # capped cells really did straddle a seam
  end

  # --- what a '.vtu' of it looks like -----------------------------------------
  @testset "a capped file is a file" begin
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                       refine = (p, l) -> p[1] < 0.5)
    sc, vc = fieldsOn(g, 2)
    mktempdir() do dir
      cap, mat = capMatrix(g, 3, sc, vc)
      n = length(cap.level)
      @test n == 64                                  # level 3 is 8 x 8

      got = Dict{Symbol,Vector{NamedTuple}}()
      for e in (:binary, :compressed, :ascii)
        Oblique.outputVTK(g, String(e), dir, sc, vc; encoding = e, decimate = Oblique.LevelCap(3))
        f      = joinpath(dir, "out$e.vtu")
        got[e] = readVTKArrays(f)
        hdr    = vtkHeaderText(f)
        @test parse(Int, match(r"NumberOfCells=\"(\d+)\"", hdr).captures[1]) == n
        @test parse(Int, match(r"NumberOfPoints=\"(\d+)\"", hdr).captures[1]) == 4n

        d = readVTKNamed(f)
        @test d["T"].vals == mat[:,1]                # the restricted values
        @test d["P"].vals == mat[:,2]
        @test d["u"].vals == vec(permutedims(hcat(mat[:,3], mat[:,4], zeros(n))))
        @test all(==(3.0), d["level"].vals)          # the CAP's level, not the mesh's
        @test Int.(d["types"].vals) == fill(8, n)    # VTK_PIXEL
        @test Int.(d["offsets"].vals) == 4 .* (1:n)
      end

      # The encodings' gate again, through the decimated path: one description, three
      # encodings, the same numbers exactly.
      for e in (:compressed, :ascii)
        @test [(x.name, x.ncomp) for x in got[:binary]] == [(x.name, x.ncomp) for x in got[e]]
        @test all(got[:binary][i].vals == got[e][i].vals for i in eachindex(got[:binary]))
      end

      # And it stands in for a file with more cells in it, which is the point.
      Oblique.outputVTK(g, "full", dir, sc, vc)
      full = vtkHeaderText(joinpath(dir, "outfull.vtu"))
      @test parse(Int, match(r"NumberOfCells=\"(\d+)\"", full).captures[1]) ==
            length(ownedLeaves(g)) > n
      @test filesize(joinpath(dir, "outfull.vtu")) > filesize(joinpath(dir, "outbinary.vtu"))
    end
  end

  # --- the Cartesian half: a sample, not an average ---------------------------
  @testset "a stride writes the block it samples" begin
    N, x0, x1 = [16, 12], [0.0, 0.0], [1.6, 1.2]
    g = Oblique.CartesianGrid(N, x0, x1)
    sc, _ = fieldsOn(g, 2)
    mktempdir() do dir
      Oblique.outputVTK(g, 0, dir, sc; decimate = Oblique.Stride(4))
      v   = readVTKArrays(joinpath(dir, "out0.vtr"))
      hdr = vtkHeaderText(joinpath(dir, "out0.vtr"))
      @test parse.(Int, split(match(r"WholeExtent=\"([^\"]+)\"", hdr).captures[1])) ==
            [0, 4, 0, 3, 0, 0]

      # The coordinates are the block EDGES...
      @test v[1].vals ≈ [0.0, 0.4, 0.8, 1.2, 1.6]
      @test v[2].vals ≈ [0.0, 0.4, 0.8, 1.2]
      # ...and the value is the cell in the middle of each block, not its corner.
      want = Float64[sc[1].var[Oblique.cellOfGlobalIJK(g, (i, j))]
                     for j in (2, 6, 10), i in (2, 6, 10, 14)]
      @test v[4].vals == vec(permutedims(want))

      # A stride of one is the undecimated file, byte for byte -- which is the
      # sharpest statement there is that the block arithmetic reduces to the
      # cell arithmetic rather than merely agreeing with it.
      Oblique.outputVTK(g, 2, dir, sc)
      Oblique.outputVTK(g, 3, dir, sc; decimate = Oblique.Stride(1))
      @test read(joinpath(dir, "out2.vtr")) == read(joinpath(dir, "out3.vtr"))

      # A stride that does not divide the box still tiles it: the last block is
      # short, and its high edge is the domain's.
      g2 = Oblique.CartesianGrid([15, 12], x0, [1.5, 1.2])
      s2, _ = fieldsOn(g2, 2)
      Oblique.outputVTK(g2, 1, dir, s2; decimate = Oblique.Stride(4))
      w = readVTKArrays(joinpath(dir, "out1.vtr"))
      @test length(w[1].vals) == 5                   # 4 blocks: 1-4, 5-8, 9-12, 13-15
      @test w[1].vals[end] ≈ 1.5
      @test length(w[4].vals) == 4 * 3
      @test w[4].vals[end] == s2[1].var[Oblique.cellOfGlobalIJK(g2, (14, 10))]
    end
  end

  @testset "a slice is one plane of cells" begin
    N, x0, x1 = [8, 6, 4], [0.0, 0.0, 0.0], [0.8, 0.6, 0.4]
    g = Oblique.CartesianGrid(N, x0, x1)
    sc, _ = fieldsOn(g, 3)
    mktempdir() do dir
      Oblique.outputVTK(g, 0, dir, sc; decimate = Oblique.Slice(3, 0.25))
      f   = joinpath(dir, "out0.vtr")
      hdr = vtkHeaderText(f)
      v   = readVTKArrays(f)

      # The sliced direction keeps ONE point, at the centre of the cell the
      # values come from, so the plane stays where it is in space.
      @test parse.(Int, split(match(r"WholeExtent=\"([^\"]+)\"", hdr).captures[1])) ==
            [0, 8, 0, 6, 2, 2]
      @test v[3].vals ≈ [0.25]
      @test length(v[1].vals) == 9 && length(v[2].vals) == 7

      want = Float64[sc[1].var[Oblique.cellOfGlobalIJK(g, (i, j, 3))] for j = 1:6, i = 1:8]
      @test v[4].vals == vec(permutedims(want))

      # A 2D grid slices to a line, and the coordinate picks the cell it is in.
      g2 = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.8, 0.6])
      s2, _ = fieldsOn(g2, 2)
      Oblique.outputVTK(g2, 1, dir, s2; decimate = Oblique.Slice(2, 0.55))
      h2 = vtkHeaderText(joinpath(dir, "out1.vtr"))
      w  = readVTKArrays(joinpath(dir, "out1.vtr"))
      @test parse.(Int, split(match(r"WholeExtent=\"([^\"]+)\"", h2).captures[1])) ==
            [0, 8, 5, 5, 0, 0]
      @test w[2].vals ≈ [0.55]
      @test w[4].vals == Float64[s2[1].var[Oblique.cellOfGlobalIJK(g2, (i, 6))] for i = 1:8]
    end
  end

  # Decomposed, the pieces of a decimated '.vtr' tile the same coarse lattice
  # the serial file is, and a rank the plane misses writes no piece -- so the
  # master names fewer pieces than there are ranks, which nothing else here does.
  # 'single = false' because one file is what a decimated dump writes by default,
  # and pieces are what this testset is about.
  @testset "decimated pieces tile the serial file" begin
    N, x0, x1 = [16, 12], [0.0, 0.0], [1.6, 1.2]
    cases = ((Oblique.Stride(4),      (2, 2)),
             (Oblique.Stride(4),      (4, 1)),
             (Oblique.Stride(7),      (2, 2)),
             (Oblique.Slice(2, 0.75), (2, 2)),
             (nothing,            (2, 2)))
    mktempdir() do dir
      for (dec, procs) in cases
        np = prod(procs)
        gs = Oblique.CartesianGrid(N, x0, x1)
        Oblique.outputVTK(gs, "s", dir, fieldsOn(gs, 2)[1]; decimate = dec)
        ser  = readVTKNamed(joinpath(dir, "outs.vtr"))["T"].vals
        sHdr = vtkHeaderText(joinpath(dir, "outs.vtr"))

        dcp = Oblique.CartesianDecomposition(N, x0, x1; nRanks = np, procs = procs,
                                         haloDepth = 1)
        grids, world = Oblique.loopbackGrids(dcp)
        fs = [fieldsOn(g, 2)[1] for g in grids]
        Oblique.lockstep(world) do r
          Oblique.outputVTK(grids[r], "p", dir, fs[r]; decimate = dec, single = false)
        end

        master = read(joinpath(dir, "outp.pvtr"), String)
        listed = sort([m.captures[1] for m in eachmatch(r"Source=\"([^\"]+)\"", master)])
        onDisk = sort(filter(f -> startswith(f, "outp_"), readdir(dir)))
        @test listed == onDisk
        @test (length(listed) < np) == (dec isa Oblique.Slice)
        @test match(r"WholeExtent=\"([^\"]+)\"", master).captures[1] ==
              match(r"WholeExtent=\"([^\"]+)\"", sHdr).captures[1]

        got = Float64[]
        for f in listed
          append!(got, readVTKNamed(joinpath(dir, f))["T"].vals)
        end
        @test sort(got) == sort(ser)                 # the same cells, once each
        foreach(f -> rm(joinpath(dir, f)), onDisk)
      end
    end
  end

  # --- what it refuses --------------------------------------------------------
  #
  # Each decimation reads a structure only one grid type has, so the wrong pair
  # is refused by name rather than answered with a wrong picture.
  @testset "what a decimation refuses" begin
    gc = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.8, 0.6])
    go = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
    gu = smallUnstruct()
    sc = [(var = Float64[1.0 for _ = 1:gc.nCells], name = "T")]

    mktempdir() do dir
      @test occursin("Stride or Slice",
                     msgOf(() -> Oblique.outputVTK(gc, 0, dir, sc; decimate = Oblique.LevelCap(2))))
      @test occursin("LevelCap",
                     msgOf(() -> Oblique.outputVTK(go, 0, dir, []; decimate = Oblique.Stride(2))))
      @test occursin("LevelCap",
                     msgOf(() -> Oblique.outputVTK(go, 0, dir, []; decimate = Oblique.Slice(1, 0.5))))
      @test occursin("no decimation",
                     msgOf(() -> Oblique.outputVTK(gu, 0, dir, []; decimate = Oblique.Stride(2))))

      # A plane outside the box, an axis the grid does not have, and a 1D grid
      # with no plane in it at all.
      @test occursin("outside the domain",
                     msgOf(() -> Oblique.outputVTK(gc, 0, dir, sc; decimate = Oblique.Slice(1, 2.0))))
      @test occursin("not one of them",
                     msgOf(() -> Oblique.outputVTK(gc, 0, dir, sc; decimate = Oblique.Slice(3, 0.5))))
      g1 = Oblique.CartesianGrid([8], [0.0], [1.0])
      @test occursin("no plane",
                     msgOf(() -> Oblique.outputVTK(g1, 0, dir, []; decimate = Oblique.Slice(1, 0.5))))

      # The far edge is in the last cell rather than outside the box.
      Oblique.outputVTK(gc, 0, dir, sc; decimate = Oblique.Slice(1, 0.8))
      @test parse.(Int, split(match(r"WholeExtent=\"([^\"]+)\"",
                   vtkHeaderText(joinpath(dir, "out0.vtr"))).captures[1])) ==
            [7, 7, 0, 6, 0, 0]
    end

    @test_throws ErrorException Oblique.Stride(0)
    @test_throws ErrorException Oblique.LevelCap(-1)
    @test_throws ErrorException Oblique.Slice(0, 0.5)
  end
end
end

# ---------------------------------------------------------------------------
# One visualisation file instead of one per rank.
#
# The gate is a byte comparison: the gathered
# file is the file a serial run writes, at every rank count and under every
# partition. That is what makes one file worth more than N -- "did the
# decomposition change the picture?" is 'cmp', the same currency the shared
# restart file is held in -- and it is a statement about ORDER as much as about values,
# since the cells arrive in whatever order the ranks hold them.
#
# A top-level function, for the reason given at '@asfunction' in common.jl.
function _singleFileTests()
@testset "one visualisation file" begin

  function fieldsOn(g, D)
    n = g.nCells
    T = Float64[0.0 for _ = 1:n]
    P = Float64[0.0 for _ = 1:n]
    V = zeros(n, D)
    for c = 1:n
      p = Oblique.cellCentroid(g, c)
      T[c] = sum(10.0^(d-1) * p[d] for d = 1:D) + 0.3 * sin(17 * p[1])
      P[c] = 1.0e5 + 3 * p[1]
      for d = 1:D
        V[c,d] = p[d] - 0.5
      end
    end
    return [(var = T, name = "T"), (var = P, name = "P")], [(var = V, name = "u")]
  end

  msgOf(f) = try (f(); "") catch e; sprint(showerror, e) end

  # Write the serial file, then the same run decomposed as one file, and
  # compare the bytes. 'build(np)' returns the grids and their world.
  function sameAsSerial(dir, tag, D, serialGrid, build, np, ext; kw...)
    sc, vc = fieldsOn(serialGrid, D)
    Oblique.outputVTK(serialGrid, "s$tag", dir, sc, vc; kw...)
    want = read(joinpath(dir, "outs$tag.$ext"))

    grids, world = build(np)
    fs = [fieldsOn(g, D) for g in grids]
    Oblique.lockstep(world) do r
      Oblique.outputVTK(grids[r], "p$tag", dir, fs[r][1], fs[r][2]; single = true, kw...)
    end
    # One file, with no master and no piece beside it...
    @test filter(f -> startswith(f, "outp$tag"), readdir(dir)) == ["outp$tag.$ext"]
    @test read(joinpath(dir, "outp$tag.$ext")) == want          # ...and it IS the serial one
    for f in filter(f -> startswith(f, "outs$tag") || startswith(f, "outp$tag"),
                    readdir(dir))
      rm(joinpath(dir, f))
    end
    return
  end

  # --- the gate, on a '.vtr' ---------------------------------------------------
  @testset "a gathered .vtr is the serial .vtr" begin
    N, x0, x1 = [16, 12], [0.0, 0.0], [1.6, 1.2]
    cart(np, procs) = (dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = np,
                                                        procs = procs, haloDepth = 1);
                       Oblique.loopbackGrids(dec))
    mktempdir() do dir
      gs = Oblique.CartesianGrid(N, x0, x1)
      for (np, procs) in ((2, (2,1)), (3, (3,1)), (4, (2,2)), (4, (4,1)))
        sameAsSerial(dir, "$(np)_$(procs[1])", 2, gs, n -> cart(n, procs), np, "vtr")
      end

      # ...with every decimation, and in every encoding and precision, because
      # the gathered path writes through the same description as the piece one.
      sameAsSerial(dir, "st", 2, gs, n -> cart(n, (2,2)), 4, "vtr"; decimate = Oblique.Stride(4))
      sameAsSerial(dir, "sl", 2, gs, n -> cart(n, (2,2)), 4, "vtr";
                   decimate = Oblique.Slice(2, 0.75))
      for e in (:compressed, :ascii), p in (:double, :single)
        sameAsSerial(dir, "$(e)$(p)", 2, gs, n -> cart(n, (2,2)), 4, "vtr";
                     encoding = e, precision = p)
      end

      # 3D, and 3D sliced to a plane only two of the four ranks hold.
      N3 = [8, 6, 4]
      g3 = Oblique.CartesianGrid(N3, [0.0,0.0,0.0], [0.8,0.6,0.4])
      c3(np) = Oblique.loopbackGrids(Oblique.CartesianDecomposition(N3, [0.0,0.0,0.0],
                 [0.8,0.6,0.4]; nRanks = np, procs = (2,1,2), haloDepth = 1))
      sameAsSerial(dir, "3d", 3, g3, c3, 4, "vtr")
      sameAsSerial(dir, "3dsl", 3, g3, c3, 4, "vtr"; decimate = Oblique.Slice(3, 0.25))
    end
  end

  # --- the gate, on a '.vtu' ---------------------------------------------------
  #
  # Here the order is the whole of the difficulty: a '.vtr' is placed by its
  # extent, while the leaves arrive in whatever order the ranks hold them and
  # have to be put back into the Morton order the serial file has.
  @testset "a gathered .vtu is the serial .vtu" begin
    tree2() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 6,
                             refine = (p, l) -> p[1] < 0.5 && p[2] < 0.6)
    tree3() = Oblique.OctreeGrid([0.0,0.0,0.0], [1.0,1.0,1.0]; level = 2, maxLevel = 4,
                             refine = (p, l) -> p[1] + p[2] < 0.7)
    morton(mk) = np -> (t = mk(); Oblique.loopbackOctreeGrids(t, Oblique.mortonPartition(t, np);
                                                          haloDepth = 1))
    scatter(mk) = np -> (t = mk();
                         Oblique.loopbackOctreeGrids(t, Oblique.siblingAligned(t,
                           Int64[(c - 1) % np for c = 1:t.nInteriorCells]); haloDepth = 1))

    mktempdir() do dir
      for np in (2, 3, 4, 8)
        sameAsSerial(dir, "o$np", 2, tree2(), morton(tree2), np, "vtu")
      end
      sameAsSerial(dir, "ocap", 2, tree2(), morton(tree2), 4, "vtu";
                   decimate = Oblique.LevelCap(4))
      sameAsSerial(dir, "o3", 3, tree3(), morton(tree3), 4, "vtu")
      sameAsSerial(dir, "o3cap", 3, tree3(), morton(tree3), 4, "vtu";
                   decimate = Oblique.LevelCap(3))

      # A partition that is not a stretch of the Morton curve, which is what the
      # sort on rank 0 is there for.
      sameAsSerial(dir, "oscat", 2, tree2(), scatter(tree2), 3, "vtu")
      sameAsSerial(dir, "oscat4", 2, tree2(), scatter(tree2), 4, "vtu";
                   decimate = Oblique.LevelCap(4))
    end
  end

  # --- what the default is, and what it writes --------------------------------
  #
  # One file is the default exactly where a decimation has already made the
  # payload small; a full-resolution dump still writes pieces, because the
  # gather serialises and that is the wrong default for the path that exists
  # because the run is big.
  @testset "the default follows the decimation" begin
    N, x0, x1 = [16, 12], [0.0, 0.0], [1.6, 1.2]
    mktempdir() do dir
      function wrote(tag, dec, single; pvd = false)
        sub = joinpath(dir, tag)
        dec2 = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 4, procs = (2,2),
                                          haloDepth = 1)
        grids, world = Oblique.loopbackGrids(dec2)
        fs  = [fieldsOn(g, 2)[1] for g in grids]
        ps  = pvd ? [Oblique.PVDCollection(sub, "run") for _ = 1:4] : fill(nothing, 4)
        Oblique.lockstep(world) do r
          Oblique.outputVTK(grids[r], 0, sub, fs[r]; decimate = dec, single = single,
                         collection = ps[r])
        end
        return sort(readdir(sub))
      end

      pieces = ["out0.pvtr", "out0_0.vtr", "out0_1.vtr", "out0_2.vtr", "out0_3.vtr"]
      @test wrote("a", nothing,        nothing) == pieces
      @test wrote("b", Oblique.Stride(4),  nothing) == ["out0.vtr"]
      @test wrote("c", Oblique.Stride(4),  false)   == pieces
      @test wrote("d", nothing,        true)    == ["out0.vtr"]

      # The series names the file a viewer should open, which is the single file
      # where there is one and the master where there is not.
      @test wrote("e", nothing, true;  pvd = true) == ["out0.vtr", "run.pvd"]
      @test occursin("file=\"out0.vtr\"", read(joinpath(dir, "e", "run.pvd"), String))
      wrote("f", nothing, false; pvd = true)
      @test occursin("file=\"out0.pvtr\"", read(joinpath(dir, "f", "run.pvd"), String))
    end
  end

  # --- what it refuses ---------------------------------------------------------
  @testset "what one file refuses" begin
    # A limit that is checked is a limit a driver can be told about; one that is
    # documented is an out-of-memory kill on rank 0 four hours into a run.
    g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.8, 0.6])
    m = msgOf(() -> Oblique._checkGatherLimit(g, 200_000_000, 4))
    @test occursin("would gather", m) && occursin("single = false", m) &&
          occursin("Decimate", m)
    @test Oblique._checkGatherLimit(g, 48, 4) == 48        # and it answers the count

    # An unstructured '.vtu' carries a vertex list, which a gather would have to
    # merge and renumber; a box mesh carries none.
    vc = zeros(6, 5, 2)
    for i = 1:6, j = 1:5
      vc[i,j,1] = (i-1)/5
      vc[i,j,2] = (j-1)/4
    end
    gu = Oblique.UnstructGrid(vc)
    gs, world = Oblique.loopbackUnstructGrids(gu, Oblique.blockPartition(gu, 2); haloDepth = 1)
    mktempdir() do dir
      msg = ["", ""]
      Oblique.lockstep(world) do r
        msg[r] = msgOf(() -> Oblique.outputVTK(gs[r], 0, dir,
                               [(var = zeros(gs[r].nCells), name = "T")]; single = true))
      end
      @test all(m -> occursin("no single file for an UnstructGrid", m), msg)
      @test isempty(readdir(dir))
    end
  end
end
end
@asfunction _vtkEncodingTests()
@asfunction _vtkPrecisionAndSeriesTests()
@asfunction _decimationTests()
@asfunction _singleFileTests()

# ---------------------------------------------------------------------------
# XML VTK output. The structural checks matter more than they look: a piece file
# that is internally consistent but whose extent is wrong produces a picture that
# is merely in the wrong place, and a master file that names the pieces wrongly
# produces no picture at all. Neither shows up in the solver.
@asfunction @testset "outputVTK" begin

  # The structure comes from the XML, the numbers from readVTKArrays -- so these
  # read either encoding, and the assertions below are about the file's shape
  # rather than about how it spells a number. A .vtr declares its coordinates
  # first and its cell data second, which is what makes the split by position
  # right rather than convenient.
  function readVtr(file)
    hdr    = vtkHeaderText(file)
    whole  = parse.(Int, split(match(r"WholeExtent=\"([^\"]+)\"", hdr).captures[1]))
    piece  = parse.(Int, split(match(r"<Piece Extent=\"([^\"]+)\"", hdr).captures[1]))
    arrs   = readVTKArrays(file)
    coords = [a.vals for a in arrs[1:3]]
    arrays = Dict(a.name => (a.ncomp, a.vals) for a in arrs[4:end])
    return (whole = whole, piece = piece, coords = coords, arrays = arrays)
  end

  function readVtu(file)
    hdr = vtkHeaderText(file)
    np  = parse(Int, match(r"NumberOfPoints=\"(\d+)\"", hdr).captures[1])
    nc  = parse(Int, match(r"NumberOfCells=\"(\d+)\"", hdr).captures[1])
    d   = readVTKNamed(file)
    return (np = np, nc = nc, conn = Int.(d["connectivity"].vals),
            offsets = Int.(d["offsets"].vals), types = Int.(d["types"].vals))
  end

  extentCells(e) = max(e[2]-e[1], 1) * max(e[4]-e[3], 1) * max(e[6]-e[5], 1)

  N, x0, x1 = [7, 5], [0.0, 0.0], [1.4, 1.0]
  dx = (x1 .- x0) ./ N

  idField(g) = Float64[isGhostOr(g, c) for c = 1:g.nCells]
  isGhostOr(g, c) = Oblique.isGhost(g, c) ? -1.0 : Float64(Oblique.domainCellId(g, c))
  velField(g) = Float64[10.0*c + k for c = 1:g.nCells, k = 1:2]

  gs    = Oblique.CartesianGrid(N, x0, x1)
  refId = Dict{Tuple{Int,Int},Float64}()
  for gj = 1:N[2], gi = 1:N[1]
    refId[(gi, gj)] = Float64(Oblique.domainCellId(gs, Oblique.cellOfGlobalIJK(gs, (gi, gj))))
  end

  # --- serial: one .vtr, no master ---
  @testset "serial rectilinear" begin
    mktempdir() do dir
      Oblique.outputVTK(gs, 0.0, dir, [(name="id", var=idField(gs))],
                                   [(name="U",  var=velField(gs))])
      @test readdir(dir) == ["out0.0.vtr"]

      v = readVtr(joinpath(dir, "out0.0.vtr"))
      @test v.whole == [0, N[1], 0, N[2], 0, 0]
      @test v.piece == v.whole                       # one piece IS the whole
      @test length(v.coords[1]) == N[1] + 1
      @test length(v.coords[2]) == N[2] + 1
      @test length(v.coords[3]) == 1                 # 2D: one point in z
      @test v.coords[1][1] == x0[1]
      @test v.coords[1][end] ≈ x1[1]

      nc, vals = v.arrays["id"]
      @test nc == 1
      @test vals == [refId[(gi, gj)] for gj = 1:N[2] for gi = 1:N[1]]

      nc, u = v.arrays["U"]
      @test nc == 3                                  # VTK has no 2D vector
      @test length(u) == 3 * prod(N)
      @test all(u[3:3:end] .== 0.0)                  # the z component is padding
    end
  end

  # --- decomposed: a master plus one piece per rank ---
  @testset "decomposed rectilinear" begin
    for (nR, procs) in ((4, (2,2)), (3, (3,1)), (2, (1,2)))
      @testset "$nR ranks $(procs)" begin
        dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks=nR, procs=procs, haloDepth=2)
        grids, world = Oblique.loopbackGrids(dec)

        mktempdir() do dir
          Oblique.lockstep(world) do r
            Oblique.outputVTK(grids[r], 0.0, dir, [(name="id", var=idField(grids[r]))])
          end

          @test sort(readdir(dir)) ==
                sort(vcat("out0.0.pvtr", ["out0.0_$r.vtr" for r = 0:nR-1]))

          master = read(joinpath(dir, "out0.0.pvtr"), String)
          @test occursin("WholeExtent=\"0 $(N[1]) 0 $(N[2]) 0 0\"", master)
          @test occursin("<PDataArray type=\"Float64\" Name=\"id\"/>", master)

          # every piece named, and named with the extent its own file declares
          sources = [m.captures[2] for m in eachmatch(r"<Piece Extent=\"([^\"]+)\" Source=\"([^\"]+)\"/>", master)]
          mExtents = [parse.(Int, split(m.captures[1])) for m in eachmatch(r"<Piece Extent=\"([^\"]+)\" Source=\"([^\"]+)\"/>", master)]
          @test sources == ["out0.0_$r.vtr" for r = 0:nR-1]

          covered = Set{Tuple{Int,Int}}()
          for r = 0:nR-1
            v = readVtr(joinpath(dir, "out0.0_$r.vtr"))
            @test v.whole == [0, N[1], 0, N[2], 0, 0]   # every piece knows the whole
            @test v.piece == mExtents[r+1]              # master agrees with the piece

            _, vals = v.arrays["id"]
            @test length(vals) == extentCells(v.piece)

            # the piece's own coordinates must put it where its extent says
            @test v.coords[1][1] ≈ x0[1] + dx[1]*v.piece[1]
            @test v.coords[2][1] ≈ x0[2] + dx[2]*v.piece[3]

            nx = v.piece[2] - v.piece[1]
            ny = v.piece[4] - v.piece[3]
            for jj = 1:ny, ii = 1:nx
              g = (v.piece[1] + ii, v.piece[3] + jj)
              @test !(g in covered)                      # pieces must not overlap
              push!(covered, g)
              @test vals[(jj-1)*nx + ii] == refId[g]     # right cell, right place
            end
          end
          @test length(covered) == prod(N)               # and must cover it all
        end
      end
    end
  end

  # --- unstructured ---
  @testset "unstructured" begin
    ug = smallUnstruct(6, 4)

    mktempdir() do dir
      Oblique.outputVTK(ug, 0.0, dir, [(name="id", var=idField(ug))])
      @test readdir(dir) == ["out0.0.vtu"]

      v = readVtu(joinpath(dir, "out0.0.vtu"))
      @test v.np == ug.nVerts
      @test v.nc == count(c -> Oblique.isOwned(ug, c), 1:ug.nCells)
      @test length(v.offsets) == v.nc
      @test issorted(v.offsets) && v.offsets[end] == length(v.conn)
      @test all(t -> t in (5, 9), v.types)
      @test all(0 .<= v.conn .< ug.nVerts)              # zero-based, in range
    end

    # decomposed: a .pvtu master, and the pieces tile the mesh
    grids, world = Oblique.loopbackUnstructGrids(ug, Oblique.blockPartition(ug, 3); haloDepth = 1)
    mktempdir() do dir
      Oblique.lockstep(world) do r
        Oblique.outputVTK(grids[r], 0.0, dir, [(name="id", var=idField(grids[r]))])
      end
      @test sort(readdir(dir)) ==
            sort(vcat("out0.0.pvtu", ["out0.0_$r.vtu" for r = 0:2]))

      master = read(joinpath(dir, "out0.0.pvtu"), String)
      @test [m.captures[1] for m in eachmatch(r"<Piece Source=\"([^\"]+)\"/>", master)] ==
            ["out0.0_$r.vtu" for r = 0:2]

      total = 0
      seen  = Set{Float64}()
      for r = 0:2
        v = readVtu(joinpath(dir, "out0.0_$r.vtu"))
        total += v.nc
        @test v.offsets[end] == length(v.conn)
      end
      @test total == ug.nInteriorCells        # the pieces tile the mesh exactly
    end
  end

  # --- the master needs a transport, and says so rather than writing a lie ---
  @testset "a master file needs a gather" begin
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks=4, haloDepth=2)
    g   = Oblique.partitionedGrid(dec, 0)          # decomposed, but no transport
    mktempdir() do dir
      @test_throws ErrorException Oblique.outputVTK(g, 0.0, dir, [(name="id", var=idField(g))])
    end
  end
end

# A '.vtu' of an imported mesh: a 2D cell is a triangle, a quadrilateral or a
# polygon, and a 3D cell a polyhedron listing its faces, each running so that
# its normal points out of the cell. The three encodings hold the same numbers.
@asfunction @testset "outputVTK: polygons and polyhedra" begin
  for name in ("polygons2D", "prisms3D", "polyhedra3D")
    g   = Oblique.readPolyMesh(foamFixture(name))
    T   = [g.cellCentroid[c, 1] for c = 1:g.nCells]
    dir = mktempdir()
    files = map((:ascii, :binary, :compressed)) do enc
      Oblique.outputVTK(g, 0, joinpath(dir, string(enc)), [(name = "T", var = T)]; encoding = enc)
      joinpath(dir, string(enc), only(readdir(joinpath(dir, string(enc)))))
    end
    arrays = [readVTKArrays(f) for f in files]
    @test all(k -> [a.vals for a in arrays[k]] == [a.vals for a in arrays[1]], 2:3)
    a = readVTKNamed(files[1])
    n = g.nInteriorCells
    @test a["T"].vals == T[1:n]
    if g.dim == 2
      @test sort(unique(a["types"].vals)) == UInt8[5, 7, 9]   # triangles, polygons, quads
      @test !haskey(a, "faces")
      continue
    end
    @test all(==(0x2a), a["types"].vals)
    points = arrays[1][1].vals
    P(v)   = SV(points[3v+1], points[3v+2], points[3v+3])
    faces, ends = a["faces"].vals, a["faceoffsets"].vals
    outward, k = true, 1
    for c = 1:n
      nf = faces[k]; k += 1
      @test nf == Oblique.nCellFaces(g, c)
      for _ = 1:nf
        np, vs = faces[k], faces[k+1 : k+faces[k]]
        k += np + 1
        S = sum(cross(P(vs[i]), P(vs[i == np ? 1 : i + 1])) for i = 1:np)
        outward &= dot(S, sum(P, vs) / np - Oblique.cellCentroid(g, c)) > 0
      end
      @test k - 1 == ends[c]
    end
    @test outward
  end

  # decomposed: each piece writes its owned cells, the pieces tile the mesh once
  g = Oblique.readPolyMesh(foamFixture("polyhedra3D"))
  grids, world = Oblique.loopbackUnstructGrids(g, Oblique.blockPartition(g, 3); haloDepth = 1)
  dir = mktempdir()
  Oblique.lockstep(world) do r
    Oblique.outputVTK(grids[r], 0.0, dir)
  end
  @test isfile(joinpath(dir, "out0.0.pvtu"))
  pieces = filter(f -> endswith(f, ".vtu"), readdir(dir))
  @test length(pieces) == 3
  @test sum(length(readVTKNamed(joinpath(dir, p))["types"].vals) for p in pieces) == g.nInteriorCells
end
