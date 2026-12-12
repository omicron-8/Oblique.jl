# Reading ANSYS Fluent '.msh' files ('src/meshes/fluentMesh.jl'): ASCII,
# binary (Float32 2010/2013 and Float64 3010/3013), gzip-compressed '.msh.gz',
# 2D and 3D, polyhedral/mixed faces, translational periodic pairs, solver
# integration, and every refusal.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

using Zlib_jll

# Gzip-compress bytes in memory with zlib (deflateInit2_ with windowBits 15+16).
function fluentGzip(src::Vector{UInt8})
  z  = Oblique.ZStream()
  rc = ccall((:deflateInit2_, libz), Cint,
             (Ref{Oblique.ZStream}, Cint, Cint, Cint, Cint, Cint, Ptr{UInt8}, Cint),
             z, 6, 8, 15 + 16, 8, 0, ccall((:zlibVersion, libz), Ptr{UInt8}, ()),
             sizeof(Oblique.ZStream))
  rc == 0 || error("zlib deflateInit2_ failed ($rc)")
  out = Vector{UInt8}(undef, max(length(src) + 1024, 4096))
  n   = 0
  GC.@preserve src out begin
    z.next_in, z.avail_in = pointer(src), Cuint(length(src))
    while true
      n == length(out) && resize!(out, 2 * length(out))
      z.next_out, z.avail_out = pointer(out) + n, Cuint(length(out) - n)
      rc = ccall((:deflate, libz), Cint, (Ref{Oblique.ZStream}, Cint), z, 4)   # Z_FINISH = 4
      n  = length(out) - Int(z.avail_out)
      rc == 1 && break
      rc == 0 || error("zlib deflate failed ($rc)")
    end
  end
  ccall((:deflateEnd, libz), Cint, (Ref{Oblique.ZStream},), z)
  return resize!(out, n)
end

fluentRefusal(f) = try (f(); "") catch e; sprint(showerror, e) end

# Write an UnstructGrid-style mesh (points, CSRList faces, owner, neighbour,
# patches :: Vector{Pair{Symbol,UnitRange{Int}}}) as a Fluent '.msh' file in
# ASCII, binary Float32 (2010/2013), or binary Float64 (3010/3013), optionally
# gzipped. Faces are encoded in Fluent's convention (RH normal c1 -> c0).
function writeFluentMsh(path::AbstractString, points::Matrix{Float64}, faces::Oblique.CSRListH,
                        owner::Vector{Int64}, neighbour::Vector{Int64},
                        patches::Vector{Pair{Symbol,UnitRange{Int64}}};
                        format::Symbol = :ascii, gzip::Bool = false, headerStyle::Int = 45,
                        periodic::Vector{Pair{Tuple{Symbol,Symbol},Vector{Float64}}} = Pair{Tuple{Symbol,Symbol},Vector{Float64}}[],
                        shuffleShadow::Bool = false, splitNodes::Bool = false,
                        splitInterior::Bool = false, swapBoundaryCol::Bool = false,
                        forcePolygonal::Bool = false)
  dim       = size(points, 2)
  nPoints   = size(points, 1)
  nFaces    = length(faces)
  nInternal = length(neighbour)
  nCells    = max(maximum(owner; init = 0), maximum(neighbour; init = 0))

  io = IOBuffer()
  hex(k) = string(k; base = 16)
  isBin  = format !== :ascii
  baseId = format === :binary32 ? 2000 : format === :binary64 ? 3000 : 0

  # Comment (unquoted with nested parens in ASCII, quoted in binary, like real ANSYS files)
  if !isBin
    print(io, "(0 grid written by test\n   nodes: (10 (id start end type) (x y z))\n)\n")
  else
    print(io, "(0 \"Binary Fluent test mesh\")\n")
    print(io, "(4 (60 0 0 1 2 4 4 4 8 4 8))\n")
  end
  print(io, "(2 ", dim, ")\n")

  # Declarations
  print(io, "(10 (0 1 ", hex(nPoints), " 0 ", dim, "))\n")
  print(io, "(12 (0 1 ", hex(nCells), " 0))\n")
  print(io, "(13 (0 1 ", hex(nFaces), " 0))\n")

  # Nodes (optionally split into two zones with hex zone IDs)
  nodeRanges = splitNodes && nPoints >= 4 ?
    [(6, 1 : nPoints ÷ 2), (7, nPoints ÷ 2 + 1 : nPoints)] :
    [(13, 1 : nPoints)]
  for (zid, rng) in nodeRanges
    sec = baseId + 10
    print(io, "(", sec, " (", hex(zid), " ", hex(first(rng)), " ", hex(last(rng)),
          " 1 ", dim, ")\n(")
    if !isBin
      print(io, "\n")
      for i in rng
        for d = 1 : dim
          d > 1 && print(io, " ")
          print(io, repr(points[i, d]))
        end
        print(io, "\n")
      end
      print(io, "))\n")
    else
      for i in rng, d = 1 : dim
        if format === :binary32
          write(io, htol(Float32(points[i, d])))
        else
          write(io, htol(Float64(points[i, d])))
        end
      end
      print(io, "\n)\nEnd of Binary Section ", sec, ")\n")
    end
  end

  # Cells (mixed body in binary or uniform without body in ASCII)
  cellZoneId = 14
  if isBin
    sec = baseId + 12
    print(io, "(", sec, " (", hex(cellZoneId), " 1 ", hex(nCells), " 1 0)\n(")
    for _ = 1 : nCells
      write(io, htol(Int32(dim == 2 ? 3 : 4)))
    end
    print(io, ")\nEnd of Binary Section ", sec, ")\n")
  else
    print(io, "(12 (", hex(cellZoneId), " 1 ", hex(nCells), " 1 ", dim == 2 ? 3 : 4, "))\n")
  end

  # Periodic partner lookup
  perSet  = Dict{Symbol,Symbol}()
  shadSet = Dict{Symbol,Symbol}()
  for ((a, b), _) in periodic
    perSet[a]  = b
    shadSet[b] = a
  end

  # Helper to emit one face section (verts already in Fluent c1 -> c0 order)
  function emitFaces(zid, firstF, bcType, fVerts, c0s, c1s)
    nf = length(c0s)
    lastF = firstF + nf - 1
    lens = [length(v) for v in fVerts]
    ftype = if forcePolygonal
      5
    elseif all(==(lens[1]), lens) && lens[1] in (2, 3, 4)
      lens[1]
    else
      0
    end
    sec = baseId + 13
    print(io, "(", sec, " (", hex(zid), " ", hex(firstF), " ", hex(lastF), " ",
          hex(bcType), " ", hex(ftype), ")\n(")
    variable = (ftype == 0 || ftype == 5)
    if !isBin
      print(io, "\n")
      for i = 1 : nf
        variable && print(io, hex(length(fVerts[i])), " ")
        for v in fVerts[i]
          print(io, hex(v), " ")
        end
        print(io, hex(c0s[i]), " ", hex(c1s[i]), "\n")
      end
      print(io, "))\n")
    else
      for i = 1 : nf
        variable && write(io, htol(Int32(length(fVerts[i]))))
        for v in fVerts[i]
          write(io, htol(Int32(v)))
        end
        write(io, htol(Int32(c0s[i])), htol(Int32(c1s[i])))
      end
      print(io, ")\nEnd of Binary Section  ", sec, ")\n")
    end
  end

  # Prepare internal faces: alternate c0 < c1 and c1 < c0 to exercise both branches!
  zoneEntries = Tuple{Int,String,String}[]
  push!(zoneEntries, (cellZoneId, "fluid", "domain"))
  nextZid = 16
  fCursor = 1
  intRanges = splitInterior && nInternal >= 4 ?
    [1 : nInternal ÷ 2, nInternal ÷ 2 + 1 : nInternal] :
    (nInternal > 0 ? [1 : nInternal] : UnitRange{Int}[])
  for (idx, rng) in enumerate(intRanges)
    zid = nextZid; nextZid += 1
    fVerts = Vector{Int64}[]
    c0s, c1s = Int64[], Int64[]
    for f in rng
      vs = collect(Oblique.entries(faces, f))
      if isodd(f)
        # c1 = owner < c0 = neighbour -> RH normal c1 -> c0 already matches owner -> neighbour!
        push!(fVerts, vs)
        push!(c0s, neighbour[f]); push!(c1s, owner[f])
      else
        # c0 = owner < c1 = neighbour -> reverse in 3D so RH normal c1 -> c0 points neighbour -> owner!
        push!(fVerts, dim == 3 ? reverse(vs) : vs)
        push!(c0s, owner[f]); push!(c1s, neighbour[f])
      end
    end
    emitFaces(zid, fCursor, 2, fVerts, c0s, c1s)
    fCursor += length(rng)
    push!(zoneEntries, (zid, "interior", "interior_" * string(idx)))
  end

  # Boundary zones (track Fluent global face IDs for section 18)
  patchZid    = Dict{Symbol,Int}()
  patchGlobal = Dict{Symbol,Vector{Int64}}()
  for (pname, prng) in patches
    zid = nextZid; nextZid += 1
    patchZid[pname] = zid
    nf = length(prng)
    order = (shuffleShadow && haskey(shadSet, pname)) ? collect(nf : -1 : 1) : collect(1 : nf)
    fVerts = Vector{Int64}[]
    c0s, c1s = Int64[], Int64[]
    for idx in order
      f = first(prng) + idx - 1
      vs = collect(Oblique.entries(faces, f))
      if swapBoundaryCol && iseven(idx)
        # c0 = 0, c1 = owner -> RH normal c1 -> c0 already points out of owner
        push!(fVerts, vs)
        push!(c0s, 0); push!(c1s, owner[f])
      else
        # c0 = owner, c1 = 0 -> Fluent RH normal points inward, so reverse in 3D
        push!(fVerts, dim == 3 ? reverse(vs) : vs)
        push!(c0s, owner[f]); push!(c1s, 0)
      end
    end
    bcType, bcStr = haskey(perSet, pname)  ? (12, "periodic") :
                    haskey(shadSet, pname) ? (8, "periodic-shadow") : (3, "wall")
    emitFaces(zid, fCursor, bcType, fVerts, c0s, c1s)
    # Record global Fluent face ID corresponding to original i = 1..nf
    gids = Vector{Int64}(undef, nf)
    for (pos, origIdx) in enumerate(order)
      gids[origIdx] = fCursor + pos - 1
    end
    patchGlobal[pname] = gids
    fCursor += nf
    push!(zoneEntries, (zid, bcStr, String(pname)))
  end

  # Periodic shadow sections (18 / 2018 / 3018)
  shCursor = 1
  for ((a, b), _) in periodic
    gA, gB = patchGlobal[a], patchGlobal[b]
    nf = length(gA)
    sec = baseId + 18
    print(io, "(", sec, " (", hex(shCursor), " ", hex(shCursor + nf - 1), " ",
          hex(patchZid[a]), " ", hex(patchZid[b]), ")\n(")
    if !isBin
      print(io, "\n")
      for i = 1 : nf
        print(io, hex(gA[i]), " ", hex(gB[i]), "\n")
      end
      print(io, "))\n")
    else
      for i = 1 : nf
        write(io, htol(Int32(gA[i])), htol(Int32(gB[i])))
      end
      print(io, ")\nEnd of Binary Section ", sec, ")\n")
    end
    shCursor += nf
  end

  # Zone headers (decimal zone IDs in 39 or 45!)
  for (zid, ztype, zname) in zoneEntries
    print(io, "(", headerStyle, " (", zid, " ", ztype, " ", zname, ")())\n")
  end

  raw = take!(io)
  write(path, gzip ? fluentGzip(raw) : raw)
  return path
end

@asfunction @testset "fluentMesh: 3D OpenFOAM fixtures round-trip bit for bit" begin
  dir = mktempdir()
  for name in ("box3D", "polyhedra3D", "skewed3D")
    mFoam = Oblique.readPolyMeshData(foamFixture(name))
    gFoam = Oblique.readPolyMesh(foamFixture(name))
    qFoam = Oblique.meshQuality(gFoam)
    patches = [p.name => p.start : p.start + p.nFaces - 1 for p in mFoam.patches]

    for (label, fmt, gz, hstyle, splitN, splitI, swapB, poly) in (
        ("ascii-45",   :ascii,    false, 45, true,  true,  true,  false),
        ("ascii-39",   :ascii,    false, 39, false, false, false, name == "polyhedra3D"),
        ("binary64",   :binary64, false, 39, true,  true,  false, false),
        ("binary64gz", :binary64, true,  39, false, false, true,  name == "polyhedra3D"),
        ("binary32",   :binary32, false, 39, false, false, false, false))
      f = joinpath(dir, name * "_" * label * (gz ? ".msh.gz" : ".msh"))
      writeFluentMsh(f, mFoam.points, mFoam.faces, mFoam.owner, mFoam.neighbour, patches;
                     format = fmt, gzip = gz, headerStyle = hstyle,
                     splitNodes = splitN, splitInterior = splitI,
                     swapBoundaryCol = swapB, forcePolygonal = poly)
      m = Oblique.readFluentMeshData(f)
      g = Oblique.readFluentMesh(f; dim = 3)
      q = Oblique.meshQuality(g)

      @test m.dim == 3 && m.nCells == mFoam.nCells
      @test length(m.faces) == length(mFoam.faces) && length(m.neighbour) == length(mFoam.neighbour)
      @test [p.name for p in m.patches] == [p.name for p in mFoam.patches]
      @test [p.nFaces for p in m.patches] == [p.nFaces for p in mFoam.patches]
      @test g.nInteriorCells == gFoam.nInteriorCells && g.nFaces == gFoam.nFaces
      @test g.nBoundaryGroups == gFoam.nBoundaryGroups

      if fmt === :binary32
        @test isapprox(g.cellVolume, gFoam.cellVolume; rtol = 1.0e-5)
        @test isapprox(g.cellCentroid, gFoam.cellCentroid; atol = 1.0e-5)
        @test isapprox(q.totalVolume, qFoam.totalVolume; rtol = 1.0e-5)
      else
        @test m.points == mFoam.points
        @test g.cellVolume == gFoam.cellVolume
        @test g.cellCentroid == gFoam.cellCentroid
        @test g.faceArea == gFoam.faceArea
        @test g.faceCentroid == gFoam.faceCentroid
        @test g.faceNormal == gFoam.faceNormal
        @test q.totalVolume == qFoam.totalVolume
        @test q.nonOrthogonality == qFoam.nonOrthogonality
        @test q.skewness == qFoam.skewness
        @test q.aspectRatio == qFoam.aspectRatio
      end
      if name == "polyhedra3D" && label == "ascii-45"
        # Read in Morton's order, it is OpenFOAM's mesh in Morton's order.
        gM = Oblique.readFluentMesh(f; cellOrder = Oblique.MortonOrder())
        pM = Oblique.readPolyMesh(foamFixture(name); cellOrder = Oblique.MortonOrder())
        @test gM.domainCell == pM.domainCell != g.domainCell
        @test gM.LCell == pM.LCell && gM.RCell == pM.RCell
        @test gM.cellCentroid == pM.cellCentroid && gM.faceCentroid == pM.faceCentroid
      end
    end
  end
end

@asfunction @testset "fluentMesh: 2D meshes (ASCII, binary, gzip) and solver integration" begin
  dir = mktempdir()
  # Build a 2D mesh from OpenFOAM's polygons2D (general 2D polygons!) and a 2D BlockMesh
  gPoly2D = Oblique.readPolyMesh(foamFixture("polygons2D"))
  # Reconstruct (points, faces, owner, neighbour, patches) from gPoly2D directly
  pts2  = copy(gPoly2D.vertCoord)
  nInt2 = gPoly2D.nInternalFaces
  own2  = [f <= nInt2 ? gPoly2D.LCell[f] : gPoly2D.RCell[f] for f = 1 : gPoly2D.nFaces]
  nei2  = [gPoly2D.RCell[f] for f = 1 : nInt2]
  pat2  = [name => gr.bface[1] : gr.bface[end] for (name, gr) in gPoly2D.boundaryGroup]
  # Sort patches by start face
  sort!(pat2; by = p -> first(p.second))

  for (label, fmt, gz) in (("ascii", :ascii, false), ("bin64", :binary64, false),
                           ("bin32", :binary32, false), ("asciigz", :ascii, true))
    f = joinpath(dir, "polygons2D_" * label * (gz ? ".msh.gz" : ".msh"))
    writeFluentMsh(f, pts2, gPoly2D.faceVerts, own2, nei2, pat2;
                   format = fmt, gzip = gz, splitNodes = true, splitInterior = true)
    g = Oblique.readFluentMesh(f; dim = 2)
    @test g.dim == 2 && g.nInteriorCells == gPoly2D.nInteriorCells
    @test g.nFaces == gPoly2D.nFaces
    if fmt === :binary32
      @test isapprox(g.cellVolume, gPoly2D.cellVolume; rtol = 1.0e-5)
      @test isapprox(g.cellCentroid, gPoly2D.cellCentroid; atol = 1.0e-5)
    else
      @test g.cellVolume == gPoly2D.cellVolume
      @test g.cellCentroid == gPoly2D.cellCentroid
      @test g.faceArea == gPoly2D.faceArea
      @test g.faceCentroid == gPoly2D.faceCentroid
      @test g.faceNormal == gPoly2D.faceNormal
    end
  end

  # Solver integration: 2D Euler + 2D Diffusion on Fluent-read grid match BlockMesh bit for bit
  bm = Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0],
                         [Oblique.MeshBlock((1, 2, 3, 4), (6, 5))];
                         patches = [:bottom => [(1, 2)], :right => [(2, 3)],
                                    :top => [(3, 4)], :left => [(4, 1)]])
  gRef = Oblique.UnstructGrid(bm)
  nInt = gRef.nInternalFaces
  own  = [f <= nInt ? gRef.LCell[f] : gRef.RCell[f] for f = 1 : gRef.nFaces]
  nei  = [gRef.RCell[f] for f = 1 : nInt]
  pats = sort!([name => gr.bface[1] : gr.bface[end] for (name, gr) in gRef.boundaryGroup];
               by = p -> first(p.second))
  fMsh = joinpath(dir, "box2d.msh")
  writeFluentMsh(fMsh, gRef.vertCoord, gRef.faceVerts, own, nei, pats; format = :ascii)
  gFlu = Oblique.readFluentMesh(fMsh)

  # Euler run
  gas  = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
  phys = Oblique.Euler(dim = 2, thermo = gas)
  prob = Oblique.Problem(phys, Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  function runEuler(g)
    for nm in (:left, :right, :bottom, :top)
      Oblique.setBC!(g, nm, Oblique.SlipWall())
    end
    integ = Oblique.init(prob, Oblique.MUSCLHancock(), g;
                         ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces)),
                         control = Oblique.StepControl(cfl = 0.5))
    for c in Oblique.ownedCells(g)
      x = Oblique.cellCentroid(g, c)
      p = x[1] < 0.5 ? 2.0e5 : 1.0e5
      Oblique.setConservedFromPrimitive!(phys, integ.U, c, p / (gas.R * 300.0), [0.0, 0.0], 300.0, Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1 : 5
      Oblique.step!(integ)
    end
    return integ.U[Oblique.ownedCells(g), :]
  end
  @test runEuler(gFlu) == runEuler(gRef)

  # Diffusion run
  dprob = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 2.0, rhoCapacity = 1.0)),
                          Oblique.DiffusionFV())
  function runDiff(g)
    Oblique.setBC!(g, :left, Oblique.FixedValue(1.0))
    Oblique.setBC!(g, :right, Oblique.FixedValue(0.0))
    Oblique.setBC!(g, :bottom, Oblique.FixedFlux(0.0))
    Oblique.setBC!(g, :top, Oblique.FixedFlux(0.0))
    integ = Oblique.init(dprob, Oblique.ImplicitEuler(Oblique.DirectLU()), g;
                         ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces)),
                         control = Oblique.StepControl(fo = 2.0))
    fill!(integ.U, 0.5)
    Oblique.sync!(integ)
    for _ = 1 : 3
      Oblique.step!(integ)
    end
    return integ.U[Oblique.ownedCells(g), :]
  end
  @test runDiff(gFlu) == runDiff(gRef)
end

@asfunction @testset "fluentMesh: translational periodic pairs (2D and 3D)" begin
  dir = mktempdir()

  # 3D periodic cube (cyclicCube4) with intentionally shuffled shadow face order
  m3 = Oblique.readPolyMeshData(foamFixture("cyclicCube4"))
  g3Ref = Oblique.readPolyMesh(foamFixture("cyclicCube4"))
  pats3 = [p.name => p.start : p.start + p.nFaces - 1 for p in m3.patches]
  pers3 = [ab => collect(t) for (ab, t) in Oblique._cyclicPairs(m3)]

  for (fmt, ext) in ((:ascii, ".msh"), (:binary64, "_bin.msh"))
    f3 = joinpath(dir, "cyclicCube4" * ext)
    writeFluentMsh(f3, m3.points, m3.faces, m3.owner, m3.neighbour, pats3;
                   format = fmt, periodic = pers3, shuffleShadow = true)
    g3 = Oblique.readFluentMesh(f3)
    n  = m3.nCells
    @test g3.dim == 3 && Oblique.ownedCells(g3) == 1 : n
    @test g3.nInteriorCells == g3Ref.nInteriorCells
    @test all(gr.nf == 0 && gr.boundaryCondition isa Oblique.Periodic for (_, gr) in g3.boundaryGroup)
    @test g3.cellVolume[1:n] == g3Ref.cellVolume[1:n]
    A = [Oblique.isOwned(g3, c) ? 10.0 * Oblique.domainCellId(g3, c) : -1.0 for c = 1 : g3.nCells]
    Oblique.exchangeHalo!(g3, reshape(A, :, 1), Oblique.Workspace(20_000), Oblique.SerialExec())
    @test all(A[c] == 10.0 * Oblique.domainCellId(g3, c) for c = 1 : g3.nInteriorCells)
  end

  # 2D periodic box (BlockMesh with periodic left/right, bottom/top walls)
  bm2 = Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 0.5; 0.0 0.5],
                          [Oblique.MeshBlock((1, 2, 3, 4), (4, 3))];
                          patches = [:bottom => [(1, 2)], :right => [(2, 3)],
                                     :top => [(3, 4)], :left => [(4, 1)]])
  g2Plain = Oblique.UnstructGrid(bm2)
  nInt2 = g2Plain.nInternalFaces
  own2  = [f <= nInt2 ? g2Plain.LCell[f] : g2Plain.RCell[f] for f = 1 : g2Plain.nFaces]
  nei2  = [g2Plain.RCell[f] for f = 1 : nInt2]
  pats2 = sort!([name => gr.bface[1] : gr.bface[end] for (name, gr) in g2Plain.boundaryGroup];
                by = p -> first(p.second))
  f2 = joinpath(dir, "periodic2d.msh")
  writeFluentMsh(f2, g2Plain.vertCoord, g2Plain.faceVerts, own2, nei2, pats2;
                 format = :ascii, periodic = [(:left, :right) => [1.0, 0.0]], shuffleShadow = true)
  g2Ref = Oblique.UnstructGrid(Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 0.5; 0.0 0.5],
                                                 [Oblique.MeshBlock((1, 2, 3, 4), (4, 3))];
                                                 patches = [:bottom => [(1, 2)], :right => [(2, 3)],
                                                            :top => [(3, 4)], :left => [(4, 1)]],
                                                 periodic = [(:left, :right)]))
  g2 = Oblique.readFluentMesh(f2)
  @test g2.dim == 2 && g2.boundaryGroup[:left].boundaryCondition isa Oblique.Periodic
  @test g2.boundaryGroup[:right].boundaryCondition isa Oblique.Periodic
  @test g2.boundaryGroup[:bottom].nf == g2Ref.boundaryGroup[:bottom].nf
  @test g2.boundaryGroup[:top].nf == g2Ref.boundaryGroup[:top].nf
  @test count(f -> Oblique.isOwned(g2, g2.RCell[f]), g2.boundaryGroup[:bottom].bface) == 4
  @test count(f -> Oblique.isOwned(g2, g2.RCell[f]), g2.boundaryGroup[:top].bface) == 4
  A2 = [Oblique.isOwned(g2, c) ? Float64(Oblique.domainCellId(g2, c)) : -1.0 for c = 1 : g2.nCells]
  Oblique.exchangeHalo!(g2, reshape(A2, :, 1), Oblique.Workspace(10_000), Oblique.SerialExec())
  @test all(A2[c] == Float64(Oblique.domainCellId(g2, c)) for c = 1 : g2.nInteriorCells)

  # Decomposed periodic Fluent grid works through partitionedUnstructGrid
  grids, world = Oblique.loopbackUnstructGrids(g2, Oblique.bisectionPartition(g2, 2); haloDepth = 2)
  @test sum(length(Oblique.ownedCells(gr)) for gr in grids) == 12
end

@asfunction @testset "fluentMesh: refusals, unknown sections, and malformed files" begin
  dir = mktempdir()
  writeTxt(name, s) = (p = joinpath(dir, name); write(p, s); p)

  # Minimal valid 2D single-cell square for mutating into failure cases
  base2D = """
  (0 "valid 1-cell 2D mesh")
  (2 2)
  (10 (0 1 4 0 2))
  (12 (0 1 1 0))
  (13 (0 1 4 0))
  (10 (1 1 4 1 2)(
  0.0 0.0
  1.0 0.0
  1.0 1.0
  0.0 1.0
  ))
  (12 (2 1 1 1 3))
  (13 (3 1 1 3 2)(
  1 2 1 0
  ))
  (13 (4 2 2 3 2)(
  2 3 1 0
  ))
  (13 (5 3 3 3 2)(
  3 4 1 0
  ))
  (13 (6 4 4 3 2)(
  4 1 1 0
  ))
  (45 (2 fluid dom)())
  (45 (3 wall bottom)())
  (45 (4 wall right)())
  (45 (5 wall top)())
  (45 (6 wall left)())
  """

  # Sanity check: base2D + unknown ASCII and unknown binary sections read cleanly
  gBase = Oblique.readFluentMesh(writeTxt("base.msh", base2D))
  @test gBase.dim == 2 && gBase.nInteriorCells == 1 && gBase.cellVolume[1] == 1.0

  withUnknown = base2D * "(37 (1 2 3 (nested \"(text)\")))\n(2040 (1 1 1 0)\n(\x01\x00\x00\x00)\nEnd of Binary Section 2040)\n"
  @test Oblique.readFluentMesh(writeTxt("unknown.msh", withUnknown)).nInteriorCells == 1

  # Missing file & dimension mismatch
  @test occursin("there is no file", fluentRefusal(() -> Oblique.readFluentMesh(joinpath(dir, "nope.msh"))))
  @test occursin("is 2D, and 3D was asked for",
                 fluentRefusal(() -> Oblique.readFluentMesh(joinpath(dir, "base.msh"); dim = 3)))
  @test occursin("only 2D and 3D",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("dim1.msh", replace(base2D, "(2 2)" => "(2 1)")))))

  # Unsupported BC types: interface (0x18), parent (0x1f), axis (0x25), fan (0x0e)
  @test occursin("non-conformal interface",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("iface.msh", replace(base2D, "(13 (3 1 1 3 2)" => "(13 (3 1 1 18 2)")))))
  @test occursin("hanging-node parent",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("parent.msh", replace(base2D, "(13 (3 1 1 3 2)" => "(13 (3 1 1 1f 2)")))))
  @test occursin("axisymmetric",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("axis.msh", replace(base2D, "(13 (3 1 1 3 2)" => "(13 (3 1 1 25 2)")))))
  @test occursin("internal jump",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("fan.msh", replace(base2D, "(13 (3 1 1 3 2)" => "(13 (3 1 1 e 2)")))))

  # Hanging-node section 59
  @test occursin("hanging-node parent-child",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("sec59.msh", base2D * "(59 (1 1 3 4)(1 2))\n"))))

  # Dead / inactive cell zone (type 0)
  @test occursin("dead/inactive",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("dead.msh", replace(base2D, "(12 (2 1 1 1 3))" => "(12 (2 1 1 0 3))")))))

  # Duplicate boundary patch name
  @test occursin("duplicate boundary patch name",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("dupname.msh", replace(base2D, "(45 (4 wall right)())" => "(45 (4 wall bottom)())")))))

  # Two-sided internal wall (baffle)
  baffle = """
  (2 2)
  (10 (0 1 6 0 2)) (12 (0 1 2 0)) (13 (0 1 7 0))
  (10 (1 1 6 1 2)(0 0 1 0 2 0 0 1 1 1 2 1))
  (12 (2 1 2 1 3))
  (13 (3 1 1 3 2)(2 5 1 2))
  (13 (4 2 7 3 2)(1 2 1 0 2 3 2 0 3 6 2 0 6 5 2 0 5 4 1 0 4 1 1 0))
  (45 (3 wall baffle)()) (45 (4 wall outer)())
  """
  @test occursin("internal baffles or coupled walls",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("baffle.msh", baffle))))

  # Periodic zone missing section 18
  @test occursin("no matching section 18",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("noshad.msh", replace(base2D, "(13 (3 1 1 3 2)" => "(13 (3 1 1 c 2)")))))

  # Rotational periodic (non-translational: bottom y=0 paired with left x=0!)
  rotPer = replace(replace(base2D, "(13 (3 1 1 3 2)" => "(13 (3 1 1 c 2)"),
                   "(13 (6 4 4 3 2)" => "(13 (6 4 4 8 2)") * "(18 (1 1 3 6)(1 4))\n"
  # 2 faces needed to detect non-constant translation (1 face always defines a translation)
  rot2 = """
  (2 2)
  (10 (0 1 6 0 2)) (12 (0 1 2 0)) (13 (0 1 7 0))
  (10 (1 1 6 1 2)(0 0 1 0 2 0 0 1 1 1 2 1))
  (12 (2 1 2 1 3))
  (13 (3 1 1 2 2)(2 5 1 2))
  (13 (4 2 3 c 2)(1 2 1 0 2 3 2 0))
  (13 (5 4 5 8 2)(3 6 2 0 4 1 1 0))
  (13 (6 6 7 3 2)(6 5 2 0 5 4 1 0))
  (18 (1 2 4 5)(2 4 3 5))
  (45 (4 periodic p1)()) (45 (5 periodic-shadow p2)()) (45 (6 wall top)())
  """
  @test occursin("not a pure translation",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("rot.msh", rot2))))

  # Big-endian machine config
  @test occursin("big-endian",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("be.msh", "(4 (1 0 0 1 2 4 4 4 8 4 8))\n" * base2D))))

  # Truncated binary section, wrong-length binary section, and mismatched End of Binary Section ID
  badTrunc = "(2 2)\n(10 (0 1 2 0 2))\n(3010 (1 1 2 1 2)\n(\x00\x00\x00\x00"
  @test occursin("truncated", fluentRefusal(() -> Oblique.readFluentMeshData(writeTxt("trunc.msh", badTrunc))))

  badLen = "(2 2)\n(10 (0 1 1 0 2))\n(3010 (1 1 1 1 2)\n(" * String(zeros(UInt8, 20)) * ")\nEnd of Binary Section 3010)\n"
  @test occursin("did not end where", fluentRefusal(() -> Oblique.readFluentMeshData(writeTxt("badlen.msh", badLen))))

  badEnd = "(2 2)\n(10 (0 1 1 0 2))\n(3010 (1 1 1 1 2)\n(" * String(zeros(UInt8, 16)) * ")\nEnd of Binary Section 2010)\n"
  @test occursin("End of Binary Section 2010",
                 fluentRefusal(() -> Oblique.readFluentMeshData(writeTxt("badend.msh", badEnd))))

  # Out-of-range node index
  @test occursin("names node 9 of 4",
                 fluentRefusal(() -> Oblique.readFluentMesh(writeTxt("badnode.msh", replace(base2D, "1 2 1 0" => "1 9 1 0")))))
end
