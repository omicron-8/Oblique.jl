# Reading OpenFOAM's 'polyMesh': the meshes in test/data/openfoam, which make.sh
# there regenerates with OpenFOAM 10, read alike in every format and against
# OpenFOAM's own counts, and the files the reader refuses.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# What checkMesh counted, from the report make.sh keeps beside each mesh: the
# mesh's sizes, and each patch's faces and points in the order it lists them.
function checkMeshReport(name)
  log   = read(joinpath(foamFixture(name), "checkMesh.log"), String)
  stat(key) = parse(Int, match(Regex("^\\s*" * key * ":\\s+(\\d+)", "m"), log).captures[1])
  lines = split(log, '\n')
  table = findfirst(l -> occursin(r"Patch\s+Faces\s+Points", l), lines)
  patches = Tuple{Symbol,Int,Int}[]
  for l in lines[table+1:end]
    m = match(r"^\s*(\S+)\s+(\d+)\s+(\d+)\s", l)
    m === nothing && break
    push!(patches, (Symbol(m.captures[1]), parse(Int, m.captures[2]), parse(Int, m.captures[3])))
  end
  return (points = stat("points"), faces = stat("faces"), internalFaces = stat("internal faces"),
          cells = stat("cells"), patches = patches)
end

# A fixture's mesh files in a temporary directory, for a test to spoil.
function foamCopy(name)
  dir = mktempdir()
  src = joinpath(foamFixture(name), "constant", "polyMesh")
  for f in readdir(src)
    cp(joinpath(src, f), joinpath(dir, f))
  end
  return dir
end

replaceOnce!(path, pair) = write(path, replace(read(path, String), pair; count = 1))

# A label list in ASCII with the plainest header the reader accepts.
function writeFoamLabels(path, values)
  open(path, "w") do io
    println(io, "FoamFile { format ascii; class labelList; object ", basename(path), "; }")
    println(io, length(values), "\n(")
    foreach(v -> println(io, v), values)
    println(io, ")")
  end
end

foamRefusal(f) = try (f(); "") catch e; sprint(showerror, e) end

# OpenFOAM's own cell volumes or centres, as 'postProcess' wrote them beside a
# mesh: the internal field, and each patch's values where it has any.
function foamListAfter(txt, at)
  vals, depth = Float64[], 0
  for t in eachmatch(r"\(|\)|[^\s()]+", txt[at:end])
    if t.match == "("
      depth += 1
    elseif t.match == ")"
      depth -= 1
      depth == 0 && break
    elseif depth > 0
      push!(vals, parse(Float64, t.match))
    end
  end
  return vals
end
function foamField(name, field)
  txt   = read(joinpath(foamFixture(name), "0", field), String)
  m     = match(r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*\d+\s*(?=\()", txt)
  shape(v) = m.captures[1] == "scalar" ? v : permutedims(reshape(v, 3, :))
  patches = Dict{Symbol,Any}()
  rest  = txt[last(findfirst("boundaryField", txt)):end]
  for p in eachmatch(r"\n    (\w+)\n    \{(.*?)\n    \}"s, rest)
    q = match(r"value\s+nonuniform\s+List<\w+>\s*\d+\s*(?=\()", p.captures[2])
    q === nothing ||
      (patches[Symbol(p.captures[1])] = shape(foamListAfter(p.captures[2], q.offset + length(q.match))))
  end
  return shape(foamListAfter(txt, m.offset + length(m.match))), patches
end

# What checkMesh measured: the total volume and the smallest and largest face.
function checkMeshGeometry(name)
  log = read(joinpath(foamFixture(name), "checkMesh.log"), String)
  m   = match(r"Minimum face area = (\S+?)\.\s+Maximum face area = (\S+?)\.\s", log)
  v   = match(r"Total volume = (\S+?)\.\s", log)
  return (total = parse(Float64, v.captures[1]), minFace = parse(Float64, m.captures[1]),
          maxFace = parse(Float64, m.captures[2]))
end


@asfunction @testset "polyMesh: the fixtures read" begin
  names = ("cavity2D", "curved2D", "polygons2D", "box3D", "polyhedra3D", "cyclic2D", "cyclicCube8")

  @testset "against checkMesh's counts: $name" for name in names
    m   = Oblique.readPolyMeshData(foamFixture(name))
    rep = checkMeshReport(name)
    @test size(m.points, 1) == rep.points
    @test length(m.faces) == length(m.owner) == rep.faces
    @test length(m.neighbour) == rep.internalFaces
    @test m.nCells == rep.cells
    # the patches in the file's order, each with its faces and their points
    @test [(p.name, p.nFaces, length(unique(reduce(vcat,
             [collect(Oblique.entries(m.faces, f)) for f = p.start : p.start + p.nFaces - 1];
             init = Int64[])))) for p in m.patches] == rep.patches
  end

  @testset "in OpenFOAM's order: $name" for name in names
    m  = Oblique.readPolyMeshData(foamFixture(name))
    nI = length(m.neighbour)
    @test all(m.owner[1:nI] .< m.neighbour)
    @test issorted(collect(zip(m.owner[1:nI], m.neighbour)))
    # the patches tile the boundary faces, in order
    @test m.patches[1].start == nI + 1
    @test all(m.patches[k+1].start == m.patches[k].start + m.patches[k].nFaces
              for k = 1 : length(m.patches) - 1)
    @test m.patches[end].start + m.patches[end].nFaces - 1 == length(m.faces)
    # every cell is named, and every point is used
    @test sort(unique(vcat(m.owner, m.neighbour))) == 1 : m.nCells
    @test sort(unique(m.faces.value)) == 1 : size(m.points, 1)
  end

  @testset "the meshes are what they were made to be" begin
    cavity = Oblique.readPolyMeshData(foamFixture("cavity2D"))
    @test [(p.name, p.type, p.start, p.nFaces) for p in cavity.patches] ==
          [(:movingWall, :wall, 761, 20), (:fixedWalls, :wall, 781, 60),
           (:frontAndBack, :empty, 841, 800)]
    @test extrema(cavity.points[:, 1]) == (0.0, 0.1)
    # the polyhedra have faces beyond quadrilaterals, and the polygons too
    poly = Oblique.readPolyMeshData(foamFixture("polyhedra3D"))
    @test maximum(Oblique.nEntries(poly.faces, f) for f = 1 : length(poly.faces)) > 4
    poly2 = Oblique.readPolyMeshData(foamFixture("polygons2D"))
    @test maximum(Oblique.nEntries(poly2.faces, f) for f = 1 : length(poly2.faces)) > 4
    box = Oblique.readPolyMeshData(foamFixture("box3D"))
    @test [p.type for p in box.patches] == [:patch, :patch, :wall, :wall, :symmetryPlane, :symmetry]
  end

  @testset "a case reads as its polyMesh directory" begin
    a = Oblique.readPolyMeshData(foamFixture("curved2D"))
    b = Oblique.readPolyMeshData(joinpath(foamFixture("curved2D"), "constant", "polyMesh"))
    @test a.points == b.points && a.faces.value == b.faces.value && a.owner == b.owner
  end
end

@asfunction @testset "polyMesh: ASCII, binary and compressed alike" begin
  # The binary and compressed meshes are the ASCII one rewritten by
  # foamFormatConvert, so every array is the same, bit for bit.
  a = Oblique.readPolyMeshData(foamFixture("cavity2D"))
  for name in ("cavity2DBinary", "cavity2DCompressed")
    b = Oblique.readPolyMeshData(foamFixture(name))
    @test b.points == a.points
    @test b.faces.offset == a.faces.offset && b.faces.value == a.faces.value
    @test b.owner == a.owner
    @test b.neighbour == a.neighbour
    @test b.nCells == a.nCells
    @test b.patches == a.patches
  end
  @test isfile(joinpath(foamFixture("cavity2DCompressed"), "constant", "polyMesh", "points.gz"))
  @test occursin("format      binary",
                 read(joinpath(foamFixture("cavity2DBinary"), "constant", "polyMesh", "owner"), String))
end

@asfunction @testset "polyMesh: cyclic and processor patches" begin
  m = Oblique.readPolyMeshData(foamFixture("cyclic2D"))
  cyc = Dict(p.name => p for p in m.patches if p.type === :cyclic)
  @test cyc[:left].neighbourPatch === :right && cyc[:right].neighbourPatch === :left
  @test cyc[:bottom].neighbourPatch === :top && cyc[:top].neighbourPatch === :bottom
  @test cyc[:left].separation == (-1.0, 0.0, 0.0) && cyc[:right].separation == (1.0, 0.0, 0.0)
  @test cyc[:top].separation == (0.0, 1.0, 0.0)

  # The cavity in four pieces: the pieces hold its cells once, and each
  # processor patch is met by its partner's, face for face.
  pieces = [Oblique.readPolyMeshData(joinpath(foamFixture("decomposed2D"), "processor$k")) for k = 0:3]
  @test sum(p.nCells for p in pieces) == Oblique.readPolyMeshData(foamFixture("decomposed2D")).nCells
  for (k, piece) in enumerate(pieces), p in piece.patches
    p.type === :processor || continue
    @test p.myProcNo == k - 1
    other = [q for q in pieces[p.neighbProcNo+1].patches if q.type === :processor && q.neighbProcNo == k - 1]
    @test length(other) == 1 && other[1].nFaces == p.nFaces
  end
  # a patch with no faces on this rank is read
  @test any(p -> p.nFaces == 0, pieces[1].patches)

  # OpenFOAM's owner of each cell: rank k's cells are processor k's, in order,
  # and the 3D decompositions name every rank and every cell
  owner = Oblique.readCellDecomposition(foamFixture("decomposed2D"))
  @test length(owner) == 400 && sort(unique(owner)) == 0:3
  for k = 0:3
    dir = joinpath(foamFixture("decomposed2D"), "processor$k", "constant", "polyMesh")
    addressing = Oblique._readLabels!(Oblique._openFoamFile(dir, "cellProcAddressing", ("labelList",)))
    @test addressing == findall(==(k), owner) .- 1
  end
  for (name, nR) in (("dualCube8", 3), ("cyclicCube8", 4))
    owner = Oblique.readCellDecomposition(joinpath(foamFixture(name), "constant"))
    @test length(owner) == Oblique.readPolyMeshData(foamFixture(name)).nCells
    @test sort(unique(owner)) == 0:nR-1
  end
  @test occursin("has no file 'cellDecomposition'",
                 foamRefusal(() -> Oblique.readCellDecomposition(foamFixture("cavity2D"))))
end

@asfunction @testset "polyMesh: what the reader refuses" begin
  @testset "a truncated file" begin
    for (name, file) in (("cavity2D", "points"), ("cavity2DBinary", "owner"),
                         ("cavity2DCompressed", "points.gz"))
      dir   = foamCopy(name)
      bytes = read(joinpath(dir, file))
      write(joinpath(dir, file), bytes[1 : length(bytes) ÷ 2])
      @test occursin("truncated", foamRefusal(() -> Oblique.readPolyMeshData(dir)))
    end
    dir = foamCopy("cavity2D")
    rm(joinpath(dir, "neighbour"))
    @test occursin("has no file 'neighbour'", foamRefusal(() -> Oblique.readPolyMeshData(dir)))
  end

  @testset "a file of the wrong class" begin
    dir = foamCopy("cavity2D")
    replaceOnce!(joinpath(dir, "owner"), "class       labelList;" => "class       vectorField;")
    @test occursin("its class is 'vectorField', where 'labelList' is expected",
                   foamRefusal(() -> Oblique.readPolyMeshData(dir)))
  end

  @testset "labels wider than the header says" begin
    # The binary owner rewritten with 64-bit labels: without an 'arch' entry its
    # list does not end where 32-bit labels put the end, and with one it reads.
    dir   = foamCopy("cavity2DBinary")
    owner = Oblique.readPolyMeshData(dir).owner .- 1
    bytes = read(joinpath(dir, "owner"))
    at    = findfirst(Vector{UInt8}("\n$(length(owner))\n("), bytes)
    wide  = vcat(bytes[1 : first(at)], Vector{UInt8}("$(length(owner))\n("),
                 reinterpret(UInt8, htol.(Int64.(owner))), Vector{UInt8}(")\n"))
    write(joinpath(dir, "owner"), wide)
    msg = foamRefusal(() -> Oblique.readPolyMeshData(dir))
    @test occursin("does not end where 32-bit labels", msg) && occursin("no 'arch' entry", msg)
    replaceOnce!(joinpath(dir, "owner"),
                 "format      binary;" => "format      binary;\n    arch        \"LSB;label=64;scalar=64\";")
    @test Oblique.readPolyMeshData(dir).owner == owner .+ 1
  end

  @testset "a patch type that is not read" begin
    for (to, why) in (("wedge", "axisymmetric"), ("cyclicAMI", "non-conformal"),
                      ("fancyWall", "not a type this reader knows"))
      dir = foamCopy("cavity2D")
      replaceOnce!(joinpath(dir, "boundary"), "type            wall;" => "type            $to;")
      msg = foamRefusal(() -> Oblique.readPolyMeshData(dir))
      @test occursin("patch 'movingWall' has type '$to'", msg) && occursin(why, msg)
    end
    dir = foamCopy("cyclic2D")
    replaceOnce!(joinpath(dir, "boundary"), "translational" => "rotational")
    @test occursin("only a translational cyclic is read", foamRefusal(() -> Oblique.readPolyMeshData(dir)))
    dir = foamCopy("cyclic2D")
    replaceOnce!(joinpath(dir, "boundary"), "neighbourPatch  right;" => "neighbourPatch  top;")
    @test occursin("not each other's partners", foamRefusal(() -> Oblique.readPolyMeshData(dir)))
  end

  @testset "faces out of OpenFOAM's order" begin
    m = Oblique.readPolyMeshData(foamFixture("cavity2D"))
    owner, neighbour = m.owner .- 1, m.neighbour .- 1

    dir = foamCopy("cavity2D")
    writeFoamLabels(joinpath(dir, "owner"), vcat(neighbour[1], owner[2:end]))
    writeFoamLabels(joinpath(dir, "neighbour"), vcat(owner[1], neighbour[2:end]))
    @test occursin("internal face 0 has owner 1 and neighbour 0",
                   foamRefusal(() -> Oblique.readPolyMeshData(dir)))

    dir = foamCopy("cavity2D")
    writeFoamLabels(joinpath(dir, "neighbour"), vcat(neighbour[2], neighbour[1], neighbour[3:end]))
    @test occursin("internal faces 0 and 1 are not in OpenFOAM's order",
                   foamRefusal(() -> Oblique.readPolyMeshData(dir)))

    dir = foamCopy("cavity2D")
    replaceOnce!(joinpath(dir, "boundary"), "startFace       780;" => "startFace       781;")
    @test occursin("patch 'fixedWalls' starts at face 781, where the one before it ends at 779",
                   foamRefusal(() -> Oblique.readPolyMeshData(dir)))

    dir = foamCopy("cavity2D")
    replaceOnce!(joinpath(dir, "owner"), "nCells: 400" => "nCells: 401")
    @test occursin("'owner' states nCells = 401, and the files hold 400",
                   foamRefusal(() -> Oblique.readPolyMeshData(dir)))

    dir = foamCopy("cavity2D")
    replaceOnce!(joinpath(dir, "faces"), "4(1 22 463 442)" => "4(1 22 463 9999)")
    @test occursin("face 0 names point 9999 of 882", foamRefusal(() -> Oblique.readPolyMeshData(dir)))
  end
end

@asfunction @testset "polyMesh: grids with OpenFOAM's geometry" begin
  # A 2D cell is its polygon and a 3D cell its pyramids, as OpenFOAM computes
  # them: in 3D the same arithmetic in the same order, so the volumes and the
  # centres are OpenFOAM's bit for bit; in 2D the area times the thickness is its
  # volume to round-off.
  @testset "$name" for name in ("cavity2D", "curved2D", "polygons2D", "box3D", "polyhedra3D")
    g = Oblique.readPolyMesh(foamFixture(name))
    D, n = g.dim, g.nInteriorCells
    V, _  = foamField(name, "V")
    C, Cb = foamField(name, "C")
    @test D == (endswith(name, "2D") ? 2 : 3)
    @test n == length(V)
    if D == 3
      @test g.cellVolume[1:n] == V
      @test g.cellCentroid[1:n, :] == C
    else
      h = foamThickness(name)
      @test maximum(abs(g.cellVolume[c] * h - V[c]) for c = 1:n) <= 1.0e-12 * maximum(V)
      @test maximum(abs(g.cellCentroid[c, d] - C[c, d]) for c = 1:n, d = 1:2) <=
            1.0e-12 * maximum(abs.(C))
    end
    # each patch's faces, in order, centred where OpenFOAM centres them
    for (pname, group) in g.boundaryGroup
      haskey(Cb, pname) || continue
      @test length(group.bface) == size(Cb[pname], 1)
      @test maximum(abs(g.faceCentroid[f, d] - Cb[pname][ib, d])
                    for (ib, f) in enumerate(group.bface), d = 1:D) <= 1.0e-14 * maximum(abs.(C))
    end
    # the total volume and the extreme faces as checkMesh measured them; in 2D
    # a side face is its edge times the thickness and an 'empty' face its cell
    ref = checkMeshGeometry(name)
    h   = D == 2 ? foamThickness(name) : 1.0
    faces = D == 3 ? g.faceArea : vcat(g.faceArea .* h, g.cellVolume[1:n])
    @test isapprox(sum(g.cellVolume[1:n]) * h, ref.total; rtol = 1.0e-13)
    @test isapprox(minimum(faces), ref.minFace; rtol = 1.0e-13)
    @test isapprox(maximum(faces), ref.maxFace; rtol = 1.0e-13)
    # every cell is closed: its faces' area vectors, each out of it, sum to zero
    worst = 0.0
    for c = 1:n
      s, mags = zeros(D), 0.0
      for i = 1:Oblique.nCellFaces(g, c)
        f, sg = Oblique.cellFace(g, c, i)
        s .+= sg .* g.faceArea[f] .* view(g.faceNormal, f, :)
        mags += g.faceArea[f]
      end
      worst = max(worst, maximum(abs.(s)) / mags)
    end
    @test worst <= 1.0e-15
    # the normal points from L to R: out of the owner, into the domain at a ghost
    @test all(f -> dot(view(g.faceNormal, f, :),
                       view(g.cellCentroid, g.RCell[f], :) - view(g.cellCentroid, g.LCell[f], :)) > 0,
              1:g.nFaces)
  end

  @testset "the formats build one grid" begin
    a = Oblique.readPolyMesh(foamFixture("cavity2D"))
    for name in ("cavity2DBinary", "cavity2DCompressed")
      b = Oblique.readPolyMesh(foamFixture(name))
      @test b.cellVolume == a.cellVolume && b.faceNormal == a.faceNormal
    end
  end
end

@asfunction @testset "polyMesh: the structured importer is the builder's front end" begin
  # The cavity, a blockMesh rectangle, read from OpenFOAM and built from its
  # points by UnstructGrid: the same cells and faces bit for bit, though the
  # faces come in another order, and so the same stencils in another order.
  g  = Oblique.readPolyMesh(foamFixture("cavity2D"))
  vc = zeros(21, 21, 2)
  for j = 1:21, i = 1:21
    vc[i, j, 1], vc[i, j, 2] = g.vertCoord[i + 21 * (j - 1), 1], g.vertCoord[i + 21 * (j - 1), 2]
  end
  u = Oblique.UnstructGrid(vc)
  n = u.nInteriorCells
  @test g.nInteriorCells == n && g.nFaces == u.nFaces
  @test g.cellVolume[1:n] == u.cellVolume[1:n]
  @test g.cellCentroid[1:n, :] == u.cellCentroid[1:n, :]
  @test all(Oblique.entries(g.cellVerts, c) == Oblique.entries(u.cellVerts, c) for c = 1:n)
  pair(gr, f) = minmax(gr.LCell[f], gr.RCell[f])
  uFace = Dict(pair(u, f) => f for f = 1:u.nInternalFaces)
  @test all(1:g.nInternalFaces) do f
    h = uFace[pair(g, f)]
    g.faceArea[f] == u.faceArea[h] && g.faceCentroid[f, :] == u.faceCentroid[h, :] &&
      g.faceNormal[f, :] == u.faceNormal[h, :]
  end
  for kind in Oblique.STENCIL_KINDS
    @test all(sort(Oblique.stencil(g, c, kind)) == sort(Oblique.stencil(u, c, kind)) for c = 1:n)
  end
end

@asfunction @testset "polyMesh: stencils from the connectivity" begin
  # The cells across a cell's faces, the cells sharing a point with it, and the
  # second less the first; a ghost has none. On these meshes a least-squares
  # gradient over either of the first two is exact for a linear field.
  for name in ("polygons2D", "curved2D", "polyhedra3D", "box3D")
    g = Oblique.readPolyMesh(foamFixture(name))
    D, n = g.dim, g.nInteriorCells
    points(c) = Set(Oblique.entries(g.cellVerts, c))
    for c = 1:n
      across = Set(nb for nb in (Oblique.cellFaceGeom(g, c, i)[1] for i = 1:Oblique.nCellFaces(g, c))
                   if nb <= n)
      sharing = Set(q for q = 1:n if q != c && !isempty(intersect(points(c), points(q))))
      @test Set(Oblique.stencil(g, c, Oblique.FaceNeighbours())) == across
      @test Set(Oblique.stencil(g, c, Oblique.WideNeighbours())) == sharing
      @test Set(Oblique.stencil(g, c, Oblique.CornerNeighbours())) == setdiff(sharing, across)
    end
    @test all(c -> isempty(Oblique.stencil(g, c, Oblique.WideNeighbours())), n+1:g.nCells)
    a = D == 2 ? [1.5, -0.7] : [1.5, -0.7, 0.3]
    U = reshape([sum(a[d] * g.cellCentroid[c, d] for d = 1:D) + 2.0 for c = 1:g.nCells], :, 1)
    for kind in (Oblique.FaceNeighbours(), Oblique.WideNeighbours())
      G = first(Oblique.grad(Oblique.LeastSquares(kind), g, U, Oblique.SerialExec()))
      @test maximum(abs(G[c, 1, d] - a[d]) for c = 1:n, d = 1:D) <= 1.0e-12
    end
  end
end

@asfunction @testset "polyMesh: what the grid refuses" begin
  @test occursin("is 2D, one cell thick between 'empty' patches, and 3D was asked for",
                 foamRefusal(() -> Oblique.readPolyMesh(foamFixture("cavity2D"); dim = 3)))
  @test occursin("is 3D and 2D was asked for",
                 foamRefusal(() -> Oblique.readPolyMesh(foamFixture("box3D"); dim = 2)))
  @test Oblique.readPolyMesh(foamFixture("box3D"); dim = 3).dim == 3
  @test occursin("joins two ranks' pieces",
                 foamRefusal(() -> Oblique.readPolyMesh(joinpath(foamFixture("decomposed2D"), "processor0"))))

  # an 'empty' side on a mesh that is not one cell thick
  dir = foamCopy("box3D")
  replaceOnce!(joinpath(dir, "boundary"), "type            symmetryPlane;" => "type            empty;")
  @test occursin("has 1 'empty' faces; a 2D mesh is one cell thick",
                 foamRefusal(() -> Oblique.readPolyMesh(dir)))

  # a cell whose faces do not close it: one face's points turned round
  m = Oblique.readPolyMeshData(foamFixture("polyhedra3D"))
  value = copy(m.faces.value)
  f = 1
  reverse!(view(value, m.faces.offset[f] : m.faces.offset[f+1] - 1))
  patches = [p.name => p.start : p.start + p.nFaces - 1 for p in m.patches]
  @test occursin("is not closed",
                 foamRefusal(() -> Oblique.UnstructGrid(m.points, Oblique.CSRList(m.faces.offset, value),
                                                    m.owner, m.neighbour, patches)))
  # and patches that do not tile the boundary faces
  short = [patches[1:end-1]; patches[end][1] => first(patches[end][2]) : last(patches[end][2]) - 1]
  @test occursin("the patches cover faces up to",
                 foamRefusal(() -> Oblique.UnstructGrid(m.points, m.faces, m.owner, m.neighbour, short)))
end

@asfunction @testset "polyMesh: cyclic patches reached through the halo" begin
  # A periodic mesh is the one-rank piece of itself: the cells across a pair
  # are halo copies of the cells inside the partner, moved by whole separations
  # and with their cells' identities, which the exchange fills. A paired face is
  # a face between a cell and a copy, a cell's distance long; the paired groups
  # are empty and say 'Periodic'; no cell touches a physical boundary; and a
  # cell's stencils name every cell across its faces and every cell sharing a
  # point with it, across a corner of two pairs too.
  @testset "$name" for name in ("cyclic2D", "cyclicCube8")
    m = Oblique.readPolyMeshData(foamFixture(name))
    g = Oblique.readPolyMesh(foamFixture(name))
    D, n = g.dim, m.nCells
    @test Oblique.ownedCells(g) == 1:n
    @test [h.rank for h in g.partition.neighbour] == [0]
    @test all(gr.nf == 0 && gr.boundaryCondition isa Oblique.Periodic for (_, gr) in g.boundaryGroup)
    @test !any(g.hasBoundary) && count(==(Oblique.GHOST), g.cellType) == 0
    for c = n+1 : g.nInteriorCells
      o = Oblique.domainCellId(g, c)
      shift = g.cellCentroid[c, :] .- g.cellCentroid[o, :]
      @test all(abs(s - round(s)) <= 1.0e-12 for s in shift) && any(!=(0), round.(shift))
      @test g.cellVolume[c] == g.cellVolume[o]
    end
    A = [Oblique.isOwned(g, c) ? 10.0 * Oblique.domainCellId(g, c) : -1.0 for c = 1:g.nCells]
    Oblique.exchangeHalo!(g, reshape(A, :, 1), Oblique.Workspace(10_000), Oblique.SerialExec())
    @test all(A[c] == 10.0 * Oblique.domainCellId(g, c) for c = 1:g.nInteriorCells)

    # one face per owned cell's face, each a cell's distance long
    src = Oblique.partitionSource(g)
    @test all(Oblique.nCellFaces(g, c) == Oblique.nCellFaces(src, c) for c = 1:n)
    @test all(isapprox(Oblique.faceDistance(g, f),
                       sqrt(sum(abs2, g.cellCentroid[g.RCell[f], :] .- g.cellCentroid[g.LCell[f], :]));
                       rtol = 1.0e-14) for f = 1:g.nComputedFaces)

    # the stencils against the cells across the faces and the points
    key(x) = Tuple(round.(Int, x .* 1.0e9))
    holders = Dict{Any,Set{Int}}()
    for c = 1:g.nInteriorCells, i = 1:Oblique.nCellVerts(g, c)
      push!(get!(holders, key(Oblique.cellVertex(g, c, i)), Set{Int}()), c)
    end
    for c = 1:n
      across = Set(Oblique.cellFaceGeom(g, c, i)[1] for i = 1:Oblique.nCellFaces(g, c))
      share  = setdiff(union((holders[key(Oblique.cellVertex(g, c, i))] for i = 1:Oblique.nCellVerts(g, c))...),
                       Set([c]))
      @test Set(Oblique.stencil(g, c, Oblique.FaceNeighbours())) == across
      @test Set(Oblique.stencil(g, c, Oblique.WideNeighbours())) == share
      @test Set(Oblique.stencil(g, c, Oblique.CornerNeighbours())) == setdiff(share, across)
    end
  end

  # decomposed, each rank's copies are filled from the rank that owns their cell
  gg = Oblique.readPolyMesh(foamFixture("cyclic2D"))
  grids, world = Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, 3); haloDepth = 2)
  arrays = [reshape([Oblique.isOwned(g, c) ? 10.0 * Oblique.domainCellId(g, c) : -1.0 for c = 1:g.nCells], :, 1)
            for g in grids]
  Oblique.exchangeAll!(grids, world, arrays, [Oblique.Workspace(10_000) for _ in grids])
  @test all(arrays[r][c] == 10.0 * Oblique.domainCellId(g, c)
            for (r, g) in enumerate(grids) for c = 1:g.nInteriorCells)
  @test sum(count(c -> Oblique.isOwned(g, c), 1:g.nCells) for g in grids) == 48

  # the faces of a pair must be each other's moved by the separation
  dir = foamCopy("cyclic2D")
  replaceOnce!(joinpath(dir, "boundary"), "separation      (1 0 0);" => "separation      (0.9 0 0);")
  @test occursin("of 'right' is not face", foamRefusal(() -> Oblique.readPolyMesh(dir)))
  dir = foamCopy("cyclic2D")
  replaceOnce!(joinpath(dir, "boundary"), "separation      (1 0 0);" => "separation      (1 0 0.1);")
  @test occursin("separated across the mesh's thickness", foamRefusal(() -> Oblique.readPolyMesh(dir)))
  m = Oblique.readPolyMeshData(foamFixture("cyclicCube4"))
  patches = [p.name => p.start : p.start + p.nFaces - 1 for p in m.patches]
  build(periodic) = Oblique.UnstructGrid(m.points, m.faces, m.owner, m.neighbour, patches; periodic = periodic)
  @test occursin("periodic patch 'nowhere' is not one of the patches",
                 foamRefusal(() -> build([(:xmin, :nowhere) => [1.0, 0.0, 0.0]])))
  @test occursin("patch 'xmin' is paired periodically twice",
                 foamRefusal(() -> build([(:xmin, :xmax) => [1.0, 0.0, 0.0],
                                          (:xmin, :ymax) => [0.0, 1.0, 0.0]])))
  @test occursin("periodic patches 'xmin' and 'xmax' have",
                 foamRefusal(() -> Oblique.UnstructGrid(m.points, m.faces, m.owner, m.neighbour,
                                                    [patches[1]; patches[2][1] => patches[2][2][1:end-1];
                                                     patches[3][1] => patches[2][2][end] : last(patches[3][2]);
                                                     patches[4:end]];
                                                    periodic = [(:xmin, :xmax) => [1.0, 0.0, 0.0]])))
  # unpaired, the cube's sides are ordinary groups and the grid has no halo
  @test isempty(build(Pair[]).partition.neighbour)

  # the box's pairing is its mesh's, so a paired group takes Periodic and only
  # it does; an empty group takes anything
  cavity = Oblique.readPolyMesh(foamFixture("cavity2D"))
  @test occursin(":movingWall has no periodic partner",
                 foamRefusal(() -> Oblique.setBC!(cavity, :movingWall, Oblique.Periodic())))
  box = Oblique.CartesianGrid([4, 3], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false))
  @test occursin(":right is paired periodically", foamRefusal(() -> Oblique.setBC!(box, :right, Oblique.Zerograd())))
  @test occursin(":top has no periodic partner", foamRefusal(() -> Oblique.setBC!(box, :top, Oblique.Periodic())))
  @test Oblique.setBC!(gg, :left, Oblique.SlipWall()) isa Oblique.SlipWall
end
