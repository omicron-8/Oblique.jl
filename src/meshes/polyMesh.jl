# OpenFOAM's 'polyMesh' as its files state it, the reader of those files, and
# the grid built from them. The files are 'points', 'faces', 'owner',
# 'neighbour' and 'boundary' in one directory, each in ASCII or binary and each
# possibly gzip-compressed ('points.gz'). Only the part of OpenFOAM's
# dictionary syntax a 'polyMesh' uses is read: the 'FoamFile' header, lists,
# and the patch dictionaries.

using Zlib_jll

"""
    PolyPatch

A patch of an OpenFOAM mesh as read: its `name`, `type` and faces `start` to
`start + nFaces - 1`; a cyclic patch names its partner and the separation that
carries the partner's faces onto its own, a processor patch its two ranks.
"""
struct PolyPatch
  name           :: Symbol
  type           :: Symbol
  start          :: Int64
  nFaces         :: Int64
  neighbourPatch :: Symbol                 # a cyclic's partner, or Symbol("")
  separation     :: NTuple{3,Float64}      # a cyclic's translation
  myProcNo       :: Int64                  # a processor patch's ranks, or -1
  neighbProcNo   :: Int64
end

"""
    PolyMeshData

An OpenFOAM mesh as read by `readPolyMeshData`, numbered from 1: `points`, one
row each; `faces`, a `CSRList` of each face's points; every face's `owner` and
each internal face's `neighbour`; and the `patches`. The faces are in
OpenFOAM's order, the internal faces by owner and then neighbour, then each
patch's in turn, and a face's points run so that its normal points out of its
owner.
"""
struct PolyMeshData
  points    :: Matrix{Float64}     # (point, 3)
  faces     :: CSRListH            # each face's points
  owner     :: Vector{Int64}       # every face's cell
  neighbour :: Vector{Int64}       # every internal face's other cell
  nCells    :: Int64
  patches   :: Vector{PolyPatch}
end

const POLY_PATCH_TYPES = (:patch, :wall, :empty, :symmetryPlane, :symmetry, :cyclic, :processor)

const POLY_PATCH_REFUSALS = Dict(
  :wedge                       => "an axisymmetric mesh needs axisymmetric source terms",
  :cyclicAMI                   => "it is a non-conformal coupling",
  :cyclicACMI                  => "it is a non-conformal coupling",
  :cyclicRepeatAMI             => "it is a non-conformal coupling",
  :nonConformalCyclic          => "it is a non-conformal coupling",
  :nonConformalError           => "it is a non-conformal coupling",
  :nonConformalProcessorCyclic => "it is a non-conformal coupling",
  :processorCyclic             => "it is a cyclic split between two ranks, and a periodic case " *
                                  "is read whole, by readPolyMesh, and cut by partitionedUnstructGrid",
  :mappedPatch                 => "it maps values from another region",
  :mappedWall                  => "it maps values from another region")

"""
    readPolyMesh(dir; dim = nothing, haloDepth = 2, cellOrder = GivenOrder())

The grid of OpenFOAM's `polyMesh`, read from a `constant/polyMesh` directory or
a case that holds one, each file ASCII, binary or compressed. A mesh one cell
thick between `empty` patches is 2D, its lower side's points kept; any other is
3D, and `dim` refuses a mesh of the other dimension. Each patch becomes a
boundary group of its name, in the file's order, and the `empty` ones are
dropped. A translational `cyclic` pair is periodic, the grid the periodic mesh's
one-rank piece reaching across it through a halo `haloDepth` deep. What
OpenFOAM's own check would refuse is refused, and so are a processor patch and
couplings that are not conformal. `cellOrder` renumbers the cells, as
`UnstructGrid` has it.
"""
function readPolyMesh(dir::AbstractString; dim::Union{Nothing,Integer} = nothing,
                     haloDepth::Integer = 2, cellOrder::CellOrdering = GivenOrder())
  m = readPolyMeshData(dir)
  D = _polyMeshDimension(m, dir, dim)
  for p in m.patches
    p.type === :processor &&
      error("OpenFOAM mesh: ", dir, ": patch '", p.name, "' joins two ranks' pieces; read ",
            "the decomposed case with readDecomposedPolyMesh, or the whole mesh and ",
            "partition it with partitionedUnstructGrid.")
  end
  D == 3 && return UnstructGrid(m.points, m.faces, m.owner, m.neighbour,
                                [p.name => p.start : p.start + p.nFaces - 1 for p in m.patches];
                                periodic = [ab => collect(t) for (ab, t) in _cyclicPairs(m)],
                                haloDepth = haloDepth, cellOrder = cellOrder)
  return _polyMeshGrid2D(m, dir, haloDepth, cellOrder)
end

# A mesh with 'empty' patches is 2D and any other 3D; 'dim' refuses the other.
function _polyMeshDimension(m::PolyMeshData, dir, dim)
  D = any(p -> p.type === :empty, m.patches) ? 2 : 3
  dim === nothing || dim == D ||
    error("OpenFOAM mesh: ", dir, " is ", D, "D",
          D == 2 ? ", one cell thick between 'empty' patches," : "", " and ", dim,
          "D was asked for.")
  return D
end

"""
    readCellDecomposition(case)

OpenFOAM's owner of each cell, as `decomposePar -cellDist` writes it to
`constant/cellDecomposition`: a rank from 0 per cell, in the mesh's order, for
`partitionedUnstructGrid`. `case` is the case or its `constant` directory.
"""
function readCellDecomposition(dir::AbstractString)
  constant = joinpath(dir, "constant")
  isdir(constant) && (dir = constant)
  r     = _openFoamFile(dir, "cellDecomposition", ("labelList",))
  owner = _readLabels!(r)
  all(>=(0), owner) || _foamError(r, "a cell is given a negative rank.")
  return owner
end

# Each pair of cyclic patches once, in the file's order: '(a, b) => t', 't' the
# translation that carries a's faces onto b's, which is b's separation.
function _cyclicPairs(m::PolyMeshData)
  pairs = Pair{Tuple{Symbol,Symbol},NTuple{3,Float64}}[]
  for (i, p) in enumerate(m.patches)
    p.type === :cyclic || continue
    j = findfirst(q -> q.name === p.neighbourPatch, m.patches)
    j > i && push!(pairs, (p.name, m.patches[j].name) => m.patches[j].separation)
  end
  return pairs
end

# The 2D grid of a mesh one cell thick: every cell has one 'empty' face on each
# of two planes normal to one axis.
function _polyMeshGrid2D(m::PolyMeshData, dir, haloDepth, cellOrder)
  c = _collapse2D(m, dir, _emptyExtents(m))
  return UnstructGrid(c.points, c.faces, c.owner, m.neighbour, c.patches; periodic = c.periodic,
                      haloDepth = haloDepth, cellOrder = cellOrder)
end

# What the collapse of a one-cell-thick mesh measures before it decides
# anything, per axis: the points' extent, the extent of the 'empty' faces'
# points, and the largest extent of one 'empty' face. A piece of a decomposed
# case reduces these across ranks, so every rank decides as the whole mesh
# would.
function _emptyExtents(m::PolyMeshData)
  e = (pointMin = fill(Inf, 3), pointMax = fill(-Inf, 3), sideMin = fill(Inf, 3),
       sideMax = fill(-Inf, 3), flat = zeros(3))
  for p in axes(m.points, 1), a = 1:3
    e.pointMin[a] = min(e.pointMin[a], m.points[p, a])
    e.pointMax[a] = max(e.pointMax[a], m.points[p, a])
  end
  for q in m.patches
    q.type === :empty || continue
    for f = q.start : q.start + q.nFaces - 1, a = 1:3
      x = [m.points[p, a] for p in entries(m.faces, f)]
      e.sideMin[a] = min(e.sideMin[a], minimum(x))
      e.sideMax[a] = max(e.sideMax[a], maximum(x))
      e.flat[a]    = max(e.flat[a], maximum(x) - minimum(x))
    end
  end
  return e
end

# The collapse itself. The points of the lower plane are kept, in the
# coordinates of the two other axes taken in turn after it, so the plane stays
# right-handed, and every other face becomes the edge it leaves there, its
# points in the face's order. A side that is not flat, or a cell extruded at a
# slant, is refused rather than projected. Returns the 2D points and edges,
# each edge's owner, the patches and periodic pairs, and which points ('keep')
# and faces ('kept') of 'm' they are.
function _collapse2D(m::PolyMeshData, dir, e)
  bad(msg...) = error("OpenFOAM mesh: ", dir, ": ", msg...)
  nFaces, nPoints = length(m.faces), size(m.points, 1)

  isEmpty = falses(nFaces)
  for p in m.patches
    p.type === :empty && (isEmpty[p.start : p.start + p.nFaces - 1] .= true)
  end
  emptyOf = [Int[] for _ = 1:m.nCells]
  for f = 1 : nFaces
    isEmpty[f] && push!(emptyOf[m.owner[f]], f)
  end
  c = findfirst(e -> length(e) != 2, emptyOf)
  c === nothing ||
    bad("cell ", c - 1, " has ", length(emptyOf[c]), " 'empty' faces; a 2D mesh is one cell ",
        "thick, with one on each side.")

  span(a) = e.pointMax[a] - e.pointMin[a]
  normal = [a for a = 1:3 if e.flat[a] <= 1.0e-8 * span(a)]
  length(normal) == 1 ||
    bad("the 'empty' faces do not lie in planes normal to one axis.")
  a = normal[1]
  lo, hi = e.sideMin[a], e.sideMax[a]
  tol    = 1.0e-8 * (hi - lo)
  onLow(p) = abs(m.points[p, a] - lo) <= tol
  for (c, (f1, f2)) in enumerate(emptyOf)
    onLow(entry(m.faces, f1, 1)) != onLow(entry(m.faces, f2, 1)) &&
      all(p -> abs(m.points[p, a] - lo) <= tol || abs(m.points[p, a] - hi) <= tol,
          vcat(entries(m.faces, f1), entries(m.faces, f2))) ||
      bad("cell ", c - 1, " does not have one 'empty' face on each of the two sides.")
  end

  u, v   = a % 3 + 1, (a + 1) % 3 + 1
  keep   = [p for p = 1:nPoints if onLow(p)]
  newId  = zeros(Int, nPoints)
  newId[keep] = 1 : length(keep)
  points = hcat(m.points[keep, u], m.points[keep, v])
  tolUV  = 1.0e-8 * max(span(u), span(v))

  faces, owner, kept, newStart = Vector{Int}[], Int[], Int[], zeros(Int, nFaces + 1)
  for f = 1 : nFaces
    newStart[f] = length(faces) + 1
    isEmpty[f] && continue
    low  = [p for p in entries(m.faces, f) if onLow(p)]
    high = [p for p in entries(m.faces, f) if !onLow(p)]
    length(low) == 2 && length(high) == 2 ||
      bad("face ", f - 1, " meets the lower side in ", length(low), " points; a side face of ",
          "a 2D mesh meets it in an edge.")
    over(h) = any(l -> abs(m.points[h, u] - m.points[l, u]) <= tolUV &&
                       abs(m.points[h, v] - m.points[l, v]) <= tolUV, low)
    all(over, high) || bad("face ", f - 1, " is not extruded straight across the mesh.")
    push!(faces, newId[low])
    push!(owner, m.owner[f])
    push!(kept, f)
  end
  newStart[nFaces+1] = length(faces) + 1
  patches = [p.name => newStart[p.start] : newStart[p.start] + p.nFaces - 1
             for p in m.patches if p.type !== :empty]
  periodic = Pair{Tuple{Symbol,Symbol},Vector{Float64}}[]
  for (pair, t) in _cyclicPairs(m)
    abs(t[a]) <= tol ||
      bad("cyclic patches '", pair[1], "' and '", pair[2], "' are separated across the ",
          "mesh's thickness.")
    push!(periodic, pair => [t[u], t[v]])
  end
  return (points = points, faces = CSRList(faces), owner = owner, patches = patches,
          periodic = periodic, keep = keep, kept = kept)
end

"""
    readPolyMeshData(dir)

Read the files of a `polyMesh` directory, or of a case that holds one in
`constant/polyMesh`, into a `PolyMeshData`, without building a grid.
"""
function readPolyMeshData(dir::AbstractString)
  case = joinpath(dir, "constant", "polyMesh")
  isdir(case) && (dir = case)
  isdir(dir) || error("OpenFOAM mesh: there is no directory ", dir, ".")

  points    = _readVectors!(_openFoamFile(dir, "points", ("vectorField",)))
  faces     = _readFaces!(_openFoamFile(dir, "faces", ("faceList", "faceCompactList")))
  ownerFile = _openFoamFile(dir, "owner", ("labelList",))
  owner     = _readLabels!(ownerFile) .+ 1
  neighbour = _readLabels!(_openFoamFile(dir, "neighbour", ("labelList",))) .+ 1
  patches   = _readPatches!(_openFoamFile(dir, "boundary", ("polyBoundaryMesh",)))

  nCells = max(maximum(owner; init = 0), maximum(neighbour; init = 0))
  mesh   = PolyMeshData(points, faces, owner, neighbour, nCells, patches)
  _checkPolyMesh(mesh, dir, get(ownerFile.header, "note", ""))
  return mesh
end

# What OpenFOAM's own mesh check requires of the files, and the counts the
# owner file's note states. A face or cell in a message is numbered from 0, as
# OpenFOAM numbers it.
function _checkPolyMesh(m::PolyMeshData, dir, note)
  bad(msg...) = error("OpenFOAM mesh: ", dir, ": ", msg...)
  nPoints, nFaces, nInternal = size(m.points, 1), length(m.faces), length(m.neighbour)

  length(m.owner) == nFaces ||
    bad("'owner' lists ", length(m.owner), " faces and 'faces' ", nFaces, ".")
  nInternal <= nFaces || bad("'neighbour' lists more faces than 'faces' does.")
  found = Dict("Points" => nPoints, "Cells" => m.nCells, "Faces" => nFaces,
               "InternalFaces" => nInternal)
  for t in eachmatch(r"n(Points|Cells|Faces|InternalFaces):\s*(\d+)", note)
    stated = parse(Int, t.captures[2])
    stated == found[t.captures[1]] ||
      bad("'owner' states n", t.captures[1], " = ", stated, ", and the files hold ",
          found[t.captures[1]], ".")
  end

  for f = 1 : nFaces
    nEntries(m.faces, f) >= 3 ||
      bad("face ", f - 1, " has ", nEntries(m.faces, f), " points; a face has at least three.")
    for p in entries(m.faces, f)
      1 <= p <= nPoints || bad("face ", f - 1, " names point ", p - 1, " of ", nPoints, ".")
    end
  end

  minimum(m.owner; init = 1) >= 1 && minimum(m.neighbour; init = 1) >= 1 ||
    bad("a face names a negative cell.")
  for f = 1 : nInternal
    m.owner[f] < m.neighbour[f] ||
      bad("internal face ", f - 1, " has owner ", m.owner[f] - 1, " and neighbour ",
          m.neighbour[f] - 1, "; the owner is the lower-numbered cell.")
    f > 1 && (m.owner[f], m.neighbour[f]) < (m.owner[f-1], m.neighbour[f-1]) &&
      bad("internal faces ", f - 2, " and ", f - 1,
          " are not in OpenFOAM's order, by owner and then by neighbour.")
  end
  nCellFaces = zeros(Int, m.nCells)
  for f = 1 : nFaces
    nCellFaces[m.owner[f]] += 1
    f <= nInternal && (nCellFaces[m.neighbour[f]] += 1)
  end
  c = findfirst(<(4), nCellFaces)
  c === nothing ||
    bad("cell ", c - 1, " has ", nCellFaces[c], " faces; a closed cell has at least four.")

  next = nInternal + 1
  for p in m.patches
    p.start == next ||
      bad("patch '", p.name, "' starts at face ", p.start - 1, ", where the one before it ends at ",
          next - 2, ".")
    p.nFaces >= 0 || bad("patch '", p.name, "' has ", p.nFaces, " faces.")
    next += p.nFaces
  end
  next == nFaces + 1 ||
    bad("the patches cover ", next - 1 - nInternal, " of the ", nFaces - nInternal, " boundary faces.")

  for p in m.patches
    p.type === :cyclic || continue
    k = findfirst(q -> q.name === p.neighbourPatch, m.patches)
    k === nothing && bad("cyclic patch '", p.name, "' names '", p.neighbourPatch,
                         "' as its partner, and there is no such patch.")
    q = m.patches[k]
    q.type === :cyclic && q.neighbourPatch === p.name && q.nFaces == p.nFaces ||
      bad("cyclic patches '", p.name, "' and '", q.name, "' are not each other's partners ",
          "with as many faces.")
  end
  return
end

# ------------------------------------------------------------------ files ---

# One file, read whole: where the next token starts, the header's entries, and
# the widths of a binary file's labels and scalars.
mutable struct FoamFileReader
  path        :: String
  data        :: Vector{UInt8}
  pos         :: Int
  header      :: Dict{String,String}
  binary      :: Bool
  labelBytes  :: Int
  scalarBytes :: Int
end

_foamError(r::FoamFileReader, msg...) = error("OpenFOAM mesh: ", r.path, ": ", msg...)

# Open 'name' in 'dir', or 'name.gz', and read its header. A header with no
# 'arch' entry, as OpenFOAM 10 writes, means 32-bit labels and 64-bit scalars.
function _openFoamFile(dir, name, classes)
  path = joinpath(dir, name)
  if isfile(path)
    data = read(path)
  elseif isfile(path * ".gz")
    path = path * ".gz"
    data = _gunzip(read(path), path)
  else
    error("OpenFOAM mesh: ", dir, " has no file '", name, "'.")
  end
  r = FoamFileReader(path, data, 1, Dict{String,String}(), false, 4, 8)
  _readHeader!(r)

  cls = get(r.header, "class", "")
  cls in classes ||
    _foamError(r, "its class is '", cls, "', where '", join(classes, "' or '"), "' is expected.")
  format = get(r.header, "format", "ascii")
  format in ("ascii", "binary") || _foamError(r, "its format '", format, "' is neither ascii nor binary.")
  r.binary = format == "binary"
  for part in split(get(r.header, "arch", ""), ';'; keepempty = false)
    part == "MSB" && _foamError(r, "it is big-endian, which is not read.")
    for (key, field) in (("label=", :labelBytes), ("scalar=", :scalarBytes))
      startswith(part, key) || continue
      bits = tryparse(Int, part[length(key)+1:end])
      bits in (32, 64) || _foamError(r, "its 'arch' entry gives ", part, ", which is not read.")
      setfield!(r, field, bits ÷ 8)
    end
  end
  return r
end

# The 'FoamFile' dictionary at the top of every file, its entries as text.
function _readHeader!(r::FoamFileReader)
  _tokenString(r, _nextToken!(r)) == "FoamFile" ||
    _foamError(r, "it does not begin with a 'FoamFile' header.")
  _expect!(r, '{')
  while true
    t = _nextToken!(r)
    _isChar(r, t, '}') && break
    key  = _tokenString(r, t)
    vals = String[]
    while true
      v = _nextToken!(r)
      _isChar(r, v, ';') && break
      push!(vals, strip(_tokenString(r, v), '"'))
    end
    r.header[key] = join(vals, " ")
  end
  return
end

_isSpace(b::UInt8) = b == 0x20 || b == 0x09 || b == 0x0a || b == 0x0d || b == 0x0c
_isPunct(b::UInt8) = b in (UInt8('('), UInt8(')'), UInt8('{'), UInt8('}'), UInt8(';'),
                           UInt8('['), UInt8(']'))

# Skip white space and comments, '// ...' and '/* ... */'.
function _skipSpace!(r::FoamFileReader)
  d, n = r.data, length(r.data)
  while r.pos <= n
    b = d[r.pos]
    if _isSpace(b)
      r.pos += 1
    elseif b == UInt8('/') && r.pos < n && d[r.pos+1] == UInt8('/')
      while r.pos <= n && d[r.pos] != 0x0a
        r.pos += 1
      end
    elseif b == UInt8('/') && r.pos < n && d[r.pos+1] == UInt8('*')
      r.pos += 2
      while r.pos < n && !(d[r.pos] == UInt8('*') && d[r.pos+1] == UInt8('/'))
        r.pos += 1
      end
      r.pos < n || _foamError(r, "it ends inside a comment.")
      r.pos += 2
    else
      return
    end
  end
  return
end

# The next token as a range of bytes: one punctuation character, a quoted
# string with its quotes, or a run of anything else.
function _nextToken!(r::FoamFileReader)
  _skipSpace!(r)
  d, n = r.data, length(r.data)
  r.pos <= n || _foamError(r, "it ends early; is it truncated?")
  a = r.pos
  if _isPunct(d[a])
    r.pos += 1
  elseif d[a] == UInt8('"')
    e = findnext(==(UInt8('"')), d, a + 1)
    e === nothing && _foamError(r, "it ends inside a quoted string.")
    r.pos = e + 1
  else
    while r.pos <= n && !_isSpace(d[r.pos]) && !_isPunct(d[r.pos])
      r.pos += 1
    end
  end
  return a : r.pos - 1
end

_tokenString(r::FoamFileReader, t) = String(r.data[t])
_isChar(r::FoamFileReader, t, c::Char) = length(t) == 1 && r.data[first(t)] == UInt8(c)

function _expect!(r::FoamFileReader, c::Char)
  t = _nextToken!(r)
  _isChar(r, t, c) ||
    _foamError(r, "'", c, "' is expected at byte ", first(t), ", and '", _tokenString(r, t),
               "' is there.")
  return
end

function _parseLabel(r::FoamFileReader, t)
  v = tryparse(Int64, _tokenString(r, t))
  v === nothing && _foamError(r, "an integer is expected, and '", _tokenString(r, t), "' is there.")
  return v
end

function _parseScalar(r::FoamFileReader, t)
  v = tryparse(Float64, _tokenString(r, t))
  v === nothing && _foamError(r, "a number is expected, and '", _tokenString(r, t), "' is there.")
  return v
end

# The bytes of a binary list of 'n' items of 'size' bytes each, between its
# parentheses. A file whose labels or scalars are wider than its header says
# does not end its list where the header puts the end, which is how a wrong
# width shows.
function _binaryBlock!(r::FoamFileReader, n, size, what)
  _expect!(r, '(')
  a, b = r.pos, r.pos + n * size - 1
  b < length(r.data) ||
    _foamError(r, "it ends inside its binary list of ", n, " ", what, "; is it truncated?")
  if r.data[b+1] != UInt8(')')
    arch = get(r.header, "arch", "")
    _foamError(r, "its binary list of ", n, " ", what, " does not end where ",
               8 * r.labelBytes, "-bit labels and ", 8 * r.scalarBytes, "-bit scalars put its end",
               isempty(arch) ? "; the header has no 'arch' entry to say otherwise." :
                               string("; the header's 'arch' is \"", arch, "\"."))
  end
  r.pos = b + 2
  return view(r.data, a : b)
end

# A list of labels: 'n(...)' in ASCII, 'n' and a block of raw bytes in binary,
# or 'n{v}', n copies of one value.
function _readLabels!(r::FoamFileReader)
  n = _parseLabel(r, _nextToken!(r))
  n >= 0 || _foamError(r, "a list is given a length of ", n, ".")
  _skipSpace!(r)
  if r.pos <= length(r.data) && r.data[r.pos] == UInt8('{')
    _expect!(r, '{')
    v = _parseLabel(r, _nextToken!(r))
    _expect!(r, '}')
    return fill(v, n)
  end
  if r.binary
    raw = _binaryBlock!(r, n, r.labelBytes, "labels")
    return r.labelBytes == 4 ? Int64.(ltoh.(reinterpret(Int32, raw))) :
                               Int64.(ltoh.(reinterpret(Int64, raw)))
  end
  _expect!(r, '(')
  out = Vector{Int64}(undef, n)
  for i = 1 : n
    out[i] = _parseLabel(r, _nextToken!(r))
  end
  _expect!(r, ')')
  return out
end

# A list of vectors, as a matrix with one row per vector.
function _readVectors!(r::FoamFileReader)
  n = _parseLabel(r, _nextToken!(r))
  n >= 0 || _foamError(r, "a list is given a length of ", n, ".")
  if r.binary
    raw = _binaryBlock!(r, n, 3 * r.scalarBytes, "vectors")
    x   = r.scalarBytes == 8 ? ltoh.(reinterpret(Float64, raw)) :
                               Float64.(ltoh.(reinterpret(Float32, raw)))
    return permutedims(reshape(x, 3, n))
  end
  _expect!(r, '(')
  out = Matrix{Float64}(undef, n, 3)
  for i = 1 : n
    _expect!(r, '(')
    for d = 1 : 3
      out[i, d] = _parseScalar(r, _nextToken!(r))
    end
    _expect!(r, ')')
  end
  _expect!(r, ')')
  return out
end

# The faces, as each face's points numbered from 1. A 'faceList' is
# 'n( k(p ...) ... )'; a 'faceCompactList', which OpenFOAM writes in binary, is
# two label lists, every face's first entry and then all the points.
function _readFaces!(r::FoamFileReader)
  if r.header["class"] == "faceCompactList"
    offset = _readLabels!(r)
    point  = _readLabels!(r)
    !isempty(offset) && offset[1] == 0 && issorted(offset) && offset[end] == length(point) ||
      _foamError(r, "its face offsets do not run from 0 to its number of points.")
    return CSRList(offset .+ 1, point .+ 1)
  end
  r.binary &&
    _foamError(r, "a binary 'faceList' is not read; OpenFOAM writes binary faces as a 'faceCompactList'.")
  n = _parseLabel(r, _nextToken!(r))
  n >= 0 || _foamError(r, "a list is given a length of ", n, ".")
  _expect!(r, '(')
  offset = Vector{Int64}(undef, n + 1)
  offset[1] = 1
  point = Int64[]
  for f = 1 : n
    k = _parseLabel(r, _nextToken!(r))
    _expect!(r, '(')
    for _ = 1 : k
      push!(point, _parseLabel(r, _nextToken!(r)) + 1)
    end
    _expect!(r, ')')
    offset[f+1] = offset[f] + k
  end
  _expect!(r, ')')
  return CSRList(offset, point)
end

# The patches, 'n( name { key value; ... } ... )'. Each entry is kept as its
# tokens, and only the keys a patch's type needs are read.
function _readPatches!(r::FoamFileReader)
  n = _parseLabel(r, _nextToken!(r))
  _expect!(r, '(')
  patches = PolyPatch[]
  for _ = 1 : n
    name = Symbol(_tokenString(r, _nextToken!(r)))
    _expect!(r, '{')
    entries = Dict{String,Vector{String}}()
    while true
      t = _nextToken!(r)
      _isChar(r, t, '}') && break
      vals, depth = String[], 0
      while true
        v = _nextToken!(r)
        depth == 0 && _isChar(r, v, ';') && break
        (_isChar(r, v, '(') || _isChar(r, v, '{')) && (depth += 1)
        (_isChar(r, v, ')') || _isChar(r, v, '}')) && (depth -= 1)
        push!(vals, _tokenString(r, v))
        depth == 0 && _isChar(r, v, '}') && break      # a sub-dictionary has no ';'
      end
      entries[_tokenString(r, t)] = vals
    end
    push!(patches, _polyPatch(r, name, entries))
  end
  _expect!(r, ')')
  return patches
end

function _polyPatch(r::FoamFileReader, name, e)
  function value(key)
    haskey(e, key) || _foamError(r, "patch '", name, "' has no '", key, "' entry.")
    return e[key]
  end
  function label(key)
    v = value(key)
    k = length(v) == 1 ? tryparse(Int64, v[1]) : nothing
    k === nothing && _foamError(r, "patch '", name, "' has '", key, " ", join(v, " "), "'.")
    return k
  end

  type = Symbol(join(value("type"), " "))
  if !(type in POLY_PATCH_TYPES)
    _foamError(r, "patch '", name, "' has type '", type, "', which is not read: ",
               get(POLY_PATCH_REFUSALS, type, "it is not a type this reader knows"),
               ". The types read are ", join(POLY_PATCH_TYPES, ", "), ".")
  end

  partner, separation = Symbol(""), (0.0, 0.0, 0.0)
  if type === :cyclic
    partner   = Symbol(join(value("neighbourPatch"), " "))
    transform = get(e, "transformType", get(e, "transform", String[]))
    transform == ["translational"] ||
      _foamError(r, "cyclic patch '", name, "' has the transform '", join(transform, " "),
                 "'; only a translational cyclic is read.")
    s = get(e, "separation", get(e, "separationVector", String[]))
    v = length(s) == 5 && s[1] == "(" && s[5] == ")" ? tryparse.(Float64, s[2:4]) : nothing
    (v === nothing || any(isnothing, v)) &&
      _foamError(r, "cyclic patch '", name, "' has no separation vector.")
    separation = (v[1], v[2], v[3])
  end
  myProc, neighbProc = -1, -1
  if type === :processor
    myProc, neighbProc = label("myProcNo"), label("neighbProcNo")
  end
  return PolyPatch(name, type, label("startFace") + 1, label("nFaces"), partner, separation,
                   myProc, neighbProc)
end

# ------------------------------------------------------------ compression ---

# zlib's stream state, field for field as 'zlib.h' declares it.
mutable struct ZStream
  next_in   :: Ptr{UInt8}
  avail_in  :: Cuint
  total_in  :: Culong
  next_out  :: Ptr{UInt8}
  avail_out :: Cuint
  total_out :: Culong
  msg       :: Ptr{UInt8}
  state     :: Ptr{Cvoid}
  zalloc    :: Ptr{Cvoid}
  zfree     :: Ptr{Cvoid}
  opaque    :: Ptr{Cvoid}
  data_type :: Cint
  adler     :: Culong
  reserved  :: Culong
  ZStream() = new(C_NULL, 0, 0, C_NULL, 0, 0, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, 0, 0, 0)
end

# A gzip file's contents, inflated in memory.
function _gunzip(src::Vector{UInt8}, path; label = "OpenFOAM mesh")
  z  = ZStream()
  rc = ccall((:inflateInit2_, libz), Cint, (Ref{ZStream}, Cint, Ptr{UInt8}, Cint),
             z, 15 + 16, ccall((:zlibVersion, libz), Ptr{UInt8}, ()), sizeof(ZStream))
  rc == 0 || error(label, ": ", path, ": zlib could not start (", rc, ").")
  out = Vector{UInt8}(undef, max(4 * length(src), 1 << 16))
  n   = 0
  GC.@preserve src out begin
    z.next_in, z.avail_in = pointer(src), Cuint(length(src))
    while true
      n == length(out) && resize!(out, 2 * length(out))
      z.next_out, z.avail_out = pointer(out) + n, Cuint(length(out) - n)
      rc = ccall((:inflate, libz), Cint, (Ref{ZStream}, Cint), z, 0)
      n  = length(out) - Int(z.avail_out)
      rc == 1 && break                                     # the end of the stream
      if rc != 0
        ccall((:inflateEnd, libz), Cint, (Ref{ZStream},), z)
        error(label, ": ", path,
              rc == -5 ? ": it ends inside its compressed stream; is it truncated?" :
                         string(": it is not a valid gzip stream (", rc, ")."))
      end
    end
  end
  ccall((:inflateEnd, libz), Cint, (Ref{ZStream},), z)
  return resize!(out, n)
end
