# ANSYS Fluent's '.msh' format (ASCII, binary single/double precision, and
# gzip-compressed '.msh.gz'), the reader of its sections, and the grid built
# from them. Sections are S-expressions '(id ...)': section IDs, the dimension
# '(2 nd)', machine config '(4 ...)' and zone headers '(39 ...)' / '(45 ...)'
# use decimal integers, whereas node (10), cell (12), face (13) and periodic
# shadow (18) headers and ASCII bodies use hexadecimal integers. Binary sections
# add 2000 (Float32 coordinates) or 3000 (Float64 coordinates) to the section ID
# and carry raw little-endian payload terminated by 'End of Binary Section'.

"""
    FluentPatch

A boundary face zone of an ANSYS Fluent `.msh` file as read: its decimal zone
`id`, `name`, Fluent boundary `type`, and faces `start` to `start + nFaces - 1`.
A translational periodic patch names its `partner` and the `separation` that
carries the partner's faces onto its own.
"""
struct FluentPatch
  id         :: Int64
  name       :: Symbol
  type       :: Symbol
  start      :: Int64
  nFaces     :: Int64
  partner    :: Symbol
  separation :: NTuple{3,Float64}
end

"""
    FluentMeshData

An ANSYS Fluent `.msh` mesh as read by `readFluentMeshData`, numbered from 1:
its dimension `dim` (2 or 3); `points`, one row each; `faces`, a `CSRList` of
each face's points; every face's `owner` and each internal face's `neighbour`;
and the boundary `patches`. Internal faces come first, ordered by `owner` and
then `neighbour` (`owner < neighbour`), followed by each boundary patch in the
file's order. In 3D a face's points are oriented so that its right-hand normal
points out of its owner.
"""
struct FluentMeshData
  dim       :: Int64
  points    :: Matrix{Float64}     # (point, dim)
  faces     :: CSRListH            # each face's points
  owner     :: Vector{Int64}       # every face's cell
  neighbour :: Vector{Int64}       # every internal face's other cell
  nCells    :: Int64
  patches   :: Vector{FluentPatch}
end

const FLUENT_BC_NAMES = Dict{Int64,Symbol}(
  2  => :interior,
  3  => :wall,
  4  => Symbol("pressure-inlet"),
  5  => Symbol("pressure-outlet"),
  7  => :symmetry,
  8  => Symbol("periodic-shadow"),
  9  => Symbol("pressure-far-field"),
  10 => Symbol("velocity-inlet"),
  12 => :periodic,
  14 => :fan,
  20 => Symbol("mass-flow-inlet"),
  24 => :interface,
  31 => :parent,
  36 => :outflow,
  37 => :axis)

const FLUENT_BC_REFUSALS = Dict{Int64,String}(
  14 => "internal jump / fan / porous-jump baffles are not supported",
  24 => "it is a non-conformal interface",
  31 => "hanging-node parent faces are not supported",
  37 => "an axisymmetric mesh needs axisymmetric source terms")

const FLUENT_TYPE_REFUSALS = Dict{Symbol,String}(
  :interface           => "it is a non-conformal interface",
  :parent              => "hanging-node parent faces are not supported",
  :axis                => "an axisymmetric mesh needs axisymmetric source terms",
  :fan                 => "internal jump / fan baffles are not supported",
  Symbol("porous-jump") => "internal jump / porous-jump baffles are not supported",
  :radiator            => "internal jump / radiator baffles are not supported")

# Known big-endian Fluent machine config IDs (legacy SPARC, SGI, HP-UX, IBM AIX).
const FLUENT_BIG_ENDIAN_IDS = Set{Int64}((1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                          16, 17, 18, 19, 20, 21, 22, 23, 26, 27, 28, 30,
                                          31, 32, 33, 35, 36, 37, 38, 39, 40, 41, 42))

"""
    readFluentMesh(path; dim = nothing, haloDepth = 2, cellOrder = GivenOrder())

The grid of an ANSYS Fluent `.msh` file (ASCII, binary, or gzip-compressed
`.msh.gz`). Both 2D and 3D conformal meshes are read, including mixed and
polygonal/polyhedral faces; `dim` refuses a mesh of the other dimension. Each
boundary face zone becomes a boundary group of its name, in the file's order.
Translational periodic zones paired by section `18` (`2018`/`3018` in binary)
become periodic halos `haloDepth` deep. Non-conformal interfaces, hanging-node
parent-child sections, axisymmetric boundaries, internal two-sided walls or
baffles, inactive cell zones and rotational periodic pairs are refused.
`cellOrder` renumbers the cells, as `UnstructGrid` has it.
"""
function readFluentMesh(path::AbstractString; dim::Union{Nothing,Integer} = nothing,
                        haloDepth::Integer = 2, cellOrder::CellOrdering = GivenOrder())
  m = readFluentMeshData(path)
  dim === nothing || dim == m.dim ||
    error("Fluent mesh: ", path, " is ", m.dim, "D, and ", dim, "D was asked for.")
  patches  = [p.name => p.start : p.start + p.nFaces - 1 for p in m.patches]
  periodic = _fluentPeriodicPairs(m)
  return UnstructGrid(m.points, m.faces, m.owner, m.neighbour, patches;
                      periodic = periodic, haloDepth = haloDepth, cellOrder = cellOrder)
end

# Each periodic pair once, in patch order: '(a, b) => t', where 't' carries
# a's faces onto b's (which is b's stored separation).
function _fluentPeriodicPairs(m::FluentMeshData)
  pairs = Pair{Tuple{Symbol,Symbol},Vector{Float64}}[]
  for (i, p) in enumerate(m.patches)
    p.partner === Symbol("") && continue
    j = findfirst(q -> q.name === p.partner, m.patches)
    j !== nothing && j > i &&
      push!(pairs, (p.name, m.patches[j].name) => collect(m.patches[j].separation[1:m.dim]))
  end
  return pairs
end

# --------------------------------------------------------- raw sections ---

struct _FluentNodeZone
  zoneId :: Int64
  first  :: Int64
  last   :: Int64
  nd     :: Int64
  coords :: Matrix{Float64}     # (last - first + 1, nd)
end

struct _FluentFaceBlock
  zoneId   :: Int64
  first    :: Int64
  last     :: Int64
  bcType   :: Int64
  faceType :: Int64
  offset   :: Vector{Int64}     # length n + 1, 1-based into verts
  verts    :: Vector{Int64}
  c0       :: Vector{Int64}
  c1       :: Vector{Int64}
end

struct _FluentShadowBlock
  perZone  :: Int64
  shadZone :: Int64
  fPer     :: Vector{Int64}
  fShad    :: Vector{Int64}
end

# File buffer backed by a single String for zero-allocation SubString float
# parsing and O(1) byte / binary access.
mutable struct _FluentReader
  path     :: String
  text     :: String
  bytes    :: Base.CodeUnits{UInt8,String}
  pos      :: Int
  intBytes :: Int
end

_fluentError(r::_FluentReader, msg...) = error("Fluent mesh: ", r.path, ": ", msg...)

function _openFluentFile(path::AbstractString)
  isfile(path) || error("Fluent mesh: there is no file ", path, ".")
  raw = read(path)
  if length(raw) >= 2 && raw[1] == 0x1f && raw[2] == 0x8b
    raw = _gunzip(raw, path; label = "Fluent mesh")
  end
  text = String(raw)
  return _FluentReader(String(path), text, codeunits(text), 1, 4)
end

@inline _fIsSpace(b::UInt8) = b == 0x20 || b == 0x09 || b == 0x0a || b == 0x0d || b == 0x0c

@inline function _fSkipSpace!(r::_FluentReader)
  b, n, p = r.bytes, length(r.bytes), r.pos
  @inbounds while p <= n && _fIsSpace(b[p])
    p += 1
  end
  r.pos = p
  return
end

@inline function _fExpectChar!(r::_FluentReader, c::Char)
  _fSkipSpace!(r)
  r.pos <= length(r.bytes) || _fluentError(r, "it ends early where '", c, "' is expected; is it truncated?")
  @inbounds got = r.bytes[r.pos]
  got == UInt8(c) ||
    _fluentError(r, "'", c, "' is expected at byte ", r.pos, ", and '", Char(got), "' is there.")
  r.pos += 1
  return
end

# Parse a decimal integer without allocating.
@inline function _fReadDec!(r::_FluentReader)
  _fSkipSpace!(r)
  b, n, p = r.bytes, length(r.bytes), r.pos
  p <= n || _fluentError(r, "it ends early where an integer is expected.")
  neg = false
  if @inbounds b[p] == UInt8('-')
    neg = true
    p += 1
  end
  v = Int64(0)
  start = p
  @inbounds while p <= n
    d = b[p] - UInt8('0')
    d > 0x09 && break
    v = v * 10 + Int64(d)
    p += 1
  end
  p > start || _fluentError(r, "a decimal integer is expected at byte ", start, ".")
  r.pos = p
  return neg ? -v : v
end

# Parse a non-negative hexadecimal integer without allocating.
@inline function _fReadHex!(r::_FluentReader)
  _fSkipSpace!(r)
  b, n, p = r.bytes, length(r.bytes), r.pos
  p <= n || _fluentError(r, "it ends early where a hexadecimal integer is expected.")
  v = Int64(0)
  start = p
  @inbounds while p <= n
    c = b[p]
    if UInt8('0') <= c <= UInt8('9')
      v = (v << 4) | Int64(c - UInt8('0'))
    elseif UInt8('a') <= c <= UInt8('f')
      v = (v << 4) | Int64(c - UInt8('a') + 0x0a)
    elseif UInt8('A') <= c <= UInt8('F')
      v = (v << 4) | Int64(c - UInt8('A') + 0x0a)
    else
      break
    end
    p += 1
  end
  p > start || _fluentError(r, "a hexadecimal integer is expected at byte ", start, ".")
  r.pos = p
  return v
end

# Parse a floating-point number using a zero-allocation SubString.
@inline function _fReadFloat!(r::_FluentReader)
  _fSkipSpace!(r)
  b, n, p = r.bytes, length(r.bytes), r.pos
  p <= n || _fluentError(r, "it ends early where a number is expected.")
  start = p
  @inbounds while p <= n
    c = b[p]
    (_fIsSpace(c) || c == UInt8('(') || c == UInt8(')')) && break
    p += 1
  end
  p > start || _fluentError(r, "a number is expected at byte ", start, ".")
  r.pos = p
  v = tryparse(Float64, SubString(r.text, start, p - 1))
  v === nothing && _fluentError(r, "a number is expected at byte ", start, ", and '",
                                SubString(r.text, start, p - 1), "' is there.")
  return v
end

# Read a quoted string (without quotes) or a bare token stopping at whitespace or parens.
function _fReadWord!(r::_FluentReader)
  _fSkipSpace!(r)
  b, n, p = r.bytes, length(r.bytes), r.pos
  p <= n || _fluentError(r, "it ends early where a name is expected.")
  if @inbounds b[p] == UInt8('"')
    p += 1
    start = p
    @inbounds while p <= n && b[p] != UInt8('"')
      p += 1
    end
    p <= n || _fluentError(r, "it ends inside a quoted string.")
    r.pos = p + 1
    return String(SubString(r.text, start, p - 1))
  end
  start = p
  @inbounds while p <= n
    c = b[p]
    (_fIsSpace(c) || c == UInt8('(') || c == UInt8(')')) && break
    p += 1
  end
  p > start || _fluentError(r, "a name is expected at byte ", start, ".")
  r.pos = p
  return String(SubString(r.text, start, p - 1))
end

# Skip tokens inside an already-opened S-expression until its matching ')'.
# Respects quoted strings so parens inside '"..."' do not affect nesting depth.
function _fSkipBalanced!(r::_FluentReader, depth::Int = 1)
  b, n, p = r.bytes, length(r.bytes), r.pos
  @inbounds while p <= n && depth > 0
    c = b[p]
    if c == UInt8('"')
      p += 1
      while p <= n && b[p] != UInt8('"')
        p += 1
      end
      p <= n || _fluentError(r, "it ends inside a quoted string.")
      p += 1
    elseif c == UInt8('(')
      depth += 1
      p += 1
    elseif c == UInt8(')')
      depth -= 1
      p += 1
    else
      p += 1
    end
  end
  depth == 0 || _fluentError(r, "it ends inside an unclosed section; is it truncated?")
  r.pos = p
  return
end

# Read the hex integers inside a section's header '(h1 h2 ...)'.
function _fReadHexHeader!(r::_FluentReader)
  _fExpectChar!(r, '(')
  hdr = Int64[]
  while true
    _fSkipSpace!(r)
    r.pos <= length(r.bytes) || _fluentError(r, "it ends inside a section header.")
    if @inbounds r.bytes[r.pos] == UInt8(')')
      r.pos += 1
      return hdr
    end
    push!(hdr, _fReadHex!(r))
  end
end

# Check whether a section has a body '(' or closes immediately with ')'.
# Consumes the '(' or ')'; returns true if a body follows.
function _fOpenBody!(r::_FluentReader)
  _fSkipSpace!(r)
  r.pos <= length(r.bytes) || _fluentError(r, "it ends early after a section header.")
  @inbounds c = r.bytes[r.pos]
  if c == UInt8(')')
    r.pos += 1
    return false
  elseif c == UInt8('(')
    r.pos += 1
    return true
  end
  _fluentError(r, "'(' or ')' is expected after a section header at byte ", r.pos,
               ", and '", Char(c), "' is there.")
end

# Low-level little-endian reads directly from the String buffer.
@inline function _fLoad(::Type{T}, r::_FluentReader, pos::Int) where {T}
  GC.@preserve r begin
    return ltoh(unsafe_load(Ptr{T}(pointer(r.text) + pos - 1)))
  end
end

@inline function _fReadBinInt!(r::_FluentReader)
  n = r.intBytes
  r.pos + n - 1 <= length(r.bytes) ||
    _fluentError(r, "it ends inside a binary section; is it truncated?")
  v = n == 4 ? Int64(_fLoad(Int32, r, r.pos)) : Int64(_fLoad(Int64, r, r.pos))
  r.pos += n
  return v
end

function _fMatchesAt(b::Base.CodeUnits{UInt8,String}, pos::Int, pat::Base.CodeUnits{UInt8,String})
  m = length(pat)
  pos + m - 1 <= length(b) || return false
  @inbounds for i = 1 : m
    b[pos + i - 1] == pat[i] || return false
  end
  return true
end

function _fFindBytes(b::Base.CodeUnits{UInt8,String}, pat::Base.CodeUnits{UInt8,String}, start::Int)
  m = length(pat)
  lastStart = length(b) - m + 1
  firstByte = @inbounds pat[1]
  @inbounds for p = start : lastStart
    b[p] == firstByte && _fMatchesAt(b, p, pat) && return p
  end
  return 0
end

# Match the end of a binary section: optional space, ')', optional space, then
# either 'End of Binary Section <secId>)' or a bare ')'.
function _fExpectBinaryEnd!(r::_FluentReader, secId::Int64)
  _fSkipSpace!(r)
  if r.pos > length(r.bytes) || @inbounds r.bytes[r.pos] != UInt8(')')
    _fluentError(r, "binary section ", secId, " did not end where its ",
                 8 * r.intBytes, "-bit layout put the end (byte ", r.pos,
                 "); check endianness, precision or truncation.")
  end
  r.pos += 1
  _fSkipSpace!(r)
  r.pos <= length(r.bytes) ||
    _fluentError(r, "it ends early closing binary section ", secId, ".")
  if @inbounds r.bytes[r.pos] == UInt8(')')
    r.pos += 1
    return
  end
  marker = codeunits("End of Binary Section")
  if _fMatchesAt(r.bytes, r.pos, marker)
    r.pos += length(marker)
    endId = _fReadDec!(r)
    endId == secId ||
      _fluentError(r, "binary section ", secId, " ended with 'End of Binary Section ", endId, "'.")
    _fExpectChar!(r, ')')
    return
  end
  _fluentError(r, "expected 'End of Binary Section ", secId, ")' at byte ", r.pos, ".")
end

# Skip an unknown binary section (id >= 2000) by locating its 'End of Binary Section <id>)'
# trailer; falls back to balanced skipping if the section has no body.
function _fSkipUnknownBinary!(r::_FluentReader, secId::Int64)
  _fSkipSpace!(r)
  if r.pos <= length(r.bytes) && @inbounds r.bytes[r.pos] == UInt8('(')
    r.pos += 1
    _fSkipBalanced!(r, 1)
  end
  if !_fOpenBody!(r)
    return
  end
  marker = codeunits("End of Binary Section")
  p = r.pos
  while true
    idx = _fFindBytes(r.bytes, marker, p)
    idx == 0 &&
      _fluentError(r, "unknown binary section ", secId, " has no 'End of Binary Section' marker.")
    r.pos = idx + length(marker)
    if _fReadDec!(r) == secId
      _fExpectChar!(r, ')')
      return
    end
    p = idx + length(marker)
  end
end

# ------------------------------------------------------- section readers ---

function _fReadMachineConfig!(r::_FluentReader)
  _fExpectChar!(r, '(')
  cfg = Int64[]
  while true
    _fSkipSpace!(r)
    r.pos <= length(r.bytes) || _fluentError(r, "it ends inside machine config '(4 ...)'.")
    if @inbounds r.bytes[r.pos] == UInt8(')')
      r.pos += 1
      break
    end
    push!(cfg, _fReadDec!(r))
  end
  _fSkipBalanced!(r, 1)
  if !isempty(cfg) && cfg[1] in FLUENT_BIG_ENDIAN_IDS
    _fluentError(r, "machine config id ", cfg[1], " is big-endian, which is not read.")
  end
  if length(cfg) >= 6
    cfg[6] in (4, 8) || _fluentError(r, "machine config specifies ", cfg[6], "-byte integers, which is not read.")
    r.intBytes = Int(cfg[6])
  end
  if length(cfg) >= 9
    (cfg[8] == 4 && cfg[9] == 8) ||
      _fluentError(r, "machine config specifies ", cfg[8], "-byte floats and ", cfg[9], "-byte doubles.")
  end
  return
end

function _fReadZoneHeader!(r::_FluentReader, zoneMeta::Dict{Int64,NamedTuple{(:name,:type),Tuple{Symbol,Symbol}}})
  _fExpectChar!(r, '(')
  zid   = _fReadDec!(r)
  ztype = Symbol(_fReadWord!(r))
  zname = Symbol(_fReadWord!(r))
  _fSkipBalanced!(r, 1)   # finish inner '(id type name ...)'
  _fSkipBalanced!(r, 1)   # finish outer '(39/45 (...) (...))'
  zoneMeta[zid] = (name = zname, type = ztype)
  return
end

function _fReadNodes!(r::_FluentReader, secId::Int64, dimRef::Ref{Int64},
                      declNodes::Ref{Int64}, nodeZones::Vector{_FluentNodeZone})
  hdr = _fReadHexHeader!(r)
  length(hdr) >= 4 || _fluentError(r, "node section ", secId, " header has fewer than 4 fields.")
  zid, first, last, ntype = hdr[1], hdr[2], hdr[3], hdr[4]
  nd = length(hdr) >= 5 ? hdr[5] : dimRef[]
  if zid == 0
    first == 1 || _fluentError(r, "node declaration starts at ", first, " instead of 1.")
    declNodes[] = last
    if length(hdr) >= 5 && hdr[5] > 0
      dimRef[] == 0 ? (dimRef[] = hdr[5]) :
        (dimRef[] == hdr[5] || _fluentError(r, "node declaration dimension ", hdr[5], " disagrees with ", dimRef[], "."))
    end
    _fOpenBody!(r) && _fluentError(r, "node declaration (zone 0) unexpectedly has a body.")
    return
  end
  hasBody = _fOpenBody!(r)
  n = last - first + 1
  n >= 0 || _fluentError(r, "node zone ", zid, " has range ", first, "..", last, ".")
  if !hasBody
    n == 0 || _fluentError(r, "node zone ", zid, " declares ", n, " nodes with no body.")
    return
  end
  nd in (2, 3) || _fluentError(r, "node zone ", zid, " has dimension ", nd, "; only 2D and 3D meshes are read.")
  dimRef[] == 0 ? (dimRef[] = nd) :
    (dimRef[] == nd || _fluentError(r, "node zone ", zid, " has dimension ", nd, " in a ", dimRef[], "D mesh."))
  ntype == 0 && _fluentError(r, "node zone ", zid, " has type 0 (virtual/inactive), which is not supported.")

  coords = Matrix{Float64}(undef, n, nd)
  if secId == 10
    @inbounds for i = 1 : n, d = 1 : nd
      coords[i, d] = _fReadFloat!(r)
    end
    _fExpectChar!(r, ')')
    _fExpectChar!(r, ')')
  else
    isFloat32 = (secId == 2010)
    elemBytes = isFloat32 ? 4 : 8
    need = n * nd * elemBytes
    r.pos + need - 1 <= length(r.bytes) ||
      _fluentError(r, "binary node section ", secId, " (zone ", zid, ") is truncated.")
    pos = r.pos
    if isFloat32
      @inbounds for i = 1 : n, d = 1 : nd
        coords[i, d] = Float64(_fLoad(Float32, r, pos))
        pos += 4
      end
    else
      @inbounds for i = 1 : n, d = 1 : nd
        coords[i, d] = _fLoad(Float64, r, pos)
        pos += 8
      end
    end
    r.pos = pos
    _fExpectBinaryEnd!(r, secId)
  end
  push!(nodeZones, _FluentNodeZone(zid, first, last, nd, coords))
  return
end

function _fReadCells!(r::_FluentReader, secId::Int64, declCells::Ref{Int64},
                      cellRanges::Vector{Tuple{Int64,Int64,Int64}})
  hdr = _fReadHexHeader!(r)
  length(hdr) >= 4 || _fluentError(r, "cell section ", secId, " header has fewer than 4 fields.")
  zid, first, last, ctype = hdr[1], hdr[2], hdr[3], hdr[4]
  if zid == 0
    first == 1 || _fluentError(r, "cell declaration starts at ", first, " instead of 1.")
    declCells[] = last
    _fOpenBody!(r) && _fluentError(r, "cell declaration (zone 0) unexpectedly has a body.")
    return
  end
  n = last - first + 1
  n >= 0 || _fluentError(r, "cell zone ", zid, " has range ", first, "..", last, ".")
  ctype == 0 && n > 0 &&
    _fluentError(r, "cell zone ", zid, " has type 0 (dead/inactive), which is not supported.")
  hasBody = _fOpenBody!(r)
  if hasBody
    if secId == 12
      for _ = 1 : n
        _fReadHex!(r)
      end
      _fExpectChar!(r, ')')
      _fExpectChar!(r, ')')
    else
      need = n * r.intBytes
      r.pos + need - 1 <= length(r.bytes) ||
        _fluentError(r, "binary cell section ", secId, " (zone ", zid, ") is truncated.")
      r.pos += need
      _fExpectBinaryEnd!(r, secId)
    end
  end
  n > 0 && push!(cellRanges, (zid, first, last))
  return
end

function _fReadFaces!(r::_FluentReader, secId::Int64, declFaces::Ref{Int64},
                      faceBlocks::Vector{_FluentFaceBlock})
  hdr = _fReadHexHeader!(r)
  length(hdr) >= 4 || _fluentError(r, "face section ", secId, " header has fewer than 4 fields.")
  zid, first, last, bcType = hdr[1], hdr[2], hdr[3], hdr[4]
  faceType = length(hdr) >= 5 ? hdr[5] : Int64(0)
  if zid == 0
    first == 1 || _fluentError(r, "face declaration starts at ", first, " instead of 1.")
    declFaces[] = last
    _fOpenBody!(r) && _fluentError(r, "face declaration (zone 0) unexpectedly has a body.")
    return
  end
  if haskey(FLUENT_BC_REFUSALS, bcType)
    _fluentError(r, "face zone ", zid, " has boundary type ", bcType, " (",
                 get(FLUENT_BC_NAMES, bcType, :unknown), "): ", FLUENT_BC_REFUSALS[bcType], ".")
  end
  faceType in (0, 2, 3, 4, 5) ||
    _fluentError(r, "face zone ", zid, " has face element type ", faceType, ", which is not read.")
  hasBody = _fOpenBody!(r)
  n = last - first + 1
  n >= 0 || _fluentError(r, "face zone ", zid, " has range ", first, "..", last, ".")
  if !hasBody
    n == 0 || _fluentError(r, "face zone ", zid, " declares ", n, " faces with no body.")
    return
  end

  variable = (faceType == 0 || faceType == 5)
  offset = Vector{Int64}(undef, n + 1)
  c0     = Vector{Int64}(undef, n)
  c1     = Vector{Int64}(undef, n)
  verts  = Int64[]
  sizehint!(verts, variable ? 4 * n : faceType * n)

  if secId == 13
    @inbounds for i = 1 : n
      offset[i] = length(verts) + 1
      nv = variable ? _fReadHex!(r) : faceType
      nv >= 2 || _fluentError(r, "face ", first + i - 1, " in zone ", zid, " has ", nv, " vertices.")
      for _ = 1 : nv
        push!(verts, _fReadHex!(r))
      end
      c0[i] = _fReadHex!(r)
      c1[i] = _fReadHex!(r)
    end
    offset[n + 1] = length(verts) + 1
    _fExpectChar!(r, ')')
    _fExpectChar!(r, ')')
  else
    ib = r.intBytes
    if !variable
      need = n * (faceType + 2) * ib
      r.pos + need - 1 <= length(r.bytes) ||
        _fluentError(r, "binary face section ", secId, " (zone ", zid, ") is truncated.")
      resize!(verts, faceType * n)
      pos = r.pos
      k = 1
      if ib == 4
        @inbounds for i = 1 : n
          offset[i] = k
          for _ = 1 : faceType
            verts[k] = Int64(_fLoad(Int32, r, pos)); pos += 4; k += 1
          end
          c0[i] = Int64(_fLoad(Int32, r, pos)); pos += 4
          c1[i] = Int64(_fLoad(Int32, r, pos)); pos += 4
        end
      else
        @inbounds for i = 1 : n
          offset[i] = k
          for _ = 1 : faceType
            verts[k] = Int64(_fLoad(Int64, r, pos)); pos += 8; k += 1
          end
          c0[i] = Int64(_fLoad(Int64, r, pos)); pos += 8
          c1[i] = Int64(_fLoad(Int64, r, pos)); pos += 8
        end
      end
      offset[n + 1] = k
      r.pos = pos
    else
      @inbounds for i = 1 : n
        offset[i] = length(verts) + 1
        nv = _fReadBinInt!(r)
        (2 <= nv <= 10000) ||
          _fluentError(r, "binary face ", first + i - 1, " in zone ", zid,
                       " reports ", nv, " vertices; check endianness or integer width.")
        for _ = 1 : nv
          push!(verts, _fReadBinInt!(r))
        end
        c0[i] = _fReadBinInt!(r)
        c1[i] = _fReadBinInt!(r)
      end
      offset[n + 1] = length(verts) + 1
    end
    _fExpectBinaryEnd!(r, secId)
  end
  push!(faceBlocks, _FluentFaceBlock(zid, first, last, bcType, faceType, offset, verts, c0, c1))
  return
end

function _fReadShadowFaces!(r::_FluentReader, secId::Int64,
                            shadows::Vector{_FluentShadowBlock})
  hdr = _fReadHexHeader!(r)
  length(hdr) == 4 ||
    _fluentError(r, "periodic shadow section ", secId, " header expects 4 fields, got ", length(hdr), ".")
  first, last, perZone, shadZone = hdr[1], hdr[2], hdr[3], hdr[4]
  hasBody = _fOpenBody!(r)
  n = last - first + 1
  n >= 0 || _fluentError(r, "periodic shadow section ", secId, " has range ", first, "..", last, ".")
  if !hasBody
    n == 0 || _fluentError(r, "periodic shadow section declares ", n, " pairs with no body.")
    return
  end
  fPer  = Vector{Int64}(undef, n)
  fShad = Vector{Int64}(undef, n)
  if secId == 18
    @inbounds for i = 1 : n
      fPer[i]  = _fReadHex!(r)
      fShad[i] = _fReadHex!(r)
    end
    _fExpectChar!(r, ')')
    _fExpectChar!(r, ')')
  else
    need = n * 2 * r.intBytes
    r.pos + need - 1 <= length(r.bytes) ||
      _fluentError(r, "binary periodic shadow section ", secId, " is truncated.")
    @inbounds for i = 1 : n
      fPer[i]  = _fReadBinInt!(r)
      fShad[i] = _fReadBinInt!(r)
    end
    _fExpectBinaryEnd!(r, secId)
  end
  push!(shadows, _FluentShadowBlock(perZone, shadZone, fPer, fShad))
  return
end

# ------------------------------------------------------- main reader & assembly ---

"""
    readFluentMeshData(path)

Read an ANSYS Fluent `.msh` or `.msh.gz` file (ASCII or binary) into a
`FluentMeshData`, validating counts, indices, face orientation, cell closure
and periodic pairings, without building a grid.
"""
function readFluentMeshData(path::AbstractString)
  r = _openFluentFile(path)
  dimRef    = Ref{Int64}(0)
  declNodes = Ref{Int64}(0)
  declCells = Ref{Int64}(0)
  declFaces = Ref{Int64}(0)
  nodeZones  = _FluentNodeZone[]
  cellRanges = Tuple{Int64,Int64,Int64}[]
  faceBlocks = _FluentFaceBlock[]
  shadows    = _FluentShadowBlock[]
  zoneMeta   = Dict{Int64,NamedTuple{(:name,:type),Tuple{Symbol,Symbol}}}()

  n = length(r.bytes)
  while true
    _fSkipSpace!(r)
    r.pos > n && break
    _fExpectChar!(r, '(')
    secId = _fReadDec!(r)
    if secId == 0 || secId == 1
      _fSkipBalanced!(r, 1)
    elseif secId == 2
      d = _fReadDec!(r)
      d in (2, 3) || _fluentError(r, "dimension is ", d, "; only 2D and 3D meshes are read.")
      dimRef[] == 0 ? (dimRef[] = d) :
        (dimRef[] == d || _fluentError(r, "dimension ", d, " disagrees with earlier ", dimRef[], "."))
      _fExpectChar!(r, ')')
    elseif secId == 4
      _fReadMachineConfig!(r)
    elseif secId in (10, 2010, 3010)
      _fReadNodes!(r, secId, dimRef, declNodes, nodeZones)
    elseif secId in (12, 2012, 3012)
      _fReadCells!(r, secId, declCells, cellRanges)
    elseif secId in (13, 2013, 3013)
      _fReadFaces!(r, secId, declFaces, faceBlocks)
    elseif secId in (18, 2018, 3018)
      _fReadShadowFaces!(r, secId, shadows)
    elseif secId in (39, 45)
      _fReadZoneHeader!(r, zoneMeta)
    elseif secId in (58, 59, 61, 2058, 3058, 2059, 3059, 2061, 3061)
      _fluentError(r, "section ", secId, " defines hanging-node parent-child connectivity, which is not supported.")
    elseif secId >= 2000
      _fSkipUnknownBinary!(r, secId)
    else
      _fSkipBalanced!(r, 1)
    end
  end

  return _assembleFluentMesh(r.path, dimRef[], declNodes[], declCells[], declFaces[],
                             nodeZones, cellRanges, faceBlocks, shadows, zoneMeta)
end

# Sort internal faces in place by (owner, neighbour) in O(nInternal) time.
function _sortInternalFaces!(intOffset::Vector{Int64}, intVerts::Vector{Int64},
                             intOwner::Vector{Int64}, intNeigh::Vector{Int64}, nCells::Int64)
  nInt = length(intOwner)
  nInt <= 1 && return intOffset, intVerts, intOwner, intNeigh
  counts = zeros(Int64, nCells)
  @inbounds for f = 1 : nInt
    counts[intOwner[f]] += 1
  end
  starts = Vector{Int64}(undef, nCells + 1)
  starts[1] = 1
  @inbounds for c = 1 : nCells
    starts[c + 1] = starts[c] + counts[c]
  end
  order = Vector{Int64}(undef, nInt)
  fill!(counts, 0)
  @inbounds for f = 1 : nInt
    c = intOwner[f]
    order[starts[c] + counts[c]] = f
    counts[c] += 1
  end
  # Insertion sort each cell's small bucket by neighbour.
  @inbounds for c = 1 : nCells
    lo, hi = starts[c], starts[c + 1] - 1
    for i = lo + 1 : hi
      fi = order[i]
      ni = intNeigh[fi]
      j = i - 1
      while j >= lo && intNeigh[order[j]] > ni
        order[j + 1] = order[j]
        j -= 1
      end
      order[j + 1] = fi
    end
  end
  newOffset = Vector{Int64}(undef, nInt + 1)
  newVerts  = Vector{Int64}(undef, length(intVerts))
  newOwner  = Vector{Int64}(undef, nInt)
  newNeigh  = Vector{Int64}(undef, nInt)
  k = 1
  @inbounds for i = 1 : nInt
    f = order[i]
    newOwner[i] = intOwner[f]
    newNeigh[i] = intNeigh[f]
    newOffset[i] = k
    a, b = intOffset[f], intOffset[f + 1] - 1
    for p = a : b
      newVerts[k] = intVerts[p]
      k += 1
    end
  end
  newOffset[nInt + 1] = k
  return newOffset, newVerts, newOwner, newNeigh
end

function _assembleFluentMesh(path, dim, declNodes, declCells, declFaces,
                             nodeZones, cellRanges, faceBlocks, shadows, zoneMeta)
  bad(msg...) = error("Fluent mesh: ", path, ": ", msg...)
  dim in (2, 3) || bad("no valid mesh dimension (2 or 3) was found.")
  isempty(nodeZones) && bad("no node sections were found.")
  isempty(faceBlocks) && bad("no face sections were found.")

  # --- Nodes ---
  maxNode = maximum(z.last for z in nodeZones)
  nNodes  = declNodes > 0 ? declNodes : maxNode
  maxNode <= nNodes ||
    bad("node index ", maxNode, " exceeds declared count ", nNodes, ".")
  points   = Matrix{Float64}(undef, nNodes, dim)
  nodeSeen = falses(nNodes)
  for z in nodeZones
    (1 <= z.first && z.last <= nNodes) ||
      bad("node zone ", z.zoneId, " range ", z.first, "..", z.last, " is outside 1..", nNodes, ".")
    @inbounds for i = z.first : z.last
      nodeSeen[i] && bad("node ", i, " is defined more than once.")
      nodeSeen[i] = true
    end
    points[z.first : z.last, :] .= z.coords
  end
  missNode = findfirst(!, nodeSeen)
  missNode === nothing || bad("node ", missNode, " of ", nNodes, " is missing.")

  # --- Cells ---
  maxCellFromFaces = Int64(0)
  for blk in faceBlocks
    maxCellFromFaces = max(maxCellFromFaces, maximum(blk.c0; init = Int64(0)),
                           maximum(blk.c1; init = Int64(0)))
  end
  maxCellFromZones = isempty(cellRanges) ? Int64(0) : maximum(r[3] for r in cellRanges)
  nCells = declCells > 0 ? declCells : max(maxCellFromZones, maxCellFromFaces)
  nCells > 0 || bad("no cells were found.")
  maxCellFromFaces <= nCells ||
    bad("a face names cell ", maxCellFromFaces, " of ", nCells, ".")
  if !isempty(cellRanges)
    cellSeen = falses(nCells)
    for (zid, first, last) in cellRanges
      (1 <= first && last <= nCells) ||
        bad("cell zone ", zid, " range ", first, "..", last, " is outside 1..", nCells, ".")
      @inbounds for c = first : last
        cellSeen[c] && bad("cell ", c, " is defined in more than one cell zone.")
        cellSeen[c] = true
      end
    end
    missCell = findfirst(!, cellSeen)
    missCell === nothing || bad("cell ", missCell, " of ", nCells, " is missing from cell zones.")
  end

  # --- Face counts & global Fluent face-ID coverage ---
  maxFace = maximum(blk.last for blk in faceBlocks)
  nFaces  = declFaces > 0 ? declFaces : maxFace
  maxFace <= nFaces ||
    bad("face index ", maxFace, " exceeds declared count ", nFaces, ".")
  totalFaces = sum(blk.last - blk.first + 1 for blk in faceBlocks)
  totalFaces == nFaces ||
    bad("face sections hold ", totalFaces, " faces where ", nFaces, " are declared.")
  faceSeen = falses(nFaces)
  for blk in faceBlocks
    (1 <= blk.first && blk.last <= nFaces) ||
      bad("face zone ", blk.zoneId, " range ", blk.first, "..", blk.last, " is outside 1..", nFaces, ".")
    @inbounds for f = blk.first : blk.last
      faceSeen[f] && bad("face ", f, " is defined more than once.")
      faceSeen[f] = true
    end
  end
  missFace = findfirst(!, faceSeen)
  missFace === nothing || bad("face ", missFace, " of ", nFaces, " is missing.")

  # --- Validate zone metadata & split internal vs boundary zones ---
  # Group face blocks by zoneId in first-seen order (handles split boundary zones).
  intBlocks   = _FluentFaceBlock[]
  bndZoneIds  = Int64[]
  bndByZone   = Dict{Int64,Vector{_FluentFaceBlock}}()
  for blk in faceBlocks
    meta = get(zoneMeta, blk.zoneId, nothing)
    if meta !== nothing && haskey(FLUENT_TYPE_REFUSALS, meta.type)
      bad("face zone '", meta.name, "' (id ", blk.zoneId, ") has type '", meta.type,
          "': ", FLUENT_TYPE_REFUSALS[meta.type], ".")
    end
    isInterior = blk.bcType == 2 || (meta !== nothing && meta.type === :interior)
    if isInterior
      push!(intBlocks, blk)
    else
      if !haskey(bndByZone, blk.zoneId)
        push!(bndZoneIds, blk.zoneId)
        bndByZone[blk.zoneId] = _FluentFaceBlock[]
      end
      push!(bndByZone[blk.zoneId], blk)
    end
  end

  # Validate vertex & cell indices across all blocks, and collect internal faces.
  nInternal = sum(blk.last - blk.first + 1 for blk in intBlocks; init = Int64(0))
  intOffset = Vector{Int64}(undef, nInternal + 1)
  intOwner  = Vector{Int64}(undef, nInternal)
  intNeigh  = Vector{Int64}(undef, nInternal)
  intVerts  = Int64[]
  sizehint!(intVerts, sum(length(blk.verts) for blk in intBlocks; init = 0))

  fi = 0
  for blk in intBlocks
    nb = length(blk.c0)
    @inbounds for i = 1 : nb
      fi += 1
      a, b = blk.offset[i], blk.offset[i + 1] - 1
      nv = b - a + 1
      (dim == 2 ? nv == 2 : nv >= 3) ||
        bad("face ", blk.first + i - 1, " in interior zone ", blk.zoneId, " has ", nv,
            " vertices; a ", dim, "D face has ", dim == 2 ? "two" : "at least three", ".")
      for p = a : b
        v = blk.verts[p]
        1 <= v <= nNodes || bad("face ", blk.first + i - 1, " names node ", v, " of ", nNodes, ".")
      end
      c0, c1 = blk.c0[i], blk.c1[i]
      (1 <= c0 <= nCells && 1 <= c1 <= nCells && c0 != c1) ||
        bad("interior face ", blk.first + i - 1, " in zone ", blk.zoneId,
            " has cells (", c0, ", ", c1, "); an interior face joins two distinct cells.")
      intOffset[fi] = length(intVerts) + 1
      # Fluent right-hand rule points c1 -> c0. We want owner < neighbour and
      # right-hand normal owner -> neighbour: keep when c1 < c0, reverse when c0 < c1.
      if c1 < c0
        intOwner[fi], intNeigh[fi] = c1, c0
        for p = a : b
          push!(intVerts, blk.verts[p])
        end
      else
        intOwner[fi], intNeigh[fi] = c0, c1
        if dim == 3
          for p = b : -1 : a
            push!(intVerts, blk.verts[p])
          end
        else
          for p = a : b
            push!(intVerts, blk.verts[p])
          end
        end
      end
    end
  end
  intOffset[nInternal + 1] = length(intVerts) + 1
  intOffset, intVerts, intOwner, intNeigh =
    _sortInternalFaces!(intOffset, intVerts, intOwner, intNeigh, nCells)

  # --- Boundary zones: validate, flatten per zone, build Fluent face-ID lookup ---
  # Store each boundary zone's faces (already oriented outward from owner in 3D)
  # along with their original Fluent global face IDs so periodic shadow section 18
  # can reorder the shadow zone to match the periodic zone face for face.
  bndNames   = Dict{Int64,Symbol}()
  bndTypes   = Dict{Int64,Symbol}()
  bndGlobal  = Dict{Int64,Vector{Int64}}()
  bndOwners  = Dict{Int64,Vector{Int64}}()
  bndOffsets = Dict{Int64,Vector{Int64}}()
  bndVerts   = Dict{Int64,Vector{Int64}}()
  seenNames  = Set{Symbol}()

  for zid in bndZoneIds
    blocks = bndByZone[zid]
    meta   = get(zoneMeta, zid, nothing)
    zname  = meta === nothing ? Symbol("zone_", zid) : meta.name
    ztype  = meta === nothing ? get(FLUENT_BC_NAMES, blocks[1].bcType, :patch) : meta.type
    zname in seenNames &&
      bad("duplicate boundary patch name '", zname, "' (zone ", zid, ").")
    push!(seenNames, zname)
    bndNames[zid] = zname
    bndTypes[zid] = ztype

    nf = sum(length(blk.c0) for blk in blocks)
    gids = Vector{Int64}(undef, nf)
    owns = Vector{Int64}(undef, nf)
    offs = Vector{Int64}(undef, nf + 1)
    vrts = Int64[]
    sizehint!(vrts, sum(length(blk.verts) for blk in blocks))
    k = 0
    for blk in blocks
      @inbounds for i = 1 : length(blk.c0)
        k += 1
        gid = blk.first + i - 1
        gids[k] = gid
        a, b = blk.offset[i], blk.offset[i + 1] - 1
        nv = b - a + 1
        (dim == 2 ? nv == 2 : nv >= 3) ||
          bad("boundary face ", gid, " in zone '", zname, "' has ", nv, " vertices; a ",
              dim, "D face has ", dim == 2 ? "two" : "at least three", ".")
        for p = a : b
          v = blk.verts[p]
          1 <= v <= nNodes || bad("boundary face ", gid, " names node ", v, " of ", nNodes, ".")
        end
        c0, c1 = blk.c0[i], blk.c1[i]
        if c0 > 0 && c1 > 0
          bad("face zone '", zname, "' (id ", zid, ") has faces joining two cells (", c0, ", ", c1,
              "); internal baffles or coupled walls are not supported.")
        elseif c0 == 0 && c1 == 0
          bad("boundary face ", gid, " in zone '", zname, "' has no adjacent cell.")
        end
        offs[k] = length(vrts) + 1
        if c0 > 0
          owns[k] = c0
          # Fluent RH normal points c1 -> c0 (inward into c0): reverse in 3D so it points outward.
          if dim == 3
            for p = b : -1 : a
              push!(vrts, blk.verts[p])
            end
          else
            for p = a : b
              push!(vrts, blk.verts[p])
            end
          end
        else
          owns[k] = c1
          # c0 == 0, c1 > 0: RH normal c1 -> c0 already points outward from c1.
          for p = a : b
            push!(vrts, blk.verts[p])
          end
        end
      end
    end
    offs[nf + 1] = length(vrts) + 1
    bndGlobal[zid]  = gids
    bndOwners[zid]  = owns
    bndOffsets[zid] = offs
    bndVerts[zid]   = vrts
  end

  # --- Periodic shadow sections (18 / 2018 / 3018) ---
  partners    = Dict{Int64,Symbol}()
  separations = Dict{Int64,NTuple{3,Float64}}()
  # Combine multiple section-18 blocks for the same (perZone, shadZone) pair if split.
  pairOrder = Tuple{Int64,Int64}[]
  pairMap   = Dict{Tuple{Int64,Int64},Tuple{Vector{Int64},Vector{Int64}}}()
  for sh in shadows
    key = (sh.perZone, sh.shadZone)
    if !haskey(pairMap, key)
      push!(pairOrder, key)
      pairMap[key] = (Int64[], Int64[])
    end
    append!(pairMap[key][1], sh.fPer)
    append!(pairMap[key][2], sh.fShad)
  end

  for (pz, sz) in pairOrder
    haskey(bndByZone, pz) ||
      bad("periodic shadow section names zone ", pz, ", which is not a boundary face zone.")
    haskey(bndByZone, sz) ||
      bad("periodic shadow section names shadow zone ", sz, ", which is not a boundary face zone.")
    pz == sz && bad("periodic zone ", pz, " is paired with itself.")
    (haskey(partners, pz) || haskey(partners, sz)) &&
      bad("periodic zone '", bndNames[haskey(partners, pz) ? pz : sz], "' is paired more than once.")

    fPer, fShad = pairMap[(pz, sz)]
    gPer, gShad = bndGlobal[pz], bndGlobal[sz]
    nf = length(gPer)
    (length(gShad) == nf && length(fPer) == nf) ||
      bad("periodic zones '", bndNames[pz], "' (", nf, " faces) and '", bndNames[sz],
          "' (", length(gShad), " faces) do not match the ", length(fPer), " shadow pairs.")

    posPer  = Dict{Int64,Int64}(g => i for (i, g) in enumerate(gPer))
    posShad = Dict{Int64,Int64}(g => i for (i, g) in enumerate(gShad))
    perm    = zeros(Int64, nf)
    usedS   = falses(nf)
    for k = 1 : nf
      ip = get(posPer, fPer[k], 0)
      is = get(posShad, fShad[k], 0)
      if ip == 0 || is == 0
        # Allow reversed (fShad, fPer) if an exporter flipped pair column order.
        ip2 = get(posPer, fShad[k], 0)
        is2 = get(posShad, fPer[k], 0)
        (ip2 > 0 && is2 > 0) ||
          bad("periodic shadow pair (", fPer[k], ", ", fShad[k], ") does not match zones '",
              bndNames[pz], "' and '", bndNames[sz], "'.")
        ip, is = ip2, is2
      end
      (perm[ip] == 0 && !usedS[is]) ||
        bad("periodic shadow section pairs a face of '", bndNames[pz], "' or '", bndNames[sz], "' twice.")
      perm[ip] = is
      usedS[is] = true
    end

    # Reorder shadow zone faces so face i of sz is the partner of face i of pz.
    oldOwn, oldOff, oldVrt, oldGid = bndOwners[sz], bndOffsets[sz], bndVerts[sz], bndGlobal[sz]
    newOwn = Vector{Int64}(undef, nf)
    newGid = Vector{Int64}(undef, nf)
    newOff = Vector{Int64}(undef, nf + 1)
    newVrt = Vector{Int64}(undef, length(oldVrt))
    wp = 1
    @inbounds for i = 1 : nf
      j = perm[i]
      newOwn[i] = oldOwn[j]
      newGid[i] = oldGid[j]
      newOff[i] = wp
      a, b = oldOff[j], oldOff[j + 1] - 1
      for p = a : b
        newVrt[wp] = oldVrt[p]
        wp += 1
      end
    end
    newOff[nf + 1] = wp
    bndOwners[sz], bndOffsets[sz], bndVerts[sz], bndGlobal[sz] = newOwn, newOff, newVrt, newGid

    # Compute translation t = centroid(sz[1]) - centroid(pz[1]) and verify pure translation.
    faceMean(offs, vrts, i) = begin
      a, b = offs[i], offs[i + 1] - 1
      invn = 1.0 / (b - a + 1)
      ntuple(d -> sum(points[vrts[p], d] for p = a : b) * invn, dim)
    end
    faceSpan(offs, vrts, i) = begin
      a, b = offs[i], offs[i + 1] - 1
      s = 0.0
      for p = a : b
        q = p == b ? a : p + 1
        s += sqrt(sum((points[vrts[q], d] - points[vrts[p], d])^2 for d = 1 : dim))
      end
      return s / (b - a + 1)
    end
    cP1 = faceMean(bndOffsets[pz], bndVerts[pz], 1)
    cS1 = faceMean(newOff, newVrt, 1)
    t   = ntuple(d -> cS1[d] - cP1[d], dim)
    for i = 2 : nf
      cP = faceMean(bndOffsets[pz], bndVerts[pz], i)
      cS = faceMean(newOff, newVrt, i)
      gap = sqrt(sum((cS[d] - cP[d] - t[d])^2 for d = 1 : dim))
      gap <= 1.0e-3 * max(faceSpan(bndOffsets[pz], bndVerts[pz], i), 1.0e-12) ||
        bad("periodic zones '", bndNames[pz], "' and '", bndNames[sz],
            "' are not a pure translation (gap ", gap, " at face ", i,
            "); rotational periodic boundaries are not supported.")
    end
    t3 = dim == 3 ? (t[1], t[2], t[3]) : (t[1], t[2], 0.0)
    partners[pz]    = bndNames[sz]
    partners[sz]    = bndNames[pz]
    separations[pz] = (-t3[1], -t3[2], -t3[3])
    separations[sz] = t3
  end

  # Refuse any periodic / periodic-shadow zone that lacked a section-18 pairing.
  for zid in bndZoneIds
    blocks = bndByZone[zid]
    bc = blocks[1].bcType
    zt = bndTypes[zid]
    if (bc in (8, 12) || zt in (:periodic, Symbol("periodic-shadow"))) && !haskey(partners, zid)
      bad("periodic zone '", bndNames[zid], "' (id ", zid,
          ") has no matching section 18 shadow-face pairing.")
    end
  end

  # --- Concatenate internal + boundary faces into CSRList, owner, neighbour, patches ---
  allOffset = Vector{Int64}(undef, nFaces + 1)
  allOwner  = Vector{Int64}(undef, nFaces)
  totalVerts = length(intVerts) + sum(length(bndVerts[zid]) for zid in bndZoneIds; init = 0)
  allVerts  = Vector{Int64}(undef, totalVerts)

  copyto!(allOffset, 1, intOffset, 1, nInternal + 1)
  copyto!(allOwner, 1, intOwner, 1, nInternal)
  copyto!(allVerts, 1, intVerts, 1, length(intVerts))

  patches = FluentPatch[]
  fCursor = nInternal
  vCursor = length(intVerts)
  for zid in bndZoneIds
    owns = bndOwners[zid]
    offs = bndOffsets[zid]
    vrts = bndVerts[zid]
    nf   = length(owns)
    startFace = fCursor + 1
    @inbounds for i = 1 : nf
      allOwner[fCursor + i]  = owns[i]
      allOffset[fCursor + i] = vCursor + offs[i]
    end
    copyto!(allVerts, vCursor + 1, vrts, 1, length(vrts))
    fCursor += nf
    vCursor += length(vrts)
    push!(patches, FluentPatch(zid, bndNames[zid], bndTypes[zid], startFace, nf,
                               get(partners, zid, Symbol("")),
                               get(separations, zid, (0.0, 0.0, 0.0))))
  end
  allOffset[nFaces + 1] = vCursor + 1

  # --- Check every cell has at least dim + 1 faces ---
  nCellFaces = zeros(Int64, nCells)
  @inbounds for f = 1 : nFaces
    nCellFaces[allOwner[f]] += 1
    f <= nInternal && (nCellFaces[intNeigh[f]] += 1)
  end
  minFaces = dim + 1
  cBad = findfirst(<(minFaces), nCellFaces)
  cBad === nothing ||
    bad("cell ", cBad, " has ", nCellFaces[cBad], " faces; a closed ", dim,
        "D cell has at least ", minFaces, ".")

  return FluentMeshData(dim, points, CSRList(allOffset, allVerts), allOwner, intNeigh, nCells, patches)
end
