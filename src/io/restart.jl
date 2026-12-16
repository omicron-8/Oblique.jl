# Restart file format. A continuation stores U, time, step and stable cell ids.
#
# V, gradients, halos, ghosts and cut geometry are rebuilt. The equation and
# body are recorded only through verification data.
#
# Write cells in ascending domainCellId, independent of rank count or local
# numbering. Store the key array so the reader can verify that order. On an
# octree the key array is also the mesh, so it names every owned leaf,
# including the covered ones a body has emptied.
#
# writeRestartFile/openRestartFile implement the container; writeRestart,
# readRestart! and restartGrid connect it to solver state.

# Container format.
# A fixed preamble is followed by typed sections and a trailing directory.
# Directory positions and lengths are measured while writing.
#
# Store every number in little-endian order.

# The CRLF in "OBLQRS\r\n" detects text-mode line-ending conversion.
const RESTART_MAGIC = UInt8[0x4f, 0x42, 0x4c, 0x51, 0x52, 0x53, 0x0d, 0x0a]

const RESTART_VERSION    = UInt32(1)
const RESTART_ORDER_MARK = UInt32(0x01020304)
const RESTART_PREAMBLE   = 40              # bytes: magic, version, mark, 3 x Int64
const RESTART_EXT        = "obq"

# Values per buffered write. Transpose state in blocks without copying it all.
const RESTART_BLOCK = 1 << 16

# Number of body samples stored for verification.
const RESTART_PROBES = 64

_restartKind(::Type{Int64})   = UInt8(1)
_restartKind(::Type{Float64}) = UInt8(2)
_restartKind(::Type{Float32}) = UInt8(3)
_restartKind(::Type{UInt8})   = UInt8(4)

function _restartType(kind::UInt8)
  kind == 0x01 && return Int64
  kind == 0x02 && return Float64
  kind == 0x03 && return Float32
  kind == 0x04 && return UInt8
  error("restart file: unknown section element kind ", Int(kind),
        " -- written by a newer version, or the directory is corrupt.")
end

# Directory metadata for one section. Offset and length are measured.
struct RestartSection
  name   :: String
  kind   :: UInt8
  ncomp  :: Int64          # components per record
  count  :: Int64          # records
  offset :: Int64          # byte position of the payload
  nbytes :: Int64
  crc    :: UInt32
end

mutable struct RestartWriter
  fid      :: IOStream
  sections :: Vector{RestartSection}
end

# CRC32 ('_crc32', utility/checksum.jl) catches corruption that the stored
# length cannot.

function _checkSectionName(w::RestartWriter, name::AbstractString)
  isempty(name) && error("restart file: a section name may not be empty.")
  isascii(name) || error("restart file: section name \"", name, "\" is not ASCII.")
  ncodeunits(name) <= 255 ||
    error("restart file: section name \"", name, "\" is longer than 255 bytes.")
  any(s -> s.name == name, w.sections) &&
    error("restart file: section \"", name, "\" is being written twice.")
  return
end

# Turn items[lo:hi] into records and write them where the stream is, returning
# the checksum of exactly those bytes. Components are contiguous per item, the
# transpose of U's [cell, variable] layout, so each cell is one record -- which
# is what lets a shared file seek to a cell.
function _writeRecords(fid::IOStream, ::Type{T}, items::AbstractVector,
                       lo::Integer, hi::Integer, nc::Integer, value) where {T}
  per = max(1, RESTART_BLOCK ÷ nc)
  buf = Vector{T}(undef, per * nc)
  crc = UInt32(0)
  i   = Int(lo)
  while i <= hi
    m = min(per, Int(hi) - i + 1)
    p = 0
    for j = i : i + m - 1
      it = items[j]
      for k = 1 : nc
        p += 1
        buf[p] = htol(T(value(it, k)))
      end
    end
    crc = _crc32(crc, buf, p * sizeof(T))
    GC.@preserve buf unsafe_write(fid, convert(Ptr{UInt8}, pointer(buf)),
                                  UInt(p * sizeof(T)))
    i += m
  end
  return crc
end

# Write one section from items and value(item, k), at the end of what is
# already written, and record where it went.
function writeSection!(w::RestartWriter, name::AbstractString, ::Type{T},
                       items::AbstractVector, ncomp::Integer, value) where {T}
  _checkSectionName(w, name)
  n  = length(items)
  nc = Int(ncomp)
  nc >= 1 || error("restart file: section \"", name, "\" has ", nc, " components.")
  off = position(w.fid)
  crc = _writeRecords(w.fid, T, items, 1, n, nc, value)
  push!(w.sections, RestartSection(String(name), _restartKind(T), nc, n,
                                   off, position(w.fid) - off, crc))
  return
end

# Flat section with one component per item.
writeSection!(w::RestartWriter, name::AbstractString, v::AbstractVector{T}) where {T} =
  writeSection!(w, name, T, v, 1, (x, _) -> x)

function createRestartFile(path::AbstractString)
  d = dirname(path)
  isempty(d) || mkpath(d)
  fid = open(path, "w")
  write(fid, RESTART_MAGIC)
  write(fid, htol(RESTART_VERSION))
  write(fid, htol(RESTART_ORDER_MARK))
  write(fid, htol(Int64(0)), htol(Int64(0)), htol(Int64(0)))   # patched at close
  position(fid) == RESTART_PREAMBLE ||
    error("restart file: preamble is ", position(fid), " bytes, expected ",
          RESTART_PREAMBLE, ".")
  return RestartWriter(fid, RestartSection[])
end

# The directory goes where the stream is, and the preamble is patched last, so
# a file without one says it was interrupted rather than looking complete.
function _writeDirectory!(fid::IOStream, sections::AbstractVector{RestartSection})
  dir = position(fid)
  for s in sections
    nb = codeunits(s.name)
    write(fid, htol(UInt32(length(nb))))
    write(fid, nb)
    write(fid, s.kind)
    write(fid, htol(s.ncomp), htol(s.count), htol(s.offset), htol(s.nbytes))
    write(fid, htol(s.crc))
  end
  total = position(fid)
  seek(fid, 16)                         # past the magic, the version and the mark
  write(fid, htol(Int64(dir)), htol(Int64(length(sections))), htol(Int64(total)))
  return
end

function closeRestartFile!(w::RestartWriter)
  _writeDirectory!(w.fid, w.sections)
  close(w.fid)
  return
end

# Reading.
# Keep the handle open so callers can seek to selected records. The functional
# openRestartFile form closes it afterward.
mutable struct RestartFile
  path      :: String
  fid       :: IOStream
  version   :: UInt32
  sections  :: Vector{RestartSection}
  byName    :: Dict{String,Int64}
  info      :: Dict{String,String}
  infoOrder :: Vector{String}
end

Base.close(f::RestartFile) = close(f.fid)

_readLE(fid, ::Type{T}) where {T} = ltoh(read(fid, T))

function openRestartFile(path::AbstractString)
  isfile(path) || error("restart file \"", path, "\" does not exist.")
  nbytes = filesize(path)
  nbytes >= RESTART_PREAMBLE ||
    error("restart file \"", path, "\" is ", nbytes, " bytes, shorter than the ",
          RESTART_PREAMBLE, "-byte preamble -- it was never finished.")

  fid   = open(path, "r")
  magic = read(fid, length(RESTART_MAGIC))
  if magic != RESTART_MAGIC
    close(fid)
    if length(magic) >= 6 && magic[1:6] == RESTART_MAGIC[1:6]
      error("restart file \"", path, "\": the magic number's line ending has been ",
            "translated (", magic[7:end], " instead of CR LF). The file has been ",
            "through a text-mode transfer or checkout, and every binary section ",
            "in it is corrupt.")
    end
    error("restart file \"", path, "\" is not an Oblique restart file (magic ", magic, ").")
  end

  version = _readLE(fid, UInt32)
  if version > RESTART_VERSION
    close(fid)
    error("restart file \"", path, "\" is version ", Int(version),
          ", and this build reads up to ", Int(RESTART_VERSION), ".")
  end
  orderMark = _readLE(fid, UInt32)
  if orderMark != RESTART_ORDER_MARK
    close(fid)
    error("restart file \"", path, "\": the byte-order mark reads ",
          string(orderMark, base = 16), " rather than ",
          string(RESTART_ORDER_MARK, base = 16), " -- the file is corrupt.")
  end

  dir      = _readLE(fid, Int64)
  nSection = _readLE(fid, Int64)
  total    = _readLE(fid, Int64)
  if total == 0
    close(fid)
    error("restart file \"", path, "\" has no directory: it was still being ",
          "written. The preamble is patched last, so this is what a run killed ",
          "part way through an output leaves behind.")
  end
  if total != nbytes
    close(fid)
    error("restart file \"", path, "\" declares ", total, " bytes and is ", nbytes,
          " -- ", nbytes < total ? "truncated" : "longer than declared", ".")
  end
  if !(0 < dir <= nbytes) || nSection < 0
    close(fid)
    error("restart file \"", path, "\": the directory offset (", dir,
          ") or section count (", nSection, ") is out of range.")
  end

  seek(fid, dir)
  sections = Vector{RestartSection}(undef, nSection)
  byName   = Dict{String,Int64}()
  for i = 1 : nSection
    nb   = Int(_readLE(fid, UInt32))
    name = String(read(fid, nb))
    kind = read(fid, UInt8)
    ncomp  = _readLE(fid, Int64)
    count  = _readLE(fid, Int64)
    offset = _readLE(fid, Int64)
    len    = _readLE(fid, Int64)
    crc    = _readLE(fid, UInt32)
    if !(offset >= RESTART_PREAMBLE && len >= 0 && offset + len <= dir)
      close(fid)
      error("restart file \"", path, "\": section \"", name, "\" claims bytes ",
            offset, ":", offset + len, ", which is not inside the file.")
    end
    if haskey(byName, name)
      close(fid)
      error("restart file \"", path, "\": section \"", name,
            "\" appears twice in the directory.")
    end
    sections[i]  = RestartSection(name, kind, ncomp, count, offset, len, crc)
    byName[name] = i
  end

  f = RestartFile(String(path), fid, version, sections, byName,
                  Dict{String,String}(), String[])
  if haskey(byName, "info")
    _parseInfo!(f, String(UInt8.(readSection(f, "info"))))
  end
  return f
end

function openRestartFile(fn::Function, path::AbstractString)
  f = openRestartFile(path)
  try
    return fn(f)
  finally
    close(f)
  end
end

hasSection(f::RestartFile, name::AbstractString) = haskey(f.byName, name)

function restartSection(f::RestartFile, name::AbstractString)
  haskey(f.byName, name) ||
    error("restart file \"", f.path, "\" has no section \"", name, "\". It has: ",
          join((s.name for s in f.sections), ", "), ".")
  return f.sections[f.byName[name]]
end

# Read a complete flat section and verify its checksum on demand.
function readSection(f::RestartFile, name::AbstractString)
  s = restartSection(f, name)
  T = _restartType(s.kind)
  seek(f.fid, s.offset)
  raw = read(f.fid, s.nbytes)
  length(raw) == s.nbytes ||
    error("restart file \"", f.path, "\": section \"", name, "\" is short (",
          length(raw), " of ", s.nbytes, " bytes).")
  _crc32(UInt32(0), raw, length(raw)) == s.crc ||
    error("restart file \"", f.path, "\": section \"", name,
          "\" fails its checksum. The file's length is right, so this is damage ",
          "rather than truncation.")
  return collect(ltoh.(reinterpret(T, raw)))
end

# Read a section as (ncomp, count), the on-disk transpose of U.
function readRecords(f::RestartFile, name::AbstractString)
  s = restartSection(f, name)
  return reshape(readSection(f, name), s.ncomp, s.count)
end

# Copy the records a caller asks for into 'dest', in one pass and without
# materialising the section. 'wanted' is (record, destination row) in ascending
# record order, which is what a merge against the key array produces.
#
# The checksum still covers the WHOLE section, because the pass reads all of it:
# a rank that took only its own records could not check the bytes it skipped,
# and a restart file is the one file that is read after something has gone
# wrong. What this buys is memory -- one block rather than one file, which is
# what makes a shared file readable at all.
function scatterSection!(dest::AbstractMatrix, f::RestartFile,
                         name::AbstractString,
                         wanted::AbstractVector{Tuple{Int64,Int64}})
  s  = restartSection(f, name)
  T  = _restartType(s.kind)
  nc = Int(s.ncomp)
  nc <= size(dest, 2) || error(
    "restart file \"", f.path, "\": section \"", name, "\" holds ", nc,
    " components and the destination has ", size(dest, 2), " columns.")

  per = max(1, RESTART_BLOCK ÷ nc)
  rec = nc * sizeof(T)
  raw = Vector{UInt8}(undef, per * rec)
  crc = UInt32(0)
  seek(f.fid, s.offset)
  w = 1
  j = 0
  while j < s.count
    m = Int(min(per, s.count - j))
    n = m * rec
    readbytes!(f.fid, raw, n) == n || error(
      "restart file \"", f.path, "\": section \"", name, "\" ends after ", j,
      " of ", s.count, " records.")
    crc  = _crc32(crc, raw, n)
    vals = reinterpret(T, raw)
    while w <= length(wanted) && wanted[w][1] <= j + m
      at = (wanted[w][1] - j - 1) * nc
      c  = wanted[w][2]
      for k = 1 : nc
        dest[c, k] = ltoh(vals[at + k])
      end
      w += 1
    end
    j += m
  end
  crc == s.crc || error(
    "restart file \"", f.path, "\": section \"", name,
    "\" fails its checksum. The file's length is right, so this is damage ",
    "rather than truncation.")
  w > length(wanted) || error(
    "restart file \"", f.path, "\": ", length(wanted) - w + 1,
    " requested record(s) lie past the end of section \"", name, "\".")
  return
end


# Text info section.
# Store scalars as 'key = value' lines. Seventeen digits round-trip Float64,
# and omitting host, time and rank metadata keeps equivalent files reproducible.
_infoNum(x::Integer) = string(Int64(x))
_infoNum(x::Real)    = @sprintf("%.17g", Float64(x))
_infoVec(v)          = join((_infoNum(x) for x in v), " ")

function _infoText(kv::AbstractVector{<:Pair})
  io = IOBuffer()
  for (k, v) in kv
    ('\n' in k || '=' in k) && error("restart info key \"", k, "\" is malformed.")
    '\n' in v && error("restart info value for \"", k, "\" contains a newline.")
    print(io, k, " = ", v, "\n")
  end
  return String(take!(io))
end

function _parseInfo!(f::RestartFile, text::AbstractString)
  for line in split(text, '\n')
    isempty(strip(line)) && continue
    parts = split(line, '='; limit = 2)
    length(parts) == 2 ||
      error("restart file \"", f.path, "\": info line \"", line, "\" has no '='.")
    k = String(strip(parts[1]))
    haskey(f.info, k) &&
      error("restart file \"", f.path, "\": info key \"", k, "\" appears twice.")
    f.info[k] = String(strip(parts[2]))
    push!(f.infoOrder, k)
  end
  return
end

function restartInfo(f::RestartFile, key::AbstractString)
  haskey(f.info, key) ||
    error("restart file \"", f.path, "\" records no \"", key, "\". It records: ",
          join(f.infoOrder, ", "), ".")
  return f.info[key]
end

restartInfo(f::RestartFile, key::AbstractString, default) = get(f.info, key, default)

restartInt(f::RestartFile, key)    = parse(Int64,   restartInfo(f, key))
restartFloat(f::RestartFile, key)  = parse(Float64, restartInfo(f, key))
restartInts(f::RestartFile, key)   = parse.(Int64,   split(restartInfo(f, key)))
restartFloats(f::RestartFile, key) = parse.(Float64, split(restartInfo(f, key)))

restartTime(f::RestartFile)      = restartFloat(f, "time")
restartStep(f::RestartFile)      = restartInt(f, "step")
restartDim(f::RestartFile)       = restartInt(f, "dim")
restartVariables(f::RestartFile) = restartInt(f, "variables")
restartCellCount(f::RestartFile) = restartInt(f, "cells")
restartGridKind(f::RestartFile)  = restartInfo(f, "grid")

restartKeys(f::RestartFile)  = readSection(f, "key")
restartState(f::RestartFile) = readRecords(f, "state")

function restartFaceKeys(f::RestartFile)
  K = readRecords(f, "face.key")
  return NTuple{2,Int64}[(K[1, j], K[2, j]) for j = 1 : size(K, 2)]
end


# Grid metadata.

_dimOf(::Grid{D}) where {D} = D

_gridKind(::CartesianGrid) = "CartesianGrid"
_gridKind(::UnstructGrid)  = "UnstructGrid"
_gridKind(::OctreeGrid)    = "OctreeGrid"

# Store compact mesh metadata for Cartesian and octree grids. Octree topology
# remains in the key array; unstructured grids contribute no compact metadata
# but a duct's section.
function _gridInfo!(kv, grid::CartesianGrid)
  push!(kv, "grid.N"  => _infoVec(grid.S_globalN))
  push!(kv, "grid.x0" => _infoVec(grid.S_x0))
  push!(kv, "grid.x1" => _infoVec(grid.S_x1))
  uniformBox(grid) || push!(kv, "grid.graded" => _infoVec(Int[a isa GradedAxis for a in grid.axes]))
  return
end

# A graded axis's face coordinates, a section 'axis.<d>' each, which every
# piece of the box holds alike: a run of another grading has the same cells and
# keys, and its coordinates are what tell it apart.
restartAxes(grid::Grid) = Pair{String,Vector{Float64}}[]
restartAxes(grid::CartesianGrid) =
  Pair{String,Vector{Float64}}["axis." * string(d) => axisFaces(grid.axes[d], grid.S_globalN[d])
                               for d = 1 : _dimOf(grid) if grid.axes[d] isa GradedAxis]

# A file written from a graded box names the same graded axes as the box
# reading it, with the same faces, exactly.
function checkRestartAxes(f::RestartFile, grid::Grid)
  want = restartAxes(grid)
  for d = 1 : _dimOf(grid)
    name = "axis." * string(d)
    i    = findfirst(p -> first(p) == name, want)
    if !hasSection(f, name)
      i === nothing || error(
        "restart file \"", f.path, "\" was written from a box uniform along axis ", d,
        " and this box is graded along it.")
      continue
    end
    i === nothing && error(
      "restart file \"", f.path, "\" was written from a box graded along axis ", d,
      " and this box is uniform along it.")
    X = readSection(f, name)
    X == last(want[i]) || error(
      "restart file \"", f.path, "\" was written from a box graded otherwise along axis ", d,
      ": its faces and this box's differ by up to ",
      length(X) == length(last(want[i])) ? maximum(abs, X .- last(want[i])) : Inf, ".")
  end
  return
end

function _gridInfo!(kv, grid::OctreeGrid)
  push!(kv, "grid.x0"       => _infoVec(grid.x0))
  push!(kv, "grid.x1"       => _infoVec(grid.x1))
  push!(kv, "grid.maxLevel" => _infoNum(grid.maxLevel))
  any(grid.periodic) && push!(kv, "grid.periodic" => _infoVec(Int.(grid.periodic)))
  return
end

# A duct's section at the probe sequence's points between its ends, which every
# piece of the duct holds alike, so a piece needs no other rank's.
function _gridInfo!(kv, grid::UnstructGrid)
  section = ductSection(grid)
  section === nothing && return
  xs = [p[1] for p in restartProbePoints([section.x0], [section.x1], RESTART_PROBES, Val(1))]
  push!(kv, "section.x"    => _infoVec(xs))
  push!(kv, "section.area" => _infoVec(_sectionAt(section.area, x) for x in xs))
  return
end

# A file written from a duct holds its section, and a duct reading one must have
# the same section at every point the file names, exactly.
function checkRestartSection(f::RestartFile, grid::Grid)
  section = ductSection(grid)
  written = restartInfo(f, "section.area", nothing) !== nothing
  if section === nothing
    written && error(
      "restart file \"", f.path, "\" was written from a duct with a cross-section and ",
      "this grid has none. Build the duct with the section the run had.")
    return
  end
  written || error(
    "restart file \"", f.path, "\" was written from a mesh without a cross-section and ",
    "this duct has one.")
  xs, As = restartFloats(f, "section.x"), restartFloats(f, "section.area")
  for i in eachindex(xs)
    A = _sectionAt(section.area, xs[i])
    A == As[i] || error(
      "restart file \"", f.path, "\" was written from a duct of another cross-section: ",
      "at x = ", xs[i], " the file's is ", As[i], " and this duct's ", A, ".")
  end
  return
end

# The cells a restart file names. An embedded body turns a covered cell into a
# ghost, but it is still a leaf of the tree and the key array is what carries
# the tree, so a cut mesh names more cells than it advances.
@inline restartOwns(grid::Grid, c::Integer)       = isOwned(grid, c)
@inline restartOwns(grid::OctreeGrid, c::Integer) = _ownsLeaf(grid, Int(c))

# Sort those cells by domainCellId and reject duplicate identities.
#
# Materialise keys before sorting because Cartesian domainCellId is expensive
# to recompute during every comparison.
function restartOrder(grid::Grid)
  n = 0
  for c = 1 : grid.nCells
    restartOwns(grid, c) && (n += 1)
  end
  cells = Vector{Int64}(undef, n)
  keys  = Vector{Int64}(undef, n)
  i = 0
  for c = 1 : grid.nCells
    restartOwns(grid, c) || continue
    i += 1
    cells[i] = c
    keys[i]  = domainCellId(grid, c)
  end
  perm = sortperm(keys)
  for j = 2 : n
    keys[perm[j]] > keys[perm[j-1]] || error(
      "restart: cells ", cells[perm[j-1]], " and ", cells[perm[j]],
      " share the identity ", keys[perm[j]], ". The key is what a restart file ",
      "is indexed by, so this grid cannot be written.")
  end
  return cells[perm]
end


# Faces.
# A scheme whose cache keeps state the solution does not determine, PISO's face
# flux, writes it per face. A face is named by cells, so pieces reassemble across
# rank counts as cells do: a face between two cells of the domain by their two
# identities, lower first, and a face on the domain's edge by its inside cell's
# identity and minus its place in that cell's list of faces. That place is the
# same on every rank count, because a cell's sums run in that order. A periodic
# seam is an edge, whether the cell across it is a ghost (serially) or a halo
# cell (decomposed). A value is stored running from the key's first cell, so a
# face oriented the other way reads its negation, which is exact.

# Whether c is a cell of the domain under its own identity: not a ghost, and not
# a periodic image across the domain's edge.
@inline _restartInside(grid::Grid, c::Integer) = !isGhost(grid, c)

@inline _restartInside(grid::UnstructGrid, c::Integer) =
  !isGhost(grid, c) && !(grid.recipe isa PeriodicPiece && !iszero(grid.recipe.shift[c]))

@inline _restartInside(grid::OctreeGrid{D}, c::Integer) where {D} =
  !isGhost(grid, c) && _inRoot(ntuple(d -> grid.cellIJK[c,d], Val(D)), grid.cellLevel[c])

@inline function _restartInside(grid::CartesianGrid{D}, c::Integer) where {D}
  isGhost(grid, c) && return false
  ijk = ijkOfIndex(gridShape(grid), c)
  for d = 1 : D
    g = ijk[d] - 1 - grid.S_nGhost + grid.S_ijkOffset[d]
    (g < 0 || g >= grid.S_globalN[d]) && return false
  end
  return true
end

# Face f's key; the sign orienting its value from the key's first cell; the cell
# whose owner writes it; and the other cell of the domain beside it, or 0.
# Nothing for a face with no cell of the domain beside it.
function _restartFaceKey(grid::Grid, f::Integer)
  L, R = LCell(grid, f), RCell(grid, f)
  inL, inR = _restartInside(grid, L), _restartInside(grid, R)
  if inL && inR
    a, b = domainCellId(grid, L), domainCellId(grid, R)
    return a < b ? ((a, b), Int8(1), L, R) : ((b, a), Int8(-1), R, L)
  elseif inL || inR
    c = inL ? L : R
    for i = 1 : nCellFaces(grid, c)
      first(cellFace(grid, c, i)) == f &&
        return ((domainCellId(grid, c), -Int64(i)), inL ? Int8(1) : Int8(-1), c, 0)
    end
    error("restart: face ", f, " is not in the list of its own cell ", c, ".")
  end
  return nothing
end

# A face's value as stored, running from its key's first cell, or as read back.
@inline _restartOriented(v, s::Int8) = s < 0 ? -v : v

# This rank's faces in key order, with their keys and signs. A writer takes the
# faces whose key's first cell it owns, so the pieces name each face once; a
# reader takes every face beside a cell it owns.
function restartFaceOrder(grid::Grid; write::Bool)
  faces = Int64[]
  keys  = NTuple{2,Int64}[]
  signs = Int8[]
  for f = 1 : nComputedFaces(grid)
    k = _restartFaceKey(grid, f)
    k === nothing && continue
    key, s, c, other = k
    mine = write ? isOwned(grid, c) : isOwned(grid, c) || (other != 0 && isOwned(grid, other))
    mine || continue
    push!(faces, f)
    push!(keys, key)
    push!(signs, s)
  end
  perm = sortperm(keys)
  for j = 2 : length(perm)
    keys[perm[j]] > keys[perm[j-1]] || error(
      "restart: faces ", faces[perm[j-1]], " and ", faces[perm[j]], " share the key ",
      keys[perm[j]], ", so this grid's face state cannot be written.")
  end
  return (faces = faces[perm], keys = keys[perm], signs = signs[perm])
end

# What a restart writes of a scheme's state: nothing for a cache that keeps
# none, and otherwise its state with the arrays on the host.
function restartSchemeState(cache, grid::Grid)
  keepsState(cache) || return nothing
  state = schemeState(cache, grid)
  nf    = nComputedFaces(grid)
  for (n, a) in pairs(state.faces)
    length(a) == nf || error("restart: the scheme's '", n, "' holds ", length(a),
                             " values and the mesh has ", nf, " computed faces.")
  end
  for (n, a) in pairs(state.cells)
    size(a, 1) == grid.nCells || error("restart: the scheme's '", n, "' has ", size(a, 1),
                                       " rows and the mesh has ", grid.nCells, " cells.")
  end
  return SchemeState(map(Array, state.faces), map(Array, state.cells), state.numbers)
end


# Body verification record.
# Store signed distance and surface tags at fixed points instead of serialising
# the geometry object itself.
#
# Use a fixed LCG because Julia's random stream may change between versions.
# Store the generated points so old files remain verifiable.
@inline _lcgNext(s::UInt64) = 0x5851f42d4c957f2d * s + 0x14057b7ef767814f
@inline _lcgUnit(s::UInt64) = Float64(s >> 11) * (1.0 / 9007199254740992.0)

function restartProbePoints(x0::AbstractVector, x1::AbstractVector, n::Integer,
                            ::Val{D}) where {D}
  pts = Vector{SmallVec{D,Float64}}(undef, n)
  u   = zeros(Float64, D)
  s   = UInt64(0x9e3779b97f4a7c15)
  for i = 1 : n
    for d = 1 : D
      s = _lcgNext(s)
      u[d] = _lcgUnit(s)
    end
    pts[i] = SmallVec(d -> x0[d] + u[d] * (x1[d] - x0[d]), Val(D))
  end
  return pts
end

# Read stored probe points rather than regenerating them.
function restartProbes(f::RestartFile)
  D = Int(restartSection(f, "probe.x").ncomp)
  X = readRecords(f, "probe.x")
  return (points   = [SmallVec(d -> X[d, i], Val(D)) for i = 1 : size(X, 2)],
          distance = readSection(f, "probe.phi"),
          tag      = readSection(f, "probe.tag"))
end


# Writing.
# Each rank writes global keys, so its file is a valid piece of the whole
# restart. UnstructGrid uses a collective domainBox only when a body is present.

# The scalars and the probe points. Nothing in here is a property of the rank
# that wrote it, so a shared file and a serial one carry the same bytes.
function _restartInfoBlock(grid::Grid, nv::Integer, ::Type{T}, nCells::Integer,
                           time, step, equation, geometry,
                           nProbes::Integer; state = nothing,
                           nFaces::Integer = 0, extraInfo = ()) where {T}
  D  = _dimOf(grid)
  kv = Pair{String,String}[]
  push!(kv, "format"    => "Oblique restart " * string(Int(RESTART_VERSION)))
  push!(kv, "dim"       => _infoNum(D))
  # Preserve the run's float type; restart output must not be lossy.
  push!(kv, "float"     => string(T))
  push!(kv, "variables" => _infoNum(nv))
  push!(kv, "cells"     => _infoNum(nCells))
  push!(kv, "step"      => _infoNum(step))
  push!(kv, "time"      => _infoNum(time))
  push!(kv, "grid"      => _gridKind(grid))
  _gridInfo!(kv, grid)
  equation === nothing || push!(kv, "signature" => equationSignature(equation))
  geometry === nothing || push!(kv, "geometry" => string(typeof(geometry)))

  probes = nothing
  if geometry !== nothing
    x0, x1 = domainBox(grid)
    probes = restartProbePoints(x0, x1, nProbes, Val(D))
    push!(kv, "probes"    => _infoNum(length(probes)))
    push!(kv, "probe.box" => _infoVec(x0) * " " * _infoVec(x1))
  end
  # The scheme's state by kind and name, its numbers, and how many faces
  # carry its face arrays.
  if state !== nothing
    push!(kv, "state.faces"   => join(keys(state.faces), " "))
    push!(kv, "state.cells"   => join(keys(state.cells), " "))
    push!(kv, "state.numbers" => join(keys(state.numbers), " "))
    for (n, v) in pairs(state.numbers)
      push!(kv, "number." * string(n) => _infoNum(v))
    end
    isempty(state.faces) || push!(kv, "faces" => _infoNum(nFaces))
  end
  for (k, v) in extraInfo
    push!(kv, String(k) => String(v))
  end
  return kv, probes
end

function writeRestartFile(path::AbstractString, grid::Grid, U::AbstractMatrix,
                          time, step;
                          equation = nothing, geometry = nothing,
                          geometryTime = 0.0, nProbes = RESTART_PROBES, state = nothing,
                          extraInfo = ())
  D     = _dimOf(grid)
  cells = restartOrder(grid)
  nv    = size(U, 2)
  T     = eltype(U)
  size(U, 1) >= grid.nCells || error(
    "restart: the state has ", size(U, 1), " rows and the grid has ", grid.nCells,
    " cells.")
  faces = state === nothing || isempty(state.faces) ? nothing :
          restartFaceOrder(grid; write = true)

  kv, probes = _restartInfoBlock(grid, nv, T, length(cells), time, step,
                                 equation, geometry, nProbes; state = state,
                                 nFaces = faces === nothing ? 0 : length(faces.faces),
                                 extraInfo = extraInfo)

  w = createRestartFile(path)
  try
    # Write descriptive metadata first.
    writeSection!(w, "info", Vector{UInt8}(codeunits(_infoText(kv))))
    writeSection!(w, "key",   Int64, cells, 1,  (c, _) -> domainCellId(grid, c))
    writeSection!(w, "state", T,     cells, nv, (c, k) -> U[c, k])
    if faces !== nothing
      idx = eachindex(faces.faces)
      writeSection!(w, "face.key", Int64, idx, 2, (i, k) -> faces.keys[i][k])
      for (name, a) in pairs(state.faces)
        writeSection!(w, "face." * string(name), eltype(a), idx, 1,
                      (i, _) -> _restartOriented(a[faces.faces[i]], faces.signs[i]))
      end
    end
    if state !== nothing
      for (name, a) in pairs(state.cells)
        writeSection!(w, "cell." * string(name), eltype(a), cells, size(a, 2),
                      (c, k) -> a[c, k])
      end
    end
    if probes !== nothing
      answers = [probe(geometry, p, geometryTime) for p in probes]
      writeSection!(w, "probe.x",   Float64, probes,  D, (p, k) -> p[k])
      writeSection!(w, "probe.phi", Float64, answers, 1, (p, _) -> p.distance)
      writeSection!(w, "probe.tag", Int64,   answers, 1, (p, _) -> Int64(p.tag))
    end
    for (name, X) in restartAxes(grid)
      writeSection!(w, name, X)
    end
  catch
    close(w.fid)
    rethrow()
  end
  closeRestartFile!(w)
  return path
end

# Include the step in every name and the rank only for decomposed runs. A file
# of another kind in the same container, such as a running average's, takes
# its own prefix.
restartFileName(dirName::AbstractString, step::Integer; rank = nothing,
                prefix::AbstractString = "restart") =
  rank === nothing ? string(dirName, "/", prefix, step, ".", RESTART_EXT) :
                     string(dirName, "/", prefix, step, "_", rank, ".", RESTART_EXT)

# Which of a file's records this rank wants, as (record, cell) in file order,
# marking each cell found in 'got'. The file's keys and the wanted ones,
# 'want[i]' the identity of 'cells[i]', both ascend, so it is a merge and not a
# search -- the same walk whether the file is one rank's piece or the whole
# domain's.
function restartRecords(keys, want, cells, got)
  mine = Tuple{Int64,Int64}[]
  i = 1
  for j in eachindex(keys)
    while i <= length(want) && want[i] < keys[j]
      i += 1
    end
    i <= length(want) || break
    if want[i] == keys[j]
      push!(mine, (Int64(j), cells[i]))
      got[i] = true
      i += 1
    end
  end
  return mine
end

# The shared file.
# One '.obq' written by every rank, holding the bytes a one-rank run would
# have written: cells in ascending domainCellId, so the file does not depend on
# the rank count that produced it.
#
# That order is not the partition's, so a rank's cells land in several
# stretches of the file rather than one. Each stretch is one write at a
# computed offset and no state is communicated.

# Where every cell goes. Collective.
#
# Every rank gathers the keys and derives the SAME layout rather than one rank
# deciding and telling the others: a key is 8 bytes a cell, and a layout each
# rank computes for itself has no handshake to disagree about. A duplicate
# identity is found here, on every rank at once.
# A cell's key is its identity, a face's the pair that names it (above), and
# both order the same way.
function restartGlobalOrder(grid::Grid, keys::AbstractVector{K}) where {K}
  w      = _keyWidth(K)
  counts = allGather(grid, Int64(length(keys)))
  total  = sum(counts)
  total > 0 || error("restart: the mesh holds no cells to write.")

  # allGather carries a fixed length, so a short rank pads with a key no cell or
  # face can have.
  width  = maximum(counts)
  padded = fill(typemax(Int64), w * width)
  for i in eachindex(keys), j = 1 : w
    padded[w*(i - 1) + j] = _keyPart(keys[i], j)
  end
  gathered = allGather(grid, padded)

  # A cell's position is its own rank's count below it plus every other rank's.
  # Both lists are sorted, so each of those counts is one merge walk rather than
  # a search or a sort of the whole key set.
  me    = myRank(grid) + 1
  index = Vector{Int64}(undef, length(keys))
  for i in eachindex(index)
    index[i] = i
  end
  for r in eachindex(counts)
    r == me && continue
    # Through a function barrier: a gathered value arrives untyped from
    # LoopbackComm, and reading a million of them dynamically is most of the
    # layout's cost.
    _restartCountBelow!(index, keys, gathered[r], Int(counts[r]), me - 1, r - 1, Val(w))
  end
  return (total = total, index = index)
end

_keyWidth(::Type{Int64})           = 1
_keyWidth(::Type{NTuple{2,Int64}}) = 2
@inline _keyPart(k::Int64, j)           = k
@inline _keyPart(k::NTuple{2,Int64}, j) = k[j]
@inline _gatheredKey(v, j, ::Val{1}) = Int64(v[j])
@inline _gatheredKey(v, j, ::Val{2}) = (Int64(v[2j - 1]), Int64(v[2j]))

# One merge walk. Raises on a key two ranks both claim, which both of them see.
function _restartCountBelow!(index::Vector{Int64}, keys::AbstractVector,
                             other::AbstractVector, m::Int, me::Int, them::Int,
                             w::Val)
  j = 1
  for i in eachindex(keys)
    k = keys[i]
    while j <= m && _gatheredKey(other, j, w) < k
      j += 1
    end
    j <= m && _gatheredKey(other, j, w) == k && error(
      "restart: the key ", k, " is claimed by rank ", me, " and by rank ", them,
      ". A cell or a face belongs to one rank, so there is no shared layout to write.")
    index[i] += j - 1
  end
  return
end

# Maximal stretches of consecutive global positions, one write each.
function _restartRuns(index::AbstractVector{Int64})
  runs = Tuple{Int64,Int64,Int64}[]          # first and last local, first global
  i = 1
  while i <= length(index)
    j = i
    while j < length(index) && index[j+1] == index[j] + 1
      j += 1
    end
    push!(runs, (Int64(i), Int64(j), index[i]))
    i = j + 1
  end
  return runs
end

# Checksum a range of a file that has already been written, in blocks so that a
# section of any size costs one buffer. Reading the payload back is also the
# only statement that every rank's write reached the file.
function _crcOfRange(fid::IOStream, offset::Integer, nbytes::Integer)
  nbytes > 0 || return UInt32(0)
  seek(fid, offset)
  buf  = Vector{UInt8}(undef, Int(min(nbytes, 1 << 20)))
  crc  = UInt32(0)
  left = Int64(nbytes)
  while left > 0
    m = Int(min(length(buf), left))
    readbytes!(fid, buf, m) == m ||
      error("restart file: ", nbytes, " bytes were declared at ", offset,
            " and the file ends before them.")
    crc = _crc32(crc, buf, m)
    left -= m
  end
  return crc
end

# Run one phase and let every rank learn whether any rank failed in it. The
# reduction is the phase's barrier, so a rank that raised does not leave the
# others waiting in one.
function _restartPhase(f, grid::Grid, what::AbstractString)
  err = nothing
  try
    f()
  catch e
    err = e
  end
  if globalSum(grid, err === nothing ? 0 : 1) != 0
    err === nothing && error("restart: another rank failed while ", what, ".")
    throw(err)
  end
  return
end

# COLLECTIVE. Every rank must call it, with the same path.
function writeRestartFileShared(path::AbstractString, grid::Grid, U::AbstractMatrix,
                                time, step;
                                equation = nothing, geometry = nothing,
                                geometryTime = 0.0, nProbes = RESTART_PROBES,
                                state = nothing)
  D     = _dimOf(grid)
  cells = restartOrder(grid)
  nv    = size(U, 2)
  T     = eltype(U)
  size(U, 1) >= grid.nCells || error(
    "restart: the state has ", size(U, 1), " rows and the grid has ", grid.nCells,
    " cells.")

  keys  = Int64[domainCellId(grid, c) for c in cells]
  order = restartGlobalOrder(grid, keys)
  runs  = _restartRuns(order.index)

  # A scheme's face state is laid out the same way, by its own keys.
  faces = state === nothing || isempty(state.faces) ? nothing :
          restartFaceOrder(grid; write = true)
  faceOrder = faces === nothing ? nothing : restartGlobalOrder(grid, faces.keys)
  faceRuns  = faces === nothing ? nothing : _restartRuns(faceOrder.index)

  kv, probes = _restartInfoBlock(grid, nv, T, order.total, time, step,
                                 equation, geometry, nProbes; state = state,
                                 nFaces = faces === nothing ? 0 : faceOrder.total)
  info    = Vector{UInt8}(codeunits(_infoText(kv)))
  answers = probes === nothing ? nothing :
            [probe(geometry, p, geometryTime) for p in probes]

  # The section table, derived identically on every rank because every count in
  # it is global or is a property of the equation.
  plan = Tuple{String,UInt8,Int64,Int64}[]        # name, kind, components, records
  push!(plan, ("info",  _restartKind(UInt8), Int64(1),  Int64(length(info))))
  push!(plan, ("key",   _restartKind(Int64), Int64(1),  order.total))
  push!(plan, ("state", _restartKind(T),     Int64(nv), order.total))
  if faces !== nothing
    push!(plan, ("face.key", _restartKind(Int64), Int64(2), faceOrder.total))
    for (name, a) in pairs(state.faces)
      push!(plan, ("face." * string(name), _restartKind(eltype(a)), Int64(1),
                   faceOrder.total))
    end
  end
  if state !== nothing
    for (name, a) in pairs(state.cells)
      push!(plan, ("cell." * string(name), _restartKind(eltype(a)), Int64(size(a, 2)),
                   order.total))
    end
  end
  if probes !== nothing
    push!(plan, ("probe.x",   _restartKind(Float64), Int64(D), Int64(length(probes))))
    push!(plan, ("probe.phi", _restartKind(Float64), Int64(1), Int64(length(answers))))
    push!(plan, ("probe.tag", _restartKind(Int64),   Int64(1), Int64(length(answers))))
  end
  axes = restartAxes(grid)
  for (name, X) in axes
    push!(plan, (name, _restartKind(Float64), Int64(1), Int64(length(X))))
  end

  offsets = Vector{Int64}(undef, length(plan))
  nbytes  = Vector{Int64}(undef, length(plan))
  at = Int64(RESTART_PREAMBLE)
  for (i, (_, kind, nc, n)) in enumerate(plan)
    offsets[i] = at
    nbytes[i]  = n * nc * sizeof(_restartType(kind))
    at += nbytes[i]
  end
  payloadEnd = at
  section(name) = findfirst(p -> p[1] == name, plan)

  # Rank 0 lays the file out and writes everything that is not per cell. It
  # cannot run beside the cell writes, which is what the phases separate.
  _restartPhase(grid, "laying out the shared file") do
    myRank(grid) == 0 || return
    d = dirname(path)
    isempty(d) || mkpath(d)
    open(path, "w") do fid
      write(fid, RESTART_MAGIC)
      write(fid, htol(RESTART_VERSION))
      write(fid, htol(RESTART_ORDER_MARK))
      write(fid, htol(Int64(0)), htol(Int64(0)), htol(Int64(0)))
      seek(fid, offsets[1])
      _writeRecords(fid, UInt8, info, 1, length(info), 1, (x, _) -> x)
      if probes !== nothing
        seek(fid, offsets[section("probe.x")])
        _writeRecords(fid, Float64, probes, 1, length(probes), D, (p, k) -> p[k])
        seek(fid, offsets[section("probe.phi")])
        _writeRecords(fid, Float64, answers, 1, length(answers), 1, (p, _) -> p.distance)
        seek(fid, offsets[section("probe.tag")])
        _writeRecords(fid, Int64, answers, 1, length(answers), 1, (p, _) -> Int64(p.tag))
      end
      for (name, X) in axes
        seek(fid, offsets[section(name)])
        _writeRecords(fid, Float64, X, 1, length(X), 1, (x, _) -> x)
      end
      truncate(fid, payloadEnd)
    end
  end

  # Disjoint ranges of one file, so no rank reads or overwrites another's bytes
  # and none of them needs a lock.
  _restartPhase(grid, "writing its cells") do
    (isempty(runs) && (faces === nothing || isempty(faceRuns))) && return
    keyRecord   = sizeof(Int64)
    stateRecord = nv * sizeof(T)
    open(path, "r+") do fid
      for (lo, hi, pos) in runs
        seek(fid, offsets[2] + (pos - 1) * keyRecord)
        _writeRecords(fid, Int64, keys, lo, hi, 1, (k, _) -> k)
        seek(fid, offsets[3] + (pos - 1) * stateRecord)
        _writeRecords(fid, T, cells, lo, hi, nv, (c, k) -> U[c, k])
        state === nothing && continue
        for (name, a) in pairs(state.cells)
          seek(fid, offsets[section("cell." * string(name))] +
                    (pos - 1) * size(a, 2) * sizeof(eltype(a)))
          _writeRecords(fid, eltype(a), cells, lo, hi, size(a, 2), (c, k) -> a[c, k])
        end
      end
      faces === nothing && return
      for (lo, hi, pos) in faceRuns
        seek(fid, offsets[section("face.key")] + (pos - 1) * 2 * sizeof(Int64))
        _writeRecords(fid, Int64, faces.keys, lo, hi, 2, (k, j) -> k[j])
        for (name, a) in pairs(state.faces)
          seek(fid, offsets[section("face." * string(name))] + (pos - 1) * sizeof(eltype(a)))
          _writeRecords(fid, eltype(a), eachindex(faces.faces), lo, hi, 1,
                        (i, _) -> _restartOriented(a[faces.faces[i]], faces.signs[i]))
        end
      end
    end
  end

  # Every rank has CLOSED its handle by now, so the bytes are there to be read.
  _restartPhase(grid, "checksumming the shared file") do
    myRank(grid) == 0 || return
    open(path, "r+") do fid
      sections = [RestartSection(nm, kind, nc, n, offsets[i], nbytes[i],
                                 _crcOfRange(fid, offsets[i], nbytes[i]))
                  for (i, (nm, kind, nc, n)) in enumerate(plan)]
      seek(fid, payloadEnd)
      _writeDirectory!(fid, sections)
    end
  end
  return path
end


# Check a restart against the rebuilt problem.
# Report mesh, equation and body mismatches separately.

# Compare mesh identity through the stored key set.
function checkRestartGrid(f::RestartFile, grid::Grid)
  D = _dimOf(grid)
  restartDim(f) == D || error(
    "restart file \"", f.path, "\" is ", restartDim(f), "D and the grid is ", D, "D.")
  restartGridKind(f) == _gridKind(grid) || error(
    "restart file \"", f.path, "\" was written from a ", restartGridKind(f),
    " and the grid is a ", _gridKind(grid), ".")
  checkRestartAxes(f, grid)
  cells = restartOrder(grid)
  keys  = restartKeys(f)
  length(keys) == length(cells) || error(
    "restart file \"", f.path, "\" holds ", length(keys), " cells and the grid has ",
    length(cells), " owned ones.")
  for i in eachindex(cells)
    k = domainCellId(grid, cells[i])
    keys[i] == k || error(
      "restart file \"", f.path, "\" does not describe this mesh: cell ", i,
      " of the file has identity ", keys[i], " and the grid's is ", k,
      ". The mesh has been rebuilt differently, or the file is from another run.")
  end
  return
end

# Compare the equation's signature: its layout, float type and every strategy
# that selects behaviour, and not the execution backend.
function checkRestartEquation(f::RestartFile, run)
  want = restartInfo(f, "signature", nothing)
  want === nothing && error(
    "restart file \"", f.path, "\" was written before equations had signatures. It ",
    "names its equation by Julia type,
    ", restartInfo(f, "equation"),
    "
and this version's equations are other types, so the file cannot be checked ",
    "against this run. Continue it with the version that wrote it.")
  got = equationSignature(run)
  want == got || error(
    "restart file \"", f.path, "\" was written with\n    ", want,
    "\nand this run has\n    ", got,
    "\nA strategy that selects the equation's behaviour differs, so the ",
    "continuation would not be the run that was interrupted.")
  return
end

# Compare the body probe record exactly by default.
function checkRestartGeometry(f::RestartFile, geom; t = 0.0, atol = 0.0)
  p     = restartProbes(f)
  worst = 0.0
  where = 0
  ntag  = 0
  for i in eachindex(p.points)
    q = probe(geom, p.points[i], t)
    d = abs(q.distance - p.distance[i])
    if d > worst
      worst, where = d, i
    end
    Int64(q.tag) == p.tag[i] || (ntag += 1)
  end
  (worst <= atol && ntag == 0) && return
  what = ntag > 0 ?
    string(ntag, " of ", length(p.points),
           " probe points report a different surface tag") :
    string("the signed distance differs by up to ", worst, ", at ",
           string(p.points[where]))
  error("restart file \"", f.path, "\" was written against a different body: ",
        what, ". The geometry the driver rebuilt is not the one the solution was ",
        "computed against.")
end



# The solver layer.
# writeRestart turns a run into a file, readRestart! turns files back into a
# run's state, and restartGrid rebuilds the mesh the file determines.

# The body the grid was embedded with, or nothing.
restartBody(::Grid)           = nothing
restartBody(grid::OctreeGrid) = grid.recipe

# Write this rank's owned cells. A decomposed run writes one piece per rank,
# each carrying global keys, so any rank count can read the set back.
#
# 'shared = true' writes one file instead, holding the bytes a serial run would
# have written; it is then a COLLECTIVE.
function writeRestart(data, grid::Grid, run, dirName::AbstractString, time, step;
                      shared::Bool = false)
  size(data.U, 2) == nVars(run.physics) || error(
    "restart: the state has ", size(data.U, 2), " variables and the physics has ",
    nVars(run.physics), ".")
  body  = restartBody(grid)
  geom  = body === nothing ? nothing : body.geom
  gt    = body === nothing ? 0.0     : body.t
  state = restartSchemeState(data.cache, grid)
  if shared
    path = restartFileName(dirName, step)
    writeRestartFileShared(path, grid, data.U, time, step;
                           equation = run, geometry = geom, geometryTime = gt,
                           state = state)
  else
    path = restartFileName(dirName, step;
                           rank = nRanks(grid) > 1 ? myRank(grid) : nothing)
    writeRestartFile(path, grid, data.U, time, step;
                     equation = run, geometry = geom, geometryTime = gt, state = state)
  end
  return path
end

# Periodic restart output, which a 'Restart' callback writes. The step count
# belongs to the time loop, so the loop is what writes the file and records the
# step in it; 'interval' counts steps and a file is written whenever a run ends.
# 'shared' asks a decomposed run for one file rather than one per rank.
struct RestartOutput
  dirName  :: String
  interval :: Int64
  shared   :: Bool
end

RestartOutput(dirName::AbstractString; interval::Integer = 0, shared::Bool = false) =
  RestartOutput(String(dirName), Int64(interval), shared)

@inline restartDue(r::RestartOutput, step::Integer) =
  r.interval > 0 && step % r.interval == 0

"""
    latestRestartStep(dir)

The highest step for which `dir` holds a restart file, serial or decomposed.
"""
function latestRestartStep(dirName::AbstractString)
  isdir(dirName) || error("restart: \"", dirName, "\" is not a directory.")
  suffix = "." * RESTART_EXT
  best   = nothing
  for name in readdir(dirName)
    (startswith(name, "restart") && endswith(name, suffix)) || continue
    tag = first(split(chop(name; head = length("restart"), tail = length(suffix)), '_'))
    s   = tryparse(Int64, tag)
    s === nothing && continue
    best = best === nothing ? s : max(best, s)
  end
  best === nothing &&
    error("restart: \"", dirName, "\" holds no restart file.")
  return best
end

# Every piece of one output. A serial run writes restart<step>.obq and a
# decomposed one restart<step>_<rank>.obq; either is read the same way.
function restartPieces(dirName::AbstractString, step::Integer; prefix::AbstractString = "restart")
  whole = restartFileName(dirName, step; prefix = prefix)
  isfile(whole) && return String[whole]
  isdir(dirName) ||
    error("restart: \"", dirName, "\" is not a directory.")
  prefix = string(prefix, step, "_")
  suffix = "." * RESTART_EXT
  found  = Tuple{Int64,String}[]
  for name in readdir(dirName)
    (startswith(name, prefix) && endswith(name, suffix)) || continue
    r = tryparse(Int64, chop(name; head = length(prefix), tail = length(suffix)))
    r === nothing || push!(found, (r, joinpath(dirName, name)))
  end
  isempty(found) && error(
    "restart: no file for step ", step, " in \"", dirName, "\". Expected ",
    basename(whole), " or ", prefix, "<rank>", suffix, ".")
  sort!(found)
  return String[p for (_, p) in found]
end

# Refuse a piece that does not describe this run. The mesh itself is checked
# through the keys, in readRestart!, because a piece names only its own rank's
# cells.
function _checkRestartPiece(f::RestartFile, grid::Grid, run, nv::Integer, T::Type,
                            checkEquation::Bool)
  D = _dimOf(grid)
  restartDim(f) == D || error(
    "restart file \"", f.path, "\" is ", restartDim(f), "D and the grid is ", D, "D.")
  restartGridKind(f) == _gridKind(grid) || error(
    "restart file \"", f.path, "\" was written from a ", restartGridKind(f),
    " and the grid is a ", _gridKind(grid), ".")
  restartVariables(f) == nv || error(
    "restart file \"", f.path, "\" holds ", restartVariables(f),
    " variables per cell and this run has ", nv, ".")
  restartInfo(f, "float") == string(T) || error(
    "restart file \"", f.path, "\" was written in ", restartInfo(f, "float"),
    " and this run carries ", T, ". A continuation may not change precision.")
  checkEquation && checkRestartEquation(f, run)
  checkRestartSection(f, grid)
  checkRestartAxes(f, grid)

  body    = restartBody(grid)
  written = hasSection(f, "probe.x")
  if body === nothing
    written && error(
      "restart file \"", f.path, "\" was written from a mesh with an embedded ",
      "body and this grid has none. Embed the body before reading the file.")
  else
    written || error(
      "restart file \"", f.path, "\" was written from a mesh with no embedded ",
      "body and this grid has one.")
    checkRestartGeometry(f, body.geom; t = body.t)
  end
  return
end

# The names of a piece's scheme state by kind, refusing a file that holds the
# solution alone when the run keeps state.
function _restartStateLayout(f::RestartFile)
  haskey(f.info, "state.faces") || error(
    "restart file \"", f.path, "\" holds the solution alone, and this run's scheme ",
    "keeps state between steps, which the solution does not determine. Continue it ",
    "from a file the same scheme wrote.")
  names(key) = Symbol[Symbol(n) for n in split(restartInfo(f, key))]
  return (faces = names("state.faces"), cells = names("state.cells"),
          numbers = names("state.numbers"))
end

# Read one piece's scheme state: its face arrays on the faces it names among
# 'faces' (marking them in 'got'), its cell arrays on this rank's cells in
# 'mine', and its numbers.
function _readSchemeState!(faceVals, cellVals, numbers, got, f::RestartFile, faces, mine,
                           layout)
  if !isempty(layout.faces)
    keys = restartFaceKeys(f)
    for j = 2 : length(keys)
      keys[j] > keys[j-1] || error(
        "restart file \"", f.path, "\": the face keys are not ascending at record ", j, ".")
    end
    named = Tuple{Int64,Int64}[]
    i = 1
    for j in eachindex(keys)
      while i <= length(faces.keys) && faces.keys[i] < keys[j]
        i += 1
      end
      i <= length(faces.keys) || break
      if faces.keys[i] == keys[j]
        push!(named, (Int64(j), faces.faces[i]))
        got[i] = true
        i += 1
      end
    end
    for n in layout.faces
      scatterSection!(reshape(faceVals[n], :, 1), f, "face." * string(n), named)
    end
  end
  for n in layout.cells
    scatterSection!(cellVals[n], f, "cell." * string(n), mine)
  end
  for n in layout.numbers
    v = restartFloat(f, "number." * string(n))
    haskey(numbers, n) && numbers[n] !== v && error(
      "restart: the pieces disagree on the scheme's ", n, ". They are from different outputs.")
    numbers[n] = v
  end
  return
end

# readRestart!(data, grid, run, paths | path | dirName, step; checkEquation): the
# integrator's 'readRestart!' on the parts of a run, filling 'data.U' and
# returning '(time, step)'. Cells are matched by 'domainCellId', so the pieces
# of an N-rank run restart on any number of ranks: every rank takes the cells
# it owns from whichever piece holds them. A scheme's kept state is restored
# by face in the same way, and a run whose scheme keeps state refuses a file
# that holds the solution alone.
function readRestart!(data, grid::Grid, run, paths::AbstractVector{<:AbstractString};
                      checkEquation::Bool = true)
  isempty(paths) && error("restart: no file to read.")
  checkEquation || myRank(grid) != 0 || openRestartFile(paths[1]) do f
    println("restart: the equation is not checked (checkEquation = false).\n",
            "  the file's: ", restartInfo(f, "signature", restartInfo(f, "equation", "")),
            "\n  this run's:  ", equationSignature(run))
  end
  U     = data.U
  nv    = size(U, 2)
  cells = restartOrder(grid)
  want  = [domainCellId(grid, c) for c in cells]
  got   = falses(length(cells))
  nRec  = 0
  time  = 0.0
  step  = 0

  # The scheme's state, if it keeps one: on every face beside an owned cell, and
  # on the owned cells.
  T        = eltype(U)
  kept     = keepsState(data.cache)
  faces    = kept ? restartFaceOrder(grid; write = false) : nothing
  gotF     = kept ? falses(length(faces.faces)) : nothing
  layout   = nothing
  faceVals = Dict{Symbol,Vector{T}}()
  cellVals = Dict{Symbol,Matrix{T}}()
  numbers  = Dict{Symbol,Float64}()

  for (ip, path) in enumerate(paths)
    openRestartFile(path) do f
      _checkRestartPiece(f, grid, run, nv, eltype(U), checkEquation)
      t, s = restartTime(f), restartStep(f)
      if ip == 1
        time, step = t, s
      else
        (t === time && s == step) || error(
          "restart: \"", path, "\" holds step ", s, " at t = ", t, " and \"",
          paths[1], "\" holds step ", step, " at t = ", time,
          ". The pieces are from different outputs.")
      end

      keys = restartKeys(f)
      # The key array is stored beside the state, so the order it claims is
      # checked rather than trusted.
      for j = 2 : length(keys)
        keys[j] > keys[j-1] || error(
          "restart file \"", path, "\": the key array is not ascending at record ",
          j, ", so the file does not name its cells in the order it holds them.")
      end

      nRec += length(keys)
      mine  = restartRecords(keys, want, cells, got)
      scatterSection!(U, f, "state", mine)

      kept || return
      l = _restartStateLayout(f)
      if layout === nothing
        layout = l
        for n in l.faces
          faceVals[n] = zeros(T, nComputedFaces(grid))
        end
        for n in l.cells
          cellVals[n] = zeros(T, grid.nCells, restartSection(f, "cell." * string(n)).ncomp)
        end
      end
      layout == l || error(
        "restart: \"", path, "\" and \"", paths[1], "\" hold different scheme states. ",
        "The pieces are from different outputs.")
      _readSchemeState!(faceVals, cellVals, numbers, gotF, f, faces, mine, layout)
    end
  end

  # Reduce first: a rank that raised before the reduction would leave the other
  # ranks waiting inside it.
  nGot  = count(got)
  total = globalSum(grid, nGot)
  if nGot != length(cells)
    i = findfirst(!, got)
    error("restart: no piece names ", length(cells) - nGot, " of this rank's ",
          length(cells), " owned cells; the first has identity ", want[i],
          ". The mesh has been rebuilt differently, or a piece is missing.")
  end
  total == nRec || error(
    "restart: ", length(paths), " piece(s) hold ", nRec, " cells and the mesh has ",
    total, ". The file and the mesh are not the same domain.")

  if kept
    missingF = isempty(layout.faces) ? 0 : globalSum(grid, count(!, gotF))
    missingF == 0 || error(
      "restart: the pieces name the scheme's state on all but ", missingF, " of the ",
      "faces beside the ranks' owned cells. A piece is missing.")
    for n in layout.faces, (i, fc) in enumerate(faces.faces)
      faceVals[n][fc] = _restartOriented(faceVals[n][fc], faces.signs[i])
    end
    named(names, vals) = NamedTuple{Tuple(names)}(Tuple(vals[n] for n in names))
    restoreSchemeState!(data.cache, grid, run.exec,
                        SchemeState(named(layout.faces, faceVals), named(layout.cells, cellVals),
                                    named(layout.numbers, numbers)))
  end

  updateState!(grid, U, data.V, time, physicsAt(run.physics, data.cache), data.ws, run.exec)
  return (time = time, step = step)
end

readRestart!(data, grid::Grid, run, path::AbstractString; checkEquation::Bool = true) =
  readRestart!(data, grid, run, String[path]; checkEquation = checkEquation)

readRestart!(data, grid::Grid, run, dirName::AbstractString, step::Integer;
             checkEquation::Bool = true) =
  readRestart!(data, grid, run, restartPieces(dirName, step); checkEquation = checkEquation)


# Rebuilding the mesh.
# A file stores a mesh only where the solution determines it. An octree's leaf
# set follows the solution's history and cannot be re-derived, so its key array
# is the mesh; a CartesianGrid or an UnstructGrid comes from the driver's own
# script, and there the file's job is checkRestartGrid. A periodic tree comes
# back as its one-rank piece, its halo 'haloDepth' deep across its sides.
function restartGrid(paths::AbstractVector{<:AbstractString}; haloDepth::Integer = 2)
  isempty(paths) && error("restart: no file to rebuild a mesh from.")
  kind, D = openRestartFile(f -> (restartGridKind(f), restartDim(f)), paths[1])
  kind == "OctreeGrid" || error(
    "restart: a ", kind, " is not stored in a restart file, because its mesh is ",
    "not determined by the solution. Rebuild the grid as the run that wrote the ",
    "file built it, and call checkRestartGrid to confirm it is the same mesh.")
  1 <= D <= 3 || error("restart file \"", paths[1], "\" claims ", D, " dimensions.")
  return _restartOctree(Val(Int(D)), paths, Int(haloDepth))
end

restartGrid(path::AbstractString; haloDepth::Integer = 2) = restartGrid(String[path]; haloDepth = haloDepth)

"""
    restartGrid(dir, step; haloDepth = 2)
    restartGrid(path; haloDepth = 2)

The `OctreeGrid` a restart was written from, rebuilt from its leaves, which the
solution's history fixed: a periodic tree as its one-rank piece, `haloDepth`
deep. Attach its conditions and embed its body again before `init`. Any other
grid comes from the driver's own script, and the restart checks it.
"""
restartGrid(dirName::AbstractString, step::Integer; haloDepth::Integer = 2) =
  restartGrid(restartPieces(dirName, step); haloDepth = haloDepth)

function _restartOctree(::Val{D}, paths::AbstractVector{<:AbstractString}, haloDepth::Int) where {D}
  box0, box1, cap, wraps = openRestartFile(paths[1]) do f
    (restartInfo(f, "grid.x0"), restartInfo(f, "grid.x1"),
     restartInfo(f, "grid.maxLevel"), restartInfo(f, "grid.periodic", nothing))
  end
  periodic = wraps === nothing ? ntuple(d -> false, Val(D)) :
                                 Tuple(parse.(Int, split(wraps)) .!= 0)
  v0, v1   = parse.(Float64, split(box0)), parse.(Float64, split(box1))
  maxLevel = parse(Int, cap)
  x0 = SmallVec(d -> v0[d], Val(D))
  x1 = SmallVec(d -> v1[d], Val(D))

  keys = Int64[]
  for path in paths
    openRestartFile(path) do f
      (restartGridKind(f) == "OctreeGrid" && restartDim(f) == D &&
       restartInfo(f, "grid.x0") == box0 && restartInfo(f, "grid.x1") == box1 &&
       restartInfo(f, "grid.maxLevel") == cap) || error(
        "restart: \"", path, "\" describes a different mesh than \"", paths[1],
        "\", so the two are not pieces of one octree.")
      append!(keys, restartKeys(f))
    end
  end

  n = length(keys)
  n > 0 || error("restart: the file names no cells, so there is no mesh in it.")
  leaves = Vector{Tuple{Int64,NTuple{D,Int64}}}(undef, n)
  order  = Vector{Int64}(undef, n)
  for i = 1 : n
    ijk, level = octreeUnkey(keys[i], Val(D))
    level <= maxLevel || error(
      "restart: a cell is at level ", level, " and the file's level cap is ",
      maxLevel, ".")
    leaves[i] = (Int64(level), ijk)
    order[i]  = octreeSortKey(mortonEncode(SmallVec(ijk), level), level, maxLevel,
                              Val(D))
  end

  # The keys ascend in identity, which packs a coarse cell below its own
  # children; the builder wants Morton order. Sort a materialised key rather
  # than recomputing one per comparison.
  perm = sortperm(order)
  for j = 2 : n
    order[perm[j]] > order[perm[j-1]] || error(
      "restart: two of the file's cells cover the same region, so its leaves ",
      "are not a tiling of the mesh.")
  end
  tree = buildOctree(Val(D), leaves[perm], maxLevel, x0, x1)
  any(periodic) || return tree
  return partitionedOctreeGrid(tree, zeros(Int64, n), 0; haloDepth = haloDepth,
                               periodic = periodic)
end


# Reporting.

function restartReport(f::RestartFile; io = stdout)
  println(io, "restart file: ", f.path, "  (version ", Int(f.version), ")")
  wk = maximum(length, f.infoOrder; init = 12) + 2
  for k in f.infoOrder
    v = f.info[k]
    println(io, "  ", rpad(k, wk), length(v) > 90 ? v[1:87] * "..." : v)
  end
  println(io, "  sections:")
  ws = maximum(s -> length(s.name), f.sections; init = 12) + 1
  for s in f.sections
    @printf(io, "    %s%-8s %3d x %-10d %10d bytes at %-10d crc %08x\n",
            rpad(s.name, ws), string(_restartType(s.kind)), s.ncomp, s.count,
            s.nbytes, s.offset, s.crc)
  end
  return
end

Base.show(io::IO, f::RestartFile) =
  print(io, "RestartFile(\"", f.path, "\", ", length(f.sections), " sections, ",
        restartInfo(f, "cells", "?"), " cells)")
