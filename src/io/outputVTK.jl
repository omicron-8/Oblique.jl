
# VTK output: .vtr for Cartesian grids, .vtu for face-based grids, and parallel
# master files for decomposed runs.

using Zlib_jll


# Piece names include the rank; master names do not and form the viewer's time series.
_pieceBase(time, rank, ext) = string("out", time, "_", rank, ".", ext)

_masterFile(dirName, time, ext) = string(dirName, "/out", time, ".", ext)

_pieceFile(grid, dirName, time, ext) =
  nRanks(grid) > 1 ? string(dirName, "/", _pieceBase(time, myRank(grid), ext)) :
                     _masterFile(dirName, time, ext)

# Appended VTK format.
# Prefix each appended array with its byte length. Use UInt64 to avoid UInt32
# wrapping silently beyond 4 GB.
const VTK_HEADER = UInt64

const VTK_ENCODINGS = (:binary, :compressed, :ascii)

# Fill offsets from actual payload positions after compression.
const VTK_OFFSET_WIDTH = 20                # digits; UInt64 max has 20 of them

# VTK's deflate block size, divisible by every element size written here.
const VTK_BLOCK_BYTES = 32768

# Deflate level six follows VTK's default and gives a good size/time balance.
const VTK_COMPRESS_LEVEL = 6

_vtkTypeName(::Type{Float64}) = "Float64"
_vtkTypeName(::Type{Float32}) = "Float32"
_vtkTypeName(::Type{Int64})   = "Int64"
_vtkTypeName(::Type{UInt64})  = "UInt64"
_vtkTypeName(::Type{UInt8})   = "UInt8"

# Print enough digits for exact round trips in ASCII output.
_asciiPrint(fid, x::Float64) = @printf(fid, " %.17g", x)
_asciiPrint(fid, x::Float32) = @printf(fid, " %.9g",  x)
_asciiPrint(fid, x::Integer) = @printf(fid, " %i",    x)

const VTK_PRECISIONS = (:double, :single)

_floatType(precision::Symbol) =
  precision === :double ? Float64 :
  precision === :single ? Float32 :
  error("unknown VTK precision :$precision; expected one of ", VTK_PRECISIONS)

# Reject coordinate precision that cannot resolve the smallest cell. Check
# collectively so every rank takes the same branch.
_checkPrecision(grid, ::Type{Float64}) = nothing

function _checkPrecision(grid, ::Type{Float32})
  dx = Vector{Float64}(undef, grid.nCells)
  deltaX!(grid, dx)

  h, X = Inf, 0.0
  for c = 1:grid.nCells
    isOwned(grid, c) || continue
    h = min(h, dx[c])
    x = cellCentroid(grid, c)
    for d = 1:length(x)
      X = max(X, abs(x[d]))
    end
  end
  h = globalMin(grid, h)          # Inf and 0.0 are the identities of these two,
  X = globalMax(grid, X)          # so a rank owning nothing contributes nothing
  (isfinite(h) && h > 0) || return

  err = eps(Float32) * X
  err <= 0.01 * h || error(
    "precision = :single cannot resolve this mesh: a Float32 coordinate of ",
    "magnitude ", X, " is spaced ", err, " apart, which is ",
    round(100 * err / h, digits = 1), "% of the finest cell (", h, "). ",
    "Use precision = :double, or move the domain nearer the origin; ",
    "encoding = :compressed shrinks the geometry without losing any of it.")
  return
end

_compressBound(n) = Int(ccall((:compressBound, libz), Culong, (Culong,), Culong(n)))

# Deflate the first n source values and return the byte count.
function _deflate!(dst::Vector{UInt8}, src::Vector{T}, n::Integer) where {T}
  dlen = Ref{Culong}(length(dst))
  rc = GC.@preserve src ccall((:compress2, libz), Cint,
             (Ptr{UInt8}, Ptr{Culong}, Ptr{UInt8}, Culong, Cint),
             dst, dlen, convert(Ptr{UInt8}, pointer(src)),
             Culong(n * sizeof(T)), Cint(VTK_COMPRESS_LEVEL))
  rc == 0 || error("zlib compress2 failed with code $rc")
  return Int(dlen[])
end

# 'items' defines records and 'value(item, k)' returns component k. One
# description serves every encoding and both declaration and payload.
struct VTKArray{T,I,F}
  name  :: String        # empty for the unnamed Points array
  ncomp :: Int
  items :: I
  value :: F
end

VTKArray(::Type{T}, name, ncomp, items, value) where {T} =
  VTKArray{T,typeof(items),typeof(value)}(name, ncomp, items, value)

_nValues(a::VTKArray) = length(a.items) * a.ncomp
_arrayBytes(a::VTKArray{T}) where {T} = _nValues(a) * sizeof(T)

# Record arrays in declaration order and back-patch payload offsets after writing.
mutable struct VTKWriter{S}
  fid       :: S
  encoding  :: Symbol
  arrays    :: Vector{Any}    # heterogeneous, host-side, once per output
  offsetPos :: Vector{Int}    # where each declaration's digits sit in the file
end

function VTKWriter(fid, encoding::Symbol)
  encoding in VTK_ENCODINGS ||
    error("unknown VTK encoding :$encoding; expected one of ", VTK_ENCODINGS)
  return VTKWriter{typeof(fid)}(fid, encoding, Any[], Int[])
end

@inline _isAscii(w::VTKWriter)      = w.encoding === :ascii
@inline _isCompressed(w::VTKWriter) = w.encoding === :compressed

function _xmlOpen(fid, type; compress = false)
  write(fid, "<?xml version=\"1.0\"?>\n")
  write(fid, "<VTKFile type=\"", type, "\" version=\"1.0\" byte_order=\"LittleEndian\"",
             " header_type=\"", _vtkTypeName(VTK_HEADER), "\"")
  compress && write(fid, " compressor=\"vtkZLibDataCompressor\"")
  write(fid, ">\n")
end

_xmlClose(fid) = write(fid, "</VTKFile>\n")

# Declare one array now and write appended values later. T is the output type.
function _dataArray!(w::VTKWriter, ::Type{T}, name, ncomp, items, value) where {T}
  a   = VTKArray(T, name, ncomp, items, value)
  fid = w.fid

  write(fid, "        <DataArray type=\"", _vtkTypeName(T), "\"")
  isempty(name) || write(fid, " Name=\"", name, "\"")
  ncomp > 1 && @printf(fid, " NumberOfComponents=\"%i\"", ncomp)

  if _isAscii(w)
    write(fid, " format=\"ascii\">\n")
    for it in a.items
      for k = 1:ncomp
        _asciiPrint(fid, T(a.value(it, k)))
      end
      write(fid, "\n")
    end
    write(fid, "        </DataArray>\n")
  else
    write(fid, " format=\"appended\" offset=\"")
    push!(w.offsetPos, position(fid))
    write(fid, "0"^VTK_OFFSET_WIDTH)          # filled in by _appendedData
    write(fid, "\"/>\n")
    push!(w.arrays, a)
  end
  return
end

# Use a fixed-size buffer rather than copying the complete solution.
const VTK_WRITE_BLOCK = 1 << 16          # values, not bytes

function _appendRaw(fid, a::VTKArray{T}) where {T}
  write(fid, htol(VTK_HEADER(_arrayBytes(a))))

  buf = Vector{T}(undef, min(_nValues(a), VTK_WRITE_BLOCK))
  i   = 0
  for it in a.items
    for k = 1:a.ncomp
      i += 1
      buf[i] = htol(T(a.value(it, k)))
      if i == length(buf)
        write(fid, buf)
        i = 0
      end
    end
  end
  i > 0 && write(fid, view(buf, 1:i))
  return
end

# Reserve and back-patch VTK's deflate header after all blocks are compressed.
function _appendCompressed(fid, a::VTKArray{T}) where {T}
  nbytes = _arrayBytes(a)
  nblk   = cld(nbytes, VTK_BLOCK_BYTES)
  hdrPos = position(fid)
  for _ = 1:(3 + nblk)
    write(fid, zero(VTK_HEADER))
  end

  per   = VTK_BLOCK_BYTES ÷ sizeof(T)          # values in a full block
  buf   = Vector{T}(undef, min(_nValues(a), per))
  dst   = Vector{UInt8}(undef, _compressBound(VTK_BLOCK_BYTES))
  sizes = Vector{VTK_HEADER}(undef, nblk)
  nsent = 0

  emit(n) = begin
    nz = _deflate!(dst, buf, n)
    nsent += 1
    sizes[nsent] = nz
    write(fid, view(dst, 1:nz))
  end

  i = 0
  for it in a.items
    for k = 1:a.ncomp
      i += 1
      buf[i] = htol(T(a.value(it, k)))
      if i == length(buf)
        emit(i)
        i = 0
      end
    end
  end
  i > 0 && emit(i)

  finish = position(fid)
  seek(fid, hdrPos)
  write(fid, htol(VTK_HEADER(nblk)))
  write(fid, htol(VTK_HEADER(VTK_BLOCK_BYTES)))
  write(fid, htol(VTK_HEADER(nblk == 0 ? 0 : nbytes - (nblk - 1) * VTK_BLOCK_BYTES)))
  for s in sizes
    write(fid, htol(s))
  end
  seek(fid, finish)
  return
end

# Appended offsets start after the underscore. Keep binary payload last because
# its bytes are not XML.
function _appendedData(w::VTKWriter)
  _isAscii(w) && return
  fid = w.fid
  write(fid, "  <AppendedData encoding=\"raw\">\n   _")

  base = position(fid)
  offs = Vector{Int}(undef, length(w.arrays))
  for (i, a) in enumerate(w.arrays)
    offs[i] = position(fid) - base
    _isCompressed(w) ? _appendCompressed(fid, a) : _appendRaw(fid, a)
  end
  write(fid, "\n  </AppendedData>\n")

  # Back-patch each declaration with its payload offset.
  finish = position(fid)
  for (p, o) in zip(w.offsetPos, offs)
    d = string(o)
    length(d) <= VTK_OFFSET_WIDTH ||
      error("appended offset $o needs more than $VTK_OFFSET_WIDTH digits")
    seek(fid, p)
    write(fid, lpad(d, VTK_OFFSET_WIDTH, '0'))
  end
  seek(fid, finish)
  return
end

"""
    PVDCollection(dir, name = "series")

A `.pvd` file naming each output with its physical time, which ParaView reads
as a time series: pass it to every `outputVTK` call of a run as `collection`,
with `timestep = integ.t`. It is rewritten after every output, so an
interrupted run leaves a readable series.
"""
mutable struct PVDCollection
  dirName :: String
  name    :: String
  entries :: Vector{Tuple{Float64,String}}
end

PVDCollection(dirName, name = "series") =
  PVDCollection(dirName, name, Tuple{Float64,String}[])

pvdFile(p::PVDCollection) = string(p.dirName, "/", p.name, ".pvd")

# Viewer entry point: the master for decomposed output, otherwise the piece.
_viewFile(grid, dirName, time, ext) =
  _masterFile(dirName, time, nRanks(grid) > 1 ? "p" * ext : ext)

_addToSeries!(::Nothing, grid, timestep, file) = nothing

function _addToSeries!(p::PVDCollection, grid, timestep, file)
  myRank(grid) == 0 || return                 # one series, written by one rank
  push!(p.entries, (Float64(timestep), basename(file)))
  mkpath(p.dirName)
  open(pvdFile(p), "w") do fid
    _xmlOpen(fid, "Collection")
    write(fid, "  <Collection>\n")
    for (t, f) in p.entries
      @printf(fid, "    <DataSet timestep=\"%.17g\" group=\"\" part=\"0\" file=\"%s\"/>\n", t, f)
    end
    write(fid, "  </Collection>\n")
    _xmlClose(fid)
  end
  return
end

# Write vectors with three components because VTK does not glyph 2D vectors.
# Ownership arrives as a predicate rather than as a grid: a decimated file's
# cells are not the grid's, and every one of them is real.
function _cellDataBlock(w::VTKWriter, owned, cells, scalarList, vectorList, ::Type{Tf}) where {Tf}
  write(w.fid, "      <CellData>\n")

  for s in scalarList
    _scalarData!(w, Tf, s.name, cells, s.var, owned,
                 haskey(s, :plotinactive) && s.plotinactive)
  end

  for v in vectorList
    _vectorData!(w, Tf, v.name, cells, v.var, owned)
  end

  write(w.fid, "      </CellData>\n")
end

# The array arrives by dispatch so that it is concrete inside the closure: a
# list of arrays is a 'Vector{Any}' wherever one was built by 'vcat' or by a
# gather, and a closure that captures an untyped array reads every value it
# writes through dynamic dispatch.
function _scalarData!(w::VTKWriter, ::Type{Tf}, name, cells, S::AbstractVector,
                      owned, plotinactive::Bool) where {Tf}
  _dataArray!(w, Tf, name, 1, cells,
              (c, _) -> (owned(c) || plotinactive) ? S[c] : zero(eltype(S)))
  return
end

function _vectorData!(w::VTKWriter, ::Type{Tf}, name, cells, V::AbstractMatrix,
                      owned) where {Tf}
  D = size(V, 2)
  _dataArray!(w, Tf, name, 3, cells,
              (c, k) -> (k <= D && owned(c)) ? V[c, k] : zero(eltype(V)))
  return
end

# A master omits piece encoding details but must match the piece data types and
# declare every array the pieces contain.
function _pCellDataBlock(fid, scalarList, vectorList, ::Type{Tf}) where {Tf}
  write(fid, "    <PCellData>\n")
  for s in scalarList
    write(fid, "      <PDataArray type=\"", _vtkTypeName(Tf), "\" Name=\"", s.name, "\"/>\n")
  end
  for v in vectorList
    write(fid, "      <PDataArray type=\"", _vtkTypeName(Tf), "\" Name=\"", v.name,
               "\" NumberOfComponents=\"3\"/>\n")
  end
  write(fid, "    </PCellData>\n")
end



# Decimation: writing fewer cells than the mesh has.
#
# Which decimation belongs to which grid is a property of the mesh and not a
# preference. Dropping an octree's finest leaves leaves HOLES, so whatever
# stands in for them has to carry the volume-weighted mean of what it covers;
# dropping every k:th cell of a Cartesian box leaves a complete coarser box, so
# a sample is enough and nothing is averaged at all.

"""
    LevelCap(level)

An octree's output decimated to `level`: each cell finer than it replaced by
its parent's volume-weighted mean, the regrid's own restriction, so a uniform
field caps to itself exactly and the result is the serial one on any
partition.
"""
struct LevelCap <: Decimation
  level :: Int64

  function LevelCap(level::Integer)
    level >= 0 || error("LevelCap: a level cap is a level, not ", level, ".")
    return new(Int64(level))
  end
end

"""
    Stride(n)

A box's output decimated to every `n`-th cell along each axis, the middle cell
of each block of `n`.
"""
struct Stride <: Decimation
  n :: Int64

  function Stride(n::Integer)
    n >= 1 || error("Stride: a stride is at least one cell, not ", n, ".")
    return new(Int64(n))
  end
end

"""
    Slice(axis, x)

A box's output cut to the plane of cells through the coordinate `x` along
`axis`, one point a cell at its centre. Only the ranks the plane meets write.
"""
struct Slice <: Decimation
  axis :: Int64
  at   :: Float64

  function Slice(axis::Integer, at::Real)
    axis >= 1 || error("Slice: ", axis, " is not a direction.")
    return new(Int64(axis), Float64(at))
  end
end

_decimatesWith(::CartesianGrid) = "A CartesianGrid decimates with Stride or Slice."

_decimatesWith(::OctreeGrid) =
  "An OctreeGrid decimates with LevelCap: it has levels to cap, and its cells " *
  "are not a box to stride through."

_decimatesWith(::Grid) =
  "This grid has no decimation: neither levels to cap nor an index to stride."

_checkDecimation(::Grid, ::Nothing)           = nothing
_checkDecimation(::CartesianGrid, ::Stride)   = nothing
_checkDecimation(::CartesianGrid, ::Slice)    = nothing
_checkDecimation(::OctreeGrid,    ::LevelCap) = nothing

_checkDecimation(grid::Grid, dec::Decimation) = error(
  "outputVTK: a ", typeof(dec), " does not decimate a ", typeof(grid), ". ",
  _decimatesWith(grid))


# One file instead of one per rank.
#
# Every rank sends its own cells to rank 0, which writes them in the order a
# serial run would have written them -- so the bytes do not depend on the rank
# count, which is the only thing that makes one file worth more than N. What it
# costs is that the write serialises, so it is the default only where a
# decimation has already made the payload small.

const VTK_GATHER_LIMIT = 1 << 30          # bytes of gathered cell data

@inline _isGathered(grid, decimate, single::Bool) = nRanks(grid) > 1 && single
@inline _isGathered(grid, decimate, ::Nothing)    = nRanks(grid) > 1 && decimate !== nothing

# A limit that is checked is a limit a driver can be told about; one that is
# documented is an out-of-memory kill on rank 0 four hours into a run.
function _checkGatherLimit(grid, nLocal::Integer, ncols::Integer)
  n     = globalSum(grid, Int64(nLocal))
  bytes = n * ncols * sizeof(Float64)
  bytes <= VTK_GATHER_LIMIT || error(
    "outputVTK: one file would gather ", n, " cells x ", ncols, " value(s) = ",
    round(bytes / 2^20, digits = 1), " MB onto rank 0, over the ",
    round(VTK_GATHER_LIMIT / 2^20, digits = 1), " MB this writer allows. ",
    "Decimate the dump, or write pieces with 'single = false'.")
  return n
end

# How many field components a gathered or decimated file carries, and in what
# order: the scalars, then each vector's real components. Every rank lays its
# rows out this way, so a column means the same thing on all of them.
_nFieldComponents(scalarList, vectorList) =
  length(scalarList) + sum(Int[size(v.var, 2) for v in vectorList]; init = 0)

function _packFields!(dst::AbstractVector{Float64}, base::Integer, c::Integer,
                      scalarList, vectorList, owned::Bool)
  col = base
  for s in scalarList
    col += 1
    keep     = owned || (haskey(s, :plotinactive) && s.plotinactive)
    dst[col] = keep ? Float64(s.var[c]) : 0.0
  end
  for v in vectorList
    V = v.var
    for k = 1 : size(V, 2)
      col += 1
      dst[col] = owned ? Float64(V[c, k]) : 0.0
    end
  end
  return
end

# Fill one field component of a gathered block. One column at a time, so the
# inner loop is typed: the array arrives by dispatch rather than out of a
# 'Vector{Any}' element by element, which is worth an order of magnitude.
function _packColumn!(dst::AbstractMatrix, col::Integer, src::AbstractVector,
                      cells, owned, keep::Bool)
  i = 0
  for c in cells
    i += 1
    dst[i,col] = (keep || owned(c)) ? Float64(src[c]) : 0.0
  end
  return
end

function _packColumn!(dst::AbstractMatrix, col::Integer, src::AbstractMatrix,
                      k::Integer, cells, owned)
  i = 0
  for c in cells
    i += 1
    dst[i,col] = owned(c) ? Float64(src[c,k]) : 0.0
  end
  return
end

# The field columns of a gathered block, in the layout every rank uses. An
# inactive cell is spelled the way the piece writer spells it.
function _packFieldColumns!(dst::AbstractMatrix, base::Integer, cells, owned,
                            scalarList, vectorList)
  col = base
  for s in scalarList
    col += 1
    _packColumn!(dst, col, s.var, cells, owned,
                 haskey(s, :plotinactive) && s.plotinactive)
  end
  for v in vectorList
    for k = 1 : size(v.var, 2)
      col += 1
      _packColumn!(dst, col, v.var, k, cells, owned)
    end
  end
  return
end

# The gathered columns, read back as the arrays the writer wants. Views, not
# copies: the gathered block is already the largest thing rank 0 holds.
function _fieldViews(G::AbstractMatrix, base::Integer, scalarList, vectorList)
  sl, vl = Any[], Any[]
  col    = base
  for s in scalarList
    col += 1
    push!(sl, (var = view(G, :, col), name = s.name))
  end
  for v in vectorList
    nd = size(v.var, 2)
    push!(vl, (var = view(G, :, col+1 : col+nd), name = v.name))
    col += nd
  end
  return sl, vl
end

# Every rank's own rows to rank 0. This is the halo's own pack, message and
# unpack over caller-supplied lists -- the transport the repartition uses --
# so a gather needs no collective of its own. 'dest' says where rank 0 puts
# each rank's rows and is empty everywhere else.
function _gatherRows(grid, mine::AbstractMatrix, dest::Vector{Vector{Int64}})
  nR    = nRanks(grid)
  ncols = size(mine, 2)

  if myRank(grid) == 0
    total = sum(length, dest; init = 0)
    G     = Matrix{Float64}(undef, total, ncols)
    nbrs  = HaloNeighbour[HaloNeighbour(Int64(r), Int64[], dest[r+1]) for r = 1:nR-1]
    nbuf  = total - length(dest[1])
  else
    G     = Matrix{Float64}(undef, 0, ncols)
    nbrs  = HaloNeighbour[HaloNeighbour(Int64(0), collect(Int64, 1:size(mine, 1)), Int64[])]
    nbuf  = size(mine, 1)
  end

  ws = Workspace(Vector{Float64}(undef, max(1, ncols * nbuf)))   # a buffer, not a zero
  exchangeCells!(communicator(grid), nbrs, mine, G, ws, SerialExec())

  # Rank 0's own rows travel no further than memory.
  myRank(grid) == 0 && unpackCells!(G, mine, dest[1], ncols, SerialExec())
  return G
end


# Rectilinear-grid output.

# VTK extents are zero-based inclusive point indices. Missing dimensions use
# 0 0, representing one point and no cells.
function _extent(lo, hi, D)
  e = zeros(Int, 6)
  for d = 1:D
    e[2d-1] = lo[d] - 1
    e[2d]   = hi[d]
  end
  return e
end

_extentString(e) = string(e[1], " ", e[2], " ", e[3], " ", e[4], " ", e[5], " ", e[6])

# What a '.vtr' holds: the two extents, the coordinate values along each of the
# three VTK axes, and the grid cells in VTK order. A rank whose box misses a
# slice holds none of it and writes no piece at all.
struct VTRPlan{C}
  whole :: Vector{Int}
  piece :: Vector{Int}
  coord :: NTuple{3,Vector{Float64}}
  cells :: C
  write :: Bool
end

# The plan covers a box: this rank's owned one for a piece, the whole domain
# for the gathered file rank 0 writes.
_vtrPlan(grid::CartesianGrid, dec) = _vtrPlan(grid, dec, ownedBox(grid)...)

_vtrPlanWhole(grid::CartesianGrid{D}, dec) where {D} =
  _vtrPlan(grid, dec, SmallVec(d -> Int64(1), Val(D)), grid.S_globalN)

# Coordinates are evaluated at the GLOBAL index, as everything else on a
# decomposed Cartesian grid is, so a piece's mesh is the serial mesh's exactly.
_vtrCoords(grid::CartesianGrid, d::Integer, lo::Integer, hi::Integer) =
  Float64[_vtrFace(grid, d, lo - 1 + i) for i = 0 : hi - lo + 1]

_vtrFace(grid::CartesianGrid, d::Integer, k::Integer) =
  axisFacePosition(grid.axes[d], grid.S_x0[d], grid.C_dx[d], k)

# One point and no cells, for a direction the grid does not have.
_vtrFlat() = [0.0]

function _vtrPlan(grid::CartesianGrid{D}, ::Nothing, lo, hi) where {D}
  # Blocked grids still write the complete box; inactive cells receive zeros.
  cells = (cellOfGlobalIJK(grid, I)
           for I in CartesianIndices(ntuple(d -> lo[d]:hi[d], Val(D))))

  return VTRPlan(_extent(SmallVec(d -> 1, Val(D)), grid.S_globalN, D),
                 _extent(lo, hi, D),
                 ntuple(d -> d <= D ? _vtrCoords(grid, d, lo[d], hi[d]) : _vtrFlat(), 3),
                 cells, true)
end

# Every k:th cell. The blocks are cut from the GLOBAL index so the pieces of a
# decomposed run tile one coarse lattice, and the sample is taken from the
# middle of its block rather than its corner so the picture is not shifted by
# half a block. A rank writes the blocks whose sample cell it owns, which is a
# contiguous range because the sample index rises with the block index.
@inline function _strideSample(N::Integer, k::Integer, j::Integer)
  lo = (j - 1) * k + 1
  hi = min(j * k, N)
  return (lo + hi) ÷ 2
end

function _vtrPlan(grid::CartesianGrid{D}, dec::Stride, lo, hi) where {D}
  k = dec.n
  N = grid.S_globalN

  nb  = ntuple(d -> cld(N[d], k), Val(D))
  jLo = ntuple(Val(D)) do d
    j = findfirst(j -> _strideSample(N[d], k, j) >= lo[d], 1 : nb[d])
    return j === nothing ? nb[d] + 1 : Int64(j)
  end
  jHi = ntuple(Val(D)) do d
    j = findlast(j -> _strideSample(N[d], k, j) <= hi[d], 1 : nb[d])
    return j === nothing ? Int64(0) : Int64(j)
  end

  cells = (cellOfGlobalIJK(grid, SmallVec(d -> _strideSample(N[d], k, J[d]), Val(D)))
           for J in CartesianIndices(ntuple(d -> jLo[d]:jHi[d], Val(D))))

  coord = ntuple(3) do d
    d <= D || return _vtrFlat()
    return Float64[_vtrFace(grid, d, min((j - 1) * k, N[d])) for j = jLo[d] : jHi[d] + 1]
  end

  return VTRPlan(_extent(ntuple(d -> 1, Val(D)), nb, D), _extent(jLo, jHi, D),
                 coord, cells, all(d -> jLo[d] <= jHi[d], 1:D))
end

# One plane of cells, written as a '.vtr' of one dimension less -- the sliced
# direction keeps a single point, at the cell centre the values are from, so
# the plane stays where it is in space rather than being rotated flat.
function _vtrPlan(grid::CartesianGrid{D}, dec::Slice, lo, hi) where {D}
  D > 1 || error("Slice: a 1D grid has no plane in it to cut.")
  a = dec.axis
  a <= D || error("Slice: this grid has ", D,
                  " directions, so axis ", a, " is not one of them.")

  x0, x1 = grid.S_x0[a], grid.S_x1[a]
  x0 <= dec.at <= x1 || error(
    "Slice: x[", a, "] = ", dec.at, " is outside the domain, which runs from ",
    x0, " to ", x1, " in that direction.")

  N  = grid.S_globalN
  k0 = axisCellOf(grid.axes[a], x0, grid.C_dx[a], N[a], dec.at)

  whole = _extent(SmallVec(d -> 1, Val(D)), N, D)
  piece = _extent(lo, hi, D)
  whole[2a-1] = whole[2a] = piece[2a-1] = piece[2a] = k0 - 1

  cells = (cellOfGlobalIJK(grid, I) for I in CartesianIndices(
             ntuple(d -> d == a ? (k0:k0) : (lo[d]:hi[d]), Val(D))))

  coord = ntuple(3) do d
    d <= D  || return _vtrFlat()
    d == a && return Float64[axisCentre(grid.axes[a], x0, grid.C_dx[a], k0)]
    return _vtrCoords(grid, d, lo[d], hi[d])
  end

  return VTRPlan(whole, piece, coord, cells, lo[a] <= k0 <= hi[a])
end

# One '.vtr': a piece of the domain, or the whole of it gathered onto rank 0.
function _writeVtrFile(path, encoding, ::Type{Tf}, whole, piece, coord, cells,
                       owned, scalarList, vectorList) where {Tf}
  open(path, "w") do fid
    w = VTKWriter(fid, encoding)
    _xmlOpen(fid, "RectilinearGrid"; compress = _isCompressed(w))
    write(fid, "  <RectilinearGrid WholeExtent=\"", _extentString(whole), "\">\n")
    write(fid, "    <Piece Extent=\"", _extentString(piece), "\">\n")

    write(fid, "      <Coordinates>\n")
    for d = 1:3
      _dataArray!(w, Tf, d == 1 ? "X" : d == 2 ? "Y" : "Z", 1, coord[d], (x, _) -> x)
    end
    write(fid, "      </Coordinates>\n")

    _cellDataBlock(w, owned, cells, scalarList, vectorList, Tf)

    write(fid, "    </Piece>\n")
    write(fid, "  </RectilinearGrid>\n")
    _appendedData(w)
    _xmlClose(fid)
  end
  return
end

"""
    outputVTK(grid, n, dir, scalars = [], vectors = []; encoding = :binary,
              precision = :double, collection = nothing, timestep = n, decimate = nothing,
              single = nothing)
    outputVTK(integ, n, dir, fields; encoding = :binary, precision = :double,
              collection = nothing, timestep = n, decimate = nothing, single = nothing)

Write the owned cells of `grid` to the folder `dir` as VTK XML, numbered `n`: a
`.vtr` for a box, a `.vtu` for an unstructured grid or an octree.

The second form takes a run `integ` and a list of `Field`s (such as
`[DensityField(), PressureField(), VelocityField()]`), evaluates them into the
run's arena on its execution backend, copies only those columns once to the
host, and writes them through the grid form. Pointwise fields do not require a
sync; fields that read neighbours sync once before evaluation. Each array is
named for its field, `"Pressure"`; an entry `"Pressure[Pa]" => PressureField()`
names it otherwise, and a field written as separate components then names
them `"Pressure[Pa]_1"`, `"Pressure[Pa]_2"`, and so on.

In the grid form, `scalars` and `vectors` hold named fields,
`(var = view(V, 1:nc, L.iP), name = "Pressure[Pa]")`, a scalar a vector of one
value per cell and a vector field a matrix of one row per cell. Build them
inside a callback's action, since a regrid replaces the state's arrays.

`encoding` is `:binary`, raw binary appended to the XML, `:ascii`, or
`:compressed`, VTK's zlib. `precision = :single` writes every float as
`Float32`, refused where that would blur the finest cell. `collection`, a
`PVDCollection`, names each output with `timestep`. `decimate` is `LevelCap` on
an octree, `Stride` or `Slice` on a box. A decomposed run writes a piece per
rank and a master file, or with `single = true` one file, the serial run's byte
for byte; the default is one file when decimated. It is a collective on a
decomposed grid.
"""
function outputVTK(grid::CartesianGrid{D}, time, dirName, scalarList=[], vectorList=[];
                    encoding = :binary, precision = :double, collection = nothing,
                    timestep = time, decimate = nothing, single = nothing) where {D}
  Tf = _floatType(precision)
  _checkDecimation(grid, decimate)
  _checkPrecision(grid, Tf)                    # collective, and before any write

  gathered = _isGathered(grid, decimate, single)
  plan     = _vtrPlan(grid, decimate)
  mkpath(dirName)

  if gathered
    _writeGatheredVtr(grid, dirName, time, plan, decimate, scalarList, vectorList,
                      Tf, encoding)
  else
    plan.write && _writeVtrFile(_pieceFile(grid, dirName, time, "vtr"), encoding, Tf,
                                plan.whole, plan.piece, plan.coord, plan.cells,
                                c -> isOwned(grid, c), scalarList, vectorList)
    nRanks(grid) > 1 &&
      _writePvtrMaster(grid, dirName, time, plan, scalarList, vectorList, Tf)
  end

  _addToSeries!(collection, grid, timestep,
                gathered ? _masterFile(dirName, time, "vtr") :
                           _viewFile(grid, dirName, time, "vtr"))
  return
end

# Gather the extents so the master can list every piece -- and whether each rank
# wrote one, since a decimation may leave a rank with nothing to contribute.
function _writePvtrMaster(grid, dirName, time, plan::VTRPlan, scalarList, vectorList,
                          ::Type{Tf}) where {Tf}
  pieces = allGather(grid, Int[plan.piece; plan.write])
  myRank(grid) == 0 || return

  open(_masterFile(dirName, time, "pvtr"), "w") do fid
    _xmlOpen(fid, "PRectilinearGrid")
    write(fid, "  <PRectilinearGrid WholeExtent=\"", _extentString(plan.whole),
               "\" GhostLevel=\"0\">\n")
    write(fid, "    <PCoordinates>\n")
    for name in ("X", "Y", "Z")
      write(fid, "      <PDataArray type=\"", _vtkTypeName(Tf), "\" Name=\"", name, "\"/>\n")
    end
    write(fid, "    </PCoordinates>\n")
    _pCellDataBlock(fid, scalarList, vectorList, Tf)
    for r = 0 : nRanks(grid) - 1
      pieces[r+1][7] == 0 && continue
      write(fid, "    <Piece Extent=\"", _extentString(pieces[r+1]),
                 "\" Source=\"", _pieceBase(time, r, "vtr"), "\"/>\n")
    end
    write(fid, "  </PRectilinearGrid>\n")
    _xmlClose(fid)
  end
  return
end

# Where rank 0 puts each rank's cells: the scan position of the same cell in the
# whole box, which the gathered extents already say -- so a '.vtr' needs no cell
# identity communicated with the values.
function _vtrDestinations(whole::Vector{Int}, pieces, ::Val{D}) where {D}
  gcnt = ntuple(d -> Int64(max(whole[2d] - whole[2d-1], 1)), Val(D))
  gstr = ntuple(Val(D)) do d
    p = Int64(1)
    for k = 1 : d-1
      p *= gcnt[k]
    end
    return p
  end

  dest = Vector{Vector{Int64}}(undef, length(pieces))
  for r in eachindex(pieces)
    e = collect(Int64, pieces[r])          # a gathered value arrives untyped
    if e[7] == 0
      dest[r] = Int64[]
      continue
    end
    cnt = ntuple(d -> Int64(max(e[2d] - e[2d-1], 1)), Val(D))
    off = ntuple(d -> Int64(e[2d-1] - whole[2d-1]), Val(D))
    v   = Vector{Int64}(undef, prod(cnt))
    i   = 0
    for J in CartesianIndices(ntuple(d -> 1:cnt[d], Val(D)))
      i   += 1
      p    = Int64(1)
      for d = 1:D
        p += (off[d] + J[d] - 1) * gstr[d]
      end
      v[i] = p
    end
    dest[r] = v
  end

  sum(length, dest) == prod(gcnt) || error(
    "internal error: the pieces of this output cover ", sum(length, dest),
    " of the domain's ", prod(gcnt), " cells")
  return dest
end

function _writeGatheredVtr(grid::CartesianGrid{D}, dirName, time, plan, decimate,
                           scalarList, vectorList, ::Type{Tf}, encoding) where {Tf,D}
  ncols  = _nFieldComponents(scalarList, vectorList)
  nLocal = plan.write ? length(plan.cells) : 0
  _checkGatherLimit(grid, nLocal, ncols)

  mine = Matrix{Float64}(undef, nLocal, ncols)
  plan.write && _packFieldColumns!(mine, 0, plan.cells, c -> isOwned(grid, c),
                                   scalarList, vectorList)

  pieces = allGather(grid, Int[plan.piece; plan.write])
  dest   = myRank(grid) == 0 ? _vtrDestinations(plan.whole, pieces, Val(D)) :
                               Vector{Int64}[]
  G = _gatherRows(grid, mine, dest)
  myRank(grid) == 0 || return

  gp     = _vtrPlanWhole(grid, decimate)
  sl, vl = _fieldViews(G, 0, scalarList, vectorList)
  _writeVtrFile(_masterFile(dirName, time, "vtr"), encoding, Tf, gp.whole, gp.whole,
                gp.coord, Base.OneTo(size(G, 1)), c -> true, sl, vl)
  return
end


# Unstructured-grid output.

# A 1D cell is a line. A 2D cell is a triangle, a quadrilateral or a polygon. A
# 3D cell is a polyhedron with its faces listed, each running so that its normal
# points out of the cell, which needs no recognition of shapes.
function outputVTK(grid::UnstructGrid, time, dirName, scalarList=[], vectorList=[];
                    encoding = :binary, precision = :double, collection = nothing,
                    timestep = time, decimate = nothing, single = nothing)
  D  = grid.dim
  Tf = _floatType(precision)
  _checkDecimation(grid, decimate)
  _isGathered(grid, decimate, single) && error(
    "outputVTK: there is no single file for an UnstructGrid. Its '.vtu' carries ",
    "a vertex list, which a gather would have to merge and renumber; a box mesh ",
    "carries none. Write pieces with 'single = false'.")
  _checkPrecision(grid, Tf)                    # collective, and before any write

  # Write owned cells and all vertices; unused halo vertices remain unreferenced.
  cells = [c for c = 1:grid.nCells if isOwned(grid, c)]
  nc    = length(cells)

  # Flatten connectivity once because cells may have different vertex counts.
  conn = Int64[]
  offs = Vector{Int64}(undef, nc)
  typs = Vector{UInt8}(undef, nc)
  faceList = Int64[]                        # 3D: each cell's face count, then each face
  faceOffs = Vector{Int64}(undef, D == 3 ? nc : 0)
  for (i, c) in enumerate(cells)
    for v in entries(grid.cellVerts, c)
      push!(conn, v - 1)                    # VTK is zero-based
    end
    nv      = nCellVerts(grid, c)
    offs[i] = length(conn)
    if D == 1
      typs[i] = 0x03                                       # VTK_LINE
      continue
    end
    if D == 2
      typs[i] = nv == 3 ? 0x05 : nv == 4 ? 0x09 : 0x07   # VTK_TRIANGLE / QUAD / POLYGON
      continue
    end
    typs[i] = 0x2a                                       # VTK_POLYHEDRON
    push!(faceList, nCellFaces(grid, c))
    for k = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, k)
      pts  = entries(grid.faceVerts, f)
      push!(faceList, length(pts))
      for v in (grid.LCell[f] == c ? pts : reverse(pts))
        push!(faceList, v - 1)
      end
    end
    faceOffs[i] = length(faceList)
  end

  mkpath(dirName)

  open(_pieceFile(grid, dirName, time, "vtu"), "w") do fid
    w = VTKWriter(fid, encoding)
    _xmlOpen(fid, "UnstructuredGrid"; compress = _isCompressed(w))
    write(fid, "  <UnstructuredGrid>\n")
    @printf(fid, "    <Piece NumberOfPoints=\"%i\" NumberOfCells=\"%i\">\n", grid.nVerts, nc)

    vc = grid.vertCoord
    write(fid, "      <Points>\n")
    _dataArray!(w, Tf, "", 3, 1:grid.nVerts, (v, k) -> k <= D ? vc[v, k] : 0.0)
    write(fid, "      </Points>\n")

    write(fid, "      <Cells>\n")
    _dataArray!(w, Int64, "connectivity", 1, conn, (x, _) -> x)
    _dataArray!(w, Int64, "offsets",      1, offs, (x, _) -> x)
    _dataArray!(w, UInt8, "types",        1, typs, (x, _) -> x)
    if D == 3
      _dataArray!(w, Int64, "faces",       1, faceList, (x, _) -> x)
      _dataArray!(w, Int64, "faceoffsets", 1, faceOffs, (x, _) -> x)
    end
    write(fid, "      </Cells>\n")

    _cellDataBlock(w, c -> isOwned(grid, c), cells, scalarList, vectorList, Tf)

    write(fid, "    </Piece>\n  </UnstructuredGrid>\n")
    _appendedData(w)
    _xmlClose(fid)
  end

  _writePvtuMaster(grid, dirName, time, scalarList, vectorList, Tf)
  _addToSeries!(collection, grid, timestep, _viewFile(grid, dirName, time, "vtu"))
  return
end

# Master for any .vtu piece set. It lists piece files but needs no extents.
function _writePvtuMaster(grid, dirName, time, scalarList, vectorList, ::Type{Tf}) where {Tf}
  nRanks(grid) == 1 && return
  myRank(grid) == 0 || return

  open(_masterFile(dirName, time, "pvtu"), "w") do fid
    _xmlOpen(fid, "PUnstructuredGrid")
    write(fid, "  <PUnstructuredGrid GhostLevel=\"0\">\n")
    write(fid, "    <PPoints>\n")
    write(fid, "      <PDataArray type=\"", _vtkTypeName(Tf), "\" NumberOfComponents=\"3\"/>\n")
    write(fid, "    </PPoints>\n")
    _pCellDataBlock(fid, scalarList, vectorList, Tf)
    for r = 0:nRanks(grid)-1
      write(fid, "    <Piece Source=\"", _pieceBase(time, r, "vtu"), "\"/>\n")
    end
    write(fid, "  </PUnstructuredGrid>\n")
    _xmlClose(fid)
  end
  return
end


# Octree output.
# Write each leaf as a VTK pixel or voxel with per-cell points. This duplicates
# geometry but handles hanging nodes without shared-vertex bookkeeping.
# The refinement level rides along as an ordinary cell scalar: a picture of an
# adaptive mesh is unreadable without it.
_withLevel(grid::OctreeGrid, scalarList) =
  vcat(Any[(var = Float64[grid.cellLevel[c] for c = 1:grid.nCells], name = "level")],
       collect(Any, scalarList))

# One '.vtu' of axis-aligned boxes. 'vertexOf(i, j)' is corner j of output cell
# i -- a leaf of the mesh for an ordinary dump, a coarser box for a capped one.
# Nothing else about the file differs between the two.
function _writeBoxVtu(path, encoding, ::Type{Tf}, ::Val{D}, nc::Integer, vertexOf,
                      owned, cells, scalarList, vectorList) where {Tf,D}
  nv      = 1 << D
  npts    = nc * nv
  vtkType = D == 1 ? 3 : D == 2 ? 8 : 11        # LINE / PIXEL / VOXEL

  open(path, "w") do fid
    w = VTKWriter(fid, encoding)
    _xmlOpen(fid, "UnstructuredGrid"; compress = _isCompressed(w))
    write(fid, "  <UnstructuredGrid>\n")
    @printf(fid, "    <Piece NumberOfPoints=\"%i\" NumberOfCells=\"%i\">\n", npts, nc)

    # Cell-then-corner point order makes connectivity the identity permutation.
    write(fid, "      <Points>\n")
    _dataArray!(w, Tf, "", 3, 1:npts, function (j, k)
      p = vertexOf((j - 1) ÷ nv + 1, (j - 1) % nv + 1)
      return k <= D ? p[k] : 0.0
    end)
    write(fid, "      </Points>\n")

    write(fid, "      <Cells>\n")
    _dataArray!(w, Int64, "connectivity", 1, 0 : npts - 1, (i, _) -> i)  # zero-based
    _dataArray!(w, Int64, "offsets",      1, 1 : nc,       (k, _) -> k * nv)
    _dataArray!(w, UInt8, "types",        1, 1 : nc,       (_, k) -> vtkType)
    write(fid, "      </Cells>\n")

    _cellDataBlock(w, owned, cells, scalarList, vectorList, Tf)

    write(fid, "    </Piece>\n  </UnstructuredGrid>\n")
    _appendedData(w)
    _xmlClose(fid)
  end
  return
end


# A level cap, and the restriction it implies.
#
# The leaves finer than the cap are replaced by their ancestor at it, holding
# the volume-weighted mean of what it covers -- the regrid's restriction, cut
# volumes, covered cells and the correction form included, so a capped dump IS
# the restriction of the full one rather than an approximation of it.
struct CappedLeaves{D}
  level  :: Vector{Int64}               # per output cell
  ijk    :: Matrix{Int64}               # per output cell
  range  :: Vector{UnitRange{Int64}}    # per output cell, into 'member'
  member :: Vector{Int64}               # > 0 a local cell, < 0 a gathered leaf
  vTot   :: Vector{Float64}
  gvol   :: Vector{Float64}             # gathered fluid volumes
  glevel :: Vector{Int64}
  gval   :: Matrix{Float64}             # gathered field values, one row per leaf
end

@inline _capIJK(cap::CappedLeaves, i::Integer, ::Val{D}) where {D} =
  ntuple(d -> cap.ijk[i,d], Val(D))

# A contributing leaf is either this rank's, by cell index, or a gathered one.
@inline _capWeight(grid::OctreeGrid, gvol::Vector{Float64}, m::Integer) =
  m > 0 ? cellVolume(grid, Int(m)) : gvol[-m]

@inline _capLevel(grid::OctreeGrid, glevel::Vector{Int64}, m::Integer) =
  m > 0 ? Int64(grid.cellLevel[m]) : glevel[-m]

@inline _capValue(cap::CappedLeaves, src::AbstractVector, m::Integer, col::Integer) =
  m > 0 ? Float64(src[m]) : cap.gval[-m, col]

const CAP_NO_ROWS = Int64[]

# One scan over the owned leaves finds the runs a cap merges. The leaves are
# stored in Morton order and those under one ancestor are a contiguous stretch
# of it, so a run ends where the capped identity changes; a partition that is
# not a stretch of the curve can give one ancestor two runs, which the sort
# below puts back together. 'span' counts a run's leaves in units of its own
# finest, which is what says whether this rank holds the whole subtree.
function _capRuns(grid::OctreeGrid{D}, L::Int) where {D}
  key    = Int64[]
  sortk  = Int64[]
  level  = Int64[]
  ijk    = NTuple{D,Int64}[]
  lo     = Int64[]
  hi     = Int64[]
  fine   = Int64[]
  span   = Int64[]
  member = Int64[]

  prev = Int64(0)
  for c = 1 : grid.nInteriorCells
    _ownsLeaf(grid, c) || continue
    l    = Int64(grid.cellLevel[c])
    Lc   = min(l, Int64(L))
    code = (domainCellId(grid, c) & ((Int64(1) << (D * l)) - 1)) >> (D * (l - Lc))
    k    = (Int64(1) << (D * Lc)) | code

    if k != prev
      prev = k
      push!(key, k)
      push!(sortk, code << (D * (grid.maxLevel - Lc)))
      push!(level, Lc)
      push!(ijk, ntuple(d -> grid.cellIJK[c,d] >> (l - Lc), Val(D)))
      push!(lo, length(member) + 1)
      push!(hi, 0)
      push!(fine, l)
      push!(span, 0)
    end

    r = length(key)
    if l > fine[r]
      span[r] <<= D * (l - fine[r])
      fine[r]   = l
    end
    push!(member, Int64(c))
    span[r] += Int64(1) << (D * (fine[r] - l))
    hi[r]    = length(member)
  end

  return (key = key, sortk = sortk, level = level, ijk = ijk, lo = lo, hi = hi,
          fine = fine, span = span, member = member)
end

# Group the runs: one group per capped cell, its runs in Morton order. Equal
# sort keys are exactly the runs of one cell, so a stable sort collects them --
# and where the identities already ascend, which is every partition that is a
# stretch of the Morton curve, the groups ARE the runs and nothing is sorted.
function _capGroups(r)
  n = length(r.sortk)
  if all(i -> r.sortk[i] > r.sortk[i-1], 2:n)
    return (perm = Base.OneTo(n), lo = Base.OneTo(n), hi = Base.OneTo(n))
  end

  perm = sortperm(r.sortk; alg = MergeSort)
  lo   = Int64[]
  hi   = Int64[]
  i    = 1
  while i <= length(perm)
    j = i
    while j < length(perm) && r.sortk[perm[j+1]] == r.sortk[perm[i]]
      j += 1
    end
    push!(lo, i)
    push!(hi, j)
    i = j + 1
  end
  return (perm = perm, lo = lo, hi = hi)
end

# Do these leaves tile the capped cell? Counted in units of the finest of them,
# which is exact integer arithmetic and needs no tolerance.
@inline _capTiles(D::Int, fine::Int64, span::Int64, level::Int64) =
  span == Int64(1) << (D * (fine - level))

function _cappedLeaves(grid::OctreeGrid{D}, dec::LevelCap,
                       scalarList, vectorList) where {D}
  r  = _capRuns(grid, Int(dec.level))
  gr = _capGroups(r)
  ng = length(gr.lo)

  # What this rank holds of each capped cell, over all of its runs: whether the
  # whole subtree, and if not, whether the leaf at the cell's lowest corner.
  # Exactly one rank holds that leaf, so a capped cell has exactly one writer
  # however the partition fell.
  whole = Vector{Bool}(undef, ng)
  owner = Vector{Bool}(undef, ng)
  for i = 1:ng
    f, s = Int64(0), Int64(0)
    for j = gr.lo[i] : gr.hi[i]
      p = gr.perm[j]
      if r.fine[p] > f
        s <<= D * (r.fine[p] - f)
        f   = r.fine[p]
      end
      s += r.span[p] << (D * (f - r.fine[p]))
    end

    p0       = gr.perm[gr.lo[i]]
    whole[i] = _capTiles(D, f, s, r.level[p0])
    if whole[i]
      owner[i] = true
    else
      c, low = r.member[r.lo[p0]], true
      l = Int64(grid.cellLevel[c])
      for d = 1:D
        low &= grid.cellIJK[c,d] == r.ijk[p0][d] << (l - r.level[p0])
      end
      owner[i] = low
    end
  end

  nComp = _nFieldComponents(scalarList, vectorList)
  got   = _capExchange(grid, r, gr, whole, owner, nComp, scalarList, vectorList)

  # Assemble each capped cell this rank writes: its leaves in Morton order,
  # gathered ones merged in, and the fluid volume they add up to.
  level  = Int64[]
  ijkOut = NTuple{D,Int64}[]
  ranges = UnitRange{Int64}[]
  member = Int64[]
  vTot   = Float64[]
  buf    = Int64[]

  for i = 1:ng
    owner[i] || continue
    p0 = gr.perm[gr.lo[i]]
    empty!(buf)
    for j = gr.lo[i] : gr.hi[i]
      append!(buf, view(r.member, r.lo[gr.perm[j]] : r.hi[gr.perm[j]]))
    end

    if !whole[i]
      _capMerge!(buf, grid, got, r.key[p0])
      f, s = Int64(0), Int64(0)
      for m in buf
        f = max(f, _capLevel(grid, got.level, m))
      end
      for m in buf
        s += Int64(1) << (D * (f - _capLevel(grid, got.level, m)))
      end
      _capTiles(D, f, s, r.level[p0]) || error(
        "internal error: the capped cell with identity ", r.key[p0], " is covered by ",
        length(buf), " leaf/leaves that do not tile it")
    end

    v = 0.0
    for m in buf
      v += _capWeight(grid, got.vol, m)
    end
    v > 0.0 || continue          # wholly inside the body: not a cell of the picture

    push!(level, r.level[p0])
    push!(ijkOut, r.ijk[p0])
    push!(vTot, v)
    push!(ranges, length(member) + 1 : length(member) + length(buf))
    append!(member, buf)
  end

  ijk = Matrix{Int64}(undef, length(level), D)
  for i in eachindex(ijkOut), d = 1:D
    ijk[i,d] = ijkOut[i][d]
  end
  return CappedLeaves{D}(level, ijk, ranges, member, vTot,
                         got.vol, got.level, got.val)
end

# Merge the gathered leaves of one capped cell into the local ones. Both lists
# ascend in Morton order, so the merge restores the order a serial run would
# have summed them in, which is what makes the value the serial value.
function _capMerge!(buf::Vector{Int64}, grid::OctreeGrid, got, key::Int64)
  rows = get(got.rowsOf, key, CAP_NO_ROWS)
  isempty(rows) && return
  mine = copy(buf)
  empty!(buf)
  a, b = 1, 1
  while a <= length(mine) || b <= length(rows)
    takeMine = b > length(rows) ||
               (a <= length(mine) && mortonId(grid, Int(mine[a])) < got.morton[rows[b]])
    if takeMine
      push!(buf, mine[a]); a += 1
    else
      push!(buf, -rows[b]); b += 1
    end
  end
  return
end

# The leaves of a capped cell whose lowest corner is on another rank: that rank
# writes the cell, so it needs them. Nothing else is communicated, and when no
# capped cell straddles a seam -- the ordinary case -- the exchange is one
# integer per rank and stops there.
function _capExchange(grid::OctreeGrid{D}, r, gr, whole, owner, nComp,
                      scalarList, vectorList) where {D}
  none = (rowsOf = Dict{Int64,Vector{Int64}}(), morton = Int64[],
          level = Int64[], vol = Float64[], val = Matrix{Float64}(undef, 0, nComp))

  n = 0
  for i in eachindex(whole)
    (whole[i] || owner[i]) && continue
    for j = gr.lo[i] : gr.hi[i]
      p  = gr.perm[j]
      n += r.hi[p] - r.lo[p] + 1
    end
  end

  if nRanks(grid) == 1
    n == 0 || error("internal error: a level cap on one rank left ", n,
                    " leaf/leaves with no capped cell to write them")
    return none
  end

  counts = allGather(grid, Int64(n))
  width  = maximum(counts)
  width == 0 && return none

  sendI = fill(Int64(0), 3 * width)
  sendF = fill(0.0, (1 + nComp) * width)
  t = 0
  for i in eachindex(whole)
    (whole[i] || owner[i]) && continue
    key = r.key[gr.perm[gr.lo[i]]]
    for j = gr.lo[i] : gr.hi[i], q = r.lo[gr.perm[j]] : r.hi[gr.perm[j]]
      c = Int(r.member[q])
      t += 1
      sendI[3t-2] = key
      sendI[3t-1] = mortonId(grid, c)
      sendI[3t]   = Int64(grid.cellLevel[c])
      sendF[(1 + nComp) * (t - 1) + 1] = cellVolume(grid, c)
      _packFields!(sendF, (1 + nComp) * (t - 1) + 1, c, scalarList, vectorList, true)
    end
  end

  gotI = allGather(grid, sendI)
  gotF = allGather(grid, sendF)

  me  = myRank(grid) + 1
  tot = Int(sum(counts) - counts[me])
  key    = Vector{Int64}(undef, tot)
  morton = Vector{Int64}(undef, tot)
  level  = Vector{Int64}(undef, tot)
  vol    = Vector{Float64}(undef, tot)
  val    = Matrix{Float64}(undef, tot, nComp)

  t = 0
  for p in eachindex(counts)
    p == me && continue
    t = _capUnpack!(key, morton, level, vol, val, t, gotI[p], gotF[p],
                    Int(counts[p]), nComp)
  end

  # Address them by capped cell, each cell's leaves in Morton order.
  rowsOf = Dict{Int64,Vector{Int64}}()
  for i in sortperm(morton)
    push!(get!(rowsOf, key[i], Int64[]), i)
  end
  return (rowsOf = rowsOf, morton = morton, level = level, vol = vol, val = val)
end

# A gathered value arrives as 'Any' from a loopback communicator, so read it
# behind a function barrier rather than element by element through dispatch.
function _capUnpack!(key, morton, level, vol, val, t::Int,
                     I::AbstractVector{Int64}, F::AbstractVector{Float64},
                     n::Int, nComp::Int)
  for i = 1:n
    t += 1
    key[t]    = I[3i-2]
    morton[t] = I[3i-1]
    level[t]  = I[3i]
    b         = (1 + nComp) * (i - 1)
    vol[t]    = F[b + 1]
    for k = 1:nComp
      val[t,k] = F[b + 1 + k]
    end
  end
  return t
end

# Restrict one field onto the capped cells. The correction form about the first
# covering leaf is the regrid's, for the regrid's reason: every term is exactly
# zero where the leaves agree, so a uniform field restricts to itself bit for
# bit rather than to a bare weighted mean of equal floats.
function _restrictInto!(dst, cap::CappedLeaves, grid::OctreeGrid,
                        src::AbstractVector, col::Integer)
  for g in eachindex(cap.range)
    rg = cap.range[g]
    u0 = _capValue(cap, src, cap.member[first(rg)], col)
    if length(rg) == 1
      dst[g] = u0                       # the cap left this leaf alone
      continue
    end
    acc = 0.0
    for i in rg
      m    = cap.member[i]
      acc += (_capValue(cap, src, m, col) - u0) * _capWeight(grid, cap.gvol, m)
    end
    dst[g] = u0 + acc / cap.vTot[g]
  end
  return
end

# The arrays a capped file writes: the cap's own levels, then every field the
# caller asked for, restricted. The column order is '_capComponents!''s.
function _restrictedLists(grid::OctreeGrid, cap::CappedLeaves, scalarList, vectorList)
  n  = length(cap.level)
  sl = Any[(var = Float64.(cap.level), name = "level")]
  vl = Any[]

  col = 0
  for s in scalarList
    col += 1
    dst = Vector{Float64}(undef, n)
    _restrictInto!(dst, cap, grid, s.var, col)
    push!(sl, (var = dst, name = s.name))
  end
  for v in vectorList
    V   = v.var
    dst = Matrix{Float64}(undef, n, size(V, 2))
    for k = 1 : size(V, 2)
      col += 1
      _restrictInto!(view(dst, :, k), cap, grid, view(V, :, k), col)
    end
    push!(vl, (var = dst, name = v.name))
  end
  return sl, vl
end

# A gathered '.vtu'. The cells travel as (level, ijk) beside their values --
# both exact in a Float64, a level being small and an index under 2^level -- so
# the gather carries one array type and rank 0 rebuilds every box from it.
function _writeGatheredVtu(grid::OctreeGrid{D}, dirName, time, cells, levelOf, ijkOf,
                           scalarList, vectorList, ::Type{Tf}, encoding) where {Tf,D}
  grid.maxLevel <= 52 || error(
    "outputVTK: a gathered octree file carries (level, ijk) as exact Float64s, ",
    "which needs maxLevel <= 52, not ", grid.maxLevel, ".")

  fields = scalarList[2:end]                  # the caller's, without 'level'
  n      = length(cells)
  ncols  = 1 + D + _nFieldComponents(fields, vectorList)
  _checkGatherLimit(grid, n, ncols)

  mine = Matrix{Float64}(undef, n, ncols)
  for i = 1:n
    mine[i,1] = Float64(levelOf(i))
    x = ijkOf(i)
    for d = 1:D
      mine[i,1+d] = Float64(x[d])
    end
  end
  _packFieldColumns!(mine, 1 + D, cells, c -> true, fields, vectorList)

  counts = allGather(grid, Int64(n))
  dest   = Vector{Int64}[]
  if myRank(grid) == 0
    off  = 0
    dest = Vector{Vector{Int64}}(undef, nRanks(grid))
    for r in eachindex(counts)
      dest[r] = collect(Int64, off + 1 : off + Int(counts[r]))
      off    += Int(counts[r])
    end
  end

  G = _gatherRows(grid, mine, dest)
  myRank(grid) == 0 || return

  # Morton order is the order the serial file has, and sorting for it is what
  # makes the bytes independent of the rank count and of the partition.
  key = Vector{Int64}(undef, size(G, 1))
  for i in eachindex(key)
    l      = Int64(G[i,1])
    key[i] = octreeSortKey(mortonEncode(SmallVec(ntuple(d -> Int64(G[i,1+d]), Val(D))), l),
                           l, grid.maxLevel, Val(D))
  end
  perm = sortperm(key)
  for i = 2:length(perm)
    key[perm[i]] > key[perm[i-1]] || error(
      "outputVTK: two of the gathered cells occupy the same place in the mesh, ",
      "so the ranks do not own disjoint sets of it")
  end
  # A name assigned twice is a box wherever a closure reads it, and this one is
  # read once per point, so the sorted block gets a name of its own.
  H      = G[perm, :]
  nc     = size(H, 1)
  sl, vl = _fieldViews(H, 1 + D, fields, vectorList)
  pushfirst!(sl, (var = view(H, :, 1), name = "level"))
  _writeBoxVtu(_masterFile(dirName, time, "vtu"), encoding, Tf, Val(D), nc,
               (i, j) -> leafVertex(grid, Int64(H[i,1]),
                                    ntuple(d -> Int64(H[i,1+d]), Val(D)), j),
               c -> true, Base.OneTo(nc), sl, vl)
  return
end

# One file or one piece, from whichever cell set the caller has. A function of
# its own so that each branch below hands over CONCRETE closures: a name
# assigned in two branches is a box wherever one is captured, and these are
# read once per point.
function _writeOctreeVtu(grid::OctreeGrid{D}, dirName, time, encoding, ::Type{Tf},
                         gathered::Bool, cells, levelOf, ijkOf, vertexOf, owned,
                         sl, vl) where {Tf,D}
  if gathered
    _writeGatheredVtu(grid, dirName, time, cells, levelOf, ijkOf, sl, vl, Tf, encoding)
  else
    _writeBoxVtu(_pieceFile(grid, dirName, time, "vtu"), encoding, Tf, Val(D),
                 length(cells), vertexOf, owned, cells, sl, vl)
    # Declare 'level' in the master as well as the pieces.
    _writePvtuMaster(grid, dirName, time, sl, vl, Tf)
  end
  return
end

function outputVTK(grid::OctreeGrid{D}, time, dirName, scalarList=[], vectorList=[];
                    encoding = :binary, precision = :double, collection = nothing,
                    timestep = time, decimate = nothing, single = nothing) where {D}
  Tf = _floatType(precision)
  _checkDecimation(grid, decimate)
  _checkPrecision(grid, Tf)                    # collective, and before any write

  gathered = _isGathered(grid, decimate, single)
  mkpath(dirName)

  if decimate === nothing
    cells = Int64[c for c = 1:grid.nCells if isOwned(grid, c)]
    _writeOctreeVtu(grid, dirName, time, encoding, Tf, gathered, cells,
                    i -> Int64(grid.cellLevel[cells[i]]),
                    i -> ntuple(d -> grid.cellIJK[cells[i],d], Val(D)),
                    (i, j) -> cellVertex(grid, cells[i], j),
                    c -> isOwned(grid, c), _withLevel(grid, scalarList), vectorList)
  else
    cap    = _cappedLeaves(grid, decimate, scalarList, vectorList)   # collective
    sl, vl = _restrictedLists(grid, cap, scalarList, vectorList)
    _writeOctreeVtu(grid, dirName, time, encoding, Tf, gathered,
                    Base.OneTo(length(cap.level)),
                    i -> cap.level[i], i -> _capIJK(cap, i, Val(D)),
                    (i, j) -> leafVertex(grid, cap.level[i], _capIJK(cap, i, Val(D)), j),
                    c -> true, sl, vl)
  end

  _addToSeries!(collection, grid, timestep,
                gathered ? _masterFile(dirName, time, "vtu") :
                           _viewFile(grid, dirName, time, "vtu"))
  return
end
