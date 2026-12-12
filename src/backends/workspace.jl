# Workspace: bump-allocated storage for large temporary fields.
# One flat block of memory is allocated once. A caller takes a mark, requests as
# many work arrays as it needs, and releases back to that mark when done:
#
#     m   = mark!(ws)
#     f   = alloc!(ws, nCells, nVars)
#     g   = alloc!(ws, nCells)
#     ...
#     release!(ws, m)
#
# Requests must be released in reverse order, last taken first, which is checked
# (mark / release! below). The array type is a parameter, so the whole data
# array can live on a device.

"""
    Workspace(n; T = Float64)
    Workspace(data::AbstractVector)

The arena a run takes its arrays from: the state, and every temporary of a
step, handed back at the end of the phase that used it. `n` is its size in
numbers of the float type `T`, which becomes the run's. A vector given instead,
`Workspace(CUDA.zeros(Float64, n))`, puts the run's arrays where it lives, on a
device. A run that needs more than the arena holds raises `Workspace
exhausted`, naming the request; a second-order flow run needs about
`65 * max(grid.nCells, grid.nFaces)`.
"""
mutable struct Workspace{T, AT<:AbstractVector{T}}
  data   :: AT
  cursor :: Int64   # elements currently handed out
  peak   :: Int64   # high-water mark, for sizing the data array
  depth  :: Int64   # number of marks taken but not yet released
end

# Initialise storage to zero.
Workspace(nElements::Integer; T=Float64) =
  Workspace{T,Vector{T}}(zeros(T, nElements), 0, 0, 0)

Workspace(data::AT) where {T, AT<:AbstractVector{T}} =
  Workspace{T,AT}(data, 0, 0, 0)

@inline function reserve!(ws::Workspace, n::Int)
  # Check capacity, advance the cursor and return the allocated range.
  n >= 0 ||
    error("Workspace request of ", n, " elements: a size must not be negative.")
  first = ws.cursor + 1
  last  = ws.cursor + n
  if last > length(ws.data)
    error("Workspace exhausted: requested ", n, " elements with ",
          length(ws.data) - ws.cursor, " left of ", length(ws.data),
          " total. Give Workspace(...) a larger size.")
  end
  ws.cursor = last
  ws.peak   = max(ws.peak, ws.cursor)
  return first : last
end

# How many elements the arena can still hand out.
@inline unusedLength(ws::Workspace) = length(ws.data) - ws.cursor

# Allocate one-, two- or three-dimensional views with concrete return types.
@inline alloc!(ws::Workspace, n::Integer) =
  view(ws.data, reserve!(ws, Int(n)))
@inline alloc!(ws::Workspace, n::Integer, m::Integer) =
  reshape(view(ws.data, reserve!(ws, Int(n)*Int(m))), Int(n), Int(m))
@inline alloc!(ws::Workspace, n::Integer, m::Integer, k::Integer) =
  reshape(view(ws.data, reserve!(ws, Int(n)*Int(m)*Int(k))), Int(n), Int(m), Int(k))

# Marks carry nesting depth and cursor; release order must remain LIFO.
struct WorkspaceMark
  cursor :: Int64
  depth  :: Int64
end

@inline function mark!(ws::Workspace)
  ws.depth += 1
  return WorkspaceMark(ws.cursor, ws.depth)
end

@inline function release!(ws::Workspace, m::WorkspaceMark)
  # Releasing anything but the innermost outstanding request is out of order.
  # This also catches release of the same mark twice.
  m.depth == ws.depth ||
    error("Workspace release! of the request taken at nesting depth ", m.depth,
          ", but ", ws.depth, " request(s) are outstanding: releases must be in ",
          "reverse order of the requests.")
  # Cannot fail while the depth matches, since allocation only moves the cursor
  # up; kept as a statement of the invariant.
  m.cursor <= ws.cursor ||
    error("Workspace release! to cursor ", m.cursor, " above the current ", ws.cursor)
  
  ws.cursor = m.cursor
  ws.depth  = m.depth - 1
  return
end

releaseAll!(ws::Workspace) = (ws.cursor = 0; ws.depth = 0; nothing)

function growWorkspace!(ws::Workspace, nElements::Integer)
  # Only allowed when nothing is allocated since the entire array is replaced.
  # 
  #
  # ws.peak measures what the previous grid actually needed, so a caller can size
  # the new array from a measurement instead of a guess.
  ws.depth == 0 && ws.cursor == 0 ||
    error("growWorkspace! with ", ws.cursor, " elements handed out over ",
          ws.depth, " outstanding request(s): the data array may only be resized ",
          "when nothing is allocated from it. If a solve! raised, this is what it ",
          "left behind on purpose -- releaseAll!(ws) clears it.")

  ws.data = similar(ws.data, Int(nElements))   # AT-generic: works for a device array too
  fill!(ws.data, zero(eltype(ws.data)))        # zero-filled, as the constructor is (change to undef?)
  ws.peak = 0
  return
end

function workspaceStat(ws::Workspace)
  println("in use:    ", ws.cursor)
  println("outstanding requests: ", ws.depth)
  println("peak:      ", ws.peak)
  println("capacity:  ", length(ws.data))
  println("data type: ", eltype(ws.data))
end

# Data allocation.

# 'zeros', but in the array type of 'A' rather than always a host 'Matrix', of
# its element type or of 'T'.
@inline zerosLike(A::AbstractArray, dims::Integer...) =
  fill!(similar(A, dims...), zero(eltype(A)))
@inline zerosLike(A::AbstractArray, ::Type{T}, dims::Integer...) where {T} =
  fill!(similar(A, T, dims...), zero(T))

# 'A' in the storage 'proto' is in, copying only where it is not already there.
# The regrid builds its new solution on the host whatever the backend
# is, so this is where it goes back.
@inline storeLike(proto::AbstractArray, A::AbstractArray) =
  typeof(A) === typeof(proto) ? A :
  copyto!(similar(proto, eltype(A), size(A)), A)

abstract type DataStruct{T} end

# U and V are the mutable solution fields.
mutable struct BasicDataStruct{T,AT,MT,C} <: DataStruct{T}
        U       :: MT                # Main data array
        V       :: MT                # Aux data array
  const ws      :: Workspace{T,AT}
  # What the marching scheme keeps between steps, from 'init(scheme, ...)'.
  const cache   :: C
end

# The workspace is not there to supply a type: it is the arena every 'advance!'
# allocates its face, slope, predictor and half-step arrays from, and 'data.ws'
# is what every solver routine is handed. It does also fix the storage, and that
# is why it fixes it rather than a separate argument doing so -- one object
# decides both the float type and where the memory lives, so
# 'Workspace(CUDA.zeros(Float64, n))' puts 'U', 'V' and every work array on the
# device with it and a regrid's replacement arrays follow.
function BasicDataStruct(nVar1, nVar2, n, cache; ws::Workspace{T,AT}) where {T,AT}
  # 'similar' of the workspace's own storage: undef contents, and the matrix
  # analogue of whatever vector type the caller handed the workspace.
  fresh(nv) = similar(ws.data, T, Int(n), Int(nv))
  U = fresh(nVar1)
  return BasicDataStruct{T,AT,typeof(U),typeof(cache)}(U, fresh(nVar2), ws, cache)
end

# The cache a step uses: the data's own when it was built for this step, and an
# error otherwise, since a typed cache cannot be replaced by another type.
# 'fits' is defined beside each cache that a step reads.
fits(cache, scheme, problem, grid, exec) = false

function schemeCache!(cache, scheme, problem, grid, exec)
  fits(cache, scheme, problem, grid, exec) ||
    error("the data's cache was not built for this step's scheme, problem, backend ",
          "and grid type: build the run with init(problem, scheme, grid; ...), ",
          "which builds the scheme's cache.")
  return cache
end


# What a marching scheme or a linear solver with nothing to keep between steps keeps.
struct NoCache end
