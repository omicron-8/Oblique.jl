# Execution backend for per-cell and per-face loops.

# The parallel design separates distribution, storage and execution:
#   distribution: where data lives and who owns it
#   storage: the array type holding the data
#   execution: how a loop is run
# A rank does not know whether a neighbour is threaded, and a kernel does not
# know whether the grid is partitioned.

"""
    SerialExec()

The backend that runs every loop in one thread, the default.
"""
struct SerialExec   <: ExecutionBackend end

"""
    ThreadedExec()

The backend that runs the loops on Julia's threads, `julia -t N`. Every
threaded loop writes disjoint cells or faces and no sum is threaded, so a run
gives the serial answer bit for bit at any thread count.
"""
struct ThreadedExec <: ExecutionBackend end

Base.show(io::IO, ::SerialExec)   = print(io, "SerialExec()")
Base.show(io::IO, ::ThreadedExec) = print(io, "ThreadedExec()")

# Chunking.

const CHUNK_MIN_CELLS = 128   # do not split a range shorter than this
const CHUNK_MAX       = 256   # nor into more pieces than this

@inline nChunks(::SerialExec, n::Integer) = 1

@inline function nChunks(::ThreadedExec, n::Integer)
  n <= CHUNK_MIN_CELLS && return 1
  return Int(min(cld(n, CHUNK_MIN_CELLS), CHUNK_MAX))
end

# How many chunks a REDUCTION of values of type 'T' splits into, which is not
# the same question as how many a work loop does. A chunked loop's cost per
# chunk is a scratch slice, so more chunks is more parallelism; a reduction's is
# a partial to be combined in a fixed order, on a device first within its group
# and then on the host, so more chunks is more serial work unless the group
# combines them. The two are the same number on every host backend and are not
# on a device, which is the only one where either pressure is large enough to
# measure, and where the value's size decides whether its group can.
@inline nReduceChunks(exec::ExecutionBackend, n::Integer, ::Type) = nChunks(exec, n)

# The items a reduction whose chunks each hold scratch reduces over, item i
# covering 'chunkBounds(n, items, i)' of its n values: a host's are the values
# themselves, and a device bounds them so the scratch stays small however many
# chunks a reduction may otherwise have.
@inline scratchReduceItems(::ExecutionBackend, n::Integer) = Int(n)

@inline function chunkBounds(n::Integer, nch::Integer, i::Integer)
  # Bounds of chunk i when n values are divided into nch chunks.
  lo = div((i - 1) * n, nch) + 1
  hi = div(i * n, nch)
  return lo, hi
end

# Loop forms.

# Write-disjoint loop. The body is called once per index and shares no state
# with other iterations.

@inline function forEachCell(kernel, ::SerialExec, range)
  for c in range
    @inline kernel(c)
  end
  return
end

function forEachCell(kernel, ::ThreadedExec, range)
  Threads.@threads for c in range
    @inline kernel(c)
  end
  return
end

# Chunked loop for bodies that need scratch space. The body is called with
# '(lo, hi, ichunk)': the chunk INDEX is what lets a caller allocate its scratch
# once, outside the loop, and give each chunk a slice -- which is the only form
# of chunk-private memory a device can be given, since an arena allocation is
# host control flow and a heap allocation inside the body is not admissible in
# a kernel at all.
#
# A caller whose scratch is sized for a chunk count of its own, 'scratchChunks'
# say, passes it as 'nch', and the loop runs that many chunks.
@inline forEachChunk(kernel::F, exec::ExecutionBackend, n::Integer) where {F} =
  forEachChunk(kernel, exec, n, nChunks(exec, n))

@inline function forEachChunk(kernel, ::SerialExec, n::Integer, nch::Integer)
  n < 1 && return
  nch == 1 && return kernel(1, Int(n), 1)
  for i = 1:nch
    lo, hi = chunkBounds(n, nch, i)
    hi >= lo && kernel(lo, hi, i)
  end
  return
end

function forEachChunk(kernel, ::ThreadedExec, n::Integer, nch::Integer)
  nch == 1 && return forEachChunk(kernel, SerialExec(), n, 1)
  pullChunks(nch) do i
    lo, hi = chunkBounds(n, nch, i)
    hi >= lo && kernel(lo, hi, i)
  end
  return
end

# How many chunks a chunked loop over 'n' elements runs in when each chunk takes
# 'per' numbers of scratch and 'room' numbers are free in the arena. A host's
# chunks are its threads' share, whatever the room; a device spreads costly
# elements over more work items where the room allows.
@inline scratchChunks(exec::ExecutionBackend, n::Integer, per::Integer, room::Integer) = nChunks(exec, n)

# Each thread takes the chunks of its own block in order, the block
# 'Threads.@threads' would hand it, and then the chunks still untaken in the
# others', so a chunk that costs more than the rest, as a hot cell's chemistry
# does, holds up one thread and not the block it lies in, while a loop of even
# work keeps each thread on the cells it had in the loop before. Which thread
# runs a chunk changes nothing a chunk computes.
function pullChunks(body, nch::Integer)
  nt = min(Threads.nthreads(), nch)
  next = [Threads.Atomic{Int}(chunkBounds(nch, nt, b)[1]) for b = 1:nt]
  @sync for t = 1:nt
    Threads.@spawn for k = 0:nt-1
      b = mod1(t + k, nt)
      last = chunkBounds(nch, nt, b)[2]
      while true
        i = Threads.atomic_add!(next[b], 1)
        i > last && break
        body(i)
      end
    end
  end
  return
end

# Reduction with one partial result per chunk, combined in a fixed order rather
# than completion order: in chunk order on the host, and on a device by a tree
# within each group of chunks and then the groups in order, so 'combine' runs
# in a kernel too. The body is called with '(lo, hi, ichunk)', the same
# three arguments 'forEachChunk' passes and for the same reason: a reduction
# whose body also needs scratch space slices it by the chunk index, and the
# alternative is a heap allocation inside the body, which is not admissible in a
# kernel. Every chunked form therefore says the same thing about its body.
@inline function reduceChunks(kernel, combine, init, ::SerialExec, n::Integer)
  n < 1 && return init
  return combine(init, kernel(1, Int(n), 1))
end

function reduceChunks(kernel, combine, init, exec::ThreadedExec, n::Integer)
  n < 1 && return init
  nch = nReduceChunks(exec, n, typeof(init))
  nch == 1 && return combine(init, kernel(1, Int(n), 1))

  partial = Vector{typeof(init)}(undef, nch)
  pullChunks(nch) do i
    lo, hi = chunkBounds(n, nch, i)
    partial[i] = hi >= lo ? kernel(lo, hi, i) : init
  end

  acc = init
  for i = 1:nch
    acc = combine(acc, partial[i])
  end
  return acc
end

# Whether a backend runs its loops on a device, which a run checks it can follow
# at its start ('checkDeviceGrid'). A host backend's loops read the host's mesh.
@inline runsOnDevice(::ExecutionBackend) = false

# The backend a loop falls back to where its body may not run in parallel. It
# is a function rather than a constant so that a wrapping backend keeps its
# wrapper.
serialFallback(::ExecutionBackend) = SerialExec()

@inline nThreads(::SerialExec)   = 1
@inline nThreads(::ThreadedExec) = Threads.nthreads()

# How a chunked loop's scratch is laid out: each chunk's numbers together on a
# host, where a thread keeps to its own cache lines, and the chunks' numbers
# side by side on a device, the chunk index fastest, where the threads of a
# warp reading the same entry of their chunks read one stretch of memory
# rather than one each.
abstract type ScratchLayout end
struct ChunkColumns <: ScratchLayout end
struct ChunkRows    <: ScratchLayout end

@inline scratchLayout(exec::ExecutionBackend) = runsOnDevice(exec) ? ChunkRows() : ChunkColumns()

# Whether a loop over 'n' cells of 'width' columns, which cost unlike amounts,
# visits them by their cost: a device's warp waits for its slowest thread, so
# its threads should hold cells alike, where a host's threads take their
# chunks as they come free.
@inline ordersByCost(exec::ExecutionBackend, n::Integer, width::Integer) = false

# A block of 'per' numbers for each of 'nch' chunks, and chunk i's.
@inline chunkScratch!(ws, ::ChunkColumns, per, nch) = alloc!(ws, per, nch)
@inline chunkScratch!(ws, ::ChunkRows, per, nch)    = alloc!(ws, nch, per)
@inline chunkSlice(scratch, ::ChunkColumns, i) = view(scratch, :, i)
@inline chunkSlice(scratch, ::ChunkRows, i)    = view(scratch, i, :)

"""
    GPUExec(backend; groupsize = 256)

The backend that runs every loop as a KernelAbstractions kernel on `backend`,
`CUDABackend()` say, or `KernelAbstractions.CPU()`, which runs the device code
on the host and gives the serial digits. Available once KernelAbstractions.jl
is loaded (`using KernelAbstractions`). Give the run a workspace on the device;
`init` binds the backend to the grid's device copy of the mesh. A device's
compiler fuses a multiply and an add where the host rounds twice, so a run
agrees with the serial one to a few units in the last place. A host solver,
`DirectLU`, `BlockLU` or `GaussSeidel`, and a `GhostCellWall`, are refused by
name.
"""
struct GPUExec{B,R,GS} <: ExecutionBackend
  backend   :: B
  groupsize :: Val{GS}
  device    :: R            # the grid's device copy, kept at its type, once bound
end

function GPUExec(backend; groupsize = 256)
  Base.get_extension(Oblique, :ObliqueKAExt) === nothing &&
    error("GPUExec needs KernelAbstractions.jl; load it with `using KernelAbstractions` first.")
  return GPUExec(backend, Val(Int(groupsize)), nothing)
end

Base.show(io::IO, e::GPUExec) = print(io, "GPUExec(", e.backend, ")")

# Rebuilding a struct over different containers.
#
# The grid views take their container types as PARAMETERS so that other storage
# substitutes with no accessor rewritten; this is what substitutes them, and it is
# generic because nothing about it is a device's business.

# Rebuilding means naming the new type, and a view's parameters are not all
# containers: a dimension and a float type are in there too. So the fields are
# converted first and each parameter is then looked up among the type CHANGES
# they produced -- which is what makes 'NTuple{3,TM}' substitute 'TM', where
# matching a parameter against field types alone would miss it and Julia would
# silently CONVERT the device array back to a host one.
#
# That lookup reads the two lists of field TYPES and nothing else, so it belongs
# to the type pair rather than to the call: 'adaptedType' is generated once per
# pair and is a constant thereafter. It is on the LAUNCH path, since
# 'Adapt.adapt_structure' runs at every launch, where doing it by reflection costs
# 5.9 us a grid view.
#
# Both tuples are built by 'ntuple' over a 'Val': 'map' over a tuple of more
# than 32 elements goes through a 'Vector{Any}', and a mesh can have more fields
# than that.
@inline function rebuildAdapted(f, x::T) where {T}
  old    = ntuple(i -> getfield(x, i), Val(fieldcount(T)))
  fields = ntuple(i -> f(old[i]), Val(fieldcount(T)))
  return adaptedType(T, typeof(old), typeof(fields))(fields...)
end

function recordChange!(seen, O, N)
  if O <: Tuple && N <: Tuple
    for i in eachindex(O.parameters)
      recordChange!(seen, O.parameters[i], N.parameters[i])
    end
    # A parameter may be the tuple itself, as a box's axes are.
    O === N || (seen[O] = N)
    return
  end
  O === N && return
  seen[O] = N
  return
end

@generated function adaptedType(::Type{T}, ::Type{O}, ::Type{N}) where {T,O,N}
  seen = IdDict{Any,Any}()
  for i in eachindex(O.parameters)
    recordChange!(seen, O.parameters[i], N.parameters[i])
  end
  params = map(p -> get(seen, p, p), T.parameters)
  return :($(Base.typename(T).wrapper{params...}))
end

# A stand-in for a device, so that "is this array ACTUALLY where the kernels
# run?" becomes a question this machine can answer.
#
# KernelAbstractions' CPU backend cannot ask it: its array type IS the host's,
# so a host array captured by a kernel is not a mistake there at all -- which is
# how four of them reached a GH200 one at a time. 'MirrorArray' is the storage
# counterpart of 'LoopbackComm': ordinary memory wearing a type that is not an
# 'Array', so anything a body captured from the host side is visible by its TYPE
# alone. The admissibility gate asks whether a device COULD hold a capture;
# this asks whether it DOES.

struct MirrorArray{T,N} <: AbstractArray{T,N}
  a :: Array{T,N}
end

# The structs a launch rebuilds around device storage. A device takes a
# struct holding containers only if the launch replaces its host handles with
# device ones, which it does for these and for tuples, closures and arrays;
# any other such struct reaches the device holding host handles, and is not a
# kernel argument. Each registers where it is defined ('launchConverted!'),
# the device backend gives every one its conversion ('ext/ObliqueKAExt.jl'), and
# 'CheckedExec' refuses a capture of any other ('capturePath').
const LAUNCH_CONVERTED = Any[]
launchConverted!(T) = (push!(LAUNCH_CONVERTED, T); T)
isLaunchConverted(@nospecialize(T)) = any(W -> T <: W, LAUNCH_CONVERTED)

launchConverted!(MirrorArray)
launchConverted!(CSRList)

Base.size(m::MirrorArray) = size(m.a)
Base.IndexStyle(::Type{<:MirrorArray}) = IndexLinear()
@inline Base.getindex(m::MirrorArray, i::Int) = m.a[i]
@inline Base.setindex!(m::MirrorArray, v, i::Int) = (m.a[i] = v)
Base.similar(m::MirrorArray, ::Type{T}, dims::Dims) where {T} =
  MirrorArray(similar(m.a, T, dims))

mirrorAdapt(x) =
  isbits(x)           ? x :
  x isa AbstractArray ? MirrorArray(collect(x)) :
  x isa Tuple         ? map(mirrorAdapt, x) :
                        rebuildAdapted(mirrorAdapt, x)

# Which side of the split an array is really on. A view or a reshape is
# whichever its parent is, which is what the arena hands a loop.
hostBacked(::Array)        = true
hostBacked(::MirrorArray)  = false
function hostBacked(x::AbstractArray)
  p = parent(x)
  p === x && return false
  return hostBacked(p)
end

struct MirrorReport
  seen :: Set{String}
  host :: Vector{String}
end

MirrorReport() = MirrorReport(Set{String}(), String[])

# The mesh in a backend's own storage: whose storage it is ('owner'), the
# 'adapt' that put it there ('mirrorAdapt' for the stand-in, a device allocation
# and copy for a real one), the host mesh it was made from, the copy, and the
# copy's launch form, which is what a loop captures. Everything a loop reads is in the mesh -- the boundary
# patches, the halo lists and the redistribution's neighbourhoods included -- so
# the copy is the whole of what a device holds.
#
# A launch converts every container its kernel captures into the form a kernel
# argument takes, and for a device array that is host work: a lock and a stream
# record, about 0.8 us an array, and a loop captures the whole mesh. So 'launch'
# converts the copy once, here, and a launch finds nothing left to convert. The
# copy is kept beside it because it owns the storage the launch form points into.
#
# The domain holds it, in 'grid.device'. A backend names only where it runs;
# 'bindDevice' gives it the grid's copy at its concrete type, because 'gridView'
# is called above every hot loop and an abstract answer there would cost the
# loop its inference. A run binds its backend once, at 'init'. A regrid or an
# embedding replaces the domain's mesh, and the copy is remade the next time a
# loop asks for it, which is what keying it on the mesh's identity means.
#
# It also keeps what the backend reuses between its loops, a reduction's
# partials and their host copy, keyed by what they hold, so that a loop form
# allocates nothing a call; they belong to no mesh and outlive a regrid.
mutable struct DeviceMesh{O,A,L,H,S,M}
  const owner   :: O
  adapt         :: A
  launch        :: L
  source        :: H
  stored        :: S
  mesh          :: M
  const buffers :: Dict{Any,Any}
end

function DeviceMesh(owner, adapt, launch, grid)
  stored = adapt(grid.mesh)
  return DeviceMesh(owner, adapt, launch, grid.mesh, stored, launch(stored), Dict{Any,Any}())
end

# What a loop asks for at every call and can reuse, kept under 'key' by a backend
# bound to a device copy and made again by 'make()' where none is kept or
# 'fits(kept)' is false. A backend that keeps no copy makes it at every call.
keptFor(make, fits, exec::ExecutionBackend, key) = make()
keptFor(make, fits, exec::GPUExec{<:Any,<:DeviceMesh}, key) = keptFor(make, fits, exec.device, key)

# Whether a backend keeps what 'keptFor' makes from one call to the next: a
# loop whose answer outlives the arena asks before it makes one, since one
# that is not kept is made at every call.
@inline keepsBuffers(::ExecutionBackend)              = false
@inline keepsBuffers(::GPUExec{<:Any,<:DeviceMesh}) = true

function keptFor(make, fits, device::DeviceMesh, key)
  kept = get(device.buffers, key, nothing)
  if kept === nothing || !fits(kept)
    kept = make()
    device.buffers[key] = kept
  end
  return kept
end

# Give the grid a device copy, and hand it back.
attachDevice!(grid, owner, adapt, launch = identity) =
  (grid.device = DeviceMesh(owner, adapt, launch, grid))

# The grid's copy in this owner's storage, made if the grid holds none or holds
# another owner's. A copy is a transfer of every array the mesh holds, so a grid
# keeps one and every backend of the same storage shares it.
function deviceFor(grid, owner, adapt, launch = identity)
  d = grid.device
  d !== nothing && d.owner == owner && return d
  return attachDevice!(grid, owner, adapt, launch)
end

# A backend for a run on 'grid'. A host backend reads the host's mesh and is its
# own answer; a backend that keeps a copy of the mesh is given the grid's.
bindDevice(exec::ExecutionBackend, grid) = exec

@inline function deviceMesh(grid, c::DeviceMesh)
  c.source === grid.mesh && return c.mesh
  return refreshDevice!(c, grid.mesh)
end

# The shape may not change: every container is a type parameter, so a copy of
# another type would need a different backend around it.
@noinline function refreshDevice!(c::DeviceMesh{O,A,L,H,S,M}, host) where {O,A,L,H,S,M}
  stored = c.adapt(host)
  new    = c.launch(stored)
  stored isa S && new isa M ||
    error("the mesh changed the type of its device copy (", M, " became ",
          typeof(new), ").")
  c.source = host
  c.stored = stored
  c.mesh   = new
  return new
end

# Put an array where this backend's kernels can read it. A host backend reads
# the host's arrays, so this is inert for every one of them; the two that keep
# a copy of the mesh adapt through the adaptor that copy carries. Setup code -- a caller stores
# the answer and the loops read that.
@inline deviceStore(::ExecutionBackend, A) = A

# Wait for everything this backend has queued. The rule is that the host waits
# where the HOST reads, and the host reads once a step through
# 'reduceChunks'; this is the one place something that is neither the host nor
# this backend reads what a kernel wrote -- MPI, handed a device pointer, with
# no knowledge of the stream the pack kernel is queued on. Inert for every host
# backend, whose loop forms have already run by the time they return.

# Where a SUM may run. Float addition is not associative, so chunking one
# changes its value -- and the guarantee is that a threaded run reproduces a
# serial one bit for bit, which forbids chunking a sum on the host however many
# lanes are idle. A device has no choice, its arrays not being addressable one
# element at a time, so it chunks and the one row that depends on a sum is held
# to a tolerance instead of bit-identity. A 'max' needs none of this: it
# is exact and associative, so it goes through the ordinary backend.
@inline deviceSync(::ExecutionBackend) = nothing

@inline sumExec(::ExecutionBackend) = SerialExec()



struct MirrorExec{R} <: ExecutionBackend
  device :: R                  # the grid's device copy, kept at its type, once bound
  report :: MirrorReport
end

struct MirrorOwner end

# The backend, unbound: the grid is the run's to bind.
MirrorExec() = MirrorExec(nothing, MirrorReport())

# The report is the backend's and outlives the binding, so what a run records
# is read from the backend the driver made.
bindDevice(e::MirrorExec, grid) =
  MirrorExec(deviceFor(grid, MirrorOwner(), mirrorAdapt), e.report)

# An arena on the stand-in's storage, which is what a driver's 'Workspace' has
# to be for the solution to live there too.
mirrorArena(n::Integer) = MirrorArray(zeros(Float64, Int(n)))

Base.show(io::IO, ::MirrorExec) = print(io, "MirrorExec()")

@inline nThreads(::MirrorExec)            = 1
@inline nChunks(::MirrorExec, n::Integer) = 1
serialFallback(e::MirrorExec)             = e

# The stand-in reduces serially like any host backend, and answering with itself
# is what keeps a body's storage inspected.
@inline sumExec(e::MirrorExec) = e

@inline deviceStore(::MirrorExec{Nothing}, A) = A
@inline deviceStore(e::MirrorExec, A) = e.device.adapt(A)
keptFor(make, fits, e::MirrorExec{<:DeviceMesh}, key) = keptFor(make, fits, e.device, key)
@inline keepsBuffers(::MirrorExec{<:DeviceMesh}) = true

@inline gridView(grid, ::MirrorExec{Nothing}) = gridView(grid)
@inline gridView(grid, e::MirrorExec)         = deviceMesh(grid, e.device)

# Every array a body captured, at any depth, and where it really lives. The
# backend itself is skipped: it is what LAUNCHED the loop, not something the
# body reads.
function scanStorage!(rep::MirrorReport, site, path, @nospecialize(x), depth)
  depth > 8 && return
  x isa ExecutionBackend && return
  if x isa AbstractArray
    isbits(x) && return                       # a 'SmallVec' is not storage
    hostBacked(x) && push!(rep.host, string(site, "  ", path, " :: ", typeof(x)))
    return
  end
  if x isa Tuple
    for i in eachindex(x)
      scanStorage!(rep, site, string(path, "[", i, "]"), x[i], depth + 1)
    end
    return
  end
  (isbits(x) || x === nothing) && return
  T = typeof(x)
  isstructtype(T) || return
  for n in fieldnames(T)
    isdefined(x, n) || continue
    scanStorage!(rep, site, string(path, ".", n), getfield(x, n), depth + 1)
  end
  return
end

function inspectStorage!(rep::MirrorReport, @nospecialize(kernel))
  site = kernelSite(kernel)
  site in rep.seen && return
  push!(rep.seen, site)
  scanStorage!(rep, site, "", kernel, 0)
  return
end

function forEachCell(kernel::F, exec::MirrorExec, range) where {F}
  inspectStorage!(exec.report, kernel)
  forEachCell(kernel, SerialExec(), range)
  return
end

function forEachChunk(kernel::F, exec::MirrorExec, n::Integer, nch::Integer) where {F}
  inspectStorage!(exec.report, kernel)
  forEachChunk(kernel, SerialExec(), n, nch)
  return
end

function reduceChunks(kernel::F, combine::C, init, exec::MirrorExec, n::Integer) where {F,C}
  inspectStorage!(exec.report, kernel)
  return reduceChunks(kernel, combine, init, SerialExec(), n)
end

onHost(rep::MirrorReport) = sort(unique(rep.host))

# Kernel admissibility.
#
# KernelAbstractions' CPU backend compiles ordinary Julia, so it proves that the
# loop forms COMPOSE and cannot prove that a body is admissible on a device. The
# three properties a device compiler requires are checkable here: a body must
# capture only what a device can hold, dispatch statically, and allocate
# nothing. 'CheckedExec' wraps another backend, records those three facts for
# every body handed to it and then runs the loop through the inner backend, so a
# solve reports on its own closures rather than on copies of them. It records a
# fourth, which a device accepts but runs slowly: a body that widens a float,
# which on a Float32 state is Float64 arithmetic.

struct KernelReport
  sites     :: Dict{Any,String}       # (body type, argument types) -> source location
  captures  :: Vector{String}
  dispatch  :: Vector{String}
  values    :: Vector{String}         # runtime values a device cannot hold
  widened   :: Vector{String}         # floats converted to a wider type
  allocated :: Dict{String,Int64}     # the SMALLEST a body was seen to allocate
end

KernelReport() = KernelReport(Dict{Any,String}(), String[], String[], String[], String[],
                              Dict{String,Int64}())

struct CheckedExec{E<:ExecutionBackend} <: ExecutionBackend
  inner  :: E
  report :: KernelReport
end

CheckedExec(inner::ExecutionBackend = SerialExec()) = CheckedExec(inner, KernelReport())

Base.show(io::IO, e::CheckedExec) = print(io, "CheckedExec(", e.inner, ")")

@inline nThreads(e::CheckedExec)                  = nThreads(e.inner)
@inline nChunks(e::CheckedExec, n::Integer)       = nChunks(e.inner, n)
@inline nReduceChunks(e::CheckedExec, n::Integer, ::Type{T}) where {T} = nReduceChunks(e.inner, n, T)
@inline scratchReduceItems(e::CheckedExec, n::Integer) = scratchReduceItems(e.inner, n)
@inline scratchLayout(e::CheckedExec)             = scratchLayout(e.inner)
@inline ordersByCost(e::CheckedExec, n::Integer, width::Integer) = ordersByCost(e.inner, n, width)
@inline scratchChunks(e::CheckedExec, n::Integer, per::Integer, room::Integer) = scratchChunks(e.inner, n, per, room)
keptFor(make, fits, e::CheckedExec, key)    = keptFor(make, fits, e.inner, key)
@inline keepsBuffers(e::CheckedExec)        = keepsBuffers(e.inner)
serialFallback(e::CheckedExec)              = CheckedExec(serialFallback(e.inner), e.report)
bindDevice(e::CheckedExec, grid)            = CheckedExec(bindDevice(e.inner, grid), e.report)

# A field that can hold only one value is a compile-time constant rather than a
# runtime value, because a kernel is specialised on its body's type. A SINGLETON
# is that and is also 'isbits'. A 'Type{T}' is not: the rule a device compiler
# applies is that the whole kernel argument must be 'isbitstype', and one 'Type'
# field anywhere inside is enough to lose that.
isConstantCapture(@nospecialize(T)) = Base.issingletontype(T)

# What a kernel may capture, and WHERE it goes wrong: the answer is a dotted
# path to the first field a device could not hold, because the type of a
# captured problem or grid is far too large to read. 'deviceTransferable' is
# the same question asked of a grid's own fields; it stays separate because the
# device-view tests are written against it, and its answer for a 'Function' or a
# 'Symbol' is the right one there and the wrong one here.
function capturePath(@nospecialize(T), seen = Base.IdSet{Any}())
  T in seen && return nothing
  isConstantCapture(T) && return nothing
  isconcretetype(T) || return string(" :: ", T)
  isbitstype(T) && return nothing
  T <: AbstractArray && return isbitstype(eltype(T)) ? nothing : string(" :: ", T)
  (T === Symbol || T === String || T <: Module) && return string(" :: ", T)
  isstructtype(T) || return string(" :: ", T)
  # A MUTABLE struct is a heap reference whatever it holds, so no substitution of
  # its fields can make it a kernel argument -- the recursion below is for an
  # immutable struct whose CONTAINERS a device version replaces. Checked after
  # the array branch, an 'Array' being mutable itself.
  ismutabletype(T) && return string(" :: ", T, ", which is mutable")
  hard = hardCodedContainer(T)
  hard === nothing || return hard
  push!(seen, T)
  for (name, F) in zip(fieldnames(T), fieldtypes(T))
    path = capturePath(F, seen)
    path === nothing || return string(".", name, path)
  end
  # Its containers can be device storage; whether the launch puts them there is
  # whether it rebuilds the struct.
  T <: Tuple || T <: NamedTuple || T <: Function || isLaunchConverted(T) ||
    return string(" :: ", T, ", a struct of containers the launch does not convert")
  return nothing
end

# A host container written into a struct's OWN field type, which 'capturePath''s
# recursion over the fields would otherwise accept. That recursion is right for a
# struct whose containers are type PARAMETERS, as the views' are, so that device
# storage substitutes with no accessor rewritten; and wrong for one that names
# 'Vector{Float64}' in the field, because nothing can substitute that and the
# struct will reach a launch holding host memory. The rule, checkable: a field
# declared as a parameter can be replaced, a field declared as a container cannot.
function hardCodedContainer(@nospecialize(T))
  T <: Tuple && return nothing            # a tuple's fields ARE its parameters
  W = Base.unwrap_unionall(T.name.wrapper)
  W isa DataType && fieldcount(W) == fieldcount(T) || return nothing
  for (i, name) in enumerate(fieldnames(T))
    fieldtype(W, i) isa TypeVar && continue
    F = fieldtype(T, i)
    F <: AbstractArray && !isbitstype(F) &&
      return string(".", name, " :: ", F, ", a container the struct names itself")
  end
  return nothing
end

# The source location of a loop body, which is the only useful name a closure
# has; with the argument types, of the method they call, which names a
# function of many methods, as a reduction's 'combine' may be, by the one used.
function kernelSite(@nospecialize(kernel))
  ms = collect(methods(kernel))
  isempty(ms) && return string(nameof(typeof(kernel)))
  return string(basename(String(ms[1].file)), ":", ms[1].line)
end

function kernelSite(@nospecialize(kernel), @nospecialize(argtypes))
  hasmethod(kernel, Tuple{argtypes...}) || return kernelSite(kernel)
  m = which(kernel, Tuple{argtypes...})
  return string(basename(String(m.file)), ":", m.line)
end

# In optimised IR a resolved call is an ':invoke'. What is left as a ':call' is
# a builtin, an intrinsic, or a dispatch the compiler could not resolve -- and
# the callee is often the builtin itself rather than a 'GlobalRef' naming it.
function builtinCall(@nospecialize(callee))
  if callee isa GlobalRef
    isdefined(callee.mod, callee.name) || return false
    callee = getglobal(callee.mod, callee.name)
  end
  return callee isa Core.Builtin || callee isa Core.IntrinsicFunction
end

# Inspect a body the first time it is seen and return its site. 'seen' is keyed
# on the argument types as well, a body reached with two signatures being two
# kernels. The backend that launched the loop seeds the capture recursion: a
# body may reach it through what it captures and does not read it.
function inspectKernel!(exec::CheckedExec, @nospecialize(kernel), @nospecialize(argtypes))
  rep = exec.report
  key = (typeof(kernel), argtypes)
  site = get(rep.sites, key, "")
  isempty(site) || return site

  site = kernelSite(kernel, argtypes)
  rep.sites[key] = site

  T = typeof(kernel)
  for (name, F) in zip(fieldnames(T), fieldtypes(T))
    path = capturePath(F, Base.IdSet{Any}(Any[typeof(exec)]))
    path === nothing && continue
    push!(rep.captures, string(site, "  captures ", name, path))
  end

  for (ci, _) in Base.code_typed(kernel, argtypes; optimize = true)
    for st in ci.code
      st isa Expr && st.head === :call || continue
      builtinCall(st.args[1]) && continue
      push!(rep.dispatch, string(site, "  ", st))
    end
    # A value the body computes, not only one it captured. A 'Symbol' decided at
    # run time is a pointer into the host runtime; so is a 'String'. Neither is
    # a capture and neither is a dynamic call, so nothing else here would see
    # them -- and a device compiler refuses both.
    # A float widened: what the mesh, a condition or a constant holds is
    # converted to the state's type where it meets the state, never the state
    # to theirs.
    for st in ci.code
      st isa Expr && st.head === :call && isWidening(st.args[1]) || continue
      push!(rep.widened, string(site, "  ", st))
    end
    ci.ssavaluetypes isa Vector || continue
    for t in ci.ssavaluetypes
      t === Symbol || t === String || continue
      push!(rep.values, string(site, "  computes a ", t))
    end
  end
  return site
end

isWidening(callee) = callee === Core.Intrinsics.fpext ||
                     (callee isa GlobalRef && callee.name === :fpext)

# The smallest a body was seen to allocate, not the total: the first call of a
# loop compiles it, and what a kernel has to be free of is allocation in the
# steady state.
function recordBytes!(rep::KernelReport, site::String, bytes::Integer)
  b = Int64(bytes)
  rep.allocated[site] = min(get(rep.allocated, site, b), b)
  return
end

# 'where {F}' is not decoration. Julia does not specialise on an argument of
# function type that the method never calls, and these three only forward it --
# so without it the inner call is generic and the loop allocates per iteration.
function forEachCell(kernel::F, exec::CheckedExec, range) where {F}
  site   = inspectKernel!(exec, kernel, (eltype(range),))
  before = Base.gc_bytes()
  forEachCell(kernel, exec.inner, range)
  recordBytes!(exec.report, site, Base.gc_bytes() - before)
  return
end

function forEachChunk(kernel::F, exec::CheckedExec, n::Integer, nch::Integer) where {F}
  site   = inspectKernel!(exec, kernel, (Int, Int, Int))
  before = Base.gc_bytes()
  forEachChunk(kernel, exec.inner, n, nch)
  recordBytes!(exec.report, site, Base.gc_bytes() - before)
  return
end

function reduceChunks(kernel::F, combine::C, init, exec::CheckedExec, n::Integer) where {F,C}
  site   = inspectKernel!(exec, kernel, (Int, Int, Int))
  inspectKernel!(exec, combine, (typeof(init), typeof(init)))
  before = Base.gc_bytes()
  out    = reduceChunks(kernel, combine, init, exec.inner, n)
  recordBytes!(exec.report, site, Base.gc_bytes() - before)
  return out
end

nKernels(rep::KernelReport) = length(rep.sites)

allocatingKernels(rep::KernelReport) = sort([s for (s, b) in rep.allocated if b > 0])

admissible(rep::KernelReport) =
  isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values) &&
  isempty(allocatingKernels(rep))

function reportKernels(rep::KernelReport; io = stdout)
  println(io, nKernels(rep), " loop bodies inspected")
  for (title, list) in (("captures a device cannot hold", sort(unique(rep.captures))),
                        ("calls the compiler could not resolve", sort(unique(rep.dispatch))),
                        ("values a device cannot hold", sort(unique(rep.values))),
                        ("floats widened", sort(unique(rep.widened))))
    isempty(list) && continue
    println(io, "  ", length(list), " ", title, ":")
    for e in list; println(io, "    ", e); end
  end
  alloc = allocatingKernels(rep)
  if !isempty(alloc)
    println(io, "  ", length(alloc), " bodies allocate:")
    for s in alloc; println(io, "    ", rep.allocated[s], " B  ", s); end
  end
  admissible(rep) && println(io, "  admissible")
  return rep
end
