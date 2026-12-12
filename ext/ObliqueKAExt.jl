# KernelAbstractions execution backend extension, loaded automatically when a
# driver runs 'using KernelAbstractions'.
#
# '@kernel' appears here and nowhere else: the three loop forms take the loop
# body as a specialised closure argument, keeping the core dependency-free.
# Oblique names no vendor package; the driver constructs its backend
# ('CUDABackend()', 'ROCBackend()', 'KernelAbstractions.CPU()') and passes it
# to 'Oblique.GPUExec'.
module ObliqueKAExt

using Oblique, KernelAbstractions

const Adapt = KernelAbstractions.Adapt

@inline staticGroup(::Oblique.GPUExec{B,R,GS}) where {B,R,GS} =
  KernelAbstractions.StaticSize{(GS,)}()

const DYNAMIC_RANGE = KernelAbstractions.DynamicSize()

Oblique.bindDevice(e::Oblique.GPUExec, grid) =
  Oblique.GPUExec(e.backend, e.groupsize,
                  Oblique.deviceFor(grid, DeviceStorage(e.backend), deviceAdaptor(e.backend),
                                    launchAdaptor(e.backend)))

deviceAdaptor(backend) = (x -> deviceAdapt(DeviceStorage(backend), x))

launchAdaptor(backend) =
  (x -> KernelAbstractions.argconvert(
          _cellKernel(backend, KernelAbstractions.StaticSize{(1,)}(), DYNAMIC_RANGE), x))

@inline Oblique.nThreads(::Oblique.GPUExec) = 1

const GPU_CHUNK_CELLS  = 8          # elements per work item in a chunked loop
const GPU_CHUNK_MAX    = 1 << 22
const GPU_ORDER_WEIGHT = 1 << 21    # the fewest cells times columns a loop of unlike costs visits by cost
const GPU_REDUCE_CELLS = 64         # ...in a reduction whose chunks' results come back
const GPU_REDUCE_MAX   = 1 << 22    # the most chunks a reduction its groups combine has
const GPU_RETURN_MAX   = 1 << 16    # ...one whose chunks' results come back, or that holds scratch a chunk
const GPU_LOCAL_BYTES  = 1 << 14    # the most a group's reduction holds in local memory

@inline Oblique.nChunks(::Oblique.GPUExec, n::Integer) =
  Int(clamp(cld(n, GPU_CHUNK_CELLS), 1, GPU_CHUNK_MAX))

# A value its group combines takes one element a work item, its partials one
# a group; one too large for that comes back one a chunk, so its chunks are
# fewer. On a GH200 the least-squares gradient and the time step at 64 cells a
# work item were 0.77 of a 1.45 ms step on 324 cells and 2.45 of 3.23 ms on
# 262 144 (2026-12-10); capped at 65 536 work items, the eleven reductions of
# a step on 733 320 cells took 52 ms where a quarter of the cells took 8.
@inline function Oblique.nReduceChunks(::Oblique.GPUExec{B,R,GS}, n::Integer, ::Type{T}) where {B,R,GS,T}
  groupReduces(T, GS) && return Int(clamp(n, 1, GPU_REDUCE_MAX))
  return Int(clamp(cld(n, GPU_REDUCE_CELLS), 1, GPU_RETURN_MAX))
end

# A reduction whose chunks each hold scratch reduces over at most this many
# items, each covering its share of the values, so its scratch stays small.
@inline Oblique.scratchReduceItems(::Oblique.GPUExec, n::Integer) = Int(min(n, GPU_RETURN_MAX))

# A loop whose elements each cost a stiff integration takes one a work item
# where the arena has room, and otherwise the most work items the room holds,
# never fewer than the chunks any loop has, raising there as before where it
# lacks even that. On a GH200 one cell a work item was the fastest at every
# size to a million cells (2026-12-09).
@inline function Oblique.scratchChunks(exec::Oblique.GPUExec, n::Integer, per::Integer, room::Integer)
  least = Oblique.nChunks(exec, n)
  return Int(clamp(fld(room, max(Int(per), 1)), least, max(least, Int(n))))
end

# On a GH200 by index was 4% to 13% faster than by cost on 65 536 cells of
# Li et al.'s hydrogen, 13 species, where GRI-Mech 3.0's 53 were 7% to 11%
# faster by cost, and from 262 144 cells by cost was 12% to 36% faster under
# both: the cells times the species, 2^21, parts them (2026-12-09).
@inline Oblique.ordersByCost(::Oblique.GPUExec, n::Integer, width::Integer) = n * width >= GPU_ORDER_WEIGHT

# One generic kernel per loop form.

@kernel function _cellKernel(f, lo)
  i = @index(Global)
  @inline f(lo + i - 1)
end

@kernel function _chunkKernel(f, n, nch)
  i      = @index(Global)
  lo, hi = Oblique.chunkBounds(n, nch, i)
  hi >= lo && @inline f(lo, hi, i)
end

@kernel function _reduceKernel(f, partial, init, n, nch)
  i      = @index(Global)
  lo, hi = Oblique.chunkBounds(n, nch, i)
  @inbounds partial[i] = hi >= lo ? (@inline f(lo, hi, i)) : init
end

# A reduction whose groups combine their chunks: each work item's chunk into
# local memory, then a tree whose every level puts the lower index on the
# left, so the order is fixed whatever the threads' timing, and one result a
# group. The launch covers whole groups: a lane past the last chunk holds
# 'init', and every lane reaches every '@synchronize'.
@kernel function _groupReduceKernel(f, combine, partial, init, n, nch)
  GS = @uniform prod(@groupsize())
  K  = @uniform 8 * sizeof(Int) - leading_zeros(GS - 1)
  i  = @index(Global, Linear)
  l  = @index(Local, Linear)
  g  = @index(Group, Linear)
  shared = @localmem eltype(partial) (GS,)
  lo, hi = Oblique.chunkBounds(n, nch, i)
  @inbounds shared[l] = i <= nch && hi >= lo ? (@inline f(lo, hi, i)) : init
  @synchronize
  for k = 1:K
    half  = cld(GS, 1 << k)
    width = cld(GS, 1 << (k - 1))
    if l + half <= width
      @inbounds shared[l] = combine(shared[l], shared[l + half])
    end
    @synchronize
  end
  if l == 1
    @inbounds partial[g] = shared[1]
  end
end

function Oblique.forEachCell(kernel::F, exec::Oblique.GPUExec, range) where {F}
  n = length(range)
  n < 1 && return
  _cellKernel(exec.backend, staticGroup(exec), DYNAMIC_RANGE)(kernel, first(range);
                                                              ndrange = n)
  return
end

function Oblique.forEachChunk(kernel::F, exec::Oblique.GPUExec, n::Integer, nch::Integer) where {F}
  n < 1 && return
  _chunkKernel(exec.backend, staticGroup(exec), DYNAMIC_RANGE)(kernel, Int(n), Int(nch);
                                                               ndrange = nch)
  return
end

# The chunks' partials are combined by their groups where they fit in local
# memory, and the groups' results, at most 'GPU_REDUCE_MAX / GS', come back and
# are combined in order; a value too large for a group's local memory, as a
# batch of inner products is, comes back one a chunk, at most 'GPU_RETURN_MAX'.
function Oblique.reduceChunks(kernel::F, combine::C, init::T, exec::Oblique.GPUExec{B,R,GS},
                              n::Integer) where {F,C,T,B,R,GS}
  n < 1 && return init
  nch = Oblique.nReduceChunks(exec, n, T)
  if groupReduces(T, GS)
    m = cld(nch, GS)
    partial, host = reduceBuffers(exec, T, m)
    _groupReduceKernel(exec.backend, staticGroup(exec), DYNAMIC_RANGE)(kernel, combine, partial, init,
                                                                       Int(n), nch; ndrange = m * GS)
  else
    m = nch
    partial, host = reduceBuffers(exec, T, m)
    _reduceKernel(exec.backend, staticGroup(exec), DYNAMIC_RANGE)(kernel, partial, init,
                                                                  Int(n), nch; ndrange = nch)
  end

  # The copyto! waits for the queued kernel; no separate synchronize is needed.
  copyto!(host, 1, partial, 1, m)

  acc = init
  for i = 1:m
    acc = combine(acc, host[i])
  end
  return acc
end

@inline groupReduces(::Type{T}, GS) where {T} = isbitstype(T) && sizeof(T) * GS <= GPU_LOCAL_BYTES

# A reduction's partials on the device and their copy on the host, for values of
# type 'T': the grid's device copy keeps them, grown to the most a reduction has
# needed, so a reduction allocates neither; an unbound backend's are its own.
function reduceBuffers(exec::Oblique.GPUExec, ::Type{T}, m::Integer) where {T}
  kept = Oblique.keptFor(k -> length(k[2]) >= m, exec, T) do
    (KernelAbstractions.allocate(exec.backend, T, m), Vector{T}(undef, m))
  end
  return kept[1], kept[2]::Vector{T}
end

# The mesh on the device: rebuild structs over backend-allocated arrays.

struct DeviceStorage{B}
  backend :: B
end

deviceAdapt(s::DeviceStorage, x) = isbits(x) ? x : deviceRebuild(s, x)

function deviceAdapt(s::DeviceStorage, x::AbstractArray{T,N}) where {T,N}
  isbits(x) && return x                 # a 'SmallVec' is an AbstractVector
  y = KernelAbstractions.allocate(s.backend, T, size(x))
  copyto!(y, x)
  return y
end

deviceAdapt(s::DeviceStorage, t::Tuple) = map(y -> deviceAdapt(s, y), t)

deviceRebuild(s::DeviceStorage, x) = Oblique.rebuildAdapted(y -> deviceAdapt(s, y), x)

# Launch conversion for structs holding device arrays registered via launchConverted!.
for TY in Oblique.LAUNCH_CONVERTED
  @eval Adapt.adapt_structure(to, x::$TY) = Oblique.rebuildAdapted(y -> Adapt.adapt(to, y), x)
end

# A backend a body captures travels without the mesh copy it carries.
Adapt.adapt_structure(to, e::Oblique.GPUExec{B,R,GS}) where {B,R,GS} =
  Oblique.GPUExec(Adapt.adapt(to, e.backend), Val(GS), nothing)

@inline Oblique.sumExec(e::Oblique.GPUExec) = e

@inline Oblique.deviceSync(e::Oblique.GPUExec) = KernelAbstractions.synchronize(e.backend)

unboundDevice() =
  error("a GPUExec reached a grid without being bound to it: a run binds its ",
        "backend at 'init', and a call outside a run binds it with ",
        "'bindDevice(exec, grid)'.")

@inline Oblique.deviceStore(::Oblique.GPUExec{B,Nothing}, A) where {B} = unboundDevice()
@inline Oblique.deviceStore(e::Oblique.GPUExec, A) = e.device.adapt(A)

@inline Oblique.gridView(grid, ::Oblique.GPUExec{B,Nothing}) where {B} = unboundDevice()
@inline Oblique.gridView(grid, exec::Oblique.GPUExec)                 = Oblique.deviceMesh(grid, exec.device)

@inline Oblique.runsOnDevice(::Oblique.GPUExec) = true

end
