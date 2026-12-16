# MPI transport extension, loaded automatically when a driver runs 'using MPI'.
# Decomposition logic stays stdlib-only and is tested through LoopbackComm;
# this extension adds the MPI transport.
module ObliqueMPIExt

using Oblique, MPI

# Whether this build may be handed a pointer into device memory, and whether to
# force host staging for testing. Populated in __init__() so precompilation
# neither calls MPI_Init nor freezes runtime environment variables.
const MPI_SENDS_FROM_DEVICE = Ref(false)
const MPI_ALWAYS_STAGE      = Ref(false)

function __init__()
  # Initialise before querying library GPU support: MPIX_Query_cuda_support and
  # MPIX_GPU_query_support are meaningful only once MPI is initialised.
  MPI.Initialized() || MPI.Init()
  want = get(ENV, "OBLIQUE_MPI_DEVICE", "")
  MPI_SENDS_FROM_DEVICE[] = want == "1" ? true :
                            want == "0" ? false :
                            try MPI.has_cuda() catch; false end
  MPI_ALWAYS_STAGE[] = get(ENV, "OBLIQUE_MPI_STAGE", "0") == "1"
  return
end

Oblique._mpiComm() = Oblique.MPIComm(MPI.COMM_WORLD)

@inline Oblique.nRanks(c::Oblique.MPIComm) = MPI.Comm_size(c.comm)
@inline Oblique.myRank(c::Oblique.MPIComm) = MPI.Comm_rank(c.comm)

# Min, max, and and or are exact and associative, so their results do not
# depend on the rank count. A floating-point sum is not.
@inline Oblique.globalMin(c::Oblique.MPIComm, x) = MPI.Allreduce(x, MPI.MIN,  c.comm)
@inline Oblique.globalMax(c::Oblique.MPIComm, x) = MPI.Allreduce(x, MPI.MAX,  c.comm)
@inline Oblique.globalSum(c::Oblique.MPIComm, x) = MPI.Allreduce(x, MPI.SUM,  c.comm)
@inline Oblique.globalAnd(c::Oblique.MPIComm, x) = MPI.Allreduce(x, MPI.LAND, c.comm)
@inline Oblique.globalOr(c::Oblique.MPIComm, x)  = MPI.Allreduce(x, MPI.LOR,  c.comm)

@inline Oblique.barrier(c::Oblique.MPIComm) = MPI.Barrier(c.comm)

# Split MPI's concatenated result to match SerialComm and LoopbackComm.
function Oblique.allGather(c::Oblique.MPIComm, x::AbstractVector)
  n    = length(x)
  flat = MPI.Allgather(collect(x), c.comm)
  return [flat[(r-1)*n + 1 : r*n] for r = 1:Oblique.nRanks(c)]
end

Oblique.allGather(c::Oblique.MPIComm, x) = MPI.Allgather(x, c.comm)

# The lengths first, then every message in one exchange.
function Oblique.allToAll(c::Oblique.MPIComm, send::Vector{Vector{T}}) where {T}
  sendCounts = Cint[length(m) for m in send]
  recvCounts = MPI.Alltoall(MPI.UBuffer(sendCounts, 1), c.comm)
  recv = Vector{T}(undef, sum(recvCounts))
  MPI.Alltoallv!(MPI.VBuffer(reduce(vcat, send), sendCounts),
                 MPI.VBuffer(recv, recvCounts), c.comm)
  last = cumsum(recvCounts)
  return [recv[last[r] - recvCounts[r] + 1 : last[r]] for r in eachindex(recvCounts)]
end

# Every rank's values to every rank from the caller's buffers, a device's
# through host copies where MPI cannot read the device.
function Oblique.allToAll!(c::Oblique.MPIComm, recv::AbstractVector, recvCounts, send::AbstractVector, sendCounts)
  if Oblique.stagesThroughHost(send) || Oblique.stagesThroughHost(recv)
    host = Vector{eltype(recv)}(undef, length(recv))
    MPI.Alltoallv!(MPI.VBuffer(Array(send), sendCounts), MPI.VBuffer(host, recvCounts), c.comm)
    copyto!(recv, host)
  else
    MPI.Alltoallv!(MPI.VBuffer(send, sendCounts), MPI.VBuffer(recv, recvCounts), c.comm)
  end
  return recv
end

# Memory MPI can address directly: an 'Array', or a contiguous view of one.
@inline isHostBuffer(::Array)     = true
@inline isHostBuffer(A::SubArray) = isHostBuffer(parent(A))
@inline isHostBuffer(A)           = false

# Whether a halo held in storage like 'A' goes through host copies. Stated once
# here: 'exchange!' branches on it and a suite reports it, so a log says which
# transport produced its numbers.
@inline Oblique.stagesThroughHost(A) =
  MPI_ALWAYS_STAGE[] || !(MPI_SENDS_FROM_DEVICE[] || isHostBuffer(A))

# Post every receive before any send, then wait for all requests together.
# Workspace buffers are flat because MPI.Buffer needs contiguous pointer-backed
# views. All buffers remain live until Waitall completes.
function sendRecv!(comm::Oblique.MPIComm, nbrs, sendBuf, recvBuf)
  reqs = Vector{MPI.Request}(undef, 2 * length(nbrs))
  for (i, nb) in enumerate(nbrs)
    reqs[2i-1] = MPI.Irecv!(recvBuf[i], nb.rank, 0, comm.comm)
    reqs[2i]   = MPI.Isend(sendBuf[i], nb.rank, 0, comm.comm)
  end
  MPI.Waitall(reqs)
  return
end

# Staged exchange through host copies, for a build that cannot take a device pointer.
function sendRecvStaged!(comm::Oblique.MPIComm, nbrs, sendDev, recvDev)
  T        = eltype(sendDev[1])
  sendHost = [Vector{T}(undef, length(b)) for b in sendDev]
  recvHost = [Vector{T}(undef, length(b)) for b in recvDev]

  for i in eachindex(sendDev)
    copyto!(sendHost[i], sendDev[i])
  end
  sendRecv!(comm, nbrs, sendHost, recvHost)
  for i in eachindex(recvDev)
    copyto!(recvDev[i], recvHost[i])
  end
  return
end

function Oblique.exchange!(comm::Oblique.MPIComm, nbrs, lists, Asend, Arecv, ws, exec)
  ncols = size(Asend, 2)

  m = Oblique.mark!(ws)

  sendFlat = [Oblique.alloc!(ws, Oblique.nSend(nb) * ncols) for nb in nbrs]
  recvFlat = [Oblique.alloc!(ws, Oblique.nRecv(nb) * ncols) for nb in nbrs]

  for (i, nb) in enumerate(nbrs)
    Oblique.packCells!(reshape(sendFlat[i], Oblique.nSend(nb), ncols), Asend,
                       Oblique.neighbourLists(nbrs, lists, i)[1], ncols, exec)
  end

  staged = Oblique.stagesThroughHost(ws.data)

  # 'packCells!' is a kernel and returns before it runs, so direct MPI sends
  # wait for the device stream first; staged 'copyto!' is already stream-ordered.
  isempty(nbrs) || staged || Oblique.deviceSync(exec)

  if isempty(nbrs) || !staged
    sendRecv!(comm, nbrs, sendFlat, recvFlat)
  else
    sendRecvStaged!(comm, nbrs, sendFlat, recvFlat)
  end

  for (i, nb) in enumerate(nbrs)
    Oblique.unpackCells!(Arecv, reshape(recvFlat[i], Oblique.nRecv(nb), ncols),
                         Oblique.neighbourLists(nbrs, lists, i)[2], ncols, exec)
  end

  Oblique.release!(ws, m)
  return
end

end
