#
# Runs the MPI bit-identity suite at several rank counts.
#
#     julia --project=. test/mpitests.jl            # 1, 2, 3 and 4 ranks
#     julia --project=. test/mpitests.jl 8          # a specific count
#
# Separate from test/runtests.jl on purpose. runtests.jl is stdlib-only and runs
# in one process; this needs MPI.jl and mpiexec, and cannot be folded
# into it without making the ordinary test suite undeployable on a machine
# without an MPI stack.
#
# What it adds over runtests.jl is only the transport. The decomposition logic is
# already covered there, at the same rank counts, through LoopbackComm.
#
# The workers run at -O1, because almost all of their time is compilation: the
# grids are a few hundred cells. The level cannot decide the verdict, since every
# rank compares against a serial run computed in the same process by the same
# compiled code, and src/ asks for no reassociation or contraction ('@simd',
# '@fastmath', 'muladd'). One rank took 75 s at the default level and 51 s at -O1.
#
# The rank counts run one after another. Run at the same time under MS-MPI, jobs
# crashed at random with an exception raised on a thread of the MPI library.
#
using MPI

worker = joinpath(@__DIR__, "mpi_worker.jl")
counts = isempty(ARGS) ? [1, 2, 3, 4] : parse.(Int, ARGS)

failed = Int[]
for n in counts
  println()
  println("### mpiexec -n ", n)
  cmd = `$(MPI.mpiexec()) -n $n $(Base.julia_cmd()) -O1 --project=$(Base.active_project()) $worker`
  try
    run(cmd)
  catch
    push!(failed, n)
  end
end

println()
if isempty(failed)
  println("MPI suite passed at ", join(counts, ", "), " rank(s).")
else
  println("MPI suite FAILED at ", join(failed, ", "), " rank(s).")
  exit(1)
end
