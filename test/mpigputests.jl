#
# The MPI suite on DEVICES: one rank per GPU.
#
#     julia --project=. test/mpigputests.jl                 # 1, 2 and 4 ranks
#     julia --project=. test/mpigputests.jl 4               # one specific count
#     OBLIQUE_SCALING=1 julia --project=. test/mpigputests.jl 1 2 4    # ...and the scaling line
#
# On a scheduled node this launcher is usually the wrong one. It runs
# 'MPI.mpiexec()', which knows nothing about the allocation and will not bind a
# rank to a GPU. Under SLURM, run the worker directly and let the scheduler do
# the binding -- one task per GPU:
#
#     srun --mpi=pmix -n 4 --gpus-per-task=1 julia test/mpigpu_worker.jl cuda
#
# and again at -n 1 and -n 2, because what the suite checks is that the answer
# does not depend on the count. 'OBLIQUE_LAUNCH' overrides the launcher here, e.g.
# 'OBLIQUE_LAUNCH=srun', if srun is available but the allocation is already made.
#
# Run with '--project=.' when MPI.jl, KernelAbstractions.jl and the vendor
# package live in the global environment, or with '--project=<env>' for an
# environment that has Oblique developed by path alongside them. This launcher
# forwards its active project to the ranks.
#
# Separate from 'test/mpitests.jl' and 'test/gputests.jl' because it needs what
# neither does: MPI.jl, KernelAbstractions, a vendor package, and more than one
# physical device. What it adds over both is only the wire between two DEVICES
# -- see the worker's header for the three questions it asks.
#
using MPI

const worker = joinpath(@__DIR__, "mpigpu_worker.jl")
const counts = isempty(ARGS) ? [1, 2, 4] : parse.(Int, ARGS)
const launch = get(ENV, "OBLIQUE_LAUNCH", "")

runner(n) = isempty(launch) ?
  `$(MPI.mpiexec()) -n $n $(Base.julia_cmd()) --project=$(Base.active_project()) $worker` :
  `$launch -n $n $(Base.julia_cmd()) --project=$(Base.active_project()) $worker`

failed = Int[]
for n in counts
  println()
  println("### ", isempty(launch) ? "mpiexec" : launch, " -n ", n)
  flush(stdout)
  try
    run(runner(n))
  catch
    push!(failed, n)
  end
end

println()
if isempty(failed)
  println("Multi-GPU suite passed at ", join(counts, ", "), " rank(s).")
else
  println("Multi-GPU suite FAILED at ", join(failed, ", "), " rank(s).")
  exit(1)
end
