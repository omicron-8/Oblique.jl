# The baselines of the core regression set: warm wall time per step, and what
# CheckedExec finds in the loop bodies the set reaches. Not a gate.
#
#     julia -t 4 test/reference/baselines.jl            # every case
#     julia -t 4 test/reference/baselines.jl C1 C9      # some of them
#
# Each case runs once to compile and then five times, and the fastest of the
# five is reported: a pause for garbage collection can lengthen a run of a few
# milliseconds several times over, and cannot shorten one. The clock is
# 'time_ns': 'time()' ticks once a millisecond on Windows, which is a fifth of
# the smallest case.
# The meshes are small, so a step is mostly overhead and the threaded row of C1
# says what threading costs there rather than what it buys; test/gpubench.jl
# measures the scaling. Other processes on the machine move these numbers.

using Printf, Oblique
include(joinpath(@__DIR__, "cases.jl"))

function timed(f; repeats = 5)
  r    = f()                                  # compile
  best = Inf
  for _ = 1:repeats
    GC.gc()
    t0   = time_ns()
    r    = f()
    best = min(best, (time_ns() - t0) * 1.0e-9)
  end
  return r, best
end

println("Threads: ", Threads.nthreads())
@printf("%-24s %10s %8s %10s\n", "case", "wall [s]", "steps", "ms/step")
for (id, runCase) in selectCases(ARGS)
  rs, wall = timed(runCase)
  steps = sum(r.step for r in rs)
  @printf("%-24s %10.3f %8d %10.3f\n", id, wall, steps, 1000 * wall / steps)
  if id == "C1"
    for (tag, ex) in (("C1 serial", serialExec), ("C1 threaded", threadedExec))
      r, wall = timed(() -> blastCartesian("timing", ex))
      @printf("  %-22s %10.3f %8d %10.3f\n", tag, wall, r.step, 1000 * wall / r.step)
    end
  end
end

# One CheckedExec across the runs C14 checks, so the report counts every loop
# body they reach once.
println()
println("CheckedExec over C1, C8, C9 (cut) and C13 (explicit, and the pipe under BiCGStab):")
checked = Oblique.CheckedExec()
shared() = checked
blastCartesian("report", shared)
blastAMR("report", shared)
cylinder("report", :cut, shared)
blob("report", Oblique.EulerExplicit(), 0.2, shared)
pipe("report", Oblique.BiCGStab(), shared)
Oblique.reportKernels(checked.report)
