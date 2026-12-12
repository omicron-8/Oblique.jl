# Captures the references of the core regression set.
#
#     julia test/reference/capture.jl            # every case
#     julia test/reference/capture.jl C9 C13     # some of them
#
# Every commit is compared against the references by compare.jl. A case is
# captured with what it tests when it is added; recapture only for a declared
# change of results, in a commit that says why.
#
# A result is written only when its checks hold and it equals the result it
# must equal ('sameAs'), so a reference cannot record a broken property.

if Threads.nthreads() == 1
  # The threaded results must come from more than one thread.
  cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -t 4 $(@__FILE__) $ARGS`
  exit(run(ignorestatus(cmd)).exitcode)
end

using Printf, Oblique
include(joinpath(@__DIR__, "cases.jl"))

mkpath(referenceDir())
results = Dict{String,CaseResult}()
failed  = String[]
for (id, runCase) in selectCases(ARGS)
  t0 = time()
  rs = runCase()
  wall = time() - t0
  for r in rs
    problems = String[]
    for (what, ok) in r.checks
      ok || push!(problems, "check failed: " * what)
    end
    if !isempty(r.sameAs)
      twin = haskey(results, r.sameAs) ? results[r.sameAs] : readReference(r.sameAs)
      append!(problems, ("differs from " * r.sameAs * ": ") .* differences(r, twin))
    end
    if !isempty(r.near)
      twin = haskey(results, r.near) ? results[r.near] : readReference(r.near)
      append!(problems, ("not near " * r.near * ": ") .*
                        differences(r, twin; tol = SINGLE_PRECISION, numbers = false))
    end
    results[r.name] = r
    if isempty(problems)
      writeReference(r)
      @printf("  %-30s %6d cells  %4d steps  written\n", r.name, length(r.keys), r.step)
    else
      push!(failed, r.name)
      println("  ", rpad(r.name, 30), " NOT WRITTEN")
      foreach(p -> println("      ", p), problems)
    end
  end
  @printf("%-5s %7.1f s\n", id, wall)
end

isempty(failed) || (println("Not written: ", join(failed, ", ")); exit(1))
println("References written to ", referenceDir(), ".")
