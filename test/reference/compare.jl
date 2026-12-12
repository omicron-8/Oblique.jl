# Runs the core regression set and compares every result with its reference.
#
#     julia test/reference/compare.jl                 # every case, bit for bit
#     julia test/reference/compare.jl C1 C10          # some of them
#     julia test/reference/compare.jl --tol=1e-12     # relative to each column's largest value
#
# Cells are matched by their global key, so a change of cell or face order does
# not by itself register as a difference. A result that must equal another one
# ('sameAs': threaded against serial, decomposed against serial, continued
# against uninterrupted) is compared with it bit for bit whatever '--tol' says,
# and its checks must hold. The wall time of each case, compilation included,
# is printed so that a case that slows down is noticed.

if Threads.nthreads() == 1
  # The threaded results must come from more than one thread.
  cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -t 4 $(@__FILE__) $ARGS`
  exit(run(ignorestatus(cmd)).exitcode)
end

using Printf, Oblique
include(joinpath(@__DIR__, "cases.jl"))

tolArg = findlast(a -> startswith(a, "--tol="), ARGS)
tol    = tolArg === nothing ? 0.0 : parse(Float64, ARGS[tolArg][7:end])
names  = filter(a -> !startswith(a, "--tol="), ARGS)

# A comparison that cannot see one ulp in one cell would pass anything.
let files = filter(f -> endswith(f, ".obq"), readdir(referenceDir()))
  isempty(files) && error("no references in ", referenceDir(), "; run capture.jl first.")
  ref = readReference(first(splitext(first(files))))
  bad = CaseResult(ref.name, ref.keys, copy(ref.U), ref.volume, ref.time, ref.step,
                   ref.hooks, ref.numbers, "", "", Pair{String,Bool}[])
  i, k = cld(size(bad.U, 1), 2), size(bad.U, 2)
  bad.U[i, k] = nextfloat(bad.U[i, k])
  isempty(differences(bad, ref)) && error("the comparison missed a one-ulp change.")
end

println("Threads: ", Threads.nthreads(), "   tolerance: ", tol == 0 ? "none" : tol)
results = Dict{String,CaseResult}()
failed  = String[]
total   = time()
for (id, runCase) in selectCases(names)
  t0 = time()
  rs = runCase()
  wall = time() - t0
  for r in rs
    problems = differences(r, readReference(r.name); tol = tol)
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
      println("  ", rpad(r.name, 30), " ok")
    else
      push!(failed, r.name)
      println("  ", rpad(r.name, 30), " DIFFERS")
      foreach(p -> println("      ", p), problems)
    end
  end
  @printf("%-5s %7.1f s\n", id, wall)
end
@printf("total %7.1f s\n", time() - total)

isempty(failed) || (println("Differ: ", join(failed, ", ")); exit(1))
println("Every result matches its reference.")
