#
# Runs the threaded runs of the test suite at several THREAD counts.
#
#     julia --project=. test/threadtests.jl              # 2 and 4 threads
#     julia --project=. test/threadtests.jl 3 5          # specific counts
#     julia --project=. test/threadtests.jl --shares=1   # each count in one process
#
# Separate from test/runtests.jl for the same reason test/mpitests.jl is: a
# process's thread count is fixed at startup by 'julia -t N' and cannot be
# changed from inside, so a suite that wants to check several of them has to
# relaunch. It needs nothing that is not already here, so it is cheap to run and
# worth running after any change to a per-cell or per-face loop.
#
# What it adds over 'julia test/runtests.jl' is only the parallelism, so above
# one thread it runs runtests.jl with OBLIQUE_TEST_GROUP=threads, which is
# test/unit/execution.jl alone. That file holds every threaded run in the suite,
# and checks that it does; every other testset runs its loops through
# SerialExec, which starts no thread and cannot give a different answer at a
# different count. At one thread a count runs the whole of runtests.jl, which is
# what 'julia test/runtests.jl' already does, so 1 is not in the default list.
#
# Its time is compilation, one core's work in each process, so every count runs
# at once, and each in two processes by default, a share of the file's
# top-level testsets each ('execution:1/2', test/testfiles.jl): four processes
# for the default counts, each with OPENBLAS_NUM_THREADS=1 and committing 1 to 2
# GB. Each process's output goes to a log, whose path a failure prints.
# Measured (2026-11-21): 9.7 min, against 31 when each count ran the whole file
# in turn.
#
# WHY 2 AND 4 AND NOT ALSO 3. What the suite is checking cannot depend on the
# thread count by construction: 'nChunks' is a function of the RANGE LENGTH
# alone, the reduction is combined over '1:nch' in chunk order, and every
# converted loop body is write-disjoint -- so the grouping and the order of every
# floating-point operation are fixed before a thread is involved, and which
# thread runs which chunk cannot enter the answer. Any count above one exercises
# "more than one of them at once", which is the whole of what one thread cannot.
#
# The one thing 3 has that the others do not is an UNEVEN chunk-to-thread
# mapping (four chunks over three threads is 2, 1, 1, where 2 and 4 divide
# evenly). That is where an accumulator indexed by 'threadid()', or a split that
# assumed a power of two, would show -- but such a bug differs from serial at ANY
# count, so 2 and 4 catch it too. It is one argument away, and is the first thing
# to reach for when a threading result does not reproduce:
#
#     julia test/threadtests.jl 3        # ...and 5, 6, 7 while you are there
#
shareArg = findfirst(a -> startswith(a, "--shares="), ARGS)
shares   = shareArg === nothing ? 2 : parse(Int, ARGS[shareArg][10:end])
counts   = parse.(Int, filter(a -> !startswith(a, "--"), ARGS))
isempty(counts) && (counts = [2, 4])
suite    = joinpath(@__DIR__, "runtests.jl")
logs     = mktempdir(; cleanup = false)

# (threads, OBLIQUE_TEST_GROUP): one thread the whole suite, more a share of 'threads'.
jobs = [n == 1 ? (n, "all") : (n, shares == 1 ? "threads" : "execution:$k/$shares")
        for n in counts for k in (n == 1 ? (1:1) : (1:shares))]

println("Threaded runs: ", length(jobs), " processes; logs in ", logs)
flush(stdout)
failed = Tuple{Int,String}[]
t0 = time()
@sync for (n, group) in jobs
  log = joinpath(logs, "t$(n)_" * replace(group, ":" => "_", "/" => "of") * ".log")
  cmd = addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $n $suite`,
               "OBLIQUE_TEST_GROUP" => group, "OPENBLAS_NUM_THREADS" => "1")
  @async begin
    ok = open(io -> success(pipeline(cmd; stdout = io, stderr = io)), log, "w")
    ok || push!(failed, (n, log))
    tally = filter(l -> startswith(l, "Oblique "), readlines(log))
    println("  julia -t ", n, ", ", rpad(group, 15), ok ? "passed" : "FAILED", " in ",
            round(Int, time() - t0), " s   ", isempty(tally) ? "" : strip(last(tally)))
    flush(stdout)
  end
  sleep(2)
end

println()
if isempty(failed)
  println("Thread suite passed at ", join(counts, ", "), " thread(s), in ",
          round((time() - t0) / 60, digits = 1), " min.")
else
  for (n, log) in failed
    println("=== julia -t ", n, ": ", log)
    for l in last(readlines(log), 60)
      println("    ", l)
    end
  end
  println("Thread suite FAILED at ", join(unique(first.(failed)), ", "), " thread(s).")
  exit(1)
end
