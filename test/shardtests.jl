# The unit suite of test/runtests.jl in several processes.
#
#   julia --project=. test/shardtests.jl                     # every file, four workers
#   julia --project=. test/shardtests.jl -j 6                # six workers
#   OBLIQUE_TEST_GROUP=core julia --project=. test/shardtests.jl # a group, as runtests.jl takes one
#   julia --project=. test/shardtests.jl --log=E:/somewhere  # where each file's output goes
#   julia --project=. test/shardtests.jl -j 8 --list         # the queue it would hand out, and exit
#
# The suite's time is compilation, which one process does on one core, so the
# files are spread over worker processes, each of which loads 'src' and
# unit/common.jl once and then runs the files it is handed, one at a time, as
# runtests.jl runs them. The coordinator hands the costliest file first to the
# first idle worker, by the seconds each file took last time measured (COST
# below), so the workers finish together. A file that alone would take longer
# than its workers' fair share is cut into shares of its top-level testsets
# ('execution:1/2', test/testfiles.jl), each handed out on its own.
#
# A worker has the coordinator's thread count and OPENBLAS_NUM_THREADS=1, without
# which each commits gigabytes of OpenBLAS's buffers; with it, a worker commits
# 1 to 3 GB, so '-j' is bounded by the machine's commit limit, not its cores.
# Measured on 12 cores (2026-11-21): the suite in 33 min on three workers, each
# reaching 2.8 GB, against 80 min in one process; a worker compiles what the
# others also compile, so the three spent 5920 s together against 4800.
# The test files share no state but what common.jl defines, each writes only
# under 'mktempdir()', and a file run in a fresh process passes as it does after
# the files before it, which is what lets them run anywhere in any order.
#
# Each file's output goes to its own log in the log directory. The summary lists
# every file in the suite's order, bottom up by the layer of 'src' it tests, and
# then each failure in that order with its log, so the first failure listed is
# still the lowest layer that is broken. The exit code is non-zero if any check
# failed or a worker died.

include(joinpath(@__DIR__, "testfiles.jl"))

const MARK = "##shardtests##"

# Seconds each file took in a worker, five workers each running a share of the
# files (2026-11-21), in the suite's order: what orders the queue and decides
# which files are cut into shares. A file missing here counts 60 s.
const COST = Dict(
  "sourceTree" => 4, "utilities" => 2, "geometry" => 68, "execution" => 988, "deviceViews" => 148,
  "parallel" => 75, "linearSolvers" => 24, "stiff" => 11, "grids" => 21, "polyMesh" => 21,
  "blockMesh" => 55, "meshQuality" => 14, "octree" => 91, "octreeParallel" => 113, "cutCells" => 51,
  "cutCellsParallel" => 11, "gradients" => 52, "boundaries" => 103, "nonReflecting" => 64,
  "euler" => 124, "fluxes" => 159, "quadratic" => 251, "pointValueFD" => 99, "viscous" => 73,
  "subgrid" => 286, "scalars" => 39, "diffusion" => 11, "cutCellsDiffusion" => 65,
  "importedMeshes" => 44, "ducts" => 115, "gradedBox" => 99, "burgers" => 54, "incompressible" => 808,
  "convectiveOutlet" => 84, "kEquation" => 176, "lagrangianAverage" => 123, "multigrid" => 172,
  "output" => 38, "restart" => 26, "turbulence" => 27, "mechanisms" => 22, "mixture" => 9,
  "kineticTheory" => 13, "kinetics" => 18, "kineticsFlow" => 173, "reactor" => 135,
  "frozenMixture" => 143, "mixtureTransport" => 166, "thermallyPerfect" => 134, "doubleFlux" => 179,
  "integrator" => 17, "fields" => 142, "split" => 93, "detonation" => 90, "reviewFixes" => 6)

cost(name) = get(COST, name, 60)

function option(key, default)
  i = findfirst(a -> a == key || startswith(a, key * "="), ARGS)
  i === nothing && return default
  ARGS[i] == key && return ARGS[i + 1]
  return split(ARGS[i], '='; limit = 2)[2]
end

const JOBS   = parse(Int, option("-j", option("--jobs", "4")))
const LOGDIR = mkpath(option("--log", mktempdir(; cleanup = false)))

# The entries to run: each selected file, or its shares where it alone would
# outlast a worker's share of the whole. A file can be cut at most into its
# number of top-level testsets.
function workList(spec, jobs)
  entries = selectTestFiles(spec)
  fair = sum(e -> cost(first(testShare(e))), entries) / jobs
  work = Tuple{String,Float64}[]
  for e in entries
    name, (k, n) = testShare(e)
    c = cost(name) / n
    if n == 1 && c > fair
      tops = count(l -> startswith(l, "@asfunction"), eachline(joinpath(@__DIR__, "unit", name * ".jl")))
      m = clamp(ceil(Int, c / fair), 1, max(tops, 1))
      m > 1 && (append!(work, [(string(name, ':', i, '/', m), c / m) for i = 1:m]); continue)
    end
    push!(work, (e, c))
  end
  return [e for (e, _) in sort(work; by = last, rev = true)]
end

const QUEUE   = workList(get(ENV, "OBLIQUE_TEST_GROUP", "all"), JOBS)
if "--list" in ARGS
  foreach(e -> println(rpad(e, 24), lpad(round(Int, cost(first(testShare(e))) / last(testShare(e))[2]), 6), " s"),
          QUEUE)
  exit(0)
end
const NEXT    = Ref(1)
const RESULTS = Dict{String,Any}()
const PEAK    = Dict{Int,Float64}()   # each slot's peak resident memory in GB
const T0      = time()

workerCmd() = addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $(Threads.nthreads())
                      $(joinpath(@__DIR__, "shardworker.jl"))`, "OPENBLAS_NUM_THREADS" => "1")

logOf(entry) = joinpath(LOGDIR, replace(entry, ":" => "_", "/" => "of") * ".log")

function nextEntry()
  NEXT[] > length(QUEUE) && return nothing
  NEXT[] += 1
  return QUEUE[NEXT[] - 1]
end

# One worker slot: a process, replaced if it dies running an entry, serving
# entries until the queue is empty. Its lines go to the log of the entry it is
# running, and what it prints loading to the slot's own log.
function serve(slot)
  while NEXT[] <= length(QUEUE)
    proc    = open(workerCmd(), "r+")
    entry   = nothing
    started = time()
    ready   = false
    io      = open(joinpath(LOGDIR, "worker$(slot).log"), "a")
    try
      while !eof(proc)
        line = readline(proc)
        if !startswith(line, MARK)
          println(io, line)
          continue
        end
        words = split(line)
        if words[2] == "ready"
          ready = true
        else
          p, f, e, b = parse.(Int, words[3:6])
          s = parse(Float64, words[7])
          RESULTS[entry] = (pass = p, fail = f, error = e, broken = b, seconds = s, worker = slot)
          PEAK[slot] = max(get(PEAK, slot, 0.0), parse(Float64, words[8]))
          println("  ", rpad(entry, 24), lpad(round(Int, s), 6), " s   worker ", slot, "   ",
                  f + e == 0 ? "pass $p" : "FAILED ($f failed, $e errors)",
                  "   (", round(Int, time() - T0), " s)")
          flush(stdout)
        end
        close(io)
        entry = nextEntry()
        if entry === nothing
          println(proc, "exit")
          break
        end
        io = open(logOf(entry), "w")
        started = time()
        println(proc, entry)
        flush(proc)
      end
    finally
      close(io)
      wait(proc)
    end
    # The process ended with an entry unfinished: it died running it, and the
    # slot starts another. One that dies loading would die again, so it stops.
    if entry !== nothing && !haskey(RESULTS, entry)
      RESULTS[entry] = (pass = 0, fail = 0, error = 1, broken = 0, seconds = time() - started, worker = slot)
      println("  ", rpad(entry, 24), "   worker ", slot, " DIED (exit code ", proc.exitcode, ")")
      flush(stdout)
    end
    if !ready
      println("  worker ", slot, " did not start (exit code ", proc.exitcode, "): ",
              joinpath(LOGDIR, "worker$(slot).log"))
      return
    end
  end
end

println("Unit suite in ", JOBS, " workers, ", length(QUEUE), " entries; logs in ", LOGDIR)
flush(stdout)
@sync for slot = 1:min(JOBS, length(QUEUE))
  @async serve(slot)
  sleep(2)      # staggered, so the workers' loads do not all compete at once
end
wall = time() - T0

# The summary, in the suite's order.
order(e) = (findfirst(==(first(testShare(e))), TEST_FILES), last(testShare(e))[1])
done = sort(collect(keys(RESULTS)); by = order)
println()
println(rpad("entry", 26), lpad("pass", 8), lpad("fail", 6), lpad("error", 6), lpad("broken", 7),
        lpad("seconds", 9), lpad("worker", 7))
for e in done
  r = RESULTS[e]
  println(rpad(e, 26), lpad(r.pass, 8), lpad(r.fail, 6), lpad(r.error, 6), lpad(r.broken, 7),
          lpad(round(r.seconds, digits = 1), 9), lpad(r.worker, 7))
end
total(f) = sum(r -> getfield(r, f), values(RESULTS); init = 0)
println(rpad("total", 26), lpad(total(:pass), 8), lpad(total(:fail), 6), lpad(total(:error), 6),
        lpad(total(:broken), 7), lpad(round(total(:seconds), digits = 1), 9))
println("peak resident memory, GB: ",
        join(["worker $k $(round(PEAK[k], digits = 2))" for k in sort(collect(keys(PEAK)))], ", "))
open(joinpath(LOGDIR, "seconds.txt"), "w") do io
  for e in done
    println(io, e, " ", round(RESULTS[e].seconds, digits = 1))
  end
end

failed = [e for e in done if RESULTS[e].fail + RESULTS[e].error > 0]
unrun = setdiff(QUEUE, done)
for e in failed
  println()
  println("=== ", e, " failed: ", logOf(e))
  lines = isfile(logOf(e)) ? readlines(logOf(e)) : String[]
  # From the first failure the testset printed, or the end of the log.
  i  = findfirst(l -> occursin(r"Test Failed|Error During Test|Got exception|^ERROR", l), lines)
  lo = i === nothing ? max(1, length(lines) - 40) : i
  for l in lines[lo : min(length(lines), lo + 80)]
    println("    ", l)
  end
end
isempty(unrun) || println("\nNot run: ", join(unrun, ", "))
println()
println(isempty(failed) && isempty(unrun) ? "Unit suite passed" : "Unit suite FAILED",
        ": ", total(:pass), " passed, ", total(:fail), " failed, ", total(:error), " errors, ",
        total(:broken), " broken, in ", round(wall / 60, digits = 1), " min wall")
isempty(failed) && isempty(unrun) || exit(1)
