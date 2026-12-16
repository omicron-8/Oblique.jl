#
# The KernelAbstractions execution backend, against the serial one.
#
#     julia test/gputests.jl              # KernelAbstractions' CPU backend
#     julia -t 4 test/gputests.jl         # ...which spreads work items over threads
#     julia test/gputests.jl cuda         # ...on a CUDA device
#     julia test/gputests.jl cuda --parts=3 # ...on a GH200, where one process cannot hold every row
#     julia test/gputests.jl cuda --parts=3 --log=$PWD/parts  # the parts' logs there, not in a temporary folder
#     julia test/gputests.jl cpu --parts=4  # the rows in four processes at once
#     julia test/gputests.jl cpu --part=2/4 # one of them: the 2nd of every 4 rows
#
# Separate from 'test/runtests.jl' for 'test/mpitests.jl''s reason: the ordinary
# suite is standard-library-only, and this one needs KernelAbstractions.
#
# The gate is the threaded backend's, one backend further: **a 'GPUExec' run reproduces a
# 'SerialExec' run bit for bit**, on every grid type, both equations, and
# decomposed. By design the backend cannot change the answer -- every loop body
# writes to disjoint locations, and the only chunked reductions are the exact
# ones -- so a difference is a defect and not a tolerance.
#
# On the CPU backend this proves COMPOSITION: that the three loop forms, the
# deferred load and every call site fit together, and that nothing in the solver
# depends on a loop being a loop. It cannot prove ADMISSIBILITY -- whether a
# body compiles into a device kernel -- because KA's CPU backend compiles
# ordinary Julia and accepts allocation and dynamic dispatch that GPUCompiler
# rejects. That is what the 'cuda' argument is for, and what the first row below
# exists to attribute when it fails.
#
# One thing a device run still refuses by name rather than reaching: a
# 'GhostCellWall', whose interpolation stencil is a struct of host vectors built
# for one fixed mesh. Cut cells are the embedded-wall path that does run.
#
# Its time is compilation, one core's work, so '--parts=n' runs it in n
# processes at once, each with OPENBLAS_NUM_THREADS=1 and its output in a log,
# and prints the logs in turn and the failures summed; the logs are in a
# temporary folder, on a cluster the node's own, unless '--log=' names one. A
# process given '--part=k/n' runs the k-th of every n rows, counted in the
# file's order by 'guarded', through which every row runs, so the n parts run
# each row once, which the driver checks from the count each part prints. On
# KernelAbstractions' CPU backend (2026-11-21): 20 min in three parts, each
# committing up to 2.2 GB, against 45 min in one process.
#
# On a GH200 the rows have to be split. There the process's memory mappings
# grow with the code it compiles, steadily through a run, and a third of the
# rows ends at about 43 000 mappings and 6 GB resident. In one process the
# suite stopped after 162 of its 226 rows with 'JIT session error: Cannot
# allocate memory', on a whole node's memory, where the count reaches the
# node's limit on mappings, 'vm.max_map_count' = 65 530, with no limit on
# address space (2026-12-08).
#

const POSITIONAL = filter(a -> !startswith(a, "--"), ARGS)
const WANT  = isempty(POSITIONAL) ? "cpu" : lowercase(POSITIONAL[1])
partArg(key) = (i = findfirst(a -> startswith(a, key * "="), ARGS);
                i === nothing ? nothing : split(ARGS[i], '='; limit = 2)[2])
const PART  = let p = partArg("--part")
  p === nothing ? (1, 1) : Tuple(parse.(Int, split(p, '/')))
end

let n = partArg("--parts")
  if n !== nothing && parse(Int, n) > 1
    n    = parse(Int, n)
    logs = something(partArg("--log"), mktempdir(; cleanup = false))
    mkpath(logs)
    t0   = time()
    println("gputests.jl ", WANT, " in ", n, " parts; logs in ", logs)
    flush(stdout)
    code = zeros(Int, n)
    @sync for k = 1:n
      cmd = addenv(`$(Base.julia_cmd()) --project=$(Base.active_project()) -t $(Threads.nthreads())
                    $(@__FILE__) $WANT --part=$k/$n`, "OPENBLAS_NUM_THREADS" => "1")
      @async begin
        log = joinpath(logs, "part$(k)of$(n).log")
        code[k] = open(io -> run(pipeline(ignorestatus(cmd); stdout = io, stderr = io)), log, "w").exitcode
        println("  part ", k, "/", n, code[k] == 0 ? " passed" : " FAILED", " in ", round(Int, time() - t0), " s")
        flush(stdout)
      end
      sleep(2)
    end
    failed, ran, rows = 0, 0, Int[]
    for k = 1:n
      println()
      println("=== part ", k, "/", n)
      lines = readlines(joinpath(logs, "part$(k)of$(n).log"))
      foreach(println, lines)
      # A part counts its failures and its rows on its last lines; one that
      # ended without them counts one failure.
      m = findlast(!isnothing, [match(r"FAILED +\((\d+)\)", l) for l in lines])
      failed += m === nothing ? (code[k] == 0 ? 0 : 1) : parse(Int, match(r"FAILED +\((\d+)\)", lines[m])[1])
      r = findlast(!isnothing, [match(r"^(\d+) of (\d+) rows run", l) for l in lines])
      r === nothing && continue
      c = match(r"^(\d+) of (\d+) rows run", lines[r])
      ran += parse(Int, c[1])
      push!(rows, parse(Int, c[2]))
    end
    # Every part counts the same rows, and together they run each once.
    whole = length(rows) == n && allequal(rows) && ran == rows[1]
    whole || (failed += 1)
    println()
    println("=" ^ 72)
    println(ran, " of ", isempty(rows) ? "?" : rows[1], " rows run in ", n, " parts")
    println(failed == 0 && all(==(0), code) ? "ALL PASS" : "FAILED  ($failed)", "   ", n, " parts, ",
            round((time() - t0) / 60, digits = 1), " min")
    println("=" ^ 72)
    exit(failed == 0 && all(==(0), code) ? 0 : 1)
  end
end

using Oblique, KernelAbstractions, Printf

backend = if WANT == "cpu"
  KernelAbstractions.CPU()
elseif WANT == "cuda"
  @eval using CUDA
  Base.invokelatest(() -> CUDA.CUDABackend())
elseif WANT == "roc"
  @eval using AMDGPU
  Base.invokelatest(() -> AMDGPU.ROCBackend())
else
  error("unknown backend ", WANT, ": expected cpu, cuda or roc")
end

# A device contracts 'a*b+c' into a fused multiply-add. That is one ulp better
# than the host's arithmetic and therefore not the host's arithmetic, which is
# the whole of what a bit-identity gate compares: the first run on a GH200
# differed by 2.33e-10 on values of order 1e6, one ulp exactly. Pedantic math
# does NOT stop it -- ''--fmad=false'' is a flag to ptxas and LLVM has already
# put 'fma.rn.f64' in the PTX ('test/ptxprobe.jl' counts them) -- so it is asked
# for anyway, being free, and the ulp allowance below is what the rows rest on.
if WANT == "cuda"
  try
    Base.invokelatest(() -> CUDA.math_mode!(CUDA.PEDANTIC_MATH))
    println("math mode: PEDANTIC, so no FMA contraction")
  catch err
    println("WARNING: could not select pedantic math (", err, ").",
            " Expect a one-ulp difference rather than bit-identity.")
  end
end

const GPU    = Oblique.GPUExec(backend)
const CPU    = Oblique.SerialExec()
const DEVICE = WANT != "cpu"

# Scratch a kernel WRITES has to live where the kernel runs. On KA's CPU backend
# that is an ordinary 'Array' and on a device it is not, which is exactly the
# difference the CPU backend cannot show: a host array captured by a device
# kernel is a compile failure, not a slow path.
devZeros(dims...; T = Float64) = (z = KernelAbstractions.allocate(backend, T, dims...);
                                  fill!(z, zero(T)); z)

say(args...) = (println(args...); flush(stdout))

say("=" ^ 72)
say("KernelAbstractions backend: ", GPU, PART == (1, 1) ? "" : string("   part ", PART[1], "/", PART[2]))
say("=" ^ 72)

failures = 0

# On the CPU backend the two runs are the same arithmetic on the same operands
# and must agree to the BIT -- that is the gate, and it is not negotiable.
# A device's arithmetic is not the host's: with FMA contraction off it still
# rounds a step differently, measured on a GH200 at one ulp of the state's own
# magnitude and no more. So the gate there is a few ulps of that magnitude, and
# the number is reported in ulps so that it means something.
const DEVICE_ULPS = 4

# A PISO row solves its pressure by 200 Jacobi sweeps two or four times a step,
# and each momentum component by 30, and a sweep passes on what the sweep
# before it rounded differently, since a Laplacian's iteration damps its smooth
# modes by a factor near one. Measured on a device, these rows differed by 1 to
# 11.75 ulps of the state's magnitude; on the host, moving every iterate by
# -1, 0 or +1 ulp after each sweep moved them by 2 to 24. So a PISO row held in
# ulps is allowed this many, 7e-15 of the state's magnitude in 'Float64'.
const PISO_ULPS = 32

# The convective outlet's rows under BDF2 carry a sweep's rounding further, in
# four steps at a Courant number of 1: on the host, moving every iterate by -1,
# 0 or +1 ulp after each sweep spread them by 20 to 66.5 ulps with the pressure
# held and 37.5 to 101.5 with it free, where a dye's row spread by 11 to 23
# (2026-11-24), and a GH200 differed by 44.5 and 62.5.
const OUTLET_ULPS = 128

# A row of tens of explicit steps accumulates a device's rounding as a PISO row
# accumulates its sweeps': on the host, moving every value by -1, 0 or +1 ulp
# after each step spread these rows by 6 to 17.5 ulps of the state's magnitude
# over 15 to 53 steps (2026-11-18), and the GH200 differed by 5 to 17. A row
# whose kernels call a library function, which IEEE does not pin and a device
# implements in its own way ('exp' in a reaction, '^' in a reservoir's
# isentrope, 'atanh' in Ranocha's logarithmic mean), differs by that function's
# ulps too, and so does one that grows a quantity from zero by a large factor a
# step, as the Lagrangian averages grow at their start (17 to 27 ulps on the host
# in three steps). Such a row is allowed this many.
const STEPS_ULPS = 32

# 'tol' is a RELATIVE bound, for a row that cannot be bit-identical BY
# CONSTRUCTION rather than by accident. There is exactly one: 'BiCGStab', whose
# iteration is steered by a sum over rows, so a backend that chunks differently
# sums in a different order and the two runs converge to different points inside
# the solver's own tolerance. Every other row requires 0.0 on the CPU
# backend and ulps of the state's own magnitude on a device -- and a row given a
# tolerance is held to it on BOTH, because the difference is the backend's
# chunking and not the hardware's arithmetic.
# 'F' is the state's float type, which is what a device's ulp is an ulp of.
function report(name, result, extra = ""; tol = 0.0, alsoOk = true, F = Float64,
                ulps = DEVICE_ULPS)
  inRow(name)
  worst, scale = result isa Tuple ? result : (result, 0.0)
  ok, how = if tol > 0
    (isfinite(worst) && worst <= tol * max(scale, 1.0),
     string(" = ", round(worst / max(scale, 1.0), sigdigits = 2),
            " relative (", tol, " allowed)"))
  elseif DEVICE
    (isfinite(worst) && worst <= ulps * eps(F(max(scale, 1.0))),
     scale > 0 && isfinite(worst) ?
       string(" = ", round(worst / eps(F(scale)), digits = 2), " ulp of ", scale,
              " (", ulps, " allowed)") :
       string(" (", ulps, " ulp allowed)"))
  else
    (worst === 0.0, " (bit-identical required)")
  end
  ok = ok && alsoOk
  ok || (global failures += 1)
  say("  ", rpad(name, 38), ok ? "PASS" : "FAIL", "   worst=", worst, how, extra)
end

# A run is compared on its state and on its end time, and gets one verdict. The
# end time is a sum of steps, each taken from the state, so it is held to what
# the state is held to: the same bits on the CPU backend, on a device a few
# ulps of itself, since the cell that sets a step may differ in its last bits,
# and in a row given a tolerance that tolerance, where a Courant step is taken
# from a state equal only to it. A different step count moves it by a whole
# step and fails either way.
function reportRun(name, result, tA, tB; tol = 0.0, F = Float64, ulps = DEVICE_ULPS)
  apart  = abs(tB - tA) / eps(F(tA))
  timeOk = tol > 0 ? abs(tB - tA) <= tol * abs(tA) :
           DEVICE  ? apart <= ulps : tA === tB
  extra  = tA === tB ? "" : string("  end time ", round(apart, sigdigits = 3), " ulp apart")
  report(name, result, extra; tol = tol, alsoOk = timeOk, F = F, ulps = ulps)
end

# A row that raises must not take the rest of the file with it. A device
# compile failure is one exception thrown out of one launch, and on a machine
# that has to be booked it is worth exactly as much as the rows after it: this
# reports the row as FAILED, prints the cause, and carries on.
#
# Every row is one call of it, which counts the row and runs it only in its
# part ('--part'); a call inside a row is part of that row. A verdict given
# outside a row would be given by every part, which 'check' and 'report' count
# as a failure.
const ROWS   = Ref(0)
const RAN    = Ref(0)
const IN_ROW = Ref(false)
function guarded(f, name)
  outer = !IN_ROW[]
  if outer
    ROWS[] += 1
    mod(ROWS[] - 1, PART[2]) == PART[1] - 1 || return nothing
    RAN[] += 1
    IN_ROW[] = true
  end
  try
    return f()
  catch err
    global failures += 1
    lines = split(sprint(showerror, err), '\n')
    say("  ", rpad(name, 38), "FAILED", "   ", first(lines[1], 150))
    # A device compiler gives its reason on the lines after the first: the
    # argument that is not a bitstype, or the call it cannot make.
    for line in lines[2:min(end, 12)]
      isempty(strip(line)) || say("      ", first(line, 200))
    end
    return nothing
  finally
    outer && (IN_ROW[] = false)
  end
end

function inRow(name)
  IN_ROW[] && return
  global failures += 1
  say("  ", rpad(name, 38), "FAIL   a verdict outside a row: give it through 'guarded'")
end

function check(name, cond, extra = "")
  inRow(name)
  cond || (global failures += 1)
  say("  ", rpad(name, 38), cond ? "PASS" : "FAIL", "   ", extra)
end

# --------------------------------------------------------------------------
# 1. The three loop forms on their own, so that a launch failure is named
#    before any solver row can blame the physics for it.
# --------------------------------------------------------------------------
# A bare FAIL on a machine one cannot attach a debugger to is worth very little.
function firstDiff(got, want)
  k = findfirst(i -> got[i] != want[i], eachindex(got))
  k === nothing && return ""
  return string("   first differs at ", k, ": ", got[k], " against ", want[k],
                ", ", count(i -> got[i] != want[i], eachindex(got)), " of ",
                length(got), " differ")
end

say("Loop forms:")

guarded("the three loop forms") do
  # The arithmetic is DELIBERATELY exact -- sums and products of small
  # integers, no transcendentals. These rows are about coverage and indexing,
  # and a device's 'sin' need not agree with the host's to the last bit, which
  # would make a row fail for a reason that has nothing to do with the loop
  # form. Where the solver itself is compared the arithmetic is +,-,*,/ and
  # 'sqrt', all of which IEEE pins exactly.
  n    = 1000
  want = zeros(n)
  for c = 3:n-2; want[c] = 2.0 * c + 1.0; end

  a = devZeros(n)
  Oblique.forEachCell(GPU, 3:n-2) do c
    a[c] = 2.0 * c + 1.0
  end
  got = Array(a)
  check("forEachCell covers its range",
        got == want && got[1] == 0.0 && got[n] == 0.0, firstDiff(got, want))

  b     = devZeros(n)
  nch   = Oblique.nChunks(GPU, n)
  work  = devZeros(nch)                     # one slot per chunk, allocated ONCE
  Oblique.forEachChunk(GPU, n) do lo, hi, ic
    for i = lo:hi
      work[ic] = 3.0 * i - 0.5              # the shape the chunk index is for
      b[i]     = work[ic]
    end
  end
  wantB = [3.0 * i - 0.5 for i = 1:n]
  check("forEachChunk covers its range", Array(b) == wantB,
        string(nch, " chunks", firstDiff(Array(b), wantB)))

  # A loop whose scratch is sized for a chunk count of its own runs that many
  # work items, each once.
  for k in (1, 7, n)
    d    = devZeros(n)
    runs = devZeros(k)
    Oblique.forEachChunk(GPU, n, k) do lo, hi, ic
      for i = lo:hi
        d[i] = 3.0 * i - 0.5
      end
      runs[ic] += 1.0
    end
    check("forEachChunk in $k chunks", Array(d) == wantB && all(==(1.0), Array(runs)),
          firstDiff(Array(d), wantB))
  end

  # A loop of costly elements takes one a work item where the arena has room
  # for each one's scratch, the most the room holds where it has less, and the
  # count any chunked loop has where it has not even that.
  least = Oblique.nChunks(GPU, 65536)
  check("scratch chunks as the arena allows",
        Oblique.scratchChunks(GPU, 65536, 600, 600 * 65536) == 65536 &&
        Oblique.scratchChunks(GPU, 65536, 600, 600 * 20000) == 20000 &&
        Oblique.scratchChunks(GPU, 65536, 600, 0) == least &&
        Oblique.scratchChunks(GPU, 2^20, 600, typemax(Int)) == 2^20,
        string(least, " chunks at least"))

  # An exact combiner, so the chunk count cannot change the answer -- which is
  # the property that lets a device chunk differently from a thread.
  f(lo, hi) = (m = Inf; for i = lo:hi; m = min(m, Float64((7 * i) % 1009)); end; m)
  check("reduceChunks == serial, exactly",
        Oblique.reduceChunks(min, Inf, GPU, n) do lo, hi, _; f(lo, hi) end ===
        Oblique.reduceChunks(min, Inf, CPU, n) do lo, hi, _; f(lo, hi) end,
        string(Oblique.nReduceChunks(GPU, n, Float64), " work items against 1"))

  # A value its group combines takes one element a work item, to the most
  # chunks a reduction has; one too wide for a group's local memory comes back
  # one a chunk and takes 64, to fewer chunks; a reduction holding scratch a
  # chunk takes as few items.
  check("a reduction's chunks by its value",
        Oblique.nReduceChunks(GPU, 1000, Float64) == 1000 &&
        Oblique.nReduceChunks(GPU, 1000, Oblique.SolverFailure) == 1000 &&
        Oblique.nReduceChunks(GPU, 2^20, Float64) == 2^20 &&
        Oblique.nReduceChunks(GPU, 2^23, Float64) == 2^22 &&
        Oblique.nReduceChunks(GPU, 1000, NTuple{24,Float64}) == 16 &&
        Oblique.nReduceChunks(GPU, 2^23, NTuple{24,Float64}) == 2^16 &&
        Oblique.scratchReduceItems(GPU, 2^20) == 2^16 && Oblique.scratchReduceItems(GPU, 1000) == 1000 &&
        Oblique.nReduceChunks(CPU, 1000, Float64) == Oblique.nChunks(CPU, 1000) &&
        Oblique.scratchReduceItems(CPU, 2^20) == 2^20)

  check("an empty range launches nothing",
        (Oblique.forEachCell(GPU, 1:0) do c; error("ran"); end;
         Oblique.forEachChunk(GPU, 0) do lo, hi, ic; error("ran"); end;
         Oblique.reduceChunks(min, 7.0, GPU, 0) do lo, hi, _; error("ran"); end) === 7.0)
end

# A reduction's groups: each combines its chunks by a tree in local memory and
# only the groups' results come back, combined in order. With exact combiners
# the answer is the serial one at every size across a chunk's and a group's
# edge, at a group size that is no power of two, and for a value too large for
# local memory, which comes back one a chunk; a sum's is the same each time,
# its order fixed; and a backend bound to a grid reuses its buffers.
guarded("a reduction's groups") do
  n0   = 64 * 256
  data = devZeros(3 * n0 + 17)
  Oblique.forEachCell(GPU, 1:length(data)) do c
    data[c] = Float64((7 * c) % 1009) - 500.0
  end
  host = Array(data)
  minOf(x)   = (lo, hi, _) -> (m = Inf; for i = lo:hi; m = min(m, x[i]); end; m)
  sumOf(x)   = (lo, hi, _) -> (a = 0.0; for i = lo:hi; a += x[i]; end; a)
  failOf(x)  = (lo, hi, _) -> begin
    f = Oblique.SolverFailure()
    for i = lo:hi
      x[i] > 495.0 && (f = Oblique.mergeFailure(f, Oblique.SolverFailure(Oblique.NEGATIVE_PRESSURE, i, x[i])))
    end
    f
  end
  wideOf(x)  = (lo, hi, _) -> ntuple(k -> (a = 0.0; for i = lo:hi; a += k * x[i]; end; a), Val(24))
  wideSum    = (a, b) -> ntuple(k -> a[k] + b[k], Val(24))
  sizes = (1, 63, 64, 65, n0 - 1, n0, n0 + 1, length(data))
  for (label, exec) in (("groups of 256", GPU), ("groups of 100", Oblique.GPUExec(backend; groupsize = 100)))
    exact = all(sizes) do n
      Oblique.reduceChunks(minOf(data), min, Inf, exec, n) === Oblique.reduceChunks(minOf(host), min, Inf, CPU, n) &&
      Oblique.reduceChunks(sumOf(data), +, 0.0, exec, n) === Oblique.reduceChunks(sumOf(host), +, 0.0, CPU, n) &&
      Oblique.reduceChunks(failOf(data), Oblique.mergeFailure, Oblique.SolverFailure(), exec, n) ==
        Oblique.reduceChunks(failOf(host), Oblique.mergeFailure, Oblique.SolverFailure(), CPU, n) &&
      Oblique.reduceChunks(wideOf(data), wideSum, ntuple(_ -> 0.0, Val(24)), exec, n) ===
        Oblique.reduceChunks(wideOf(host), wideSum, ntuple(_ -> 0.0, Val(24)), CPU, n)
    end
    check("reduceChunks, " * label * ", exact", exact,
          string(Oblique.nReduceChunks(exec, length(data), Float64), " chunks at ", length(data), " elements"))
  end

  wave  = devZeros(n0 + 5)
  Oblique.forEachCell(GPU, 1:length(wave)) do c
    wave[c] = sin(0.37 * c) * 10.0^(c % 7)
  end
  s1 = Oblique.reduceChunks(sumOf(wave), +, 0.0, GPU, length(wave))
  s2 = Oblique.reduceChunks(sumOf(wave), +, 0.0, GPU, length(wave))
  sh = Oblique.reduceChunks(sumOf(Array(wave)), +, 0.0, CPU, length(wave))
  check("reduceChunks, a sum's order is fixed", s1 === s2 && abs(s1 - sh) <= 1.0e-13 * sum(abs, Array(wave)),
        string("against serial ", abs(s1 - sh)))

  bound = Oblique.bindDevice(GPU, Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0]))
  Oblique.reduceChunks(sumOf(data), +, 0.0, bound, length(data))
  kept = bound.device.buffers[Float64]
  Oblique.reduceChunks(sumOf(data), +, 0.0, bound, 100)
  Oblique.reduceChunks(sumOf(data), +, 0.0, bound, length(data))
  check("reduceChunks, a bound backend reuses its buffers",
        bound.device.buffers[Float64][1] === kept[1] && bound.device.buffers[Float64][2] === kept[2],
        string(length(kept[2]), " results kept"))
end

# --------------------------------------------------------------------------
# 2. The solver, on every grid type and every physics.
# --------------------------------------------------------------------------
eulerProblem(; flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(), boundary = Oblique.CellBoundary(),
             positivity = Oblique.NoPositivityLimit(), hybrid = Oblique.NoHybrid(), faceQuadrature = Oblique.FaceCentroid()) =
  Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
              Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, positivity = positivity, hybrid = hybrid,
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), boundary = boundary,
                               faceQuadrature = faceQuadrature))

diffusionProblem(fg = Oblique.Uncorrected()) =
  Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
              Oblique.DiffusionFV(faceGradient = fg))

# The arena decides where 'U', 'V' and every stage copy live, so a run
# whose kernels are on a device needs it allocated there. On KA's CPU backend
# this is an ordinary 'Array' and nothing changes; on a real device it is what
# makes the run a device run rather than a kernel launch over host memory.
arenaFor(exec, n; T = Float64) = exec isa Oblique.GPUExec    ? Oblique.Workspace(devZeros(n; T = T)) :
                                 exec isa Oblique.MirrorExec ? Oblique.Workspace(Oblique.mirrorArena(n)) :
                                                           Oblique.Workspace(n; T = T)

# A run on 'g'. A device view belongs to ONE mesh, so the grid is built and
# finished -- boundary conditions and any body included -- before the run binds
# its backend to it.
runOn(problem, scheme, g, exec; control = Oblique.StepControl(cfl = 0.3), callbacks = (),
      T = Float64) =
  Oblique.init(problem, scheme, g; ws = arenaFor(exec, 120 * max(g.nCells, g.nFaces, 8); T = T),
           control = control, exec = exec, callbacks = callbacks)

wallsOn!(g) = for (k, gr) in g.boundaryGroup
  gr.boundaryCondition isa Oblique.Periodic || Oblique.setBC!(g, k, Oblique.SlipWall())
end

# The meshes OpenFOAM made, which 'test/data/openfoam/make.sh' regenerates.
foamMesh(name) = Oblique.readPolyMesh(joinpath(@__DIR__, "data", "openfoam", name))

# The four open boundaries. Every other Euler row closes the box with walls, so
# this is the only one that reaches a condition switching on the local
# characteristics; each builds a face frame per ghost, and three of them carry a
# velocity and a composition sized by the equation.
function openOn!(g)
  Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.0, velocity = [100.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
  Oblique.setBC!(g, :top, Oblique.Pressure(pressure = 1.0e5, density = 1.0, velocity = [0.0, 0.0]))
  Oblique.setBC!(g, :bottom, Oblique.TotalPressure(totalPressure = 1.1e5, totalTemperature = 300.0,
                                           velocity = [0.0, 1.0]))
  return
end

# A boundary relation over several cells, which no shipped condition needs and
# the interface can state: a Dirichlet wall closed with the quadratic through the
# wall value and the two cells inward. It is here because the general form is a
# kernel only while it stays isbits -- 'GhostRelation' carries its arity as a
# TYPE parameter for that reason -- and nothing else in this file would notice
# if that stopped being true. On a CartesianGrid the second cell inward is the
# ghost reflected twice.
struct QuadraticTemperature <: Oblique.BoundaryCondition
  T :: Float64
end

Oblique.ghostRelation(bd::QuadraticTemperature, physics, grid, icell, ighost, dx) =
  Oblique.GhostRelation{2}(Oblique.SmallVec{2,Int64}((icell, 2*icell - ighost)),
                       Oblique.SmallVec{2,Float64}((-2.0, 1/3)), (8/3) * bd.T)

constantTOn!(g) = for k in keys(g.boundaryGroup)
  Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
end

# Walls that conduct through a notional solid, one to a held temperature and
# one to a far field, each face's weights its own.
function conjugateOn!(g)
  constantTOn!(g)
  Oblique.setBC!(g, :left, Oblique.ConjugateWall(thickness = 0.05, conductivity = 2.0, temperature = 280.0))
  Oblique.setBC!(g, :right, Oblique.ConjugateWall(thickness = 0.02, conductivity = 0.5, h = 4.0, farField = 350.0))
end

function quadraticOn!(g)
  Oblique.setBC!(g, :left, QuadraticTemperature(300.0))
  for k in keys(g.boundaryGroup)
    k === :left && continue
    Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
  end
  return
end

# Both axes wrap. A periodic ghost is the one ghost filled from a cell that is
# not its own interior neighbour, and the cell it reads is named by
# 'grid.periodicImage' rather than by the paired group's arrays. The box is
# built periodic, which sets every condition it has.
periodicBox() = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
noConditions!(g) = nothing

# A smooth density wave on a uniform flow, for the periodic rows: it moves, it
# crosses both seams, and it is stable where a blast in a wrapped box is not.
# A uniform state would pass a bit-identity row whatever the backend did.
function waveOn!(integ; u0 = 90.0, v0 = -40.0, P0 = 1.0e5, rho0 = 1.2)
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  U  = zeros(Float64, size(integ.U)...)
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    rho = rho0 * (1 + 0.2 * sin(2pi * x[1]) * sin(2pi * x[2]))
    U[c, L.irho]     = rho
    U[c, L.irhou[1]] = rho * u0
    U[c, L.irhou[2]] = rho * v0
    U[c, L.irhoEt]   = rho * (th.Cv * P0 / (rho * th.R) + 0.5 * (u0^2 + v0^2))
  end
  copyto!(integ.U, U)
  return integ
end

# Written against the centroid, so the field is the same on any mesh a builder
# produces and on any rank count.
# Built on the HOST and copied across in one go, which is the staging the
# scalar audit's very first phase predicted: a driver writing its own initial
# condition cell by cell is host code, and on a device the array it writes is
# not addressable one element at a time. The first step syncs it.
function blastOn!(integ; centre = (0.5, 0.5), radius = 0.2, stream = (0.0, 0.0))
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  U  = zeros(eltype(integ.U), size(integ.U)...)
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    hot = (x[1]-centre[1])^2 + (x[2]-centre[2])^2 < radius^2
    rho = hot ? 1.0   : 0.125
    P   = hot ? 1.0e6 : 1.0e5
    U[c, L.irho]   = rho
    u   = ntuple(i -> get(stream, i, 0.0), length(L.irhou))
    for (i, k) in enumerate(L.irhou); U[c, k] = rho * u[i]; end
    U[c, L.irhoEt] = rho * th.Cv * P / (rho * th.R) + rho * sum(abs2, u) / 2
  end
  copyto!(integ.U, U)
  return integ
end

# The stream through a box of open boundaries: in at the left and the top, out at
# the right and the bottom. 'Pressure' and 'TotalPressure' choose a branch by
# the sign of the normal velocity, and their two subsonic branches differ by
# '2 (c_stated - c) / (gamma - 1)' at zero, the stated gas's sound speed against
# the cell's: a gas at rest beside them sits on that switch, and the sign of a
# round-off picks the branch. The device and the host then answered with
# different branches in the corner by the inlet, 271 apart on a state of 2.5e6.
const OPEN_STREAM = (90.0, -40.0)

# Gas streaming out of the box's centre at four times its sound speed, which
# opens a vacuum there: what the positivity limiter acts on.
function streamsOn!(integ; speed = 4.0)
  g, th, L = integ.grid, integ.physics.thermo, Oblique.layout(integ.physics)
  U  = zeros(eltype(integ.U), size(integ.U)...)
  c0 = sqrt(th.gamma * 1.0e5)
  for c = 1 : g.nCells
    d = Oblique.cellCentroid(g, c) .- 0.5
    r = sqrt(sum(abs2, d))
    u = r > 0 ? speed * c0 .* d ./ r : zero(d)
    U[c, L.irho] = 1.0
    for (i, k) in enumerate(L.irhou); U[c, k] = u[i]; end
    U[c, L.irhoEt] = th.Cv * 1.0e5 / th.R + sum(abs2, u) / 2
  end
  copyto!(integ.U, U)
  return integ
end

# A tracer inside the blast's radius: a scalar for species diffusion to move.
function tracerOn!(integ; centre = (0.5, 0.5), radius = 0.2)
  g, L = integ.grid, Oblique.layout(integ.physics)
  U = Array(integ.U)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    inside = (x[1]-centre[1])^2 + (x[2]-centre[2])^2 < radius^2
    for k in L.irhoS
      U[c, k] = inside ? U[c, L.irho] : zero(eltype(U))
    end
  end
  copyto!(integ.U, U)
  return integ
end

# max |gpu - serial| over owned cells, and Inf if the two meshes disagree, which
# after a regrid is a failure of its own rather than a missing cell.
function worstOf(gA, dA, gB, dB)
  UA, UB = Array(dA.U), Array(dB.U)      # one copy back, not one per cell
  ref = Dict{Int64,Vector{Float64}}()
  for c = 1:gA.nCells
    Oblique.isOwned(gA, c) && (ref[Oblique.domainCellId(gA, c)] = UA[c, :])
  end
  worst = 0.0
  scale = 0.0
  n = 0
  for c = 1:gB.nCells
    Oblique.isOwned(gB, c) || continue
    n += 1
    r  = get(ref, Oblique.domainCellId(gB, c), nothing)
    worst = max(worst, r === nothing ? Inf : maximum(abs, UB[c, :] .- r))
    r === nothing || (scale = max(scale, maximum(abs, r)))
  end
  # The scale is the reference's own largest magnitude, which is what an ulp of
  # the answer is an ulp OF.
  return (n == length(ref) && n > 0) ? (worst, scale) : (Inf, scale)
end

# Run the same case with each backend. 'build(exec)' returns (grid, run).
function bothWays(build, name; tEnd = 1.0e-5, tol = 0.0, F = Float64, ulps = DEVICE_ULPS)
  guarded(name) do
    _bothWays(build, name; tEnd = tEnd, tol = tol, F = F, ulps = ulps)
  end
end

function _bothWays(build, name; tEnd, tol, F, ulps)
  gA, iA = build(CPU)
  gB, iB = build(GPU)
  tA = Oblique.solve!(iA, tEnd)
  tB = Oblique.solve!(iB, tEnd)
  reportRun(name, worstOf(gA, iA, gB, iB), tA, tB; tol = tol, F = F, ulps = ulps)
  return
end

say("Euler:")

for (name, scheme, flux) in (("CartesianGrid, MUSCLHancock + Roe",   Oblique.MUSCLHancock(),  Oblique.RoeFlux()),
                             ("CartesianGrid, MUSCLMidpoint + AUSM", Oblique.MUSCLMidpoint(), Oblique.AUSMFlux()),
                             ("CartesianGrid, LSRK3 + HLLC",         Oblique.LSRK3(),         Oblique.HLLCFlux()),
                             ("CartesianGrid, LSRK4 + SLAU2",        Oblique.LSRK4(),         Oblique.SLAU2Flux()),
                             ("CartesianGrid, MUSCLHancock + AUSM+", Oblique.MUSCLHancock(),  Oblique.AUSMPlusFlux()),
                             ("CartesianGrid, MUSCLHancock + SLAU2", Oblique.MUSCLHancock(),  Oblique.SLAU2Flux()),
                             ("CartesianGrid, MUSCLHancock + HLLC",  Oblique.MUSCLHancock(),  Oblique.HLLCFlux()),
                             ("CartesianGrid, MUSCLHancock + HLLC-LM", Oblique.MUSCLHancock(), Oblique.HLLCLMFlux()),
                             ("CartesianGrid, EulerExplicit + Rusanov", Oblique.EulerExplicit(), Oblique.RusanovFlux()),
                             ("CartesianGrid, SSPRK3 + HLLC-LM",     Oblique.SSPRK3(),        Oblique.HLLCLMFlux()),
                             ("CartesianGrid, SSPRK2 + SLAU2",       Oblique.SSPRK2(),        Oblique.SLAU2Flux()),
                             ("CartesianGrid, EulerExplicit",        Oblique.EulerExplicit(), Oblique.RoeFlux()))
  bothWays(name) do exec
    g  = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = flux), scheme, g, exec))
  end
end

bothWays("CartesianGrid, open boundaries"; tEnd = 1.0e-6) do exec
  g  = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  openOn!(g)
  return g, blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec); stream = OPEN_STREAM)
end

# The four open boundaries answering at their faces ('FaceBoundary'): the
# cells beside them reconstruct from their own side, a 1D limiter's along each
# axis, and each condition answers to the state extrapolated to its faces.
for (name, reconstruction) in (("Barth-Jespersen", Oblique.BarthJespersen()), ("Minmod", Oblique.Minmod()))
  bothWays("CartesianGrid, FaceBoundary, $name"; tEnd = 1.0e-6) do exec
    g  = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    openOn!(g)
    return g, blastOn!(runOn(eulerProblem(reconstruction = reconstruction, boundary = Oblique.FaceBoundary()),
                             Oblique.MUSCLHancock(), g, exec); stream = OPEN_STREAM)
  end
end

# The non-reflecting conditions, whose ghosts and face answers read the cells
# around their own for the transverse terms, a periodic image among them.
for boundary in (Oblique.FaceBoundary(), Oblique.CellBoundary())
  bothWays("CartesianGrid, non-reflecting, $(nameof(typeof(boundary)))"; tEnd = 2.0e-4, ulps = STEPS_ULPS) do exec
    g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (false, true))
    Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [40.0, 0.0], temperature = 300.0, length = 1.0))
    Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = 1.0))
    return g, blastOn!(runOn(eulerProblem(boundary = boundary), Oblique.MUSCLHancock(), g, exec))
  end
end

# The finite-difference space on the box, under a split flux on a periodic wave
# and a Riemann flux through open boundaries, and at order 6 the split form's
# sum along each line, narrowing beside the four open boundaries.
pointValueProblem(flux; order = 2) =
  Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
              Oblique.PointValueFD(order = order, flux = flux))
bothWays("PointValueFD, order 6, open"; tEnd = 3.0e-4, ulps = STEPS_ULPS) do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  openOn!(g)
  return g, waveOn!(runOn(pointValueProblem(Oblique.KEEPFlux(); order = 6), Oblique.SSPRK3(), g, exec))
end
bothWays("PointValueFD, order 6, shocks"; tEnd = 1.0e-6) do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  openOn!(g)
  space = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), positivity = Oblique.PositivityLimiter(),
                           shocks = Oblique.ShockCapturing(weno = Oblique.TENO(projection = Oblique.Characteristic()),
                                                       flux = Oblique.HLLCFlux(),
                                                       sensor = (Oblique.Ducros(), Oblique.TENOSensor())))
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)), space)
  return g, blastOn!(runOn(problem, Oblique.SSPRK3(), g, exec); stream = OPEN_STREAM)
end
# Orders 4 and 8 beside it: a line of the split sum is as long as the order,
# and order 8's, with its transport terms' central differences of order 8, is
# the likeliest to spill a kernel's registers to local memory.
for order in (4, 8)
  bothWays("PointValueFD, order $order, open"; tEnd = 3.0e-4, ulps = STEPS_ULPS) do exec
    g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    openOn!(g)
    return g, waveOn!(runOn(pointValueProblem(Oblique.KEEPFlux(); order = order), Oblique.SSPRK3(), g, exec))
  end
end
for order in (6, 8)
  bothWays("PointValueFD, order $order, viscous"; tEnd = 3.0e-4, ulps = STEPS_ULPS) do exec
    g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    for s in (:left, :right, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = 300.0)); end
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [20.0, 0.0], temperature = 320.0))
    physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                               transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72))
    problem = Oblique.Problem(physics, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux()))
    return g, waveOn!(runOn(problem, Oblique.SSPRK3(), g, exec))
  end
end
bothWays("PointValueFD, KEEP, periodic"; tEnd = 3.0e-4, ulps = STEPS_ULPS) do exec
  g = periodicBox()
  return g, waveOn!(runOn(pointValueProblem(Oblique.KEEPFlux()), Oblique.SSPRK3(), g, exec))
end
bothWays("PointValueFD, HLLC, open"; tEnd = 1.0e-6) do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  openOn!(g)
  return g, blastOn!(runOn(pointValueProblem(Oblique.HLLCFlux()), Oblique.SSPRK3(), g, exec); stream = OPEN_STREAM)
end

# A graded box, whose geometry its axes hold in arrays the device's copy of the
# mesh carries: a 1D limiter along each axis and a multidimensional one, and
# periodic across a graded axis.
for (name, reconstruction) in (("Minmod", Oblique.Minmod()), ("Barth-Jespersen", Oblique.BarthJespersen()))
  bothWays("graded CartesianGrid, FaceBoundary, $name"; tEnd = 1.0e-6) do exec
    g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0];
                          grading = (Oblique.Grading([(0.5, 0.5, 3.0), (0.5, 0.5, 1 / 3)]), 4.0))
    openOn!(g)
    return g, blastOn!(runOn(eulerProblem(reconstruction = reconstruction, boundary = Oblique.FaceBoundary()),
                             Oblique.MUSCLHancock(), g, exec); stream = OPEN_STREAM)
  end
end
bothWays("graded CartesianGrid, periodic"; tEnd = 3.0e-4, ulps = STEPS_ULPS) do exec
  g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, 1), periodic = (true, true))
  return g, waveOn!(runOn(eulerProblem(; reconstruction = Oblique.Minmod()), Oblique.MUSCLHancock(), g, exec))
end

# Periodic, which no other row reaches: the ghost fill reads another cell's
# state and the slope copy reads another cell's slope, and both once read
# them out of the paired boundary group's host arrays. A 1D limiter, because a
# doubly periodic serial grid does not fill its diagonal corner ghosts and a
# multidimensional limiter reads them.
bothWays("CartesianGrid, periodic"; tEnd = 3.0e-4, ulps = STEPS_ULPS) do exec
  g = periodicBox()
  return g, waveOn!(runOn(eulerProblem(; reconstruction = Oblique.Minmod()), Oblique.MUSCLHancock(), g, exec))
end

# The split fluxes, which take the cells' own states and add no dissipation, on
# a smooth wave across the periodic box.
for (name, flux) in (("KEEP", Oblique.KEEPFlux()), ("Ranocha", Oblique.RanochaFlux()))
  bothWays("CartesianGrid, periodic, $name"; tEnd = 3.0e-4, ulps = STEPS_ULPS) do exec
    g = periodicBox()
    return g, waveOn!(runOn(eulerProblem(; flux = flux, reconstruction = Oblique.CellStates()), Oblique.SSPRK3(), g, exec))
  end
end

# The WENO reconstructions, five cells along each face's normal through the box's
# strides, narrowed beside a wall, component by component and on the
# characteristics.
for (name, weno) in (("WENO-JS", Oblique.WENOJS()), ("WENO-Z", Oblique.WENOZ()),
                     ("WENO-Z char", Oblique.WENOZ(projection = Oblique.Characteristic())),
                     ("TENO char", Oblique.TENO(projection = Oblique.Characteristic())))
  bothWays("CartesianGrid, $name + HLLC") do exec
    g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = Oblique.HLLCFlux(), reconstruction = weno),
                             Oblique.SSPRK3(), g, exec))
  end
end

# CENO and CWENOZ: the quadratic fit of every cell on its stencil, the
# fallback's slopes, CWENOZ's sectors and weights, and the faces' quadratic
# states, on the three meshes, the unstructured grid's moments through its
# faces; and CWENOZ's fluxes at the faces' Gauss points.
for (label, reconstruction, quadrature) in (("CENO + HLLC", Oblique.CENO(cutoff = 10.0), Oblique.FaceCentroid()),
                                            ("CWENOZ + HLLC", Oblique.CWENOZ(), Oblique.FaceCentroid()),
                                            ("CWENOZ, Gauss", Oblique.CWENOZ(), Oblique.GaussPoints())),
    (name, gridOf) in (("CartesianGrid", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])),
                       ("OctreeGrid, refined",
                        () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5, refine = (p, l) -> p[1] < 0.5)),
                       ("UnstructGrid, skewed",
                        () -> (vc = zeros(13, 11, 2);
                               for i = 1:13, j = 1:11
                                 vc[i, j, 1] = (i - 1) / 12 + 0.02 * sin(2.0 * j) * (1 < i < 13)
                                 vc[i, j, 2] = (j - 1) / 10 + 0.02 * cos(3.0 * i) * (1 < j < 11)
                               end;
                               Oblique.UnstructGrid(vc))))
  bothWays("$name, $label") do exec
    g = gridOf()
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                                          faceQuadrature = quadrature), Oblique.SSPRK3(), g, exec))
  end
end

# A 1D limiter's ratio from the upwind cell's gradient: the gradient of every
# cell, the cells beside a condition, and each face's two states from their own
# cells, on the three meshes, in the primitive variables.
for (name, gridOf) in (("CartesianGrid", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])),
                       ("OctreeGrid, refined",
                        () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5, refine = (p, l) -> p[1] < 0.5)),
                       ("UnstructGrid, skewed",
                        () -> (vc = zeros(13, 11, 2);
                               for i = 1:13, j = 1:11
                                 vc[i, j, 1] = (i - 1) / 12 + 0.02 * sin(2.0 * j) * (1 < i < 13)
                                 vc[i, j, 2] = (j - 1) / 10 + 0.02 * cos(3.0 * i) * (1 < j < 11)
                               end;
                               Oblique.UnstructGrid(vc))))
  bothWays("$name, VanLeer upwind gradient + HLLC") do exec
    g = gridOf()
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(ratio = Oblique.UpwindGradient()),
                                          boundary = Oblique.FaceBoundary()), Oblique.SSPRK3(), g, exec))
  end
  # Barth and Jespersen's bound at the faces' centroids, direction by
  # direction, and widened, and Venkatakrishnan's there: on the box each point
  # formed from the cell's own index.
  bothWays("$name, multidirectional BJ at the faces + HLLC") do exec
    g = gridOf()
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = Oblique.HLLCFlux(),
                                          reconstruction = Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())),
                                          boundary = Oblique.FaceBoundary()), Oblique.MUSCLHancock(), g, exec))
  end
  bothWays("$name, BJ at the faces, widened + Roe") do exec
    g = gridOf()
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = Oblique.RoeFlux(),
                                          reconstruction = Oblique.BarthJespersen(points = Oblique.FaceCentroids(), coefficient = 0.5),
                                          boundary = Oblique.FaceBoundary()), Oblique.SSPRK3(), g, exec))
  end
  bothWays("$name, Venkatakrishnan at the faces + SLAU2") do exec
    g = gridOf()
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = Oblique.SLAU2Flux(),
                                          reconstruction = Oblique.Venkatakrishnan(0.3; points = Oblique.FaceCentroids()),
                                          boundary = Oblique.FaceBoundary()), Oblique.MUSCLHancock(), g, exec))
  end
end

# The hybrid: the sensor's gradient and the faces it passes to KEEP's flux.
for (name, gridOf, reconstruction, scheme, sensor) in
    (("CartesianGrid, hybrid, TENO", () -> Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]),
      Oblique.TENO(projection = Oblique.Characteristic()), Oblique.SSPRK3(), (Oblique.Ducros(), Oblique.TENOSensor())),
     ("OctreeGrid, hybrid, BJ", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4),
      Oblique.BarthJespersen(), Oblique.MUSCLHancock(), Oblique.Ducros()))
  bothWays(name; tEnd = 1.0e-4, ulps = STEPS_ULPS) do exec
    g = gridOf()
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                                           hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux(), sensor = sensor)), scheme, g, exec))
  end
end

# The positivity limiter where it acts, on gas streaming apart into a vacuum.
for (name, gridOf, reconstruction, scheme) in
    (("CartesianGrid, positivity, WENO-Z", () -> Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]),
      Oblique.WENOZ(projection = Oblique.Characteristic()), Oblique.SSPRK3()),
     ("OctreeGrid, positivity, BJ", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4),
      Oblique.BarthJespersen(), Oblique.MUSCLHancock()))
  bothWays(name; tEnd = 1.5e-4, ulps = STEPS_ULPS) do exec
    g = gridOf()
    wallsOn!(g)
    return g, streamsOn!(runOn(eulerProblem(; flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                                             positivity = Oblique.PositivityLimiter()), scheme, g, exec))
  end
end

bothWays("UnstructGrid, MUSCLHancock + Roe") do exec
  vc = zeros(13, 11, 2)
  for i = 1:13, j = 1:11
    vc[i,j,1] = (i-1)/12
    vc[i,j,2] = (j-1)/10
  end
  g = Oblique.UnstructGrid(vc)
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec))
end

# SLAU2 reads the tangential velocity, which only a rotated face frame mixes.
bothWays("UnstructGrid, MUSCLHancock + SLAU2") do exec
  vc = zeros(13, 11, 2)
  for i = 1:13, j = 1:11
    vc[i,j,1] = (i-1)/12 + 0.02 * sin(2.0 * j)
    vc[i,j,2] = (j-1)/10
  end
  g = Oblique.UnstructGrid(vc)
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem(; flux = Oblique.SLAU2Flux()), Oblique.MUSCLHancock(), g, exec))
end

# The central-upwind flux reads the normal velocity through the wave speeds.
bothWays("UnstructGrid, MUSCLHancock + central-upwind") do exec
  vc = zeros(13, 11, 2)
  for i = 1:13, j = 1:11
    vc[i,j,1] = (i-1)/12 + 0.02 * sin(2.0 * j)
    vc[i,j,2] = (j-1)/10
  end
  g = Oblique.UnstructGrid(vc)
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem(; flux = Oblique.CentralUpwindFlux()), Oblique.MUSCLHancock(), g,
                           exec))
end

# A duct, Anderson's nozzle: the gather adds the pressure on its wall, and a 1D
# TVD limiter reconstructs on the face-based mesh.
bothWays("Duct, MUSCLHancock + VanLeer + Roe"; tEnd = 1.0e-4) do exec
  g = Oblique.UnstructGrid(range(0.0, 3.0, length = 61); area = x -> 1 + 2.2 * (x - 1.5)^2)
  wallsOn!(g)
  physics = Oblique.Euler(dim = 1, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                                                  gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  integ = runOn(problem, Oblique.MUSCLHancock(), g, exec)
  L, th = Oblique.layout(physics), physics.thermo
  U = zeros(eltype(integ.U), size(integ.U)...)
  for c = 1:g.nCells
    hot = Oblique.cellCentroid(g, c)[1] < 0.9
    rho, P = hot ? (4.0, 4.0e5) : (1.0, 1.0e5)
    U[c, L.irho], U[c, L.irhoEt] = rho, rho * th.Cv * P / (rho * th.R)
  end
  copyto!(integ.U, U)
  return g, integ
end

# The same nozzle fed from a reservoir and answering at its two open faces
# ('FaceBoundary'), the cells beside them taking a one-sided slope.
bothWays("Duct from a reservoir, FaceBoundary"; tEnd = 1.0e-4, ulps = STEPS_ULPS) do exec
  g = Oblique.UnstructGrid(range(0.0, 3.0, length = 61); area = x -> 1 + 2.2 * (x - 1.5)^2)
  Oblique.setBC!(g, :left, Oblique.TotalPressure(totalPressure = 1.0e5, totalTemperature = 300.0,
                                         velocity = [0.0]))
  Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 0.6e5))
  physics = Oblique.Euler(dim = 1, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                                                  gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                                                  boundary = Oblique.FaceBoundary()))
  integ = runOn(problem, Oblique.MUSCLHancock(), g, exec)
  L, th = Oblique.layout(physics), physics.thermo
  # Already flowing, at a definite fraction of the reservoir's speed: at rest the
  # reservoir's face sits on its inflow's switch, and one ulp of noise on the host
  # moved this row by 8e12 ulps.
  U = zeros(eltype(integ.U), size(integ.U)...)
  for c = 1:g.nCells
    P = 1.0e5 - 0.4e5 * Oblique.cellCentroid(g, c)[1] / 3
    U[c, L.irho], U[c, L.irhou[1]] = 1.2, 1.2 * 50.0
    U[c, L.irhoEt] = 1.2 * th.Cv * P / (1.2 * th.R) + 1.2 * 50.0^2 / 2
  end
  copyto!(integ.U, U)
  return g, integ
end

# Meshes OpenFOAM made: 3D polyhedra, concave ones among them, and polyhedra
# cyclic on every side, whose serial grid fills its halo by exchanging with
# itself, a pack and an unpack on the device.
eulerProblem3D(; flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
               faceQuadrature = Oblique.FaceCentroid()) =
  Oblique.Problem(Oblique.Euler(dim = 3, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
              Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, faceQuadrature = faceQuadrature,
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
bothWays("OpenFOAM polyhedra, MUSCLHancock") do exec
  g = foamMesh("polyhedra3D")
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem3D(), Oblique.MUSCLHancock(), g, exec))
end
bothWays("OpenFOAM polyhedra, CWENOZ, Gauss") do exec
  g = foamMesh("polyhedra3D")
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem3D(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CWENOZ(),
                                          faceQuadrature = Oblique.GaussPoints()), Oblique.SSPRK3(), g, exec))
end
bothWays("OpenFOAM polyhedra, Minmod upwind gradient") do exec
  g = foamMesh("polyhedra3D")
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem3D(flux = Oblique.HLLCFlux(), reconstruction = Oblique.Minmod(ratio = Oblique.UpwindGradient())),
                           Oblique.SSPRK3(), g, exec))
end
bothWays("OpenFOAM polyhedra, multidirectional BJ at the faces") do exec
  g = foamMesh("polyhedra3D")
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem3D(flux = Oblique.HLLCFlux(),
                                          reconstruction = Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids()))),
                           Oblique.MUSCLHancock(), g, exec))
end
bothWays("OpenFOAM periodic, SLAU2"; tEnd = 3.0e-4, ulps = STEPS_ULPS) do exec
  g = foamMesh("cyclicCube4")
  return g, waveOn!(runOn(eulerProblem3D(flux = Oblique.SLAU2Flux()), Oblique.MUSCLHancock(), g, exec))
end

bothWays("OctreeGrid, refined, MUSCLHancock + Roe") do exec
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                      refine = (p, l) -> p[1] < 0.5)
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec))
end

# A regrid rebuilds the mesh in place, so everything the backend
# derived from the mesh is rebuilt with it, inside the time loop. The
# grid is ATTACHED here, which is what makes this a device row rather than a
# run reading the host's arrays.
const IP    = Oblique.layout(eulerProblem().physics).iP
const ADAPT = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, IP)),
                             interval = 1, refineAbove = 0.2, coarsenBelow = 0.05,
                             maxLevel = 5)
regridding(adapt) = adapt === nothing ? () : (Oblique.Regrid(adapt),)

bothWays("OctreeGrid, adaptive (regrid)") do exec
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5)
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec;
                           callbacks = regridding(ADAPT)))
end

bothWays("cut cells + redistribution"; tEnd = 1.0e-6) do exec
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  wallsOn!(g)
  # after the body: embedding changes the mesh
  return g, blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec);
                     centre = (0.15, 0.15), radius = 0.1)
end

# A Float32 state, the type a device runs fastest in. The mesh stays Float64 and
# is converted where it meets the state, so a cut mesh's arbitrary normals are
# converted too; on a device the rows are held to ulps of Float32.
for (name, flux) in (("Roe", Oblique.RoeFlux()), ("AUSM+", Oblique.AUSMPlusFlux()),
                     ("SLAU2", Oblique.SLAU2Flux()), ("HLLC-LM", Oblique.HLLCLMFlux()),
                     ("central-upwind", Oblique.CentralUpwindFlux()))
  bothWays("CartesianGrid, MUSCLHancock + $name, Float32"; F = Float32) do exec
    g  = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    wallsOn!(g)
    return g, blastOn!(runOn(eulerProblem(; flux = flux), Oblique.MUSCLHancock(), g, exec;
                             T = Float32))
  end
end

bothWays("cut cells + redistribution, Float32"; tEnd = 1.0e-6, F = Float32) do exec
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  wallsOn!(g)
  return g, blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec; T = Float32);
                     centre = (0.15, 0.15), radius = 0.1)
end

# Navier-Stokes: the transport term's cell gradient, its face loop and the
# viscous step, with no-slip walls on the box, one of them moving and the rest
# isothermal, and on a cut body.
const VISCOUS = Oblique.Problem(
  Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                   transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2),
                                                  Pr = 0.7)),
  Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                   faceGradient = Oblique.Corrected()))

# A recycled inflow: the plane gathered on the host each step and its rescaled
# state written to the inflow's faces, which the device reads, under PISO and
# in the compressible spaces.
function recycledOn(g, exec, problem, scheme, inflow, station, thickness, average, state!)
  for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Oblique.Periodic && continue
    Oblique.setBC!(g, k, k == :left ? inflow : k == :bottom ? Oblique.NoSlipWall() : Oblique.SlipWall())
  end
  rec   = Oblique.Recycling(station = station, thickness = thickness, average = average)
  integ = runOn(problem, scheme, g, exec; control = Oblique.StepControl(cfl = 0.5), callbacks = (rec,))
  U = zeros(eltype(integ.U), size(integ.U)...)
  state!(U, g, problem.physics)
  copyto!(integ.U, U)
  return integ
end

bothWays("Navier-Stokes, CartesianGrid, recycled inflow"; tEnd = 2.0e-6, ulps = STEPS_ULPS) do exec
  g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [0.06, 0.02]; grading = (1.0, 4.0))
  physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1005.0, gamma = 1.4),
                             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.71))
  problem = Oblique.Problem(physics, VISCOUS.space)
  integ = recycledOn(g, exec, problem, Oblique.SSPRK3(), Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [50.0, 0.0]),
                     0.04, 0.008, 1.0e-4, (U, g, physics) -> for c = 1:g.nCells
                       x = Oblique.cellCentroid(g, c)
                       T = 300.0 + 10 * exp(-x[2] / 0.005)
                       Oblique.setConservedFromPrimitive!(physics, U, c, 1.0e5 / (287.14285714285717 * T),
                                                      [50 * tanh(264.67 * x[2]) + 0.5 * sin(300 * x[1]), 0.0], T,
                                                      Float64[])
                     end)
  return g, integ
end

bothWays("Navier-Stokes, CartesianGrid, no-slip walls") do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0]) :
                                 Oblique.NoSlipWall(temperature = 300.0))
  end
  return g, blastOn!(runOn(VISCOUS, Oblique.MUSCLHancock(), g, exec))
end

bothWays("Navier-Stokes, cut cells, no-slip body"; tEnd = 1.0e-6) do exec
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :body ? Oblique.NoSlipWall() : Oblique.SlipWall())
  end
  return g, blastOn!(runOn(VISCOUS, Oblique.MUSCLHancock(), g, exec);
                     centre = (0.15, 0.15), radius = 0.1)
end

# Walls that conduct through a notional solid, the wall's temperature from the
# balance at each face, Sutherland's conductivity taken at it by passes.
const SUTHERLAND_VISCOUS = Oblique.Problem(
  Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                       transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.7)),
  VISCOUS.space)

bothWays("Navier-Stokes, CartesianGrid, conjugate walls"; ulps = STEPS_ULPS) do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0]) :
                         Oblique.NoSlipWall(temperature = Oblique.ConjugateWall(thickness = 1.0e-3, conductivity = 0.05,
                                                                                h = 30.0, farField = 350.0)))
  end
  return g, blastOn!(runOn(SUTHERLAND_VISCOUS, Oblique.MUSCLHancock(), g, exec))
end

bothWays("Navier-Stokes, CartesianGrid, conjugate modelled walls"; ulps = STEPS_ULPS) do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  w = Oblique.ConjugateWall(thickness = 1.0e-3, conductivity = 0.05, temperature = 320.0)
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top    ? Oblique.NoSlipWall(velocity = [50.0, 0.0], model = Oblique.WallFunction()) :
                         k == :bottom ? Oblique.NoSlipWall(temperature = w, model = Oblique.EquilibriumWall()) :
                                        Oblique.NoSlipWall(temperature = w, model = Oblique.WallFunction()))
  end
  return g, blastOn!(runOn(SUTHERLAND_VISCOUS, Oblique.MUSCLHancock(), g, exec))
end

# A wall model: each modelled wall face's shear and heat flux from the law of
# the wall, Spalding's solved by Newton's method and Kader's, whose 'exp' and
# 'log' a device implements in its own way, on the box, a moving lid among
# them, and on a cut body.
bothWays("Navier-Stokes, CartesianGrid, modelled walls"; ulps = STEPS_ULPS) do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0], model = Oblique.WallFunction()) :
                                 Oblique.NoSlipWall(temperature = 300.0, model = Oblique.WallFunction()))
  end
  return g, blastOn!(runOn(VISCOUS, Oblique.MUSCLHancock(), g, exec))
end

bothWays("Navier-Stokes, CartesianGrid, equilibrium walls"; ulps = STEPS_ULPS) do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0], model = Oblique.EquilibriumWall()) :
                                 Oblique.NoSlipWall(temperature = 300.0, model = Oblique.EquilibriumWall()))
  end
  return g, blastOn!(runOn(VISCOUS, Oblique.MUSCLHancock(), g, exec))
end

bothWays("Navier-Stokes, cut cells, modelled body"; tEnd = 1.0e-6, ulps = STEPS_ULPS) do exec
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :body ? Oblique.NoSlipWall(temperature = 350.0, model = Oblique.WallFunction()) :
                                  Oblique.SlipWall())
  end
  return g, blastOn!(runOn(VISCOUS, Oblique.MUSCLHancock(), g, exec);
                     centre = (0.15, 0.15), radius = 0.1)
end

# A subgrid model: the eddy viscosity of each cell from the transport term's
# gradients, its faces' means, zero on the no-slip walls, and the step's limit
# with it, on the box and on a cut body under the largest spacing.
subgridProblem(filter) = Oblique.Problem(
  Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                   transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7,
                                                  subgrid = Oblique.Smagorinsky(filter = filter))),
  VISCOUS.space)

bothWays("Smagorinsky's model, CartesianGrid") do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0]) :
                     k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall(temperature = 300.0))
  end
  return g, blastOn!(runOn(subgridProblem(Oblique.CubeRootVolume()), Oblique.MUSCLHancock(), g, exec))
end

# The other pointwise models, whose eddy viscosity is a longer function of the
# gradient, the Sigma model's through an inverse cosine.
for (name, subgrid) in (("WALE", Oblique.WALE()), ("Vreman's model", Oblique.Vreman()),
                        ("the Sigma model", Oblique.Sigma()))
  bothWays("$name, 3D CartesianGrid"; tEnd = 2.0e-5) do exec
    problem = Oblique.Problem(
      Oblique.NavierStokes(dim = 3, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                       transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7,
                                                      subgrid = subgrid)),
      VISCOUS.space)
    g = Oblique.CartesianGrid([10, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0, 0.0]) : Oblique.NoSlipWall())
    end
    return g, blastOn!(runOn(problem, Oblique.MUSCLHancock(), g, exec))
  end
end

# The dynamic model: the test filter's two passes, the exchange between them and
# the clipped coefficient, on the box in 3D and on a cut body.
bothWays("the dynamic Smagorinsky model, 3D CartesianGrid"; tEnd = 2.0e-5) do exec
  problem = Oblique.Problem(
    Oblique.NavierStokes(dim = 3, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                     transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7,
                                                    subgrid = Oblique.DynamicSmagorinsky())),
    VISCOUS.space)
  g = Oblique.CartesianGrid([10, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0, 0.0]) : Oblique.NoSlipWall())
  end
  return g, blastOn!(runOn(problem, Oblique.MUSCLHancock(), g, exec))
end

bothWays("the dynamic Smagorinsky model, cut cells"; tEnd = 1.0e-6) do exec
  problem = Oblique.Problem(
    Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                     transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7,
                                                    subgrid = Oblique.DynamicSmagorinsky(average = Oblique.NoAverage()))),
    VISCOUS.space)
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :body ? Oblique.NoSlipWall() : Oblique.SlipWall())
  end
  return g, blastOn!(runOn(problem, Oblique.MUSCLHancock(), g, exec);
                     centre = (0.15, 0.15), radius = 0.1)
end

# The Lagrangian average: the contractions of the step's start, the averages'
# relaxation in each stage's source and their floor.
bothWays("the dynamic Smagorinsky model, Lagrangian average, 3D CartesianGrid"; tEnd = 2.0e-5,
         ulps = STEPS_ULPS) do exec
  problem = Oblique.Problem(
    Oblique.NavierStokes(dim = 3, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                     transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7,
                                                    subgrid = Oblique.DynamicSmagorinsky(average = Oblique.LagrangianAverage()))),
    VISCOUS.space)
  g = Oblique.CartesianGrid([10, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0, 0.0]) : Oblique.NoSlipWall())
  end
  return g, blastOn!(runOn(problem, Oblique.MUSCLHancock(), g, exec))
end

# The k-equation: the subgrid energy's eddy viscosity from the state, its
# production and dissipation from the stage's gradients as the source's second
# member, its transport, its isotropic stress and its floor.
for (name, sgs) in (("the k-equation", Oblique.KEquation()), ("the dynamic k-equation", Oblique.DynamicKEquation()))
bothWays("$name, CartesianGrid") do exec
  problem = Oblique.Problem(
    Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                     transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7,
                                                    subgrid = sgs)),
    VISCOUS.space)
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [50.0, 0.0]) :
                     k == :left ? Oblique.SlipWall() : Oblique.NoSlipWall())
  end
  integ = blastOn!(runOn(problem, Oblique.MUSCLHancock(), g, exec))
  L = Oblique.layout(problem.physics)
  U = Array(integ.U)
  for c = 1 : g.nCells
    U[c, L.irhoK[1]] = U[c, L.irho] * 1.0e3 * (1 + Oblique.cellCentroid(g, c)[1])
  end
  copyto!(integ.U, U)
  return g, integ
end
end

bothWays("Smagorinsky's model, cut cells"; tEnd = 1.0e-6) do exec
  g  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :body ? Oblique.NoSlipWall() : Oblique.SlipWall())
  end
  return g, blastOn!(runOn(subgridProblem(Oblique.MaxSpacing()), Oblique.MUSCLHancock(), g, exec);
                     centre = (0.15, 0.15), radius = 0.1)
end

# Species diffusion beside viscosity: a composite transport model, each member
# reading its own block of the gradients, and a passive scalar for it to move.
const VISCOUS_SPECIES = Oblique.Problem(
  Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4),
                   passiveScalars = 1,
                   transport = Oblique.CompositeTransport(
                     Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7),
                     Oblique.FickianDiffusion(diffusivity = 5.0e-2))),
  Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                   faceGradient = Oblique.Corrected()))

bothWays("Navier-Stokes and species diffusion, CartesianGrid") do exec
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.NoSlipWall())
  end
  return g, tracerOn!(blastOn!(runOn(VISCOUS_SPECIES, Oblique.MUSCLHancock(), g, exec)))
end

# A reacting gas: the one-step reaction, a source a stage adds, and the clamp
# that holds its composition in [0, 1] after every stage, on a hot kernel in a
# fresh mixture that burns through within the run; and at order 6 the flame's
# gas, viscous with its composition diffusing, burning between a non-reflecting
# inlet and outlet on a strip periodic across, built as a one-rank
# decomposition so it reaches across through its halo.
const BURNING_GAS = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
const BURNING     = Oblique.OneStepReaction(A = 5.5e8, Ta = 5.0e3)

# The flame's rate in the hot kernel is 3e7 per second, which a step of 1e-5 s
# takes as an explosion: one ulp a step on the host spread that row by 200 to
# 310 ulps in nine steps. A tenth of a step's worth burns it through the run.
const MILD_BURNING = Oblique.OneStepReaction(A = 5.0e5, Ta = 5.0e3)

# A state of '(T, u, Y)' at each centroid, at one pressure, built on the host.
function burningOn!(integ, field; P0 = 1.0e5)
  g, physics = integ.grid, integ.physics
  U = zeros(Float64, size(integ.U)...)
  for c = 1 : g.nCells
    T, u, Y = field(Oblique.cellCentroid(g, c))
    rho = P0 / (Oblique.gasConstant(physics.thermo; Y = [Y]) * T)
    Oblique.setConservedFromPrimitive!(physics, U, c, rho, u, T, [Y])
  end
  copyto!(integ.U, U)
  return integ
end

bothWays("a reacting gas, MUSCLHancock + Roe"; tEnd = 1.0e-4, ulps = STEPS_ULPS) do exec
  problem = Oblique.Problem(Oblique.Euler(dim = 2, nScalars = 1, thermo = BURNING_GAS, source = MILD_BURNING),
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  wallsOn!(g)
  hot(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 < 0.04
  return g, burningOn!(runOn(problem, Oblique.MUSCLHancock(), g, exec),
                       x -> hot(x) ? (1800.0, [0.0, 0.0], 0.3) : (300.0, [0.0, 0.0], 0.0))
end

# The non-reflecting conditions on an unstructured mesh carrying a scalar, as
# the Gamba scramjet's are: each sets every variable of its ghost at once from
# the characteristics, the outlet's an opening that bounds no slope, and on a
# device each variable of a cell beside them is limited in a work item of its
# own. A hot blob carrying the scalar straddles the outlet.
for boundary in (Oblique.FaceBoundary(), Oblique.CellBoundary())
  bothWays("UnstructGrid, non-reflecting, scalar, $(nameof(typeof(boundary)))"; tEnd = 5.0e-4,
           ulps = STEPS_ULPS) do exec
    problem = Oblique.Problem(Oblique.Euler(dim = 2, nScalars = 1, thermo = BURNING_GAS),
                          Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                           reconstructVars = Oblique.PrimitiveVars(), boundary = boundary))
    vc = zeros(17, 13, 2)
    for i = 1:17, j = 1:13
      vc[i,j,1] = (i-1)/16 + 0.02 * sin(2.0 * j)
      vc[i,j,2] = (j-1)/12
    end
    g = Oblique.UnstructGrid(vc)
    Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [40.0, 0.0], temperature = 300.0, Y = [0.0],
                                                length = 1.0))
    Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = 1.0))
    Oblique.setBC!(g, :bottom, Oblique.SlipWall())
    Oblique.setBC!(g, :top, Oblique.SlipWall())
    blob(x) = (x[1] - 0.9)^2 + (x[2] - 0.5)^2 < 0.06
    return g, burningOn!(runOn(problem, Oblique.SSPRK3(), g, exec),
                         x -> blob(x) ? (900.0, [40.0, 10.0], 0.7) : (300.0, [40.0, 0.0], 0.0))
  end
end

# The double flux: each cell's frozen gas in a table on the device, each face's
# two fluxes, the shocks' flags, every later stage's state with the gas's own
# energies and the step's restored, on a burning gas whose burnt part has
# another heat capacity, on the box and a refined tree.
const TWO_GASES = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Cp_b = 1400.0, gamma_b = 1.25, Q = 1.0e6)
for (name, gridOf) in (("CartesianGrid, double flux", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])),
                       ("OctreeGrid, double flux", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                                                        refine = (p, l) -> p[1] < 0.5)))
  bothWays(name; tEnd = 1.0e-4, ulps = STEPS_ULPS) do exec
    problem = Oblique.Problem(Oblique.Euler(dim = 2, nScalars = 1, thermo = TWO_GASES, source = MILD_BURNING),
                          Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                           reconstructVars = Oblique.PrimitiveVars(), doubleFlux = Oblique.DoubleFlux()))
    g = gridOf()
    wallsOn!(g)
    hot(x) = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 < 0.04
    return g, burningOn!(runOn(problem, Oblique.SSPRK2(), g, exec),
                         x -> hot(x) ? (1800.0, [40.0, 20.0], 0.6) : (300.0, [40.0, 20.0], 0.0))
  end
end

# Each cell's chemistry as its own reactor, integrated by Rodas5P in a chunk's
# scratch: the Jacobian, the LU and the stages on the device, each cell's
# substep kept. On the CPU backend it is the host bit for bit; on a device it
# is held to the integrator's tolerance, a substep accepted on one and not the
# other once a contracted multiply-add moves the error test's last bit.
const LI_GAS_MECH = Oblique.readCantera(joinpath(@__DIR__, "data", "mechanisms", "li2003", "li2003.yaml"))
function chemistryOn(exec, method = Oblique.Rodas5P())
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(LI_GAS_MECH), source = Oblique.Kinetics(LI_GAS_MECH))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CellStates(),
                                                  gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [0.01, 0.01])
  wallsOn!(g)
  integ = Oblique.init(problem, Oblique.SSPRK3(), g; ws = arenaFor(exec, 2000 * g.nFaces), control = Oblique.StepControl(cfl = 0.4),
                   exec = exec)
  Y = Oblique.composition(LI_GAS_MECH; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    T = 1100.0 + 400.0 * exp(-sum(abs2, x .- 0.005) / 0.003^2)
    rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, U, c, rho, [0.0, 0.0], T, Y)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  substep = exec === CPU ? zeros(g.nCells) : devZeros(g.nCells)
  for _ = 1:3
    Oblique.reactCells!(method, integ.problem.physics, integ.U, integ.V, 1.0e-5, substep, g, integ.data.ws, integ.exec)
    Oblique.sync!(integ)
  end
  return g, integ
end
# Strang's split step around SSPRK3, the reaction's halves on the device
# between the inner scheme's stages, its substeps the scheme's state: the CPU
# backend the host bit for bit, a device to the integrator's tolerance.
function splitOn(exec, integrator = Oblique.Rodas5P())
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(LI_GAS_MECH), source = Oblique.Kinetics(LI_GAS_MECH))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                  reconstructVars = Oblique.PrimitiveVars()))
  g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [0.01, 0.01])
  wallsOn!(g)
  integ = Oblique.init(problem, Oblique.Strang(Oblique.SSPRK3(); integrator = integrator), g; ws = arenaFor(exec, 2000 * g.nFaces),
                   control = Oblique.StepControl(cfl = 0.4), exec = exec)
  Y = Oblique.composition(LI_GAS_MECH; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    T = 1000.0 + 1000.0 * exp(-sum(abs2, x .- 0.005) / 0.002^2)
    rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, U, c, rho, [0.0, 0.0], T, Y)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  return g, integ
end
# A mixture's transport: each cell's viscosity, conductivity and species'
# diffusivities a field of the stage on the device, each face's species' fluxes
# with their correction velocity, between no-slip walls, on the box and a
# refined tree; mixture-averaged, and at constant Lewis numbers with the light
# species' Soret effect.
const LI_RATIOS = Oblique.ThermalDiffusionRatios(LI_GAS_MECH)
boxOf()  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0e-3, 1.0e-3])
treeOf() = Oblique.OctreeGrid([0.0, 0.0], [1.0e-3, 1.0e-3]; level = 3, maxLevel = 4, refine = (p, l) -> p[1] < 0.5e-3)
mixtureAveraged(fits, fluid) = Oblique.MixtureAveraged(fits)
lewisSoret(fits, fluid) = Oblique.ConstantLewis(fluid, 0.3 .+ 0.1 .* (1:length(LI_GAS_MECH.species)); soret = LI_RATIOS)
for (name, gridOf, speciesOf) in (("CartesianGrid, mixture transport", boxOf, mixtureAveraged),
                                  ("OctreeGrid, mixture transport", treeOf, mixtureAveraged),
                                  ("CartesianGrid, constant Lewis numbers, Soret", boxOf, lewisSoret))
  bothWays(name; tEnd = 2.0e-8, ulps = STEPS_ULPS) do exec
    fits  = Oblique.TransportFits(LI_GAS_MECH)
    fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
    physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(LI_GAS_MECH),
                               transport = Oblique.CompositeTransport(fluid, speciesOf(fits, fluid)))
    problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                                    gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                    faceGradient = Oblique.Corrected(),
                                                    reconstructVars = Oblique.PrimitiveVars()))
    g = gridOf()
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, Oblique.NoSlipWall())
    end
    integ = Oblique.init(problem, Oblique.SSPRK3(), g; ws = arenaFor(exec, 2000 * max(g.nCells, g.nFaces)),
                     control = Oblique.StepControl(cfl = 0.3), exec = exec)
    fuel = Oblique.composition(LI_GAS_MECH; X = ["H2" => 1.0, "N2" => 1.0])
    air  = Oblique.composition(LI_GAS_MECH; X = ["O2" => 0.21, "N2" => 0.79])
    U = zeros(Float64, size(integ.U)...)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c) ./ 1.0e-3
      s = (1 + sin(2pi * x[1]) * sin(pi * x[2])) / 2
      T = 400.0 + 800.0 * s
      Y = s .* fuel .+ (1 - s) .* air
      rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
      Oblique.setConservedFromPrimitive!(physics, U, c, rho, [0.0, 0.0], T, Y)
    end
    copyto!(integ.U, U)
    Oblique.sync!(integ)
    return g, integ
  end
end

# A frozen mixture, hydrogen against air under HLLC with Barth and
# Jespersen's limiter on the primitive variables, on the box and a refined tree.
for (name, gridOf) in (("CartesianGrid, frozen mixture", boxOf), ("OctreeGrid, frozen mixture", treeOf))
  bothWays(name; tEnd = 2.0e-8, ulps = STEPS_ULPS) do exec
    physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(LI_GAS_MECH))
    problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                                    gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                    reconstructVars = Oblique.PrimitiveVars()))
    g = gridOf()
    wallsOn!(g)
    integ = Oblique.init(problem, Oblique.SSPRK3(), g; ws = arenaFor(exec, 2000 * max(g.nCells, g.nFaces)),
                     control = Oblique.StepControl(cfl = 0.4), exec = exec)
    fuel = Oblique.composition(LI_GAS_MECH; X = ["H2" => 1.0, "N2" => 1.0])
    air  = Oblique.composition(LI_GAS_MECH; X = ["O2" => 0.21, "N2" => 0.79])
    U = zeros(Float64, size(integ.U)...)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c) ./ 1.0e-3
      s = (1 + tanh((x[1] - 0.5 - 0.1 * sin(2pi * x[2])) / 0.1)) / 2
      T = 300.0 + 900.0 * s
      Y = s .* fuel .+ (1 - s) .* air
      rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
      Oblique.setConservedFromPrimitive!(physics, U, c, rho, [50.0 * (2s - 1), 20.0], T, Y)
    end
    copyto!(integ.U, U)
    Oblique.sync!(integ)
    return g, integ
  end
end

# A flame: the mechanism's kinetics split by Strang's splitting around SSPRK3
# and its mixture-averaged transport with the Soret effect, a hot kernel in a
# stoichiometric mixture, on the box and on a tree that regrids about the
# temperature's jumps: the CPU backend the host bit for bit, a device to the
# integrator's tolerance.
function flameOn(exec, gridOf, adaptation)
  fits  = Oblique.TransportFits(LI_GAS_MECH)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
  physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(LI_GAS_MECH), source = Oblique.Kinetics(LI_GAS_MECH),
                             transport = Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits; soret = LI_RATIOS)))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                  faceGradient = Oblique.Corrected(), reconstructVars = Oblique.PrimitiveVars()))
  g = gridOf()
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.SlipWall())
  end
  callbacks = adaptation === nothing ? () : (Oblique.Regrid(adaptation),)
  integ = Oblique.init(problem, Oblique.Strang(Oblique.SSPRK3()), g; ws = arenaFor(exec, 4000 * max(g.nCells, g.nFaces)),
                   control = Oblique.StepControl(cfl = 0.4), exec = exec, callbacks = callbacks)
  Y = Oblique.composition(LI_GAS_MECH; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c) ./ 1.0e-3
    T = 1000.0 + 1200.0 * exp(-sum(abs2, x .- 0.5) / 0.04)
    rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, U, c, rho, [0.0, 0.0], T, Y)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  return g, integ
end
const FLAME_REGRID = Oblique.Adaptation(criterion = Oblique.JumpCriterion(s -> view(s.V, :, 1)), refineAbove = 0.1,
                                    coarsenBelow = 0.02, minLevel = 3, maxLevel = 4, interval = 2)
for (name, gridOf, adaptation) in (("CartesianGrid, a flame, Strang, Soret", boxOf, nothing),
                                   ("OctreeGrid, a flame that regrids", treeOf, FLAME_REGRID))
  guarded(name) do
    gA, iA = flameOn(CPU, gridOf, adaptation)
    gB, iB = flameOn(GPU, gridOf, adaptation)
    tA = Oblique.solve!(iA, 4.0e-8)
    tB = Oblique.solve!(iB, 4.0e-8)
    reportRun(name, worstOf(gA, iA, gB, iB), tA, tB; tol = DEVICE ? 1.0e-6 : 0.0)
  end
end

# Each with Rodas5P and with alpha-QSS, whose cells hold no Jacobian or LU.
for (name, method) in (("Rodas5P", Oblique.Rodas5P()), ("alpha-QSS", Oblique.AlphaQSS()))
  guarded("Strang's split step, SSPRK3 + $name") do
    gA, iA = splitOn(CPU, method)
    gB, iB = splitOn(GPU, method)
    tA = Oblique.solve!(iA, 5.0e-7)
    tB = Oblique.solve!(iB, 5.0e-7)
    reportRun("Strang's split step, SSPRK3 + $name", worstOf(gA, iA, gB, iB), tA, tB;
              tol = DEVICE ? 1.0e-6 : 0.0)
  end

  guarded("cells' chemistry, $name") do
    gA, iA = chemistryOn(CPU, method)
    gB, iB = chemistryOn(GPU, method)
    reportRun("cells' chemistry, $name", worstOf(gA, iA, gB, iB), 0.0, 0.0; tol = DEVICE ? 1.0e-6 : 0.0)
  end
end

# The order a device's chemistry visits its cells in: by index on a box of a
# few cells, and on one of 160 000 cells of 53 species by cost, sorted into
# arrays the grid's device copy keeps, so that a half step allocates none on
# the device; by index on the same box of 13 species.
guarded("the cell order keeps its arrays") do
  small = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  byIndex = Oblique.costOrder(small, devZeros(small.nCells), Oblique.bindDevice(GPU, small), 53) == 1:small.nCells
  g = Oblique.CartesianGrid([400, 400], [0.0, 0.0], [1.0, 1.0])
  exec = Oblique.bindDevice(GPU, g)
  owned = Oblique.ownedCells(g)
  h = zeros(g.nCells)
  for c in owned
    h[c] = c % 4 == 0 ? 0.0 : 2.0^(-(c % 5) - 10)
  end
  sub = devZeros(g.nCells)
  copyto!(sub, h)
  first  = Oblique.costOrder(g, sub, exec, 53)
  second = Oblique.costOrder(g, sub, exec, 53)
  byIndex = byIndex && Oblique.costOrder(g, sub, exec, 13) == 1:g.nCells
  want = sort(owned; by = c -> (h[c] > 0 ? exponent(h[c]) : typemin(Int), c))
  check("the cell order keeps its arrays", byIndex && first === second && Array(second) == want,
        firstDiff(Array(second), want))
end

# The ghosts that bound a boundary cell's slope depend on the mesh and the
# conditions alone: a backend bound to the grid keeps them from one gradient to
# the next, the same mask as the host fills, and fills them again once a
# condition is set; an unbound backend fills them in the arena each time.
guarded("the slopes' bounding ghosts are kept") do
  g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k === :left ? Oblique.Zerograd() : Oblique.SlipWall())
  end
  exec  = Oblique.bindDevice(GPU, g)
  ws    = Oblique.Workspace(devZeros(4 * g.nCells))
  host  = Array(Oblique.boundingGhosts(Oblique.FaceBoundary(), g, Oblique.Workspace(4 * g.nCells), CPU))
  first = Oblique.boundingGhosts(Oblique.FaceBoundary(), g, ws, exec)
  again = Oblique.boundingGhosts(Oblique.FaceBoundary(), g, ws, exec)
  same  = first === again && Array(first) == host && count(==(2), host) > 0 && count(==(1), host) > 0
  Oblique.setBC!(g, :left, Oblique.SlipWall())
  after = Oblique.boundingGhosts(Oblique.FaceBoundary(), g, ws, exec)
  wall  = Array(Oblique.boundingGhosts(Oblique.FaceBoundary(), g, Oblique.Workspace(4 * g.nCells), CPU))
  check("the slopes' bounding ghosts are kept",
        same && after !== first && Array(after) == wall && count(==(2), wall) == 0 &&
        !Oblique.keepsBuffers(GPU) && Oblique.keepsBuffers(exec) && !Oblique.keepsBuffers(CPU))
end

bothWays("PointValueFD, order 6, burning"; tEnd = 1.0e-6, ulps = STEPS_ULPS) do exec
  mu, LX, SL = 2.5e-4, 0.8e-3, 17.34
  rho0    = 1.0e5 / (Oblique.gasConstant(BURNING_GAS; Y = [0.0]) * 300.0)
  physics = Oblique.NavierStokes(dim = 2, thermo = BURNING_GAS, nScalars = 1, source = BURNING,
                             transport = Oblique.CompositeTransport(
                               Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.72),
                               Oblique.FickianDiffusion(diffusivity = mu / (rho0 * 0.72))))
  problem = Oblique.Problem(physics, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  scheme  = Oblique.SSPRK3()
  dec = Oblique.CartesianDecomposition([16, 12], [0.0, 0.0], [LX, 0.75 * LX]; nRanks = 1,
                                   periodic = (false, true), haloDepth = Oblique.haloDepth(problem, scheme))
  g = Oblique.partitionedGrid(dec, 0)
  Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [SL, 0.0], temperature = 300.0, Y = [0.0],
                                              length = LX, sigma = 40.0))
  Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = LX))
  front(x) = (1 + tanh((x[1] - 0.4 * LX - 0.05 * LX * sin(2pi * x[2] / (0.75 * LX))) / 4.0e-5)) / 2
  return g, burningOn!(runOn(problem, scheme, g, exec; control = Oblique.StepControl(cfl = 1.0)),
                       x -> (300.0 + 1000.0 * front(x), [SL * (1 + 3.3 * front(x)), 0.0], front(x)))
end

# Burgers, a physics that wrote none of the loops. Its flux is taken in the
# global frame, the branch of the face kernel no Euler row reaches, and a cut
# mesh gives it arbitrary normals.
const BURGERS = Oblique.Problem(Oblique.Burgers(direction = [1.0, 0.5]),
                            Oblique.FiniteVolume(flux = Oblique.GodunovFlux(),
                                             reconstruction = Oblique.BarthJespersen(),
                                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
const BURGERS_ADAPT = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, 1)),
                                     interval = 2, refineAbove = 0.1, coarsenBelow = 0.03,
                                     maxLevel = 5)

function bumpOn!(integ)
  g = integ.grid
  U = zeros(Float64, size(integ.U)...)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    U[c, 1] = exp(-30.0 * ((x[1] - 0.35)^2 + (x[2] - 0.4)^2))
  end
  copyto!(integ.U, U)
  return integ
end

bothWays("Burgers, cut cells"; tEnd = 0.2) do exec
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.62, 0.52], 0.1); names = :body)
  for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
  return g, bumpOn!(runOn(BURGERS, Oblique.MUSCLHancock(), g, exec))
end

bothWays("Burgers, adaptive (regrid)"; tEnd = 0.2) do exec
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5)
  for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
  return g, bumpOn!(runOn(BURGERS, Oblique.MUSCLHancock(), g, exec;
                          callbacks = regridding(BURGERS_ADAPT)))
end

# The vector Burgers equation, the rotated frame's other physics, under
# Rusanov's flux on a doubly periodic box: the gradient of a potential, through
# the time its shocks form.
bothWays("vector Burgers, periodic"; tEnd = 0.05) do exec
  problem = Oblique.Problem(Oblique.VectorBurgers(dim = 2),
                        Oblique.FiniteVolume(flux = Oblique.RusanovFlux(), reconstruction = Oblique.VanLeer(),
                                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  g = Oblique.CartesianGrid([16, 8], [0.0, 0.0], [2.0, 1.0]; periodic = (true, true))
  integ = runOn(problem, Oblique.MUSCLHancock(), g, exec)
  U = zeros(Float64, size(integ.U)...)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    U[c, 1] = pi * cos(pi * x[1]) * cos(2pi * x[2])
    U[c, 2] = -2pi * sin(pi * x[1]) * sin(2pi * x[2])
  end
  copyto!(integ.U, U)
  return g, integ
end

# Incompressible flow under PISO: its two operators' applies and ghost rows,
# the corrections, the projection that builds a flux on a new mesh, a slip
# body's coupling constants and an inflow read at each face's centroid. Both
# solves are Jacobi at a fixed sweep count, which reduces nothing, except in
# the BiCGStab row, steered by its sums. 'DirectLU', PISO's default pressure
# solver, factorises on the host and is refused on a device by name.
say("Incompressible flow, PISO:")

incompressible(; fg = Oblique.Uncorrected(), mu = 0.01,
               convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
               velocityCorrection = Oblique.CellGradient(), subgrid = Oblique.NoSubgrid(),
               courant = Oblique.IsotropicCourant(), gradient = Oblique.LeastSquares(Oblique.WideNeighbours())) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = mu, subgrid = subgrid),
              Oblique.PressureVelocityFV(convection = convection,
                                     faceGradient = fg, velocityCorrection = velocityCorrection,
                                     courant = courant, gradient = gradient))
pisoJacobi(td = Oblique.BackwardEuler()) =
  Oblique.PISO(timeDerivative = td, momentumSolver = Oblique.Jacobi(nSweeps = 30),
           pressureSolver = Oblique.Jacobi(nSweeps = 200))
const PISO_KRYLOV = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(),
                                                           tol = 1e-12,
                                                           norm = Oblique.ScaledMaxNorm()),
                             pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(),
                                                           tol = 1e-12, maxIter = 2000))
const CAVITY_ADAPT = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, 1);
                                                                    epsilon = 0.01),
                                    minLevel = 3, maxLevel = 5, refineAbove = 0.2,
                                    coarsenBelow = 0.05, interval = 2)

lidOn!(g; wall = Oblique.ResolvedWall()) = for k in keys(g.boundaryGroup)
  Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0], model = wall) :
                               Oblique.NoSlipWall(model = wall))
end

# A state built on the host and copied across: the velocity 'u0', at rest
# unless given.
function streamOn!(integ; u0 = 0.0)
  U = zeros(eltype(integ.U), size(integ.U)...)
  U[:, 1] .= u0
  copyto!(integ.U, U)
  return integ
end

# The cavity from rest on 'g'. Under the faces' Courant measure a lid moving
# along its own face sets no step, so that row bounds it.
cavityOn(g, exec; scheme = pisoJacobi(), fg = Oblique.Uncorrected(), T = Float64, callbacks = (),
         convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
         velocityCorrection = Oblique.CellGradient(), subgrid = Oblique.NoSubgrid(),
         courant = Oblique.IsotropicCourant(), maxStep = Inf,
         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), wall = Oblique.ResolvedWall()) =
  (lidOn!(g; wall = wall); streamOn!(runOn(incompressible(fg = fg, convection = convection,
                                             velocityCorrection = velocityCorrection,
                                             subgrid = subgrid, courant = courant,
                                             gradient = gradient),
                              scheme, g, exec; T = T,
                              control = Oblique.StepControl(cfl = 1.0, maxStep = maxStep),
                              callbacks = callbacks)))

skewedGrid() = (vc = zeros(11, 11, 2);
                for i = 1:11, j = 1:11
                  xi, eta = (i - 1) / 10, (j - 1) / 10
                  vc[i, j, 1] = xi + 0.05 * sin(pi * xi) * sin(2pi * eta)
                  vc[i, j, 2] = eta + 0.05 * sin(pi * eta) * sin(2pi * xi)
                end;
                Oblique.UnstructGrid(vc))
refinedTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                               refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
const CYLINDER_BODY = Oblique.Sphere([0.7, 1.0], 0.2)

# A uniform stream past a slip cylinder in a channel, on cut cells.
function cylinderOn(exec; scheme = pisoJacobi())
  g = Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = 4, maxLevel = 5,
                     refine = (x, l) -> abs(Oblique.signedDistance(CYLINDER_BODY, x, 0.0)) < 0.25)
  Oblique.embedBoundary!(g, CYLINDER_BODY; names = :body, redistribute = false)
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom, :body); Oblique.setBC!(g, s, Oblique.SlipWall()); end
  return g, streamOn!(runOn(incompressible(fg = Oblique.Corrected()), scheme, g, exec;
                            control = Oblique.StepControl(cfl = 1.0)); u0 = 1.0)
end

# A channel whose inflow is a parabola read at each face's centroid.
parabola(x) = (4.0 * x[2] * (1.0 - x[2]), 0.0)
function channelOn(exec)
  g = Oblique.CartesianGrid([24, 12], [0.0, 0.0], [2.0, 1.0])
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = parabola))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall()); end
  return g, streamOn!(runOn(incompressible(mu = 0.05), pisoJacobi(), g, exec;
                            control = Oblique.StepControl(cfl = 1.0)))
end

function recycledPISOOn(exec)
  g = Oblique.CartesianGrid([12, 10, 6], [0.0, 0.0, 0.0], [6.0, 2.0, 1.0]; grading = (1.0, 4.0, 1.0),
                        periodic = (false, false, true))
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1.0e-3),
                        Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  return g, recycledOn(g, exec, problem, pisoJacobi(), Oblique.VelocityInlet(velocity = [1.0, 0.0, 0.0]), 4.0, 0.7,
                       1.0, (U, g, physics) -> for c = 1:g.nCells
                         x = Oblique.cellCentroid(g, c)
                         U[c, 1] = tanh(2.6467 * x[2]) + 0.05 * sin(2pi * x[3]) * x[2] * exp(-x[2])
                       end)
end
bothWays(recycledPISOOn, "PISO, CartesianGrid, recycled inflow"; tEnd = 0.2, ulps = PISO_ULPS)

bothWays("PISO, CartesianGrid, Jacobi"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  return g, cavityOn(g, exec)
end
bothWays("PISO, CartesianGrid, BiCGStab"; tEnd = 0.1, tol = 1.0e-9) do exec
  g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  return g, cavityOn(g, exec; scheme = PISO_KRYLOV)
end
bothWays("PISO, refined tree, corrected, BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected())
end
bothWays("PISO, UnstructGrid, corrected"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = skewedGrid()
  return g, cavityOn(g, exec; fg = Oblique.Corrected())
end
bothWays("PISO, refined tree, WALE, corrected, BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(), subgrid = Oblique.WALE())
end
# A wall model under PISO: each modelled wall face's viscosity in the momentum
# operators the law's, with no subgrid model and with one.
bothWays("PISO, refined tree, modelled walls, corrected, BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(),
                     wall = Oblique.WallFunction())
end
bothWays("PISO, refined tree, equilibrium walls"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; fg = Oblique.Corrected(), wall = Oblique.EquilibriumWall())
end
bothWays("PISO, UnstructGrid, modelled walls, WALE"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = skewedGrid()
  return g, cavityOn(g, exec; fg = Oblique.Corrected(), subgrid = Oblique.WALE(), wall = Oblique.WallFunction())
end
bothWays("PISO, refined tree, dynamic Smagorinsky, corrected, BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(),
                     subgrid = Oblique.DynamicSmagorinsky())
end
bothWays("PISO, refined tree, Lagrangian dynamic Smagorinsky, corrected, BDF2"; tEnd = 0.1,
         ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(),
                     subgrid = Oblique.DynamicSmagorinsky(average = Oblique.LagrangianAverage()))
end
for (name, sgs) in (("k-equation", Oblique.KEquation()), ("dynamic k-equation", Oblique.DynamicKEquation()))
  bothWays("PISO, refined tree, $name, corrected, BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
    g = refinedTree()
    integ = cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(), subgrid = sgs)
    U = Array(integ.U)
    U[:, 4] .= 1.0e-2
    copyto!(integ.U, U)
    return g, integ
  end
end
bothWays("PISO, UnstructGrid, Sigma model, symmetric"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = skewedGrid()
  return g, cavityOn(g, exec; fg = Oblique.Corrected(), convection = Oblique.Central(),
                     velocityCorrection = Oblique.SymmetryPreserving(), subgrid = Oblique.Sigma(filter = Oblique.MaxSpacing()))
end
bothWays("PISO, UnstructGrid, the faces' Courant measure"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = skewedGrid()
  return g, cavityOn(g, exec; fg = Oblique.Corrected(), courant = Oblique.FaceCourant(), maxStep = 0.02)
end
# The turbulent channel's configuration in 3D: a box periodic along the stream
# and across it, built as a one-rank decomposition so it reaches across through
# its halo, graded to its walls, driven by a uniform force, under central
# convection, the symmetry-preserving coupling, the faces' Courant measure, BDF2
# and WALE's model.
function channel3DOn(exec; callbacks = ())
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1 / 180,
                                                       subgrid = Oblique.WALE(),
                                                       force = Oblique.UniformForce((1.0, 0.0, 0.0))),
                        Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                               velocityCorrection = Oblique.SymmetryPreserving(),
                                               gradient = Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                                               courant = Oblique.FaceCourant()))
  scheme = pisoJacobi(Oblique.BDF2())
  wall(s) = (1 + tanh(1.8 * (2s - 1)) / tanh(1.8)) / 2
  dec = Oblique.CartesianDecomposition([8, 12, 6], [0.0, -1.0, 0.0], [2pi, 1.0, pi]; nRanks = 1,
                                   periodic = (true, false, true), grading = (1, wall, 1),
                                   haloDepth = Oblique.haloDepth(problem, scheme))
  g = Oblique.partitionedGrid(dec, 0)
  for s in (:bottom, :top); Oblique.setBC!(g, s, Oblique.NoSlipWall()); end
  integ = runOn(problem, scheme, g, exec; control = Oblique.StepControl(cfl = 0.5), callbacks = callbacks)
  U = zeros(Float64, size(integ.U)...)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    d = 1 - x[2]^2
    U[c, 1] = 15.0 * d + 2.0 * sin(2 * x[1]) * cos(2 * x[3]) * d
    U[c, 2] = 0.5 * sin(x[1]) * cos(2 * x[3]) * d^2
    U[c, 3] = 1.5 * cos(x[1]) * sin(2 * x[3]) * d
  end
  copyto!(integ.U, U)
  return g, integ
end
bothWays(channel3DOn, "PISO, a periodic graded channel, WALE"; tEnd = 0.1, ulps = PISO_ULPS)

# The same channel with a running average of the velocity and three of its
# products, its sums in the run's storage, advanced by a loop over the owned
# cells: the average compared with the host's beside the state.
channelAverage() = Oblique.RunningAverage([1, 2, 3]; products = [(1, 1), (1, 2), (2, 2)])
averagedChannelOn(exec) = channel3DOn(exec; callbacks = (channelAverage(),))
guarded("PISO, the channel, a running average") do
  gA, iA = averagedChannelOn(CPU)
  gB, iB = averagedChannelOn(GPU)
  tA = Oblique.solve!(iA, 0.1)
  tB = Oblique.solve!(iB, 0.1)
  AA, AB = Oblique.average(iA.callbacks[1]), Oblique.average(iB.callbacks[1])
  worst, scale = worstOf(gA, iA, gB, iB)
  reportRun("PISO, the channel, a running average",
            (max(worst, maximum(abs, AB .- AA)), max(scale, maximum(abs, AA))), tA, tB; ulps = PISO_ULPS)
end

# Field-based RunningAverage, statistic fields, gradients and velocity-gradient
# fields on the 3D channel with WALE, evaluated on the device.
channelFieldAverage() = Oblique.RunningAverage(
  [Oblique.DensityField(), Oblique.VelocityField(), Oblique.PressureField(),
   Oblique.EddyViscosityField()];
  products = [(Oblique.VelocityField(), Oblique.VelocityField()),
              (Oblique.DensityField(), Oblique.VelocityField())],
  every = 2)
guarded("PISO, the channel, field RunningAverage, gradients and statistics") do
  gA, iA = channel3DOn(CPU; callbacks = (channelFieldAverage(),))
  gB, iB = channel3DOn(GPU; callbacks = (channelFieldAverage(),))
  tA = Oblique.solve!(iA, 0.1)
  tB = Oblique.solve!(iB, 0.1)
  avgA, avgB = iA.callbacks[1], iB.callbacks[1]
  worst, scale = worstOf(gA, iA, gB, iB)
  AA, AB = Oblique.average(avgA), Oblique.average(avgB)
  worst = max(worst, maximum(abs, AB .- AA))
  scale = max(scale, maximum(abs, AA))
  statFields = (
    (Oblique.MeanField(avgA, Oblique.VelocityField()), Oblique.MeanField(avgB, Oblique.VelocityField())),
    (Oblique.RMSField(avgA, Oblique.VelocityField()), Oblique.RMSField(avgB, Oblique.VelocityField())),
    (Oblique.CovarianceField(avgA, Oblique.VelocityField(), Oblique.VelocityField()),
     Oblique.CovarianceField(avgB, Oblique.VelocityField(), Oblique.VelocityField())),
    (Oblique.ProductMeanField(avgA, Oblique.VelocityField(), Oblique.VelocityField()),
     Oblique.ProductMeanField(avgB, Oblique.VelocityField(), Oblique.VelocityField())),
    (Oblique.FavreMeanField(avgA, Oblique.VelocityField()), Oblique.FavreMeanField(avgB, Oblique.VelocityField())),
    (Oblique.GradientField(Oblique.MeanField(avgA, Oblique.VelocityField())),
     Oblique.GradientField(Oblique.MeanField(avgB, Oblique.VelocityField()))),
    (Oblique.VorticityField(), Oblique.VorticityField()),
    (Oblique.QCriterionField(), Oblique.QCriterionField()),
    (Oblique.DilatationField(), Oblique.DilatationField()),
  )
  for (fA, fB) in statFields
    vA = Oblique.evaluateField(iA, fA)
    vB = Oblique.evaluateField(iB, fB)
    worst = max(worst, maximum(abs, vB .- vA))
    scale = max(scale, maximum(abs, vA))
  end
  reportRun("PISO, the channel, field RunningAverage, gradients and statistics",
            (worst, scale), tA, tB; ulps = PISO_ULPS)
end

# Compressible flow with Smagorinsky subgrid: predefined fields, CellField,
# GradientField, RunningAverage of gradients and statistic fields on device.
guarded("CartesianGrid, compressible fields, gradients and RunningAverage") do
  tr   = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72, subgrid = Oblique.Smagorinsky())
  phys = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4), transport = tr)
  sp   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(),
                              reconstruction = Oblique.BarthJespersen(),
                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                              faceGradient = Oblique.Corrected())
  prob = Oblique.Problem(phys, sp)
  L    = Oblique.layout(phys)
  makeAvg() = Oblique.RunningAverage(
    [Oblique.DensityField(), Oblique.VelocityField(), Oblique.TemperatureField(),
     Oblique.GradientField(Oblique.VelocityField())];
    products = [(Oblique.DensityField(), Oblique.VelocityField()),
                (Oblique.VelocityField(), Oblique.VelocityField())],
    every = 2)
  function build(exec)
    g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 0.8]; periodic = (true, true))
    integ = runOn(prob, Oblique.EulerExplicit(), g, exec;
                  control = Oblique.StepControl(cfl = 0.2), callbacks = (makeAvg(),))
    Uh = zeros(eltype(integ.U), g.nCells, Oblique.nVars(phys))
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      Oblique.setConservedFromPrimitive!(phys, Uh, c, 1.0 + 0.1 * sin(2pi * x[1]),
                                         [50.0 + 15.0 * sin(2pi * x[2]), -20.0 + 10.0 * cos(2pi * x[1])],
                                         300.0 + 30.0 * cos(2pi * x[1]), Float64[])
    end
    copyto!(integ.U, Uh)
    Oblique.sync!(integ)
    return g, integ
  end
  gA, iA = build(CPU)
  gB, iB = build(GPU)
  for _ = 1 : 4
    Oblique.step!(iA); Oblique.step!(iB)
  end
  Oblique.sync!(iA); Oblique.sync!(iB)
  avgA, avgB = iA.callbacks[1], iB.callbacks[1]
  worst, scale = worstOf(gA, iA, gB, iB)
  ke = Oblique.CellField("KE", (u, v) -> v[L.iu2] / 2)
  for (fA, fB) in (
      (Oblique.DensityField(), Oblique.DensityField()),
      (Oblique.VelocityField(), Oblique.VelocityField()),
      (Oblique.PressureField(), Oblique.PressureField()),
      (Oblique.TemperatureField(), Oblique.TemperatureField()),
      (Oblique.MachField(), Oblique.MachField()),
      (Oblique.EddyViscosityField(), Oblique.EddyViscosityField()),
      (ke, ke),
      (Oblique.VorticityField(), Oblique.VorticityField()),
      (Oblique.QCriterionField(), Oblique.QCriterionField()),
      (Oblique.DilatationField(), Oblique.DilatationField()),
      (Oblique.MeanField(avgA, Oblique.VelocityField()), Oblique.MeanField(avgB, Oblique.VelocityField())),
      (Oblique.RMSField(avgA, Oblique.VelocityField()), Oblique.RMSField(avgB, Oblique.VelocityField())),
      (Oblique.ProductMeanField(avgA, Oblique.VelocityField(), Oblique.VelocityField()),
       Oblique.ProductMeanField(avgB, Oblique.VelocityField(), Oblique.VelocityField())),
      (Oblique.FavreMeanField(avgA, Oblique.VelocityField()), Oblique.FavreMeanField(avgB, Oblique.VelocityField())),
      (Oblique.GradientField(Oblique.MeanField(avgA, Oblique.VelocityField())),
       Oblique.GradientField(Oblique.MeanField(avgB, Oblique.VelocityField()))),
      (Oblique.MeanField(avgA, Oblique.GradientField(Oblique.VelocityField())),
       Oblique.MeanField(avgB, Oblique.GradientField(Oblique.VelocityField()))))
    vA = Oblique.evaluateField(iA, fA)
    vB = Oblique.evaluateField(iB, fB)
    worst = max(worst, maximum(abs, vB .- vA))
    scale = max(scale, maximum(abs, vA))
  end
  reportRun("CartesianGrid, compressible fields, gradients and RunningAverage",
            (worst, scale), iA.t, iB.t)
end
bothWays("PISO, UnstructGrid, Central"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = skewedGrid()
  return g, cavityOn(g, exec; fg = Oblique.Corrected(), convection = Oblique.Central())
end
bothWays("PISO, refined tree, CWENOZ"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; convection = Oblique.WENOUpwind(Oblique.CWENOZ()))
end
bothWays("PISO, UnstructGrid, CWENOZ"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = skewedGrid()
  return g, cavityOn(g, exec; convection = Oblique.WENOUpwind(Oblique.CWENOZ()))
end
# A 1D limiter's face values from the upwind cell's gradient, the cells beside
# the walls fitted again with their ghosts.
bothWays("PISO, refined tree, VanLeer upwind gradient, corrected, BDF2"; tEnd = 0.1,
         ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(),
                     convection = Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient())),
                     gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
end
bothWays("PISO, UnstructGrid, VanLeer upwind gradient, corrected"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = skewedGrid()
  return g, cavityOn(g, exec; fg = Oblique.Corrected(),
                     convection = Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient())),
                     gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
end
# Linear upwind's gradient bounded direction by direction at the faces'
# centroids, and at the faces' centroids within a widened range.
bothWays("PISO, refined tree, multidirectional BJ at the faces, corrected, BDF2"; tEnd = 0.1,
         ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(),
                     convection = Oblique.LinearUpwind(Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids()))))
end
bothWays("PISO, UnstructGrid, BJ at the faces, widened, corrected"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = skewedGrid()
  return g, cavityOn(g, exec; fg = Oblique.Corrected(),
                     convection = Oblique.LinearUpwind(Oblique.BarthJespersen(points = Oblique.FaceCentroids(), coefficient = 0.5)))
end
bothWays("PISO, CartesianGrid, multidirectional BJ at the faces, BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()),
                     convection = Oblique.LinearUpwind(Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids()))))
end
bothWays("PISO, refined tree, Venkatakrishnan at the faces, widened, corrected"; tEnd = 0.1,
         ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; fg = Oblique.Corrected(),
                     convection = Oblique.LinearUpwind(Oblique.Venkatakrishnan(0.3; points = Oblique.FaceCentroids(),
                                                                       coefficient = 0.5)))
end
bothWays("PISO, refined tree, symmetric, BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(),
                     convection = Oblique.Central(), velocityCorrection = Oblique.SymmetryPreserving())
end
bothWays("PISO, adaptive (regrid), BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
  return g, cavityOn(g, exec; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(),
                     callbacks = (Oblique.Regrid(CAVITY_ADAPT),))
end
bothWays(cylinderOn, "PISO, cut cells, slip body"; tEnd = 0.2, ulps = PISO_ULPS)

# A vortex on polyhedra OpenFOAM made, cyclic on every side, with the corrected
# face gradient's non-orthogonal passes.
bothWays("PISO, OpenFOAM periodic, corrected"; tEnd = 0.05, ulps = PISO_ULPS) do exec
  g = foamMesh("cyclicCube4")
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 0.01),
                        incompressible(fg = Oblique.Corrected()).space)
  integ = runOn(problem, pisoJacobi(), g, exec; control = Oblique.StepControl(cfl = 1.0))
  U = zeros(eltype(integ.U), size(integ.U)...)
  for c = 1:g.nCells
    x = 2pi .* Oblique.cellCentroid(g, c)
    U[c, 1], U[c, 2], U[c, 3] = sin(x[1]) * cos(x[2]), -cos(x[1]) * sin(x[2]), 0.3 * sin(x[1] + x[2])
  end
  copyto!(integ.U, U)
  return g, integ
end
bothWays(channelOn, "PISO, inflow profile"; tEnd = 0.2, ulps = PISO_ULPS)

# A dye under BDF2 on the refined tree: the scalars' operators, their explicit
# part and their previous level.
function dyeOn(g, exec)
  lidOn!(g)
  dye = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                   passiveScalars = 1, diffusivity = 0.01),
                    incompressible(fg = Oblique.Corrected()).space)
  integ = runOn(dye, pisoJacobi(Oblique.BDF2()), g, exec; control = Oblique.StepControl(cfl = 1.0))
  U = zeros(eltype(integ.U), size(integ.U)...)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1 : 0
  end
  copyto!(integ.U, U)
  return integ
end
bothWays("PISO, a dye, BDF2"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, dyeOn(g, exec)
end

# A dye leaving a channel through a convective outlet under BDF2, its pressure
# held and free: the outlet's weights, its share of the rows and the faces'
# values, and the free outlet's flux, balanced on the host from the device's
# in the order of the faces' keys; and through a regrid, which rebuilds the
# faces' values from the cells beside them.
function outletOn(g, exec, outlet; callbacks = ())
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [0.0]))
  Oblique.setBC!(g, :right, outlet)
  for s in (:top, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall()); end
  dye = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                   passiveScalars = 1, diffusivity = 0.01),
                    incompressible(fg = Oblique.Corrected()).space)
  integ = runOn(dye, pisoJacobi(Oblique.BDF2()), g, exec; control = Oblique.StepControl(cfl = 1.0),
                callbacks = callbacks)
  U = zeros(eltype(integ.U), size(integ.U)...)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    U[c, 1] = 1
    U[c, 4] = (x[1] - 0.7)^2 + (x[2] - 0.5)^2 < 0.04 ? 1 : 0
  end
  copyto!(integ.U, U)
  return integ
end
for (name, outlet) in (("held", Oblique.ConvectiveOutlet(pressure = 0.0)), ("free", Oblique.ConvectiveOutlet()))
  bothWays("PISO, convective outlet, $name, BDF2"; tEnd = 0.1, ulps = OUTLET_ULPS) do exec
    g = refinedTree()
    return g, outletOn(g, exec, outlet)
  end
end
bothWays("PISO, convective outlet, free, regrid"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
  return g, outletOn(g, exec, Oblique.ConvectiveOutlet(); callbacks = (Oblique.Regrid(CAVITY_ADAPT),))
end

# A heated cavity under BDF2 on the refined tree: the body force's face flux and
# the velocity reconstructed from the faces.
const HEATED = Oblique.Problem(
  Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.71, passiveScalars = 1,
                                 diffusivity = 1.0,
                                 buoyancy = Oblique.Boussinesq(beta = 1.0, Tref = 0.5,
                                                           gravity = [0.0, -7100.0])),
  Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                         faceGradient = Oblique.Corrected(),
                         velocityCorrection = Oblique.FaceReconstruction(),
                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
function heatedOn(g, exec)
  Oblique.setBC!(g, :left, Oblique.NoSlipWall(temperature = 1.0))
  Oblique.setBC!(g, :right, Oblique.NoSlipWall(temperature = 0.0))
  for s in (:top, :bottom)
    Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  integ = runOn(HEATED, pisoJacobi(Oblique.BDF2()), g, exec;
                control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-3))
  U = zeros(eltype(integ.U), size(integ.U)...)
  for c = 1:g.nCells
    U[c, 4] = 1 - Oblique.cellCentroid(g, c)[1]
  end
  copyto!(integ.U, U)
  return integ
end
bothWays("PISO, a heated cavity, BDF2"; tEnd = 0.005, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, heatedOn(g, exec)
end
bothWays("PISO, CartesianGrid, Float32"; tEnd = 0.1, F = Float32, ulps = PISO_ULPS) do exec
  g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  return g, cavityOn(g, exec; T = Float32)
end

# The multigrid's re-weighting, its eliminated ghost rows, its levels' applies,
# smoothing, restriction and prolongation. Alone at a fixed number of W-cycles
# it reduces nothing, and the coarsest level is the host's in either run, so
# the CPU backend is the host bit for bit; as 'BiCGStab''s preconditioner it is
# steered by the Krylov method's sums and held to its tolerance. The cut
# cylinder at D/64 in a 64-diameter box, 81 968 cells, is where 'BiCGStab' with
# 'Jacobi' did not converge; its momentum is solved by sweeps, since 'BiCGStab'
# there took 699 iterations on the CPU backend where the host took 147, the
# chunked sums steering it elsewhere from the same state.
const PISO_AMG = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                          pressureSolver = Oblique.AggregationAMG(cycle = Oblique.WCycle(), cycles = 6))
const PISO_AMG_KRYLOV = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                                 pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                               tol = 1e-12, maxIter = 500,
                                                               norm = Oblique.ScaledMaxNorm()))
bothWays("PISO, multigrid, refined tree"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = PISO_AMG, fg = Oblique.Corrected())
end
bothWays(exec -> cylinderOn(exec; scheme = PISO_AMG), "PISO, multigrid, cut cells";
         tEnd = 0.2, ulps = PISO_ULPS)
bothWays("PISO, BiCGStab + multigrid"; tEnd = 0.1, tol = 1.0e-9) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = PISO_AMG_KRYLOV, fg = Oblique.Corrected())
end
bothWays("PISO, multigrid, Float32"; tEnd = 0.1, F = Float32, ulps = PISO_ULPS) do exec
  g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  return g, cavityOn(g, exec; scheme = PISO_AMG, T = Float32)
end
const D64_BODY = Oblique.Sphere([32.0, 32.0], 0.5)
function cylinder64On(exec)
  h(l) = 64.0 / 2.0^l
  refine = function (x, l)
    abs(Oblique.signedDistance(D64_BODY, x, 0.0)) < 4 * h(l) && return true
    return l < 11 && 31.0 < x[1] < 36.0 && abs(x[2] - 32.0) < 1.5
  end
  g = Oblique.OctreeGrid([0.0, 0.0], [64.0, 64.0]; level = 8, maxLevel = 12, refine = refine)
  Oblique.embedBoundary!(g, D64_BODY; names = :body, redistribute = false)
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom); Oblique.setBC!(g, s, Oblique.SlipWall()); end
  Oblique.setBC!(g, :body, Oblique.NoSlipWall())
  scheme = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                  tol = 1e-10, maxIter = 500,
                                                  norm = Oblique.ScaledMaxNorm()))
  return g, streamOn!(runOn(incompressible(fg = Oblique.Corrected(), mu = 1 / 40), scheme, g, exec;
                            control = Oblique.StepControl(cfl = 1.0)); u0 = 1.0)
end
bothWays(cylinder64On, "PISO, BiCGStab + multigrid, D/64"; tEnd = 0.03, tol = 1.0e-9)

# Chebyshev iteration at a fixed degree reduces nothing but a maximum, so alone
# and as the multigrid's smoother at fixed cycles the CPU backend is the host
# bit for bit; its upper bound on a level is a reduction on the backend, and on
# the operator one on the host's copy of it.
const PISO_CHEB = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                           pressureSolver = Oblique.Chebyshev(degree = 40, ratio = 400))
const PISO_AMG_CHEB = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                               pressureSolver = Oblique.AggregationAMG(smoother = Oblique.Chebyshev(),
                                                                   cycle = Oblique.WCycle(), cycles = 6))
bothWays("PISO, Chebyshev, refined tree"; tEnd = 0.1, ulps = PISO_ULPS) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = PISO_CHEB, fg = Oblique.Corrected())
end
bothWays(exec -> cylinderOn(exec; scheme = PISO_AMG_CHEB), "PISO, multigrid, Chebyshev smoother";
         tEnd = 0.2, ulps = PISO_ULPS)
bothWays("PISO, Chebyshev, Float32"; tEnd = 0.1, F = Float32, ulps = PISO_ULPS) do exec
  g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  return g, cavityOn(g, exec; scheme = PISO_CHEB, T = Float32)
end

# Conjugate gradients on the eliminated system, steered by their sums as
# 'BiCGStab' is and held to the tolerance: with the multigrid on a refined
# tree, and with a Chebyshev polynomial on a cut body.
const PISO_CG = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                         pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                                tol = 1e-12, maxIter = 500,
                                                                norm = Oblique.ScaledMaxNorm()))
const PISO_CG_CHEB = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                              pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.Chebyshev(degree = 4),
                                                                     tol = 1e-12, maxIter = 2000,
                                                                     norm = Oblique.ScaledMaxNorm()))
bothWays("PISO, CG + multigrid"; tEnd = 0.1, tol = 1.0e-9) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = PISO_CG, fg = Oblique.Corrected())
end
bothWays(exec -> cylinderOn(exec; scheme = PISO_CG_CHEB), "PISO, CG + Chebyshev, cut cells";
         tEnd = 0.2, tol = 1.0e-9)

# The flexible methods: GCR for the momentum and flexible CG around the
# K-cycle for the pressure, whose coarse levels take inner products of their
# own; steered by their sums and held to the tolerance.
const PISO_FLEX = Oblique.PISO(momentumSolver = Oblique.GCR(preconditioner = Oblique.Jacobi(), tol = 1e-12,
                                                    norm = Oblique.ScaledMaxNorm()),
                           pressureSolver = Oblique.FlexibleCG(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                           tol = 1e-12, maxIter = 500,
                                                           norm = Oblique.ScaledMaxNorm()))
bothWays("PISO, GCR, flexible CG + K-cycle"; tEnd = 0.1, tol = 1.0e-9) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = PISO_FLEX, fg = Oblique.Corrected())
end

# GMRES for the momentum, its inner products fused by classical Gram-Schmidt
# twice, and flexible GMRES around the K-cycle for the pressure: steered by
# their sums and held to the tolerance.
const PISO_GMRES = Oblique.PISO(momentumSolver = Oblique.GMRES(preconditioner = Oblique.Jacobi(), tol = 1e-12,
                                                       norm = Oblique.ScaledMaxNorm(),
                                                       orthogonalisation = Oblique.ClassicalGramSchmidt2()),
                            pressureSolver = Oblique.FlexibleGMRES(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                               tol = 1e-12, maxIter = 500,
                                                               norm = Oblique.ScaledMaxNorm()))
bothWays("PISO, GMRES both ways"; tEnd = 0.1, tol = 1.0e-9) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = PISO_GMRES, fg = Oblique.Corrected())
end

# The multigrid for the momentum, its hierarchy re-weighted each step from the
# step's flux: steered by 'BiCGStab''s sums and held to the tolerance.
const PISO_AMG_MOMENTUM = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                                 tol = 1e-12, norm = Oblique.ScaledMaxNorm()),
                                   pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                                          tol = 1e-12, maxIter = 500,
                                                                          norm = Oblique.ScaledMaxNorm()))
bothWays("PISO, multigrid momentum"; tEnd = 0.1, tol = 1.0e-9) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = PISO_AMG_MOMENTUM, fg = Oblique.Corrected())
end

# PISO's default solvers, both preconditioned by the multigrid, run on a
# device; the direct pressure solve is refused there by name.
bothWays("PISO, its default solvers"; tEnd = 0.1, tol = 1.0e-9) do exec
  g = refinedTree()
  return g, cavityOn(g, exec; scheme = Oblique.PISO(), fg = Oblique.Corrected())
end

guarded("PISO with DirectLU refused") do
  g = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  lidOn!(g)
  why = try
    runOn(incompressible(), Oblique.PISO(pressureSolver = Oblique.DirectLU()), g, GPU)
    "not refused"
  catch err
    sprint(showerror, err)
  end
  check("PISO with DirectLU refused", occursin("DirectLU", why), first(why, 80))
end

# --------------------------------------------------------------------------
# 2a. The grid on the device.
#
# A backend bound to a grid carries a copy of that mesh with every array moved
# across, and 'gridView(grid, exec)' hands the kernels that copy rather than
# the host's arrays.
# On the CPU backend the move is a copy into another 'Array', which is what
# makes the two things below checkable without a device: that no array is
# SHARED with the host view, so nothing silently kept reading the original, and
# that the answer is still bit-identical.
# --------------------------------------------------------------------------
say("The grid on the device:")

# Every array the view carries, including the ones inside its CSR lists and its
# cut geometry.
function viewArrays(v, out = Any[])
  for n in fieldnames(typeof(v))
    viewArrays!(out, getfield(v, n))
  end
  return out
end

# A tuple's elements are classified like fields. Opening an element as a struct
# instead counts a host 'Array' through the 'Memory' inside it (Julia 1.11 on),
# and a 'CuArray' not at all, so the stencil tables of a CartesianGrid's view
# went unchecked on a device.
function viewArrays!(out, f)
  if f isa AbstractArray && !isbits(f)
    push!(out, f)
  elseif f isa Tuple
    foreach(e -> viewArrays!(out, e), f)
  elseif !isbits(f) && f !== nothing
    viewArrays(f, out)
  end
  return out
end

# On this backend the move is 'Array' to 'Array', so a container that failed to
# move is invisible -- and one did: a parameter used INSIDE a field type
# ('NTuple{3,TM}') was not substituted, so Julia quietly CONVERTED the moved
# array back to a host one. A stand-in container that is not an 'Array' shows
# that with no device present.
struct Mirror{T,N} <: AbstractArray{T,N}
  a :: Array{T,N}
end
Base.size(m::Mirror) = size(m.a)
Base.getindex(m::Mirror, i::Int) = m.a[i]
Base.getindex(m::Mirror, I::Vararg{Int,N}) where {N} = m.a[I...]
Base.setindex!(m::Mirror, v, i::Int) = (m.a[i] = v)
Base.IndexStyle(::Type{<:Mirror}) = IndexLinear()

mirror(x) = isbits(x) ? x :
            x isa AbstractArray ? Mirror(collect(x)) :
            x isa Tuple ? map(mirror, x) : Oblique.rebuildAdapted(mirror, x)

hostParams(T) = [string(p) for p in T.parameters
                 if p isa Type && (p <: Array ||
                                   (p <: Tuple && any(q -> q <: Array, p.parameters)))]

guarded("containers substituted") do
  for (nm, mk) in ("CartesianGrid" => () -> Oblique.CartesianGrid([8,6],[0.0,0.0],[1.0,1.0]),
                   "OctreeGrid"    => () -> Oblique.OctreeGrid([0.0,0.0],[1.0,1.0]; level=3))
    left = hostParams(typeof(Oblique.rebuildAdapted(mirror, Oblique.gridView(mk()))))
    check(nm * ", containers substituted", isempty(left),
          isempty(left) ? "" : "still host: " * join(left, ", "))
  end
end

deviceGridCase(makeGrid, name; tEnd = 1.0e-5, adapt = nothing) =
  guarded(name) do; _deviceGridCase(makeGrid, name; tEnd = tEnd, adapt = adapt); end

function _deviceGridCase(makeGrid, name; tEnd, adapt)
  gA  = makeGrid(); wallsOn!(gA)
  iA  = blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), gA, CPU;
                       callbacks = regridding(adapt)))
  tA  = Oblique.solve!(iA, tEnd)

  gB  = makeGrid(); wallsOn!(gB)
  iB  = blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), gB, GPU;   # the grid moves here
                       callbacks = regridding(adapt)))
  exB = iB.exec
  tB  = Oblique.solve!(iB, tEnd)

  # The copy that owns the device's storage. What a loop captures is its launch
  # form, whose arrays are bare device pointers and 'isbits', so the copy is
  # where an array that stayed on the host would show.
  Oblique.gridView(gB, exB)                          # the copy follows the mesh
  host   = viewArrays(Oblique.gridView(gB))
  device = viewArrays(exB.device.stored)
  shared = count(any(h === d for h in host) for d in device)
  check(name * ", nothing shared", length(device) == length(host) && shared == 0,
        string(length(device), " arrays moved, ", shared, " still the host's"))
  # ...and on a device the launch form is a kernel argument already, so a
  # launch has nothing left to convert.
  DEVICE && check(name * ", converted for a launch", isbits(Oblique.gridView(gB, exB)))
  reportRun(name, worstOf(gA, iA, gB, iB), tA, tB)
  return
end

deviceGridCase("CartesianGrid") do
  Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
end

deviceGridCase("OctreeGrid, refined") do
  Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                 refine = (p, l) -> p[1] < 0.5)
end

deviceGridCase("UnstructGrid") do
  vc = zeros(13, 11, 2)
  for i = 1:13, j = 1:11
    vc[i,j,1] = (i-1)/12
    vc[i,j,2] = (j-1)/10
  end
  Oblique.UnstructGrid(vc)
end

deviceGridCase("cut cells", tEnd = 2.0e-6) do
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  g
end

# The sharpest row of this section applied to a mesh that MOVES: after a regrid
# the view has to be the new mesh's, and an array the rebuild forgot would still
# be the host's. Checked after the run, so it is the rebuilt view that is read.
deviceGridCase("OctreeGrid, adaptive"; adapt = ADAPT) do
  Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5)
end

# A backend names only where it runs: a run binds it to its own grid, so one
# that carried another grid's copy is rebound rather than refused, and one that
# carried none is bound. Either way the run is the host's, and the grid it ran
# on holds a copy that shares nothing with the host.
guarded("a backend bound to the run's grid") do
  mk() = (g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4);
          wallsOn!(g); g)
  gA  = mk()
  iA  = blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), gA, CPU))
  tA  = Oblique.solve!(iA, 2.0e-6)
  for (name, ex) in (("a backend for another grid, rebound", Oblique.bindDevice(GPU, mk())),
                     ("an unbound backend, bound by the run", GPU))
    gB  = mk()
    iB  = blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), gB, ex))
    tB  = Oblique.solve!(iB, 2.0e-6)
    reportRun(name, worstOf(gA, iA, gB, iB), tA, tB)
    host   = viewArrays(Oblique.gridView(gB))
    device = gB.device === nothing ? Any[] : viewArrays(gB.device.stored)
    shared = count(any(h === d for h in host) for d in device)
    check(name * ", its own copy", length(device) == length(host) && shared == 0,
          string(length(device), " arrays moved, ", shared, " still the host's"))
  end
end

# What is refused is what the device copy does not follow: a boundary
# condition that reads the host's arrays. The ghost-cell wall reads an
# interpolation stencil of host vectors, so it is named here instead of reaching
# the device and failing as a scalar index.
guarded("a ghost-cell wall is refused") do
  # The solid is everything OUTSIDE the disc, so the fluid is a region that does
  # not touch the domain edge, which is what a blocked grid requires.
  geom = Oblique.CSGComplement(Oblique.Sphere([0.5, 0.5], 0.35; tag = 1))
  g, _ = Oblique.CartesianGridBlocked([16, 16], [0.0, 0.0], [1.0, 1.0], geom;
                                  names = Dict(Int8(1) => :wall))
  wallsOn!(g)
  Oblique.GhostCellWall(g.boundaryGroup[:wall], g, geom)
  ex  = Oblique.bindDevice(GPU, g)
  why = ""
  try
    Oblique.checkDeviceGrid(g, ex)
  catch e
    why = sprint(showerror, e)
  end
  check("a ghost-cell wall is refused", occursin("GhostCellWall", why))
end

# --------------------------------------------------------------------------
# 2b. Nothing left on the host.
#
# The rows above ask whether a body could be COMPILED for a device. This asks
# the other half: whether what it captured is actually WHERE THE KERNELS RUN.
# No backend whose arrays are the host's can answer that -- KA's CPU backend
# least of all -- so the solver is run against 'MirrorExec', whose storage is
# ordinary memory wearing a type that is not an 'Array'. Anything a body took
# from the host side is then visible by its type, and four rounds of GH200
# failures become one local run.
# --------------------------------------------------------------------------
say("Nothing left on the host:")

mirrorCase(makeGrid, name; tEnd = 1.0e-5, scheme = Oblique.MUSCLHancock(), flux = Oblique.RoeFlux(),
           reconstruction = Oblique.BarthJespersen(), boundaries! = wallsOn!,
           initial! = blastOn!, adapt = nothing) =
  guarded(name) do
    _mirrorCase(makeGrid, name; tEnd = tEnd, scheme = scheme, flux = flux,
                reconstruction = reconstruction, boundaries! = boundaries!,
                initial! = initial!, adapt = adapt)
  end

function _mirrorCase(makeGrid, name; tEnd, scheme, flux, reconstruction, boundaries!,
                     initial!, adapt)
  g = makeGrid()
  boundaries!(g)
  ex = Oblique.MirrorExec()
  integ = Oblique.init(eulerProblem(; flux = flux, reconstruction = reconstruction), scheme, g;
                   ws = Oblique.Workspace(Oblique.mirrorArena(150 * max(g.nCells, g.nFaces, 8))),
                   control = Oblique.StepControl(cfl = 0.3), exec = ex,
                   callbacks = regridding(adapt))
  initial!(integ)
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  left = Oblique.onHost(ex.report)
  check(name, isempty(left),
        isempty(left) ? string(length(ex.report.seen), " bodies") :
                        string(length(left), ": ", first(left)))
  return
end

mirrorCase("CartesianGrid") do
  Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
end
# Each marching scheme has its own update loop, and they are not the same code.
mirrorCase("CartesianGrid, MUSCLMidpoint"; scheme = Oblique.MUSCLMidpoint(), flux = Oblique.AUSMFlux()) do
  Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
end
mirrorCase("CartesianGrid, EulerExplicit"; scheme = Oblique.EulerExplicit()) do
  Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
end
mirrorCase("CartesianGrid, AUSM+"; flux = Oblique.AUSMPlusFlux()) do
  Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
end
mirrorCase("CartesianGrid, HLLC-LM"; flux = Oblique.HLLCLMFlux()) do
  Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
end
mirrorCase("OctreeGrid, refined, Rusanov"; flux = Oblique.RusanovFlux()) do
  Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                 refine = (p, l) -> p[1] < 0.5)
end
mirrorCase("UnstructGrid, SLAU2"; flux = Oblique.SLAU2Flux()) do
  vc = zeros(13, 11, 2)
  for i = 1:13, j = 1:11
    vc[i,j,1] = (i-1)/12
    vc[i,j,2] = (j-1)/10
  end
  Oblique.UnstructGrid(vc)
end
mirrorCase("OctreeGrid, refined") do
  Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                 refine = (p, l) -> p[1] < 0.5)
end
mirrorCase("UnstructGrid") do
  vc = zeros(13, 11, 2)
  for i = 1:13, j = 1:11
    vc[i,j,1] = (i-1)/12
    vc[i,j,2] = (j-1)/10
  end
  Oblique.UnstructGrid(vc)
end
mirrorCase("cut cells + redistribution"; tEnd = 1.0e-6) do
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
  Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                     names = Dict(Int8(1) => :body))
  g
end
mirrorCase("CartesianGrid, open boundaries"; tEnd = 1.0e-6,
           boundaries! = openOn!) do
  Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
end
mirrorCase(periodicBox, "CartesianGrid, periodic"; tEnd = 3.0e-4, reconstruction = Oblique.Minmod(),
           boundaries! = noConditions!, initial! = waveOn!)
# A regrid replaces every array the backend derived from the mesh. The stand-in
# is the only thing that can say the replacements are all in ITS storage, and it
# says it without a device.
mirrorCase("OctreeGrid, adaptive"; tEnd = 4.0e-6, adapt = ADAPT) do
  Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5)
end

# The same regrid on two ranks. Its decision and the repartition's move run on
# the host, and their exchanges pack there, so they take their buffers from a
# host arena of their own rather than the run's; the new piece's arrays all go
# back to the stand-in's storage.
guarded("OctreeGrid, adaptive, 2 ranks") do
  gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5)
  grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 2);
                                         haloDepth = Oblique.haloDepth(eulerProblem(), Oblique.MUSCLHancock()))
  exs    = [Oblique.MirrorExec() for _ in grids]
  integs = map(zip(grids, exs)) do (g, ex)
    wallsOn!(g)
    blastOn!(Oblique.init(eulerProblem(), Oblique.MUSCLHancock(), g;
                      ws = Oblique.Workspace(Oblique.mirrorArena(150 * max(g.nCells, g.nFaces, 8))),
                      control = Oblique.StepControl(cfl = 0.3), exec = ex,
                      callbacks = regridding(ADAPT)))
  end
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
    Oblique.solve!(integs[r], 2.0e-5)
  end
  nOwned = sum(count(c -> Oblique.isOwned(g, c), 1:g.nCells) for g in grids)
  check("OctreeGrid, 2 ranks, grew", nOwned > 64,
        string(nOwned, " cells from 64"))
  ws, nbrs = integs[1].data.ws, grids[1].partition.neighbour
  arena    = Oblique.hostArena(ws, nbrs, 4)
  host     = Oblique.Workspace(8)
  check("OctreeGrid, 2 ranks, host arena",
        arena !== ws && Oblique.hostBacked(arena.data) &&
        Oblique.hostArena(host, nbrs, 4) === host)
  left = reduce(vcat, [Oblique.onHost(ex.report) for ex in exs])
  check("OctreeGrid, adaptive, 2 ranks", isempty(left),
        isempty(left) ? string(sum(length(ex.report.seen) for ex in exs), " bodies") :
                        string(length(left), ": ", first(left)))
end

# PISO, whose operators, solvers, corrections and regrid projection have loops
# no Euler row reaches.
function mirrorRun(build, name; tEnd = 0.1)
  guarded(name) do
    ex = Oblique.MirrorExec()
    _, integ = build(ex)
    Oblique.sync!(integ)
    Oblique.solve!(integ, tEnd)
    left = Oblique.onHost(ex.report)
    check(name, isempty(left),
          isempty(left) ? string(length(ex.report.seen), " bodies") :
                          string(length(left), ": ", first(left)))
  end
end

mirrorRun("PISO, CartesianGrid, Jacobi") do ex
  g = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  return g, cavityOn(g, ex)
end
mirrorRun("PISO, CartesianGrid, BiCGStab") do ex
  g = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  return g, cavityOn(g, ex; scheme = PISO_KRYLOV)
end
mirrorRun("PISO, adaptive (regrid), corrected, BDF2") do ex
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
  return g, cavityOn(g, ex; scheme = pisoJacobi(Oblique.BDF2()), fg = Oblique.Corrected(),
                     callbacks = (Oblique.Regrid(CAVITY_ADAPT),))
end
mirrorRun(cylinderOn, "PISO, cut cells, slip body"; tEnd = 0.2)
mirrorRun(channelOn, "PISO, inflow profile"; tEnd = 0.2)
mirrorRun(recycledPISOOn, "PISO, recycled inflow"; tEnd = 0.2)
mirrorRun(averagedChannelOn, "PISO, the channel, a running average")
mirrorRun("PISO, a dye, BDF2") do ex
  g = refinedTree()
  return g, dyeOn(g, ex)
end
mirrorRun("PISO, convective outlet, held, BDF2") do ex
  g = refinedTree()
  return g, outletOn(g, ex, Oblique.ConvectiveOutlet(pressure = 0.0))
end
mirrorRun("PISO, convective outlet, free, regrid") do ex
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
  return g, outletOn(g, ex, Oblique.ConvectiveOutlet(); callbacks = (Oblique.Regrid(CAVITY_ADAPT),))
end
mirrorRun("PISO, a heated cavity, BDF2"; tEnd = 0.005) do ex
  g = refinedTree()
  return g, heatedOn(g, ex)
end
mirrorRun("PISO, BiCGStab + multigrid") do ex
  g = refinedTree()
  return g, cavityOn(g, ex; scheme = PISO_AMG_KRYLOV, fg = Oblique.Corrected())
end
mirrorRun("PISO, conjugate gradients") do ex
  g = refinedTree()
  return g, cavityOn(g, ex; scheme = PISO_CG, fg = Oblique.Corrected())
end
mirrorRun("PISO, multigrid momentum") do ex
  g = refinedTree()
  return g, cavityOn(g, ex; scheme = PISO_AMG_MOMENTUM, fg = Oblique.Corrected())
end
mirrorRun("PISO, GMRES both ways") do ex
  g = refinedTree()
  return g, cavityOn(g, ex; scheme = PISO_GMRES, fg = Oblique.Corrected())
end
mirrorRun("PISO, GCR, flexible CG + K-cycle") do ex
  g = refinedTree()
  return g, cavityOn(g, ex; scheme = PISO_FLEX, fg = Oblique.Corrected())
end
mirrorRun("PISO, Chebyshev, alone and smoothing") do ex
  g = refinedTree()
  cavityOn(g, ex; scheme = PISO_AMG_CHEB, fg = Oblique.Corrected())
  return g, cavityOn(g, ex; scheme = PISO_CHEB, fg = Oblique.Corrected())
end

# The implicit path, whose per-row loops belong to the LINEAR SOLVER and not to
# the equation. Every row above is an Euler row; these are the only ones
# that run 'Jacobi' and the operator's own apply against a stand-in. The second
# carries the non-orthogonal correction, whose cell gradient is the one loop the
# first does not reach. The third adds the trapezoidal rule's right-hand side.
for (name, fg, scheme) in
    (("CartesianGrid, implicit Jacobi", Oblique.Uncorrected(), Oblique.ImplicitEuler),
     ("CartesianGrid, implicit Jacobi, corrected", Oblique.Corrected(), Oblique.ImplicitEuler),
     ("CartesianGrid, Crank-Nicolson Jacobi", Oblique.Uncorrected(), Oblique.CrankNicolson))
guarded(name) do
  g = Oblique.CartesianGrid([14, 10], [0.0, 0.0], [1.0, 1.0])
  constantTOn!(g)
  ex = Oblique.MirrorExec()
  integ = Oblique.init(diffusionProblem(fg), scheme(Oblique.Jacobi(nSweeps = 30)), g;
                   ws = Oblique.Workspace(Oblique.mirrorArena(150 * max(g.nCells, g.nFaces, 8))),
                   control = Oblique.StepControl(fo = 5.0), exec = ex)
  U  = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    U[c,1] = 300.0 + 100.0 * exp(-40 * sum((Oblique.cellCentroid(g, c) .- 0.5) .^ 2))
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)
  Oblique.solve!(integ, 1.0e-4)
  left = Oblique.onHost(ex.report)
  check(name, isempty(left),
        isempty(left) ? string(length(ex.report.seen), " bodies") :
                        string(length(left), ": ", first(left)))
end
end

# The halo, which is the one path whose loops read a list the PARTITION owns
# rather than the grid or a boundary group. Nothing about a stand-in knows it is
# decomposed: each rank gets its own mirrored backend, and a host array reached
# by either the pack or the unpack shows up in that rank's report.
guarded("2 ranks, nothing left on the host") do
  N, x0, x1 = [16, 12], [0.0, 0.0], [1.0, 1.0]
  dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 2, procs = (2, 1),
                                   haloDepth = Oblique.haloDepth(eulerProblem(), Oblique.MUSCLHancock()))
  grids, world = Oblique.loopbackGrids(dec)
  for g in grids; wallsOn!(g); end
  exs    = [Oblique.MirrorExec() for _ in grids]
  integs = map(eachindex(grids)) do i
    ws = Oblique.Workspace(Oblique.mirrorArena(150 * max(grids[i].nCells, grids[i].nFaces, 8)))
    blastOn!(Oblique.init(eulerProblem(), Oblique.MUSCLHancock(), grids[i]; ws = ws,
                      control = Oblique.StepControl(cfl = 0.3), exec = exs[i]))
  end
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
    Oblique.solve!(integs[r], 1.0e-5)
  end
  left  = sort(unique(vcat(map(e -> Oblique.onHost(e.report), exs)...)))
  seen  = sum(e -> length(e.report.seen), exs)
  check("2 ranks, MUSCLHancock + Roe", isempty(left),
        isempty(left) ? string(seen, " bodies over both ranks") :
                        string(length(left), ": ", first(left)))
end

say("Diffusion:")

# The implicit path came to the device last. What
# it needed was for the scheme to stop caching its operator on itself, and for
# the solver's own per-row loops and reductions to become loop forms. The third
# row is the only one in this file held to a TOLERANCE rather than to
# bit-identity, and that is a property of the algorithm: 'BiCGStab' is steered by
# 'rowDot', a sum over rows, and a backend that chunks differently sums in a
# different order, so the two runs converge to different points inside the
# solver's own tolerance. 'Jacobi' has no reduction at all and is exact.
# The end times are per scheme and are chosen by STEP COUNT, about thirty each,
# because a diffusive 'dt' is a Fourier number and the implicit one is forty
# times the explicit one. They once shared 1.0e-4, which is less than
# either 'dt' -- so both rows ran a SINGLE step, and a single step is why they
# came back exactly bit-identical on a GH200 where every Euler row does not.
for (name, scheme, tEnd, tol, attach!) in
    (("explicit",           Oblique.EulerExplicit(),                 1.0e-2, 0.0,
      constantTOn!),
     ("implicit, Jacobi",   Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 30)),
                                                                 2.5e-1, 0.0,
      constantTOn!),
     ("implicit, BiCGStab", Oblique.ImplicitEuler(Oblique.BiCGStab()),   2.5e-1, 1.0e-9,
      constantTOn!),
     ("implicit, BiCGStab + multigrid",
      Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(coarsest = 20))),
                                                                 2.5e-1, 1.0e-9,
      constantTOn!),
     ("Crank-Nicolson, Jacobi", Oblique.CrankNicolson(Oblique.Jacobi(nSweeps = 30)),
                                                                 2.5e-1, 0.0,
      constantTOn!),
     ("explicit, conjugate walls",        Oblique.EulerExplicit(),                   1.0e-2, 0.0,
      conjugateOn!),
     ("implicit, Jacobi, conjugate walls", Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 30)),
                                                                 2.5e-1, 0.0,
      conjugateOn!),
     # The same case with a MULTI-POINT ghost relation on one side: the
     # widened form has to compile for a device and give the serial answer, and
     # a relation of arity one cannot show that.
     ("a 3-cell ghost row",
      Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 30)),                2.5e-1, 0.0,
      quadraticOn!))
  bothWays("CartesianGrid, " * name; tEnd = tEnd, tol = tol) do exec
    g = Oblique.CartesianGrid([14, 10], [0.0, 0.0], [1.0, 1.0])
    attach!(g)
    integ = runOn(diffusionProblem(), scheme, g, exec;
                  control = Oblique.StepControl(fo = scheme isa Oblique.ImplicitMarchingScheme ? 5.0 : 0.2))
    U = zeros(Float64, size(integ.U)...)      # built on the host, copied across
    for c = 1:g.nCells
      U[c,1] = 300.0 + 100.0 * exp(-40 * sum((Oblique.cellCentroid(g, c) .- 0.5) .^ 2))
    end
    copyto!(integ.U, U)
    return g, integ
  end
end

# A deferred correction around Jacobi, whose own loops are loop forms: the
# corrected operator it applies carries a correction at every coarse-fine face
# of a refined tree, and the pass count is fixed, so nothing it does reduces.
bothWays("refined tree, deferred correction"; tEnd = 2.5e-1) do exec
  g = refinedTree()
  constantTOn!(g)
  scheme = Oblique.ImplicitEuler(Oblique.DeferredCorrection(Oblique.Jacobi(nSweeps = 30); passes = 2))
  integ  = runOn(diffusionProblem(Oblique.Corrected()), scheme, g, exec; control = Oblique.StepControl(fo = 5.0))
  U = zeros(Float64, size(integ.U)...)
  for c = 1:g.nCells
    U[c,1] = 300.0 + 100.0 * exp(-40 * sum((Oblique.cellCentroid(g, c) .- 0.5) .^ 2))
  end
  copyto!(integ.U, U)
  return g, integ
end

# The central face gradients read cells along a face's normal through the box's
# strides, and fall back to the two-point difference beside a condition: one
# explicit row at sixth order and one implicit row at fourth under damped Jacobi.
for (name, fg, scheme, tEnd) in
    (("explicit, central 6", Oblique.CentralFace(6), Oblique.EulerExplicit(), 1.0e-2),
     ("implicit, central 4", Oblique.CentralFace(4),
      Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 30, omega = 0.8)), 2.5e-1))
  bothWays("CartesianGrid, " * name; tEnd = tEnd) do exec
    g = Oblique.CartesianGrid([14, 10], [0.0, 0.0], [1.0, 1.0])
    constantTOn!(g)
    integ = runOn(diffusionProblem(fg), scheme, g, exec;
                  control = Oblique.StepControl(fo = scheme isa Oblique.ImplicitMarchingScheme ? 5.0 : 0.2))
    U = zeros(Float64, size(integ.U)...)
    for c = 1:g.nCells
      U[c,1] = 300.0 + 100.0 * exp(-40 * sum((Oblique.cellCentroid(g, c) .- 0.5) .^ 2))
    end
    copyto!(integ.U, U)
    return g, integ
  end
end

# --------------------------------------------------------------------------
# 3. Decomposed, because execution and distribution are independent axes and
#    this is the cheapest statement that neither knows about the other.
# --------------------------------------------------------------------------
say("Decomposed (loopback, 2 ranks):")

# 'packCells!' and 'unpackCells!' walk the solution array one cell at a time, so
# they are loop forms now and the lists they walk are carried by the backend
# alongside the boundary groups'. Under 'LoopbackComm' the transport is a
# copy between two arrays on the same device, so this row is a real device row;
# under real MPI it needs a CUDA-aware build, the staging buffers being the
# arena's and therefore the device's.
guarded("2 ranks, MUSCLHancock + Roe") do
  N, x0, x1 = [16, 12], [0.0, 0.0], [1.0, 1.0]
  function ranksOn(exec)
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 2, procs = (2,1),
                                     haloDepth = Oblique.haloDepth(eulerProblem(), Oblique.MUSCLHancock()))
    grids, world = Oblique.loopbackGrids(dec)
    for g in grids; wallsOn!(g); end
    # One run per rank: a device view belongs to one mesh, and a rank's piece is
    # its own mesh. The distribution axis does not know that, which is the point
    # of the row.
    integs = map(g -> blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec)), grids)
    Oblique.lockstep(world) do r
      Oblique.solve!(integs[r], 1.0e-5)
    end
    out = Dict{Int64,Vector{Float64}}()
    for (g, integ) in zip(grids, integs)
      U = Array(integ.U)
      for c = 1:g.nCells
        Oblique.isOwned(g, c) && (out[Oblique.domainCellId(g, c)] = U[c, :])
      end
    end
    return out
  end
  a, b = ranksOn(CPU), ranksOn(GPU)
  worst = keys(a) == keys(b) ?
          maximum(k -> maximum(abs, a[k] .- b[k]), keys(a); init = 0.0) : Inf
  scale = maximum(k -> maximum(abs, a[k]), keys(a); init = 0.0)
  report("2 ranks, MUSCLHancock + Roe", (worst, scale))
end

# The reaction shared across two ranks: a hot kernel in the first rank's part,
# so each half the first sends cells to the second, packed by a kernel, staged
# through the host, integrated on the second's device after its own and sent
# back; serial's answer on the CPU backend bit for bit.
guarded("2 ranks, Strang, the reaction shared") do
  N, x0, x1 = [12, 12], [0.0, 0.0], [0.1, 0.1]
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(LI_GAS_MECH), source = Oblique.Kinetics(LI_GAS_MECH))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                  reconstructVars = Oblique.PrimitiveVars()))
  scheme = Oblique.Strang(Oblique.SSPRK3(); sharing = Oblique.ShareCells(tolerance = 0.0))
  Y = Oblique.composition(LI_GAS_MECH; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  function ranksOn(exec)
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 2, procs = (2,1), haloDepth = Oblique.haloDepth(problem, scheme))
    grids, world = Oblique.loopbackGrids(dec)
    integs = map(grids) do g
      wallsOn!(g)
      integ = Oblique.init(problem, scheme, g; ws = arenaFor(exec, 2000 * g.nFaces),
                       control = Oblique.StepControl(cfl = 0.4), exec = exec)
      U = zeros(Float64, size(integ.U)...)
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        T = 1000.0 + 1200.0 * exp(-sum(abs2, x .- [0.02, 0.05]) / 0.02^2)
        rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
        Oblique.setConservedFromPrimitive!(physics, U, c, rho, [0.0, 0.0], T, Y)
      end
      copyto!(integ.U, U)
      integ
    end
    moved = zeros(Int, 2)
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      for _ = 1:7
        Oblique.step!(integs[r])
      end
      share = Oblique.shareCells(scheme.sharing, grids[r], integs[r].data.cache.firstCost)
      moved[r] = share === nothing ? 0 : Oblique.nSent(share)
      Oblique.step!(integs[r])
    end
    out = Dict{Int64,Vector{Float64}}()
    for (g, integ) in zip(grids, integs)
      U = Array(integ.U)
      for c = 1:g.nCells
        Oblique.isOwned(g, c) && (out[Oblique.domainCellId(g, c)] = U[c, :])
      end
    end
    return out, sum(moved)
  end
  (a, movedA), (b, movedB) = ranksOn(CPU), ranksOn(GPU)
  worst = keys(a) == keys(b) ?
          maximum(k -> maximum(abs, a[k] .- b[k]), keys(a); init = 0.0) : Inf
  scale = maximum(k -> maximum(abs, a[k]), keys(a); init = 0.0)
  report("2 ranks, Strang, the reaction shared", (worst, scale), string("   cells moved ", movedB);
         tol = DEVICE ? 1.0e-6 : 0.0, alsoOk = movedA > 0 && movedB > 0)
end

# A regrid on each rank's device, decided on the host's copies: the cells the
# new partition gives the other rank move through the host, and each rank's
# copy of its new piece is made again. The mesh grows around the blast's front,
# so the run repartitions at its regrids.
guarded("2 ranks, adaptive") do
  hd = Oblique.haloDepth(eulerProblem(), Oblique.MUSCLHancock())
  function ranksOn(exec)
    gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5)
    grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 2); haloDepth = hd)
    for g in grids; wallsOn!(g); end
    integs = map(g -> blastOn!(runOn(eulerProblem(), Oblique.MUSCLHancock(), g, exec;
                                     callbacks = regridding(ADAPT))), grids)
    # Nine steps: the first regrid refines everywhere, the later ones follow
    # the front and leave levels 3 to 5.
    Oblique.lockstep(world) do r
      Oblique.solve!(integs[r], 4.0e-5)
    end
    out = Dict{Int64,Vector{Float64}}()
    for (g, integ) in zip(grids, integs)
      U = Array(integ.U)
      for c = 1:g.nCells
        Oblique.isOwned(g, c) && (out[Oblique.domainCellId(g, c)] = U[c, :])
      end
    end
    return out, grids, integs
  end
  a, _, _          = ranksOn(CPU)
  b, grids, integs = ranksOn(GPU)
  worst = keys(a) == keys(b) ?
          maximum(k -> maximum(abs, a[k] .- b[k]), keys(a); init = 0.0) : Inf
  scale = maximum(k -> maximum(abs, a[k]), keys(a); init = 0.0)
  check("2 ranks, adaptive, grew", length(b) > 64, string(length(b), " cells from 64"))
  # Each rank's copy is of its new piece, and shares nothing with the host.
  stale, shared, moved = 0, 0, 0
  for (g, integ) in zip(grids, integs)
    Oblique.gridView(g, integ.exec)
    integ.exec.device.source === g.mesh || (stale += 1)
    host   = viewArrays(Oblique.gridView(g))
    device = viewArrays(integ.exec.device.stored)
    length(device) == length(host) || (stale += 1)
    shared += count(any(h === d for h in host) for d in device)
    moved  += length(device)
  end
  check("2 ranks, adaptive, own copies", stale == 0 && shared == 0,
        string(moved, " arrays moved, ", shared, " still the host's, ", stale, " stale"))
  report("2 ranks, adaptive", (worst, scale))
end

# Periodic polyhedra OpenFOAM made, cut by its owner of each cell into four.
guarded("OpenFOAM periodic, its 4 ranks") do
  function ranksOn(exec)
    gg = foamMesh("cyclicCube8")
    owner = Oblique.readCellDecomposition(joinpath(@__DIR__, "data", "openfoam", "cyclicCube8"))
    problem = eulerProblem3D()
    grids, world = Oblique.loopbackUnstructGrids(gg, owner;
                                             haloDepth = Oblique.haloDepth(problem, Oblique.MUSCLHancock()))
    integs = map(g -> waveOn!(runOn(problem, Oblique.MUSCLHancock(), g, exec)), grids)
    Oblique.lockstep(world) do r
      Oblique.solve!(integs[r], 2.0e-4)
    end
    out = Dict{Int64,Vector{Float64}}()
    for (g, integ) in zip(grids, integs)
      U = Array(integ.U)
      for c = 1:g.nCells
        Oblique.isOwned(g, c) && (out[Oblique.domainCellId(g, c)] = U[c, :])
      end
    end
    return out
  end
  a, b = ranksOn(CPU), ranksOn(GPU)
  worst = keys(a) == keys(b) ?
          maximum(k -> maximum(abs, a[k] .- b[k]), keys(a); init = 0.0) : Inf
  scale = maximum(k -> maximum(abs, a[k]), keys(a); init = 0.0)
  report("OpenFOAM periodic, its 4 ranks", (worst, scale))
end

# PISO exchanges 'HbyA' and 'rAU' once a correction and the pressure once a
# solve, each through the arena's staging on the device; with the multigrid,
# each level exchanges a halo of its own and the coarsest is gathered on both
# ranks; Chebyshev's upper bound is a maximum over both.
for (name, scheme) in (("2 ranks, PISO", pisoJacobi()), ("2 ranks, PISO, multigrid", PISO_AMG),
                       ("2 ranks, PISO, Chebyshev", PISO_CHEB))
  guarded(name) do
    N, x0, x1 = [16, 16], [0.0, 0.0], [1.0, 1.0]
    function ranksOn(exec)
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 2, procs = (2,1),
                                       haloDepth = Oblique.haloDepth(incompressible(), scheme))
      grids, world = Oblique.loopbackGrids(dec)
      integs = map(g -> cavityOn(g, exec; scheme = scheme), grids)
      Oblique.lockstep(world) do r
        Oblique.solve!(integs[r], 0.1)
      end
      out = Dict{Int64,Vector{Float64}}()
      for (g, integ) in zip(grids, integs)
        U = Array(integ.U)
        for c = 1:g.nCells
          Oblique.isOwned(g, c) && (out[Oblique.domainCellId(g, c)] = U[c, :])
        end
      end
      return out
    end
    a, b = ranksOn(CPU), ranksOn(GPU)
    worst = keys(a) == keys(b) ?
            maximum(k -> maximum(abs, a[k] .- b[k]), keys(a); init = 0.0) : Inf
    scale = maximum(k -> maximum(abs, a[k]), keys(a); init = 0.0)
    report(name, (worst, scale); ulps = PISO_ULPS)
  end
end

# PISO's operators and its face flux, rebuilt on each rank's new piece after a
# repartition, as on one rank.
guarded("2 ranks, PISO, adaptive") do
  scheme = pisoJacobi(Oblique.BDF2())
  hd     = Oblique.haloDepth(incompressible(fg = Oblique.Corrected()), scheme)
  function ranksOn(exec)
    gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
    grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 2); haloDepth = hd)
    integs = map(g -> cavityOn(g, exec; scheme = scheme, fg = Oblique.Corrected(),
                               callbacks = (Oblique.Regrid(CAVITY_ADAPT),)), grids)
    Oblique.lockstep(world) do r
      Oblique.solve!(integs[r], 0.1)
    end
    out = Dict{Int64,Vector{Float64}}()
    for (g, integ) in zip(grids, integs)
      U = Array(integ.U)
      for c = 1:g.nCells
        Oblique.isOwned(g, c) && (out[Oblique.domainCellId(g, c)] = U[c, :])
      end
    end
    return out
  end
  a, b = ranksOn(CPU), ranksOn(GPU)
  check("2 ranks, PISO, adaptive, regridded", length(b) != 256,
        string(length(b), " cells from 256"))
  worst = keys(a) == keys(b) ?
          maximum(k -> maximum(abs, a[k] .- b[k]), keys(a); init = 0.0) : Inf
  scale = maximum(k -> maximum(abs, a[k]), keys(a); init = 0.0)
  report("2 ranks, PISO, adaptive", (worst, scale); ulps = PISO_ULPS)
end

# Low-Mach PIMPLE (MassFluxContinuity and DilatationContinuity) on GPUExec vs SerialExec.
for (name, cont) in (("low-Mach PIMPLE, MassFlux", Oblique.MassFluxContinuity()),
                     ("low-Mach PIMPLE, Dilatation", Oblique.DilatationContinuity()))
  guarded(name) do
    p0   = 101325.0
    gas  = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
    phys = Oblique.LowMachNavierStokes(
             dim = 2, thermo = gas, referencePressure = p0,
             transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.71))
    sp   = Oblique.PressureVelocityFV(
             convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
             scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
             faceGradient = Oblique.Corrected())
    sc   = Oblique.PIMPLE(
             momentumSolver = Oblique.Jacobi(nSweeps = 10),
             pressureSolver = Oblique.Jacobi(nSweeps = 40),
             timeDerivative = Oblique.BDF2(),
             continuity = cont, outerCorrectors = 2, correctors = 2)
    function lmRun(exec)
      g = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.0, 0.5])
      Oblique.setBC!(g, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
      Oblique.setBC!(g, :right,  Oblique.PressureOutlet(pressure = 0.0))
      Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 600.0))
      Oblique.setBC!(g, :top,    Oblique.NoSlipWall(temperature = 600.0))
      integ = Oblique.init(Oblique.Problem(phys, sp), sc, g;
                           ws = arenaFor(exec, 400_000),
                           control = Oblique.StepControl(cfl = 0.4, maxStep = 0.02),
                           exec = exec)
      L = Oblique.layout(phys)
      U = zeros(g.nCells, L.nv)
      for c = 1 : g.nCells
        U[c, 1] = 1.0; U[c, 2] = 0.0; U[c, L.iP] = 0.0
        U[c, L.ih] = Oblique.enthalpy(gas; T = 300.0)
      end
      copyto!(integ.U, U)
      Oblique.sync!(integ)
      for _ = 1 : 3
        Oblique.step!(integ)
      end
      Oblique.sync!(integ)
      return g, Array(integ.U)
    end
    gA, uA = lmRun(CPU)
    _,  uB = lmRun(GPU)
    owned = [c for c = 1 : gA.nCells if Oblique.isOwned(gA, c)]
    worst = maximum(abs, uA[owned, :] .- uB[owned, :])
    scale = maximum(abs, uA[owned, :])
    report(name, (worst, scale); ulps = PISO_ULPS)
  end
end

# --------------------------------------------------------------------------
# 4. The deferral, which is the thing that keeps the core dependency-free.
# --------------------------------------------------------------------------
say("Deferred load:")

guarded("the deferred load") do
  root = normpath(joinpath(@__DIR__, ".."))
  code = "using Oblique; " *
         "exit(Base.get_extension(Oblique, :ObliqueKAExt) === nothing && " *
         "!any(p -> p.name == \"KernelAbstractions\", keys(Base.loaded_modules)) ? 0 : 1)"
  ok = success(`$(Base.julia_cmd()) --project=$root --startup-file=no -e $code`)
  check("Oblique loads without KernelAbstractions", ok)

  srcDir = joinpath(@__DIR__, "..", "src")
  extDir = joinpath(@__DIR__, "..", "ext")
  files  = [joinpath(d, f) for rootDir in (srcDir, extDir)
            for (d, _, fs) in walkdir(rootDir) for f in fs if endswith(f, ".jl")]
  @assert any(f -> basename(f) == "ObliqueKAExt.jl", files)
  bad = [relpath(f, root) for f in files if basename(f) != "ObliqueKAExt.jl" &&
         occursin("@kernel", read(f, String))]
  check("'@kernel' appears only in ext/ObliqueKAExt.jl", isempty(bad), string(bad))
end

say("=" ^ 72)
say(RAN[], " of ", ROWS[], " rows run", PART == (1, 1) ? "" : string(", part ", PART[1], "/", PART[2]))
say(failures == 0 ? "ALL PASS" : "FAILED  ($failures)", "   backend ", GPU)
say("=" ^ 72)
failures == 0 || exit(1)
