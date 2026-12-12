# A worker of test/shardtests.jl. It loads what test/runtests.jl loads, then runs
# each entry of test/testfiles.jl it reads from its standard input, one line
# each, until 'exit', as runtests.jl runs a file. After each it prints a line
# the coordinator reads: the mark, the entry, its passed, failed, errored and
# broken checks, its wall time in seconds and the process's peak resident
# memory so far in GB.

redirect_stderr(stdout)

using Oblique
using Test, LinearAlgebra, SparseArrays

include(joinpath(@__DIR__, "testfiles.jl"))
include(joinpath(@__DIR__, "unit", "common.jl"))

const MARK = "##shardtests##"

println(MARK, " ready")
flush(stdout)

for line in eachline(stdin)
  entry = String(strip(line))
  entry == "exit" && break
  t0 = time()
  counts = try
    ts = @testset "$entry" begin
      runTestFile(entry)
    end
    c = Test.get_test_counts(ts)
    (c.passes + c.cumulative_passes, 0, 0, c.broken + c.cumulative_broken)
  catch err
    # A failed check is counted by the testset; anything else is one error.
    err isa Test.TestSetException || showerror(stdout, err, catch_backtrace())
    err isa Test.TestSetException ? (err.pass, err.fail, err.error, err.broken) : (0, 0, 1, 0)
  end
  println(MARK, " ", entry, " ", join(counts, " "), " ", time() - t0, " ", Sys.maxrss() / 2^30)
  flush(stdout)
end
