# Testing

```@meta
CurrentModule = Oblique
```

Validation has two halves: the test suites, which catch mechanical errors, and
the examples, which catch physical ones. Run the suites with `--project=.` from
the repository root (or from an environment that has Oblique developed by path
alongside `MPI` and `KernelAbstractions`).

```sh
julia --project=. -e 'using Pkg; Pkg.test()'                     # the unit suite via Pkg (isolated)
julia --project=. test/shardtests.jl                             # the unit tests in worker processes, ~25 min
julia --project=. test/runtests.jl                               # the same in one process, ~80 min, standard library only
OBLIQUE_TEST_GROUP=core julia --project=. test/runtests.jl       # the quicker group
julia --project=. test/reference/compare.jl                      # the regression set, bit for bit, ~7 min
julia --project=. test/threadtests.jl                            # runtests' threaded runs at 2 and 4 threads, ~10 min
julia --project=. test/mpitests.jl                               # 1 to 4 MPI ranks against serial (MPI.jl)
julia --project=. test/gputests.jl                               # the device backend against serial (KernelAbstractions.jl)
julia --project=. test/gputests.jl cpu --parts=3                 # the same in three processes, ~20 min
julia --project=. test/mpigputests.jl                            # one rank per GPU: the halo between devices
julia --project=docs docs/make.jl                                # the documentation, strict
```

The documentation is built in its own environment, `docs/Project.toml`, holding
Documenter, DocumenterCitations and Oblique by path (`[sources]`); instantiate
it once with `julia --project=docs -e 'using Pkg; Pkg.instantiate()'`. The pages are
written to `docs/build`. The build fails on a public name without a docstring, on
a docstring no API page lists, and on a link that does not resolve. Its figures
are made by the scripts in `docs/figures`, run in an environment with Plots.jl.

The published site is built by GitHub Actions (`.github/workflows/docs.yml`), on
a push to `main` and on a version tag, and pushed to the `gh-pages` branch that
GitHub Pages serves: `main` becomes the `dev` version and a tag `vX.Y.Z` its own
version and `stable`. A local build publishes nothing.

## The unit tests

`test/runtests.jl` runs one file per subsystem in `test/unit`, bottom up by the
layer of `src` each tests, after `sourceTree.jl`, which checks the tree as a
whole: every file parses, no ambiguities, no layer reads a later one, every
public name exists and has a docstring, and the default build loads no optional
package. So the first file to fail is the lowest layer that is broken.
`OBLIQUE_TEST_GROUP` picks a group (`all`, `core`, `threads`, `mpi`, `gpu`), a list
of files, or a share of a file's top-level testsets, `execution:1/2`.
`test/shardtests.jl` runs the same files in worker processes, each loading the
code once and running the files it is handed, the costliest first, a file longer
than a worker's share cut into shares; it lists the files and their failures in
the suite's order. The suite's time is compilation, 88% of it, one core's work in
a process, so processes cut it where smaller cases would not: 33 minutes on three
workers against 80 in one process. A testset's name and comment say which property it holds the code to:
a uniform state exactly steady, conservation to round-off, the design order, a
threaded or decomposed run bit for bit, nothing allocated per cell. Several tests
assert that hot routines do not allocate, since a type instability that
reintroduces allocation is invisible in the results.

**Every top-level testset is written `@asfunction @testset ...`**, a closure
called at once and compiled as a function. Julia compiles a top-level block as
one thunk before running any of it, at a cost no testset timer shows and that
grows faster than linearly with the block: one inline testset cost 2088 s of wall
clock against 626 s as a function. A closure cannot hold a `struct`, so types and
helpers stay at top level. `@asfunction` also counts a file's top-level tests,
which a share runs every n-th of, so a named function of tests is called through
it too, and `sourceTree.jl` checks that none bypasses it.

**Every threaded run is in `test/unit/execution.jl`**, and a test fails if
`ThreadedExec(` appears in another test file; `threadtests.jl` reruns that file
at 2 and 4 threads, every count at once and each in two processes. A harness collecting results from a parallel loop
preallocates and writes by index: a `push!` onto a shared vector raised
`ConcurrencyViolationError` at four threads. Decomposition is tested in
`runtests.jl` through `LoopbackComm`; `mpitests.jl` adds the transport, its
workers at `-O1`, the rank counts one after another, since concurrent jobs
crashed at random under MS-MPI.

## The regression set

`test/reference` holds the core cases, C1 to C28, shortened examples defined in
`cases.jl`, with references in `data/`. `compare.jl` reruns them and requires
every owned cell, matched by global key, the final time and step count, the
output hook's record and each case's own numbers to equal the reference **bit for
bit**; `--tol=` relaxes that for a declared change. A threaded, decomposed or
continued run must equal its serial twin exactly, the runs under `CheckedExec` and
`MirrorExec` must report every loop body admissible and nothing on the host, and
the `Float32` case must be within ``10^{-5}`` of each column's largest value of its
`Float64` twin. `capture.jl` rewrites references for a declared change of
results. `baselines.jl` measures warm time per step.

## Devices

`gputests.jl` runs the solver with `SerialExec` and `GPUExec`. On
KernelAbstractions' CPU backend it requires bit identity on every row, which
proves composition, not admissibility: the CPU backend compiles ordinary Julia
and accepts what a device compiler rejects. On a device it allows four ulps of
the state's magnitude, since the device compiler contracts `a*b + c` into a fused
multiply-add below Julia's IR (`ptxprobe.jl` counts them), and 32 for PISO's rows,
whose hundreds of Jacobi sweeps pass rounding on. `mpigputests.jl` asks in order
whether the ranks are talking, each rank has its own device, which way the halo
leaves and whether the answer depends on the rank count.

The measurements `gpubench.jl`, `pisobench.jl`, `meshbench.jl`, `facebench.jl`
and `scalarbench.jl` are not gates; `scalaraudit.jl` lists where a solver phase
indexes a solution array from the host, and the copies of a whole column of the
state between the host and the run's storage where a phase declares them, and
fails if a count grows.

## The examples

Each example is a driver and a physics regression: validate a change with the
relevant examples and read their diagnostics, conservation, finite values,
sensible temperatures and pressures, against the tables in their headers.
Sixteen end with a study gated by `OBLIQUE_STUDIES=1`, without its finest row, or
`all`; each claim rests on the finest row, so run it when a change can move it.
What the examples' measurements taught about the tools is kept with the method
it concerns: refinement criteria in [The octree and adaptation](../methods/adaptation.md),
inflow conditions in [Boundary conditions](../methods/boundaries.md).
