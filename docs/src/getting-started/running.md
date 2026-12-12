# Installing and running

## Installation

Oblique is a Julia package whose core depends only on Julia's standard library.
Its API is marked `public` rather than exported, so a driver loads it with
`using Oblique` and reaches every name as `Oblique.name`:

```julia
using Oblique
```

Install it from its repository, which tracks the latest release:

```julia
using Pkg
Pkg.add(url = "https://github.com/omicron-8/Oblique.jl")
```

The examples, tests and this documentation's sources are in the repository,
so to run them, clone it (`git clone https://github.com/omicron-8/Oblique.jl`) and activate the clone with
`--project=.`, or develop it into your environment with
`Pkg.develop(path = "/path/to/Oblique.jl")`. Oblique requires Julia 1.11 or
later and is developed and tested on Julia 1.12.

## Optional packages

Three features live in Julia package extensions (`ext/`) and load automatically
when a driver loads the corresponding package:

| package | extension | enables |
|---|---|---|
| `MPI` | `ObliqueMPIExt` | `Oblique.MPIComm()`, a run over MPI ranks |
| `KernelAbstractions` | `ObliqueKAExt` | `Oblique.GPUExec(backend)`, a run on a device |
| `PNGFiles` | `ObliquePNGExt` | `Oblique.pictureToGrid(file)`, a domain read from a picture |

Install whichever optional package you need with `Pkg.add`, then load it
alongside `Oblique`:

```julia
using Oblique, MPI
comm = Oblique.MPIComm()
```

When running from a local clone with `--project=.`, Julia picks up optional
packages installed in your global environment (`@v#.#`); on a cluster with an
isolated environment, `Pkg.develop(path = "/path/to/Oblique.jl")` into that
environment alongside `MPI`, `KernelAbstractions` and your GPU vendor package.

## Running the examples

The scripts in `examples/` are complete drivers. Run one from the repository
root, or from `examples/` with `--project=..`:

```sh
julia --project=. examples/shock_tube_1D.jl
```

Each writes its VTK output to a folder `out<Name>/` in the working directory,
for ParaView; open the `.pvd`, `.pvtr` or `.pvtu` file where there is one. The
`##` markers divide a script into cells for the VS Code Julia extension: the
setup and the run come first, and the last cell plots with Plots.jl, which only
that cell needs. [The examples](examples.md) lists them all.

Threads are Julia's: `julia --project=. -t 4 file.jl` starts four, and a run
given `exec = Oblique.ThreadedExec()` uses them. A run over MPI is started by
`mpiexec`, `mpiexec -n 4 julia --project=. file.jl`.
