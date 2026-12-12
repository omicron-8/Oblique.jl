# Oblique

Oblique is a small finite-volume solver in Julia, written from scratch as a teaching
and research code. It solves compressible flow in 1D, 2D and 3D, inviscid or
viscous, with a one-step reacting gas or a mechanism's species and detailed
kinetics read from Chemkin's files or Cantera's YAML; incompressible flow, with
passive scalars and buoyancy; transient heat conduction; and Burgers' equation,
the worked example of adding a physics. All run on the same grids, boundary
conditions and time loop:

- structured, unstructured and adaptive octree grids, meshes of blocks, and
  meshes read from OpenFOAM and ANSYS Fluent (`.msh`);
- grids read from a picture, and bodies the mesh does not fit, by ghost cells or
  cut cells;
- serial, threaded, decomposed over MPI ranks, or on a GPU, with the same answer
  bit for bit wherever the arithmetic allows it.

Clarity and interchangeable algorithms come before speed. The code is a work in
progress: the architecture is not final and some basic features are missing.

## Running it

Oblique is a Julia package (Julia 1.11 or later) whose core depends only on
Julia's standard library. Install it from this repository:

```julia
using Pkg
Pkg.add(url = "https://github.com/omicron-8/Oblique.jl")
```

Its API is marked `public` rather than exported, so a driver loads it with
`using Oblique` and writes `Oblique.name`:

```julia
using Oblique
```

Optional features (MPI, GPU via KernelAbstractions, and reading PNG pictures)
load as package extensions when you load `MPI`, `KernelAbstractions` or
`PNGFiles`.

The examples, tests and documentation are in the repository. Clone it with
`git clone https://github.com/omicron-8/Oblique.jl`; the examples are complete drivers, and one runs from the
repository's root:

```sh
julia --project=. examples/shock_tube_1D.jl
```

or from `examples/` with `julia --project=.. shock_tube_1D.jl`.

## Documentation

The documentation is at <https://omicron-8.github.io/Oblique.jl/stable/>:
getting started, a guide to setting up a run, the methods, the API reference
and a developer guide. It is a Documenter site built from `docs/`, and builds
locally once its environment is instantiated:

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

and open `docs/build/index.html`. Its pages are Markdown in `docs/src`, readable
as they are.

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.test()'                     # the unit suite via Pkg
julia --project=. test/shardtests.jl                             # the unit tests, in worker processes
julia --project=. test/runtests.jl                               # the same, in one process
OBLIQUE_TEST_GROUP=core julia --project=. test/runtests.jl       # the quicker group
julia --project=. test/reference/compare.jl                      # the regression set, bit for bit
```

`test/threadtests.jl`, `test/mpitests.jl` and `test/gputests.jl` check that
threaded, decomposed and device runs reproduce serial. Run them with
`--project=.` (or from an environment that has Oblique developed by path
alongside `MPI` and `KernelAbstractions`).

## License

Oblique is released under the MIT license, in `LICENSE`. Some of the data the
tests and examples are held to come from elsewhere and keep their own terms:
`THIRD_PARTY.md` lists them.
