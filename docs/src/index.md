# Oblique

Oblique is a finite-volume solver written from scratch in Julia, as a teaching code
and a research code. Every method in it is a value you choose when you set up a
run: a face flux, a reconstruction, a mesh, a time scheme, a linear solver. A
run is assembled from these values, and swapping one leaves the rest of the
driver unchanged. Clarity and interchangeable algorithms come before speed.

## What it solves

| physics | equations | space | marched by |
|---|---|---|---|
| `Euler`, `NavierStokes` | compressible flow in 1D, 2D and 3D, inviscid or viscous, with transported scalars, a one-step reacting gas or a mechanism's species and detailed kinetics | `FiniteVolume`, or on a box `PointValueFD` | explicit schemes, and `Strang` around one for detailed chemistry |
| `IncompressibleNavierStokes` | incompressible flow with passive scalars and Boussinesq buoyancy | `PressureVelocityFV` | `PISO` |
| `Diffusion` | transient heat conduction | `DiffusionFV` | explicit or implicit schemes |
| `Burgers`, `VectorBurgers` | Burgers' equation along a direction, and Burgers turbulence | `FiniteVolume` | explicit schemes |

All of them run on the same meshes, boundary conditions and time loop:

- a structured box, uniform or graded along each axis;
- unstructured meshes of polygons and polyhedra, built from points and faces,
  from blocks in the manner of OpenFOAM's `blockMesh`, or read from OpenFOAM's
  `polyMesh`, and quasi-one-dimensional ducts;
- quadtrees and octrees, refined statically or following the solution;
- bodies the mesh does not fit, by cut cells or ghost cells, and domains read
  from a picture.

A run can be serial, threaded, decomposed over MPI ranks, or on a GPU. A
threaded or decomposed run gives the serial answer bit for bit.

## How these pages are organised

- **Getting started** sets up a first simulation and explains how a driver
  script is put together. Read it first.
- **Guide** takes each part of a run in turn: the problem and its
  discretisation; the grid, its boundary conditions, bodies and adaptation; the
  run, its time marching, linear solvers and output; and parallel runs.
- **Methods** gives the equations and the numerical methods, with their
  references and what was measured of them.
- **API reference** lists every function and type a driver uses, with its
  options.
- **Developer guide** describes how the code is organised, how to extend it and
  how it is tested.

The code is a work in progress: the architecture is not final, and some basic
features are missing.
