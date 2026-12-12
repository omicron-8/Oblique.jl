# API reference

```@meta
CurrentModule = Oblique
```

Every function and type a driver uses, by topic, in the order of the guide. A
driver loads the package with `using Oblique` and writes every name as
`Oblique.name`; the names are marked `public`, not exported.

| page | what it lists |
|---|---|
| [The problem](problem.md) | the physics: equations, gases, transport models |
| [The spaces](spaces.md) | the discretisations in space: fluxes, reconstructions, gradients |
| [Grids](grids.md) | the meshes' builders, their geometry and their cells |
| [Boundary conditions](boundaries.md) | the conditions and how they are attached |
| [Bodies](bodies.md) | implicit geometry, cut cells and the ghost-cell wall |
| [Adaptation](adaptation.md) | the octree's regrid and its criteria |
| [The run](run.md) | the integrator, the marching schemes, the step control, callbacks and diagnostics |
| [Linear solvers](solvers.md) | the implicit schemes' solvers and preconditioners |
| [Output and restart](output.md) | VTK files and restart files |
| [Threads, ranks and devices](parallel.md) | backends, communicators and decomposed grids |

## Optional package extensions

Three features load via package extensions when a driver loads the
corresponding package (`using MPI`, `using KernelAbstractions`, or
`using PNGFiles`): `MPIComm`, `GPUExec`, and `pictureToGrid`, each listed on
its topic page above.
