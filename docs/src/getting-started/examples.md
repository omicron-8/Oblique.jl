# The examples

Each file in `examples/` is a complete driver: it loads `Oblique`,
builds a problem, a grid and a run, and prints what it measures. Its header
describes the case, the answer it is checked against and the table it
reproduces.

```sh
julia --project=. examples/shock_tube_1D.jl
```

- **Output location.** VTK output goes to `out<Name>/` in the working
  directory, one folder per example, which git ignores (both at the repository
  root and in `examples/`); open the `.pvd`, `.pvtr` or `.pvtu` file in
  ParaView where there is one.
- **The `##` markers are cells** for the VS Code Julia extension. The setup and
  the run come first; the last cell plots with Plots.jl.
- **A resolution study is off by default.** The files marked *study* below end
  with a cell that reproduces their header's table, run by
  `OBLIQUE_STUDIES=1 julia file.jl`. Each claim rests on the finest row, so where
  that row takes most of the time `OBLIQUE_STUDIES=1` leaves it out and
  `OBLIQUE_STUDIES=all` runs it too; each header gives both times.
- **Threads**: `julia -t 4 file.jl`. The examples that pick `ThreadedExec` when
  there is more than one thread print the serial digits.
- **MPI**: `shock_tube_3D.jl` and `blast_regrid_2D.jl` run under
  `mpiexec -n 4 julia --project=. examples/file.jl` once their two lines marked
  `# <-- MPI` are uncommented. One rank is the serial run.
- **A device**: `blast_2D.jl`'s three lines marked `# <-- device` run it
  through KernelAbstractions, on its CPU backend or on a GPU.
- **A restart**: `cylinder_incompressible_2D.jl` writes restart files during its
  shedding run and continues from the last one.
- **Pictures**: `nozzle_picture_2D.jl` and `heat_rail_picture_2D.jl` need
  PNGFiles.jl.
- **Meshes OpenFOAM made** are in `examples/meshes/`, each case's dictionaries
  beside its mesh, compressed; `bash meshes/make.sh` makes them again with
  OpenFOAM 10. Running an example needs no OpenFOAM.

## A reading order

1. **First runs**: the shock tubes in 1D, 2D and 3D, an unstructured grid and a
   grid read from a picture. Then a nozzle as a duct, a 1D mesh whose faces
   carry the cross-section, against its exact flow.
2. **Meshes and adaptivity**: the blast on a box, on a refined octree and on a
   mesh that follows it, then a shock that travels; then meshes OpenFOAM made,
   a forward-facing step and a sphere.
3. **Embedded walls**: an exact oblique shock on cut cells, three kinds of wall
   on one cylinder, and a hypersonic bow shock under every face flux.
4. **The reacting gas**: two detonations of a one-step gas, then detailed
   chemistry: premixed flames against Cantera's, the thermodiffusive
   instability of a lean hydrogen flame, and a hydrogen detonation and its
   cells ([Reacting flow](../guide/chemistry.md)).
5. **Viscous flow**: Blasius' boundary layer and a cylinder at low Reynolds
   number.
6. **Incompressible flow**: the lid-driven cavity, the cylinder steady and
   shedding, on cut cells and on a mesh of blocks, a backward-facing step,
   natural convection, and a sphere in 3D.
7. **Heat conduction**: a Gaussian on a box, a rail read from a picture, and a
   pipe wall on cut cells against its exact answer.
8. **Adding a physics**: Burgers' equation, scalar and vector.
9. **DNS on the box**: the Taylor-Green vortex at Re 1600, then a flame,
   laminar against the mesh and wrinkled by turbulence, both on the
   finite-difference space.
10. **Turbulence and its models**: decaying isotropic turbulence against
    Comte-Bellot and Corrsin, then the turbulent channel against Moser, Kim and
    Mansour, each with every subgrid model.

## The files

Times are a default run on one thread.

### First runs

| file | shows | checked against | default |
|---|---|---|---|
| `shock_tube_1D.jl` | 1D Euler, a 1D limiter, MUSCL-Hancock | the exact Riemann solution (plot cell) | 20 s |
| `shock_tube_2D.jl` | an oblique diaphragm on a box periodic in y; `Inlet`, `SlipWall` | conservation | 20 s |
| `channel_unstructured_2D.jl` | an `UnstructGrid`: a Mach 5 channel with a constriction, or a nozzle | | 25 s |
| `shock_tube_3D.jl` | 3D, and the decomposed driver for the box | serial = N ranks | 35 s |
| `nozzle_picture_2D.jl` | a nozzle and bodies in the flow, read from a picture; `TotalPressure` | | 75 s |

### Ducts

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `nozzle_1D.jl` | quasi-one-dimensional flow: `UnstructGrid(x; area)`, a reservoir's `TotalPressure`, an `Outlet`; `FaceBoundary` against `CellBoundary`; a cylindrical blast in a duct | the exact steady flow, subsonic, with a standing shock and supersonic; `blast_2D.jl`'s box | 20 s | yes |

### Meshes and adaptivity

| file | shows | checked against | default |
|---|---|---|---|
| `blast_2D.jl` | the multidimensional limiters; threads; a device | x-y symmetry, conservation | 20 s |
| `blast_octree_2D.jl` | a statically refined `OctreeGrid`, 2:1 balance | a uniform level-8 run | 30 s |
| `blast_regrid_2D.jl` | `regrid!` following the shock, serial or decomposed | a uniform level-8 run; serial = N ranks | 35 s |
| `shock_bubble_2D.jl` | a travelling shock; refinement that follows and coarsens; an open domain's balance | a uniform run | 45 s |

### Meshes OpenFOAM made

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `forward_step_2D.jl` | `readPolyMesh` on the `rhoCentralFoam` tutorial's mesh; the same mesh stated as three blocks to `BlockMesh`; a corner treatment as a callback | Woodward and Colella's history; OpenFOAM on the same mesh; Rayleigh's pitot pressure | 2 min | yes |
| `sphere_snappy_3D.jl` | `PISO` on a 3D snappyHexMesh mesh of hexahedra and polyhedra | published drag, wake and separation; OpenFOAM on the same meshes; the cut cells | 1.1 min | yes |

### Embedded walls

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `wedge_cut_2D.jl` | cut cells, state redistribution, a regrid at a body | theta-beta-M, exactly | 50 s | yes |
| `cylinder_shock_walls_2D.jl` | cut cells, `GhostCellWall` and a staircase on one cylinder | convergence, mass balance | 1.6 min | yes |
| `bow_shock_2D.jl` | the face fluxes at Mach 6: Roe's carbuncle, the AUSM family, HLLC and HLLC-LM, the central-upwind and Rusanov's fluxes | Billig's stand-off and shape | 1 min | yes |

### The reacting gas

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `detonation_1D.jl` | a shock-triggered detonation, SLAU2 | the clamp never acting | 20 s | |
| `rotating_detonation_2D.jl` | a rotating detonation on a periodic strip | one sustained front | 35 s | |
| `premixed_flame_1D.jl` | detailed chemistry and mixture-averaged transport: `IdealGasMixture`, `Kinetics`, `TransportFits`, `Strang` around SSPRK3 with Rodas5P; hydrogen and methane flames at order 6 and on the finite volumes between `NonReflectingInlet` and `NonReflectingOutlet` | Cantera's freely propagating flames: their speeds and profiles | 4 min | yes |
| `premixed_flame_lowmach_1D.jl` | low-Mach detailed-chemistry flames under `LowMachNavierStokes` and `PIMPLE` (`MassFluxContinuity` and `DilatationContinuity`) with `StatedFlux` Danckwerts inflow: lean H₂ (Burke 2012) and stoichiometric CH₄ (Smooke) | Cantera's freely propagating flame speeds | 20 s | |
| `thermodiffusive_2D.jl` | the thermodiffusive instability of a lean hydrogen flame: a strip one wavelength wide, periodic across, the flame displaced by a cosine; `ConstantLewis` with the Soret effect, `ThermalDiffusionRatios`, on Burke et al.'s mechanism | Berger, Attili and Pitsch's (2022) dispersion relation at an equivalence ratio of 0.5 | 25 min | yes |
| `detonation_hydrogen_1D.jl` | a detonation of detailed chemistry in hydrogen, oxygen and argon from its ZND structure, at order 6 and on the finite volumes under the positivity limiter; the split step against the explicit route on coarse meshes | Cantera's Chapman-Jouguet speed and ZND structure | 3 min | yes |
| `detonation_cells_2D.jl` | the same detonation's cells in a channel, in the shock's frame, and their soot foil | Oran et al.'s cells, 3.1 by 5.4 cm in a channel 6 cm wide; serial or under MPI, the study a cluster's | 3 min | yes |

### Viscous flow

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `flat_plate_2D.jl` | `NavierStokes`, `NoSlipWall`, `surfaceLoads`, `TotalPressure`; in its study, a block mesh and a box graded to the plate | Blasius, Imai | 1.8 min | yes |
| `cylinder_compressible_2D.jl` | viscous flow on cut cells at Re 20 and 40, Mach 0.2 | published drag and wakes | 2 min | yes |

### Incompressible flow

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `lid_cavity_2D.jl` | `PISO` on a box and a refined tree | Ghia et al.; Botella & Peyret | 2.2 min | yes |
| `cylinder_incompressible_2D.jl` | cut cells, BDF2, a mesh following the wake, a restart; the same cylinder on twelve blocks with arcs, and the blocks cut short at a `ConvectiveOutlet` | published drag, wakes, Strouhal number; the cut cells against the fitted wall; a box cut short against the whole box | 13 min | yes |
| `backward_step_2D.jl` | `PISO` on two blocks graded to the walls; a velocity profile at an inlet | Gartling at Re 800; Armaly et al.'s measurements | 1.5 min | yes |
| `heated_cavity_2D.jl` | Boussinesq buoyancy, a scalar | de Vahl Davis | 1.1 min | yes |
| `heated_cavity_lowmach_2D.jl` | non-Boussinesq natural convection at `TH/TC = 4` (`LowMachNavierStokes`, `Gravity`, `Sutherland`, closed-domain `p0(t)` under `PIMPLE`) | Le Quere et al. (2005) mass conservation, `p0/p0_0` and Nusselt balance | 15 s | yes |
| `sphere_incompressible_3D.jl` | 3D, cut cells, threads | published drag, wake and separation | 1.5 min | yes |

### Heat conduction

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `heat_gaussian_2D.jl` | `Diffusion`, `ImplicitEuler` and the linear solvers | conservation | 15 s | |
| `heat_rail_picture_2D.jl` | a rail section read from a picture; explicit marching; `HeatTranCoef`, `FixedFlux` | | 25 s | |
| `heat_pipe_cut_2D.jl` | cut cells, the corrected face gradient, the solver routes | the exact heat load | 1.1 min | yes |

### DNS on the box

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `taylor_green_3D.jl` | `PointValueFD`, KEEP's flux and the transport terms at order 6 on a periodic box; threads; in its study the subgrid models, and the vortex incompressible under PISO with each | the spectral DNS's dissipation rate | 8 min | yes |
| `flame_turbulence_2D.jl` | a one-step flame at order 6 between `NonReflectingInlet` and `NonReflectingOutlet`; turbulence from a streamfunction on a strip periodic across; a `.pvd` series | the design order; Damköhler's ratio of speed to length | 5 min | yes |

### Turbulence and its models

| file | shows | checked against | default | study |
|---|---|---|---|---|
| `isotropic_turbulence_3D.jl` | a developed start, `TurbulentVelocity`, `rescaleSpectrum!` and `FourierField`; every subgrid model under PISO and at order 6 | Comte-Bellot and Corrsin's spectra | 11 min | yes |
| `channel_3D.jl` | the channel under PISO on a box graded to the walls, `UniformForce`, `FaceCourant`; every subgrid model | Moser, Kim and Mansour's DNS | 11 min | yes |
| `boundary_layer_3D.jl` | a spatially developing boundary layer with a wall model, its inflow recycled, `Recycling`, `ConvectiveOutlet`; under PISO and compressible at Mach 0.3 and 2 | Coles and Fernholz's and Schultz-Grunow's skin friction, the momentum integral, the log law | 4 min | yes, a cluster's but the first row |
| `channel_wallmodel_3D.jl` | the channel with a wall model, `WallFunction` and `EquilibriumWall`, with WALE's model and none, at Re_tau 395 to 5200 on a uniform box; the compressible channel at Mach 1.5 between isothermal walls, `UniformForce` as its source and `PowerLawViscosity` | Moser, Kim and Mansour's and Lee and Moser's DNS; Coleman, Kim and Moser's | 6 min | yes, a cluster's |

### Adding a physics

| file | shows | checked against | default |
|---|---|---|---|
| `burgers_2D.jl` | `Burgers` on every mesh kind and a regrid: the file to copy | the exact entropy solution | 55 s |
| `burgulence_2D.jl` | `VectorBurgers`, Rusanov's flux, a `.pvd` series | Hopf and Lax's exact solution | 50 s |
