module Oblique

abstract type Grid{D} end
abstract type Mesh{D} end
abstract type FaceBasedMesh{D} <: Mesh{D} end
const GridView{D}          = Mesh{D}
const FaceBasedGridView{D} = FaceBasedMesh{D}
const GridOrView{D} = Union{Grid{D}, GridView{D}}

abstract type BoundaryCondition end

abstract type RefinementCriterion end
abstract type Prolongation end
abstract type Decimation end
abstract type ImplicitGeometry{D} end

abstract type StencilKind end
abstract type GradientScheme end
abstract type FaceGradientScheme end

abstract type Communicator end
abstract type ExecutionBackend end

abstract type FluxScheme end
abstract type SourceModel end
abstract type ThermoModel end
abstract type DiffusionModel end
abstract type TransportModel end
abstract type SubgridModel end
abstract type BuoyancyModel end
abstract type BodyForce <: SourceModel end
abstract type MarchingScheme end
"""
    ExplicitMarchingScheme

The marching schemes that take explicit steps: `EulerExplicit`, `MUSCLHancock`,
`MUSCLMidpoint`, `SSPRK2`, `SSPRK3`, `LSRK3`, `LSRK4` and `Richtmyer`. A new
explicit scheme subtypes it and adds an `advance!` method.
"""
abstract type ExplicitMarchingScheme <: MarchingScheme end
abstract type ImplicitMarchingScheme <: MarchingScheme end

abstract type LinearOperator end
abstract type LinearSolver end

abstract type Field end

# One module, one folder per layer, the layers in order: a file reads only what
# its own layer and the earlier ones define (test/unit/sourceTree.jl checks it).
# Optional packages (MPI, KernelAbstractions, PNGFiles) live in package
# extensions under 'ext/', keeping the core standard-library-only.
include("utility/smallArrays.jl")
include("utility/dual.jl")
include("utility/lists.jl")
include("utility/failures.jl")
include("utility/checksum.jl")

include("geometry/implicitGeometry.jl")

include("backends/workspace.jl")
include("backends/execution.jl")
include("backends/deviceChecks.jl")

include("parallel/ownership.jl")
include("parallel/parallel.jl")
include("parallel/sharing.jl")

include("solvers/linearSolvers.jl")
include("solvers/gmres.jl")
include("solvers/algebraicMultigrid.jl")
include("solvers/conjugateGradient.jl")
include("solvers/stiff.jl")

include("meshes/grid.jl")
include("meshes/domain.jl")
include("meshes/grading.jl")
include("meshes/CartesianGrids.jl")
include("meshes/partitionCartesian.jl")
include("meshes/cellOrdering.jl")
include("meshes/unstructGrids.jl")
include("meshes/blockMesh.jl")
include("meshes/polyMesh.jl")
include("meshes/fluentMesh.jl")
include("meshes/partitionUnstruct.jl")
include("meshes/decomposedPolyMesh.jl")
include("meshes/embeddedGeometry.jl")
include("meshes/cutCells.jl")
include("meshes/octreeGrids.jl")
include("meshes/partitionOctree.jl")
include("meshes/cutGrid.jl")
include("meshes/meshQuality.jl")

include("space/equationInterface.jl")
include("space/limiters.jl")
include("space/gradients.jl")
include("space/boundaries.jl")
include("space/ghostCellWall.jl")
include("space/reconstruction.jl")
include("space/positivity.jl")
include("space/hybrid.jl")
include("space/faceQuadrature.jl")
include("space/doubleFlux.jl")
include("space/subgrid.jl")
include("space/testFilter.jl")
include("space/finiteVolume.jl")
include("space/quadraticFit.jl")
include("space/ceno.jl")
include("space/cweno.jl")
include("space/pointValueFD.jl")
include("space/centralFluxes.jl")
include("space/redistribution.jl")
include("space/diffusionFV.jl")
include("space/faceOperators.jl")
include("space/pressureVelocityFV.jl")
include("space/fields.jl")

include("physics/EulerEq.jl")
include("physics/thermo.jl")
include("physics/bodyForce.jl")
include("physics/mechanism.jl")
include("physics/mixture.jl")
include("physics/kineticTheory.jl")
include("physics/frozenGas.jl")
include("physics/kinetics.jl")
include("physics/reactor.jl")
include("physics/subgrid.jl")
include("physics/transport.jl")
include("physics/mixtureTransport.jl")
include("physics/wallLaws.jl")
include("physics/eulerBoundaries.jl")
include("physics/diffusionEq.jl")
include("physics/burgersEq.jl")
include("physics/vectorBurgersEq.jl")
include("physics/incompressibleEq.jl")
include("physics/incompressibleBoundaries.jl")
include("physics/lowMachEq.jl")
include("physics/lowMachBoundaries.jl")
include("physics/fields.jl")

include("adaptation/octreeRegrid.jl")

include("io/outputVTK.jl")
include("io/restart.jl")
include("io/turbulence.jl")
include("io/yamlReader.jl")
include("io/mechanismReading.jl")
include("io/chemkin.jl")
include("io/canteraYaml.jl")

include("time/stepControl.jl")
include("time/schemes.jl")
include("time/implicitSchemes.jl")
include("time/pressureSchemes.jl")
include("time/integrator.jl")
include("time/lowMachSchemes.jl")
include("time/split.jl")
include("time/averages.jl")
include("time/recycling.jl")

# The API a driver uses. The keyword is Julia 1.11's, and an older parser rejects it.
VERSION >= v"1.11" && include("public.jl")

end
