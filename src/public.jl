# The API a driver uses: what the documentation describes and the examples call,
# by the layer that defines it. Every name here has a docstring. Marked public rather than exported, so a driver goes on
# writing 'Oblique.name'. The 'public' keyword needs Julia 1.11, so 'Oblique.jl' includes
# this file only there.

# the abstract types
public ExplicitMarchingScheme

# utility
public CSRList, indexOfIJK, SmallVec

# geometry
public Box, CSGComplement, CSGDiff, CSGIntersect, CSGUnion, Cylinder, Halfspace, Rotated,
       SampledGeometry, signedDistance, Sphere, Tagged, Translated

# backends
public GPUExec, SerialExec, ThreadedExec, Workspace

# parallel
public allGather, globalSum, isNotGhost, isOwned, KeepCells, MPIComm, myRank, nRanks,
       ownedCells, ownedFlags, partitionStat, reduceMax, reduceMin, reduceSum, SerialComm, ShareCells

# solvers
public AggregationAMG, BiCGStab, BlockLU, Chebyshev, ClassicalGramSchmidt2, ConjugateGradient,
       DeferredCorrection, DirectLU, FlexibleCG, FlexibleGMRES, GaussSeidel, GCR, GMRES, KCycle,
       ModifiedGramSchmidt, OperatorScaling,
       Gershgorin, init, Jacobi, MaxNorm, NoPreconditioner, ScaledMaxNorm, solve!,
       solverIterations, TwoNorm,
       VCycle, WCycle,
       LinearlyImplicitEuler, Rodas4, Rodas5P, ROS34PW2, SEULEX, AlphaQSS, StiffMethod, stiffIntegrate!,
       stiffScratch, stiffWork

# meshes
public ArcEdge, bisectionPartition, BlockMesh, blockPartition, CartesianDecomposition, CartesianGrid,
       CartesianGridBlocked, CellOrdering, GivenOrder, MortonOrder, ReverseCuthillMcKee, cellCentroid,
       domainCellId, cellCentroids, cellNeedsGradient, cellSecondMoment, cellSize,
       cellVertex, cellVertexes, cellVolume, faceCentroid, faceDistance, faceNormal, faceSecondMoment,
       FluentMeshData, FluentPatch, nCellVerts,
       checkBoundarySides, checkOctreeInvariants, CornerNeighbours, CurveEdge, cutReport,
       embedBoundary!, faceArea, FaceNeighbours, gridShape, isCutCell,
       isWallFace, LCell, levelHistogram, levelReport, MeshBlock, meshQuality, mortonPartition,
       nCellFaces,
       notGhostCells, notGhostFlags, notGhostMask, OctreeGrid, partitionedGrid,
       partitionedOctreeGrid, partitionedUnstructGrid, Periodic, pictureToGrid, PolyLineEdge, PolyMeshData,
       PolyPatch, RCell, readCellDecomposition, readDecomposedPolyMesh, readFluentMesh,
       readFluentMeshData, readPartition,
       readPolyMesh, readPolyMeshData,
       setBC!, UnstructGrid, valueLocation, WideNeighbours, Zerograd

# space
public Advective, AlongLine, BarthJespersen, CellBoundary, CellField, CENO, CellGradient, CellStates, Central, CentralDifference, ConservedField, CWENOZ,
       EddyViscosityField, FaceCentroid, GaussPoints, GradientField,
       CentralFace, CentralUpwindFlux, Characteristic, ComponentWise, Conservative,
       ConservedVars, Corrected, DiffusionFV, diffusionStableStep, DoubleFlux, Ducros, embeddedHaloDepth,
       FaceBoundary, FaceCentroids, faceConductance, faceGradient,
       FaceReconstruction, FiniteVolume, FixedValue, GenMinmod, GhostCellWall, grad, grad!, GreenGauss,
       haloDepth, Hybrid, LeastSquares, LinearUpwind, MC, Minmod, MultiDirectional, NoBuoyancy, NoForce, NoHybrid,
       NoDoubleFlux, NoPositivityLimit, NoShockCapturing, NoSource, Osher, Ospre, PointValueFD, PositivityLimiter,
       PressureVelocityFV, PrimitiveField, PrimitiveVars, Problem, realStateMask,
       redistributionReport, RusanovFlux, ShockCapturing, ShockEverywhere, Superbee,
       SymmetryPreserving, IsotropicCourant, FaceCourant, TENO, TENOSensor, thermalDiffusivity, Uncorrected, Unlimited, updateBoundary!, Upwind, UpwindGradient,
       VanAlbada, VanLeer, Venkatakrishnan, Vertices, wallStencilReport, WeightedLeastSquares, WENOJS,
       WENOUpwind, WENOZ

# physics
public distancePlus, EquilibriumWall, PowerLawViscosity, frictionVelocity, Kader, LogLaw, MixingLength, Reichardt,
       ResolvedWall, Spalding,
       temperaturePlus, WallFunction,
       velocityPlus,
       AUSMFlux, AUSMPlusFlux, Boussinesq, Burgers, CanteraFits, ChemkinFits, CompositeTransport,
       ConjugateWall, ConstantDiffusion, ConstantLewis, MixtureAveraged, MixtureConductivity, MixtureViscosity,
       PrandtlConduction, UnityLewis,
       ConstantViscosity, ConvectiveOutlet, CubeRootVolume, DensityField, Diffusion, DilatationField, dynamicCoefficient, DynamicKEquation,
       DynamicSmagorinsky,
       eddyViscosity, Euler, FaceFilter, FickianDiffusion, FilterAverage, FixedFlux, gammaEff, gasConstant,
       GodunovFlux, Gravity,
       HeatTranCoef, HLLCFlux, HLLCLMFlux, IdealGas, IncompressibleNavierStokes, Inlet, Inviscid,
       StatedFlux, StatedValues, SplitClosure, RiemannClosure,
       ThermalDiffusionRatios, TransportFits,
       IdealGasMixture, KEEPFlux, KEquation, Kinetics, LagrangianAverage, LaxFlux, layout, MachField, MassFractionField, MaxSpacing,
       Mechanism, NASAPolynomials, SpeciesTransport, composition, speciesIndex,
       LowMachNavierStokes, NavierStokes, NewtonianFluid, NonReflectingInlet,
       NonReflectingOutlet, NoAverage, NoSlipWall, NoSubgrid, OneStepReacIdealGas,
       OneStepReaction, Outlet, Pressure, PressureField, PressureOutlet, QCriterionField, RanochaFlux, reactCells!, RoeFlux,
       setConservedFromPrimitive!, Sigma, SLAU2Flux, SlipWall, Smagorinsky, soundSpeed,
       surfaceLoads, Sutherland, TemperatureField, TotalPressure, UniformForce, VectorBurgers, VelocityField, VelocityInlet, VorticityField, Vreman,
       WALE

# adaptation
public Adaptation, FunctionCriterion, GeometryCriterion, JumpCriterion, LimitedLinear,
       LohnerCriterion, MaxCriterion, PiecewiseConstant, regrid!

# io
public energySpectrum, FourierField, latestRestartStep, LevelCap, outputVTK, PVDCollection,
       readCantera, readChemkin, readYAML,
       readRestart!, rescaleSpectrum!, restartGrid, Slice, Stride, TurbulentVelocity,
       writeRestart

# time
public AtEnd, average, BackwardEuler, CovarianceField, Recycling, readRecycling!, BDF2, Callback, CrankNicolson, DilatationContinuity, EulerExplicit, evaluateField, EveryStep, EveryTime,
       FavreMeanField, ImplicitEuler, LandOnEnd, LSRK3, LSRK4, MassFluxContinuity, MayOvershoot, MeanField, MUSCLHancock, MUSCLMidpoint, PIMPLE, PISO, ProductMeanField,
       readAverage!, Regrid, Restart, Richtmyer, RMSField, RunningAverage, SingleStep, SSPRK2, SSPRK3, stableTimeStep, step!, StepControl, Strang,
       sync!, thermodynamicPressure
