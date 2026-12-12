# The viscous terms of 'NavierStokes': the transport slot and its face term, the
# face-gradient vector, the viscous flux and time step, and the viscous walls.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# A transport model with no face term, to test what the slot asks of a space and
# a scheme before any model computes one.
struct StandInTransport <: Oblique.TransportModel end

# ---------------------------------------------------------------------------
# The slot is a no-op until it holds a model: 'Euler' is 'NavierStokes' with
# none, an inviscid problem has the depths and the signature that name it, and a
# transport model asks for the corrected face gradient and the halo it reads.
@asfunction @testset "The transport slot" begin
  @test Oblique.Euler(dim = 2, thermo = TEST_GAS, passiveScalars = 1) ===
        Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, passiveScalars = 1,
                         transport = Oblique.Inviscid())
  @test_throws UndefKeywordError Oblique.NavierStokes(dim = 2, thermo = TEST_GAS)
  @test_throws MethodError Oblique.Euler(dim = 2, thermo = TEST_GAS, transport = Oblique.Inviscid())

  problem = eulerProblem(2)
  @test problem.physics.transport === Oblique.Inviscid()
  @test Oblique.transportModel(problem.physics) === Oblique.Inviscid()
  @test Oblique.transportModel(Oblique.Burgers(direction = [1.0, 0.0])) === Oblique.Inviscid()
  @test problem.space.faceGradient === Oblique.Uncorrected()
  @test Oblique.haloDepth(problem, Oblique.EulerExplicit()) == 1
  @test Oblique.haloDepth(problem, Oblique.MUSCLHancock()) == 2
  @test Oblique.gradientHaloDepth(problem, Oblique.EulerExplicit()) == 0
  @test isbits(problem)

  space(fg) = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                               faceGradient = fg)
  viscous(fg) = Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = TEST_GAS,
                                             transport = StandInTransport()), space(fg))

  # A transport term needs the corrected face gradient, and says so.
  msg = try Oblique.checkProblem(viscous(Oblique.Uncorrected()), Oblique.MUSCLHancock()); ""
        catch e; sprint(showerror, e) end
  @test occursin("Corrected", msg)

  # It reads the cell gradients on both sides of a face: one layer more than the
  # gradient reaches, whatever the scheme reads.
  p = viscous(Oblique.Corrected(Oblique.LeastSquares(Oblique.WideNeighbours())))
  @test Oblique.checkProblem(p, Oblique.MUSCLHancock()) === nothing
  @test Oblique.haloDepth(p, Oblique.EulerExplicit()) == 2
  @test Oblique.gradientHaloDepth(p, Oblique.EulerExplicit()) == 2
  @test Oblique.haloDepth(p, Oblique.MUSCLHancock()) == 2

  # Richtmyer writes its own staggered step, which has no transport term.
  @test_throws ErrorException Oblique.checkProblem(p, Oblique.Richtmyer())
  @test Oblique.checkProblem(problem, Oblique.Richtmyer()) === nothing

  # The signature names the slot and the face gradient, inviscid or not, and
  # the physics as a driver builds it.
  g     = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  integ = testRun(problem, Oblique.MUSCLHancock(), g)
  sig   = Oblique.equationSignature(integ)
  @test startswith(sig, "Euler; ")
  @test occursin("; transport Inviscid;", sig)
  @test occursin("; faceGradient Uncorrected;", sig)
  sigP  = Oblique.equationSignature(p, Oblique.MUSCLHancock(), Float64, 2)
  @test startswith(sigP, "NavierStokes; ")
  @test occursin("; transport StandInTransport;", sigP)
end

# ---------------------------------------------------------------------------
# A Newtonian fluid is a value a kernel can capture, converted once to the run's
# float type, and named by the signature.
@asfunction @testset "NewtonianFluid" begin
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.72)
  @test isbits(fluid)
  @test fluid.bulk === 0.0
  @test Oblique.viscosity(fluid, 300.0) === 1.8e-5
  @test Oblique.conductivity(fluid, TEST_GAS, 300.0, nothing) == 1.8e-5 * 1000.0 / 0.72

  reacting = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Cp_b = 1200.0,
                                     gamma_b = 1.3, Q = 1.0e6)
  @test Oblique.conductivity(fluid, reacting, 300.0, Oblique.SmallVec((0.5,))) ==
        1.8e-5 * 1100.0 / 0.72

  f32 = Oblique.withFloatType(Float32, fluid)
  @test f32 isa Oblique.NewtonianFluid{Float32, Oblique.ConstantViscosity{Float32}}
  @test f32.law.mu === 1.8f-5 && f32.conduction.Pr === 0.72f0

  physics = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = fluid)
  problem = Oblique.Problem(physics,
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                         faceGradient = Oblique.Corrected()))
  @test isbits(problem)
  @test Oblique.transportModel(physics) === fluid
  @test Oblique.withFloatType(Float32, problem).physics.transport === f32
  @test Oblique.checkProblem(problem, Oblique.MUSCLHancock()) === nothing
  @test Oblique.haloDepth(problem, Oblique.EulerExplicit()) == 2
end

# ---------------------------------------------------------------------------
# The face-gradient vector reproduces a linear field's whole gradient, on every
# grid type, at a coarse-fine interface and on a cut mesh, and at a boundary
# face across the ghost a condition fills: the interior gradient's tangential
# part, and the two-point normal derivative over 'faceDistance'. The cell
# gradient is 'grad''s, so this is the composition a caller gets.
function linearFaceVectorError(grid; D = 2)
  g0  = D == 2 ? [2.5, -1.25] : [2.5, -1.25, 0.75]
  phi = x -> sum(g0[d] * x[d] for d = 1:D) + 3.0
  U   = reshape([phi(Oblique.valueLocation(grid, c)) for c = 1:grid.nCells], :, 1)
  G, fail = Oblique.grad(Oblique.LeastSquares(Oblique.WideNeighbours()), grid, U)
  bad = Oblique.succeeded(fail) ? 0 : fail.cell        # a rank-deficient neighbourhood
  worst, nInner, nBoundary = 0.0, 0, 0
  for f = 1 : Oblique.nComputedFaces(grid)
    cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
    (cL == bad || cR == bad) && continue
    gL, gR = Oblique.gradientCell(grid, cL), Oblique.gradientCell(grid, cR)
    hasL, hasR = gL > 0, gR > 0
    Oblique.faceArea(grid, f) > 0 || continue           # a face buried in a body
    n  = Oblique.faceNormal(grid, f)
    gn = sum(g0[d] * n[d] for d = 1:D)
    if hasL && hasR
      phiL, phiR = U[cL], U[cR]
      nInner += 1
    else
      # The ghost a condition reproducing the field would fill: the interior
      # value carried across the face's spacing along the normal.
      dist = Oblique.gradientDistance(grid, f)
      phiL = hasL ? U[cL] : U[cR] - dist * gn
      phiR = hasR ? U[cR] : U[cL] + dist * gn
      nBoundary += 1
    end
    v = Oblique.faceGradientVector(grid, f, G, 1, phiL, phiR, gL, gR)
    worst = max(worst, maximum(abs(v[d] - g0[d]) for d = 1:D))
  end
  return worst, nInner, nBoundary
end

@asfunction @testset "The face-gradient vector" begin
  for (name, grid, D) in
      (("Cartesian 2D",   Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0]), 2),
       ("Cartesian 3D",   Oblique.CartesianGrid([5,4,4], zeros(3), ones(3)),  3),
       ("Unstructured",   smallUnstruct(8,6),                             2),
       ("Octree refined", Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3,
                            maxLevel = 5, refine = (x,l) -> x[1] < 0.5),  2),
       ("Octree 3D",      Oblique.OctreeGrid(zeros(3), ones(3); level = 2,
                            maxLevel = 3, refine = (x,l) -> x[1] < 0.5),  3))
    @testset "$name" begin
      w, ni, nb = linearFaceVectorError(grid; D = D)
      @test ni > 0 && nb > 0
      @test w < 1.0e-12
    end
  end

  # A cut mesh: values at the fluid centroids, cut faces between them, and the
  # wall faces, which are boundary faces with the level set's normal.
  for D in (2, 3)
    grid = Oblique.OctreeGrid(zeros(D), ones(D); level = 4)
    nv   = D == 2 ? [cosd(30.0), sind(30.0)] : [cosd(30.0), sind(30.0), 0.3]
    nv   = nv ./ sqrt(sum(nv.^2))
    Oblique.embedBoundary!(grid, Oblique.Halfspace(nv, fill(0.39, D));
                       names = Dict(Int8(1) => :wall), redistribute = false)
    @testset "cut $(D)D" begin
      w, ni, nb = linearFaceVectorError(grid; D = D)
      @test ni > 0 && nb > 0
      @test w < 1.0e-11
    end
  end

  # A constant has an exactly zero gradient at every face, the property the
  # viscous flux of a uniform flow rests on.
  grid = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3, maxLevel = 4,
                        refine = (x,l) -> x[2] < 0.5)
  U    = fill(7.25, grid.nCells, 1)
  G, _ = Oblique.grad(Oblique.LeastSquares(Oblique.WideNeighbours()), grid, U)
  zero = true
  for f = 1 : Oblique.nComputedFaces(grid)
    cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
    v = Oblique.faceGradientVector(grid, f, G, 1, 7.25, 7.25,
                               Oblique.gradientCell(grid, cL), Oblique.gradientCell(grid, cR))
    zero &= all(iszero, v)
  end
  @test zero
end

# ---------------------------------------------------------------------------
# The viscous flux, isolated: the transport term alone, gathered per cell, for
# states whose answer is known exactly. Every cell, ghosts included, holds the
# field at its own location, which is what a condition reproducing it would fill.
const TEST_FLUID = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7)

viscousProblem(dim; fluid = TEST_FLUID) =
  Oblique.Problem(Oblique.NavierStokes(dim = dim, thermo = TEST_GAS, transport = fluid),
              Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                               faceGradient = Oblique.Corrected()))

@asfunction @testset "The viscous flux" begin
  mu, k = 2.0e-2, 2.0e-2 * 1000.0 / 0.7
  L = Oblique.layout(viscousProblem(2).physics)

  # A uniform flow adds exactly nothing, on every mesh kind.
  for (name, grid) in (("box",     Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0])),
                       ("unstruct", smallUnstruct(8, 6)),
                       ("octree",  Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3,
                                                  maxLevel = 4, refine = (x,l) -> x[1] < 0.5)))
    integ = testRun(viscousProblem(2), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, x -> (300.0, [40.0, -15.0], 1.0e5))
    F, F_f = viscousRate(integ)
    @test all(iszero, F_f)
  end

  # Uniform shear, u = (gamma*y, 0) at uniform T and P: the stress is uniform, so
  # it moves no momentum, and its work heats every cell at exactly mu*gamma^2.
  gamma = 50.0
  grid  = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  integ = testRun(viscousProblem(2), Oblique.MUSCLHancock(), grid)
  setFlowField!(integ, x -> (300.0, [gamma * x[2], 0.0], 1.0e5))
  F, _ = viscousRate(integ)
  own  = [Oblique.isOwned(grid, c) for c = 1 : grid.nCells]
  @test maximum(abs, F[own, L.irhou]) < 1.0e-10
  @test maximum(abs, F[own, L.irhoEt] .- mu * gamma^2) < 1.0e-10 * mu * gamma^2
  @test all(iszero, F[:, L.irho])

  # A quadratic temperature at rest: the conduction is exactly 2*a*k everywhere.
  a = 400.0
  setFlowField!(integ, x -> (300.0 + a * x[1]^2, [0.0, 0.0], 1.0e5))
  F, _ = viscousRate(integ)
  @test maximum(abs, F[own, L.irhoEt] .- 2 * a * k) < 1.0e-9 * 2 * a * k
  @test maximum(abs, F[own, L.irhou]) == 0.0

  # On a refined tree and a cut mesh the uniform stress still moves no momentum:
  # the face gradient is exact for the linear velocity, and each cell's faces
  # close.
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                        refine = (x,l) -> sum((x .- 0.5).^2) < 0.06)
  cut  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
  Oblique.embedBoundary!(cut, Oblique.Halfspace([cosd(30.0), sind(30.0)], [0.39, 0.39]);
                     names = Dict(Int8(1) => :wall), redistribute = false)
  for g in (tree, cut)
    integ = testRun(viscousProblem(2), Oblique.MUSCLHancock(), g)
    setFlowField!(integ, x -> (300.0, [gamma * x[2], 0.0], 1.0e5))
    F, _ = viscousRate(integ)
    own  = [Oblique.isOwned(g, c) && Oblique.cellVolume(g, c) > 0 for c = 1 : g.nCells]
    @test maximum(abs, F[own, L.irhou]) < 1.0e-8 * mu * gamma
  end

  # The face loop allocates nothing per face.
  integ = testRun(viscousProblem(2), Oblique.MUSCLHancock(), grid)
  setFlowField!(integ, x -> (300.0, [gamma * x[2], 0.0], 1.0e5))
  F_f = zeros(Oblique.nComputedFaces(grid), size(integ.U, 2))
  @test allocOf(() -> Oblique.transportFlux!(integ.physics.transport, F_f, grid, integ.U, integ.V,
                                         0.0, integ.problem, integ.data.ws,
                                         Oblique.SerialExec())) < 2048
end

# ---------------------------------------------------------------------------
# A whole viscous run: it changes the answer, conserves mass and, in a box of
# slip walls, energy to round-off, and every loop body it adds can be compiled
# for a device and, in Float32, widens nothing.
function viscousBoxRun(; fluid = TEST_FLUID, exec = Oblique.SerialExec(), T = Float64,
                       nSteps = 10)
  grid = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 0.75])
  for side in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, side, Oblique.SlipWall())
  end
  problem = fluid === nothing ? eulerProblem(2) : viscousProblem(2; fluid = fluid)
  integ = Oblique.init(problem, Oblique.MUSCLHancock(), grid;
                   ws = Oblique.Workspace(zeros(T, 200 * max(grid.nCells, grid.nFaces))),
                   control = Oblique.StepControl(cfl = 0.4), exec = exec)
  setFlowField!(integ, x -> (300.0 + 200.0 * exp(-20.0 * sum((x .- 0.4).^2)),
                             [30.0 * sin(2pi * x[2]), 0.0], 1.0e5))
  Oblique.sync!(integ)
  for _ = 1 : nSteps
    Oblique.step!(integ)
  end
  return integ
end

@asfunction @testset "A viscous run" begin
  L    = Oblique.layout(viscousProblem(2).physics)
  total(integ, k) = sum(integ.U[c, k] * Oblique.cellVolume(integ.grid, c)
                        for c = 1 : integ.grid.nCells if Oblique.isOwned(integ.grid, c))
  start = setFlowField!(testRun(viscousProblem(2), Oblique.MUSCLHancock(),
                                Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 0.75])),
                        x -> (300.0 + 200.0 * exp(-20.0 * sum((x .- 0.4).^2)),
                              [30.0 * sin(2pi * x[2]), 0.0], 1.0e5))
  v = viscousBoxRun()
  e = viscousBoxRun(fluid = nothing)
  @test all(isfinite, v.U)
  @test abs(total(v, L.irho) - total(start, L.irho)) < 1.0e-14 * total(start, L.irho)
  @test abs(total(v, L.irhoEt) - total(start, L.irhoEt)) < 1.0e-14 * total(start, L.irhoEt)
  @test maximum(abs, v.U .- e.U) > 1.0e-6 * maximum(abs, e.U)

  checked = Oblique.CheckedExec()
  c = viscousBoxRun(exec = checked)
  @test c.U == v.U
  @test Oblique.admissible(checked.report)

  checked32 = Oblique.CheckedExec()
  c32 = viscousBoxRun(exec = checked32, T = Float32)
  @test all(isfinite, c32.U)
  @test isempty(checked32.report.widened)
  @test maximum(abs, c32.U .- v.U) < 1.0e-5 * maximum(abs, v.U)
end

# ---------------------------------------------------------------------------
# The viscous step. On a uniform state it is the face-form diffusion limit of
# the largest diffusivity, combined harmonically with the convective one; each
# limit is exact alone, so on a diffusion-dominated case the combination is
# stable to 1.3 of itself and unstable by 1.9 on every explicit scheme; and on a
# cut mesh the uncut scale stands because state redistribution carries the
# slivers, without which the same run fails at once.
function diffusionDominated(frac, scheme; steps = 300, mu = 5.0,
                            grid = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]),
                            conditions = Dict{Symbol,Any}())
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.72)
  for side in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, side, get(conditions, side, Oblique.SlipWall()))
  end
  integ = Oblique.init(viscousProblem(2; fluid = fluid), scheme, grid;
                   ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = frac))
  setFlowField!(integ, x -> (300.0 + 50.0 * exp(-30.0 * sum((x .- [0.5, 0.6]).^2)),
                             [5.0 * sin(2pi * x[2]), 5.0 * sin(2pi * x[1])], 1.0e5))
  Oblique.sync!(integ)
  for _ = 1 : steps
    Oblique.step!(integ)
  end
  return integ
end

@asfunction @testset "The viscous step" begin
  mu    = 5.0
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.72)
  grid  = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
  for side in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, side, Oblique.SlipWall())
  end
  T0, P0 = 300.0, 1.0e5
  rho  = P0 / (TEST_GAS.R * T0)
  h    = 1.0 / 16
  dtc  = h / (2 * sqrt(TEST_GAS.gamma * P0 / rho))     # the faces' sum at rest in 2D
  dtv  = h^2 / (4 * max(4 * mu / 3, TEST_GAS.gamma * mu / 0.72) / rho)
  for frac in (0.4, 0.9)
    integ = Oblique.init(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid;
                     ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces)),
                     control = Oblique.StepControl(cfl = frac))
    setFlowField!(integ, x -> (T0, [0.0, 0.0], P0))
    Oblique.sync!(integ)
    @test Oblique.stableTimeStep(integ) ≈ frac / (1 / dtc + 1 / dtv) rtol = 1.0e-13
  end

  L = Oblique.layout(viscousProblem(2).physics)
  for scheme in (Oblique.EulerExplicit(), Oblique.MUSCLHancock(), Oblique.MUSCLMidpoint())
    for frac in (0.9, 1.3)
      @test maximum(diffusionDominated(frac, scheme).V[:, L.iT]) < 310.0   # the 350 K bump diffuses
    end
    @test maximum(diffusionDominated(1.9, scheme).V[:, L.iT]) > 350.0
  end

  function sliverRun(redistribute)
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
    Oblique.embedBoundary!(g, Oblique.Halfspace([0.5, 0.42], [sin(0.4), -cos(0.4)]);
                       names = :wall, redistribute = redistribute)
    try
      integ = diffusionDominated(0.9, Oblique.MUSCLHancock(); steps = 200, grid = g)
      return all(isfinite, integ.U[[Oblique.isOwned(g, c) for c = 1 : g.nCells], :])
    catch
      return false
    end
  end
  @test sliverRun(true)
  @test !sliverRun(false)

  # An embedded no-slip wall couples its cell to a ghost holding -u across
  # 'gradientDistance', a face like the box's, and the limit counts it. Left
  # out, the step was 1.54 times too long for this wall's cells: at the full
  # limit the velocity grew from 5 to 41 m/s in 600 steps, and a cylinder at
  # Re 20 lost its symmetry at 0.8. Counted, the run is calm at the full limit.
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(g, Oblique.Halfspace([0.5, 0.42], [sin(0.4), -cos(0.4)]); names = :wall)
  own  = [Oblique.isOwned(g, c) for c = 1 : g.nCells]
  calm = diffusionDominated(1.0, Oblique.MUSCLHancock(); grid = g, steps = 600,
                            conditions = Dict{Symbol,Any}(:wall => Oblique.NoSlipWall()))
  @test maximum(calm.V[own, L.iT]) < 310.0
  @test maximum(abs, calm.V[own, L.iu]) < 5.0          # the initial swirl's amplitude
end

# ---------------------------------------------------------------------------
# The no-slip wall. Couette flow between a wall at rest and a moving one reaches
# the linear profile with the wall shear mu*U/H on each; steady conduction
# between two isothermal walls is a fixed point with the heat flux k*dT/H; and
# on a cut mesh the wall's ghost carries a linear shear across an inclined wall
# exactly, so a uniform stress there moves no momentum.
@asfunction @testset "The no-slip wall" begin
  mu = 1.0
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.7)
  k  = mu * TEST_GAS.Cp / 0.7
  U0, H = 1.0, 1.0

  # Couette, marched from rest.
  grid = Oblique.CartesianGrid([4, 16], [0.0, 0.0], [0.25, H]; periodic = (true, false))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(grid, :top,    Oblique.NoSlipWall(velocity = [U0, 0.0]))
  integ = Oblique.init(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid;
                   ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.8))
  setFlowField!(integ, x -> (300.0, [0.0, 0.0], 1.0e5))
  Oblique.sync!(integ)
  rho = 1.0e5 / (TEST_GAS.R * 300.0)
  Oblique.solve!(integ, 2.0 * rho * H^2 / mu)          # two diffusion times: e^-17 left
  L   = Oblique.layout(integ.physics)
  own = [Oblique.isOwned(grid, c) for c = 1 : grid.nCells]
  y   = [Oblique.cellCentroid(grid, c)[2] for c = 1 : grid.nCells]
  # The transverse velocity is the truncation error's, largest in a wall cell
  # and falling at second order: 1.9e-6, 4.3e-7 and 8.6e-8 at 16, 32 and 64
  # cells.
  @test maximum(abs, integ.V[own, L.iu[1]] .- U0 .* y[own]) < 1.0e-4 * U0
  @test maximum(abs, integ.V[own, L.iu[2]]) < 4.0e-6 * U0
  top, bottom = Oblique.surfaceLoads(integ, :top), Oblique.surfaceLoads(integ, :bottom)
  shear = mu * U0 / H * 0.25                         # times the walls' length
  @test top.force[1] ≈ -shear rtol = 1.0e-3          # the fluid holds the lid back
  @test bottom.force[1] ≈ shear rtol = 1.0e-3        # ...and drags the floor along
  # The walls are adiabatic: the lid's work on the flow is not heat. What is
  # left is the round-off of a ghost's temperature, rebuilt from its pressure.
  @test abs(top.heat) < 1.0e-6 * shear * U0
  @test abs(bottom.heat) < 1.0e-6 * shear * U0

  # Steady conduction between isothermal walls: the linear profile at rest is a
  # fixed point, and the heat each wall takes is k*dT/H over its length.
  T1, T2 = 400.0, 300.0
  grid = Oblique.CartesianGrid([4, 10], [0.0, 0.0], [0.25, H]; periodic = (true, false))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(temperature = T1))
  Oblique.setBC!(grid, :top,    Oblique.NoSlipWall(temperature = T2))
  integ = testRun(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid)
  setFlowField!(integ, x -> (T1 + (T2 - T1) * x[2] / H, [0.0, 0.0], 1.0e5))
  Oblique.sync!(integ)
  F, _ = viscousRate(integ)
  own  = [Oblique.isOwned(grid, c) for c = 1 : grid.nCells]
  @test maximum(abs, F[own, L.irhoEt]) < 1.0e-10 * k * (T1 - T2) / H^2
  q = k * (T1 - T2) / H * 0.25
  @test Oblique.surfaceLoads(integ, :top).heat ≈ q rtol = 1.0e-12
  @test Oblique.surfaceLoads(integ, :bottom).heat ≈ -q rtol = 1.0e-12

  # A cut no-slip wall: a shear parallel to an inclined wall at rest, linear in
  # the distance from it, is carried across the wall face by the mirrored ghost,
  # in every cell large enough to read its wall from its own centroid. The box's
  # sides keep the ghosts 'setFlowField!' gave them, which hold the field.
  nrm  = [cosd(30.0), sind(30.0)]                    # out of the solid, into the flow
  tng  = [-nrm[2], nrm[1]]
  base = [0.39, 0.39]
  cut  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
  Oblique.embedBoundary!(cut, Oblique.Halfspace(base, nrm); names = Dict(Int8(1) => :wall),
                     redistribute = false)
  for side in keys(cut.boundaryGroup)
    Oblique.setBC!(cut, side, side == :wall ? Oblique.NoSlipWall() : Oblique.Zerograd())
  end
  integ = testRun(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), cut)
  gam   = 30.0
  setFlowField!(integ, x -> (300.0, gam * sum((x .- base) .* nrm) .* tng, 1.0e5))
  wall = cut.boundaryGroup[:wall]               # its ghosts from the condition itself
  Oblique.evaluateBoundary!(wall.boundaryCondition, wall, integ.U, integ.V, 0.0, integ.physics,
                        cut, Oblique.SerialExec())
  F, _ = viscousRate(integ)
  readsOwn(f) = Oblique.isWallFace(cut, f) && Oblique.gradientDistance(cut, f) == Oblique.faceDistance(cut, f)
  near = [Oblique.isOwned(cut, c) && Oblique.cellVolume(cut, c) > 0 &&
          any(readsOwn(Oblique.cellFace(cut, c, i)[1]) for i = 1 : Oblique.nCellFaces(cut, c))
          for c = 1 : cut.nCells]
  @test count(near) > 0
  @test maximum(abs, F[near, L.irhou]) < 1.0e-8 * mu * gam

  # A fluid at rest beside adiabatic no-slip walls stays at rest.
  grid = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for side in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, side, Oblique.NoSlipWall())
  end
  integ = testRun(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid)
  setFlowField!(integ, x -> (300.0, [0.0, 0.0], 1.0e5))
  Oblique.sync!(integ)
  U0s = copy(integ.U)
  for _ = 1 : 5
    Oblique.step!(integ)
  end
  own6 = [Oblique.isOwned(grid, c) for c = 1 : grid.nCells]
  @test integ.U[own6, :] == U0s[own6, :]
end

# ---------------------------------------------------------------------------
# Viscous heating, and the slip wall. Couette flow between two walls at one
# temperature, the top one moving, heats to the parabola mu U^2/(2k) (y/H)(1-y/H)
# above it, and the lid's work mu U^2/H leaves as heat through the two walls,
# half through each. A slip wall is free of shear and adiabatic: against a
# stagnation flow, linear with a uniform stress, its faces carry the normal
# stress exactly and no energy, on the box and on an inclined cut wall.
@asfunction @testset "Viscous heating and the slip wall" begin
  mu = 10.0
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.7)
  k  = mu * TEST_GAS.Cp / 0.7
  U0, H, Tw = 200.0, 1.0, 300.0

  # Couette with viscous heating, from the linear velocity at the wall
  # temperature, for seventeen e-foldings of the slowest thermal mode.
  grid = Oblique.CartesianGrid([4, 16], [0.0, 0.0], [0.25, H]; periodic = (true, false))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(temperature = Tw))
  Oblique.setBC!(grid, :top,    Oblique.NoSlipWall(velocity = [U0, 0.0], temperature = Tw))
  integ = testRun(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid; cfl = 0.8,
                  endPolicy = Oblique.LandOnEnd())
  setFlowField!(integ, x -> (Tw, [U0 * x[2] / H, 0.0], 1.0e5))
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.1)
  L    = Oblique.layout(integ.physics)
  own  = [Oblique.isOwned(grid, c) for c = 1 : grid.nCells]
  y    = [Oblique.cellCentroid(grid, c)[2] / H for c = 1 : grid.nCells]
  rise = mu * U0^2 / (8 * k)                         # at the centre, 3.5 K
  @test maximum(abs, integ.V[own, L.iT] .- (Tw .+ 4 * rise .* y[own] .* (1 .- y[own]))) <
        0.01 * rise
  q = mu * U0^2 / (2 * H) * 0.25                     # into each wall, over its length
  @test Oblique.surfaceLoads(integ, :top).heat ≈ q rtol = 1.0e-5
  @test Oblique.surfaceLoads(integ, :bottom).heat ≈ q rtol = 1.0e-5

  # A stagnation flow against a slip wall at rest, u = alpha (t, -s) in the
  # wall's tangential and inward coordinates: free of divergence, with the
  # uniform stress 2 mu alpha (tt - ss), which has no shear along the wall.
  alpha = 40.0
  stagnation(base, nrm, tng) =
    x -> (300.0, alpha * (sum((x .- base) .* tng) .* tng .- sum((x .- base) .* nrm) .* nrm),
          1.0e5)
  tau(nrm, tng) = 2 * mu * alpha .* (tng * tng' .- nrm * nrm')

  box = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  for side in keys(box.boundaryGroup)
    Oblique.setBC!(box, side, Oblique.SlipWall())
  end
  nrm, tng, base = [0.0, 1.0], [1.0, 0.0], [0.5, 0.0]
  integ = testRun(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), box)
  setFlowField!(integ, stagnation(base, nrm, tng))
  _, F_f = viscousRate(integ)
  wall = box.boundaryGroup[:bottom].bface
  @test all(f -> F_f[f, L.irho] == 0.0 && F_f[f, L.irhoEt] == 0.0, wall)
  @test maximum(f -> maximum(abs, F_f[f, L.irhou] .+ tau(nrm, tng) * Oblique.faceNormal(box, f)),
                wall) < 1.0e-10 * mu * alpha

  # Inclined and cut, in every cell that reads its wall from its own centroid.
  nrm  = [cosd(30.0), sind(30.0)]                    # out of the solid, into the flow
  tng  = [-nrm[2], nrm[1]]
  base = [0.39, 0.39]
  cut  = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
  Oblique.embedBoundary!(cut, Oblique.Halfspace(base, nrm); names = Dict(Int8(1) => :wall),
                     redistribute = false)
  for side in keys(cut.boundaryGroup)
    Oblique.setBC!(cut, side, Oblique.SlipWall())
  end
  integ = testRun(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), cut)
  setFlowField!(integ, stagnation(base, nrm, tng))
  _, F_f = viscousRate(integ)
  group = cut.boundaryGroup[:wall]
  wall  = [group.bface[ib] for ib = 1 : group.nf if group.bface[ib] <= Oblique.nComputedFaces(cut)]
  readsOwn = [f for f in wall if Oblique.isWallFace(cut, f) &&
              Oblique.gradientDistance(cut, f) == Oblique.faceDistance(cut, f)]
  @test length(readsOwn) > 0
  @test all(f -> F_f[f, L.irho] == 0.0 && F_f[f, L.irhoEt] == 0.0, wall)
  @test maximum(f -> maximum(abs, F_f[f, L.irhou] .+ tau(nrm, tng) * Oblique.faceNormal(cut, f)),
                readsOwn) < 1.0e-8 * mu * alpha
end

# ---------------------------------------------------------------------------
# Decomposed, a viscous run reproduces serial bit for bit on every owned cell;
# and a halo one layer shallower than the transport term asks for is refused,
# and with the refusal stepped around would not have reproduced it.
@asfunction @testset "A decomposed viscous run reproduces serial" begin
  N, x0, x1 = [12, 12], [0.0, 0.0], [1.0, 0.6]
  tEnd = 4.0e-4
  field(x) = (300.0 + 40.0 * sin(5.0 * x[1] + 2.0 * x[2]),
              [80.0 * sin(2.0 * x[2]), -50.0 * cos(3.0 * x[1])], 1.0e5)
  # Periodic along x: a field with whole waves along it.
  fieldX(x) = (300.0 + 40.0 * sin(2pi * x[1] + 2.0 * x[2]),
               [80.0 * sin(2.0 * x[2]), -50.0 * cos(4pi * x[1])], 1.0e5)
  walls!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Union{Oblique.Zerograd, Oblique.Periodic} ||
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [30.0, 0.0]) : Oblique.NoSlipWall())
  end
  start!(integ, periodic) = (setFlowField!(integ, periodic === nothing ? field : fieldX); integ)

  function serial(problem, scheme; periodic = nothing)
    g = Oblique.CartesianGrid(N, x0, x1; periodic = periodic)
    walls!(g)
    integ = start!(testRun(problem, scheme, g; wsCells = 150), periodic)
    Oblique.sync!(integ)
    t = Oblique.solve!(integ, tEnd)
    ref = Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c = 1 : g.nCells if Oblique.isOwned(g, c))
    return ref, t
  end

  function decomposed(problem, scheme, nR, procs; depth = Oblique.haloDepth(problem, scheme),
                      checkHalo = true, periodic = nothing)
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, haloDepth = depth,
                                     periodic = periodic)
    grids, world = Oblique.loopbackGrids(dec)
    foreach(walls!, grids)
    integs = [start!(testRun(problem, scheme, g; wsCells = 150, checkHalo = checkHalo), periodic)
              for g in grids]
    times = zeros(nR)
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      times[r] = Oblique.solve!(integs[r], tEnd)
    end
    return grids, integs, times
  end

  worstAgainst(ref, grids, integs) =
    maximum(maximum(abs, integs[r].U[c, :] .- ref[Oblique.globalCellId(g, c)])
            for (r, g) in enumerate(grids) for c = 1 : g.nCells if Oblique.isOwned(g, c))

  problem = viscousProblem(2)
  for scheme in (Oblique.MUSCLHancock(), Oblique.EulerExplicit())
    ref, tS = serial(problem, scheme)
    for (nR, procs) in ((2, (2, 1)), (3, (1, 3)), (4, (2, 2)))
      grids, integs, times = decomposed(problem, scheme, nR, procs)
      @test all(t -> t == tS, times)
      @test worstAgainst(ref, grids, integs) == 0.0
    end
  end

  # Across a periodic side serial reads a ghost, which stands in its image's
  # gradient, and a decomposed run the image itself, as a halo cell. The limiter
  # is a 1D one: a least-squares limiter's slopes beside a periodic side agree
  # with serial only to round-off, which this term does not change.
  periodic  = (true, false)
  problem1D = Oblique.Problem(problem.physics,
                          Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                           faceGradient = Oblique.Corrected()))
  ref, tS = serial(problem1D, Oblique.MUSCLHancock(); periodic = periodic)
  for (nR, procs) in ((2, (2, 1)), (2, (1, 2)), (4, (2, 2)))
    grids, integs, times = decomposed(problem1D, Oblique.MUSCLHancock(), nR, procs; periodic = periodic)
    @test all(t -> t == tS, times)
    @test worstAgainst(ref, grids, integs) == 0.0
  end

  # EulerExplicit reads one layer; its viscous term reads two.
  scheme = Oblique.EulerExplicit()
  @test Oblique.haloDepth(problem, scheme) == 2
  ref, _ = serial(problem, scheme)
  @test_throws ErrorException decomposed(problem, scheme, 4, (2, 2); depth = 1)
  grids, integs, _ = decomposed(problem, scheme, 4, (2, 2); depth = 1, checkHalo = false)
  @test worstAgainst(ref, grids, integs) > 0.0
end

# ---------------------------------------------------------------------------
# Sutherland's law is a parameter of the fluid, not a second model: the same
# NewtonianFluid with another law, a value a kernel holds, converted once.
@asfunction @testset "Sutherland" begin
  law = Oblique.Sutherland()
  @test Oblique.viscosity(law, 273.15) ≈ 1.716e-5 rtol = 1.0e-15
  @test Oblique.viscosity(law, 400.0) ≈ 1.716e-5 * (400.0 / 273.15)^1.5 * (273.15 + 110.4) /
                                    (400.0 + 110.4) rtol = 1.0e-14
  @test Oblique.viscosity(law, 400.0) > Oblique.viscosity(law, 300.0)    # a gas's rises with T
  fluid = Oblique.NewtonianFluid(law = law, Pr = 0.72)
  @test isbits(fluid)
  @test fluid isa Oblique.NewtonianFluid{Float64, Oblique.Sutherland{Float64}}
  @test Oblique.withFloatType(Float32, fluid).law isa Oblique.Sutherland{Float32}

  # A run reads the law at each face's temperature: the shear stress of the same
  # uniform shear is larger where the gas is hotter.
  grid = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  shearAt(T) = begin
    integ = testRun(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, x -> (T, [50.0 * x[2], 0.0], 1.0e5))
    _, F_f = viscousRate(integ)
    maximum(abs, F_f[:, Oblique.layout(integ.physics).irhou[1]])
  end
  @test shearAt(600.0) / shearAt(300.0) ≈ Oblique.viscosity(law, 600.0) / Oblique.viscosity(law, 300.0) rtol = 1.0e-12
end

# A power law of the temperature, Coleman, Kim and Moser's at n = 0.7: its
# value at the reference and at twice it, a value a kernel holds.
@asfunction @testset "a power-law viscosity" begin
  law = Oblique.PowerLawViscosity(mu = 2.0e-5, Tref = 300.0)
  @test Oblique.viscosity(law, 300.0) == 2.0e-5
  @test Oblique.viscosity(law, 600.0) ≈ 2.0e-5 * 2.0^0.7 rtol = 1.0e-15
  @test isbits(Oblique.NewtonianFluid(law = law, Pr = 0.7))
  @test Oblique.withFloatType(Float32, law) isa Oblique.PowerLawViscosity{Float32}
end

# A uniform force on a compressible flow, its source: on a periodic box the
# momentum gains rho f a unit time and the energy the force's work, rho f.u,
# to the round-off of the energy's total, the mass nothing; a force of the
# wrong dimension is refused; its loop admissible in Float32.
@asfunction @testset "a uniform force on a compressible flow" begin
  f = [3.0, -1.0]
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS, source = Oblique.UniformForce(f))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  integ = testRun(Oblique.Problem(physics, space), Oblique.EulerExplicit(), g)
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0 + 0.1 * sin(2pi * x[1]),
                                   [10.0 * cos(2pi * x[2]), 2.0], 300.0, Float64[])
  end
  Oblique.sync!(integ)
  L, own = Oblique.layout(physics), Oblique.ownedCells(g)
  total(k) = sum(integ.U[c, k] for c in own)
  m0, px, py, E0 = total(L.irho), total(L.irhou[1]), total(L.irhou[2]), total(L.irhoEt)
  work = sum(integ.U[c, L.irho] * (f[1] * integ.V[c, L.iu[1]] + f[2] * integ.V[c, L.iu[2]]) for c in own)
  Oblique.step!(integ)
  dt = integ.t
  @test total(L.irho) ≈ m0 rtol = 1.0e-14
  @test total(L.irhou[1]) - px ≈ m0 * f[1] * dt rtol = 1.0e-10
  @test total(L.irhou[2]) - py ≈ m0 * f[2] * dt rtol = 1.0e-10
  @test abs(total(L.irhoEt) - E0 - work * dt) <= 1.0e-14 * E0
  @test occursin("source UniformForce", Oblique.equationSignature(integ))
  wrong = Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS, source = Oblique.UniformForce([1.0, 0.0, 0.0])), space)
  @test occursin("3 component(s) for a 2D flow", refusalOf(() -> testRun(wrong, Oblique.EulerExplicit(), g)))
  checked = Oblique.CheckedExec()
  device = Oblique.init(Oblique.Problem(physics, space), Oblique.EulerExplicit(), g; exec = checked,
                    ws = Oblique.Workspace(300 * g.nCells; T = Float32), control = Oblique.StepControl(cfl = 0.4))
  copyto!(device.U, Float32.(integ.U))
  Oblique.sync!(device)
  Oblique.step!(device)
  rep = checked.report
  @test isempty(rep.widened)
  @test Oblique.admissible(rep)
end

# ---------------------------------------------------------------------------
# On a smooth field the viscous operator converges at second order on a doubly
# periodic box, the cells beside its periodic sides included: a periodic ghost
# holds its image's state and stands in its gradient, so a face there is a face
# like any other. The four cells whose stencil reaches a corner of the ghost ring,
# which no condition fills, have a one-sided gradient, which enters the faces they
# share, so they and their face neighbours are left out, twelve cells in all. The field is not
# divergence-free, so the transposed gradient and the bulk term both act:
# div tau = mu lap u + (mu/3) grad div u.
@asfunction @testset "The viscous operator converges" begin
  mu, A, k = 2.0e-2, 10.0, 2pi
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.7)
  exact(x) = (-(7/3) * mu * A * k^2 * sin(k * x[1]) * sin(k * x[2]),
              (1/3) * mu * A * k^2 * cos(k * x[1]) * cos(k * x[2]))
  function worst(n)
    grid  = Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
    integ = testRun(viscousProblem(2; fluid = fluid), Oblique.MUSCLHancock(), grid)
    setFlowField!(integ, x -> (300.0, [A * sin(k * x[1]) * sin(k * x[2]), 0.0], 1.0e5))
    Oblique.updateBoundary!(grid, integ.U, integ.V, 0.0, integ.physics, Oblique.SerialExec())
    F, _ = viscousRate(integ)
    L = Oblique.layout(integ.physics)
    oneSided(c) = any(cc -> !Oblique.hasRealState(grid, cc), Oblique.stencil(grid, c, Oblique.WideNeighbours()))
    image(c)    = Oblique.periodicImage(grid, c) == 0 ? c : Oblique.periodicImage(grid, c)
    nearCorner(c) = oneSided(c) ||
                    any(cc -> oneSided(image(cc)), Oblique.stencil(grid, c, Oblique.FaceNeighbours()))
    @test count(c -> Oblique.isOwned(grid, c) && nearCorner(c), 1 : grid.nCells) == 12
    return maximum(maximum(abs(F[c, L.irhou[d]] - exact(Oblique.cellCentroid(grid, c))[d]) for d = 1:2)
                   for c = 1 : grid.nCells if Oblique.isOwned(grid, c) && !nearCorner(c))
  end
  e32, e64 = worst(32), worst(64)
  @test e32 < 0.01 * (7/3) * mu * A * k^2
  @test e32 / e64 > 3.5                     # second order: four times smaller
end

# ---------------------------------------------------------------------------
# The transport term under a central face gradient on the box: a shear wave
# decaying across a periodic strip, the gas otherwise at rest, so the inviscid
# flux carries nothing and the viscous term everything. The amplitude converges
# at fourth order under 'CentralFace(4)' (3.94 and 4.03 from 8 to 64 cells) and
# at sixth under 'CentralFace(6)' (6.10 from 8 to 32, then the time integration's
# and the gas's own error), where 'Corrected()' is second (1.97, 1.99). The
# tangential part and the cells' means come from 'CentralDifference' of the
# same order, and every loop body is admissible.
function centralShearAmplitude(fg, N; exec = Oblique.SerialExec())
  gas = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
  physics = Oblique.NavierStokes(dim = 2, thermo = gas,
                             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(0.05),
                                                            Pr = 0.72))
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.CellStates(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), faceGradient = fg)
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.SSPRK3()
  dec = Oblique.CartesianDecomposition([8, N], [0.0, 0.0], [8 / N, 1.0]; nRanks = 1,
                                   haloDepth = Oblique.haloDepth(problem, scheme),
                                   periodic = (true, true))
  grid = Oblique.partitionedGrid(dec, 0)
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(200 * grid.nCells), exec = exec,
                   control = Oblique.StepControl(cfl = 0.1, endPolicy = Oblique.LandOnEnd()))
  L = Oblique.layout(physics)
  h = 1 / N
  sinMean(a) = (cos(2pi * (a - h / 2)) - cos(2pi * (a + h / 2))) / (2pi * h)
  for c = 1:grid.nCells
    y = Oblique.cellCentroid(grid, c)[2]
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [5.0 * sinMean(y), 0.0], 300.0,
                                   Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.02)
  own = Oblique.ownedCells(grid)
  return sum(integ.U[c, L.irhou[1]] * sinMean(Oblique.cellCentroid(grid, c)[2]) for c in own) /
         sum(sinMean(Oblique.cellCentroid(grid, c)[2])^2 for c in own)
end

@asfunction @testset "The transport term under a central face gradient" begin
  a = [centralShearAmplitude(Oblique.CentralFace(4), N) for N in (8, 16, 32)]
  @test log2(abs(a[1] - a[2]) / abs(a[2] - a[3])) >= 3.8
  b = [centralShearAmplitude(Oblique.CentralFace(6), N) for N in (8, 16, 32)]
  @test log2(abs(b[1] - b[2]) / abs(b[2] - b[3])) >= 5.6
  @test Oblique.transportGradient(Oblique.CentralFace(4)) == Oblique.CentralDifference(4)

  checked = Oblique.CheckedExec()
  centralShearAmplitude(Oblique.CentralFace(6), 16; exec = checked)
  model = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
  heat  = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(faceGradient = Oblique.CentralFace(4)))
  grid  = Oblique.CartesianGrid([10, 8], [0.0, 0.0], [1.0, 0.8])
  for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.FixedValue(1.0)); end
  integ = Oblique.init(heat, Oblique.EulerExplicit(), grid; ws = Oblique.Workspace(60 * grid.nCells),
                   exec = checked, control = Oblique.StepControl(fo = 0.5))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  Oblique.step!(integ)
  rep = checked.report
  @test isempty(rep.captures)
  @test isempty(rep.dispatch)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end
