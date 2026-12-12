# Regression tests for the defects a code review found.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# A top-level function, for the reason given at '@asfunction' in common.jl.
function _reviewFixTests()
@testset "review fixes" begin

  # --- the arena survives being refused ------------------------------------
  @testset "a refused allocation leaves the arena put" begin
    ws = Oblique.Workspace(10)
    @test_throws ErrorException Oblique.alloc!(ws, 11)
    @test ws.cursor == 0                        # not 11: it must not have moved
    a = Oblique.alloc!(ws, 10)                      # ...and the arena still works
    @test length(a) == 10
    @test ws.cursor == 10
    @test_throws ErrorException Oblique.alloc!(ws, -1)
  end

  # --- a time step has to be able to advance time --------------------------
  @testset "a non-advancing time step is refused" begin
    @test Oblique.checkTimeStep(1.0e-6, "x") == 1.0e-6
    for bad in (NaN, Inf, 0.0, -1.0e-6)
      @test_throws ErrorException Oblique.checkTimeStep(bad, "x")
    end
    # and the number it is derived from, at construction, where the caller can
    # still see which one it was
    @test Oblique.StepControl(cfl = 0.3).fraction == 0.3
    @test Oblique.StepControl(cfl = 0.3) === Oblique.StepControl(0.3, Oblique.MayOvershoot(), Inf)
    for bad in (0.0, -0.1, NaN, Inf)
      @test_throws ErrorException Oblique.StepControl(cfl = bad)
    end
    @test Oblique.StepControl(fo = 5.0).fraction == 5.0
    @test_throws ErrorException Oblique.StepControl(fo = -1.0)
  end

  # --- a NaN is a failure, not a converged solve ---------------------------
  #
  # 'NaN < 0' and 'NaN > target' are both FALSE, so a NaN used to walk through
  # the two tests that exist to stop bad states: the time step reported success
  # and returned NaN, and BiCGStab returned after zero iterations with the NaNs
  # still in the answer.
  @testset "a NaN is reported rather than passed on" begin
    problem = eulerProblem(2; reconstruction = Oblique.Minmod(), gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    L  = Oblique.layout(problem.physics)
    g  = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    ws = Oblique.Workspace(80 * max(g.nCells, g.nFaces), T = Float64)
    # every run below is a new one on the same workspace
    function newRun()
      integ = Oblique.init(problem, Oblique.MUSCLHancock(), g; ws = ws,
                       control = Oblique.StepControl(cfl = 0.3))
      for c = 1:g.nCells
        integ.U[c, L.irho] = 1.0
        integ.U[c, L.irhoEt] = 1.0e5 / 0.4
        for k in L.irhou; integ.U[c, k] = 0.0; end
      end
      return integ
    end
    Oblique.solve!(newRun(), 1.0e-6)                                 # the good case

    # an OWNED interior cell: a ghost would simply be overwritten by
    # updateBoundary! at the top of the next step, and is not a cell the time
    # step looks at in the first place
    bad = Oblique.cellOfGlobalIJK(g, (4, 4))
    @test Oblique.isOwned(g, bad)
    integ = newRun()
    integ.U[bad, L.irhoEt] = NaN
    @test_throws ErrorException Oblique.solve!(integ, 1.0e-4)

    # ...and the failure is LEFT in the arena rather than unwound. That is the
    # deliberate half: 'release!' only ever moves the cursor, so a failed
    # step's work arrays are still in 'ws.data' either way, but the marks
    # outstanding are what 'workspaceStat' reads to say how far it got. The
    # time step that finds the NaN allocates nothing, so a mark is all it left.
    @test ws.depth  > 0
    peakAfterFailure = ws.peak

    # What makes that safe is the NEXT solve clearing it -- 'releaseAll!' at the
    # top of solve! -- and not a 'finally' inside the step. Same workspace, no
    # intervention.
    integ = newRun()
    Oblique.solve!(integ, 1.0e-6)
    @test all(isfinite, integ.U)
    @test ws.cursor == 0
    @test ws.depth  == 0
    @test ws.peak  >= peakAfterFailure       # the high-water mark is not a casualty

    # the same for the linear solver
    gd = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
    for k in keys(gd.boundaryGroup); Oblique.setBC!(gd, k, Oblique.FixedValue(0.0)); end
    pd = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                     Oblique.DiffusionFV())
    wd = Oblique.Workspace(80 * gd.nCells, T = Float64)
    newDiffusion() = Oblique.init(pd, Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.BlockLU())),
                              gd; ws = wd, control = Oblique.StepControl(fo = 5.0))
    badd = Oblique.cellOfGlobalIJK(gd, (4, 4))
    @test Oblique.isOwned(gd, badd)
    id = newDiffusion()
    fill!(id.U, 1.0)
    id.U[badd, 1] = NaN
    @test_throws ErrorException Oblique.solve!(id, 0.01)
    @test wd.cursor > 0                      # left for inspection, as above
    id = newDiffusion()
    fill!(id.U, 1.0)
    Oblique.solve!(id, 0.01)                     # ...and cleared by the next solve
    @test all(isfinite, id.U)
    @test wd.cursor == 0
  end

  # --- the implicit cache can see a changed boundary condition -------------
  #
  # Its four old tests were identity of the problem and of the grid, the grid's
  # mesh and dt -- and re-attaching a condition changes none of them,
  # while changing every boundary coefficient the operator baked in. The run
  # then simply did not move.
  @testset "a changed boundary condition rebuilds the operator" begin
    for solver in (Oblique.DirectLU(),
                   Oblique.BiCGStab(preconditioner = Oblique.BlockLU()),
                   Oblique.Jacobi(nSweeps = 200))
      g  = Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0])
      for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.FixedValue(0.0)); end
      problem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                            Oblique.DiffusionFV())
      integ = Oblique.init(problem, Oblique.ImplicitEuler(solver), g;
                       ws = Oblique.Workspace(80 * g.nCells, T = Float64),
                       control = Oblique.StepControl(fo = 5.0))
      fill!(integ.U, 0.0)
      r0 = Oblique.boundaryRevision(g)
      Oblique.solve!(integ, 0.01)
      @test maximum(integ.U) == 0.0                # cold walls, cold interior

      Oblique.setBC!(g, :left, Oblique.FixedValue(100.0))
      @test Oblique.boundaryRevision(g) > r0           # the change is visible at all
      Oblique.solve!(integ, integ.t + 0.01)            # the same run, carried on
      @test maximum(integ.U) > 1.0                 # ...and the solution moved
    end
  end

  # --- one observation, one state ------------------------------------------
  #
  # 'advance!' updates U and leaves V describing the start of the step, so a
  # hook reading V got the previous step's primitives beside the new conserved
  # state and the new time. Every example outputs from V.
  @testset "callbacks and the return see U and V at the same time" begin
    problem = eulerProblem(2; reconstruction = Oblique.VanAlbada(), gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    physics = problem.physics
    L  = Oblique.layout(physics)
    g  = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end

    own   = [c for c = 1:g.nCells if Oblique.isOwned(g, c)]
    worst = Ref(0.0)
    seen  = Ref(0)
    cb = Oblique.Callback(Oblique.EveryTime(4.0e-5), function (i, n)
      Vf = similar(i.V)
      Oblique.updatePrimitives!(i.physics, i.U, Vf, Oblique.notGhostMask(i.grid), Oblique.SerialExec())
      worst[] = max(worst[], maximum(abs, i.V[own, L.iP] .- Vf[own, L.iP]))
      seen[] += 1
    end)
    integ = Oblique.init(problem, Oblique.MUSCLHancock(), g;
                     ws = Oblique.Workspace(90 * max(g.nCells, g.nFaces), T = Float64),
                     control = Oblique.StepControl(cfl = 0.3), callbacks = (cb,))
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      r = sqrt((x[1]-0.5)^2 + (x[2]-0.5)^2)
      rho, P = r < 0.2 ? (5.0, 1.0e6) : (1.0, 1.0e5)
      integ.U[c, L.irho] = rho
      integ.U[c, L.irhoEt] = P / 0.4
      for k in L.irhou; integ.U[c, k] = 0.0; end
    end
    Oblique.sync!(integ)

    Oblique.solve!(integ, 2.0e-4)
    @test seen[] > 1                              # the hook really did fire
    @test worst[] == 0.0                          # exactly, not approximately

    Vend = similar(integ.V)
    Oblique.updatePrimitives!(physics, integ.U, Vend, Oblique.notGhostMask(g), Oblique.SerialExec())
    @test maximum(abs, integ.V[own, L.iP] .- Vend[own, L.iP]) == 0.0
  end

  # --- the predictor-corrector schemes carry the source through both halves -
  #
  # A spatially UNIFORM reaction, so the flux is identically zero and what is
  # measured is the source integration alone: Y' = A(1-Y) from Y=0, whose exact
  # answer is 1 - exp(-A t). dt is CFL-limited, so halving the CFL halves the
  # step and the error ratio is the order. MUSCLHancock used to give 0.96 -- the same
  # as EulerExplicit, because the source was integrated by forward Euler either
  # way.
  @testset "a source is integrated at the scheme's own order" begin
    function sourceErr(scheme, CFL)
      A  = 2000.0
      physics = Oblique.Euler(dim = 1, nScalars = 1,
                          thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 0.0),
                          source = Oblique.OneStepReaction(A = A, Ta = 0.0))
      problem = Oblique.Problem(physics,
                            Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
      L  = Oblique.layout(physics)
      g  = Oblique.CartesianGrid([8], [0.0], [1.0])
      for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
      integ = Oblique.init(problem, scheme, g;
                       ws = Oblique.Workspace(140 * max(g.nCells, g.nFaces), T = Float64),
                       control = Oblique.StepControl(cfl = CFL, endPolicy = Oblique.LandOnEnd()))
      for c = 1:g.nCells
        integ.U[c, L.irho]   = 1.0
        integ.U[c, L.irhoEt] = 1.0e5 / 0.4
        for k in L.irhou;  integ.U[c, k] = 0.0; end
        for k in L.irhoY;  integ.U[c, k] = 0.0; end
      end
      Oblique.sync!(integ)
      T = 0.003
      Oblique.solve!(integ, T)
      c1 = first(c for c = 1:g.nCells if Oblique.isOwned(g, c))
      return abs(integ.U[c1, L.irhoY[1]] / integ.U[c1, L.irho] - (1 - exp(-A * T)))
    end

    for scheme in (Oblique.MUSCLHancock(), Oblique.MUSCLMidpoint())
      e1, e2 = sourceErr(scheme, 0.4), sourceErr(scheme, 0.2)
      @test log2(e1 / e2) > 1.8                   # second order, not first
    end
    # the control: a first-order scheme is still first order, so the test above
    # is about the SOURCE and not about the measurement
    e1, e2 = sourceErr(Oblique.EulerExplicit(), 0.4), sourceErr(Oblique.EulerExplicit(), 0.2)
    @test 0.8 < log2(e1 / e2) < 1.3
  end
end
end

@asfunction _reviewFixTests()
