# Boundary conditions, the characteristic open boundaries and Richtmyer.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# A top-level function, for the reason given at '@asfunction' in common.jl.
function _boundarySchemeTests()
@testset "characteristic boundaries and Richtmyer" begin

  # A uniform 1D box with the condition under test on :right, evaluated once.
  # The ghost is returned in GLOBAL coordinates; the local frame at :right
  # points inward, so an outflow there is u > 0.
  function ghostOf(bc; rho, u, P, Y = Float64[], N = 6)
    NS  = length(Y)
    Ysv = Oblique.SmallVec(i -> Y[i], Val(NS))
    th  = NS == 0 ? TEST_GAS : Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
    physics = Oblique.Euler(dim = 1, nScalars = NS, thermo = th)
    L    = Oblique.layout(physics)
    exec = Oblique.SerialExec()
    grid = Oblique.CartesianGrid([N], [0.0], [1.0])
    U    = zeros(grid.nCells, Oblique.nVars(physics))
    V    = zeros(grid.nCells, Oblique.nPrims(physics))

    # T from P by inverting the model's own p(rho, T, Y), so this works for
    # either gas.
    Reff = Oblique.pressure(th; rho = 1.0, T = 1.0, Y = Ysv)
    for c = 1:grid.nCells
      Oblique.setConservedFromPrimitive!(physics, U, c, rho, [u], P/(rho*Reff), Ysv)
    end
    Oblique.updatePrimitives!(physics, U, V, Oblique.notGhostMask(grid), exec)

    Oblique.setBC!(grid, :right, bc)
    group = grid.boundaryGroup[:right]
    Oblique.evaluateBoundary!(group.boundaryCondition, group, U, V, 0.0, physics, grid, exec)

    g = group.gcell[1]
    return (rho = U[g, L.irho], u = V[g, L.iu[1]], P = V[g, L.iP],
            Y = [V[g, L.iY[i]] for i = 1:NS],
            c = Oblique.soundSpeed(th; rho = rho, p = P, T = V[g, L.iT], Y = Ysv))
  end

  # --- the pressure boundary, one branch at a time -------------------------
  #
  # It is the general form of the two fixed-direction conditions: exactly as
  # many of (p, rho, u, Y) are imposed as there are characteristics entering,
  # and which that is depends on the solution rather than on the driver.
  @testset "Pressure imposes what the characteristics let it" begin
    rho, P = 1.0, 1.0e5
    c = sqrt(1.4 * P / rho)
    inRho, inP, inU = 2.0, 1.5e5, -0.3*c      # a state flowing IN at the right
    mk() = Oblique.Pressure(pressure = inP, density = inRho, velocity = [inU])

    # Supersonic outflow: every wave leaves, so the ghost is the interior.
    r = ghostOf(mk(); rho = rho, u = 2c, P = P)
    @test r.rho ≈ rho   rtol=1e-14
    @test r.P   ≈ P     rtol=1e-14
    @test r.u   ≈ 2c    rtol=1e-14

    # Subsonic outflow: the pressure is imposed, and the other two follow the
    # two characteristics that leave. RAISING the back pressure must SLOW the
    # outflow -- the sign of that response is the whole content of the branch.
    u0 = 0.2c
    r  = ghostOf(mk(); rho = rho, u = u0, P = P)
    @test r.P   ≈ inP  rtol=1e-14
    @test r.rho ≈ rho + (inP - P)/c^2            rtol=1e-12
    @test r.u   ≈ u0  - (inP - P)/(c*rho)        rtol=1e-12
    @test r.u < u0                               # decelerated, not accelerated

    # Subsonic inflow: rho and p imposed, the normal velocity keeping the one
    # leaving wave's Riemann invariant, 'u - 2c/(gamma - 1)' along the inward
    # normal, at the imposed state's sound speed.
    r = ghostOf(mk(); rho = rho, u = -0.3c, P = P)
    cIn = sqrt(1.4 * inP / inRho)
    @test r.rho ≈ inRho  rtol=1e-14
    @test r.P   ≈ inP    rtol=1e-14
    @test r.u   ≈ -0.3c - 2 * (cIn - c) / 0.4  rtol=1e-12
    @test r.u != -0.3c && r.u != inU             # neither copied nor imposed

    # Supersonic inflow: nothing leaves, so the whole state is imposed.
    r = ghostOf(mk(); rho = rho, u = -2c, P = P)
    @test r.rho ≈ inRho  rtol=1e-14
    @test r.P   ≈ inP    rtol=1e-14
    @test r.u   ≈ inU    rtol=1e-14
  end

  # Subsonic inflow from a reservoir: the ghost's static state is the
  # reservoir's at the ghost's speed, and that speed keeps the one leaving
  # wave's Riemann invariant, 'u - 2c/(gamma - 1)' along the inward normal. A
  # state on the reservoir's isentrope is its own answer, and a gas at rest
  # opened onto its reservoir's temperature, whatever its pressure, takes the
  # reservoir at rest: the shock tube that opens.
  @testset "TotalPressure's inflow keeps the leaving wave's invariant" begin
    T0, P0 = 300.0, 1.2e5
    g, R, Cp = TEST_GAS.gamma, TEST_GAS.R, TEST_GAS.Cp
    bc = Oblique.TotalPressure(totalPressure = P0, totalTemperature = T0, velocity = [0.0])
    for M in (0.05, 0.3, 0.8), off in (0.1, 0.85, 1.0, 1.15)
      T = T0 / (1 + (g - 1) / 2 * M^2)
      c = sqrt(g * R * T)
      P = P0 * (T / T0)^(g / (g - 1)) * off
      rho = P / (R * T)
      r = ghostOf(bc; rho = rho, u = -M * c, P = P)
      Tb = r.P / (r.rho * R)
      cb = sqrt(g * R * Tb)
      @test -r.u - 2cb / (g - 1) ≈ M * c - 2c / (g - 1)  rtol = 1.0e-13
      @test Tb + r.u^2 / (2Cp) ≈ T0                       rtol = 1.0e-13
      @test r.P ≈ P0 * (Tb / T0)^(g / (g - 1))            rtol = 1.0e-13
      off == 1.0 && @test r.u ≈ -M * c                    rtol = 1.0e-12
    end
    for low in (0.1, 1.0, 10.0)
      r = ghostOf(bc; rho = low * P0 / (R * T0), u = 0.0, P = low * P0)
      @test abs(r.u) <= 1.0e-12 * sqrt(g * R * T0)
      @test r.P ≈ P0 rtol = 1.0e-13
    end
  end

  # A malformed boundary is refused where the caller can still see it, and the
  # sizes are the physics' business rather than the constructor's.
  @testset "Pressure refuses what it cannot mean" begin
    @test_throws ErrorException Oblique.Pressure(pressure = -1.0, density = 1.0, velocity = [0.0])
    @test_throws ErrorException Oblique.Pressure(pressure = 1.0e5, density = 0.0, velocity = [0.0])
    @test_throws ErrorException ghostOf(Oblique.Pressure(pressure = 1.0e5, density = 1.0,
                                                     velocity = [0.0, 0.0]);
                                        rho = 1.0, u = 10.0, P = 1.0e5)
    @test_throws ErrorException ghostOf(Oblique.Pressure(pressure = 1.0e5, density = 1.0,
                                                     velocity = [0.0], Y = [0.5]);
                                        rho = 1.0, u = 10.0, P = 1.0e5)
  end

  # --- the outflow plane reads the characteristic that LEAVES --------------
  #
  # 'Outlet' and 'Pressure' are the same condition at a subsonic outflow, so
  # they have to agree there to the last bit; and the direction of the response
  # is checked separately, because agreeing on the wrong sign would too.
  @testset "Outlet and Pressure agree at a subsonic outflow" begin
    rho, P = 1.0, 1.0e5
    c  = sqrt(1.4 * P / rho)
    Pb = 1.2e5
    for u0 in (0.05c, 0.2c, 0.7c)
      a = ghostOf(Oblique.Outlet(pressure = Pb); rho = rho, u = u0, P = P)
      b = ghostOf(Oblique.Pressure(pressure = Pb, density = rho, velocity = [u0]);
                  rho = rho, u = u0, P = P)
      @test a.rho === b.rho
      @test a.u   === b.u
      @test a.P   === b.P
      @test a.u < u0                             # a raised back pressure slows it
    end
    # ...and lowering it speeds the outflow up.
    r = ghostOf(Oblique.Outlet(pressure = 0.8e5); rho = rho, u = 0.2c, P = P)
    @test r.u > 0.2c
  end

  # --- the scalars are a state, not a leftover ----------------------------
  #
  # The ghost row is filled by copying the interior, so 'rhoY' arrives holding
  # the INTERIOR density times its composition. Every branch then moves the
  # density. Unless the scalar rows are rewritten against the new density the
  # ghost's Y is rho_old/rho_new times the interior's -- a composition error
  # proportional to how hard the boundary is working, and exactly zero in the
  # one case a test with an unchanged pressure would look at.
  @testset "a boundary that moves the density rewrites the scalars" begin
    rho, P, Yin = 1.0, 1.0e5, 0.3
    c = sqrt(1.4 * P / rho)

    # Outlet: every wave carrying Y leaves, so Y is zero-gradient -- which is a
    # statement about Y and not about rho*Y.
    r = ghostOf(Oblique.Outlet(pressure = 1.5e5); rho = rho, u = 0.2c, P = P, Y = [Yin])
    @test r.rho > 1.05 * rho                     # the branch really did move it
    @test r.Y[1] ≈ Yin rtol=1e-14

    # TotalPressure imposes the reservoir's composition where the flow enters
    # and extrapolates it where it leaves.
    T0 = 400.0
    r = ghostOf(Oblique.TotalPressure(totalPressure = 3.0e5, totalTemperature = T0,
                                  velocity = [-0.3c], Y = [0.8]);
                rho = rho, u = -0.3c, P = P, Y = [Yin])
    @test r.Y[1] ≈ 0.8 rtol=1e-14                # inflow: the reservoir's
    r = ghostOf(Oblique.TotalPressure(totalPressure = 3.0e5, totalTemperature = T0,
                                  velocity = [-0.3c], Y = [0.8]);
                rho = rho, u = 0.2c, P = P, Y = [Yin])
    @test r.Y[1] ≈ Yin rtol=1e-14                # outflow: the interior's

    # Inlet has always written them; this is the control that says the checks
    # above are about the ghost's composition and not about the set-up.
    r = ghostOf(Oblique.Inlet(pressure = 1.5e5, density = 2.0, velocity = [-0.3c], Y = [0.9]);
                rho = rho, u = -0.3c, P = P, Y = [Yin])
    @test r.Y[1] ≈ 0.9 rtol=1e-14
  end

  @testset "the composition has to match the physics" begin
    @test_throws ErrorException ghostOf(Oblique.TotalPressure(totalPressure = 2.0e5,
                                                          totalTemperature = 400.0,
                                                          velocity = [0.0], Y = [0.5, 0.5]);
                                        rho = 1.0, u = 10.0, P = 1.0e5, Y = [0.3])
  end

  # --- Richtmyer ------------------------------------------------------------

  # A 1D driver run by hand, so that the time step is ours rather than the CFL
  # condition's. The scheme evaluates the source itself.
  function lw2run(bcs!, init!; problem, N, dt, nSteps)
    grid    = Oblique.CartesianGrid([N], [0.0], [1.0])
    scheme  = Oblique.Richtmyer()
    exec    = Oblique.SerialExec()
    physics = problem.physics
    ws      = Oblique.Workspace(80 * max(grid.nCells, grid.nFaces, 3), T = Float64)
    data    = Oblique.BasicDataStruct(Oblique.nVars(physics), Oblique.nPrims(physics), grid.nCells,
                                  Oblique.init(scheme, problem, grid, exec); ws)
    bcs!(grid)
    init!(grid, data, physics)
    t  = 0.0
    for s = 1:nSteps
      Oblique.updateState!(grid, data.U, data.V, t, physics, ws, exec)
      Oblique.advance!(scheme, data, grid, problem, exec, dt, t)
      t += dt
    end
    Oblique.updateState!(grid, data.U, data.V, t, physics, ws, exec)
    return grid, data
  end

  # A wall under this scheme is imposed as a FLUX, like everywhere else. It has
  # to be: 'SlipWall' fills its ghost with a zero-gradient copy and means that copy
  # to be overwritten, so a scheme that only ever reads ghost states sees an
  # open boundary there and the box empties itself.
  @testset "Richtmyer imposes a wall" begin
    problem = eulerProblem(1; reconstruction = Oblique.Minmod())
    L = Oblique.layout(problem.physics)
    init! = (grid, data, physics) -> for c = 1:grid.nCells
      x   = Oblique.cellCentroid(grid, c)[1]
      rho = x < 0.5 ? 1.0 : 0.125
      p   = x < 0.5 ? 1.0e5 : 1.0e4
      Oblique.setConservedFromPrimitive!(physics, data.U, c, rho, [0.0],
                                        p/(rho*physics.thermo.R), Oblique.SmallVec(0.0))
    end
    bcs! = grid -> (Oblique.setBC!(grid, :left, Oblique.SlipWall());
                    Oblique.setBC!(grid, :right, Oblique.SlipWall()))
    # Enough steps for the wave to reach a wall and reflect: with an open
    # boundary the mass leaves, with a wall it cannot.
    grid, data = lw2run(bcs!, init!; problem = problem, N = 50, dt = 2.0e-6, nSteps = 120)
    own = Oblique.ownedFlags(grid)
    m0  = 25*1.0 + 25*0.125
    @test abs(sum(data.U[own, L.irho]) - m0) / m0 < 1e-14
    @test all(isfinite, data.U)
    @test minimum(data.V[own, L.iP]) > 0
  end

  # The source is carried through both steps, which makes it second order like
  # the flux. With a uniform field and a zero-gradient box the flux divergence
  # is exactly zero, so the scheme reduces to an ODE integrator on the source
  # alone and the rate can be read off against the exact solution: it is the
  # explicit midpoint rule, and it used to be forward Euler.
  @testset "Richtmyer is second order in the source" begin
    th  = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 2.0e6)
    problem = Oblique.Problem(Oblique.Euler(dim = 1, nScalars = 1, thermo = th,
                                    source = Oblique.OneStepReaction(A = 5.0e3, Ta = 3.0e3)),
                          Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    L = Oblique.layout(problem.physics)
    T0, tEnd, N = 1500.0, 2.0e-4, 8
    init! = (grid, data, physics) -> for c = 1:grid.nCells
      Oblique.setConservedFromPrimitive!(physics, data.U, c, 1.0, [0.0], T0, Oblique.SmallVec(0.0))
    end
    bcs! = grid -> (Oblique.setBC!(grid, :left, Oblique.Zerograd());
                    Oblique.setBC!(grid, :right, Oblique.Zerograd()))

    # The same ODE to high accuracy, with RK4 on a far finer step.
    e0 = Oblique.internalEnergy(th; T = T0, Y = Oblique.SmallVec(0.0))
    f(Y) = 5.0e3 * exp(-3.0e3 /
             Oblique.temperatureFromE(th; e = e0, Y = Oblique.SmallVec(Y))) * (1 - Y)
    yex = 0.0
    h   = tEnd/200000
    for i = 1:200000
      k1 = f(yex); k2 = f(yex + h*k1/2); k3 = f(yex + h*k2/2); k4 = f(yex + h*k3)
      yex += h*(k1 + 2k2 + 2k3 + k4)/6
    end

    err = Float64[]
    for n in (40, 80, 160, 320)
      grid, data = lw2run(bcs!, init!; problem = problem, N = N, dt = tEnd/n, nSteps = n)
      # Every cell holds the same answer: the box is uniform and stays uniform,
      # ghosts included, which is what says the boundary is not leaking a
      # half-strength source into the two cells beside it.
      Y = [data.U[c, L.irhoY[1]] / data.U[c, L.irho] for c = 1:grid.nCells]
      @test maximum(Y) - minimum(Y) == 0.0
      push!(err, abs(Y[N÷2 + 1] - yex))
    end
    for i = 2:length(err)
      @test log2(err[i-1]/err[i]) > 1.9
    end
    @test err[1] < 1.0e-5          # forward Euler is 6.4e-4 on the same case
  end

  # --- what a driver writes ------------------------------------------------
  #
  # The physics knows the column counts; the grid knows the row count.
  @testset "a run builds its data from the problem and the grid" begin
    grid    = Oblique.CartesianGrid([8, 4], [0.0, 0.0], [1.0, 0.5])
    ws      = Oblique.Workspace(60 * max(grid.nCells, grid.nFaces), T = Float64)
    problem = eulerProblem(2; reconstruction = Oblique.Minmod())
    for scheme in (Oblique.EulerExplicit(), Oblique.MUSCLHancock(), Oblique.Richtmyer())
      integ = Oblique.init(problem, scheme, grid; ws = ws, control = Oblique.StepControl(cfl = 0.2))
      @test size(integ.U) == (grid.nCells, Oblique.nVars(problem.physics))
      @test size(integ.V) == (grid.nCells, Oblique.nPrims(problem.physics))
      # It is the arena, not a type: every solver routine allocates from it.
      @test integ.data.ws === ws
    end
  end


end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Boundary conditions" begin
  @testset "ghost fill matches the implicit row" begin
    # Every diffusion BC states one linear relation, U_ghost = a*U_int + b.
    # The explicit path fills the ghost from it, the implicit path puts it in the
    # matrix. Assemble the system, fill the ghosts explicitly, and check the
    # ghost rows of A*U = rhs are satisfied. If the two paths ever disagree this
    # residual is nonzero.
    grid = Oblique.CartesianGrid([6,5], [0.0,0.0], [1.0,1.0])
    model = Oblique.ConstantDiffusion(lambda=40.0, rhoCapacity=3.0e6)
    problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())

    Oblique.setBC!(grid, :left,   Oblique.FixedValue(120.0))
    Oblique.setBC!(grid, :right,  Oblique.HeatTranCoef(h=35.0, T_ambient=15.0))
    Oblique.setBC!(grid, :top,    Oblique.FixedFlux(qdot=2500.0))
    Oblique.setBC!(grid, :bottom, Oblique.Zerograd())

    U = zeros(grid.nCells, 1)
    U[Oblique.notGhostFlags(grid), 1] .= range(10.0, 90.0, length=count(Oblique.notGhostFlags(grid)))
    Oblique.updateBoundary!(grid, U, zeros(grid.nCells, 0), 0.0, problem.physics, Oblique.SerialExec())

    A, rhsBC = Oblique.assembleImplicitSystem(problem, grid, 1.0, 0.01)
    for g in values(grid.boundaryGroup), ib = 1:g.nf
      ig = g.gcell[ib]
      @test (A[ig, :] ⋅ U[:,1]) ≈ rhsBC[ig] atol=1e-9
    end
  end

  @testset "a relation may name cells the group does not list" begin
    # 'ghostCoefficients' states U_ghost = a*U_interior + b and THREE
    # forms are derived from it -- the explicit ghost fill, the sparse ghost row
    # and the matrix-free one -- which is what makes a body's wall carry any
    # condition with no new code. 'ghostRelation' is the same statement
    # over several cells, and the gate is that the same three forms still agree
    # where the relation is not two-point. Every shipped condition still writes
    # 'ghostCoefficients' and reaches the general form through one default
    # method, which is why widening the interface cost them nothing.
    grid    = Oblique.CartesianGrid([7,5], [0.0,0.0], [1.0,1.0])
    model   = Oblique.ConstantDiffusion(lambda = 40.0, rhoCapacity = 3.0e6)
    problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
    physics, exec = problem.physics, Oblique.SerialExec()

    Oblique.setBC!(grid, :left,   QuadraticTemperature(120.0))
    Oblique.setBC!(grid, :right,  Oblique.HeatTranCoef(h = 35.0, T_ambient = 15.0))
    Oblique.setBC!(grid, :top,    Oblique.FixedFlux(qdot = 2500.0))
    Oblique.setBC!(grid, :bottom, Oblique.Zerograd())

    ws = Oblique.Workspace(40 * grid.nCells)
    dt = 1.0e-2
    lg = grid.boundaryGroup[:left]

    # The three-cell relation reproduces a LINEAR field exactly, which is the
    # property it was derived from. Lay down a field linear in x whose value at
    # the wall is the wall's own, and every ghost lands back on the line.
    xs    = [Oblique.cellCentroid(grid, c)[1] for c = 1:grid.nCells]
    Tw    = 120.0
    slope = 37.0
    U     = zeros(grid.nCells, 1)
    for c = 1:grid.nCells; U[c,1] = Tw + slope * xs[c]; end
    Oblique.evaluateBoundary!(lg.boundaryCondition, lg, U, zeros(grid.nCells,0), 0.0, physics, grid,
                          exec)
    for ib = 1:lg.nf
      ig = lg.gcell[ib]
      @test U[ig,1] ≈ Tw + slope * xs[ig] atol = 1e-10
    end

    # The row really does name three cells, so this is not the two-point path
    # with extra steps.
    A, rhsBC = Oblique.assembleImplicitSystem(problem, grid, 1.0, dt)
    @test all(nnz(A[lg.gcell[ib], :]) == 3 for ib = 1:lg.nf)

    # 1. the explicit fill satisfies the assembled row, which is the gate the
    #    testset above states for the conditions that are two-point.
    U2 = zeros(grid.nCells, 1)
    for c = 1:grid.nCells; U2[c,1] = 300.0 + cos(2.0*c); end
    Oblique.updateBoundary!(grid, U2, zeros(grid.nCells, 0), 0.0, physics, exec)
    for g in values(grid.boundaryGroup), ib = 1:g.nf
      ig = g.gcell[ib]
      @test (A[ig, :] ⋅ U2[:,1]) ≈ rhsBC[ig] atol = 1e-9
    end

    # 2. the matrix-free rows are the assembled rows, constant term included.
    op   = Oblique.DiffusionOperator(problem, exec, grid, 1.0, dt)
    rows = Oblique.rowsOf(op)
    x    = vec(copy(U2[:,1]))
    y    = zeros(grid.nCells)
    Oblique.applyOperator!(y, x, op, ws)
    ref  = A * x
    @test maximum(abs, y[rows] .- ref[rows]) <= 1e-9 * maximum(abs, ref[rows])
    @test op.rhs[rows] == rhsBC[rows]

    # 3. and the hand-written Gauss-Seidel sweep solves those rows outright,
    #    which is why 'sweep!' being two-point by construction is a statement
    #    about the INTERIOR rows only: given the exact right-hand side it
    #    returns the exact ghost.
    z = copy(x)
    Oblique.sweep!(z, op, ref, 1.0, ws)
    for g in values(grid.boundaryGroup), ib = 1:g.nf
      ig = g.gcell[ib]
      @test z[ig] ≈ x[ig] atol = 1e-8 * max(1.0, abs(x[ig]))
    end
  end

  @testset "the two-point conditions reach the general form unchanged" begin
    # The bit gate for the general form. Every condition in the codebase states
    # U_ghost = a*U_interior + b, and the widened fill accumulates from the
    # constant term -- 'b + a*U' where it was 'a*U + b'. Addition commutes
    # exactly, so the ghost has to come out with the same BITS and not merely
    # the same value.
    grid    = Oblique.CartesianGrid([6,5], [0.0,0.0], [1.0,1.0])
    model   = Oblique.ConstantDiffusion(lambda = 40.0, rhoCapacity = 3.0e6)
    physics = Oblique.Diffusion(model)
    Oblique.setBC!(grid, :left,   Oblique.FixedValue(120.0))
    Oblique.setBC!(grid, :right,  Oblique.HeatTranCoef(h = 35.0, T_ambient = 15.0))
    Oblique.setBC!(grid, :top,    Oblique.FixedFlux(qdot = 2500.0))
    Oblique.setBC!(grid, :bottom, Oblique.Zerograd())

    U = zeros(grid.nCells, 1)
    for c = 1:grid.nCells; U[c,1] = 300.0 + 40.0 * sin(5.0*c); end
    Oblique.updateBoundary!(grid, U, zeros(grid.nCells, 0), 0.0, physics, Oblique.SerialExec())
    for g in values(grid.boundaryGroup), ib = 1:g.nf
      (a, b) = Oblique.ghostCoefficients(g.boundaryCondition, physics, g.dx[ib])
      @test U[g.gcell[ib], 1] === a * U[g.bcell[ib], 1] + b
      # and the same statement read back as a relation names one cell
      rel = Oblique.ghostRelation(g.boundaryCondition, physics, Oblique.gridView(grid),
                              g.bcell[ib], g.gcell[ib], g.dx[ib])
      @test length(rel) == 1
      @test rel.src[1] == g.bcell[ib] && rel.a[1] === a && rel.b === b
    end
  end

  @testset "periodic states its relation once" begin
    # 'Periodic' is the one shipped condition whose ghost reads a cell that
    # is not its own interior neighbour, so it is the one that states a
    # 'ghostRelation' rather than 'ghostCoefficients'. Two things follow. The
    # explicit fill is still an exact COPY although it now goes through
    # '0.0 + 1.0*U' rather than an assignment; and the implicit forms exist at
    # all, where an implicit solve on a periodic mesh once reached
    # 'ghostCoefficients' and raised.
    grid = Oblique.CartesianGrid([8,6], [0.0,0.0], [1.0,1.0]; periodic = (true, true))
    model   = Oblique.ConstantDiffusion(lambda = 40.0, rhoCapacity = 3.0e6)
    problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
    newRun(ls) = Oblique.init(problem, Oblique.ImplicitEuler(ls), grid;
                          ws = Oblique.Workspace(60 * grid.nCells), control = Oblique.StepControl(fo = 2.0))
    initial!(U) = (for c in axes(U,1); U[c,1] = 300.0 + 20.0 * sin(3.0*c); end)

    data = newRun(Oblique.DirectLU())
    ws   = data.data.ws
    initial!(data.U)
    Oblique.sync!(data)

    for g in values(grid.boundaryGroup), ib = 1:g.nf
      ig = g.gcell[ib]
      @test data.U[ig,1] === data.U[Oblique.periodicImage(grid, ig), 1]
    end

    dt = 5.0e-3
    A, rhsBC = Oblique.assembleImplicitSystem(problem, grid, 1.0, dt)
    for g in values(grid.boundaryGroup), ib = 1:g.nf
      ig = g.gcell[ib]
      @test A[ig, ig] == 1.0
      @test A[ig, Oblique.periodicImage(grid, ig)] == -1.0
      @test rhsBC[ig] == 0.0
    end

    op   = Oblique.DiffusionOperator(problem, Oblique.SerialExec(), grid, 1.0, dt)
    rows = Oblique.rowsOf(op)
    x    = vec(copy(data.U[:,1]))
    y    = zeros(grid.nCells)
    Oblique.applyOperator!(y, x, op, ws)
    ref  = A * x
    @test maximum(abs, y[rows] .- ref[rows]) <= 1e-9 * maximum(abs, ref[rows])

    # And it SOLVES. A periodic box has no boundary to lose heat through, so
    # the volume-weighted mean is invariant and the field relaxes towards it --
    # and the assembled route and the matrix-free one, which state the wrapping
    # ghost row in different places, reach the same answer.
    interior = [c for c = 1:grid.nCells if Oblique.isNotGhost(grid, c)]
    total(d) = sum(d.U[c,1] * Oblique.cellVolume(grid, c) for c in interior)
    spread(d) = maximum(d.U[interior,1]) - minimum(d.U[interior,1])
    before = (total(data), spread(data))
    Oblique.solve!(data, 2000.0)
    @test total(data) ≈ before[1] rtol = 1e-10
    @test spread(data) < 0.5 * before[2]

    dK = newRun(Oblique.BiCGStab(tol = 1e-12, maxIter = 400))
    initial!(dK.U)
    Oblique.sync!(dK)
    Oblique.solve!(dK, 2000.0)
    @test maximum(abs, dK.U[interior,1] .- data.U[interior,1]) < 1e-8
  end

  @testset "Zerograd copies every variable" begin
    grid = Oblique.CartesianGrid([5], [0.0], [1.0])
    physics = Oblique.Euler(dim = 1, thermo = TEST_GAS)
    U = rand(grid.nCells, Oblique.nVars(physics)) .+ 1.0
    V = zeros(grid.nCells, Oblique.nPrims(physics))
    Oblique.setBC!(grid, :left,  Oblique.Zerograd())
    Oblique.setBC!(grid, :right, Oblique.Zerograd())
    Oblique.updateBoundary!(grid, U, V, 0.0, physics, Oblique.SerialExec())
    for g in values(grid.boundaryGroup), ib = 1:g.nf
      @test U[g.gcell[ib], :] == U[g.bcell[ib], :]
    end
    @test Oblique.ghostCoefficients(grid.boundaryGroup[:left].boundaryCondition,
                                physics, grid.boundaryGroup[:left].dx[1]) == (1.0, 0.0)
  end

  @testset "Euler outflow carries the tangential velocity" begin
    # 'Outlet' had NO test until this one, which is how it kept a defect nobody
    # could see: it extrapolated the tangential momentum from the interior and
    # then built the ghost cell's total energy from the wall-NORMAL velocity
    # alone, so 'updatePrimitives!' recovered a pressure short by
    # '0.5*(gamma-1)*rho*|u_t|^2'. Every case in the repository until
    # 'wedge_cut_2D.jl' had near-normal flow at its outlets; on a boundary the
    # flow runs PARALLEL to, the deficit is the WHOLE kinetic energy and the
    # pressure goes negative on the first step.
    #
    # The gate is the sharpest one available and it is exact: an outflow imposes
    # nothing on a stream that is already uniform and already at the imposed
    # pressure, so the ghost cell must reproduce the interior state EXACTLY, at
    # any angle to the boundary. Measured against the old code this reads 0.16
    # to 0.32 -- not a tolerance being tightened, a state being wrong.
    function outflowGhostError(angleDeg)
      grid = Oblique.CartesianGrid([16,16], [0.0,0.0], [1.0,1.0])
      U0, P0, rho0 = 400.0, 1.0e5, 1.0
      ux, uy = U0*cosd(angleDeg), U0*sind(angleDeg)

      Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = P0, density = rho0, velocity = [ux, uy]))
      # All three of the others are outlets, so whatever the angle, one of them
      # has the flow running along it and another has it running out at a slant.
      for s in (:right, :top, :bottom)
        Oblique.setBC!(grid, s, Oblique.Outlet(pressure = P0))
      end

      integ = testRun(eulerProblem(2), Oblique.MUSCLHancock(), grid; wsCells = 80, cfl = 0.3)
      L, Cv, R = Oblique.layout(integ.physics), TEST_GAS.Cv, TEST_GAS.R
      for c = 1:grid.nCells
        integ.U[c, L.irho]     = rho0
        integ.U[c, L.irhou[1]] = rho0*ux
        integ.U[c, L.irhou[2]] = rho0*uy
        integ.U[c, L.irhoEt]   = rho0*(Cv*P0/(rho0*R) + 0.5*U0^2)
      end
      Oblique.sync!(integ)

      worst = 0.0
      for s in (:right, :top, :bottom)
        grp = grid.boundaryGroup[s]
        for ib = 1:grp.nf
          g = grp.gcell[ib]
          worst = max(worst,
                      abs(integ.U[g, L.irho]     - rho0),
                      abs(integ.V[g, L.iP]       - P0)  / P0,
                      abs(integ.U[g, L.irhou[1]] - rho0*ux) / (rho0*U0),
                      abs(integ.U[g, L.irhou[2]] - rho0*uy) / (rho0*U0))
        end
      end
      return worst
    end

    for ang in (0.0, 15.0, 45.0, 75.0, 90.0, 200.0)
      @test outflowGhostError(ang) === 0.0
    end

    # ... and the state it produces is a legal one: this is the failure as it
    # actually presented, a DomainError out of 'soundSpeed' on the first step
    # because the recovered pressure was negative. Ten steps of a real solve
    # with an outlet the flow never crosses.
    let
      grid = Oblique.CartesianGrid([16,16], [0.0,0.0], [1.0,1.0])
      U0, P0, rho0 = 900.0, 1.0e5, 1.0          # M = 2.4, parallel to the top
      Oblique.setBC!(grid, :left,   Oblique.Inlet(pressure = P0, density = rho0, velocity = [U0, 0.0]))
      Oblique.setBC!(grid, :right,  Oblique.Outlet(pressure = P0))
      Oblique.setBC!(grid, :top,    Oblique.Outlet(pressure = P0))
      Oblique.setBC!(grid, :bottom, Oblique.Outlet(pressure = P0))
      integ = testRun(eulerProblem(2), Oblique.MUSCLHancock(), grid; wsCells = 80, cfl = 0.3)
      L, Cv, R = Oblique.layout(integ.physics), TEST_GAS.Cv, TEST_GAS.R
      for c = 1:grid.nCells
        integ.U[c, L.irho]     = rho0
        integ.U[c, L.irhou[1]] = rho0*U0
        integ.U[c, L.irhou[2]] = 0.0
        integ.U[c, L.irhoEt]   = rho0*(Cv*P0/(rho0*R) + 0.5*U0^2)
      end
      Oblique.sync!(integ)
      # ~7 steps: h = 1/16 and u + a is about 1270 m/s, so CFL 0.3 is 1.5e-5 s.
      Oblique.solve!(integ, 1.0e-4)
      @test all(isfinite, integ.U)
      @test Oblique.reduceMin(grid, integ.V, L.iP) > 0
      # a uniform stream through outlets it never has to turn in stays uniform
      @test all(abs(integ.U[c, L.irho] - rho0) < 1.0e-9
                for c = 1:grid.nCells if Oblique.isOwned(grid, c))
    end
  end

  @testset "Inlet and TotalPressure carry the tangential velocity" begin
    # NOT the same defect the outflow one was. Both of these used
    # to write the tangential rows of the ghost to zero explicitly, so their
    # energy -- built from the normal velocity alone -- was CONSISTENT with the
    # state they stored and no negative pressure resulted. What they did instead
    # was DISCARD the tangential part of the velocity they were given:
    # 'Inlet(...; velocity = v)' rotated 'v' into the face frame and kept only
    # 'v.n', so an oblique inlet was silently turned into a normal one.
    #
    # The gate is the same one 'Outlet' has to satisfy and it is exact for
    # 'Inlet': a boundary asked for precisely the uniform stream that is already
    # there must reproduce it in its ghost, at any angle. Measured against the
    # old code this reads sin(angle) exactly -- 0.259, 0.500, 0.707, 0.866 at
    # 15, 30, 45 and 60 degrees, the whole tangential momentum, dropped.
    function inletGhostError(angleDeg; total = false)
      grid = Oblique.CartesianGrid([16,16], [0.0,0.0], [1.0,1.0])
      U0, P0, rho0 = 400.0, 1.0e5, 1.0
      ux, uy = U0*cosd(angleDeg), U0*sind(angleDeg)
      Cv, Cp, R, g = TEST_GAS.Cv, TEST_GAS.Cp, TEST_GAS.R, TEST_GAS.gamma

      if total
        # the reservoir whose isentropic expansion to speed U0 gives (P0,T0) --
        # which is a statement about the SPEED, so it is also the check that the
        # total-to-static conversion stopped using the normal component alone
        T0s = P0/(rho0*R)
        Tt  = T0s + U0^2/(2*Cp)
        Oblique.setBC!(grid, :left, Oblique.TotalPressure(totalPressure = P0*(Tt/T0s)^(g/(g-1)),
                                                  totalTemperature = Tt, velocity = [ux, uy]))
      else
        Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = P0, density = rho0, velocity = [ux, uy]))
      end
      for s in (:right, :top, :bottom)
        Oblique.setBC!(grid, s, Oblique.Outlet(pressure = P0))
      end

      integ = testRun(eulerProblem(2), Oblique.MUSCLHancock(), grid; wsCells = 80, cfl = 0.3)
      L = Oblique.layout(integ.physics)
      for c = 1:grid.nCells
        integ.U[c, L.irho]     = rho0
        integ.U[c, L.irhou[1]] = rho0*ux
        integ.U[c, L.irhou[2]] = rho0*uy
        integ.U[c, L.irhoEt]   = rho0*(Cv*P0/(rho0*R) + 0.5*U0^2)
      end
      Oblique.sync!(integ)

      grp, worst = grid.boundaryGroup[:left], 0.0
      for ib = 1:grp.nf
        g = grp.gcell[ib]
        worst = max(worst,
                    abs(integ.U[g, L.irho]     - rho0),
                    abs(integ.V[g, L.iP]       - P0)  / P0,
                    abs(integ.U[g, L.irhou[1]] - rho0*ux) / (rho0*U0),
                    abs(integ.U[g, L.irhou[2]] - rho0*uy) / (rho0*U0))
      end
      return worst
    end

    for ang in (0.0, 15.0, 30.0, 45.0, 60.0, -20.0)
      # 'Inlet' writes the state it is given, so this is exact.
      @test inletGhostError(ang) === 0.0
      # 'TotalPressure' cannot be: it reaches the same state through an
      # isentropic total-to-static conversion, a power and a division.
      @test inletGhostError(ang; total = true) < 1.0e-15
    end

    # The fourth branch, and the one whose comment was furthest from what the
    # code did: a SUPERSONIC OUTFLOW through a total-pressure boundary "imposes
    # nothing at all", so the ghost must be the interior cell. It used to be the
    # interior cell with its tangential momentum deleted and its energy rebuilt
    # without it.
    let
      grid = Oblique.CartesianGrid([8,8], [0.0,0.0], [1.0,1.0])
      ux, uy, P0, rho0 = 900.0, 300.0, 1.0e5, 1.0     # normal Mach 2.41, leaving
      Cv, Cp, R, g = TEST_GAS.Cv, TEST_GAS.Cp, TEST_GAS.R, TEST_GAS.gamma
      T0s = P0/(rho0*R); Tt = T0s + (ux^2+uy^2)/(2*Cp)
      Oblique.setBC!(grid, :right, Oblique.TotalPressure(totalPressure = P0*(Tt/T0s)^(g/(g-1)),
                                                 totalTemperature = Tt, velocity = [ux, uy]))
      for s in (:left, :top, :bottom); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      integ = testRun(eulerProblem(2; reconstruction = Oblique.Minmod(),
                                   gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())),
                      Oblique.EulerExplicit(), grid; wsCells = 80, cfl = 0.3)
      L = Oblique.layout(integ.physics)
      for c = 1:grid.nCells
        integ.U[c, L.irho]     = rho0
        integ.U[c, L.irhou[1]] = rho0*ux
        integ.U[c, L.irhou[2]] = rho0*uy
        integ.U[c, L.irhoEt]   = rho0*(Cv*P0/(rho0*R) + 0.5*(ux^2+uy^2))
      end
      Oblique.sync!(integ)
      grp = grid.boundaryGroup[:right]
      for ib = 1:grp.nf
        gc, bc = grp.gcell[ib], grp.bcell[ib]
        # density and momentum are a signed-permutation round trip: exact
        @test integ.U[gc, L.irho]     === integ.U[bc, L.irho]
        @test integ.U[gc, L.irhou[1]] === integ.U[bc, L.irhou[1]]
        @test integ.U[gc, L.irhou[2]] === integ.U[bc, L.irhou[2]]
        # the energy goes out through P and back, so state it as round-off
        @test abs(integ.U[gc, L.irhoEt] - integ.U[bc, L.irhoEt]) <
              1.0e-15 * abs(integ.U[bc, L.irhoEt])
      end
    end

    # And the direct reading of the same thing, on the case the old test pinned:
    # an inlet on a face normal to x, asked for 300 along x and 200 along y.
    let
      grid = Oblique.CartesianGrid([8,8], [0.0,0.0], [1.0,1.0])
      for s in (:right, :top, :bottom); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
      Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.0,
                                        velocity = [300.0, 200.0]))
      integ = testRun(eulerProblem(2; reconstruction = Oblique.Minmod(),
                                   gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())),
                      Oblique.EulerExplicit(), grid; wsCells = 80, cfl = 0.3)
      L, Cv, R = Oblique.layout(integ.physics), TEST_GAS.Cv, TEST_GAS.R
      for c = 1:grid.nCells
        integ.U[c, L.irho]     = 1.0
        integ.U[c, L.irhou[1]] = 300.0
        integ.U[c, L.irhou[2]] = 200.0
        integ.U[c, L.irhoEt]   = Cv*1.0e5/R + 0.5*(300.0^2 + 200.0^2)
      end
      Oblique.sync!(integ)
      grp = grid.boundaryGroup[:left]
      for ib = 1:grp.nf
        g = grp.gcell[ib]
        @test integ.U[g, L.irhou[1]] ≈ 300.0            # the normal part
        @test integ.U[g, L.irhou[2]] === 200.0          # ... and the tangential
        @test integ.V[g, L.iP] ≈ 1.0e5                  # the energy holds both
      end
    end
  end

  @testset "unimplemented BC gives a clear error" begin
    grid = Oblique.CartesianGrid([4], [0.0], [1.0])
    @test_throws ErrorException Oblique.ghostCoefficients(MadeUpBC(), nothing, 1.0)
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Conditions are values attached by setBC!" begin
  # A condition is a plain value and 'setBC!(grid, :name, bc)' attaches it.
  g  = Oblique.CartesianGrid([6, 5], [0.0, 0.0], [1.0, 1.0])
  r0 = Oblique.boundaryRevision(g)
  bc = Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [10.0, 0.0])
  @test Oblique.setBC!(g, :left, bc) === bc
  @test g.boundaryGroup[:left].boundaryCondition === bc
  @test Oblique.boundaryRevision(g) == r0 + 1           # the implicit cache sees it
  @test_throws ErrorException Oblique.setBC!(g, :nowhere, Oblique.SlipWall())

  # A condition refuses a state it cannot impose.
  @test_throws ErrorException Oblique.Pressure(pressure = -1.0, density = 1.2, velocity = [0.0, 0.0])

  # FixedValue is the mirrored ghost, U_ghost = 2*value - U_interior.
  @test Oblique.ghostCoefficients(Oblique.FixedValue(300.0), nothing, 0.1) === (-1.0, 600.0)
end

# ---------------------------------------------------------------------------
# A condition that answers at its face ('FaceBoundary'): a cell beside it
# reconstructs from its own side and the condition answers to the state
# extrapolated to the face. Its order is measured on a nozzle, in ducts.jl.
function _faceBoundaryTests()
@testset "A condition answers at its face" begin
  space(boundary) = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                     boundary = boundary)
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  grids  = (("box, Minmod", () -> Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]), Oblique.Minmod()),
            ("box, Barth-Jespersen", () -> Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]),
             Oblique.BarthJespersen()),
            ("skewed unstructured", () -> skewedSquare(24), Oblique.BarthJespersen()),
            ("refined octree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5,
                                                    refine = (x, l) -> x[1] > 0.6), Oblique.Venkatakrishnan(0.3)))

  @testset "the default is FaceBoundary, and a restart names it" begin
    # CellBoundary is unnamed, so a file written before there was a choice
    # continues under it.
    @test Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())).boundary isa Oblique.FaceBoundary
    cell = Oblique.equationSignature(Oblique.Problem(euler2, space(Oblique.CellBoundary())), Oblique.MUSCLHancock(),
                                 Float64, 2)
    face = Oblique.equationSignature(Oblique.Problem(euler2, space(Oblique.FaceBoundary())), Oblique.MUSCLHancock(),
                                 Float64, 2)
    @test !occursin("boundary", cell)
    @test occursin("; boundary FaceBoundary;", face)
    @test replace(face, "; boundary FaceBoundary" => "") == cell
  end

  @testset "a uniform stream through open boundaries stays uniform" begin
    # The face's extrapolated state is the cell's, and the reservoir's ghost
    # there is the stream: under either reconstruction it stays to round-off.
    # The unstructured square is unskewed, its inflow faces normal to the stream,
    # whose tangential velocity the reservoir imposes as zero.
    u, p, T = 120.0, 1.0e5, 300.0
    Ma2 = u^2 / (TEST_GAS.gamma * TEST_GAS.R * T)
    p0, T0 = p * (1 + 0.2 * Ma2)^3.5, T + u^2 / (2 * TEST_GAS.Cp)
    streamGrids = ((grids[1:2]...), ("unstructured", () -> skewedSquare(24; skew = 0.0),
                                     Oblique.BarthJespersen()), grids[4])
    for (name, gridOf, reconstruction) in streamGrids, boundary in (Oblique.CellBoundary(), Oblique.FaceBoundary())
      g = gridOf()
      Oblique.setBC!(g, :left, Oblique.TotalPressure(totalPressure = p0, totalTemperature = T0,
                                             velocity = [0.0, 0.0]))
      Oblique.setBC!(g, :right, Oblique.Outlet(pressure = p))
      Oblique.setBC!(g, :bottom, Oblique.SlipWall())
      Oblique.setBC!(g, :top, Oblique.SlipWall())
      integ = testRun(Oblique.Problem(euler2, Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = reconstruction,
                                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                           boundary = boundary)),
                      Oblique.MUSCLHancock(), g)
      for c = 1:g.nCells
        Oblique.setConservedFromPrimitive!(euler2, integ.U, c, p / (TEST_GAS.R * T), [u, 0.0], T, Float64[])
      end
      Oblique.sync!(integ)
      U0 = copy(integ.U)
      for _ = 1:20
        Oblique.step!(integ, Inf)
      end
      own = Oblique.ownedCells(g)
      @test maximum(abs(integ.U[c, k] - U0[c, k]) / maximum(abs.(U0[:, k]))
                    for c in own, k = 1:4 if maximum(abs.(U0[:, k])) > 0) <= 1.0e-12
    end
  end

  @testset "a shock leaves through open boundaries" begin
    # The cells beside the outlets reconstruct from their own side as the shock
    # crosses them, entering and leaving, and the state stays physical, its
    # least pressure within a tenth of the first-order boundary's.
    for (name, gridOf, reconstruction) in grids, inlet in (false, true)
      @testset "$name, $(inlet ? "an inlet" : "outlets")" begin
        face = openBlast(gridOf(), Oblique.FaceBoundary(); reconstruction = reconstruction, inlet = inlet)
        cell = openBlast(gridOf(), Oblique.CellBoundary(); reconstruction = reconstruction, inlet = inlet)
        L, own = Oblique.layout(face.physics), Oblique.ownedCells(face.grid)
        @test all(isfinite, face.U)
        @test minimum(face.U[own, L.irho]) > 0
        pFace, pCell = minimum(face.V[own, L.iP]), minimum(cell.V[own, L.iP])
        @test pFace > 0 && abs(pFace - pCell) <= 0.1 * pCell
        @test face.U != cell.U
      end
    end
  end

  @testset "decomposed bit for bit" begin
    for (name, serialGrid, pieces) in
        (("box, 3 ranks", () -> Oblique.CartesianGrid([18, 14], [0.0, 0.0], [1.0, 1.0]),
          () -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([18, 14], [0.0, 0.0], [1.0, 1.0];
                                                             nRanks = 3, haloDepth = 2))),
         ("skewed unstructured, 3 ranks", () -> skewedSquare(16),
          () -> (g = skewedSquare(16); Oblique.loopbackUnstructGrids(g, Oblique.bisectionPartition(g, 3);
                                                                 haloDepth = 2))))
      @testset "$name" begin
        serial = openBlast(serialGrid(), Oblique.FaceBoundary(); inlet = true, tEnd = 5.0e-4)
        ref = Dict(Oblique.domainCellId(serial.grid, c) => serial.U[c, :] for c in Oblique.ownedCells(serial.grid))
        grids, world = pieces()
        integs = Vector{Any}(undef, length(grids))
        Oblique.lockstep(world) do r
          integs[r] = openBlast(grids[r], Oblique.FaceBoundary(); inlet = true, tEnd = 5.0e-4)
        end
        @test all(i -> i.t == serial.t, integs)
        @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
                  for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
      end
    end
  end

  @testset "its loop bodies could run on a device, in Float32" begin
    for (name, gridOf) in (("box, Minmod", () -> Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])),
                           ("skewed unstructured", () -> skewedSquare(10)))
      checked = Oblique.CheckedExec()
      reconstruction = name == "box, Minmod" ? Oblique.Minmod() : Oblique.BarthJespersen()
      integ = openBlast(gridOf(), Oblique.FaceBoundary(); reconstruction = reconstruction, inlet = true, tEnd = 2.0e-4,
                        exec = checked, T = Float32)
      rep = checked.report
      @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
      @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
      @test isempty(rep.widened)
      @test isempty(Oblique.allocatingKernels(rep))
      @test Oblique.admissible(rep)
    end
  end

  @testset "a linear field passes every boundary cell unlimited" begin
    # Each cell beside an opening is limited at its vertices away from the
    # opening's faces, so a linear field keeps its gradient there, on every
    # mesh; a cut cell keeps no slope. Limited at its neighbours' centres
    # instead, a flow uniform along a wall made its limiter a ratio of
    # round-offs, and a uniform tree drifted from the box beside a slip wall.
    a = [0.7, -1.3, 0.4]
    meshes = (Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75]),
              Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75]; periodic = (true, false)),
              Oblique.CartesianGrid([4, 5, 3], [0.0, 0.0, 0.0], [1.0, 1.0, 0.6]),
              skewedSquare(10),
              Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                             refine = (x, l) -> norm(x .- 0.2) < 0.3),
              Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2, maxLevel = 3,
                             refine = (x, l) -> x[1] < 0.3))
    cutTree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(cutTree, Oblique.Sphere([0.5, 0.5], 0.2); names = :body)
    for g in (meshes..., cutTree)
      D = length(Oblique.cellCentroid(g, 1))
      U = [1.0 + dot(a[1:D], Oblique.cellCentroid(g, c)) for c = 1:g.nCells, _ = 1:1]
      openings = zeros(g.nCells)
      kept, cut = 0.0, 0.0
      for c = 1:g.nCells
        Oblique.isOwned(g, c) && Oblique.cellHasBoundary(g, c) || continue
        slope = zeros(g.nCells, 1, D)
        slope[c, 1, :] .= a[1:D]
        Oblique.boundaryCellSlope!(Oblique.FaceBoundary(), Oblique.BarthJespersen(), slope, g, U, openings, c, 1,
                               Val(D))
        if g === cutTree && Oblique.isCutCell(g, c)
          cut = max(cut, maximum(abs, slope[c, 1, :]))
        else
          kept = max(kept, maximum(abs.(slope[c, 1, :] .- a[1:D])))
        end
      end
      @test kept == 0.0
      @test cut == 0.0
    end
    for s in keys(cutTree.boundaryGroup)
      Oblique.setBC!(cutTree, s, Oblique.SlipWall())
    end
    @test (testRun(Oblique.Problem(euler2, space(Oblique.FaceBoundary())), Oblique.MUSCLHancock(), cutTree); true)
  end

  @testset "toward a wall or a zero gradient the ghost bounds the slope" begin
    # A ghost bounds the cell beside it as a mirror would, its state in the
    # envelope and the vertices toward it sampled, so every face value of a
    # cell beside a wall or a zero gradient lies within the range of the cell,
    # its neighbours and those ghosts. Toward an opening that answers at its
    # faces nothing does, and a field rising toward the sides is extrapolated
    # beyond that range. Unbounded toward a wall, a stagnation cell on Woodward
    # and Colella's step was emptied and its pressure went negative; toward a
    # zero gradient, the side of a Mach 6 stream drew a jet in.
    bowl(x) = 1.0 + (x[1] - 0.45)^2 + 0.5 * (x[2] - 0.55)^2
    function beyond(g, condition)
      for s in keys(g.boundaryGroup)
        Oblique.setBC!(g, s, condition)
      end
      problem = eulerProblem(2)
      nv = Oblique.nVars(problem.physics)
      U = [bowl(Oblique.cellCentroid(g, c)) for c = 1:g.nCells, _ = 1:nv]
      for gr in values(g.boundaryGroup), ib = 1:gr.nf
        U[gr.gcell[ib], :] = U[gr.bcell[ib], :]
      end
      slope = zeros(g.nCells, nv, 2)
      Oblique.buildSlopes!(Oblique.BarthJespersen(), slope, g, U, copy(U), problem,
                       Oblique.Workspace(60 * max(g.nCells, g.nFaces)), Oblique.SerialExec())
      worst = -Inf
      for c in Oblique.ownedCells(g)
        Oblique.cellHasBoundary(g, c) || continue
        nbrs = [Oblique.cellFaceGeom(g, c, i)[1] for i = 1:Oblique.nCellFaces(g, c)]
        near = filter(n -> Oblique.hasRealState(g, n), collect(Oblique.stencil(g, c, Oblique.WideNeighbours())))
        lo, hi = extrema(U[vcat(c, near, nbrs), 1])
        for i = 1:Oblique.nCellFaces(g, c)
          f, _ = Oblique.cellFace(g, c, i)
          uf = U[c, 1] + dot(slope[c, 1, :], Oblique.faceCentroid(g, f) - Oblique.cellCentroid(g, c))
          worst = max(worst, uf - hi, lo - uf)
        end
      end
      return worst
    end
    for mesh in (() -> Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]), () -> skewedSquare(12),
                 () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                      refine = (x, l) -> x[1] < 0.4))
      @test beyond(mesh(), Oblique.SlipWall()) <= 1.0e-14
      @test beyond(mesh(), Oblique.Zerograd()) <= 1.0e-14
      @test beyond(mesh(), Oblique.Outlet(pressure = 1.0e5)) > 1.0e-3
    end
  end

  @testset "along an opening the slope is bounded as at any face" begin
    # A cell beside one opening is limited at its vertices toward the opening
    # with their offsets' component along its normal taken off: at those points
    # its values lie within the range of the cell and its neighbours. On the box
    # and the tree so do its values at the centres of the faces with a cell
    # across that do not lie toward the opening, as an interior cell's do;
    # toward the opening only its neighbours along it bound it. With those
    # vertices left out, the slope along the opening was held by the far
    # vertices alone, and under a flat plate's open top the row of cells grew a
    # sawtooth until its pressure went negative; on these meshes those values
    # went 0.027 to 0.058 beyond.
    ripple(x) = 1.0 + 0.2 * sin(7pi * x[1]) * sin(5pi * x[2]) + x[2]^2
    function beyondAlong(g)
      for s in keys(g.boundaryGroup)
        Oblique.setBC!(g, s, Oblique.Outlet(pressure = 1.0e5))
      end
      problem = eulerProblem(2)
      nv = Oblique.nVars(problem.physics)
      U = [ripple(Oblique.cellCentroid(g, c)) for c = 1:g.nCells, _ = 1:nv]
      slope = zeros(g.nCells, nv, 2)
      Oblique.buildSlopes!(Oblique.BarthJespersen(), slope, g, U, copy(U), problem,
                       Oblique.Workspace(60 * max(g.nCells, g.nFaces)), Oblique.SerialExec())
      atVertices, atFaces = -Inf, -Inf
      for c in Oblique.ownedCells(g)
        nbrs = [Oblique.cellFaceGeom(g, c, i)[1] for i = 1:Oblique.nCellFaces(g, c)]
        count(n -> !Oblique.hasRealState(g, n), nbrs) == 1 || continue
        i0 = findfirst(n -> !Oblique.hasRealState(g, n), nbrs)
        n0 = Oblique.faceNormal(g, Oblique.cellFace(g, c, i0)[1])
        x0 = Oblique.cellCentroid(g, c)
        near = filter(n -> Oblique.hasRealState(g, n), collect(Oblique.stencil(g, c, Oblique.WideNeighbours())))
        lo, hi = extrema(U[vcat(c, near), 1])
        value(dx) = U[c, 1] + dot(slope[c, 1, :], dx)
        for k = 1:Oblique.nCellVerts(g, c)
          v = Oblique.cellVertex(g, c, k) - x0
          dot(v, Oblique.cellCentroid(g, nbrs[i0]) - x0) > 0 && (v = v - dot(v, n0) * n0)
          atVertices = max(atVertices, value(v) - hi, lo - value(v))
        end
        for (i, n) in enumerate(nbrs)
          Oblique.hasRealState(g, n) || continue
          xf = Oblique.faceCentroid(g, Oblique.cellFace(g, c, i)[1]) - x0
          dot(xf, Oblique.cellCentroid(g, nbrs[i0]) - x0) > 1.0e-12 && continue
          atFaces = max(atFaces, value(xf) - hi, lo - value(xf))
        end
      end
      return atVertices, atFaces
    end
    box  = beyondAlong(Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]))
    tree = beyondAlong(Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                      refine = (x, l) -> x[1] < 0.4))
    skew = beyondAlong(skewedSquare(12))
    @test max(box..., tree..., skew[1]) <= 1.0e-14
  end

  @testset "toward an opening a cell goes no further than its neighbours along it" begin
    # A cell beside one opening limits its slope along the opening and along the
    # opening's normal apart, and the normal part only where the cell stands out
    # from all its neighbours along the opening, its rise toward the opening
    # shortened by that margin. So a field uniform along an opening keeps its
    # normal slope whatever round-off lies along it: limited as a whole at its
    # samples along the opening, a cell at the edge of its range lost its slope
    # on the sign of a round-off, which broke a bow shock's mirror symmetry from
    # its inflow. And a row standing out along the opening, a sawtooth, reaches
    # it with no rise.
    function slopes(field)
      g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
      for s in keys(g.boundaryGroup)
        Oblique.setBC!(g, s, Oblique.Outlet(pressure = 1.0e5))
      end
      problem = eulerProblem(2)
      nv = Oblique.nVars(problem.physics)
      U = [field(Oblique.cellCentroid(g, c)) for c = 1:g.nCells, _ = 1:nv]
      slope = zeros(g.nCells, nv, 2)
      Oblique.buildSlopes!(Oblique.BarthJespersen(), slope, g, U, copy(U), problem,
                       Oblique.Workspace(60 * max(g.nCells, g.nFaces)), Oblique.SerialExec())
      rows = [c for c in Oblique.ownedCells(g)
              if 0.1 < Oblique.cellCentroid(g, c)[1] < 0.9 && !(0.1 < Oblique.cellCentroid(g, c)[2] < 0.9)]
      return slope, rows, filter(c -> Oblique.cellCentroid(g, c)[2] > 0.9, rows)
    end
    slope, rows, _ = slopes(x -> 1.0 + 0.3 * x[2] + 1.0e-15 * sin(997 * x[1]))
    @test maximum(abs(slope[c, 1, 2] - 0.3) for c in rows) <= 1.0e-9
    slope, _, top = slopes(x -> 1.0 + 0.3 * x[2] + (x[2] > 0.9 ? 0.1 * sin(12pi * x[1]) : 0.0))
    @test all(slope[c, 1, 2] == 0.0 for c in top)
  end

  @testset "a zero gradient takes the normal off the slope beside it" begin
    # A zero gradient's ghost holds the cell's state, so the cell beside it keeps
    # no slope along that face's normal, which would put at the face a jump the
    # condition does not state: with one, the wake behind a cylinder started
    # impulsively in a Mach 6 stream drew a jet in along its axis through the
    # zero gradient downstream. Along the face the slope stays, and beside a
    # wall the normal one does.
    ramp(x) = 1.0 + 0.3 * x[1] + (length(x) > 1 ? 0.7 * x[2] : 0.0)
    function slopesBeside(g, condition, reconstruction)
      for s in keys(g.boundaryGroup)
        Oblique.setBC!(g, s, condition)
      end
      problem = eulerProblem(g.dim; reconstruction = reconstruction)
      nv = Oblique.nVars(problem.physics)
      U = [ramp(Oblique.cellCentroid(g, c)) for c = 1:g.nCells, _ = 1:nv]
      for gr in values(g.boundaryGroup), ib = 1:gr.nf
        U[gr.gcell[ib], :] = U[gr.bcell[ib], :]
      end
      slope = zeros(g.nCells, nv, g.dim)
      Oblique.buildSlopes!(reconstruction, slope, g, U, copy(U), problem,
                       Oblique.Workspace(60 * max(g.nCells, g.nFaces)), Oblique.SerialExec())
      normal, along = 0.0, 0.0
      for c in Oblique.ownedCells(g)
        Oblique.cellHasBoundary(g, c) || continue
        G = slope[c, 1, :]
        for i = 1:Oblique.nCellFaces(g, c)
          n = Oblique.cellFaceGeom(g, c, i)[1]
          Oblique.hasRealState(g, n) && continue
          f, _ = Oblique.cellFace(g, c, i)
          normal = max(normal, abs(dot(G, Oblique.faceNormal(g, f))))
        end
        along = max(along, abs(G[end]))
      end
      return normal, along
    end
    for (mesh, reconstruction) in ((() -> Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]), Oblique.BarthJespersen()),
                            (() -> skewedSquare(12), Oblique.Venkatakrishnan(0.3)),
                            (() -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                                  refine = (x, l) -> x[1] < 0.4), Oblique.BarthJespersen()),
                            (() -> Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]), Oblique.VanLeer()),
                            (() -> Oblique.UnstructGrid(range(0.0, 1.0, length = 13);
                                                    area = x -> 1 + x^2), Oblique.VanLeer()))
      normal, _ = slopesBeside(mesh(), Oblique.Zerograd(), reconstruction)
      @test normal <= 1.0e-14
      wallNormal, _ = slopesBeside(mesh(), Oblique.SlipWall(), reconstruction)
      @test wallNormal > 0.1
    end
    # A cell beside the box's left side keeps the field's slope along y.
    _, along = slopesBeside(Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]), Oblique.Zerograd(),
                            Oblique.BarthJespersen())
    @test along ≈ 0.7
  end

  @testset "refused with a ghost-cell wall" begin
    hole =Oblique.CSGComplement(Oblique.Sphere([0.5, 0.5], 0.35))     # a disc of fluid in a solid box
    box, _ = Oblique.CartesianGridBlocked([16, 16], [0.0, 0.0], [1.0, 1.0], hole; names = :wall)
    Oblique.GhostCellWall(box.boundaryGroup[:wall], box, hole)
    why = try (testRun(Oblique.Problem(euler2, space(Oblique.FaceBoundary())), Oblique.MUSCLHancock(), box); "")
          catch e; sprint(showerror, e) end
    @test occursin("GhostCellWall", why)
  end
end
end

@asfunction _boundarySchemeTests()
@asfunction _faceBoundaryTests()

# An inflow states the whole flux of the composition and passive scalars it
# carries in (Danckwerts' condition): a stream of the fresh gas enters a tube
# whose first cells hold a blob of a diffusing composition, and the composition
# in the tube changes through the inlet's faces only by what the stream states,
# none, so it is kept to round-off under every inflow on both compressible
# spaces, where the stated values let it diffuse out through the inlet. The
# energy takes each species' enthalpy of what its flux gained. A gas with no
# scalars runs as it did, bit for bit, and the faces' loop is admissible.
const INFLOW_GAS = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
const INFLOW_P0  = 101325.0
const INFLOW_T0  = 300.0
const INFLOW_RHO = INFLOW_P0 / (Oblique.gasConstant(INFLOW_GAS; Y = [0.0]) * INFLOW_T0)

inflowPhysics() = Oblique.NavierStokes(dim = 1, thermo = INFLOW_GAS, nScalars = 1, passiveScalars = 1,
                                   transport = Oblique.CompositeTransport(
                                     Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-5), Pr = 0.72),
                                     Oblique.FickianDiffusion(diffusivity = 1.0e-3)))

function inflowConditions(scalars)
  len = 0.03
  return (Oblique.Inlet(pressure = INFLOW_P0, density = INFLOW_RHO, velocity = [1.0], Y = [0.0], Z = [0.0],
                    scalars = scalars),
          Oblique.Pressure(pressure = INFLOW_P0, density = INFLOW_RHO, velocity = [1.0], Y = [0.0], Z = [0.0],
                       scalars = scalars),
          Oblique.TotalPressure(totalPressure = INFLOW_P0 + INFLOW_RHO / 2,
                            totalTemperature = INFLOW_T0 + 1 / (2 * INFLOW_GAS.Cp_u), velocity = [1.0],
                            Y = [0.0], Z = [0.0], scalars = scalars),
          Oblique.NonReflectingInlet(velocity = [1.0], temperature = INFLOW_T0, length = len, sigma = 40.0,
                                 Y = [0.0], Z = [0.0], scalars = scalars))
end

function inflowBlob(inlet, space; steps = 150, exec = Oblique.SerialExec(), T = Float64)
  len  = 0.03
  grid = Oblique.CartesianGrid([60], [0.0], [len])
  Oblique.setBC!(grid, :left, inlet)
  Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = INFLOW_P0, length = len))
  physics = inflowPhysics()
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; exec = exec,
                   ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces); T = T),
                   control = Oblique.StepControl(cfl = 0.5))
  for c in Oblique.ownedCells(grid)
    x = Oblique.cellCentroid(grid, c)[1]
    w = 0.4 * exp(-(x / 2.0e-3)^2)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, INFLOW_RHO, [1.0], INFLOW_T0, [w]; Z = [w / 2])
  end
  Oblique.sync!(integ)
  L = Oblique.layout(physics)
  total(k) = sum(Float64(integ.U[c, k]) for c in Oblique.ownedCells(grid))
  before = (total(L.irhoY[1]), total(L.irhoZ[1]))
  for _ = 1:steps
    Oblique.step!(integ, Inf)
  end
  return (total(L.irhoY[1]) / before[1] - 1, total(L.irhoZ[1]) / before[2] - 1), integ
end

@asfunction @testset "an inflow states the whole flux of the scalars it carries in" begin
  @test Oblique.Inlet(pressure = 1.0, density = 1.0, velocity = [1.0]).scalars === Oblique.StatedFlux()
  @test Oblique.NonReflectingInlet(velocity = [1.0], temperature = 300.0, length = 1.0).scalars === Oblique.StatedFlux()
  spaces = (Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected(),
                             reconstructVars = Oblique.PrimitiveVars()),
            Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  for space in spaces
    for (flux, values) in zip(inflowConditions(Oblique.StatedFlux()), inflowConditions(Oblique.StatedValues()))
      kept, _ = inflowBlob(flux, space)
      lost, _ = inflowBlob(values, space)
      @test maximum(abs, kept) < 1.0e-12
      @test all(<(-1.0e-4), lost)
    end
  end

  # A gas with no scalars has nothing to state.
  gas  = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
  rho0 = INFLOW_P0 / (gas.R * INFLOW_T0)
  function plainRun(scalars)
    grid = Oblique.CartesianGrid([40], [0.0], [0.03])
    Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = INFLOW_P0, density = rho0, velocity = [1.0], scalars = scalars))
    Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = INFLOW_P0, length = 0.03))
    physics = Oblique.NavierStokes(dim = 1, thermo = gas,
                               transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-5), Pr = 0.72))
    integ = Oblique.init(Oblique.Problem(physics, spaces[1]), Oblique.SSPRK3(), grid;
                     ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces)),
                     control = Oblique.StepControl(cfl = 0.5))
    for c in Oblique.ownedCells(grid)
      x = Oblique.cellCentroid(grid, c)[1]
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho0, [1.0], INFLOW_T0 * (1 + 0.1 * exp(-(x / 3.0e-3)^2)),
                                     Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:40
      Oblique.step!(integ, Inf)
    end
    return integ.U[Oblique.ownedCells(grid), :]
  end
  @test plainRun(Oblique.StatedFlux()) == plainRun(Oblique.StatedValues())

  # The faces' loop could run on a device: admissible, allocating nothing and
  # widening nothing in Float32.
  checked = Oblique.CheckedExec()
  kept, integ = inflowBlob(inflowConditions(Oblique.StatedFlux())[1], spaces[1]; steps = 5, exec = checked,
                           T = Float32)
  @test eltype(integ.U) === Float32
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end
