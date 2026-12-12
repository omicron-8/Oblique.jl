# The diffusion operator.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
@asfunction @testset "Diffusion" begin
  model = Oblique.ConstantDiffusion(lambda=50.0, rhoCapacity=4.0e6)
  @test Oblique.thermalDiffusivity(model) ≈ 50.0/4.0e6

  grid = Oblique.CartesianGrid([12,10], [0.0,0.0], [0.6, 0.5])

  # The operator is now built from per-face weights, alpha*area/distance. On a
  # uniform Cartesian cell, dividing by the cell volume must recover exactly the
  # alpha/dx_d^2 the old coefficient table held.
  alpha = Oblique.thermalDiffusivity(model)
  vol   = Oblique.cellVolume(grid, 1)
  fx    = 1                  # faces are blocked by normal direction
  fy    = grid.nFaces
  @test Oblique.faceDirection(grid, fx) == 1
  @test Oblique.faceDirection(grid, fy) == 2
  @test Oblique.faceDistance(grid, fx) ≈ grid.C_dx[1]
  @test Oblique.faceDistance(grid, fy) ≈ grid.C_dx[2]
  @test Oblique.faceConductance(model, grid, fx) / vol ≈ alpha / grid.C_dx[1]^2
  @test Oblique.faceConductance(model, grid, fy) / vol ≈ alpha / grid.C_dx[2]^2

  # and the FTCS bound must still be the textbook one on a uniform grid
  @test Oblique.diffusionTimeScale(model, grid) ≈
        0.5 / (alpha * sum(1.0/grid.C_dx[d]^2 for d = 1:2))

  @testset "Laplacian against a naive 5-point stencil" begin
    U = rand(grid.nCells)
    L = zeros(grid.nCells)
    Oblique.diffusionTerm!(model, grid, L, U)
    alpha = Oblique.thermalDiffusivity(model)
    dx, dy = grid.C_dx
    for j = 3:grid.S_N[2]-2, i = 3:grid.S_N[1]-2
      c = Oblique.indexOfIJK(grid.S_N, [i,j])
      e = Oblique.indexOfIJK(grid.S_N, [i+1,j]); w = Oblique.indexOfIJK(grid.S_N, [i-1,j])
      n = Oblique.indexOfIJK(grid.S_N, [i,j+1]); s = Oblique.indexOfIJK(grid.S_N, [i,j-1])
      ref = alpha*((U[e]-2U[c]+U[w])/dx^2 + (U[n]-2U[c]+U[s])/dy^2)
      @test L[c] ≈ ref
    end
    @test allocOf(() -> Oblique.diffusionTerm!(model, grid, L, U)) == 0
  end

  @testset "implicit matrix agrees with the explicit operator" begin
    # The two reach the same operator by different routes now: the explicit
    # gather goes through cellFaceGeom (neighbour + area + distance, no face
    # index), the assembly loops faces through faceConductance. They are meant
    # to be the same operator, so that is asserted rather than assumed.
    g = Oblique.CartesianGrid([9,7], [0.0,0.0], [1.3,0.8])
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
    problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
    dt = 1.0e-3
    A, _ = Oblique.assembleImplicitSystem(problem, g, 1.0, dt)

    U = rand(g.nCells)
    L = zeros(g.nCells)
    Oblique.diffusionTerm!(model, g, L, U)

    # A = I - dt*Op, so (U - A*U)/dt must be Op*U on every owned row
    lhs = (U .- A*U) ./ dt
    own = Oblique.ownedCells(g)
    @test maximum(abs, lhs[own] .- L[own]) <= 1e-8 * maximum(abs, L[own])
  end

  @testset "the operator runs on an unstructured grid" begin
    # This is what the face form unlocks. The operator used to be written in
    # terms of grid.S_stride and grid.C_dx, so it existed only for
    # CartesianGrid and diffusion could not be posed on an UnstructGrid at all.
    ug = smallUnstruct(8, 6)
    for k in keys(ug.boundaryGroup); Oblique.setBC!(ug, k, Oblique.Zerograd()); end

    # A linear field has zero Laplacian, and a second-order operator must
    # reproduce that exactly, away from the boundary.
    U = zeros(ug.nCells)
    for c = 1:ug.nCells
      p = Oblique.cellCentroid(ug, c)
      U[c] = 3.0*p[1] - 2.0*p[2] + 5.0
    end
    L = zeros(ug.nCells)
    Oblique.diffusionTerm!(model, ug, L, U)

    interior = [c for c in Oblique.ownedCells(ug) if !Oblique.cellHasBoundary(ug, c)]
    @test !isempty(interior)
    @test maximum(abs, L[interior]) < 1e-8

    @test Oblique.diffusionTimeScale(model, ug) > 0
    @test isfinite(Oblique.diffusionTimeScale(model, ug))
    @test allocOf(() -> Oblique.diffusionTerm!(model, ug, L, U)) == 0
  end

  # An insulated box conserves heat and stays within its initial bounds, for
  # both explicit schemes that are generic over problems and both implicit
  # schemes. The trapezoidal rule keeps the bounds only to twice the explicit
  # step, which is why it runs at a smaller Fourier number.
  for (nm, scheme, Fo) in (("EulerExplicit", Oblique.EulerExplicit(), 0.4),
                           ("MUSCLMidpoint", Oblique.MUSCLMidpoint(), 0.4),
                           ("SSPRK2",        Oblique.SSPRK2(),        0.4),
                           ("SSPRK3",        Oblique.SSPRK3(),        0.4),
                           ("LSRK3",         Oblique.LSRK3(),         0.4),
                           ("LSRK4",         Oblique.LSRK4(),         0.4),
                           ("ImplicitEuler", Oblique.ImplicitEuler(),  8.0),
                           ("CrankNicolson", Oblique.CrankNicolson(),  1.0))
    @testset "$nm conserves heat in an insulated box" begin
      g = Oblique.CartesianGrid([12,10], [0.0,0.0], [0.6,0.5])
      for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
      integ = Oblique.init(Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV()), scheme, g;
                       ws = Oblique.Workspace(20*g.nCells), control = Oblique.StepControl(fo = Fo))
      U = integ.U

      U .= 20.0
      for c in Oblique.notGhostCells(g)
        p = Oblique.cellCentroid(g, c)
        U[c,1] = 20.0 + 60.0*exp(-((p[1]-0.3)^2 + (p[2]-0.25)^2)/0.01)
      end
      Oblique.sync!(integ)

      lo, hi = extrema(U[Oblique.ownedFlags(g), 1])
      h0 = sum(U[c,1]*Oblique.cellVolume(g,c) for c in Oblique.ownedCells(g))
      Oblique.solve!(integ, 2000.0)
      h1 = sum(U[c,1]*Oblique.cellVolume(g,c) for c in Oblique.ownedCells(g))

      @test all(isfinite, U)
      @test abs((h1-h0)/h0) < 1e-10                 # insulated: heat is conserved
      lo1, hi1 = extrema(U[Oblique.ownedFlags(g), 1])
      @test lo1 >= lo - 1e-8 && hi1 <= hi + 1e-8    # diffusion cannot overshoot
      @test integ.data.ws.cursor == 0
    end
  end

  # The order in time alone: a Fourier mode on a doubly periodic box, the mesh
  # fixed, against the same run at a fortieth of the step. Forward Euler is first
  # order, the midpoint rule and the two-stage SSP scheme second, and on a linear
  # problem they are the same polynomial in the step; the three-stage scheme is
  # third order (measured 1.00, 2.00 and 3.00).
  @testset "each explicit scheme's order in time" begin
    function mode(scheme, Fo)
      g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
      integ = testRun(Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                                  Oblique.DiffusionFV()), scheme, g; fo = Fo, endPolicy = Oblique.LandOnEnd())
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 1] = sinpi(2 * x[1]) * sinpi(2 * x[2])
      end
      Oblique.sync!(integ)
      Oblique.solve!(integ, 0.01)
      return integ.U[Oblique.ownedFlags(g), 1]
    end
    reference = mode(Oblique.SSPRK3(), 0.01)
    for (scheme, order) in ((Oblique.EulerExplicit(), 1), (Oblique.MUSCLMidpoint(), 2), (Oblique.SSPRK2(), 2),
                            (Oblique.SSPRK3(), 3))
      e = [maximum(abs, mode(scheme, Fo) - reference) for Fo in (0.4, 0.2)]
      @test abs(log2(e[1] / e[2]) - order) < 0.05
    end
  end

  # The low-storage schemes' order in time on the same mode, against Carpenter and
  # Kennedy's scheme at an eightieth of the step: Williamson's three stages are
  # the three-stage SSP scheme's polynomial on a linear problem, third order, and
  # Carpenter and Kennedy's five fourth order (measured 3.00 and 3.99).
  @testset "the low-storage schemes' order in time" begin
    function lowStorageMode(scheme, Fo)
      g = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
      integ = testRun(Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                                  Oblique.DiffusionFV()), scheme, g; fo = Fo, endPolicy = Oblique.LandOnEnd())
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 1] = sinpi(2 * x[1]) * sinpi(2 * x[2])
      end
      Oblique.sync!(integ)
      Oblique.solve!(integ, 0.01)
      return integ.U[Oblique.ownedFlags(g), 1]
    end
    reference = lowStorageMode(Oblique.LSRK4(), 0.005)
    for (scheme, order) in ((Oblique.LSRK3(), 3), (Oblique.LSRK4(), 4))
      e = [maximum(abs, lowStorageMode(scheme, Fo) - reference) for Fo in (0.4, 0.2)]
      @test abs(log2(e[1] / e[2]) - order) < 0.05
    end
  end

  @testset "MUSCL-Hancock is a finite-volume scheme" begin
    # It reuses the predictor's reconstruction slope, which a face-gradient
    # operator does not have, so a diffusion problem is not one of its methods.
    g = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [0.6, 0.4])
    problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
    integ = Oblique.init(problem, Oblique.MUSCLHancock(), g; ws = Oblique.Workspace(40 * g.nCells),
                     control = Oblique.StepControl(fo = 0.4))
    @test_throws MethodError Oblique.advance!(integ.scheme, integ.data, g, problem,
                                          Oblique.SerialExec(), 1.0, 0.0)
  end
end

# ---------------------------------------------------------------------------
# The implicit operator is sigma*I - kappa*A: backward Euler's at (1, dt), the
# trapezoidal rule's at (1, dt/2) with A*U_old on the right. On a periodic box a
# Fourier mode is an exact eigenvector of the face-form operator, so a step
# multiplies it by the scheme's amplification factor, and the error against the
# semi-discrete answer exp(lambda t) is the time scheme's alone: first order for
# backward Euler, second for Crank-Nicolson.
@asfunction @testset "Implicit schemes in time" begin
  model   = Oblique.ConstantDiffusion(lambda = 50.0, rhoCapacity = 4.0e6)
  alpha   = Oblique.thermalDiffusivity(model)
  n, k    = 16, 2pi
  h       = 1.0 / n
  lambda  = -alpha * 2 * (4 / h^2) * sin(k * h / 2)^2       # the mode's eigenvalue
  mode(x) = sin(k * x[1]) * sin(k * x[2])

  # 'nSteps' steps of exactly 'dt', from the mode at t = 0.
  function march(scheme, dt, nSteps)
    g = Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
    integ = Oblique.init(Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV()), scheme, g;
                     ws = Oblique.Workspace(40 * g.nCells), control = Oblique.StepControl(fo = 1.0))
    for c = 1 : g.nCells
      integ.U[c, 1] = mode(Oblique.cellCentroid(g, c))
    end
    Oblique.sync!(integ)
    for s = 1 : nSteps
      Oblique.advance!(scheme, integ.data, g, integ.problem, Oblique.SerialExec(), dt, (s - 1) * dt)
      Oblique.sync!(integ)
    end
    own = [c for c = 1 : g.nCells if Oblique.isOwned(g, c)]
    return integ.U[own, 1], [mode(Oblique.cellCentroid(g, c)) for c in own]
  end

  growth(::Oblique.ImplicitEuler, z) = 1 / (1 - z)
  growth(::Oblique.CrankNicolson, z) = (1 + z / 2) / (1 - z / 2)

  T = 1000.0                                   # lambda*T is about -1
  for (scheme, order) in ((Oblique.ImplicitEuler(), 1), (Oblique.CrankNicolson(), 2))
    # One step is the amplification factor, to round-off.
    dt = T / 5
    U, U0 = march(scheme, dt, 1)
    @test maximum(abs, U .- growth(scheme, lambda * dt) .* U0) < 1.0e-13

    # Halving the step divides the error by 2^order.
    errs = [maximum(abs, march(scheme, T / m, m)[1] .- exp(lambda * T) .* U0) for m in (5, 10, 20)]
    rates = log2.(errs[1:end-1] ./ errs[2:end])
    @test all(r -> abs(r - order) < 0.1, rates)
  end
end

# ---------------------------------------------------------------------------
# Central face gradients on the box. A Fourier mode's cell averages
# diffusing on a periodic box, a one-rank decomposed box so the stencils reach
# across the seams through the halo, measured against its time-discrete answer
# with the exact eigenvalue, so the error is the space's alone: orders 2.02,
# 4.00 and 5.99 explicitly, and Crank-Nicolson's three routes alike to the
# printed digits at fourth order.
function centralModeError(fg, N; scheme = Oblique.EulerExplicit(), fo = 0.25, steps,
                          nRanks = 1, procs = (1, 1))
  model   = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
  problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(faceGradient = fg))
  dec  = Oblique.CartesianDecomposition([N, N], [0.0, 0.0], [1.0, 1.0]; nRanks = 1,
                                    haloDepth = Oblique.haloDepth(problem, scheme),
                                    periodic = (true, true))
  grid = Oblique.partitionedGrid(dec, 0)
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(40 * grid.nCells),
                   control = Oblique.StepControl(fo = fo))
  h = 1 / N
  sinMean(a) = (cos(2pi * (a - h / 2)) - cos(2pi * (a + h / 2))) / (2pi * h)
  for c = 1:grid.nCells
    x, y = Oblique.cellCentroid(grid, c)
    integ.U[c, 1] = sinMean(x) * sinMean(y)
  end
  Oblique.sync!(integ)
  own = Oblique.ownedCells(grid)
  U0  = integ.U[own, 1]
  for _ = 1:steps
    Oblique.step!(integ)
  end
  z     = integ.dt * 8pi^2
  exact = scheme isa Oblique.EulerExplicit ? (1 - z)^steps : ((1 - z / 2) / (1 + z / 2))^steps
  amp   = sum(integ.U[own, 1] .* U0) / sum(U0 .* U0)
  return abs(amp - exact) / exact
end

@asfunction @testset "Central face gradients: fourth and sixth order" begin
  for (fg, order) in ((Oblique.Uncorrected(), 2), (Oblique.CentralFace(4), 4), (Oblique.CentralFace(6), 6))
    coarse = centralModeError(fg, 16; steps = 40)
    fine   = centralModeError(fg, 32; steps = 160)
    @test log2(coarse / fine) >= order - 0.1
  end
  routes = (Oblique.DirectLU(wide = true), Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 6),
            Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-13, maxIter = 4000))
  errs = [[centralModeError(Oblique.CentralFace(4), N; scheme = Oblique.CrankNicolson(s), fo = 4.0,
                            steps = 3 * (N ÷ 8)^2) for N in (16, 32)] for s in routes]
  for e in errs
    @test log2(e[1] / e[2]) >= 3.9
    @test abs(e[2] - errs[1][2]) <= 1e-6 * errs[1][2]
  end
end

# A uniform field is exactly steady, every difference in the stencil being
# zero; the explicit step is 3/4 of the two-point one at fourth order and 45/68
# at sixth, and that is the stability edge: a checkerboard decays at 0.98 of it
# and grows at 1.05.
@asfunction @testset "Central face gradients: a uniform field, and the Fourier limit" begin
  model = Oblique.ConstantDiffusion(lambda = 2.0, rhoCapacity = 1.0)
  for fg in (Oblique.CentralFace(4), Oblique.CentralFace(6))
    grid = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 0.8])
    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
    U = fill(3.7, grid.nCells)
    L = ones(grid.nCells)
    Oblique.diffusionTerm!(fg, model, grid, L, U, Oblique.notGhostMask(grid), Oblique.SerialExec(), nothing)
    @test all(L[c] == 0.0 for c in Oblique.ownedCells(grid))
  end
  base = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())
  grid = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 0.8])
  two = Oblique.diffusionStableStep(base, Oblique.EulerExplicit(), Oblique.StepControl(fo = 1.0), grid)
  for (order, share) in ((4, 3 / 4), (6, 45 / 68))
    p = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(faceGradient = Oblique.CentralFace(order)))
    @test Oblique.diffusionStableStep(p, Oblique.EulerExplicit(), Oblique.StepControl(fo = 1.0), grid) ≈
          share * two
  end
  function checkerboard(fo)
    p   = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(faceGradient = Oblique.CentralFace(4)))
    dec = Oblique.CartesianDecomposition([16, 16], [0.0, 0.0], [1.0, 1.0]; nRanks = 1,
                                     haloDepth = Oblique.haloDepth(p, Oblique.EulerExplicit()),
                                     periodic = (true, true))
    g = Oblique.partitionedGrid(dec, 0)
    integ = Oblique.init(p, Oblique.EulerExplicit(), g; ws = Oblique.Workspace(40 * g.nCells),
                     control = Oblique.StepControl(fo = fo))
    for c = 1:g.nCells
      x, y = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = iseven(round(Int, 16x - 0.5) + round(Int, 16y - 0.5)) ? 1.0 : -1.0
    end
    Oblique.sync!(integ)
    for _ = 1:200
      Oblique.step!(integ)
    end
    return maximum(abs, integ.U[Oblique.ownedCells(g), 1])
  end
  @test checkerboard(0.98) < 1.0
  @test checkerboard(1.05) > 1.0
end

# Beside a held temperature a face whose stencil would cross the ghost takes
# the two-point difference, and the slab between two held temperatures then
# converges at third order (2.84, 2.90 at 16, 32 and 64 cells) where the
# two-point operator is second.
@asfunction @testset "Central face gradients: the closure beside a condition" begin
  function slabError(fg, N)
    model   = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
    problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(faceGradient = fg))
    grid = Oblique.CartesianGrid([N, 2], [0.0, 0.0], [1.0, 2 / N])
    Oblique.setBC!(grid, :left, Oblique.FixedValue(0.0))
    Oblique.setBC!(grid, :right, Oblique.FixedValue(0.0))
    Oblique.setBC!(grid, :bottom, Oblique.Zerograd())
    Oblique.setBC!(grid, :top, Oblique.Zerograd())
    integ = Oblique.init(problem, Oblique.CrankNicolson(Oblique.DirectLU(wide = true)), grid;
                     ws = Oblique.Workspace(40 * grid.nCells),
                     control = Oblique.StepControl(fo = 1.0, endPolicy = Oblique.LandOnEnd()))
    h = 1 / N
    sinMean(a) = (cos(pi * (a - h / 2)) - cos(pi * (a + h / 2))) / (pi * h)
    for c = 1:grid.nCells
      integ.U[c, 1] = sinMean(Oblique.cellCentroid(grid, c)[1])
    end
    Oblique.sync!(integ)
    amp = 1.0
    while integ.t < 0.05 - 1e-14
      Oblique.step!(integ, 0.05)
      z = integ.dt * pi^2
      amp *= (1 - z / 2) / (1 + z / 2)
    end
    own = Oblique.ownedCells(grid)
    return maximum(abs(integ.U[c, 1] - amp * sinMean(Oblique.cellCentroid(grid, c)[1])) for c in own) / amp
  end
  for fg in (Oblique.CentralFace(4), Oblique.CentralFace(6))
    @test log2(slabError(fg, 16) / slabError(fg, 32)) >= 2.7
  end
end

# The stencil reaches 'order/2 - 1' cells past a face, so the halo is that plus
# one; decomposed, a fixed count of damped Jacobi sweeps is serial bit for bit.
# The fourth-order Laplacian is not diagonally dominant, so undamped Jacobi on
# its two-point diagonal diverges. On any mesh but the box it is refused by name,
# and so is a central face gradient under PISO.
@asfunction @testset "Central face gradients: the halo, decomposed, and what refuses them" begin
  model  = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
  scheme = Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 40, omega = 0.8))
  for (order, depth) in ((4, 2), (6, 3))
    @test Oblique.haloDepth(Oblique.Problem(Oblique.Diffusion(model),
                                    Oblique.DiffusionFV(faceGradient = Oblique.CentralFace(order))),
                        scheme) == depth
  end
  problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(faceGradient = Oblique.CentralFace(6)))
  N, x0, x1 = [12, 12], [0.0, 0.0], [1.0, 1.0]
  function run(g)
    for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.FixedValue(0.0)); end
    integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(60 * g.nCells),
                     control = Oblique.StepControl(fo = 2.0))
    for c = 1:g.nCells
      x, y = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = exp(-30 * ((x - 0.4)^2 + (y - 0.6)^2))
    end
    return integ
  end
  serial = run(Oblique.CartesianGrid(N, x0, x1))
  Oblique.sync!(serial)
  for _ = 1:5
    Oblique.step!(serial)
  end
  ref = Dict(Oblique.globalCellId(serial.grid, c) => serial.U[c, 1] for c in Oblique.ownedCells(serial.grid))
  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                     haloDepth = Oblique.haloDepth(problem, scheme))
    grids, world = Oblique.loopbackGrids(dec)
    integs = [run(g) for g in grids]
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      for _ = 1:5
        Oblique.step!(integs[r])
      end
    end
    @test all(integs[r].U[c, 1] == ref[Oblique.globalCellId(grids[r], c)]
              for r = 1:nR for c in Oblique.ownedCells(grids[r]))
  end

  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
  for s in keys(tree.boundaryGroup); Oblique.setBC!(tree, s, Oblique.Zerograd()); end
  err = try
    Oblique.init(problem, Oblique.EulerExplicit(), tree; ws = Oblique.Workspace(60 * tree.nCells),
             control = Oblique.StepControl(fo = 0.5))
    ""
  catch e
    sprint(showerror, e)
  end
  @test occursin("CentralFace{6}", err)
  box = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for s in keys(box.boundaryGroup); Oblique.setBC!(box, s, Oblique.NoSlipWall()); end
  piso = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                     Oblique.PressureVelocityFV(faceGradient = Oblique.CentralFace(4),
                                            gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  err = try
    Oblique.init(piso, Oblique.PISO(), box; ws = Oblique.Workspace(100 * box.nCells),
             control = Oblique.StepControl(cfl = 0.5))
    ""
  catch e
    sprint(showerror, e)
  end
  @test occursin("PISO's operators", err)
end
