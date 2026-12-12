# The implicit linear solvers, on the diffusion operator: each against a direct
# solve, serial and decomposed, and their failure paths.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
@asfunction @testset "Implicit linear solvers" begin

  # A mixed set of boundary conditions on purpose: Zerograd alone has a = 1 and
  # b = 0, so it cannot tell a right ghost row from several wrong ones.
  # FixedValue has a = -1 (the mirrored ghost) and b != 0, HeatTranCoef
  # has 0 < a < 1, FixedFlux has a = 1 with b != 0.
  N, x0, x1 = [12, 10], [0.0, 0.0], [0.6, 0.5]
  model = Oblique.ConstantDiffusion(lambda = 50.0, rhoCapacity = 4.0e6)

  function applyBCs!(g)
    haskey(g.boundaryGroup, :left)   && Oblique.setBC!(g, :left, Oblique.FixedValue(100.0))
    haskey(g.boundaryGroup, :right)  && Oblique.setBC!(g, :right, Oblique.FixedFlux(qdot = 500.0))
    haskey(g.boundaryGroup, :top)    && Oblique.setBC!(g, :top, Oblique.HeatTranCoef(h = 25.0, T_ambient = 5.0))
    haskey(g.boundaryGroup, :bottom) && Oblique.setBC!(g, :bottom, Oblique.Zerograd())
    return
  end

  function initU!(g, U)
    for c = 1:g.nCells
      p = Oblique.cellCentroid(g, c)
      U[c,1] = 20.0 + 60.0*exp(-((p[1]-0.3)^2 + (p[2]-0.25)^2)/0.01)
    end
    return
  end

  problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())

  newRun(g, solver; T = Float64, scheme = Oblique.ImplicitEuler) =
    Oblique.init(problem, scheme(solver), g; ws = Oblique.Workspace(60 * max(g.nCells, g.nFaces); T = T),
             control = Oblique.StepControl(fo = 8.0))

  tEnd = 500.0

  # A whole run on one rank, keyed by global id.
  function serialRun(solver; scheme = Oblique.ImplicitEuler)
    g = Oblique.CartesianGrid(N, x0, x1); applyBCs!(g)
    integ = newRun(g, solver; scheme = scheme)
    initU!(g, integ.U)
    Oblique.sync!(integ)
    Oblique.solve!(integ, tEnd)
    ref = Dict{Int64,Float64}()
    for c = 1:g.nCells
      Oblique.isOwned(g, c) && (ref[Oblique.globalCellId(g, c)] = integ.U[c,1])
    end
    return ref, integ
  end

  # The same run, decomposed, every rank in its own task.
  function partitionedRun(solver, nR, procs; scheme = Oblique.ImplicitEuler)
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                     haloDepth = 1)
    grids, world = Oblique.loopbackGrids(dec)
    foreach(applyBCs!, grids)
    integs = [newRun(g, solver; scheme = scheme) for g in grids]
    for (r, g) in enumerate(grids)
      initU!(g, integs[r].U)
    end
    # A sync exchanges the halo, a collective, so every rank takes it together.
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      Oblique.solve!(integs[r], tEnd)
    end
    return grids, integs
  end

  worstAgainst(ref, grids, integs) = maximum(
    abs(integs[r].U[c,1] - ref[Oblique.globalCellId(g, c)])
    for (r, g) in enumerate(grids) for c = 1:g.nCells if Oblique.isOwned(g, c))

  # --- Jacobi from zero: its first sweep in closed form ----------------------
  # A caller that has just zeroed the guess asks for 'solveFromZero!', which for
  # 'Jacobi' takes the first sweep as 'x = 0 + omega b / d' with no apply and no
  # exchange: every entry the sweeps' bit for bit, the sign of a zero included,
  # at one sweep and at three, a right-hand side holding zeros of both signs.
  @testset "Jacobi from zero is its sweeps bit for bit" begin
    g = Oblique.CartesianGrid(N, x0, x1); applyBCs!(g)
    ws = Oblique.Workspace(20 * g.nCells)
    op = Oblique.DiffusionOperator(problem, Oblique.SerialExec(), g, 1.0, 3.0e-3)
    b = [isodd(c) ? sin(2.0 * c) : (c % 4 == 0 ? 0.0 : -0.0) for c = 1:g.nCells]
    for s in (Oblique.Jacobi(), Oblique.Jacobi(nSweeps = 3, omega = 0.7))
      a, z = zeros(g.nCells), zeros(g.nCells)
      Oblique.solve!(a, s, Oblique.NoCache(), op, b, ws)
      Oblique.solveFromZero!(z, s, Oblique.NoCache(), op, b, ws)
      @test all(a .=== z)
    end
  end

  # --- the operator is the assembled matrix, applied ------------------------
  @testset "matrix-free operator against the assembled matrix" begin
    g = Oblique.CartesianGrid(N, x0, x1); applyBCs!(g)
    ws = Oblique.Workspace(20 * g.nCells)
    dt = 3.0e-3
    op = Oblique.DiffusionOperator(problem, Oblique.SerialExec(), g, 1.0, dt)
    A, rhsBC = Oblique.assembleImplicitSystem(problem, g, 1.0, dt)
    rows = Oblique.rowsOf(op)

    # Every owned cell and every physical ghost states an equation; a cell that
    # no boundary group ever references (the corner ghosts) states none.
    @test length(rows) == length(Oblique.ownedCells(g)) + sum(gr.nf for gr in values(g.boundaryGroup))
    @test all(c -> Oblique.isOwned(g, c) || Oblique.isGhost(g, c), rows)
    @test issorted(rows)

    x = zeros(g.nCells); y = zeros(g.nCells)
    for c = 1:g.nCells; x[c] = sin(3.0*c) + 2.0; end     # nothing symmetric
    Oblique.applyOperator!(y, x, op, ws)
    ref = A * x
    @test maximum(abs, y[rows] .- ref[rows]) <= 1e-9 * maximum(abs, ref[rows])

    # the constant term and the diagonal must come from the same statement too
    @test op.rhs[rows] == rhsBC[rows]
    d = Oblique.operatorDiagonal(op)
    @test maximum(abs, d[rows] .- diag(A)[rows]) <= 1e-12 * maximum(abs, d[rows])

    # the apply itself must not allocate: it runs once per Krylov iteration
    @test allocOf(() -> Oblique.applyOperator!(y, x, op, ws)) == 0
    @test ws.cursor == 0 && ws.depth == 0

    # ...and the same holds for any sigma and kappa: the apply, the assembly,
    # the diagonal and the sweep all state 'sigma*I - kappa*A'.
    op2 = Oblique.DiffusionOperator(problem, Oblique.SerialExec(), g, 0.7, 2.5e-3)
    A2  = Oblique.assembleOperator(op2)
    Oblique.applyOperator!(y, x, op2, ws)
    ref = A2 * x
    @test maximum(abs, y[rows] .- ref[rows]) <= 1e-9 * maximum(abs, ref[rows])
    @test maximum(abs, Oblique.operatorDiagonal(op2)[rows] .- diag(A2)[rows]) <=
          1e-12 * maximum(abs, diag(A2)[rows])
    @test A2[rows, rows] != A[rows, rows]
  end

  # --- DirectLU is what the scheme did before -------------------------------
  @testset "the iterative solvers agree with DirectLU" begin
    ref, _ = serialRun(Oblique.DirectLU())
    peak   = maximum(values(ref))

    for (nm, solver, atol) in (
        ("BiCGStab, unpreconditioned", Oblique.BiCGStab(tol = 1.0e-12),                                        1e-8),
        ("BiCGStab + Jacobi",          Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2), tol = 1e-12), 1e-8),
        ("BiCGStab + GaussSeidel",     Oblique.BiCGStab(preconditioner = Oblique.GaussSeidel(nSweeps = 2), tol = 1e-12), 1e-8),
        ("BiCGStab + BlockLU",         Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-12),         1e-8),
        ("BiCGStab, 2-norm, checkEvery 3",
                                       Oblique.BiCGStab(tol = 1.0e-12, norm = Oblique.TwoNorm(), checkEvery = 3),  1e-8),
        ("Jacobi, 400 sweeps",         Oblique.Jacobi(nSweeps = 400),                                           1e-8),
        ("Gauss-Seidel, 200 sweeps",   Oblique.GaussSeidel(nSweeps = 200),                                      1e-8),
        ("SOR 1.4, 100 sweeps",        Oblique.GaussSeidel(nSweeps = 100, omega = 1.4),                         1e-8),
        ("symmetric Gauss-Seidel, 100 sweeps",
                                       Oblique.GaussSeidel(nSweeps = 100, symmetric = true),                    1e-8),
        ("BiCGStab + symmetric Gauss-Seidel",
                                       Oblique.BiCGStab(preconditioner = Oblique.GaussSeidel(symmetric = true),
                                                    tol = 1e-12),                                          1e-8),
      )
      @testset "$nm" begin
        got, integ = serialRun(solver)
        @test maximum(abs(got[k] - ref[k]) for k in keys(ref)) < atol * peak
        @test integ.data.ws.cursor == 0 && integ.data.ws.depth == 0
      end
    end
  end

  # This is what actually establishes that the
  # matrix-free operator and the assembled matrix are the same operator. A fixed
  # tolerance would only show that BiCGStab converges to something.
  @testset "tightening the tolerance shrinks the difference" begin
    ref, _ = serialRun(Oblique.DirectLU())
    err = Float64[]
    for tol in (1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10)
      got, _ = serialRun(Oblique.BiCGStab(tol = tol))
      push!(err, maximum(abs(got[k] - ref[k]) for k in keys(ref)))
    end
    @test issorted(err, rev = true)
    @test err[end] < 1.0e-4 * err[1]        # four decades of tolerance, four of error
  end

  # --- the acceptance gate --------------------------------------------------
  #
  # Jacobi with a fixed sweep count has no convergence test, hence no reduction,
  # hence nothing that can depend on how the domain was split. So this is a
  # BIT-identity requirement, not a tolerance one, and it is the sharpest test
  # there is of the distributed operator: the halo exchange, the boundary rows
  # and the ownership rules are all exercised and any of them being wrong shows
  # up in the last digit.
  @testset "Jacobi reproduces serial bit for bit on any rank count" begin
    solver = Oblique.Jacobi(nSweeps = 120)
    ref, integS = serialRun(solver)
    @test all(isfinite, integS.U)
    @test length(ref) == prod(N)

    for (nR, procs) in ((1,(1,1)), (2,(2,1)), (2,(1,2)), (3,(1,3)), (4,(2,2)))
      @testset "$nR ranks $(procs)" begin
        grids, integs = partitionedRun(solver, nR, procs)
        nOwned = sum(count(c -> Oblique.isOwned(g, c), 1:g.nCells) for g in grids)
        @test nOwned == prod(N)
        @test worstAgainst(ref, grids, integs) == 0.0
        @test all(i -> i.data.ws.cursor == 0 && i.data.ws.depth == 0, integs)
      end
    end
  end

  # Crank-Nicolson is the same operator at kappa = dt/2, with A*U_old on the
  # right: the same gate, and the same agreement between solvers.
  @testset "Crank-Nicolson: Jacobi bit for bit, BiCGStab with DirectLU" begin
    solver = Oblique.Jacobi(nSweeps = 120)
    ref, integS = serialRun(solver; scheme = Oblique.CrankNicolson)
    @test all(isfinite, integS.U)
    for (nR, procs) in ((2,(2,1)), (3,(1,3)), (4,(2,2)))
      grids, integs = partitionedRun(solver, nR, procs; scheme = Oblique.CrankNicolson)
      @test worstAgainst(ref, grids, integs) == 0.0
      @test all(i -> i.data.ws.cursor == 0 && i.data.ws.depth == 0, integs)
    end

    direct, _ = serialRun(Oblique.DirectLU(); scheme = Oblique.CrankNicolson)
    krylov, _ = serialRun(Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-12);
                          scheme = Oblique.CrankNicolson)
    implicitEuler, _ = serialRun(Oblique.DirectLU())
    peak = maximum(values(direct))
    @test maximum(abs(krylov[k] - direct[k]) for k in keys(direct)) < 1e-8 * peak
    @test maximum(abs(implicitEuler[k] - direct[k]) for k in keys(direct)) > 1e-4 * peak
  end

  @testset "BiCGStab reproduces serial to the tolerance on any rank count" begin
    # Preconditioned with the local block, i.e. restricted additive Schwarz, so
    # this also exercises the preconditioner that is a different operator on
    # every rank count.
    solver = Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-12)
    ref, _ = serialRun(solver)
    peak   = maximum(values(ref))
    counts = Int[]

    for (nR, procs) in ((1,(1,1)), (2,(2,1)), (4,(2,2)))
      grids, integs = partitionedRun(solver, nR, procs)
      @test worstAgainst(ref, grids, integs) < 1.0e-9 * peak
      push!(counts, maximum(i.data.cache.operator.totalIterations for i in integs))
    end

    # Iteration count GROWS with rank count under a block preconditioner: the
    # preconditioner is a different operator on every decomposition. Expected,
    # and asserted so that it is a documented property rather than a surprise.
    @test issorted(counts)
    @test counts[end] > counts[1]
  end

  # --- what must fail, and how ----------------------------------------------
  @testset "DirectLU refuses a decomposed grid" begin
    # Silently solving the local block with the halo at zero is the one thing it
    # must not do: it is a different answer that looks like the right one.
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 2, procs = (2,1), haloDepth = 1)
    grids, world = Oblique.loopbackGrids(dec)
    g  = grids[1]; applyBCs!(g)
    integ = newRun(g, Oblique.DirectLU())
    initU!(g, integ.U)
    @test_throws ErrorException Oblique.advance!(integ.scheme, integ.data, g, problem,
                                             integ.exec, 1.0e-3, 0.0)
  end

  @testset "a solve that cannot converge raises" begin
    # One iteration against a tolerance it cannot reach in one. The point is that
    # this raises at all: an iterative solver's failure paths are the ones that
    # deadlock a parallel run if a rank takes them alone, so the decision has to
    # come out of a reduction and every rank has to take the same branch.
    g = Oblique.CartesianGrid(N, x0, x1); applyBCs!(g)
    integ = newRun(g, Oblique.BiCGStab(tol = 1.0e-12, maxIter = 1))
    initU!(g, integ.U)
    Oblique.sync!(integ)
    err = try
      Oblique.advance!(integ.scheme, integ.data, g, problem, integ.exec, 1.0e-3, 0.0); nothing
    catch e
      e
    end
    @test err isa ErrorException && occursin("did not converge", err.msg)
  end

  @testset "a tolerance the float type cannot resolve is refused" begin
    # The default 1e-10 is below one ulp of Float32. Refused before the first
    # iteration, naming the type, rather than run to 'maxIter'.
    g = Oblique.CartesianGrid(N, x0, x1); applyBCs!(g)
    integ = newRun(g, Oblique.BiCGStab(); T = Float32)
    initU!(g, integ.U)
    Oblique.sync!(integ)
    err = try Oblique.step!(integ); nothing catch e; e end
    @test err isa ErrorException && occursin("Float32", err.msg)
    integ = newRun(g, Oblique.BiCGStab(tol = 1.0e-5); T = Float32)
    initU!(g, integ.U)
    Oblique.sync!(integ)
    Oblique.step!(integ)
    @test eltype(integ.U) == Float32 && all(isfinite, integ.U)
  end

  @testset "an operator that implements nothing says so" begin
    @test_throws ErrorException Oblique.rowsOf(BareOperator())
    @test_throws ErrorException Oblique.operatorDiagonal(BareOperator())
    @test_throws ErrorException Oblique.assembleOperator(BareOperator())
    @test_throws ErrorException Oblique.assembleWideOperator(BareOperator())
    @test_throws ErrorException Oblique.sweep!(Float64[], BareOperator(), Float64[], 1.0, nothing)
  end

  # --- a blocked grid's duplicate ghost rows --------------------------------
  @testset "a ghost with several faces" begin
    # On a blocked grid one ghost cell borders several active cells, so it
    # appears in its group once per face. The assembled matrix sums those rows;
    # the matrix-free apply has to reach the same equation, constant term
    # included -- which is what the rhs accumulation in assembleBoundaryEquation!
    # is for.
    markers = fill(:none, 10, 8)
    markers[1,:] .= :wall; markers[end,:] .= :wall
    markers[:,1] .= :wall; markers[:,end] .= :wall
    markers[5:6, 4:5] .= :wall
    g, _ = Oblique.CartesianGridBlocked([10,8], [0.0,0.0], [1.0,0.8], markers)
    Oblique.setBC!(g, :wall, Oblique.FixedValue(300.0))

    ws = Oblique.Workspace(20 * g.nCells)
    dt = 2.0e-3
    op = Oblique.DiffusionOperator(problem, Oblique.SerialExec(), g, 1.0, dt)
    A, rhsBC = Oblique.assembleImplicitSystem(problem, g, 1.0, dt)
    rows = Oblique.rowsOf(op)

    # the shape really does produce ghosts with more than one face
    @test length(op.ghost.list) > length(unique(op.ghost.list.cell))

    x = zeros(g.nCells)
    for c = 1:g.nCells; x[c] = cos(2.0*c) + 3.0; end
    y = zeros(g.nCells)
    Oblique.applyOperator!(y, x, op, ws)
    ref = A * x
    @test maximum(abs, y[rows] .- ref[rows]) <= 1e-9 * maximum(abs, ref[rows])
    @test op.rhs[rows] == rhsBC[rows]

    # and the solution satisfies the boundary condition it was given: a ghost
    # with n faces ends up at the mean of what its n interior neighbours ask for
    integ = newRun(g, Oblique.DirectLU())
    integ.U .= 300.0
    Oblique.sync!(integ)
    Oblique.solve!(integ, 400.0)
    @test all(isfinite, integ.U)
    @test maximum(abs, integ.U[Oblique.ownedFlags(g), 1] .- 300.0) < 1.0e-9
  end
end

# Where BiCGStab's residual turns orthogonal to the initial one, (r0, r) is
# exactly zero and the recurrence has nothing to go on: it restarts from the
# current iterate with the current residual as the initial one. The 3 x 3
# system meets (r0, r) = 0 at its second iteration in Float64, and with the
# restart is solved at its third. A system where (r0, A p) is zero again right
# after the restart, a skew-symmetric block, is raised, naming it.
@asfunction @testset "BiCGStab restarts where its residual turns orthogonal" begin
  op = DenseOperator([2.0 -1.0 -1.0; -1.0 2.0 -1.0; 1.0 -1.0 1.0])
  b  = [1.0, 0.0, 0.0]
  x  = zeros(3)
  s  = Oblique.BiCGStab(tol = 1.0e-12)
  Oblique.solve!(x, s, Oblique.init(s), op, b, Oblique.Workspace(64))
  @test maximum(abs, op.A * x - b) <= 1.0e-12
  @test op.iterations == 3

  skew = DenseOperator([0.0 1.0 0.0; -1.0 0.0 0.0; 0.0 0.0 1.0])
  err = try
    Oblique.solve!(zeros(3), s, Oblique.init(s), skew, b, Oblique.Workspace(64)); nothing
  catch e
    e
  end
  @test err isa ErrorException && occursin("(r0, v), the denominator of alpha, is 0.0", err.msg)
end
