# Diffusion on cut cells, with and without the non-orthogonal correction.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
# DIFFUSION on cut cells.
#
# The code for it is small, and the reason is that 'cellVolume' is the
# fluid volume, 'faceArea' is the aperture and the wall is a real face with a
# 'faceDistance' of its own, so the face-form operator -- explicit and implicit
# alike -- already answers for a cut cell, and the wall is an ordinary boundary
# group carrying any condition diffusionEq.jl defines. What this file is for is
# saying which parts of that are exact, which converge and at what rate, and
# what the small-cell problem costs when it is parabolic rather than hyperbolic.
@asfunction @testset "Diffusion on cut cells" begin

  unitBox2 = ([0.0, 0.0], [1.0, 1.0])
  unitBox3 = (zeros(3), ones(3))
  model()  = Oblique.ConstantDiffusion(lambda = 2.5, rhoCapacity = 3.0)

  # A cut mesh with 'geom' in it and every domain side insulated. Diffusion
  # never calls 'redistribute!' -- the implicit scheme is the answer to the
  # small-cell problem here (see below) -- so the neighbourhoods are not built,
  # which is also what lets a decomposed run use the scheme's own halo of 1.
  function cutMesh(D, geom; level, names = :body)
    grid = D == 2 ? Oblique.OctreeGrid(unitBox2...; level = level) :
                    Oblique.OctreeGrid(unitBox3...; level = level)
    Oblique.embedBoundary!(grid, geom; names = names, redistribute = false)
    for s in (D == 2 ? (:left, :right, :top, :bottom) :
                       (:left, :right, :top, :bottom, :front, :back))
      Oblique.setBC!(grid, s, Oblique.Zerograd())
    end
    return grid
  end

  diffProblem(fg = Oblique.Uncorrected()) =
    Oblique.Problem(Oblique.Diffusion(model()), Oblique.DiffusionFV(faceGradient = fg))

  # A run on 'grid', whose conditions are attached first. Its stable step is
  # 'Oblique.stableTimeStep(run)', and a length is a count of those.
  diffRun(grid, scheme, Fo; fg = Oblique.Uncorrected(), checkHalo = true) =
    Oblique.init(diffProblem(fg), scheme, grid; ws = Oblique.Workspace(60 * grid.nCells),
             control = Oblique.StepControl(fo = Fo), checkHalo = checkHalo)

  # A 'BiCGStab' that can serve the CORRECTED operator. The preconditioner
  # is not a detail here and the survey below measures why: the correction is not
  # two-point, so it moves weight off the diagonal, and a preconditioner built
  # from the two-point matrix is what puts it back.
  corrSolver() = Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-13,
                              maxIter = 2000)

  heat(grid, data) = sum(data.U[c,1] * Oblique.cellVolume(grid, c)
                         for c = 1:grid.nCells if Oblique.isOwned(grid, c))

  @testset "a uniform field is exactly steady" begin
    # THE gate for diffusion on cut cells, and it is sharper than the Euler
    # freestream one. Each
    # face contributes 'w_f * (U[nbr] - U[c])' and the subtraction happens
    # BEFORE any multiplication, so a uniform state gives 0.0 per face whatever
    # the apertures are -- where the Euler residual multiplies by the area
    # first and can only reach round-off. Exactly 0.0, not '< eps'.
    for (D, geom) in ((2, Oblique.Halfspace([0.5, 0.5], [cos(0.4), sin(0.4)])),
                      (2, Oblique.Sphere([0.5, 0.5], 0.31)),
                      (3, Oblique.Sphere([0.5, 0.5, 0.5], 0.31)))
      grid = cutMesh(D, geom; level = D == 2 ? 5 : 4)
      physics = Oblique.Diffusion(model())
      U    = fill(37.25, grid.nCells, 1)
      L    = zeros(grid.nCells)
      G    = zeros(grid.nCells, D)

      # adiabatic, and then held at the very value the field already has: both
      # must leave it untouched, and for different reasons.
      for wall in (() -> Oblique.setBC!(grid, :body, Oblique.Zerograd()),
                   () -> Oblique.setBC!(grid, :body, Oblique.FixedValue(37.25)))
        wall()
        fill!(U, 37.25)
        Oblique.updateBoundary!(grid, U, U, 0.0, physics, Oblique.SerialExec())
        Oblique.diffusionTerm!(model(), grid, L, view(U, :, 1), Oblique.notGhostMask(grid))
        @test maximum(abs, L) === 0.0

        # The non-orthogonal correction does not cost this, and the reason
        # is the one that makes it exact for a linear field: a uniform field's
        # least-squares gradient is exactly zero, so the correction is exactly
        # zero -- it is added, not multiplied in. Worth asserting rather than
        # assuming, because the operator gains a term that no longer subtracts
        # before it multiplies, and this is the gate that would have caught it.
        # Its own array, pre-filled with a value that is not the answer: the
        # operator writes only where the mask is, so this also says it wrote.
        Lc = fill(17.0, grid.nCells)
        Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), grid, view(U, :, 1);
                  cells = grid.needsGradient)
        @test maximum(abs, G) === 0.0
        Oblique.diffusionTerm!(Oblique.Corrected(), model(), grid, Lc, view(U, :, 1),
                           Oblique.notGhostMask(grid), Oblique.SerialExec(), G)
        @test maximum(abs(Lc[c]) for c = 1:grid.nCells
                      if Oblique.isNotGhost(grid, c)) === 0.0

        # ... and it allocates nothing per cell or per face, like the loop it
        # sits beside. It forms a face index where the uncorrected loop does not
        # so this is the guard that says the extra work is arithmetic
        # and not a 'SmallVec' escaping to the heap.
        #
        # The ARGUMENTS are built outside the measured closure, which is the
        # same hoist 'act = notGhostCells(grid)' makes in the "No per-cell
        # allocation" testset and for a sharper version of the same reason.
        # 'view(U, :, 1)' is a 'SubArray': built inside the closure it is elided
        # only while the callee is small enough to inline into it, and the loop
        # forms make the callee bigger ('@inline kernel(c)', execution.jl). Measured, on
        # this exact case: 32 bytes with the arguments inline and 0 with them
        # hoisted, with each argument alone allocating nothing -- so what the 32
        # bytes measured was the composition and never the operator. Hoisting
        # them makes the guard say only what it means to say, and it stays the
        # strongest form of it, '== 0'.
        md, msk, Ucol = model(), Oblique.notGhostMask(grid), view(U, :, 1)
        @test allocOf(() -> Oblique.diffusionTerm!(Oblique.Corrected(), md, grid, Lc,
                              Ucol, msk, Oblique.SerialExec(), G)) == 0
      end
    end
  end

  @testset "a closed adiabatic cut box conserves" begin
    # The mesh's own boundary is insulated and so is the body, so the total
    # heat is fixed. Round-off rather than exact: the flux is divided by two
    # different volumes before being weighted by them again.
    for (scheme, Fo, tol) in ((Oblique.EulerExplicit(), 0.4, 1.0e-14),
                              (Oblique.ImplicitEuler(Oblique.DirectLU()), 5.0, 1.0e-12))
      grid = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.31); level = 5)
      Oblique.setBC!(grid, :body, Oblique.Zerograd())
      data = diffRun(grid, scheme, Fo)
      for c = 1:grid.nCells
        x = Oblique.cellCentroid(grid, c)
        data.U[c,1] = 20 + 100*exp(-((x[1]-0.72)^2 + (x[2]-0.5)^2) / (2*0.05^2))
      end
      h0 = heat(grid, data)
      dt = Oblique.stableTimeStep(data)
      Oblique.solve!(data, 60*dt)
      @test abs(heat(grid, data) - h0) / abs(h0) < tol
      @test all(isfinite, data.U)
    end
  end

  @testset "the wall is a face, so a flux condition is exact on it" begin
    # 'FixedFlux' on the body: the heat the box gains per unit time must be
    # 'qdot' times the wall area the geometry reports, to round-off. It is the
    # sharpest statement available that the operator integrates over the SAME
    # wall the geometry built -- an aperture or a distance that disagreed with
    # 'wallAreaVec' would show up here and nowhere else. The area's own
    # convergence to 2*pi*r is the geometry's business and is second order.
    qdot = 7.5
    prev = nothing
    for L = 4:6
      grid = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.3); level = L)
      Oblique.setBC!(grid, :body, Oblique.FixedFlux(qdot = qdot))
      data = diffRun(grid, Oblique.ImplicitEuler(Oblique.DirectLU()), 20.0)
      fill!(data.U, 20.0)
      h0 = heat(grid, data)
      dt = Oblique.stableTimeStep(data)
      t  = Oblique.solve!(data, 50*dt)
      Aw = sum(Oblique.wallArea(grid.cut, k) for k = 1:length(grid.cut))
      rate = (heat(grid, data) - h0) * model().rhoCapacity / t
      @test abs(rate - qdot*Aw) / (qdot*Aw) < 1.0e-10
      e = abs(Aw - 2pi*0.3)
      prev === nothing || @test prev / e > 3.5          # second order in the area
      prev = e
    end
  end

  # Concentric-circle conduction: solid inside r1 and outside r2, so the fluid
  # is an annulus with BOTH of its boundaries embedded and the domain's own
  # sides buried in the body where their conditions cannot matter. One body
  # carries the two surfaces as separate tags and so as separate groups, which
  # is what 'markersFromGeometry' does for a staircase and a tagged body for a cut cell.
  # T(r) = T2 + (T1-T2)*log(r2/r)/log(r2/r1), and the heat crossing either
  # surface is 2*pi*lambda*(T1-T2)/log(r2/r1) per unit depth.
  @testset "conduction between two embedded surfaces" begin
    r1, r2, T1, T2 = 0.15, 0.40, 100.0, 0.0
    ctr  = [0.5, 0.5]
    body = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere(ctr, r1), 1),
                        Oblique.Tagged(Oblique.CSGComplement(Oblique.Sphere(ctr, r2)), 2))
    Texact(r) = T2 + (T1 - T2) * log(r2/r) / log(r2/r1)
    qExact    = 2pi * model().lambda * (T1 - T2) / log(r2/r1)

    # THE CUT CELLS' FACE-GRADIENT ERROR AND ITS FIX, ON ONE CASE. The same three
    # meshes solved twice, differing in one keyword. The uncorrected column is
    # the error of a face gradient taken between two fluid centroids; the
    # corrected one is the gate the correction was written to meet.
    #
    # The solver differs between the two rows and has to: the correction is not
    # a two-point relation, so 'DirectLU' cannot assemble it and is refused --
    # see the testset below. 'BiCGStab' applies the operator it is given and so
    # solves the corrected system, which is the wide form reached without
    # forming it.
    for (nm, fg, solver, minRatio, qGate) in
        (("Uncorrected", Oblique.Uncorrected(), () -> Oblique.DirectLU(), 1.8,  0.02),
         ("Corrected",   Oblique.Corrected(),   corrSolver,           3.4,  0.005))
     @testset "$nm" begin
      e1s = Float64[]; qs = Float64[]
      for L = 5:7
        grid = cutMesh(2, body; level = L,
                       names = Dict(Int8(1) => :inner, Int8(2) => :outer))
        Oblique.setBC!(grid, :inner, Oblique.FixedValue(T1))
        Oblique.setBC!(grid, :outer, Oblique.FixedValue(T2))
        @test Oblique.checkCutInvariants(grid.cut, grid) > 0

        data = diffRun(grid, Oblique.ImplicitEuler(solver()), 500.0; fg = fg)
        fill!(data.U, 0.5*(T1 + T2))
        dt = Oblique.stableTimeStep(data)
        Oblique.solve!(data, 300*dt)

        # A steady state, reached: one more step moves nothing.
        Uold = copy(data.U)
        Oblique.solve!(data, data.t + dt)
        @test maximum(abs, data.U .- Uold) / (T1 - T2) < 1.0e-10

        err, V = 0.0, 0.0
        for c = 1:grid.nCells
          Oblique.isOwned(grid, c) || continue
          x = Oblique.cellCentroid(grid, c)
          v = Oblique.cellVolume(grid, c)
          err += abs(data.U[c,1] - Texact(hypot(x[1]-ctr[1], x[2]-ctr[2]))) * v
          V   += v
        end
        push!(e1s, err / V)

        # The heat crossing each surface, read off the ghost values the
        # condition put there. At steady state what enters must leave. Read
        # through 'faceConductance', i.e. the TWO-POINT weight, for both rows:
        # this is a statement about the wall's own flux and the correction does
        # not touch a wall face (its ghost holds a boundary condition, not a
        # field value, so there is no gradient there to correct with).
        q = map((:inner, :outer)) do nm2
          g = grid.boundaryGroup[nm2]
          sum(Oblique.faceConductance(model(), grid, g.bface[ib]) *
              (data.U[g.gcell[ib],1] - data.U[g.bcell[ib],1]) * model().rhoCapacity
              for ib = 1:g.nf)
        end
        @test abs(q[1] + q[2]) / abs(q[1]) < 1.0e-9
        push!(qs, abs(q[1]))
      end

      # MEASURED, both rows, at levels 5/6/7:
      #
      #   solution error   Uncorrected 1.445  0.6863  0.3333   ratios 2.10 2.06
      #                    Corrected   0.4471 0.1171  0.02788  ratios 3.82 4.20
      #   wall-flux error  Uncorrected 6.47%  3.14%   1.53%    ratios 2.06 2.05
      #                    Corrected   0.378% 0.102%  0.0274%  ratios 3.69 3.74
      #
      # Order 1.05 against 2.0, and in absolute terms the corrected mesh at
      # level 5 beats the uncorrected one at level 7 on the wall flux -- two
      # refinement levels coarser, 13x fewer cells. The gates are loose enough
      # not to be tripwires (the rates are 2 and 4) and tight enough that either
      # row landing on the other's order fails.
      for i = 2:length(e1s)
        @test e1s[i-1] / e1s[i] > minRatio
        @test abs(qs[i-1] - qExact) / abs(qs[i] - qExact) > minRatio
      end
      @test abs(qs[end] - qExact) / qExact < qGate
     end
    end
  end

  @testset "the same in 3D" begin
    # The spherical shell, one level of it: the point is that the 3D aperture
    # clip and the 3D wall distance carry the same operator, not to re-measure
    # the rate.
    r1, r2, T1, T2 = 0.16, 0.42, 100.0, 0.0
    ctr  = [0.5, 0.5, 0.5]
    body = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere(ctr, r1), 1),
                        Oblique.Tagged(Oblique.CSGComplement(Oblique.Sphere(ctr, r2)), 2))
    Texact(r) = T2 + (T1 - T2) * (1/r - 1/r2) / (1/r1 - 1/r2)

    grid = cutMesh(3, body; level = 4,
                   names = Dict(Int8(1) => :inner, Int8(2) => :outer))
    Oblique.setBC!(grid, :inner, Oblique.FixedValue(T1))
    Oblique.setBC!(grid, :outer, Oblique.FixedValue(T2))
    data = diffRun(grid, Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.BlockLU(),
                                                        tol = 1.0e-13)), 300.0)
    fill!(data.U, 0.5*(T1 + T2))
    dt = Oblique.stableTimeStep(data)
    Oblique.solve!(data, 200*dt)

    err, V = 0.0, 0.0
    for c = 1:grid.nCells
      Oblique.isOwned(grid, c) || continue
      x = Oblique.cellCentroid(grid, c)
      v = Oblique.cellVolume(grid, c)
      r = sqrt(sum((x[d] - ctr[d])^2 for d = 1:3))
      err += abs(data.U[c,1] - Texact(r)) * v
      V   += v
    end
    @test err / V < 3.0                      # 2.2 measured, out of a range of 100
    @test all(isfinite, data.U)
    # every value between the two wall temperatures, which a maximum principle
    # demands and a wrong-signed wall conductance would break at once
    @test all(T2 - 1.0e-9 <= data.U[c,1] <= T1 + 1.0e-9
              for c = 1:grid.nCells if Oblique.isOwned(grid, c))

    # ... and the correction is second order here too, which is the point
    # of repeating it in 3D: the 3D aperture clip and the 3D wall distance feed
    # the same 'faceGradient', and a 'd' with three components is where a
    # transposed index or a missing term would show. Levels 3 and 4 rather than
    # 4 and 5: the ratio is what is being measured and the finer pair costs
    # eight times as much to say the same thing.
    #
    #   error at levels 3/4/5   Uncorrected 6.489 2.248 1.230   ratios 2.89 1.83
    #                           Corrected   7.807 1.943 0.5229  ratios 4.02 3.72
    #
    # The corrected level-3 error is WORSE, and honestly so: at 1152 cells the
    # shell is three cells thick and there is no asymptotic range to be in yet.
    for (nm, fg, solver, minRatio) in
        (("Uncorrected", Oblique.Uncorrected(), () -> Oblique.BiCGStab(
             preconditioner = Oblique.BlockLU(), tol = 1.0e-12, maxIter = 2000), 2.4),
         ("Corrected", Oblique.Corrected(), corrSolver, 3.4))
      es = Float64[]
      for L = 3:4
        g3 = cutMesh(3, body; level = L,
                     names = Dict(Int8(1) => :inner, Int8(2) => :outer))
        Oblique.setBC!(g3, :inner, Oblique.FixedValue(T1))
        Oblique.setBC!(g3, :outer, Oblique.FixedValue(T2))
        d3   = diffRun(g3, Oblique.ImplicitEuler(solver()), 300.0; fg = fg)
        fill!(d3.U, 0.5*(T1 + T2))
        Oblique.solve!(d3, 250*Oblique.stableTimeStep(d3))
        er, vv = 0.0, 0.0
        for c = 1:g3.nCells
          Oblique.isOwned(g3, c) || continue
          x = Oblique.cellCentroid(g3, c); v = Oblique.cellVolume(g3, c)
          er += abs(d3.U[c,1] - Texact(sqrt(sum((x[d]-ctr[d])^2 for d = 1:3))))*v
          vv += v
        end
        push!(es, er/vv)
        @test all(isfinite, d3.U)
        # the maximum principle survives the correction, which is not free:
        # the correction is not sign-definite and can break it on a bad mesh
        @test all(T2 - 1.0 <= d3.U[c,1] <= T1 + 1.0
                  for c = 1:g3.nCells if Oblique.isOwned(g3, c))
      end
      @test es[1] / es[2] > minRatio
    end
  end

  @testset "the small-cell problem is parabolic here, and implicit answers it" begin
    # A cut cell keeps a whole cell's wall while losing almost all of its volume
    # AND its wall is close, so the explicit limit collapses. 'Fo' therefore
    # means different things to the two schemes and 'stableTimeStep' says which:
    # the stability bound for an explicit scheme, the mesh's own scale for an
    # unconditionally stable one. On an UNCUT mesh they are the same number.
    for L = 4:6
      grid  = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.31); level = L)
      Oblique.setBC!(grid, :body, Oblique.Zerograd())
      tCut  = Oblique.diffusionTimeScale(model(), grid)
      tMesh = Oblique.diffusionTimeScale(model(), grid; uncut = true)
      @test tCut < 0.01 * tMesh                       # 1e-4 to 7e-3 measured
      @test Oblique.stableTimeStep(diffRun(grid, Oblique.EulerExplicit(), 1.0)) ≈ tCut
      @test Oblique.stableTimeStep(diffRun(grid, Oblique.ImplicitEuler(), 1.0)) ≈ tMesh
    end

    plain = Oblique.OctreeGrid(unitBox2...; level = 4)
    for s in (:left, :right, :top, :bottom); Oblique.setBC!(plain, s, Oblique.Zerograd()); end
    @test Oblique.diffusionTimeScale(model(), plain) ===
          Oblique.diffusionTimeScale(model(), plain; uncut = true)
  end

  @testset "explicit and implicit reach the same steady state" begin
    # They are the same operator -- 'applyOperator!' calls the very function
    # 'advance!(EulerExplicit)' calls -- so the fixed point is the same one, and
    # a cut mesh must not change that. Marched there both ways, at time steps
    # four orders of magnitude apart.
    init!(g, U) = for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c); U[c,1] = 20 + 60*x[1] + 25*x[2]
    end

    gridE = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.28); level = 4)
    Oblique.setBC!(gridE, :body, Oblique.FixedValue(500.0))
    dE  = diffRun(gridE, Oblique.EulerExplicit(), 0.9); init!(gridE, dE.U)
    Oblique.solve!(dE, 60000*Oblique.stableTimeStep(dE))

    gridI = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.28); level = 4)
    Oblique.setBC!(gridI, :body, Oblique.FixedValue(500.0))
    dI  = diffRun(gridI, Oblique.ImplicitEuler(Oblique.DirectLU()), 200.0); init!(gridI, dI.U)
    Oblique.solve!(dI, 400*Oblique.stableTimeStep(dI))

    worst = maximum(abs(dE.U[c,1] - dI.U[c,1])
                    for c = 1:gridE.nCells if Oblique.isOwned(gridE, c))
    @test worst / 480.0 < 1.0e-4

    # The same again with the correction on, which is the statement that
    # the two paths still share ONE operator after it: 'applyOperator!' calls
    # the very 'diffusionTerm!' the explicit step calls, correction included, so
    # the fixed point has to be the same one. It also says the corrected
    # explicit operator is stable at the same Fourier number, which is not
    # obvious -- the correction is not sign-definite and does not enter
    # 'diffusionTimeScale'.
    gridE2 = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.28); level = 4)
    Oblique.setBC!(gridE2, :body, Oblique.FixedValue(500.0))
    dE2  = diffRun(gridE2, Oblique.EulerExplicit(), 0.9; fg = Oblique.Corrected())
    init!(gridE2, dE2.U)
    Oblique.solve!(dE2, 60000*Oblique.stableTimeStep(dE2))

    gridI2 = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.28); level = 4)
    Oblique.setBC!(gridI2, :body, Oblique.FixedValue(500.0))
    dI2  = diffRun(gridI2, Oblique.ImplicitEuler(corrSolver()), 200.0; fg = Oblique.Corrected())
    init!(gridI2, dI2.U)
    Oblique.solve!(dI2, 400*Oblique.stableTimeStep(dI2))

    @test all(isfinite, dE2.U)
    worst2 = maximum(abs(dE2.U[c,1] - dI2.U[c,1])
                     for c = 1:gridE2.nCells if Oblique.isOwned(gridE2, c))
    @test worst2 / 480.0 < 1.0e-4

    # ... and here the corrected and uncorrected answers agree to ROUND-OFF
    # (2.3e-14 measured), which is not a weak result but the exactness gate seen
    # through two whole runs: every side of this box is adiabatic and the body is
    # held at one temperature, so the steady state is UNIFORM at 500 -- and the
    # correction adds exactly zero to a uniform field. Where the two schemes
    # differ is where the steady state is not uniform, which is the annulus
    # above; this pair is the statement that the correction cannot invent a
    # difference where there is none to find.
    same = maximum(abs(dI2.U[c,1] - dI.U[c,1])
                   for c = 1:gridI.nCells if Oblique.isOwned(gridI, c))
    @test same / 480.0 < 1.0e-13
    @test abs(dI2.U[1,1] - 500.0) < 1.0e-9
  end

  @testset "decomposed, bit for bit" begin
    # The cut geometry travels on the decomposed cut mesh's wire and the operator adds no
    # traffic of its own: 'Jacobi' at a fixed sweep count has no convergence
    # test and therefore no reduction, so the answer is not merely close.
    geom = Oblique.Sphere([0.5, 0.5], 0.28)
    function solve(grid, fg)
      data = diffRun(grid, Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 40)), 5.0; fg = fg)
      for c = 1:grid.nCells
        x = Oblique.cellCentroid(grid, c); data.U[c,1] = 20 + 60*x[1] + 25*x[2]
      end
      Oblique.solve!(data, 25*Oblique.stableTimeStep(data))
      return data
    end
    function build(comm, rank, nR, hd)
      tree = Oblique.OctreeGrid(unitBox2...; level = 5)
      grid = Oblique.partitionedOctreeGrid(tree, Oblique.mortonPartition(tree, nR), rank;
                                       haloDepth = hd, comm = comm, nRanks = nR)
      Oblique.embedBoundary!(grid, geom; names = :body, redistribute = false)
      for s in (:left, :right, :top, :bottom); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
      Oblique.setBC!(grid, :body, Oblique.FixedValue(500.0))
      return grid
    end

    # Both face-gradient schemes, and the corrected one is the interesting row:
    # its operator reads a CELL GRADIENT, which is never
    # exchanged. It is computed locally on 'grid.needsGradient' instead, and
    # bit-identity is the assertion that the promise holds -- a halo one layer
    # short would give the outermost cells a truncated stencil and put a seam in
    # the answer without raising anything. Hence 'haloDepth(problem, scheme)'
    # rather than a literal: the depth is 1 uncorrected and 2 corrected, and the
    # test asks the problem rather than knowing.
    for (nm, fg) in (("Uncorrected", Oblique.Uncorrected()),
                     ("Corrected",   Oblique.Corrected()))
     @testset "$nm" begin
      hd = Oblique.haloDepth(diffProblem(fg), Oblique.ImplicitEuler(Oblique.Jacobi()))
      @test hd == (fg isa Oblique.Uncorrected ? 1 : 2)

      serial = cutMesh(2, geom; level = 5)
      Oblique.setBC!(serial, :body, Oblique.FixedValue(500.0))
      ref = Dict{Int64,Float64}()
      let d = solve(serial, fg)
        for c = 1:serial.nCells
          Oblique.isOwned(serial, c) && (ref[Oblique.domainCellId(serial, c)] = d.U[c,1])
        end
      end

      for nR in (2, 3, 4)
        world = Oblique.LoopbackWorld(nR)
        worst = Ref(0.0); nOwned = Ref(0)
        Oblique.lockstep(world) do r
          grid = build(Oblique.LoopbackComm(world, r-1), r-1, nR, hd)
          data = solve(grid, fg)
          for c = 1:grid.nCells
            Oblique.isOwned(grid, c) || continue
            nOwned[] += 1
            worst[]   = max(worst[], abs(data.U[c,1] - ref[Oblique.domainCellId(grid, c)]))
          end
        end
        @test nOwned[] == length(ref)
        @test worst[] === 0.0
      end
     end
    end

    # ... and a halo one layer short is REFUSED rather than silently wrong,
    # which is what 'checkGradientHalo' is for. The refusal names the
    # depth to rebuild with. 'checkHalo = false' exists so that the seam can
    # still be demonstrated, exactly as 'redistribute = false' does for state
    # redistribution -- and it is demonstrated here: the same solve at depth 1
    # does not merely warn, it gives a different answer.
    let nR = 3
      world = Oblique.LoopbackWorld(nR)
      threw = Ref(0); seam = Ref(0.0)
      serial = cutMesh(2, geom; level = 5)
      Oblique.setBC!(serial, :body, Oblique.FixedValue(500.0))
      ref = Dict{Int64,Float64}()
      let d = solve(serial, Oblique.Corrected())
        for c = 1:serial.nCells
          Oblique.isOwned(serial, c) && (ref[Oblique.domainCellId(serial, c)] = d.U[c,1])
        end
      end
      Oblique.lockstep(world) do r
        grid   = build(Oblique.LoopbackComm(world, r-1), r-1, nR, 1)
        scheme = Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 40))
        try
          diffRun(grid, scheme, 5.0; fg = Oblique.Corrected())
        catch
          threw[] += 1
        end
        data = diffRun(grid, scheme, 5.0; fg = Oblique.Corrected(), checkHalo = false)
        for c = 1:grid.nCells
          x = Oblique.cellCentroid(grid, c); data.U[c,1] = 20 + 60*x[1] + 25*x[2]
        end
        Oblique.solve!(data, 25*Oblique.stableTimeStep(data))
        for c = 1:grid.nCells
          Oblique.isOwned(grid, c) || continue
          seam[] = max(seam[], abs(data.U[c,1] - ref[Oblique.domainCellId(grid, c)]))
        end
      end
      @test threw[] == nR              # every rank refuses, collectively
      @test seam[] > 1.0e-9            # and the refusal is not merely cautious
    end
  end

  @testset "which solvers can carry the correction" begin
    # The correction is
    # not a two-point relation, so 'assembleImplicitSystem' and 'sweep!' -- both
    # written face by face over two cells -- cannot express it, while the
    # matrix-free apply carries it for free because it simply calls
    # 'diffusionTerm!'. So a solver that reads the operator through an assembled
    # matrix or a hand-written sweep would converge, quietly, to the answer of
    # the UNCORRECTED system, and nothing else in the run would report it.
    grid = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.30); level = 4)
    Oblique.setBC!(grid, :body, Oblique.FixedValue(300.0))
    run5(sv; fg = Oblique.Uncorrected()) =
      (d = diffRun(grid, Oblique.ImplicitEuler(sv), 5.0; fg = fg); fill!(d.U, 20.0);
       Oblique.solve!(d, 3*Oblique.stableTimeStep(d)); d)

    for sv in (Oblique.DirectLU(), Oblique.BlockLU(), Oblique.GaussSeidel(nSweeps = 20))
      @test Oblique.appliesGivenOperator(sv) === false
      @test_throws ErrorException run5(sv; fg = Oblique.Corrected())
      # ... and the same solver on the same mesh is fine uncorrected
      @test all(isfinite, run5(sv).U)
    end
    for sv in (Oblique.Jacobi(nSweeps = 20), corrSolver(), Oblique.NoPreconditioner())
      @test Oblique.appliesGivenOperator(sv) === true
    end
    @test all(isfinite, run5(Oblique.Jacobi(nSweeps = 20); fg = Oblique.Corrected()).U)

    # WHAT THE CORRECTION COSTS THE SOLVE, and it is the number that decides
    # between the solvers. The assembled two-point forms cannot SOLVE a
    # corrected operator, but they precondition it well: 'BlockLU' and
    # 'GaussSeidel' take ONE BiCGStab iteration for both schemes at levels 4, 5
    # and 6, which is what the assertion below reads.
    #
    # THAT NUMBER IS THE LAST SOLVE'S AND IT FLATTERS THE CORRECTION, as
    # measuring the other one shows. At a steady state every solve
    # starts from the answer and takes one iteration whatever the operator is;
    # the TOTAL over a run is what says how hard the system is, and over 62
    # steps of the annulus it is (levels 4/5/6/7):
    #
    #     uncorrected, BlockLU     62   62   62    62      exactly one per step
    #     corrected,   BlockLU     90  103  129   239      1.5 -> 3.9 per step
    #     uncorrected, GaussSeidel 174 346  835  2896
    #     corrected,   GaussSeidel 175 334  810  3211
    #
    # So the corrected system IS harder, by a factor that grows with
    # refinement, and the one-iteration count is no evidence that a deferred
    # iteration will converge fast. It does, for a better reason, which is the
    # testset below.
    #
    # Unpreconditioned the correction does cost something and this is the honest
    # figure: 15 -> 27 iterations at level 4. It roughly doubles the Krylov work
    # and does not change its kind.
    #
    # A CONTROL, and it is here because the first reading of these numbers was
    # wrong. A diagonal ('Jacobi') preconditioner diverges on this case at level
    # 6 -- which looked like the correction moving weight off the diagonal until
    # the same run UNCORRECTED diverged harder (2.3e30 against 1.3e8). It is the
    # operator's conditioning at 'Fo = 500', not the correction, so no claim is
    # made about it and none is asserted.
    r1, r2 = 0.15, 0.40
    ctr    = [0.5, 0.5]
    ann    = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere(ctr, r1), 1),
                          Oblique.Tagged(Oblique.CSGComplement(Oblique.Sphere(ctr, r2)), 2))
    function solveAnn(pre, fg, L; maxIter = 400)
      g = cutMesh(2, ann; level = L,
                  names = Dict(Int8(1) => :inner, Int8(2) => :outer))
      Oblique.setBC!(g, :inner, Oblique.FixedValue(100.0))
      Oblique.setBC!(g, :outer, Oblique.FixedValue(0.0))
      sv = Oblique.BiCGStab(preconditioner = pre, tol = 1.0e-12, maxIter = maxIter)
      d  = diffRun(g, Oblique.ImplicitEuler(sv), 500.0; fg = fg); fill!(d.U, 50.0)
      Oblique.solve!(d, 20*Oblique.stableTimeStep(d))
      # Owned cells only: a Dirichlet ghost is MIRRORED ('2*T_wall - T_c') and
      # is outside the wall temperatures by construction, so a maximum principle
      # is a statement about the solution and not about the array.
      hi = maximum(d.U[c,1] for c = 1:g.nCells if Oblique.isOwned(g, c))
      lo = minimum(d.U[c,1] for c = 1:g.nCells if Oblique.isOwned(g, c))
      return Oblique.solverIterations(d), hi, lo
    end
    for fg in (Oblique.Uncorrected(), Oblique.Corrected())
      for pre in (Oblique.BlockLU(), Oblique.GaussSeidel(nSweeps = 4))
        for L in (4, 5)
          it, hi, lo = solveAnn(pre, fg, L)
          @test it <= 3
          @test -1.0 <= lo && hi <= 101.0        # and it solved the right system
        end
      end
    end
    # Unpreconditioned, where the cost is visible: more iterations, the same
    # kind of convergence. The count is the LAST step's, i.e. the warm cost per
    # step from a good initial guess -- the first step, started from a uniform
    # field, needs several hundred either way, which is what the raised cap is
    # for and is a statement about BiCGStab on an unpreconditioned parabolic
    # system rather than about the correction.
    itU, = solveAnn(Oblique.NoPreconditioner(), Oblique.Uncorrected(), 4; maxIter = 2000)
    itC, = solveAnn(Oblique.NoPreconditioner(), Oblique.Corrected(),   4; maxIter = 2000)
    @test 0 < itU < itC < 60                     # 15 and 27 measured
  end

  # The first way out: the correction on the RIGHT-HAND SIDE.
  #
  # 'DeferredCorrection' iterates 'x <- x + N^-1 (b - M x)' a fixed number of
  # times, with 'M' the operator's own apply (so the defect is the CORRECTED
  # system's) and 'N' whatever the inner solver makes of it. Nothing in
  # 'diffusionEq.jl' changed for it: the inner solve reads the very operator whose
  # apply carries the correction, and every one of that operator's assembled
  # views -- 'assembleOperator', 'sweep!', 'operatorDiagonal' -- is two-point by
  # construction, so the two-point system is what the inner solver gets without
  # anyone having to hand it one.
  @testset "the correction on the right-hand side" begin
    r1, r2, T1, T2 = 0.15, 0.40, 100.0, 0.0
    ctr  = [0.5, 0.5]
    ann  = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere(ctr, r1), 1),
                        Oblique.Tagged(Oblique.CSGComplement(Oblique.Sphere(ctr, r2)), 2))
    annNames = Dict(Int8(1) => :inner, Int8(2) => :outer)
    Texact(r) = T2 + (T1 - T2) * log(r2/r) / log(r2/r1)

    function annulus(L, fg, solver; steps = 300, Fo = 500.0, start = 0.5*(T1+T2))
      g = cutMesh(2, ann; level = L, names = annNames)
      Oblique.setBC!(g, :inner, Oblique.FixedValue(T1))
      Oblique.setBC!(g, :outer, Oblique.FixedValue(T2))
      d  = diffRun(g, Oblique.ImplicitEuler(solver), Fo; fg = fg); fill!(d.U, start)
      Oblique.solve!(d, steps*Oblique.stableTimeStep(d))
      return g, d
    end
    owned(g) = [c for c = 1:g.nCells if Oblique.isOwned(g, c)]
    worstDiff(g, a, b) = maximum(abs(a.U[c,1] - b.U[c,1]) for c in owned(g))

    # A refusal is refused: the count is what keeps this out of the reduction
    # business (see below), so zero of them is not a degenerate case but a
    # spelling mistake.
    @test_throws ErrorException Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 0)

    @testset "an operator with nothing to correct" begin
      # THE SANITY GATE, and it is the one that says the outer loop is right
      # independently of anything the correction does. Wrapped around an
      # UNCORRECTED operator the iteration is defect correction of a system
      # whose defect one exact pass removes entirely, so it must reproduce the
      # solver it wraps -- to round-off and not to the bit, because
      # 'x0 + M^-1(b - M x0)' and 'M^-1 b' are the same number only in exact
      # arithmetic. 1.8e-13 out of a range of 100, measured, and the same at
      # one pass and at two.
      _, dRef = annulus(6, Oblique.Uncorrected(), Oblique.DirectLU())
      for p = 1:2
        g, d = annulus(6, Oblique.Uncorrected(),
                          Oblique.DeferredCorrection(Oblique.DirectLU(); passes = p))
        @test worstDiff(g, d, dRef) / (T1 - T2) < 1.0e-14
      end
    end

    @testset "the refusal is lifted, and only deliberately" begin
      g = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.30); level = 4)
      Oblique.setBC!(g, :body, Oblique.FixedValue(300.0))
      run3(sv) = (d = diffRun(g, Oblique.ImplicitEuler(sv), 5.0; fg = Oblique.Corrected());
                  fill!(d.U, 20.0); Oblique.solve!(d, 3*Oblique.stableTimeStep(d)); d)

      for sv in (Oblique.DirectLU(), Oblique.BlockLU(), Oblique.GaussSeidel(nSweeps = 20))
        # the bare solver: still refused, for the reason it always was
        @test_throws ErrorException run3(sv)
        # the same object wrapped: accepted, because the defect it is now
        # answering is measured with the operator's own apply
        w = Oblique.DeferredCorrection(sv; passes = 2)
        @test Oblique.appliesGivenOperator(w) === true
        @test all(isfinite, run3(w).U)
      end

      # ...and the second way out: the
      # factorising solvers may be asked for the WIDE system instead, and then
      # what they assemble IS the operator, so there is nothing to approximate
      # and nothing to defer.
      for sv in (Oblique.DirectLU(wide = true), Oblique.BlockLU(wide = true))
        @test Oblique.appliesGivenOperator(sv) === true
        @test Oblique.assemblesWideSystem(sv) === true
        @test all(isfinite, run3(sv).U)
      end

      # 'GaussSeidel' has no such keyword and must not grow one: 'sweep!'
      # writes the interior face loop out by hand in order to read values
      # updated earlier in the same sweep, which is two-point by construction.
      @test Oblique.assemblesWideSystem(Oblique.GaussSeidel(nSweeps = 20)) === false
      @test_throws MethodError Oblique.GaussSeidel(nSweeps = 20, wide = true)

      # An operator is not obliged to have a wide form, and one that has not
      # said so is asked rather than assumed: the default raises.
      @test Oblique.assemblesWideSystem(Oblique.DirectLU()) === false
      @test Oblique.appliesGivenOperator(Oblique.DirectLU()) === false
    end

    @testset "a wide inner solver has nothing to defer" begin
      # THE ONE COMBINATION THAT IS REFUSED rather than merely pointless.
      # 'DeferredCorrection' iterates 'x <- x + N^-1(b - Mx)' with the inner
      # solver supplying 'N'. A wide inner solver makes 'N' equal to 'M', so
      # the first pass is exact and every pass after it spends a whole
      # substitution on a round-off defect -- and the cross-check that is the
      # reason the two assemblies are separate functions disappears
      # with it, the deferred route and the wide route having become one route.
      for sv in (Oblique.DirectLU(wide = true), Oblique.BlockLU(wide = true))
        @test_throws ErrorException Oblique.DeferredCorrection(sv; passes = 2)
      end

      # It is the WIDTH that is refused and not the solver: the same two
      # unwidened, and a matrix-free inner solver, are all still legal --
      # 'Jacobi' at a fixed sweep count is an approximate inverse, which is
      # exactly what an 'N' is meant to be, and 'mpi_worker.jl' uses one.
      for sv in (Oblique.DirectLU(), Oblique.BlockLU(), Oblique.GaussSeidel(nSweeps = 20),
                 Oblique.Jacobi(nSweeps = 20), Oblique.NoPreconditioner())
        @test Oblique.DeferredCorrection(sv; passes = 2) isa Oblique.LinearSolver
      end
    end

    @testset "the keyword is the wide row, and it costs nothing where there is none" begin
      # Three things have to hold for the keyword to
      # be the same thing the measurement measured.
      #
      # It reaches the corrected answer: the matrix-free solve of the same
      # equations, through the whole time loop, at round-off.
      steps, Fo, start = 20, 5.0, 50.0
      _, dRef = annulus(6, Oblique.Corrected(),
                           Oblique.BiCGStab(preconditioner = Oblique.BlockLU(),
                                        tol = 1.0e-14, maxIter = 2000);
                           steps = steps, Fo = Fo, start = start)
      gW, dW = annulus(6, Oblique.Corrected(), Oblique.DirectLU(wide = true);
                          steps = steps, Fo = Fo, start = start)
      @test worstDiff(gW, dW, dRef) / (T1 - T2) < 1.0e-12              # 7.4e-15

      # It costs nothing where there is no correction, and EXACTLY nothing:
      # 'assembleWideSystem' widens no face where 'computesGradient' is false,
      # so on an uncorrected operator the wide solver assembles the two-point
      # matrix itself and the two runs are bit-identical rather than close.
      _, dN = annulus(5, Oblique.Uncorrected(), Oblique.DirectLU();
                         steps = steps, Fo = Fo, start = start)
      gO, dO = annulus(5, Oblique.Uncorrected(), Oblique.DirectLU(wide = true);
                          steps = steps, Fo = Fo, start = start)
      @test all(dO.U[c,1] === dN.U[c,1] for c = 1:gO.nCells)

      # And it serves as a PRECONDITIONER too, where it is the whole operator
      # rather than an approximation of it -- so BiCGStab converges in one
      # iteration and the answer does not move.
      gP, dP = annulus(6, Oblique.Corrected(),
                          Oblique.BiCGStab(preconditioner = Oblique.BlockLU(wide = true),
                                       tol = 1.0e-14, maxIter = 2000);
                          steps = steps, Fo = Fo, start = start)
      @test worstDiff(gP, dP, dRef) / (T1 - T2) < 1.0e-12
      @test dP.data.cache.operator.totalIterations < dRef.data.cache.operator.totalIterations
    end

    @testset "the same steady state as the matrix-free solve" begin
      # THE GATE. 'BiCGStab' applying the corrected operator converges to the
      # wide system without forming it; the deferred iteration converges
      # to the same one from the other side, so the two forms verify each
      # other, and the assembled wide system below is the third.
      # 1.4e-14 out of a range of 100, measured.
      #
      # AND IT HOLDS AT ONE PASS, which is the finding here and not a
      # detail of the tolerance. The outer loop and the TIME loop are the same
      # iteration: an implicit step starts from the previous solution and its
      # right-hand side is that solution, so at a fixed point of the composed
      # iteration 'b = x' and 'x = x + N^-1(x - M x)' gives 'M x = x', i.e.
      # 'dt*A x = 0' -- the corrected operator's own steady state, whatever the
      # pass count is. So a steady solve pays nothing for the correction beyond
      # one apply per step, and the count buys the TRANSIENT (below).
      gK = cutMesh(2, ann; level = 6, names = annNames)
      Oblique.setBC!(gK, :inner, Oblique.FixedValue(T1))
      Oblique.setBC!(gK, :outer, Oblique.FixedValue(T2))
      dK  = diffRun(gK, Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.BlockLU(),
                    tol = 1.0e-14, maxIter = 2000)), 500.0; fg = Oblique.Corrected())
      fill!(dK.U, 0.5*(T1 + T2))
      Oblique.solve!(dK, 300*Oblique.stableTimeStep(dK))

      for p in (1, 2, 4)
        s = Oblique.DeferredCorrection(Oblique.DirectLU(); passes = p)
        g, d = annulus(6, Oblique.Corrected(), s)
        @test worstDiff(g, d, dK) / (T1 - T2) < 1.0e-15
        # ... and it IS a steady state: one more step moves nothing, and the
        # defect the last pass was handed is what says so from inside.
        Uold = copy(d.U)
        Oblique.solve!(d, d.t + Oblique.stableTimeStep(d))
        @test maximum(abs, d.U .- Uold) / (T1 - T2) < 1.0e-10
        # ...and at more than one pass the defect ENTERING the last pass says it
        # from inside, having fallen eleven orders since the first. At one pass
        # the two numbers are the same reading by construction, which is why
        # this is not asserted there.
        c = d.data.cache.solver
        p > 1 && @test c.defect < 1.0e-6 * c.defect0
      end
    end

    @testset "the order, reached with an assembled solver" begin
      # The face-gradient gate again, this time through 'DirectLU' -- the solver
      # that cannot serve the corrected system without the wide rows. The
      # numbers are the annulus's corrected column reproduced exactly, which is the
      # sharpest form of "the two paths solve one system":
      #
      #   solution   0.4471  0.1171  0.02788   ratios 3.82 4.20
      #   wall flux  0.378%  0.102%  0.0274%   ratios 3.69 3.74
      qExact = 2pi * model().lambda * (T1 - T2) / log(r2/r1)
      es = Float64[]; qs = Float64[]
      for L = 5:7
        g, d = annulus(L, Oblique.Corrected(),
                          Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 2))
        err, V = 0.0, 0.0
        for c in owned(g)
          x = Oblique.cellCentroid(g, c); v = Oblique.cellVolume(g, c)
          err += abs(d.U[c,1] - Texact(hypot(x[1]-ctr[1], x[2]-ctr[2]))) * v
          V   += v
        end
        push!(es, err / V)
        gr = g.boundaryGroup[:inner]
        push!(qs, abs(abs(sum(Oblique.faceConductance(model(), g, gr.bface[ib]) *
                (d.U[gr.gcell[ib],1] - d.U[gr.bcell[ib],1]) * model().rhoCapacity
                for ib = 1:gr.nf)) - qExact) / qExact)
      end
      for i = 2:3
        @test es[i-1] / es[i] > 3.4                 # second order, not first
        @test qs[i-1] / qs[i] > 3.4
      end
      @test qs[end] < 0.005
    end

    @testset "what the pass count buys is the transient" begin
      # The steady state above is exact at one pass; a TRANSIENT is not, and
      # this is the cost of a fixed count stated as a number rather than as a
      # caveat. Twenty steps at 'Fo = 5' from a uniform field, against the
      # matrix-free solve of the same equations:
      #
      #     passes  1        2        3        5
      #             2.3e-2   6.8e-3   1.4e-3   7.2e-5     out of a range of 100
      #
      # Monotone, and about a factor of three per pass -- which is the
      # iteration's own convergence factor, measured directly below.
      ref = nothing; prev = Inf
      for solver in (Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-14,
                                  maxIter = 2000),
                     Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 1),
                     Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 2),
                     Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 3))
        g, d = annulus(6, Oblique.Corrected(), solver; steps = 20, Fo = 5.0,
                          start = 50.0)
        if ref === nothing
          ref = d
        else
          e = worstDiff(g, d, ref)
          @test e < prev                   # every pass is worth something
          prev = e
        end
      end
      @test prev < 5.0e-3                  # 1.4e-3 measured, out of 100
    end

    @testset "a wide row is the same discrete equations" begin
      # THE GATE the wide rows exist for. 'M x = b + C x' has as its fixed point exactly
      # '(M - C) x = b' -- 'C' being linear in the field -- so the deferred form
      # iterated to convergence and a single solve of the WIDE matrix are two
      # routes to one discrete answer, and each checks the other. That is a
      # verification neither has alone, and it is the same kind the octree's
      # acceptance test was: a second construction, not a finer mesh.
      #
      # The two assemblies are deliberately separate functions. A wide
      # 'assembleImplicitSystem' would not improve the deferred path, it would
      # ERASE it -- 'N' would become 'M' and one pass would be exact, leaving
      # nothing for the other route to be.
      g   = cutMesh(2, ann; level = 6, names = annNames)
      Oblique.setBC!(g, :inner, Oblique.FixedValue(T1))
      Oblique.setBC!(g, :outer, Oblique.FixedValue(T2))
      problem = diffProblem(Oblique.Corrected())
      d   = diffRun(g, Oblique.ImplicitEuler(Oblique.DirectLU()), 5.0; fg = Oblique.Corrected())
      fill!(d.U, 0.5*(T1 + T2))
      ws  = d.data.ws
      dt  = Oblique.stableTimeStep(d)
      nc  = g.nCells

      op  = Oblique.DiffusionOperator(problem, Oblique.SerialExec(), g, 1.0, dt)
      b   = zeros(nc)
      Oblique.implicitRhs!(b, op, d.U, 1)

      A, _ = Oblique.assembleWideSystem(problem, g, 1.0, dt)
      xw   = A \ b

      # The same right-hand side through the other route, iterated until the
      # defect stops moving rather than to a chosen pass count.
      xd = copy(d.U[:,1])
      dc = Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 40)
      Oblique.solve!(xd, dc, Oblique.init(dc), op, b, ws)

      rows  = [c for c in Oblique.rowsOf(op)]
      worst = maximum(abs(xw[c] - xd[c]) for c in rows)
      range = maximum(xw[c] for c in rows) - minimum(xw[c] for c in rows)
      @test range > 1.0                          # the solve is not a uniform field
      @test worst / range < 1.0e-10              # 1e-13 measured

      # And the wide matrix IS the operator: 'A*x' has to reproduce the
      # matrix-free apply on every owned row, which is the sharper statement
      # because it needs no solve at all.
      y = zeros(nc); x = [T1 + sin(7.0*c) for c = 1:nc]
      Oblique.applyOperator!(y, x, op, ws)
      Ax = A * x
      ow = maximum(abs(Ax[c] - y[c]) for c in rows if Oblique.isOwned(g, c))
      @test ow < 1.0e-9                          # 5e-13 measured, on values of 100

      # A wide row names the union of its faces' stencils, not its face
      # neighbours: about three times the entries on this mesh. That is the
      # DENSE form, which the hybrid then gives back wherever the
      # correction is zero; 'A' above is the hybrid, and the two are the same
      # matrix.
      Au, _ = Oblique.assembleImplicitSystem(problem, g, 1.0, dt)
      Ad, _ = Oblique.assembleWideSystem(problem, g, 1.0, dt; hybrid = false)
      @test nnz(Ad) > 2.5 * nnz(Au)
      @test A == Ad
      @test nnz(A) < 0.5 * nnz(Ad)
    end

    @testset "a row widens only where the correction exists" begin
      # The hybrid. The correction is exactly zero on an orthogonal face, so a
      # wide row there names the union of two stencils in order to multiply
      # every one of them by zero -- which the dense form measures and this drops. The
      # test is the geometry's own answer and not a tolerance, so the hybrid is
      # the same MATRIX entry for entry and the only thing that changes is how
      # much of it is stored.
      #
      # 'faceGradientGeometry' had to say so reliably first. It computed the
      # correction direction as 'n - d*w', which on an axis-aligned face is
      # '1 - d*(1/d)' and lands on zero only for some meshes: measured at 100%
      # of the faces of a box at the origin and 58% of one at [0.17, 2.9]. The
      # scaled tangential residual '(d.n * n - d) * w' is the same number one
      # expression apart and cancels exactly wherever the geometry is
      # orthogonal, which is what makes the row below a statement about the
      # mesh rather than about its coordinates.
      T0 = 300.0
      function sysOf(g)
        for k in keys(g.boundaryGroup)
          Oblique.setBC!(g, k, Oblique.FixedValue(T0))
        end
        dt  = 1.0e-3
        Au, _ = Oblique.assembleImplicitSystem(diffProblem(), g, 1.0, dt)
        Ad, _ = Oblique.assembleWideSystem(diffProblem(Oblique.Corrected()), g, 1.0, dt; hybrid = false)
        Ah, _ = Oblique.assembleWideSystem(diffProblem(Oblique.Corrected()), g, 1.0, dt; hybrid = true)
        return Au, Ad, Ah
      end

      # A boxed mesh has no non-orthogonal face anywhere, so the hybrid row IS
      # the two-point row -- the same sparsity PATTERN, not merely as many
      # entries. Its values are the two-point ones to round-off and not always
      # to the bit, 'faceGradient''s '1/(d.n)' and 'faceConductance''s
      # '1/faceDistance' being two spellings of one number.
      for (name, g) in
          (("CartesianGrid 2D",       Oblique.CartesianGrid([12,10], [0.0,0.0], [1.0,1.0])),
           ("CartesianGrid, odd box", Oblique.CartesianGrid([13,11], [-0.3,0.17], [1.7,2.9])),
           ("CartesianGrid 3D",       Oblique.CartesianGrid([7,6,5], [0.0,0.0,0.0], [1.0,1.0,1.0])),
           ("OctreeGrid uniform",     Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3)))
        Au, Ad, Ah = sysOf(g)
        @test Ah == Ad                                   # the same matrix
        @test nnz(Ad) > 2.5 * nnz(Au)                    # the dense form is dense
        @test Ah.colptr == Au.colptr                     # ...and the hybrid is not
        @test Ah.rowval == Au.rowval
        @test maximum(abs, Ah - Au) < 1.0e-12 * maximum(abs, Au)
      end

      # Where the correction is real the row widens, and only there.
      refined = Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3, maxLevel = 5,
                               refine = (x, l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.09)
      for (name, g) in (("refined octree", refined),
                        ("cut annulus",    cutMesh(2, ann; level = 5, names = annNames)))
        Au, Ad, Ah = sysOf(g)
        @test Ah == Ad
        @test nnz(Au) < nnz(Ah) < nnz(Ad)
        @test nnz(Ah) < 0.6 * nnz(Ad)      # 39% and 40% measured
      end

      # And the warning that comes with it, as a number: on a mesh where no
      # face is orthogonal the hybrid IS the dense form, so it saves nothing
      # and costs one test per face.
      let
        nx, ny = 10, 6
        vc = zeros(nx+1, ny+1, 2)
        for i in 1:nx+1, j in 1:ny+1
          vc[i,j,1] = (i-1)/nx + 0.6*sin(3.0*(j-1)/ny)/nx
          vc[i,j,2] = (j-1)/ny * 0.5
        end
        Au, Ad, Ah = sysOf(Oblique.UnstructGrid(vc))
        @test Ah == Ad
        @test nnz(Ah) == nnz(Ad)
      end

      # The apply is what the matrix has to reproduce, and it is untouched by
      # the hybrid: 'diffusionTerm!' computes the same exactly-zero correction
      # on the faces whose entries are no longer stored.
      let
        g = cutMesh(2, ann; level = 5, names = annNames)
        Oblique.setBC!(g, :inner, Oblique.FixedValue(T1))
        Oblique.setBC!(g, :outer, Oblique.FixedValue(T2))
        pc  = diffProblem(Oblique.Corrected())
        d   = diffRun(g, Oblique.ImplicitEuler(Oblique.BiCGStab()), 5.0; fg = Oblique.Corrected())
        dt  = Oblique.stableTimeStep(d)
        op  = Oblique.DiffusionOperator(pc, Oblique.SerialExec(), g, 1.0, dt)
        Ah, _ = Oblique.assembleWideSystem(pc, g, 1.0, dt)
        x = [T1 + sin(5.0*c) for c = 1:g.nCells]
        y = zeros(g.nCells)
        Oblique.applyOperator!(y, x, op, d.data.ws)
        Ax   = Ah * x
        rows = [c for c in Oblique.rowsOf(op) if Oblique.isOwned(g, c)]
        @test maximum(abs(Ax[c] - y[c]) for c in rows) < 1.0e-9
      end
    end

    @testset "three routes to one answer, and what each of them costs" begin
      # The comparison the wide rows exist to make. The corrected system is reachable
      # three ways -- matrix-free, as a defect iteration around the two-point
      # matrix, and as one solve of the WIDE matrix -- and on a TRANSIENT they
      # do not give one answer. The first and third carry the correction
      # outright; the second is only ever as exact as its pass count.
      #
      # What a step costs is one number: how many times it applies the
      # CORRECTED operator, which rebuilds a cell gradient over the whole mesh.
      # BiCGStab applies it twice an iteration, the deferred form once a pass,
      # and the wide row NEVER -- the gradient's weights are in the matrix, so
      # they are computed once at assembly instead of once a step. Measured on
      # this mesh (2388 rows): a corrected apply is 0.286 ms, a two-point
      # substitution 0.074 and a hybrid one 0.095, and every route below is
      # those two numbers times its own counts.
      #
      #   route                          per step   setup    departure
      #   matrix-free BiCGStab/BlockLU   4.464 ms   9.9 ms   reference
      #   deferred DirectLU, 1 pass      0.385      4.8      2.3e-4
      #   deferred DirectLU, 2 passes    0.759      5.0      6.8e-5
      #   wide, one solve                0.107      8.9      7.4e-15
      #   two-point DirectLU             0.083      4.8      2.0e-2  (uncorrected)
      #
      # So the wide row is 3.6 times cheaper than the cheapest corrected
      # alternative and 1.29x the uncorrected solve, and it pays its extra
      # setup back in fifteen steps. The clock is recorded here rather than
      # asserted; what the testset checks is the last column, and the sparsity
      # the middle two follow from. The wide row is spelled
      # ''DirectLU(wide = true)'' -- this measurement is what decided to offer
      # it, and it was taken with a stand-in solver in this file before the
      # keyword existed.
      steps, Fo, start = 20, 5.0, 50.0
      _, dRef = annulus(6, Oblique.Corrected(),
                           Oblique.BiCGStab(preconditioner = Oblique.BlockLU(),
                                        tol = 1.0e-14, maxIter = 2000);
                           steps = steps, Fo = Fo, start = start)
      departure = Dict{String,Float64}()
      for (name, sv) in ("wide"       => Oblique.DirectLU(wide = true),
                         "deferred 1" => Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 1),
                         "deferred 2" => Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 2))
        g, d = annulus(6, Oblique.Corrected(), sv; steps = steps, Fo = Fo, start = start)
        departure[name] = worstDiff(g, d, dRef) / (T1 - T2)
      end

      # The wide solve reaches the matrix-free answer at round-off, through the
      # whole time loop rather than on one right-hand side -- which is what
      # the matrix-level gate cannot say. A fixed pass count does not,
      # and the gap is ten orders wide.
      @test departure["wide"] < 1.0e-12                                 # 7.4e-15
      @test departure["deferred 2"] < departure["deferred 1"]
      @test departure["deferred 1"] > 1.0e-6                            # 2.3e-4
      @test departure["deferred 2"] > 1.0e3 * departure["wide"]         # 6.8e-5

      # ...and the deferred form's LIMIT is the wide solve's answer, which is
      # what says the two are the same discrete equations rather than merely
      # close. The matrix-level gate holds that on one right-hand side; this
      # gates it through twenty steps of the time loop, where the defect is
      # carried forward.
      #
      #   passes   1       2       4       8       12      16      20
      #   2D L6    2.3e-4  6.8e-5  3.2e-6  8.2e-9  2.1e-11 5.3e-14 4.0e-16
      #   3D L5    4.4e-4  7.9e-5  1.9e-6  1.2e-9  1.1e-12
      #
      # -- so reaching the wide row's own departure takes twenty passes in 2D
      # and fifteen in 3D, at seventy and ten times its cost a step.
      gL, dL = annulus(6, Oblique.Corrected(),
                          Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 20);
                          steps = steps, Fo = Fo, start = start)
      @test worstDiff(gL, dL, dRef) / (T1 - T2) < 1.0e-13                # 4.0e-16

      # WHICH route to prefer is answered differently in 2D and 3D, and the
      # reason needs no clock: the hybrid widens the rows at a SURFACE while
      # the mesh is a VOLUME, so its premium over the two-point matrix falls
      # like h, and a substitution is what every route pays per step.
      #
      #   2D  L4    L5    L6    L7        3D  L3    L4    L5
      #   nnz 1.76  1.47  1.29  1.16      nnz 2.99  2.83  2.27
      #   LU  1.79  1.42  1.30  1.16      LU  3.53  3.68  2.90
      #
      # In 2D the premium is nearly gone by level 7 and the wide row is the
      # fastest route there is. In 3D a wide substitution costs more than the
      # apply it would replace -- 12.7 ms against 2.7 at level 5 -- so the
      # deferred form at a small pass count is cheaper per step there.
      function widening(D, geom, L)
        g = cutMesh(D, geom; level = L, names = annNames)
        for k in keys(g.boundaryGroup)
          Oblique.setBC!(g, k, Oblique.FixedValue(T1))
        end
        Au, _ = Oblique.assembleImplicitSystem(diffProblem(), g, 1.0, 1.0e-3)
        Ah, _ = Oblique.assembleWideSystem(diffProblem(Oblique.Corrected()), g, 1.0, 1.0e-3)
        Fu, Fh = lu(Au), lu(Ah)
        return (nnz(Ah) / nnz(Au),
                (nnz(Fh.L) + nnz(Fh.U)) / (nnz(Fu.L) + nnz(Fu.U)))
      end

      w2 = [widening(2, ann, L) for L = 4:6]
      @test w2[1][1] > w2[2][1] > w2[3][1]       # the premium falls with refinement
      @test w2[3][1] < 1.35                      # 1.29 measured
      @test w2[3][2] < 1.40                      # and the factorisation follows it

      ctr3 = [0.5, 0.5, 0.5]
      sh3  = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere(ctr3, r1), 1),
                          Oblique.Tagged(Oblique.CSGComplement(Oblique.Sphere(ctr3, r2)), 2))
      w3 = widening(3, sh3, 4)
      @test w3[1] > 2.0                          # 2.83 measured
      @test w3[2] > 2.5                          # 3.68, and this is the verdict
    end

    @testset "a sliver does not slow the outer iteration" begin
      # Diffusion's headline property on cut cells -- 'ImplicitEuler' is to a
      # parabolic sliver what state redistribution is to a hyperbolic one --
      # became a claim about the INNER solve with the correction, which asks for
      # it to be measured rather than assumed. This is that measurement, and it
      # holds: the outer iteration's own convergence factor stays well below one
      # while 'minFraction' falls by a factor of 150.
      #
      #   level      4         5         6         7
      #   minFrac    9.1e-3    5.1e-3    2.4e-3    6.2e-5
      #   factor     0.368     0.356     0.361     0.557
      #
      # Level 7 has eight slivers at 6.2e-5 whose fluid centroid falls outside
      # their box; their values live at the box centroid, which put the factor
      # up from 0.416.
      # The factor is read from one cold step, as the ratio of the defect
      # entering pass 6 to the defect entering pass 5 -- i.e. after the first
      # pass's large drop, where the asymptotic rate lives.
      for L = 4:7
        s5 = Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 5)
        s6 = Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 6)
        g, d5 = annulus(L, Oblique.Corrected(), s5; steps = 1)
        _, d6 = annulus(L, Oblique.Corrected(), s6; steps = 1)
        c5, c6 = d5.data.cache.solver, d6.data.cache.solver
        @test Oblique.cutReport(g.cut).minFraction < 1.0e-2
        @test 0.2 < c6.defect / c5.defect < 0.6
        @test c5.defect < 1.0e-3 * c5.defect0      # and the first passes work
      end
    end

    @testset "the inner solver sets the rate, not the answer" begin
      # The iteration's fixed point is 'M x = b' for the M the APPLY applies,
      # for any nonsingular N -- so the inner solver is a preconditioner in
      # everything but name. This measures both halves of that, and the second
      # half is stronger than it was first written: an earlier version of this
      # testset asserted that a WEAK inner solver would land visibly short of
      # the answer, and its own run said otherwise (1.4e-16, not the 1e-6 it
      # was told to exceed). The reason is the finding above -- at a steady
      # state the outer loop and the time loop compose, so the inner solver
      # cannot set the answer even when it is bad at its own job.
      #
      # HOW FAR ONE PASS GETS, on the other hand, spans fourteen orders. Cold
      # start, level 6, two passes, as a fraction of the defect it began with:
      #
      #   BiCGStab/BlockLU  1.8e-14     Jacobi(5)       5.5e-2
      #   DirectLU/BlockLU  1.3e-3      Jacobi(30)      4.3e-1
      #                                 GaussSeidel(5)  8.4e-1
      #
      # 'Jacobi(30)' is worse than 'Jacobi(5)', which is not a typo: it is
      # DIVERGING on its own correction equation, the same 'Fo = 500'
      # conditioning the control in "which solvers can carry the correction"
      # found. It still reaches the right steady state.
      gK = cutMesh(2, ann; level = 6, names = annNames)
      Oblique.setBC!(gK, :inner, Oblique.FixedValue(T1))
      Oblique.setBC!(gK, :outer, Oblique.FixedValue(T2))
      dK  = diffRun(gK, Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.BlockLU(),
                    tol = 1.0e-14, maxIter = 2000)), 500.0; fg = Oblique.Corrected())
      fill!(dK.U, 0.5*(T1 + T2))
      Oblique.solve!(dK, 300*Oblique.stableTimeStep(dK))

      inners() = (Oblique.DirectLU(), Oblique.BlockLU(),
                  Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-13),
                  Oblique.Jacobi(nSweeps = 5), Oblique.Jacobi(nSweeps = 30),
                  Oblique.GaussSeidel(nSweeps = 5))

      # THE ANSWER: every one of them, however good or bad, lands on the
      # matrix-free steady state.
      for inner in inners()
        s = Oblique.DeferredCorrection(inner; passes = 2)
        g, d = annulus(6, Oblique.Corrected(), s)
        @test worstDiff(g, d, dK) / (T1 - T2) < 1.0e-12
        @test Oblique.solverIterations(s) == 2
      end

      # THE RATE: the same six on one cold step, where they are not alike at
      # all. Asserted as a SPREAD rather than per solver, so it says the thing
      # that matters without being a tripwire on any one of them.
      ratios = Float64[]
      for inner in inners()
        s = Oblique.DeferredCorrection(inner; passes = 2)
        _, d = annulus(6, Oblique.Corrected(), s; steps = 1)
        c = d.data.cache.solver
        push!(ratios, c.defect / c.defect0)
      end
      @test minimum(ratios) < 1.0e-10          # 1.8e-14: one pass is enough
      @test maximum(ratios) > 0.1              # 8.4e-1: one pass is nothing
      @test maximum(ratios) / minimum(ratios) > 1.0e10
    end

    @testset "decomposed, bit for bit" begin
      # 'Jacobi' at a fixed sweep count inside a fixed number of outer passes:
      # no convergence test anywhere in the path, so the answer is not merely
      # close. The two norms the outer loop records are collectives, but they
      # are 'MaxNorm' (exact on any rank count) and nothing branches on them --
      # which is the whole reason the iteration takes a COUNT and not a
      # tolerance, and the reason they are diagnostics rather than a test.
      geom = Oblique.Sphere([0.5, 0.5], 0.28)
      mkSolver() = Oblique.DeferredCorrection(Oblique.Jacobi(nSweeps = 40); passes = 2)
      function solveD(grid)
        d = diffRun(grid, Oblique.ImplicitEuler(mkSolver()), 5.0; fg = Oblique.Corrected())
        for c = 1:grid.nCells
          x = Oblique.cellCentroid(grid, c); d.U[c,1] = 20 + 60*x[1] + 25*x[2]
        end
        Oblique.solve!(d, 25*Oblique.stableTimeStep(d))
        return d
      end

      serial = cutMesh(2, geom; level = 5)
      Oblique.setBC!(serial, :body, Oblique.FixedValue(500.0))
      ref = Dict{Int64,Float64}()
      let d = solveD(serial)
        for c = 1:serial.nCells
          Oblique.isOwned(serial, c) && (ref[Oblique.domainCellId(serial, c)] = d.U[c,1])
        end
      end

      for nR in (2, 3, 4)
        world = Oblique.LoopbackWorld(nR)
        worst = Ref(0.0); nOwned = Ref(0)
        Oblique.lockstep(world) do r
          tree = Oblique.OctreeGrid(unitBox2...; level = 5)
          grid = Oblique.partitionedOctreeGrid(tree, Oblique.mortonPartition(tree, nR), r-1;
                                           haloDepth = 2,
                                           comm = Oblique.LoopbackComm(world, r-1),
                                           nRanks = nR)
          Oblique.embedBoundary!(grid, geom; names = :body, redistribute = false)
          for s in (:left, :right, :top, :bottom); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
          Oblique.setBC!(grid, :body, Oblique.FixedValue(500.0))
          d = solveD(grid)
          for c = 1:grid.nCells
            Oblique.isOwned(grid, c) || continue
            nOwned[] += 1
            worst[]   = max(worst[], abs(d.U[c,1] - ref[Oblique.domainCellId(grid, c)]))
          end
        end
        @test nOwned[] == length(ref)
        @test worst[] === 0.0
      end
    end
  end

  @testset "a covered cell is not two ranks' unknown" begin
    # The one thing only diffusion could find, because it is the only
    # equation here with an implicit scheme and so the only one that states a
    # linear SYSTEM. A covered cell is a 'GHOST' and looks like an
    # ordinary boundary slot, but it is a LEAF of the tree owned by one rank and
    # still in the halo index lists, so its value ARRIVES BY EXCHANGE -- and an
    # equation stated for it on any other rank is one the next 'applyOperator!'
    # overwrites, a row whose residual can never reach zero.
    #
    # It hid because nothing reads a covered cell: every face of one has an
    # aperture of exactly zero, so the solution was right and 'Jacobi' at a fixed
    # sweep count matched serial bit for bit. Only a solver that measures its own
    # residual could tell. Hence both halves below.
    geom = Oblique.Sphere([0.52, 0.31], 0.16)
    function build(comm, rank, nR)
      tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4)
      grid = Oblique.partitionedOctreeGrid(tree, Oblique.mortonPartition(tree, nR), rank;
                                       haloDepth = 1, comm = comm, nRanks = nR)
      Oblique.embedBoundary!(grid, geom; names = :body, redistribute = false)
      for sname in (:left, :right, :top, :bottom)
        Oblique.setBC!(grid, sname, Oblique.Zerograd())
      end
      Oblique.setBC!(grid, :body, Oblique.FixedValue(300.0))
      return grid
    end

    for nR in (3, 4)
      world = Oblique.LoopbackWorld(nR)
      claimed = Ref(0); iters = Ref(0)
      Oblique.lockstep(world) do r
        grid  = build(Oblique.LoopbackComm(world, r-1), r-1, nR)
        integ = diffRun(grid, Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.BlockLU(),
                                                             tol = 1.0e-12)), 8.0)
        fill!(integ.U, 20.0)
        dt = Oblique.stableTimeStep(integ)
        op = Oblique.DiffusionOperator(diffProblem(), Oblique.SerialExec(), grid, 1.0, dt)
        # no rank states an equation for a covered leaf it does not own
        claimed[] += count(c -> Oblique.isCoveredCell(grid.cut, c) &&
                                !Oblique.isOwnedCovered(grid.cut, c),
                           Oblique.rowsOf(op))
        # ... and the solver, which measures its own residual, converges
        Oblique.solve!(integ, 4*dt)
        r == 1 && (iters[] = Oblique.solverIterations(integ))
      end
      @test claimed[] == 0
      @test 0 < iters[] < 60                 # 13 measured; 500 is the give-up
    end
  end

  @testset "what a buried face and a covered cell do" begin
    # Nothing, and the two reasons are different. A face between a covered cell
    # and a live one has an aperture of exactly zero, so its conductance is
    # exactly zero whatever its distance; a covered cell is GHOST and never
    # enters the operator at all. Both matter because a driver that left the
    # inside of the body at whatever it was initialised with must still get an
    # answer out of the fluid.
    grid = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.31); level = 5)
    Oblique.setBC!(grid, :body, Oblique.FixedValue(300.0))
    data = diffRun(grid, Oblique.ImplicitEuler(Oblique.DirectLU()), 5.0)
    fill!(data.U, 20.0)
    for c = 1:grid.nCells
      Oblique.isCoveredCell(grid.cut, c) && (data.U[c,1] = -1.0e6)
    end

    # A face with a covered cell on ONE side is a face of a cut cell too, so it
    # was clipped, and every one of its corners is a vertex of the covered cell
    # and therefore inside: the aperture is exactly zero and so is the
    # conductance, whatever the distance. A face with a covered cell on BOTH
    # sides was never clipped at all -- neither cell is CUT, so nothing asked --
    # and still reports the mesh's own area; that is not a leak, because both of
    # its cells are GHOST and the operator never visits either.
    nBuried, nDeep = 0, 0
    for f = 1:grid.nFaces
      Oblique.isWallFace(grid, f) && continue
      l, r = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
      cl, cr = Oblique.isCoveredCell(grid.cut, l), Oblique.isCoveredCell(grid.cut, r)
      (cl || cr) || continue
      if cl && cr
        nDeep += 1
      elseif Oblique.isNotGhost(grid, cl ? r : l)
        nBuried += 1
        @test Oblique.faceArea(grid, f) === 0.0
        @test Oblique.faceConductance(model(), grid, f) === 0.0
      end
    end
    @test nBuried > 0                        # 72 at this level
    @test nDeep   > 0
    @test all(Oblique.isGhost(grid, c) for c = 1:grid.nCells
              if Oblique.isCoveredCell(grid.cut, c))

    Oblique.solve!(data, 20*Oblique.stableTimeStep(data))
    @test all(20.0 - 1.0e-9 <= data.U[c,1] <= 300.0 + 1.0e-9
              for c = 1:grid.nCells if Oblique.isOwned(grid, c))
  end

  @testset "a wall face's distance is what the geometry says" begin
    # 'faceDistance' doubles the wall distance because a ghost is MIRRORED here,
    # which is the convention 'FixedValue''s '2*T_wall - T_c' assumes;
    # and the boundary group's own 'dx', which 'FixedFlux' and 'HeatTranCoef'
    # divide by, is that same number.
    grid = cutMesh(2, Oblique.Sphere([0.5, 0.5], 0.3); level = 5)
    Oblique.setBC!(grid, :body, Oblique.Zerograd())
    g = grid.boundaryGroup[:body]
    n = 0
    for ib = 1:g.nf
      f = g.bface[ib]
      Oblique.isWallFace(grid, f) || continue
      n += 1
      k = grid.cut.cutIndex[Oblique.LCell(grid, f)]
      @test Oblique.faceDistance(grid, f) === 2.0 * Oblique.wallDistance(grid.cut, k)
      @test g.dx[ib] === Oblique.faceDistance(grid, f)
    end
    @test n == length(grid.cut)
  end
end
