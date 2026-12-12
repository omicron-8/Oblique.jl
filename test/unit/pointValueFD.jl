# The finite-difference space on the box, 'PointValueFD', whose U holds point
# values at the cell centres: at order 2 the finite-volume box's first-order
# stage bit for bit, under split and Riemann fluxes and every explicit scheme
# written against the residual, periodic and open, graded, in 1D to 3D, with a
# reacting gas's source and on Burgers' equations; at order 4, 6 and 8 the split
# form's central difference at its design order, keeping the kinetic energy, a
# pressure equilibrium and a uniform state, its step the order's share; what it
# refuses; a restart naming it and its order; decomposed bit for bit at a halo
# of half the order; and its loop bodies admissible.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# The two spaces of one flux: the finite volumes under 'CellStates', and the
# finite differences at order 2.
fdTwins(flux) = (Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.CellStates(),
                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())),
                 Oblique.PointValueFD(order = 2, flux = flux))

# A pressure pulse and a transverse wave in a stream, set at each cell centre.
function fdFlow!(integ; u0 = 40.0, Y = Float64[])
  physics, g = integ.physics, integ.grid
  th, D = physics.thermo, g.dim
  for c = 1:g.nCells
    x  = Oblique.cellCentroid(g, c)
    dp = 1.0e4 * exp(-sum(abs2, x .- 0.45) / 0.02)
    u  = [d == 1 ? u0 : 10.0 * sin(2pi * x[1]) for d = 1:D]
    T  = 300.0 * (1 + 0.5 * exp(-sum(abs2, x .- 0.45) / 0.01))
    rho = (1.0e5 + dp) / (Oblique.gasConstant(th; Y = Y) * T)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, u, T, Y)
  end
  Oblique.sync!(integ)
  return integ
end

# One run under each space, to the same time: the two states, clocks and step
# counts must be the same bits.
function fdSame(physics, flux, scheme, gridOf; tEnd, cfl = 0.5, setup! = fdFlow!)
  runs = map(fdTwins(flux)) do space
    integ = testRun(Oblique.Problem(physics, space), scheme, gridOf(); cfl = cfl, endPolicy = Oblique.LandOnEnd())
    setup!(integ)
    Oblique.solve!(integ, tEnd)
    integ
  end
  fv, fd = runs
  own = Oblique.ownedCells(fv.grid)
  return fv.step > 5 && fv.step == fd.step && fv.t == fd.t && fv.U[own, :] == fd.U[own, :]
end

@asfunction @testset "pointValueFD: at order 2 the finite-volume box's first-order stage bit for bit" begin
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  periodic() = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5, 1.0]; periodic = (true, true))
  function open()
    g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5, 1.0])
    Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [40.0, 0.0]))
    Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
    Oblique.setBC!(g, :top, Oblique.SlipWall())
    Oblique.setBC!(g, :bottom, Oblique.SlipWall())
    return g
  end
  function nonReflecting()
    g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5, 1.0]; periodic = (false, true))
    Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [40.0, 0.0], temperature = 300.0, length = 1.5))
    Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = 1.5))
    return g
  end
  tEnd = 1.5e-3

  @testset "every flux under SSPRK3, periodic" begin
    for flux in (Oblique.KEEPFlux(), Oblique.RanochaFlux(), Oblique.RoeFlux(), Oblique.HLLCFlux(), Oblique.HLLCLMFlux(),
                 Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.RusanovFlux(), Oblique.CentralUpwindFlux())
      @test fdSame(euler2, flux, Oblique.SSPRK3(), periodic; tEnd = tEnd)
    end
  end

  @testset "every scheme, open and non-reflecting" begin
    for (flux, scheme) in ((Oblique.RoeFlux(), Oblique.EulerExplicit()), (Oblique.HLLCFlux(), Oblique.MUSCLMidpoint()),
                           (Oblique.SLAU2Flux(), Oblique.SSPRK2()), (Oblique.KEEPFlux(), Oblique.LSRK4()))
      @test fdSame(euler2, flux, scheme, open; tEnd = tEnd)
    end
    @test fdSame(euler2, Oblique.RoeFlux(), Oblique.LSRK3(), nonReflecting; tEnd = tEnd)
  end

  @testset "graded, in 1D and 3D, and a reacting gas's source" begin
    graded() = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5, 1.0]; grading = (3.0, 1), periodic = (true, true))
    @test fdSame(euler2, Oblique.RoeFlux(), Oblique.SSPRK3(), graded; tEnd = tEnd)
    cube() = Oblique.CartesianGrid([10, 8, 6], [0.0, 0.0, 0.0], [1.0, 0.8, 0.6]; periodic = (true, true, true))
    @test fdSame(Oblique.Euler(dim = 3, thermo = TEST_GAS), Oblique.HLLCFlux(), Oblique.SSPRK3(), cube; tEnd = tEnd)

    gas  = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.5e6)
    flow = Oblique.Euler(dim = 1, thermo = gas, nScalars = 1, source = Oblique.OneStepReaction(A = 1.0e8, Ta = 1.0e4))
    function tube()
      g = Oblique.CartesianGrid([80], [0.0], [1.0])
      for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
      return g
    end
    burning!(integ) = fdFlow!(integ; u0 = 0.0, Y = [0.0])
    @test fdSame(flow, Oblique.RoeFlux(), Oblique.SSPRK3(), tube; tEnd = 3.0e-4, setup! = burning!)
  end

  @testset "Burgers' equations" begin
    box() = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
    function hump!(integ)
      for c = 1:integ.grid.nCells
        x = Oblique.cellCentroid(integ.grid, c)
        for k in axes(integ.U, 2)
          integ.U[c, k] = 0.5 + 0.25 * sin(2pi * (x[1] + k * x[2]))
        end
      end
      Oblique.sync!(integ)
    end
    @test fdSame(Oblique.Burgers(direction = [1.0, 0.5]), Oblique.GodunovFlux(), Oblique.SSPRK3(), box; tEnd = 0.1,
                 setup! = hump!)
    @test fdSame(Oblique.VectorBurgers(dim = 2), Oblique.RusanovFlux(), Oblique.SSPRK3(), box; tEnd = 0.1, setup! = hump!)
  end
end

@asfunction @testset "pointValueFD: what it refuses" begin
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  fd = Oblique.Problem(euler2, Oblique.PointValueFD(order = 2, flux = Oblique.RoeFlux()))
  walls!(g) = (for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end; g)

  @test occursin("order 3 is not built", refusalOf(() -> Oblique.PointValueFD(order = 3, flux = Oblique.KEEPFlux())))
  @test occursin("box's lines", refusalOf(() -> testRun(fd, Oblique.SSPRK3(), walls!(smallUnstruct()))))
  @test occursin("box's lines",
                 refusalOf(() -> testRun(fd, Oblique.SSPRK3(), walls!(Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)))))

  hole = Oblique.CSGComplement(Oblique.Sphere([0.5, 0.5], 0.35))
  blocked, _ = Oblique.CartesianGridBlocked([16, 16], [0.0, 0.0], [1.0, 1.0], hole; names = :wall)
  Oblique.setBC!(blocked, :wall, Oblique.SlipWall())
  @test occursin("blocked cells", refusalOf(() -> testRun(fd, Oblique.SSPRK3(), blocked)))
  mirrored, _ = Oblique.CartesianGridBlocked([16, 16], [0.0, 0.0], [1.0, 1.0], hole; names = :wall)
  Oblique.GhostCellWall(mirrored.boundaryGroup[:wall], mirrored, hole)
  @test occursin("GhostCellWall", refusalOf(() -> testRun(fd, Oblique.SSPRK3(), mirrored)))

  box() = walls!(Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]))
  @test occursin("MUSCLHancock's predictor", refusalOf(() -> testRun(fd, Oblique.MUSCLHancock(), box())))
  tube = walls!(Oblique.CartesianGrid([20], [0.0], [1.0]))
  @test occursin("Richtmyer",
                 refusalOf(() -> testRun(Oblique.Problem(Oblique.Euler(dim = 1, thermo = TEST_GAS), fd.space),
                                         Oblique.Richtmyer(), tube)))
  noScalars = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = Oblique.FickianDiffusion(diffusivity = 1.0e-5))
  @test occursin("diffuses scalars", refusalOf(() -> testRun(Oblique.Problem(noScalars, fd.space), Oblique.SSPRK3(), box())))
  reacting = Oblique.Euler(dim = 2, thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6),
                       nScalars = 1)
  @test occursin("RanochaFlux",
                 refusalOf(() -> testRun(Oblique.Problem(reacting, Oblique.PointValueFD(order = 2, flux = Oblique.RanochaFlux())),
                                         Oblique.SSPRK3(), box())))

  # A plain box has no blocked cells, serial, periodic, graded or decomposed.
  @test Oblique.hasBlockedCells(blocked)
  @test !Oblique.hasBlockedCells(box())
  @test !Oblique.hasBlockedCells(Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false)))
  @test !Oblique.hasBlockedCells(Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]; grading = (2.0, 1)))
  dec = Oblique.CartesianDecomposition([12, 10], [0.0, 0.0], [1.0, 1.0]; nRanks = 4, procs = (2, 2), haloDepth = 2)
  grids, _ = Oblique.loopbackGrids(dec)
  @test !any(Oblique.hasBlockedCells, grids)
end

@asfunction @testset "pointValueFD: a restart names the space" begin
  # A run continued from its file is the uninterrupted run bit for bit; a file of
  # either space is refused under the other, U meaning another thing there.
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  fv, fd = fdTwins(Oblique.KEEPFlux())
  box() = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 0.75]; periodic = (true, true))
  run(space) = fdFlow!(testRun(Oblique.Problem(euler2, space), Oblique.SSPRK3(), box(); cfl = 0.5,
                               endPolicy = Oblique.LandOnEnd()))
  whole = run(fd)              # stops where the interrupted run does, so the two take the same steps
  Oblique.solve!(whole, 5.0e-4)
  Oblique.solve!(whole, 1.0e-3)
  @test startswith(Oblique.equationSignature(whole),
                   "Euler; dim 2; scalars 0; float Float64; thermo IdealGas{Float64}; source NoSource; " *
                   "transport Inviscid; PointValueFD; order 2; flux KEEPFlux; march SSPRK3")

  dir  = mktempdir()
  half = run(fd)
  Oblique.solve!(half, 5.0e-4)
  Oblique.writeRestart(half, dir)
  again = run(fd)
  Oblique.readRestart!(again, dir, half.step)
  Oblique.solve!(again, 1.0e-3)
  @test again.step == whole.step
  @test again.U == whole.U

  @test occursin("equation", refusalOf(() -> Oblique.readRestart!(run(fv), dir, half.step)))
  other = mktempdir()
  finite = run(fv)
  Oblique.solve!(finite, 5.0e-4)
  Oblique.writeRestart(finite, other)
  @test occursin("equation", refusalOf(() -> Oblique.readRestart!(run(fd), other, finite.step)))
end

@asfunction @testset "pointValueFD: decomposed bit for bit" begin
  # The halo is half the order, and every owned cell is the serial run's.
  euler2  = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  problem = Oblique.Problem(euler2, Oblique.PointValueFD(order = 2, flux = Oblique.HLLCFlux()))
  scheme  = Oblique.SSPRK3()
  @test Oblique.haloDepth(problem, scheme) == 1
  N, x0, x1 = [20, 14], [0.0, 0.0], [1.5, 1.0]
  function run(g)
    Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [40.0, 0.0]))
    Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
    integ = fdFlow!(testRun(problem, scheme, g; cfl = 0.5))
    return integ, Oblique.solve!(integ, 1.0e-3)
  end
  serial, tS = run(Oblique.CartesianGrid(N, x0, x1; periodic = (false, true)))
  gs  = serial.grid
  ref = Dict(Oblique.globalCellId(gs, c) => serial.U[c, :] for c in Oblique.ownedCells(gs))
  for (nR, procs) in ((2, (2, 1)), (2, (1, 2)), (4, (2, 2)))
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, periodic = (false, true),
                                     haloDepth = Oblique.haloDepth(problem, scheme))
    grids, world = Oblique.loopbackGrids(dec)
    integs = Vector{Any}(undef, nR)
    times  = zeros(nR)
    Oblique.lockstep(world) do r
      integs[r], times[r] = run(grids[r])
    end
    @test all(==(tS), times)
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
              for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end
end

@asfunction @testset "pointValueFD: its loop bodies could run on a device" begin
  # Admissible, allocating nothing and widening nothing in Float32.
  checked = Oblique.CheckedExec()
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (false, true))
  Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [40.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS), Oblique.PointValueFD(order = 2, flux = Oblique.KEEPFlux()))
  integ = Oblique.init(problem, Oblique.SSPRK3(), g; exec = checked,
                   ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces); T = Float32),
                   control = Oblique.StepControl(cfl = 0.4))
  fdFlow!(integ)
  for _ = 1:5
    Oblique.step!(integ, Inf)
  end
  @test eltype(integ.U) === Float32
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

# A box periodic in every direction for any order: a one-rank decomposed box,
# whose halo reaches across its periodic sides as deep as the space reads.
function fdPeriodic(physics, space, N, x0, x1; scheme = Oblique.SSPRK3(), cfl = 0.5)
  problem = Oblique.Problem(physics, space)
  dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 1, periodic = ntuple(_ -> true, length(N)),
                                   haloDepth = Oblique.haloDepth(problem, scheme))
  return testRun(problem, scheme, Oblique.partitionedGrid(dec, 0); cfl = cfl, endPolicy = Oblique.LandOnEnd())
end

# The residual of a run's state.
function fdResidual(integ)
  g = integ.grid
  F = zeros(g.nCells, size(integ.U, 2))
  S = Oblique.sourceArray(integ.problem.physics, integ.data.ws, g.nCells)
  Oblique.rhs!(F, S, integ.U, integ.V, integ.t, 1.0e-3, integ.problem, g, integ.data.ws, integ.exec; fresh = true)
  return F
end

# A primitive field '(rho, u, v, p)' of position, set at the cell centres.
function fdPrimitive!(integ, field)
  for c = 1:integ.grid.nCells
    rho, u, v, p = field(Oblique.cellCentroid(integ.grid, c))
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, rho, [u, v], p / (rho * TEST_GAS.R), Float64[])
  end
  Oblique.sync!(integ)
  return integ
end

@asfunction @testset "pointValueFD: above order 2 the split form's central difference" begin
  @testset "its design order on a steady vortex" begin
    # The isentropic vortex at rest is a steady solution, so the residual at the
    # points is the truncation error. Away from the box's edge, where the vortex
    # is not quite periodic, it falls at the order.
    gm  = 1.4
    gas = Oblique.IdealGas(Cp = gm / (gm - 1), gamma = gm)
    function vortexResidual(order, N)
      integ = fdPeriodic(Oblique.Euler(dim = 2, thermo = gas), Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux()),
                         [N, N], [-5.0, -5.0], [5.0, 5.0])
      g = integ.grid
      for c = 1:g.nCells
        x  = Oblique.cellCentroid(g, c)
        r2 = x[1]^2 + x[2]^2
        T  = 1 - (gm - 1) * 25 / (8 * gm * pi^2) * exp(1 - r2)
        du = 5 / (2pi) * exp((1 - r2) / 2)
        Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, T^(1 / (gm - 1)), [-du * x[2], du * x[1]], T,
                                       Float64[])
      end
      Oblique.sync!(integ)
      F = fdResidual(integ)
      inner = [c for c in Oblique.ownedCells(g) if maximum(abs.(Oblique.cellCentroid(g, c))) < 3.5]
      return maximum(abs.(F[inner, :]))
    end
    for (order, rate) in ((4, 3.6), (6, 5.3), (8, 6.3))
      @test log2(vortexResidual(order, 32) / vortexResidual(order, 64)) > rate
    end
  end

  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)

  @testset "the kinetic energy, a pressure equilibrium and a uniform state kept" begin
    # At a uniform pressure the convective terms move no kinetic energy, at every
    # order and under both split fluxes; a density jump at one pressure and
    # velocity keeps them to round-off; a uniform stream's residual is zero,
    # beside walls and zero gradients too, where the stencil narrows.
    shear(x) = (1.0 + 0.3 * sin(2pi * x[1]) * cos(4pi * x[2]), 30 * sin(2pi * x[2]) + 5 * cos(2pi * x[1]),
                20 * cos(2pi * x[1] + 1.0) * sin(2pi * x[2]), 1.0e5)
    contact(x) = (abs(x[1] - 0.5) < 0.25 ? 4.0 : 1.0, 50.0, 20.0, 1.0e5)
    L = Oblique.layout(euler2)
    for flux in (Oblique.KEEPFlux(), Oblique.RanochaFlux()), order in (4, 6, 8)
      integ = fdPrimitive!(fdPeriodic(euler2, Oblique.PointValueFD(order = order, flux = flux), [24, 24],
                                      [0.0, 0.0], [1.0, 1.0]), shear)
      F = fdResidual(integ)
      rate = scale = 0.0
      for c in Oblique.ownedCells(integ.grid)
        rho  = integ.U[c, L.irho]
        work = sum(integ.U[c, L.irhou[k]] / rho * F[c, L.irhou[k]] for k = 1:2)
        rate += work - 0.5 * sum(k -> (integ.U[c, L.irhou[k]] / rho)^2, 1:2) * F[c, L.irho]
        scale += abs(work)
      end
      @test abs(rate) < 1.0e-14 * scale

      integ = fdPrimitive!(fdPeriodic(euler2, Oblique.PointValueFD(order = order, flux = flux), [24, 24],
                                      [0.0, 0.0], [1.0, 1.0]), contact)
      for _ = 1:20; Oblique.step!(integ, Inf); end
      own = Oblique.ownedCells(integ.grid)
      @test maximum(abs(integ.V[c, L.iP] / 1.0e5 - 1) for c in own) < 1.0e-13
      @test maximum(abs(integ.V[c, L.iu[1]] - 50) for c in own) < 1.0e-11
    end
    # Fresh and burnt gas sharing their heat capacities, mixed smoothly: KEEP's
    # pair property, carried by the sum.
    reacting = Oblique.Euler(dim = 2, nScalars = 1,
                         thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6))
    Lr = Oblique.layout(reacting)
    for order in (4, 6, 8)
      integ = fdPeriodic(reacting, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux()), [24, 24],
                         [0.0, 0.0], [1.0, 1.0])
      for c = 1:integ.grid.nCells
        x   = Oblique.cellCentroid(integ.grid, c)
        Y   = 0.5 + 0.25 * sin(2pi * x[1]) * cos(2pi * x[2])
        rho = 1.2 + 0.6 * sin(2pi * (x[1] + x[2]))
        Oblique.setConservedFromPrimitive!(reacting, integ.U, c, rho, [50.0, 20.0],
                                       1.0e5 / (Oblique.gasConstant(reacting.thermo; Y = [Y]) * rho), [Y])
      end
      Oblique.sync!(integ)
      for _ = 1:20; Oblique.step!(integ, Inf); end
      own = Oblique.ownedCells(integ.grid)
      @test maximum(abs(integ.V[c, Lr.iP] / 1.0e5 - 1) for c in own) < 1.0e-13
      @test maximum(abs(integ.V[c, Lr.iu[1]] - 50) for c in own) < 1.0e-11
    end
    for order in (4, 6, 8)
      g = Oblique.CartesianGrid([20, 14], [0.0, 0.0], [1.4, 1.0])
      Oblique.setBC!(g, :left, Oblique.Zerograd()); Oblique.setBC!(g, :right, Oblique.Zerograd())
      Oblique.setBC!(g, :top, Oblique.SlipWall()); Oblique.setBC!(g, :bottom, Oblique.SlipWall())
      integ = fdPrimitive!(testRun(Oblique.Problem(euler2, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux())),
                                   Oblique.SSPRK3(), g), x -> (1.16, 60.0, 0.0, 1.0e5))
      @test iszero(fdResidual(integ)[Oblique.ownedCells(g), :])
    end
  end

  @testset "the step is the order's share of the two-point flux's" begin
    # 1/1.3722, 1/1.5860 and 1/1.7306 of it, the central difference's largest
    # symbol, so a CFL number means the same at every order.
    dt(order) = Oblique.stableTimeStep(fdPrimitive!(fdPeriodic(euler2, Oblique.PointValueFD(order = order,
                                                                                     flux = Oblique.KEEPFlux()),
                                                           [16, 16], [0.0, 0.0], [1.0, 1.0]),
                                                x -> (1.2, 40.0, 10.0, 1.0e5)))
    for (order, share) in ((4, 1 / 1.372221979803), (6, 1 / 1.585978396266), (8, 1 / 1.730598420989))
      @test isapprox(dt(order) / dt(2), share; rtol = 1.0e-11)
    end
  end
end

@asfunction @testset "pointValueFD: above order 2, what it refuses and a restart" begin
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  walls!(g) = (for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end; g)
  box() = walls!(Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]))
  run(space, g) = testRun(Oblique.Problem(euler2, space), Oblique.SSPRK3(), g)
  @test occursin("split form's two-point flux",
                 refusalOf(() -> run(Oblique.PointValueFD(order = 4, flux = Oblique.RoeFlux()), box())))
  @test occursin("split form's two-point flux",
                 refusalOf(() -> testRun(Oblique.Problem(Oblique.Burgers(direction = [1.0, 0.5]),
                                                     Oblique.PointValueFD(order = 4, flux = Oblique.GodunovFlux())),
                                         Oblique.SSPRK3(), box())))
  graded = walls!(Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (2.0, 1)))
  @test occursin("graded", refusalOf(() -> run(Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()), graded)))
  periodic = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  @test occursin("one ghost deep", refusalOf(() -> run(Oblique.PointValueFD(order = 4, flux = Oblique.KEEPFlux()), periodic)))

  # The signature names the order, so a file of one order is refused under another.
  integ = run(Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()), box())
  @test occursin("PointValueFD; order 6; flux KEEPFlux", Oblique.equationSignature(integ))
  dir = mktempdir()
  Oblique.writeRestart(integ, dir)
  @test occursin("equation",
                 refusalOf(() -> Oblique.readRestart!(run(Oblique.PointValueFD(order = 4, flux = Oblique.KEEPFlux()), box()),
                                                  dir, 0)))
end

@asfunction @testset "pointValueFD: above order 2, decomposed bit for bit" begin
  # A halo of half the order: every owned cell is the one-rank run's, through an
  # inlet and an outlet and across a periodic side, split along and across the flow.
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  scheme = Oblique.SSPRK3()
  N, x0, x1 = [24, 16], [0.0, 0.0], [1.5, 1.0]
  for order in (6, 8)
    problem = Oblique.Problem(euler2, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux()))
    @test Oblique.haloDepth(problem, scheme) == order ÷ 2
    function run(g)
      Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [40.0, 0.0]))
      Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
      integ = fdFlow!(testRun(problem, scheme, g; cfl = 0.5))
      return integ, Oblique.solve!(integ, 1.0e-3)
    end
    decomposition(nR, procs) =
      Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, periodic = (false, true),
                                 haloDepth = Oblique.haloDepth(problem, scheme))
    one, tS = run(Oblique.partitionedGrid(decomposition(1, (1, 1)), 0))
    ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
    for (nR, procs) in ((2, (2, 1)), (2, (1, 2)), (4, (2, 2)))
      grids, world = Oblique.loopbackGrids(decomposition(nR, procs))
      integs = Vector{Any}(undef, nR)
      times  = zeros(nR)
      Oblique.lockstep(world) do r
        integs[r], times[r] = run(grids[r])
      end
      @test all(==(tS), times)
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
                for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
    end
  end
end

@asfunction @testset "pointValueFD: above order 2, its loop bodies could run on a device" begin
  # The split form's sum, its line's reach and the conditions' fluxes beside it,
  # admissible, allocating nothing and widening nothing in Float32.
  checked = Oblique.CheckedExec()
  g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
  Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.16, velocity = [40.0, 0.0]))
  Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
  Oblique.setBC!(g, :top, Oblique.SlipWall()); Oblique.setBC!(g, :bottom, Oblique.SlipWall())
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS), Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
  integ = Oblique.init(problem, Oblique.SSPRK3(), g; exec = checked,
                   ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces); T = Float32),
                   control = Oblique.StepControl(cfl = 0.4))
  fdFlow!(integ)
  for _ = 1:5
    Oblique.step!(integ, Inf)
  end
  @test eltype(integ.U) === Float32
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

# A viscous, conducting and species-diffusing gas: a Sutherland viscosity, and
# Fick's law for one passive scalar.
const FD_FLUID  = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72)
const FD_MIX    = Oblique.CompositeTransport(FD_FLUID, Oblique.FickianDiffusion(diffusivity = 2.0e-5))
fdViscous(dim; model = FD_MIX) = Oblique.NavierStokes(dim = dim, thermo = TEST_GAS, transport = model,
                                                  passiveScalars = model === FD_MIX ? 1 : 0)

@asfunction @testset "pointValueFD: the transport terms" begin
  @testset "at order 2 the finite volumes' bit for bit" begin
    # Under the corrected face gradient of the box's central cell gradient, a
    # Couette flow heated at one wall and carrying a scalar across.
    physics = fdViscous(2)
    runs = map((Oblique.FiniteVolume(flux = Oblique.KEEPFlux(), reconstruction = Oblique.CellStates(),
                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                 faceGradient = Oblique.Corrected(Oblique.CentralDifference(2))),
                Oblique.PointValueFD(order = 2, flux = Oblique.KEEPFlux()))) do space
      g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5e-3, 1.0e-3]; periodic = (true, false))
      Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 300.0))
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [30.0, 0.0], temperature = 350.0))
      integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), g; cfl = 0.4)
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.16, [3.0e4 * x[2], 5.0 * sin(2pi * x[1] / 1.5e-3)],
                                       300.0 + 5.0e4 * x[2], Float64[]; Z = [x[1] / 1.5e-3])
      end
      Oblique.sync!(integ)
      for _ = 1:30; Oblique.step!(integ, Inf); end
      integ
    end
    own = Oblique.ownedCells(runs[1].grid)
    @test runs[1].t == runs[2].t
    @test runs[1].U[own, :] == runs[2].U[own, :]
    @test Oblique.surfaceLoads(runs[1], :top) == Oblique.surfaceLoads(runs[2], :top)
  end

  @testset "above it, the design order with a viscosity that varies" begin
    # A shear layer u(y) = A sin ky over a temperature T0 + B cos ky at one
    # pressure, carrying a scalar: the residual is the divergence of its stress,
    # its heat flux, the stress's work and the scalar's diffusion, exact in
    # BigFloat. Its inviscid part is zero, the flow running along the layers.
    setprecision(BigFloat, 256) do
      A, B, T0, K = 50.0, 30.0, 300.0, 2pi
      Rg = TEST_GAS.R
      sutherland(T) = big(1.716e-5) * (T / big(273.15)) * sqrt(T / big(273.15)) * (big(273.15) + big(110.4)) /
                      (T + big(110.4))
      uy(y) = A * sin(K * y); Ty(y) = T0 + B * cos(K * y); Sy(y) = 0.5 + 0.3 * sin(K * y + 1)
      function fluxes(y)
        h = big(1.0e-30)
        d(f) = (f(y + h) - f(y - h)) / (2h)
        mu = sutherland(Ty(y))
        return (mu * d(uy), uy(y) * mu * d(uy) + mu * big(1000.0) / big(0.72) * d(Ty),
                big(1.0e5) / (Rg * Ty(y)) * big(2.0e-5) * d(Sy))
      end
      function exact(y)
        h = big(1.0e-30)
        a, b = fluxes(y + h), fluxes(y - h)
        return Float64.((a .- b) ./ (2h))
      end
      physics = fdViscous(2)
      L = Oblique.layout(physics)
      function worst(order, N)
        nx = 2 * order + 2
        integ = fdPeriodic(physics, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux()), [nx, N],
                           [0.0, 0.0], [nx / N, 1.0])
        g = integ.grid
        for c = 1:g.nCells
          y = Oblique.cellCentroid(g, c)[2]
          Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0e5 / (Rg * Ty(y)), [uy(y), 0.0], Ty(y),
                                         Float64[]; Z = [Sy(y)])
        end
        Oblique.sync!(integ)
        F = fdResidual(integ)
        e = 0.0
        for c in Oblique.ownedCells(g)
          m, en, s = exact(big(Oblique.cellCentroid(g, c)[2]))
          e = max(e, abs(F[c, L.irhou[1]] - m) / 0.05, abs(F[c, L.irhoEt] - en) / 2.0e1,
                  abs(F[c, L.irhoZ[1]] - s) / 1.0e-3)
        end
        return e
      end
      for (order, rate) in ((4, 3.7), (6, 5.5), (8, 7.0))
        @test log2(worst(order, 32) / worst(order, 64)) > rate
      end
    end
  end

  @testset "a mode alternating cell by cell is damped at the narrow rate" begin
    # The cells' own gradients of an alternating velocity are zero, so the wide
    # form leaves it alone; the narrow derivative's correction damps it at the
    # narrow second difference's rate, -4, -16/3, -272/45 and -2048/315 over h^2.
    physics = fdViscous(2; model = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0e-3), Pr = 0.72))
    L = Oblique.layout(physics)
    for (order, rate) in ((2, -4.0), (4, -16 / 3), (6, -272 / 45), (8, -2048 / 315))
      N = 32
      integ = fdPeriodic(physics, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux()), [2 * order + 2, N],
                         [0.0, 0.0], [(2 * order + 2) / N, 1.0])
      g = integ.grid
      j(c) = round(Int, Oblique.cellCentroid(g, c)[2] * N - 0.5)
      for c = 1:g.nCells
        Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.16, [iseven(j(c)) ? 1.0 : -1.0, 0.0], 300.0,
                                       Float64[])
      end
      Oblique.sync!(integ)
      F = fdResidual(integ)
      h = 1 / N
      @test all(isapprox(F[c, L.irhou[1]], rate * 1.0e-3 * (iseven(j(c)) ? 1.0 : -1.0) / h^2; rtol = 1.0e-10)
                for c in Oblique.ownedCells(g))
    end
  end

  @testset "a gas at rest beside walls is exactly at rest" begin
    physics = fdViscous(2)
    for order in (4, 6, 8)
      g = Oblique.CartesianGrid([24, 20], [0.0, 0.0], [1.0e-3, 1.0e-3])
      for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = 300.0)); end
      integ = testRun(Oblique.Problem(physics, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux())), Oblique.SSPRK3(), g)
      for c = 1:g.nCells
        Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.16, [0.0, 0.0], 300.0, Float64[]; Z = [0.3])
      end
      Oblique.sync!(integ)
      @test iszero(fdResidual(integ)[Oblique.ownedCells(g), :])
    end
  end

  @testset "decomposed bit for bit at a halo of the order" begin
    physics = fdViscous(2)
    scheme  = Oblique.SSPRK3()
    N, x0, x1 = [32, 24], [0.0, 0.0], [1.5e-3, 1.0e-3]
    for order in (4, 8)
      problem = Oblique.Problem(physics, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux()))
      @test Oblique.haloDepth(problem, scheme) == order
      function run(g)
        Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 300.0))
        Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [30.0, 0.0], temperature = 350.0))
        integ = testRun(problem, scheme, g; cfl = 0.4)
        for c = 1:g.nCells
          x = Oblique.cellCentroid(g, c)
          Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.16, [3.0e4 * x[2], 5.0 * sin(2pi * x[1] / 1.5e-3)],
                                         300.0 + 5.0e4 * x[2], Float64[]; Z = [x[1] / 1.5e-3])
        end
        Oblique.sync!(integ)
        for _ = 1:10; Oblique.step!(integ, Inf); end
        return integ
      end
      decomposition(nR, procs) = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                                            periodic = (true, false),
                                                            haloDepth = Oblique.haloDepth(problem, scheme))
      one = run(Oblique.partitionedGrid(decomposition(1, (1, 1)), 0))
      ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
      for (nR, procs) in ((2, (2, 1)), (2, (1, 2)))
        grids, world = Oblique.loopbackGrids(decomposition(nR, procs))
        integs = Vector{Any}(undef, nR)
        Oblique.lockstep(world) do r
          integs[r] = run(grids[r])
        end
        @test all(integs[r].t == one.t for r = 1:nR)
        @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
                  for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
      end
    end
  end

  @testset "its loop bodies could run on a device" begin
    checked = Oblique.CheckedExec()
    physics = fdViscous(2)
    g = Oblique.CartesianGrid([20, 16], [0.0, 0.0], [1.5e-3, 1.0e-3])
    for s in (:left, :right, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = 300.0)); end
    Oblique.setBC!(g, :top, Oblique.SlipWall())
    integ = Oblique.init(Oblique.Problem(physics, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())), Oblique.SSPRK3(), g;
                     exec = checked, ws = Oblique.Workspace(300 * max(g.nCells, g.nFaces); T = Float32),
                     control = Oblique.StepControl(cfl = 0.4))
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.16, [3.0e4 * x[2], 0.0], 300.0 + 5.0e4 * x[2],
                                     Float64[]; Z = [0.5])
    end
    Oblique.sync!(integ)
    for _ = 1:3; Oblique.step!(integ, Inf); end
    rep = checked.report
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# A space of order 6 whose shock capturing takes TENO in the characteristic
# variables and HLLC, its faces chosen by 'sensor'.
fdShocks(sensor; order = 6, weno = Oblique.TENO(projection = Oblique.Characteristic())) =
  Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux(),
                   shocks = Oblique.ShockCapturing(weno = weno, flux = Oblique.HLLCFlux(), sensor = sensor))

@asfunction @testset "pointValueFD: shock capturing" begin
  euler1 = Oblique.Euler(dim = 1, thermo = TEST_GAS)
  L1 = Oblique.layout(euler1)

  @testset "a uniform state is exactly steady, and a smooth wave at fifth order" begin
    # Every face shock captured: the interpolated states are the cells', the
    # Riemann flux the physical one and the correction, written about the
    # cell's flux, zero. A density wave carried once round converges at the
    # interpolation's fifth order, the correction taking the face's flux to
    # the flux function where the stencil is smooth.
    for weno in (Oblique.TENO(projection = Oblique.Characteristic()), Oblique.WENOZ())
      integ = fdPeriodic(euler1, fdShocks(Oblique.ShockEverywhere(); weno = weno), [32], [0.0], [1.0])
      for c = 1:integ.grid.nCells
        Oblique.setConservedFromPrimitive!(euler1, integ.U, c, 1.3, [0.7], 0.9, Float64[])
      end
      Oblique.sync!(integ)
      @test iszero(fdResidual(integ)[Oblique.ownedCells(integ.grid), :])
      wave(N) = (integ = fdPeriodic(euler1, fdShocks(Oblique.ShockEverywhere(); weno = weno), [N], [0.0], [1.0];
                                    scheme = Oblique.LSRK4(), cfl = 0.4);
                 g = integ.grid;
                 for c = 1:g.nCells
                   rho = 1 + 0.2 * sin(2pi * Oblique.cellCentroid(g, c)[1])
                   Oblique.setConservedFromPrimitive!(euler1, integ.U, c, rho, [1.0], 1.0 / rho, Float64[])
                 end;
                 Oblique.sync!(integ); Oblique.solve!(integ, 1.0);
                 maximum(abs(integ.U[c, L1.irho] - (1 + 0.2 * sin(2pi * Oblique.cellCentroid(g, c)[1])))
                         for c in Oblique.ownedCells(g)))
      @test log2(wave(40) / wave(80)) > 4.8
    end
  end

  @testset "Sod's and Lax's tubes" begin
    # Against the exact solution at 200 cells: the density's L1 error and its
    # total variation beyond the exact one's, everywhere shock captured and
    # where Ducros' sensor and TENO's both pass a face central.
    for (WL, WR, tEnd, bound) in (([1.0, 0.0, 1.0], [0.125, 0.0, 0.1], 0.2, 2.5e-3),
                                  ([0.445, 0.698, 3.528], [0.5, 0.0, 0.571], 0.14, 9.0e-3))
      for sensor in (Oblique.ShockEverywhere(), (Oblique.Ducros(), Oblique.TENOSensor()))
        g = Oblique.CartesianGrid([200], [0.0], [1.0])
        Oblique.setBC!(g, :left, Oblique.Zerograd()); Oblique.setBC!(g, :right, Oblique.Zerograd())
        integ = testRun(Oblique.Problem(euler1, fdShocks(sensor)), Oblique.SSPRK3(), g; cfl = 0.4,
                        endPolicy = Oblique.LandOnEnd())
        for c = 1:g.nCells
          W = Oblique.cellCentroid(g, c)[1] < 0.5 ? WL : WR
          Oblique.setConservedFromPrimitive!(euler1, integ.U, c, W[1], [W[2]], W[3] / (W[1] * TEST_GAS.R), Float64[])
        end
        Oblique.sync!(integ)
        Oblique.solve!(integ, tEnd)
        cells = Oblique.ownedCells(g)
        rho, _ = exactRiemann(WL, WR, TEST_GAS.gamma, [Oblique.cellCentroid(g, c)[1] for c in cells], 0.5, tEnd)
        @test sum(abs, integ.U[cells, L1.irho] - rho) / 200 < bound
        tv(r) = sum(abs(r[i + 1] - r[i]) for i = 1:length(r) - 1)
        @test tv(integ.U[cells, L1.irho]) - tv(rho) < 0.05
      end
    end
  end

  @testset "a blast keeps its mirror symmetry" begin
    euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    L = Oblique.layout(euler2)
    g = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
    for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
    integ = testRun(Oblique.Problem(euler2, fdShocks((Oblique.Ducros(), Oblique.TENOSensor()))), Oblique.SSPRK3(), g; cfl = 0.4)
    for c = 1:g.nCells
      p = sum(abs2, Oblique.cellCentroid(g, c) .- 0.5) < 0.15^2 ? 1.0e6 : 1.0e5
      Oblique.setConservedFromPrimitive!(euler2, integ.U, c, 1.0, [0.0, 0.0], p / TEST_GAS.R, Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:20; Oblique.step!(integ, Inf); end
    byPlace = Dict(Tuple(round.(Oblique.cellCentroid(g, c), digits = 10)) => c for c in Oblique.ownedCells(g))
    asym = maximum(abs(integ.U[c, L.irho] - integ.U[byPlace[(x[2], x[1])], L.irho])
                   for (x, c) in byPlace)
    @test asym < 1.0e-12
    @test all(integ.V[c, L.iP] > 0 for c in Oblique.ownedCells(g))
  end

  @testset "a vortex beside a standing shock is the vortex alone" begin
    # An isentropic vortex carried at Mach 2 toward a normal shock standing at
    # x = 2 on a strip periodic across, to t = 0.4, its tails 1e-11 of it where
    # it stops: upstream of the shock the exact solution is the vortex carried,
    # and the error there is the run's without the shock. Ducros' sensor reads
    # every cell the split flux of a face reads, so no face reaches across the
    # shock centrally; read at the face's two cells alone, the error with the
    # shock was ten times the vortex's at 32 cells and grew with refinement.
    gas = Oblique.IdealGas(Cp = 3.5, gamma = 1.4)
    euler2 = Oblique.Euler(dim = 2, thermo = gas)
    L = Oblique.layout(euler2)
    p1, p2 = 1 / 1.4, 4.5 / 1.4
    rho2 = 2.4 * 4 / (0.4 * 4 + 2)
    function vortex(x, y)
      xh, yh = (x - 1.3) / 0.07, (y - 0.5) / 0.07
      du = exp((1 - xh^2 - yh^2) / 2) / (2pi)
      T  = p1 - 0.4 / 1.4 / (8pi^2) * exp(1 - xh^2 - yh^2)
      return (T / p1)^2.5, 2 - du * yh, du * xh, T
    end
    function vortexError(sensor, shock)
      problem = Oblique.Problem(euler2, fdShocks(sensor))
      dec = Oblique.CartesianDecomposition([96, 32], [0.0, 0.0], [3.0, 1.0]; nRanks = 1, periodic = (false, true),
                                       haloDepth = Oblique.haloDepth(problem, Oblique.SSPRK3()))
      g = Oblique.partitionedGrid(dec, 0)
      Oblique.setBC!(g, :left, Oblique.Inlet(pressure = p1, density = 1.0, velocity = [2.0, 0.0]))
      Oblique.setBC!(g, :right, shock ? Oblique.Outlet(pressure = p2) : Oblique.Zerograd())
      integ = testRun(problem, Oblique.SSPRK3(), g; cfl = 0.4, endPolicy = Oblique.LandOnEnd())
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        if shock && x[1] > 2
          Oblique.setConservedFromPrimitive!(euler2, integ.U, c, rho2, [2 / rho2, 0.0], p2 / rho2, Float64[])
        else
          rho, u, v, T = vortex(x[1] + 0.8, x[2])
          Oblique.setConservedFromPrimitive!(euler2, integ.U, c, rho, [u, v], T, Float64[])
        end
      end
      Oblique.sync!(integ)
      Oblique.solve!(integ, 0.4)
      return maximum(abs(integ.U[c, L.irho] - vortex(Oblique.cellCentroid(g, c)...)[1])
                     for c in Oblique.ownedCells(g) if Oblique.cellCentroid(g, c)[1] < 1.85)
    end
    for sensor in (Oblique.Ducros(), (Oblique.Ducros(), Oblique.TENOSensor()))
      alone = vortexError(sensor, false)
      @test alone < 2.0e-3
      @test abs(vortexError(sensor, true) - alone) < 1.0e-3 * alone
    end
  end

  @testset "decomposed bit for bit" begin
    euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    problem = Oblique.Problem(euler2, fdShocks((Oblique.Ducros(), Oblique.TENOSensor())))
    scheme  = Oblique.SSPRK3()
    @test Oblique.haloDepth(problem, scheme) == 4
    N, x0, x1 = [24, 20], [0.0, 0.0], [1.2, 1.0]
    function run(g)
      for s in keys(g.boundaryGroup)
        g.boundaryGroup[s].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(g, s, Oblique.SlipWall())
      end
      integ = testRun(problem, scheme, g; cfl = 0.4)
      for c = 1:g.nCells
        p = sum(abs2, Oblique.cellCentroid(g, c) .- [0.4, 0.5]) < 0.15^2 ? 1.0e6 : 1.0e5
        Oblique.setConservedFromPrimitive!(euler2, integ.U, c, 1.0, [0.0, 0.0], p / TEST_GAS.R, Float64[])
      end
      Oblique.sync!(integ)
      for _ = 1:15; Oblique.step!(integ, Inf); end
      return integ
    end
    serial = run(Oblique.CartesianGrid(N, x0, x1))
    ref = Dict(Oblique.globalCellId(serial.grid, c) => serial.U[c, :] for c in Oblique.ownedCells(serial.grid))
    for (nR, procs) in ((2, (2, 1)), (2, (1, 2)), (4, (2, 2)))
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                       haloDepth = Oblique.haloDepth(problem, scheme))
      grids, world = Oblique.loopbackGrids(dec)
      integs = Vector{Any}(undef, nR)
      Oblique.lockstep(world) do r
        integs[r] = run(grids[r])
      end
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
                for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
    end
  end

  @testset "the positivity limiter near a vacuum" begin
    # Streams parting at 8c, a vacuum between them, to t = 0.1 on 200 cells:
    # the central flux of the expansion takes a cell's pressure negative under
    # either sensor, and the positivity limiter on the face fluxes keeps every density
    # and pressure positive, serially and decomposed bit for bit. Where nothing
    # would go negative, Sod's tube, it changes no bit.
    function streams(space, g; k = 8.0)
      Oblique.setBC!(g, :left, Oblique.Zerograd()); Oblique.setBC!(g, :right, Oblique.Zerograd())
      integ = testRun(Oblique.Problem(euler1, space), Oblique.SSPRK3(), g; cfl = 0.4, endPolicy = Oblique.LandOnEnd())
      for c = 1:g.nCells
        left = Oblique.cellCentroid(g, c)[1] < 0.5
        Oblique.setConservedFromPrimitive!(euler1, integ.U, c, 1.0, [(left ? -k : k) * sqrt(1.4 * TEST_GAS.R)],
                                       1.0, Float64[])
      end
      Oblique.sync!(integ)
      Oblique.solve!(integ, 0.1 / sqrt(TEST_GAS.R))
      return integ
    end
    limited(sensor) = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), positivity = Oblique.PositivityLimiter(),
                                       shocks = Oblique.ShockCapturing(weno = Oblique.TENO(projection = Oblique.Characteristic()),
                                                                   flux = Oblique.HLLCFlux(), sensor = sensor))
    for sensor in (Oblique.Ducros(), (Oblique.Ducros(), Oblique.TENOSensor()))
      @test_throws Exception streams(fdShocks(sensor), Oblique.CartesianGrid([200], [0.0], [1.0]))
      integ = streams(limited(sensor), Oblique.CartesianGrid([200], [0.0], [1.0]))
      own = Oblique.ownedCells(integ.grid)
      @test all(integ.U[c, L1.irho] > 0 && integ.V[c, L1.iP] > 0 for c in own)
      ref = Dict(Oblique.globalCellId(integ.grid, c) => integ.U[c, :] for c in own)
      problem = Oblique.Problem(euler1, limited(sensor))
      dec = Oblique.CartesianDecomposition([200], [0.0], [1.0]; nRanks = 2,
                                       haloDepth = Oblique.haloDepth(problem, Oblique.SSPRK3()))
      grids, world = Oblique.loopbackGrids(dec)
      integs = Vector{Any}(undef, 2)
      Oblique.lockstep(world) do r
        integs[r] = streams(limited(sensor), grids[r])
      end
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
                for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
    end
    sod(space) = (g = Oblique.CartesianGrid([200], [0.0], [1.0]);
                  Oblique.setBC!(g, :left, Oblique.Zerograd()); Oblique.setBC!(g, :right, Oblique.Zerograd());
                  integ = testRun(Oblique.Problem(euler1, space), Oblique.SSPRK3(), g; cfl = 0.4);
                  for c = 1:g.nCells
                    left = Oblique.cellCentroid(g, c)[1] < 0.5
                    Oblique.setConservedFromPrimitive!(euler1, integ.U, c, left ? 1.0 : 0.125, [0.0],
                                                   (left ? 1.0 : 0.8) / TEST_GAS.R, Float64[])
                  end;
                  Oblique.sync!(integ); for _ = 1:100; Oblique.step!(integ, Inf); end; integ.U)
    sensor = (Oblique.Ducros(), Oblique.TENOSensor())
    @test sod(limited(sensor)) == sod(fdShocks(sensor))
  end

  @testset "what it refuses, and its signature" begin
    burgers = Oblique.Burgers(direction = [1.0, 0.5])
    box() = (g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]);
             for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.Zerograd()); end; g)
    @test occursin("states no velocity",
                   refusalOf(() -> testRun(Oblique.Problem(burgers,
                                                       Oblique.PointValueFD(order = 2, flux = Oblique.GodunovFlux(),
                                                                        shocks = Oblique.ShockCapturing(flux = Oblique.GodunovFlux()))),
                                           Oblique.SSPRK3(), box())))
    euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    space2 = Oblique.PointValueFD(order = 2, flux = Oblique.HLLCFlux(), shocks = Oblique.ShockCapturing(flux = Oblique.HLLCFlux()))
    @test occursin("one ghost deep",
                   refusalOf(() -> testRun(Oblique.Problem(euler2, space2), Oblique.SSPRK3(),
                                           Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true)))))
    graded = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (2.0, 1))
    for s in keys(graded.boundaryGroup); Oblique.setBC!(graded, s, Oblique.SlipWall()); end
    @test occursin("graded", refusalOf(() -> testRun(Oblique.Problem(euler2, space2), Oblique.SSPRK3(), graded)))
    integ = testRun(Oblique.Problem(euler2, fdShocks(Oblique.Ducros())), Oblique.SSPRK3(), box())
    @test occursin("; shocks ShockCapturing{TENO{Characteristic},HLLCFlux", Oblique.equationSignature(integ))
    plain = testRun(Oblique.Problem(euler2, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())), Oblique.SSPRK3(), box())
    @test !occursin("shocks", Oblique.equationSignature(plain))
    @test !occursin("positivity", Oblique.equationSignature(plain))
    limited = testRun(Oblique.Problem(euler2, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(),
                                                           positivity = Oblique.PositivityLimiter())), Oblique.SSPRK3(), box())
    @test occursin("positivity PositivityLimiter", Oblique.equationSignature(limited))
    @test occursin("no density and pressure",
                   refusalOf(() -> testRun(Oblique.Problem(burgers,
                                                       Oblique.PointValueFD(order = 2, flux = Oblique.GodunovFlux(),
                                                                        positivity = Oblique.PositivityLimiter())),
                                           Oblique.SSPRK3(), box())))
  end

  @testset "its loop bodies could run on a device" begin
    checked = Oblique.CheckedExec()
    euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    g = Oblique.CartesianGrid([20, 16], [0.0, 0.0], [1.0, 1.0])
    for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
    integ = Oblique.init(Oblique.Problem(euler2, fdShocks((Oblique.Ducros(), Oblique.TENOSensor()))), Oblique.SSPRK3(), g;
                     exec = checked, ws = Oblique.Workspace(300 * max(g.nCells, g.nFaces); T = Float32),
                     control = Oblique.StepControl(cfl = 0.4))
    for c = 1:g.nCells
      p = sum(abs2, Oblique.cellCentroid(g, c) .- 0.5) < 0.15^2 ? 1.0e6 : 1.0e5
      Oblique.setConservedFromPrimitive!(euler2, integ.U, c, 1.0, [0.0, 0.0], p / TEST_GAS.R, Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:3; Oblique.step!(integ, Inf); end
    rep = checked.report
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# A Riemann closure: the face between the last two cells before a condition
# takes a Riemann flux. A lean hydrogen flame's burnt gas, a uniform stream at
# 1 m/s and 1425 K, on a strip periodic across between a non-reflecting inlet
# and outlet, a pressure pulse varying across it: at order 6 under KEEP's flux
# the outlet's transverse terms grow a transverse velocity there, an e-fold a
# microsecond, and the run fails; with HLLC at that one face per end the pulse
# leaves and the strip settles.
const CLOSURE_GAS = Oblique.IdealGas(Cp = 1400.0, gamma = 1.3)
const CLOSURE_D0  = 6.2e-4

function closureStrip(space; nx = 80, ny = 39, nRanks = 1, procs = (1, 1))
  h, len = CLOSURE_D0 / 5, 16CLOSURE_D0
  physics = Oblique.NavierStokes(dim = 2, thermo = CLOSURE_GAS,
                             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(5.0e-5), Pr = 0.7))
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.SSPRK3()
  dec = Oblique.CartesianDecomposition([nx, ny], [0.0, 0.0], [len, ny * h]; nRanks = nRanks, procs = procs,
                                   periodic = (false, true), haloDepth = Oblique.haloDepth(problem, scheme))
  return problem, scheme, dec, len
end

function closureRun!(problem, scheme, grid, len; exec = Oblique.SerialExec(), T = Float64)
  Oblique.setBC!(grid, :left, Oblique.NonReflectingInlet(velocity = [1.0, 0.0], temperature = 1425.0, length = len,
                                                 sigma = 40.0))
  Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = len))
  integ = Oblique.init(problem, scheme, grid; exec = exec,
                   ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces); T = T),
                   control = Oblique.StepControl(cfl = 1.0, endPolicy = Oblique.LandOnEnd()))
  physics = problem.physics
  rho0 = 1.0e5 / (CLOSURE_GAS.R * 1425.0)
  for c in Oblique.ownedCells(grid)
    x, y = Oblique.cellCentroid(grid, c)
    p = 1.0e5 + 300.0 * exp(-((x - 5CLOSURE_D0) / CLOSURE_D0)^2) * (1 + 0.5 * cos(2pi * y / (39 * CLOSURE_D0 / 5)))
    rho = rho0 * (p / 1.0e5)^(1 / 1.3)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [1.0, 0.0], p / (rho * CLOSURE_GAS.R), Float64[])
  end
  Oblique.sync!(integ)
  return integ
end

# The largest transverse speed over a run to tEnd, and whether it failed.
function closureHistory(space, tEnd)
  problem, scheme, dec, len = closureStrip(space)
  integ = closureRun!(problem, scheme, Oblique.partitionedGrid(dec, 0), len)
  L = Oblique.layout(problem.physics)
  own = Oblique.ownedCells(integ.grid)
  vmax = 0.0
  while integ.t < tEnd
    try
      Oblique.step!(integ, tEnd)
    catch
      return vmax, true, integ
    end
    vmax = max(vmax, maximum(abs(integ.V[c, L.iu[2]]) for c in own))
  end
  return vmax, false, integ
end

@asfunction @testset "pointValueFD: a Riemann closure holds a non-reflecting outlet" begin
  keep = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())
  closed = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), closure = Oblique.RiemannClosure(Oblique.HLLCFlux()))
  @test keep.closure === Oblique.SplitClosure()

  grown, _, _ = closureHistory(keep, 5.0e-5)
  @test grown > 10.0
  held, failed, integ = closureHistory(closed, 1.0e-4)
  @test !failed && held < 1.0
  L = Oblique.layout(integ.problem.physics)
  @test maximum(abs(integ.V[c, L.iP] - 1.0e5) for c in Oblique.ownedCells(integ.grid)) < 50.0

  # A uniform stream is steady under it.
  problem, scheme, dec, len = closureStrip(closed)
  g = Oblique.partitionedGrid(dec, 0)
  u = closureRun!(problem, scheme, g, len)
  rho0 = 1.0e5 / (CLOSURE_GAS.R * 1425.0)
  for c in Oblique.ownedCells(g)
    Oblique.setConservedFromPrimitive!(problem.physics, u.U, c, rho0, [1.0, 0.0], 1425.0, Float64[])
  end
  Oblique.sync!(u)
  U0 = u.U[Oblique.ownedCells(g), :]
  for _ = 1:20
    Oblique.step!(u, Inf)
  end
  scale = max.(maximum(abs, U0; dims = 1), maximum(abs, U0[:, 1]))
  @test maximum(abs.(u.U[Oblique.ownedCells(g), :] .- U0) ./ scale) < 1.0e-12

  # What it refuses, and the signature naming it only where it is stated.
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  box = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0])
  for s in keys(box.boundaryGroup); Oblique.setBC!(box, s, Oblique.SlipWall()); end
  msg = refusalOf(() -> testRun(Oblique.Problem(euler2, Oblique.PointValueFD(order = 2, flux = Oblique.HLLCFlux(),
                                                    closure = Oblique.RiemannClosure(Oblique.HLLCFlux()))),
                                Oblique.SSPRK3(), box))
  @test occursin("has no face of its own", msg)
  msg = refusalOf(() -> testRun(Oblique.Problem(euler2, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(),
                                                    closure = Oblique.RiemannClosure(Oblique.KEEPFlux()))),
                                Oblique.SSPRK3(), box))
  @test occursin("adds no dissipation", msg)
  sig(space) = Oblique.equationSignature(Oblique.Problem(euler2, space), Oblique.SSPRK3(), Float64, 2)
  @test occursin("; closure RiemannClosure{HLLCFlux}", sig(closed))
  @test !occursin("closure", sig(keep))
end

@asfunction @testset "pointValueFD: a Riemann closure decomposed bit for bit, and on a device" begin
  closed = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), closure = Oblique.RiemannClosure(Oblique.HLLCFlux()))
  run(problem, scheme, g, len) = (integ = closureRun!(problem, scheme, g, len);
                                  for _ = 1:30; Oblique.step!(integ, Inf); end; integ)
  problem, scheme, dec1, len = closureStrip(closed)
  one = run(problem, scheme, Oblique.partitionedGrid(dec1, 0), len)
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  for (nR, procs) in ((2, (2, 1)), (2, (1, 2)))
    _, _, dec, _ = closureStrip(closed; nRanks = nR, procs = procs)
    grids, world = Oblique.loopbackGrids(dec)
    integs = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      integs[r] = run(problem, scheme, grids[r], len)
    end
    @test all(integs[r].t == one.t for r = 1:nR)
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
              for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end

  # The closure's face loop: admissible, allocating nothing, widening nothing in
  # Float32.
  checked = Oblique.CheckedExec()
  device = closureRun!(problem, scheme, Oblique.partitionedGrid(dec1, 0), len; exec = checked, T = Float32)
  for _ = 1:3
    Oblique.step!(device, Inf)
  end
  @test eltype(device.U) === Float32
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end
