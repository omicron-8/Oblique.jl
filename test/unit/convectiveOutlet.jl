# The convective outlet: 'd(phi)/dt + U_c d(phi)/dn = 0' at each face for the
# velocity and the scalars, in PISO's own time derivative, the faces' values the
# scheme's state, and the pressure held as 'PressureOutlet' holds it or free,
# the outflow then balanced by an ordered sum over the faces.

const HELD = Oblique.ConvectiveOutlet(pressure = 0.0)
const FREE = Oblique.ConvectiveOutlet()

# A stream along a box periodic across, a transverse velocity and a dye in one
# Gaussian at x = 0.7 carried by it, the cells 1/N square; 'L' long, with an
# inflow at the left, the outlet at the right and on a grid given 'sides', the
# conditions of the other sides it has. Its steps land on the times asked for
# unless 'cfl' is given, and a decomposed run is synced in lockstep instead.
function outletWave(L, N; outlet = Oblique.ConvectiveOutlet(pressure = 0.0), convection = Oblique.Central(),
                    timeDerivative = Oblique.BackwardEuler(), mu = 1.0e-3, uniform = false,
                    scheme = nothing, exec = Oblique.SerialExec(), T = Float64, grid = nothing,
                    sides = (), cfl = 1e6, sync = true)
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = mu,
                                                       passiveScalars = 1, diffusivity = mu),
                        Oblique.PressureVelocityFV(convection = convection, scalarConvection = convection,
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = grid === nothing ?
      Oblique.CartesianGrid([round(Int, L * N), 2], [0.0, 0.0], [L, 2 / N]; periodic = (false, true)) : grid
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [uniform ? 1.0 : 0.0]))
  Oblique.setBC!(g, :right, outlet)
  for (name, bc) in sides
    haskey(g.boundaryGroup, name) && Oblique.setBC!(g, name, bc)
  end
  scheme = scheme === nothing ?
           Oblique.PISO(pressureSolver = Oblique.DirectLU(), timeDerivative = timeDerivative,
                    momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-14)) : scheme
  integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(300 * g.nCells; T = T), exec = exec,
                   control = Oblique.StepControl(cfl = cfl, endPolicy = Oblique.LandOnEnd()))
  U = zeros(size(integ.U)...)
  for c = 1:g.nCells
    w = exp(-((Oblique.cellCentroid(g, c)[1] - 0.7) / 0.1)^2)
    U[c, 1] = 1.0
    U[c, 2] = uniform ? 0.0 : w
    U[c, 4] = uniform ? 1.0 : w
  end
  copyto!(integ.U, U)
  sync && Oblique.sync!(integ)
  return integ
end

# Steps of 'Co / N' landing on each multiple of it to 'tEnd', and the reflection:
# the box 1 long less one 2 long over its cells, the transverse velocity's and
# the dye's, its rms the largest over the steps, or the field at the end.
function outletReflection(N, courant; tEnd = 1.0, field = false, kw...)
  s = outletWave(1.0, N; kw...)
  l = outletWave(2.0, N; kw..., outlet = Oblique.PressureOutlet(pressure = 0.0))
  own = Oblique.ownedCells(s.grid)
  key(g, c) = round.(Int, 4N .* Oblique.cellCentroid(g, c))
  long = Dict(key(l.grid, c) => c for c in Oblique.ownedCells(l.grid))
  at = [long[key(s.grid, c)] for c in own]
  dt = courant / N
  worst = 0.0
  for k = 1:round(Int, tEnd / dt)
    Oblique.step!(s, k * dt); Oblique.step!(l, k * dt)
    R = s.U[own, [2, 4]] .- l.U[at, [2, 4]]
    worst = max(worst, sqrt(sum(abs2, R) / length(R)))
  end
  return field ? s.U[own, [2, 4]] .- l.U[at, [2, 4]] : worst
end

outletRun!(integ, n) = (Oblique.sync!(integ); for _ = 1:n; Oblique.step!(integ); end; Oblique.sync!(integ); integ)

# The outlet's faces' values and the cells beside them: u, v and the dye.
function outletFaceValues(integ, name = :right)
  g, cache = integ.grid, integ.data.cache
  grp = g.boundaryGroup[name]
  ib  = [i for i = 1:grp.nf if Oblique.isOwned(g, grp.bcell[i])]
  faces = [cache.outletValues[grp.bface[i], k] for i in ib, k = 1:3]
  cells = [integ.U[grp.bcell[i], k] for i in ib, k in (1, 2, 4)]
  return faces, cells
end

# A uniform stream is steady through the outlet, exactly: the outlet's share of
# each row is a difference of the cell and the face, and a Krylov solve started
# at the answer has no residual; a free outlet's balance sums the same faces'
# fluxes in and out, so it scales nothing. Under either convection and time
# derivative, with each face's own speed and a stated one, held and free, the
# faces' values are the cells'.
@asfunction @testset "A convective outlet keeps a uniform stream exactly" begin
  for td in (Oblique.BackwardEuler(), Oblique.BDF2()), convection in (Oblique.Upwind(), Oblique.Central()),
      outlet in (HELD, Oblique.ConvectiveOutlet(pressure = 0.0, speed = 0.8), FREE,
                 Oblique.ConvectiveOutlet(speed = 0.8))
    scheme = directPISO(timeDerivative = td)
    integ = outletWave(1.0, 16; outlet, convection, scheme, uniform = true)
    U0 = copy(integ.U)
    for k = 1:12
      Oblique.step!(integ, k * 0.5 / 16)
    end
    Oblique.sync!(integ)
    own = Oblique.ownedCells(integ.grid)
    @test integ.U[own, :] == U0[own, :]
    faces, cells = outletFaceValues(integ)
    @test faces == cells
  end
end

# A plane wave of the transverse velocity and of a dye leaves through the
# outlet, under central convection, whose face value reads the ghost: its
# reflection, against a box twice as long, is a thirtieth of PressureOutlet's
# and falls at second order with the mesh, the order of the face's own
# difference. In the step it converges to that of the semi-discrete relation,
# at second order under BDF2, which reads the level before the step's start.
@asfunction @testset "A plane wave leaves through a convective outlet" begin
  for td in (Oblique.BackwardEuler(), Oblique.BDF2())
    r32 = outletReflection(32, 0.5; timeDerivative = td)
    r64 = outletReflection(64, 0.5; timeDerivative = td)
    p64 = outletReflection(64, 0.5; timeDerivative = td, outlet = Oblique.PressureOutlet(pressure = 0.0))
    @test r64 < p64 / 25                          # 1.88e-4 against 7.04e-3; BDF2 3.11e-4, 9.70e-3
    @test log2(r32 / r64) > 1.9                   # 2.30; BDF2 3.02
  end
  R = [outletReflection(64, co; tEnd = 0.4, field = true, timeDerivative = Oblique.BDF2())
       for co in (0.8, 0.4, 0.2)]
  E = [sqrt(sum(abs2, R[i] .- R[i+1]) / length(R[i])) for i = 1:2]
  @test 1.8 < log2(E[1] / E[2]) < 2.2             # 1.99
end

# Marched to rest, the outlet is a zero gradient to round-off, and the flow is
# PressureOutlet's: the outlet's share of a row is its face's time derivative,
# which a steady flow has none of, and PISO's coupling takes the zero gradient's.
@asfunction @testset "A steady outlet is a zero gradient" begin
  function channel(outlet, td)
    problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.05,
                                                         passiveScalars = 1, diffusivity = 0.05),
                          Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    grid = Oblique.CartesianGrid([24, 12], [0.0, 0.0], [2.0, 1.0])
    Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = x -> (4 * x[2] * (1 - x[2]) + 0.5, 0.0),
                                              Z = [1.0]))
    Oblique.setBC!(grid, :right, outlet)
    Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
    Oblique.setBC!(grid, :top, Oblique.NoSlipWall(velocity = [0.3, 0.0]))
    scheme = directPISO(timeDerivative = td,
                        momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-15))
    integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(300 * grid.nCells),
                     control = Oblique.StepControl(cfl = 4.0))
    fill!(integ.U, 0.0)
    integ.U[:, 1] .= 1.0
    Oblique.sync!(integ)
    Oblique.solve!(integ, 40.0)
    return integ
  end
  for td in (Oblique.BackwardEuler(), Oblique.BDF2())
    p = channel(Oblique.PressureOutlet(pressure = 0.0), td)
    c = channel(Oblique.ConvectiveOutlet(pressure = 0.0), td)
    own = Oblique.ownedCells(c.grid)
    @test maximum(abs.(c.U[own, :] .- p.U[own, :])) < 1e-13      # 5e-15
    faces, cells = outletFaceValues(c)
    @test maximum(abs.(faces .- cells)) < 1e-14                   # 6e-17
  end
end

# The faces' values are the scheme's state, in the restart file as face arrays
# a variable each, under BDF2 the previous level's too, a boundary face keyed by
# its inside cell: stopped, written, rebuilt, read and continued, the run is
# the uninterrupted one bit for bit and writes its file byte for byte, serially
# and from two ranks' pieces, under Jacobi, whose decomposed run is serial's.
@asfunction @testset "A convective outlet continues from a restart" begin
  dir = mktempdir()
  bytes(d) = read(joinpath(d, "restart8.obq"))
  N, x0, x1 = [16, 4], [0.0, 0.0], [1.0, 0.25]
  for td in (Oblique.BackwardEuler(), Oblique.BDF2()), outlet in (HELD, FREE)
    tdName = string(nameof(typeof(td))) * (Oblique.holdsPressure(outlet) ? "held" : "free")
    jacobi = Oblique.PISO(timeDerivative = td, momentumSolver = Oblique.Jacobi(nSweeps = 30),
                      pressureSolver = Oblique.Jacobi(nSweeps = 200))
    box() = Oblique.CartesianGrid(N, x0, x1)
    run(g, scheme) = outletWave(1.0, 16; grid = g, scheme, outlet, timeDerivative = td, cfl = 0.8,
                                sync = false,
                                sides = (:top => Oblique.SlipWall(), :bottom => Oblique.SlipWall()))
    for (label, scheme) in (("serially", directPISO(timeDerivative = td)), ("Jacobi", jacobi))
      d = joinpath(dir, tdName * label)
      full = outletRun!(run(box(), scheme), 8)
      Oblique.writeRestart(full, joinpath(d, "full"))
      half = outletRun!(run(box(), scheme), 4)
      path = Oblique.writeRestart(half, joinpath(d, "half"))
      @test Oblique.openRestartFile(f -> Oblique.hasSection(f, "face.outlet3"), path)
      @test Oblique.openRestartFile(f -> Oblique.hasSection(f, "face.previousOutlet1"), path) == (td isa Oblique.BDF2)
      cont = run(box(), scheme)
      Oblique.readRestart!(cont, joinpath(d, "half"), 4)
      outletRun!(cont, 4)
      Oblique.writeRestart(cont, joinpath(d, "cont"))
      @test cont.U == full.U
      @test bytes(joinpath(d, "cont")) == bytes(joinpath(d, "full"))
    end

    # Two ranks' pieces, the outlet's faces on both, read serially.
    d = joinpath(dir, tdName * "two")
    full = outletRun!(run(box(), jacobi), 8)
    Oblique.writeRestart(full, joinpath(d, "full"))
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 2, procs = (1, 2),
                                     haloDepth = Oblique.haloDepth(full.problem, jacobi))
    grids, world = Oblique.loopbackGrids(dec)
    integs = [run(g, jacobi) for g in grids]
    Oblique.lockstep(world) do r
      outletRun!(integs[r], 4)
      Oblique.writeRestart(integs[r], joinpath(d, "two"))
    end
    cont = run(box(), jacobi)
    Oblique.readRestart!(cont, joinpath(d, "two"), 4)
    outletRun!(cont, 4)
    Oblique.writeRestart(cont, joinpath(d, "cont"))
    @test cont.U == full.U
    @test bytes(joinpath(d, "cont")) == bytes(joinpath(d, "full"))
  end
end

# Decomposed across the outlet and along it, the run is serial's bit for bit
# under Jacobi at a fixed sweep count, and to the tolerance under the default
# solvers: each face's relation is its own, read by the rank owning its cell,
# and a free outlet's balance sums every rank's faces in the order of their keys.
@asfunction @testset "A convective outlet decomposed" begin
  N, x0, x1 = [16, 8], [0.0, 0.0], [1.0, 0.5]
  jacobi = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  default = Oblique.PISO(timeDerivative = Oblique.BDF2())
  runOf(g, scheme, outlet) =
    outletWave(1.0, 16; grid = g, scheme, outlet, convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
               cfl = 0.8, sync = false,
               sides = (:top => Oblique.NoSlipWall(), :bottom => Oblique.NoSlipWall(velocity = [0.5, 0.0])))
  for outlet in (HELD, FREE), scheme in (jacobi, default)
    run(g, scheme) = runOf(g, scheme, outlet)
    serial = outletRun!(run(Oblique.CartesianGrid(N, x0, x1), scheme), 8)
    g0  = serial.grid
    ref = Dict(Oblique.globalCellId(g0, c) => serial.U[c, :] for c = 1:g0.nCells if Oblique.isOwned(g0, c))
    for (nR, procs) in ((2, (2, 1)), (2, (1, 2)), (4, (2, 2)))
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                       haloDepth = Oblique.haloDepth(serial.problem, scheme))
      grids, world = Oblique.loopbackGrids(dec)
      integs = [run(g, scheme) for g in grids]
      Oblique.lockstep(world) do r
        outletRun!(integs[r], 8)
      end
      worst = maximum(maximum(abs, integs[r].U[c, :] .- ref[Oblique.globalCellId(g, c)])
                      for (r, g) in enumerate(grids) for c = 1:g.nCells if Oblique.isOwned(g, c))
      scheme === jacobi ? (@test worst == 0.0) : (@test worst <= 1e-8)
    end
  end
end

# Every loop body the outlet adds is admissible on a device, allocates nothing
# and widens nothing in Float32, and a Float32 run follows the Float64 one.
@asfunction @testset "A convective outlet: admissible on a device, and in Float32" begin
  for outlet in (HELD, FREE)
  results = Dict{DataType,Matrix{Float64}}()
  for T in (Float64, Float32)
    exec  = Oblique.CheckedExec()
    integ = outletWave(1.0, 16; exec, T, outlet, timeDerivative = Oblique.BDF2(), convection = Oblique.Central(),
                       scheme = Oblique.PISO(timeDerivative = Oblique.BDF2(), pressureSolver = Oblique.DirectLU(),
                                         momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(),
                                                                       tol = 1e-6)))
    for k = 1:8
      Oblique.step!(integ, k * 0.5 / 16)
    end
    Oblique.sync!(integ)
    results[T] = Float64.(integ.U[Oblique.ownedCells(integ.grid), [1, 2, 4]])
    rep = exec.report
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
  end
  @test maximum(abs.(results[Float32] .- results[Float64])) < 1e-5
  end
end

# Each owned cell's net outflow, the largest over the largest face flux: a free
# outlet's balance leaves the pinned reference cell nothing to absorb.
function outletContinuity(integ)
  g, phi = integ.grid, integ.data.cache.flux
  worst = maximum(abs(sum(sgn * phi[f] for (f, sgn) in (Oblique.cellFace(g, c, i)
                                                         for i = 1:Oblique.nCellFaces(g, c))))
                  for c in Oblique.ownedCells(g))
  return worst / maximum(abs, phi)
end

# A Lamb-Oseen vortex carried by a unit stream through a box periodic across,
# its swirl peaking at 0.3, from rest in pressure; 'L' long.
function outletVortex(L, N, outlet)
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1e-3),
                        Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = Oblique.CartesianGrid([round(Int, L * N), N], [0.0, -0.5], [L, 0.5]; periodic = (false, true))
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(g, :right, outlet)
  integ = Oblique.init(problem, directPISO(timeDerivative = Oblique.BDF2()), g;
                   ws = Oblique.Workspace(300 * g.nCells),
                   control = Oblique.StepControl(cfl = 1e6, endPolicy = Oblique.LandOnEnd()))
  rc = 0.1
  Gamma = 0.3 * 2pi * 1.1209 * rc / (1 - exp(-1.1209^2))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 1] = 1.0
    for k = -3:3
      dx, dy = x[1] - 0.5, x[2] - k
      r = sqrt(dx^2 + dy^2)
      ut = Gamma / (2pi * r) * (1 - exp(-(r / rc)^2))
      integ.U[c, 1] -= ut * dy / r
      integ.U[c, 2] += ut * dx / r
    end
  end
  Oblique.sync!(integ)
  return integ
end

# The vortex's velocity in the box 1 long less the one 4 long, rms over the
# swirl's peak, as its centre reaches 'centres'.
function vortexDifference(N, outlet, centres)
  s, l = outletVortex(1.0, N, outlet), outletVortex(4.0, N, Oblique.PressureOutlet(pressure = 0.0))
  own = Oblique.ownedCells(s.grid)
  key(g, c) = round.(Int, 4N .* (Oblique.cellCentroid(g, c) .+ [0.0, 1.0]))
  long = Dict(key(l.grid, c) => c for c in Oblique.ownedCells(l.grid))
  at = [long[key(s.grid, c)] for c in own]
  dt, k, out = 0.5 / N, 0, Float64[]
  for xc in centres
    while (k + 1) * dt <= xc - 0.5 + 1e-12
      k += 1
      Oblique.step!(s, k * dt); Oblique.step!(l, k * dt)
    end
    push!(out, sqrt(sum(abs2, s.U[own, 1:2] .- l.U[at, 1:2]) / length(own)) / 0.3)
  end
  return out, s
end

# A vortex leaving through the outlet, against the same vortex in a box four
# times as long: a held pressure flattens its pressure deficit at the plane,
# and the elliptic pressure carries that upstream, so while it crosses the held
# convective outlet is PressureOutlet's within a seventh, better only once it
# has gone; the free pressure lets the deficit through, a quarter to an eighth
# of PressureOutlet's difference. Continuity holds to round-off in every cell,
# the reference cell the balance pins included.
@asfunction @testset "A vortex leaves through a free outlet" begin
  centres = (1.0, 1.1, 1.6)
  p, _ = vortexDifference(32, Oblique.PressureOutlet(pressure = 0.0), centres)
  h, _ = vortexDifference(32, HELD, centres)
  f, run = vortexDifference(32, FREE, centres)
  @test all(abs.(h[1:2] ./ p[1:2] .- 1) .< 0.15)  # 2.84e-2, 3.80e-2 against 3.14e-2, 4.35e-2
  @test h[3] < p[3] / 2                           # 4.61e-3 against 1.22e-2
  @test all(f .< p ./ 3)                          # 4.16e-3, 1.14e-2, 1.56e-3
  @test outletContinuity(run) < 1e-12             # 2.8e-15
end

# A free outlet beside a held pressure: the level is fixed there, so nothing is
# balanced, and continuity holds to round-off through both.
@asfunction @testset "A free outlet beside a held pressure" begin
  integ = outletWave(1.0, 16; outlet = FREE, cfl = 0.8, scheme = directPISO(),
                     grid = Oblique.CartesianGrid([16, 4], [0.0, 0.0], [1.0, 0.25]),
                     sides = (:top => Oblique.PressureOutlet(pressure = 0.0), :bottom => Oblique.SlipWall()))
  outletRun!(integ, 8)
  @test !integ.data.cache.freeOutlet.balance
  @test all(isfinite, integ.U)
  @test outletContinuity(integ) < 1e-12
end

# The outlet is the incompressible flow's: every other physics refuses it by
# name when its run is built. A convective speed is an outflow's, so a negative
# one is refused, and so is an outlet attached after the run was made, whose
# operators carry no outlet.
@asfunction @testset "A convective outlet refused by name" begin
  refusal(grid, physics) =
    try Oblique.checkBoundaries(grid, physics); "" catch e; sprint(showerror, e) end
  grid = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.Zerograd())
  end
  Oblique.setBC!(grid, :right, Oblique.ConvectiveOutlet(pressure = 0.0))
  @test refusal(grid, Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.1)) == ""
  for physics in (Oblique.Euler(dim = 2, thermo = TEST_GAS),
                  Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                  Oblique.Burgers(direction = [1.0, 0.5]))
    @test occursin("'ConvectiveOutlet' on :right", refusal(grid, physics))
  end
  @test_throws ErrorException Oblique.ConvectiveOutlet(pressure = 0.0, speed = -1.0)

  integ = outletWave(1.0, 8; outlet = Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(integ.grid, :right, Oblique.ConvectiveOutlet(pressure = 0.0))
  @test_throws ErrorException Oblique.step!(integ, 0.05)
end

# A channel between walls from rest, a unit inflow: a free outlet's faces have
# no convective speed of their own to start with, so they take the cells'
# velocity and the balance spreads the inflow over them by area; the outflow
# is the inflow and continuity holds in every cell, under either time
# derivative and with a stated speed. Held, as PressureOutlet.
@asfunction @testset "A convective outlet starts from rest" begin
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.02),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  for td in (Oblique.BackwardEuler(), Oblique.BDF2()),
      outlet in (HELD, FREE, Oblique.ConvectiveOutlet(speed = 1.0))
    g = Oblique.CartesianGrid([32, 8], [0.0, 0.0], [4.0, 1.0])
    Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
    Oblique.setBC!(g, :right, outlet)
    Oblique.setBC!(g, :top, Oblique.NoSlipWall())
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
    integ = Oblique.init(problem, directPISO(timeDerivative = td), g; ws = Oblique.Workspace(300 * g.nCells),
                     control = Oblique.StepControl(cfl = 0.8, maxStep = 0.05))
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    Oblique.solve!(integ, 2.0)
    grp = g.boundaryGroup[:right]
    phi = integ.data.cache.flux
    @test abs(sum(phi[grp.bface[i]] for i = 1:grp.nf) - 1.0) < 1e-12
    @test outletContinuity(integ) < 1e-12                      # 3e-16
    @test integ.U[grp.bcell[grp.nf ÷ 2], 1] > 1.3              # 1.459, the profile developing
  end
end

# A stream through a box periodic across, a band entering through the upper
# half of the outlet at half its speed and carrying a dye: a free outlet's
# faces the flow enters take the cells' velocity, so they follow the flow
# inside, and the band is flushed out under every outlet, the stream uniform
# again and the dye gone, within its bounds to round-off under backward Euler
# and, under BDF2, which does not keep the band's jump bounded, as far below as
# PressureOutlet's 2.8e-5. Taking the faces' own convected velocity there, the
# floor holds it: the faces enter for good and the stream jets through the
# rest, between -0.5 and 3.2.
@asfunction @testset "Backflow through a convective outlet" begin
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                       passiveScalars = 1, diffusivity = 1e-4),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               scalarConvection = Oblique.Upwind(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  for td in (Oblique.BackwardEuler(), Oblique.BDF2()),
      outlet in (Oblique.PressureOutlet(pressure = 0.0), HELD, FREE, Oblique.ConvectiveOutlet(speed = 1.0))
    g = Oblique.CartesianGrid([32, 16], [0.0, -0.5], [2.0, 0.5]; periodic = (false, true))
    Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [0.0]))
    Oblique.setBC!(g, :right, outlet)
    integ = Oblique.init(problem, directPISO(timeDerivative = td), g; ws = Oblique.Workspace(300 * g.nCells),
                     control = Oblique.StepControl(cfl = 0.8))
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      band = x[1] > 1.5 && x[2] > 0
      integ.U[c, 1] = band ? -0.5 : 1.0
      integ.U[c, 4] = band ? 1.0 : 0.0
    end
    Oblique.sync!(integ)
    grp = g.boundaryGroup[:right]
    own = Oblique.ownedCells(g)
    entering() = (phi = integ.data.cache.flux;
                  count(i -> (f = grp.bface[i]; c = grp.bcell[i];
                              (Oblique.LCell(g, f) == c ? phi[f] : -phi[f]) < 0), 1:grp.nf))
    Oblique.step!(integ)
    outlet isa Oblique.ConvectiveOutlet && !Oblique.holdsPressure(outlet) && @test entering() == 8
    lo, hi = 0.0, 1.0
    for t = 0.5:0.5:6.0
      Oblique.solve!(integ, t)
      a, b = extrema(integ.U[own, 4])
      lo, hi = min(lo, a), max(hi, b)
    end
    @test entering() == 0
    @test all(abs.(integ.U[own, 1] .- 1) .< 1e-3)
    @test maximum(integ.U[own, 4]) < 1e-3                     # flushed
    @test hi <= 1 + 1e-12
    @test td isa Oblique.BDF2 ? lo > -5e-5 : lo > -1e-20     # 3.9e-5 at most; 4.7e-22
  end
end

# A channel on a tree that follows a dye leaving through the outlet, every
# 'interval' steps, from a level-4 tree refined to 5.
outletAdaptation(interval) =
  Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, 4); epsilon = 0.01),
                 minLevel = 3, maxLevel = 5, refineAbove = 0.2, coarsenBelow = 0.05,
                 interval = interval)

function outletTree(outlet, scheme; grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5),
                    callbacks = (), uniform = false)
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                       passiveScalars = 1, diffusivity = 1e-3),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               faceGradient = Oblique.Corrected(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = grid
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [uniform ? 1.0 : 0.0]))
  Oblique.setBC!(g, :right, outlet)
  for s in (:top, :bottom)
    haskey(g.boundaryGroup, s) && Oblique.setBC!(g, s, uniform ? Oblique.SlipWall() : Oblique.NoSlipWall())
  end
  integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(400 * g.nCells),
                   control = Oblique.StepControl(cfl = 0.8), callbacks = callbacks)
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 1] = 1.0
    integ.U[c, 4] = uniform ? 1.0 : ((x[1] - 0.7)^2 + (x[2] - 0.5)^2 < 0.04 ? 1.0 : 0.0)
  end
  return integ
end

# A regrid carries U alone: the faces' values are taken from the cells beside
# the outlet at the first step on the new mesh, as BDF2's previous level is
# begun again, and the free outlet's faces and balance are listed again for it.
# A uniform stream regrids exactly, so it survives every regrid exactly.
@asfunction @testset "A convective outlet through a regrid: a uniform stream exactly" begin
  band = Oblique.FunctionCriterion((x, l) -> abs(x[1] - 0.5) < 0.2 ? 1.0 : 0.0)
  ad   = Oblique.Adaptation(criterion = band, minLevel = 3, maxLevel = 5, refineAbove = 0.5,
                        coarsenBelow = 0.1, interval = 2)
  for outlet in (HELD, FREE), td in (Oblique.BackwardEuler(), Oblique.BDF2())
    integ = outletTree(outlet, directPISO(timeDerivative = td); uniform = true,
                       callbacks = (Oblique.Regrid(ad),))
    Oblique.sync!(integ)
    U0 = copy(integ.U[1, :])
    Oblique.solve!(integ, 0.3)
    own = Oblique.ownedCells(integ.grid)
    @test Oblique.levelHistogram(integ.grid)[4] > 0 && Oblique.levelHistogram(integ.grid)[6] > 0
    @test all(integ.U[c, :] == U0 for c in own)
  end
end

# A regridding run stopped and continued from a restart is the uninterrupted
# run bit for bit: from a file written just after a regrid, which holds no
# faces' values, the next step taking them from the cells as the uninterrupted
# run's does, and from one written between regrids, which holds them.
@asfunction @testset "A convective outlet through a regrid continues from a restart" begin
  dir = mktempdir()
  for outlet in (HELD, FREE)
    name = Oblique.holdsPressure(outlet) ? "held" : "free"
    scheme = directPISO(timeDerivative = Oblique.BDF2())
    callbacks(d) = (Oblique.Regrid(outletAdaptation(4)), Oblique.Restart(d; interval = 2))
    full = outletRun!(outletTree(outlet, scheme; callbacks = callbacks(joinpath(dir, name, "full"))), 12)
    file(n) = joinpath(dir, name, "full", "restart$n.obq")
    hasOutlet(n) = Oblique.openRestartFile(f -> Oblique.hasSection(f, "face.outlet1"), file(n))
    @test !hasOutlet(4) && hasOutlet(6)
    for n in (4, 6)
      d    = joinpath(dir, name, "cont$n")
      cont = outletTree(outlet, scheme; grid = Oblique.restartGrid(joinpath(dir, name, "full"), n),
                        callbacks = callbacks(d))
      @test Oblique.readRestart!(cont, joinpath(dir, name, "full"), n).step == n
      outletRun!(cont, 12 - n)
      @test cont.t == full.t
      @test cont.U == full.U
      @test read(joinpath(d, "restart12.obq")) == read(file(12))
    end
  end
end

# Decomposed, the regridding run is serial's bit for bit under Jacobi: the
# regrid's decision, the faces' values taken again and the free outlet's
# balance, listed again on each rank's new piece.
@asfunction @testset "A convective outlet through a regrid decomposed" begin
  scheme = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  for outlet in (HELD, FREE)
    serial = outletRun!(outletTree(outlet, scheme; callbacks = (Oblique.Regrid(outletAdaptation(2)),)), 10)
    ref = Dict(Oblique.globalCellId(serial.grid, c) => serial.U[c, :] for c in Oblique.ownedCells(serial.grid))
    @test length(ref) != 4^4
    for nR in (2, 3)
      gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
      depth = Oblique.haloDepth(serial.problem, scheme)
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = depth)
      integs = [outletTree(outlet, scheme; grid = g, callbacks = (Oblique.Regrid(outletAdaptation(2)),))
                for g in grids]
      Oblique.lockstep(world) do r
        outletRun!(integs[r], 10)
      end
      @test sum(length(Oblique.ownedCells(g)) for g in grids) == length(ref)
      worst = maximum(maximum(abs, integs[r].U[c, :] .- ref[Oblique.globalCellId(g, c)])
                      for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
      @test worst == 0.0
    end
  end
end
