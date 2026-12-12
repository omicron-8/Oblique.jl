# The laws of the wall and the wall models built on them.

# Lee and Moser's (2015) mean profile at Re_tau 5186, y+ and U+
# ('test/data/channel/LM_Channel_5200_mean_prof.dat').
function leeMoser5200()
  rows = [parse.(Float64, split(l)) for l in eachline(joinpath(@__DIR__, "..", "data", "channel",
                                                               "LM_Channel_5200_mean_prof.dat"))
          if !startswith(l, "%") && !isempty(strip(l))]
  return [r[1] for r in rows], [r[2] for r in rows]
end

# Each law is solved to round-off: Spalding's u+ at a y+ and back through his
# formula as he wrote it, and every law's friction velocity from a velocity at
# a distance, from a Reynolds number of the distance of 1e-2, deep in the
# viscous sublayer, to 1e8, its velocity and distance in wall units then on
# the law. Spalding's law is the viscous sublayer's u+ = y+ near the wall and
# the log law far from it.
@asfunction @testset "a law of the wall solved to round-off" begin
  S, R, L = Oblique.Spalding(), Oblique.Reichardt(), Oblique.LogLaw()
  for y in 10.0 .^ range(-1, 5, length = 61)
    @test Oblique.distancePlus(S, Oblique.velocityPlus(S, y)) ≈ y rtol = 1.0e-13
  end
  @test Oblique.velocityPlus(S, 0.0) === 0.0
  @test abs(Oblique.velocityPlus(S, 0.5) / 0.5 - 1) < 1.0e-4
  for y in (1.0e3, 1.0e4, 1.0e5)
    @test abs(Oblique.velocityPlus(S, y) - (log(y) / 0.4 + 5.5)) < 0.02
  end
  nu = 1.5e-5
  for law in (S, R, L), Re in 10.0 .^ range(-2, 8, length = 41), U in (0.3, 2.0, 70.0)
    y  = Re * nu / U
    ut = Oblique.frictionVelocity(law, U, y, nu)
    yp, up = y * ut / nu, U / ut
    if law isa Oblique.Spalding
      @test Oblique.distancePlus(law, up) ≈ yp rtol = 1.0e-12
    else
      @test Oblique.velocityPlus(law, yp) ≈ up rtol = 1.0e-12
    end
  end
  for law in (S, R, L)
    @test Oblique.frictionVelocity(law, 0.0, 1.0e-3, nu) === 0.0
  end
end

# Against Lee and Moser's DNS at Re_tau 5186, from the viscous sublayer to a
# fifth of the half height, where the law of the wall holds: Spalding's law
# within 3.1% everywhere, Reichardt's within 4.2%, and the log law in two
# layers within 5% but in the buffer layer, where it is a quarter out at
# y+ 11. Their constants are the classical ones, kappa 0.4 and B 5.5, which the
# DNS's log layer, kappa 0.384, falls below by 2% to 3% at y+ 100 to 1000.
@asfunction @testset "a law of the wall against Lee and Moser's channel" begin
  yp, up = leeMoser5200()
  keep = findall(y -> 0.1 <= y <= 0.2 * 5186, yp)
  worst(law, lo, hi) = maximum(abs(Oblique.velocityPlus(law, yp[i]) / up[i] - 1) for i in keep if lo <= yp[i] <= hi)
  @test worst(Oblique.Spalding(), 0.0, Inf) < 0.031
  @test worst(Oblique.Reichardt(), 0.0, Inf) < 0.042
  @test worst(Oblique.LogLaw(), 0.0, 5.0) < 0.05
  @test worst(Oblique.LogLaw(), 30.0, Inf) < 0.05
  @test worst(Oblique.LogLaw(), 5.0, 30.0) > 0.2
end

# Kader's thermal law is the conduction law Pr y+ in the viscous sublayer and
# his log law 2.12 ln(1 + y+) + beta(Pr) beyond, to the blending's e^(-1/G),
# 1 - 7e-7 at y+ 1000, increasing between.
@asfunction @testset "Kader's thermal law of the wall" begin
  K = Oblique.Kader()
  for Pr in (0.71, 1.0, 7.0)
    beta = (3.85 * cbrt(Pr) - 1.3)^2 + 2.12 * log(Pr)
    @test Oblique.temperaturePlus(K, 0.1 / Pr, Pr) ≈ 0.1 rtol = 1.0e-6
    @test Oblique.temperaturePlus(K, 1000.0, Pr) ≈ 2.12 * log(1001.0) + beta rtol = 1.0e-5
    T = [Oblique.temperaturePlus(K, y, Pr) for y in 10.0 .^ range(-1, 4, length = 101)]
    @test all(diff(T) .> 0)
  end
end

# Each is a loop body's: nothing allocated, a Float32 state's arithmetic its
# own, and the friction velocity in Float32 the Float64 one's to its precision.
@asfunction @testset "a law of the wall in a loop body" begin
  for law in (Oblique.Spalding(), Oblique.Reichardt(), Oblique.LogLaw())
    Oblique.frictionVelocity(law, 2.0, 1.0e-3, 1.5e-5)
    @test (@allocated Oblique.frictionVelocity(law, 2.0, 1.0e-3, 1.5e-5)) == 0
    u32 = Oblique.frictionVelocity(law, 2.0f0, 1.0f-3, 1.5f-5)
    @test u32 isa Float32
    @test u32 ≈ Oblique.frictionVelocity(law, 2.0, 1.0e-3, 1.5e-5) rtol = 1.0e-5
    @test Oblique.velocityPlus(law, 30.0f0) isa Float32
  end
  @test Oblique.temperaturePlus(Oblique.Kader(), 30.0f0, 0.71f0) isa Float32
  Oblique.temperaturePlus(Oblique.Kader(), 30.0, 0.71)
  @test (@allocated Oblique.temperaturePlus(Oblique.Kader(), 30.0, 0.71)) == 0
end

# A modelled wall in the compressible spaces: a stream along a wall holding its
# own temperature, its shear and heat flux at every face the law of the wall's
# at the cell's distance from it, summed over the wall as 'surfaceLoads'
# reports them, on the box, a graded box, a tree refined to the wall, skewed
# quadrilaterals and an inclined cut wall.
const WM_GAS   = Oblique.IdealGas(Cp = 1005.0, gamma = 1.4)
const WM_FLUID = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.71)

function wmStream(grid, wallName, U, T, Tw; model = Oblique.WallFunction(), subgrid = nothing,
                  shear = 0.0,
                  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                           faceGradient = Oblique.Corrected()),
                  exec = Oblique.SerialExec(), wsT = Float64)
  fluid = subgrid === nothing ? WM_FLUID :
          Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.71, subgrid = subgrid)
  physics = Oblique.NavierStokes(dim = grid.dim, thermo = WM_GAS, transport = fluid)
  for s in keys(grid.boundaryGroup)
    s == wallName && continue
    grid.boundaryGroup[s].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  Oblique.setBC!(grid, wallName, Oblique.NoSlipWall(temperature = Tw, model = model))
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; exec = exec,
                   ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces); T = wsT),
                   control = Oblique.StepControl(cfl = 0.4))
  rho = 1.0e5 / (WM_GAS.R * T)
  for c = 1:grid.nCells
    y = Oblique.cellCentroid(grid, c)[2]
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [U * (1 + shear * y); zeros(grid.dim - 1)],
                                   T, Float64[])
  end
  Oblique.sync!(integ)
  return integ, rho
end

# Quadrilaterals skewed along the wall and graded away from it, the wall flat.
function wmSkewed(nx, ny)
  vc = zeros(nx + 1, ny + 1, 2)
  for i in 1:nx+1, j in 1:ny+1
    y = 0.06 * ((j - 1) / ny)^1.3
    vc[i, j, 1] = 0.08 * (i - 1) / nx + 0.4 * y
    vc[i, j, 2] = y
  end
  return Oblique.UnstructGrid(vc)
end

function wmCut()
  g = Oblique.OctreeGrid([0.0, 0.0], [0.08, 0.08]; level = 4)
  Oblique.embedBoundary!(g, Oblique.Halfspace([0.0, 0.031], [sind(20.0), cosd(20.0)]);
                     names = Dict(Int8(1) => :wall))
  return g
end

# What the law of the wall gives the wall: each face's shear and heat at its
# cell's distance, half the face's 'gradientDistance', and the pressure's force
# apart.
function wmExpected(grid, wallName, U, T, Tw, rho)
  group = grid.boundaryGroup[wallName]
  mu, Pr = 1.8e-5, 0.71
  k = mu * WM_GAS.Cp / Pr
  fx, px, heat = 0.0, 0.0, 0.0
  for ib = 1:group.nf
    f, c = group.bface[ib], group.bcell[ib]
    (f <= Oblique.nComputedFaces(grid) && Oblique.isOwned(grid, c)) || continue
    A = Oblique.faceArea(grid, f)
    A > 0 || continue                                  # a face buried in the body
    y = Oblique.gradientDistance(grid, f) / 2
    n = Oblique.faceNormal(grid, f) * (Oblique.LCell(grid, f) == c ? 1.0 : -1.0)   # out of the flow
    Ut = sqrt(U^2 - (U * n[1])^2)
    ut = Oblique.frictionVelocity(Oblique.Spalding(), Ut, y, mu / rho)
    fx += A * rho * ut^2 * (U - U * n[1] * n[1]) / Ut
    px += A * 1.0e5 * n[1]
    yp = y * ut / (mu / rho)
    heat -= A * k * (Tw - T) / y * Pr * yp / Oblique.temperaturePlus(Oblique.Kader(), yp, Pr)
  end
  return fx, px, heat
end

@asfunction @testset "a modelled wall's shear and heat flux are the law's" begin
  builds = (("box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)), :bottom),
            ("graded box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false),
                                                   grading = (1.0, 3.0)), :bottom),
            ("tree", () -> Oblique.OctreeGrid([0.0, 0.0], [0.08, 0.08]; level = 3, maxLevel = 4,
                                          refine = (x, l) -> x[2] < 0.02), :bottom),
            ("skewed quadrilaterals", () -> wmSkewed(9, 7), :bottom),
            ("cut wall", wmCut, :wall))
  for (name, build, wall) in builds
    @testset "$name" begin
      for U in (10.0, 60.0)
        integ, rho = wmStream(build(), wall, U, 300.0, 350.0)
        loads = Oblique.surfaceLoads(integ, wall)
        fx, px, heat = wmExpected(integ.grid, wall, U, 300.0, 350.0, rho)
        # The pressure's part is 1e5 times the shear's; on a flat wall along x
        # it is zero, and on the inclined one its round-off is the test's.
        @test loads.force[1] - px ≈ fx rtol = (px == 0 ? 1.0e-12 : 1.0e-6)
        @test loads.heat ≈ heat rtol = 1.0e-12
      end
    end
  end
  # The finite-difference space at order 4 states its wall faces' flux alike.
  @testset "finite differences at order 4" begin
    piece = Oblique.partitionedGrid(Oblique.CartesianDecomposition([8, 6], [0.0, 0.0], [0.08, 0.06]; nRanks = 1,
                                                           procs = (1, 1), periodic = (true, false),
                                                           haloDepth = 4), 0)
    integ, rho = wmStream(piece, :bottom, 60.0, 300.0, 350.0;
                          space = Oblique.PointValueFD(order = 4, flux = Oblique.KEEPFlux()))
    loads = Oblique.surfaceLoads(integ, :bottom)
    fx, px, heat = wmExpected(integ.grid, :bottom, 60.0, 300.0, 350.0, rho)
    @test loads.force[1] ≈ fx rtol = 1.0e-12
    @test loads.heat ≈ heat rtol = 1.0e-12
  end
  # In the viscous sublayer, at y+ 0.6, the law's shear and conduction are the
  # resolved wall's, to the laws' departure from u+ = y+ and T+ = Pr y+ there.
  box() = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false))
  modelled, _ = wmStream(box(), :bottom, 1.0e-3, 300.0, 300.5)
  resolved, _ = wmStream(box(), :bottom, 1.0e-3, 300.0, 300.5; model = Oblique.ResolvedWall())
  a, b = Oblique.surfaceLoads(modelled, :bottom), Oblique.surfaceLoads(resolved, :bottom)
  @test a.force[1] ≈ b.force[1] rtol = 1.0e-4
  @test a.heat ≈ b.heat rtol = 1.0e-3
  # With no subgrid model, wall-modelled implicit LES, or with one acting in a
  # sheared stream, the wall's flux is the law's alike.
  withSGS, _ = wmStream(box(), :bottom, 60.0, 300.0, 350.0; shear = 20.0, subgrid = Oblique.Smagorinsky())
  without, _ = wmStream(box(), :bottom, 60.0, 300.0, 350.0; shear = 20.0)
  @test maximum(Oblique.eddyViscosity(withSGS)) > 0
  @test Oblique.surfaceLoads(withSGS, :bottom) == Oblique.surfaceLoads(without, :bottom)
end

# A modelled wall is refused by name on the Euler equations, which carry no
# viscous stress, and a model that is not a wall's is refused when the wall is
# built.
@asfunction @testset "a modelled wall is refused where it has nothing to state" begin
  g = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0])
  for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.NoSlipWall(model = Oblique.WallFunction())); end
  euler = Oblique.Problem(Oblique.Euler(dim = 2, thermo = WM_GAS),
                      Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                                       gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  @test occursin("Euler equations do not carry", refusalOf(() -> testRun(euler, Oblique.SSPRK3(), g)))
  @test_throws ErrorException Oblique.NoSlipWall(model = Oblique.Spalding())
end

# Decomposed bit for bit, its loop admissible in Float32, nothing allocated.
@asfunction @testset "a modelled wall decomposed and on a device" begin
  N, x0, x1 = [12, 8], [0.0, 0.0], [0.12, 0.08]
  physics = Oblique.NavierStokes(dim = 2, thermo = WM_GAS, transport = WM_FLUID)
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected())
  problem, scheme = Oblique.Problem(physics, space), Oblique.SSPRK3()
  function run(g)
    for s in keys(g.boundaryGroup)
      g.boundaryGroup[s].boundaryCondition isa Oblique.Periodic && continue
      Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = 320.0, model = Oblique.WallFunction()))
    end
    integ = testRun(problem, scheme, g)
    rho = 1.0e5 / (WM_GAS.R * 300.0)
    for c = 1:g.nCells
      y = Oblique.cellCentroid(g, c)[2]
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [40.0 * sin(pi * y / 0.08), 2.0], 300.0, Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:10; Oblique.step!(integ, Inf); end
    return integ
  end
  dec(nR, procs) = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, periodic = (true, false),
                                              haloDepth = Oblique.haloDepth(problem, scheme))
  one = run(Oblique.partitionedGrid(dec(1, (1, 1)), 0))
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  for (nR, procs) in ((2, (1, 2)), (2, (2, 1)))
    grids, world = Oblique.loopbackGrids(dec(nR, procs))
    integs = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      integs[r] = run(grids[r])
    end
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)] for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end
  checked = Oblique.CheckedExec()
  device, _ = wmStream(Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)), :bottom,
                       60.0, 300.0, 350.0; exec = checked, wsT = Float32)
  for _ = 1:3; Oblique.step!(device, Inf); end
  @test eltype(device.U) === Float32
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

# A modelled wall under PISO: each wall face's viscosity in the momentum
# operators the law's, so a stream along the wall feels the law's shear.
const WM_RHO, WM_NU = 1.0, 2.0e-3

wmStep!(integ, n) = (Oblique.sync!(integ); for _ = 1:n; Oblique.step!(integ); end; Oblique.sync!(integ); integ)

function wmPISOProblem(; f = 0.0, subgrid = Oblique.NoSubgrid(), heated = false)
  physics = heated ?
    Oblique.IncompressibleNavierStokes(dim = 2, density = WM_RHO, viscosity = WM_RHO * WM_NU,
                                   passiveScalars = 1, diffusivity = WM_NU / 0.71, subgrid = subgrid,
                                   force = Oblique.UniformForce([f, 0.0]),
                                   buoyancy = Oblique.Boussinesq(beta = 0.0, Tref = 0.0, gravity = [0.0, 0.0])) :
    Oblique.IncompressibleNavierStokes(dim = 2, density = WM_RHO, viscosity = WM_RHO * WM_NU,
                                   subgrid = subgrid, force = Oblique.UniformForce([f, 0.0]))
  return Oblique.Problem(physics, Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                     velocityCorrection = heated ? Oblique.FaceReconstruction() :
                                                                                   Oblique.CellGradient()))
end

# A stream along x at 'U' in every cell, its walls modelled, the rest slip.
function wmPISO(grid, walls; U = 10.0, problem = wmPISOProblem(), scheme = directPISO(), cfl = 0.5,
                maxStep = Inf, T = Float64, exec = Oblique.SerialExec(), Tw = nothing, model = Oblique.WallFunction())
  for s in keys(grid.boundaryGroup)
    grid.boundaryGroup[s].boundaryCondition isa Oblique.Periodic && continue
    Oblique.setBC!(grid, s, s in walls ? Oblique.NoSlipWall(model = model, temperature = Tw === nothing ? nothing : Tw[s]) :
                                     Oblique.SlipWall())
  end
  integ = pisoRun(grid, problem; scheme = scheme, cfl = cfl, maxStep = maxStep, T = T, exec = exec)
  fill!(integ.U, 0.0)
  integ.U[:, 1] .= U
  Oblique.sync!(integ)
  return integ
end

# The law's shear on a wall from each face's cell, the force on the wall along x.
function wmShear(grid, wall, U)
  group = grid.boundaryGroup[wall]
  fx = 0.0
  for ib = 1:group.nf
    f, c = group.bface[ib], group.bcell[ib]
    (f <= Oblique.nComputedFaces(grid) && Oblique.isOwned(grid, c)) || continue
    A = Oblique.faceArea(grid, f)
    A > 0 || continue
    y  = Oblique.gradientDistance(grid, f) / 2
    n  = Oblique.faceNormal(grid, f)
    u  = [U[c, 1], U[c, 2]]
    ut = u - (u' * n) * n
    Ut = sqrt(ut' * ut)
    ux = Oblique.frictionVelocity(Oblique.Spalding(), Ut, y, WM_NU)
    fx += A * WM_RHO * ux^2 * ut[1] / Ut
  end
  return fx
end

# The shear 'surfaceLoads' reports is the law's on every mesh, and the
# viscosity a step's momentum operators hold at a wall face is the law's at
# the step's start, 'rho u_tau^2 y / U_t'; in the viscous sublayer it is the
# fluid's.
@asfunction @testset "under PISO a modelled wall's faces hold the law's viscosity" begin
  builds = (("box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)), :bottom),
            ("graded box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false),
                                                   grading = (1.0, 3.0)), :bottom),
            ("tree", () -> Oblique.OctreeGrid([0.0, 0.0], [0.08, 0.08]; level = 3, maxLevel = 4,
                                          refine = (x, l) -> x[2] < 0.02), :bottom),
            ("skewed quadrilaterals", () -> wmSkewed(9, 7), :bottom),
            ("cut wall", wmCut, :wall))
  for (name, build, wall) in builds
    @testset "$name" begin
      integ = wmPISO(build(), (wall,); U = 10.0)
      g = integ.grid
      @test Oblique.surfaceLoads(integ, wall).force[1] ≈ wmShear(g, wall, integ.U) rtol = 1.0e-12
      U0 = copy(integ.U)
      Oblique.step!(integ)
      group = g.boundaryGroup[wall]
      mus = Float64[]
      for ib = 1:group.nf
        f, c = group.bface[ib], group.bcell[ib]
        (f <= Oblique.nComputedFaces(g) && Oblique.isOwned(g, c) && Oblique.faceArea(g, f) > 0) || continue
        y  = Oblique.gradientDistance(g, f) / 2
        ux = Oblique.frictionVelocity(Oblique.Spalding(), 10.0 * sqrt(1 - Oblique.faceNormal(g, f)[1]^2), y, WM_NU)
        push!(mus, integ.data.cache.viscosity[f] / (WM_RHO * ux^2 * y / (10.0 * sqrt(1 - Oblique.faceNormal(g, f)[1]^2))))
      end
      @test !isempty(mus) && maximum(abs.(mus .- 1)) < 1.0e-12
    end
  end
  slow = wmPISO(Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)), (:bottom,);
                U = 1.0e-4)
  Oblique.step!(slow)
  f = slow.grid.boundaryGroup[:bottom].bface[1]
  @test slow.data.cache.viscosity[f] ≈ WM_RHO * WM_NU rtol = 1.0e-4
end

# A channel between periodic ends driven by a uniform force, both walls
# modelled, the first cell at y+ 62.5: its steady state is the parabola the
# force drives through the fluid's viscosity, 'f/(2 mu) y (2h - y)', on a slip
# velocity at the first cell that the law's shear 'f h' gives. Started there it
# stays, each wall taking half the force over the channel, with no subgrid
# model, wall-modelled implicit LES, and with WALE's, which vanishes in a pure
# shear.
@asfunction @testset "under PISO a modelled channel's force is its walls' shear" begin
  f, h, L = 1.0, 1.0, 2.0
  for subgrid in (Oblique.NoSubgrid(), Oblique.WALE())
    @testset "$(nameof(typeof(subgrid)))" begin
      g = Oblique.CartesianGrid([4, 8], [0.0, 0.0], [L, 2h]; periodic = (true, false))
      integ = wmPISO(g, (:bottom, :top); U = 0.0, problem = wmPISOProblem(f = f, subgrid = subgrid))
      mu = WM_RHO * WM_NU
      y1 = 2h / 16
      u1 = sqrt(f * h / WM_RHO) * Oblique.velocityPlus(Oblique.Spalding(), y1 * sqrt(f * h / WM_RHO) / WM_NU)
      parabola(y) = f / (2mu) * y * (2h - y)
      for c = 1:g.nCells
        integ.U[c, 1] = u1 + parabola(Oblique.cellCentroid(g, c)[2]) - parabola(y1)
      end
      steady = copy(integ.U)
      wmStep!(integ, 20)
      own = Oblique.ownedCells(g)
      @test maximum(abs, integ.U[own, 1] .- steady[own, 1]) < 1.0e-9 * maximum(abs, steady[own, 1])
      @test maximum(abs, integ.U[own, 2]) < 1.0e-9 * maximum(abs, steady[own, 1])
      @test Oblique.surfaceLoads(integ, :bottom).force[1] ≈ f * L * h rtol = 1.0e-9
      @test Oblique.surfaceLoads(integ, :top).force[1] ≈ f * L * h rtol = 1.0e-9
    end
  end
end

# Decomposed bit for bit with Jacobi's fixed sweeps, restarted under BDF2 bit
# for bit, a heated wall's temperature at the thermal law's diffusivity, a
# modelled wall attached after the run was made refused by name, and on a
# device admissible in Float32.
@asfunction @testset "under PISO a modelled wall decomposed, restarted, heated and on a device" begin
  N, x0, x1 = [8, 8], [0.0, 0.0], [1.0, 1.0]
  problem = wmPISOProblem(f = 0.5, subgrid = Oblique.WALE())
  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  start!(integ) = (for c = 1:integ.grid.nCells
                     y = Oblique.cellCentroid(integ.grid, c)[2]
                     integ.U[c, 1] = 2.0 + sin(pi * y)
                     integ.U[c, 2] = 0.1 * sin(2pi * Oblique.cellCentroid(integ.grid, c)[1])
                   end; integ)
  dec(nR, procs) = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, periodic = (true, false),
                                              haloDepth = Oblique.haloDepth(problem, jacobi))
  one = wmStep!(start!(wmPISO(Oblique.partitionedGrid(dec(1, (1, 1)), 0), (:bottom, :top); problem = problem,
                              scheme = jacobi)), 6)
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  for (nR, procs) in ((2, (1, 2)), (2, (2, 1)))
    grids, world = Oblique.loopbackGrids(dec(nR, procs))
    integs = Vector{Any}(undef, nR)
    Oblique.lockstep(world) do r
      integs[r] = wmStep!(start!(wmPISO(grids[r], (:bottom, :top); problem = problem, scheme = jacobi)), 6)
    end
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(gr, c)] for (r, gr) in enumerate(grids)
              for c in Oblique.ownedCells(gr))
  end

  mktempdir() do d
    bdf2 = directPISO(timeDerivative = Oblique.BDF2())
    box() = Oblique.CartesianGrid(N, x0, x1; periodic = (true, false))
    full = wmStep!(start!(wmPISO(box(), (:bottom, :top); problem = problem, scheme = bdf2)), 6)
    half = wmStep!(start!(wmPISO(box(), (:bottom, :top); problem = problem, scheme = bdf2)), 3)
    Oblique.writeRestart(half, joinpath(d, "half"))
    cont = wmPISO(box(), (:bottom, :top); problem = problem, scheme = bdf2)
    Oblique.readRestart!(cont, joinpath(d, "half"), 3)
    wmStep!(cont, 3)
    own = Oblique.ownedCells(cont.grid)
    @test cont.U[own, :] == full.U[own, :]
  end

  heated = wmPISO(Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)),
                  (:bottom, :top); U = 10.0, problem = wmPISOProblem(heated = true),
                  Tw = Dict(:bottom => 1.0, :top => 0.0))
  heated.U[:, 4] .= 0.5
  wmStep!(heated, 1)
  group = heated.grid.boundaryGroup[:bottom]
  kappa = WM_NU / 0.71
  for ib = 1:group.nf
    f, c = group.bface[ib], group.bcell[ib]
    y  = Oblique.gradientDistance(heated.grid, f) / 2
    ux = Oblique.frictionVelocity(Oblique.Spalding(), abs(heated.U[c, 1]), y, WM_NU)
    Tp = Oblique.temperaturePlus(Oblique.Kader(), y * ux / WM_NU, WM_NU / kappa)
    @test heated.data.cache.diffusivities[1][f] ≈ WM_RHO * ux * y / Tp rtol = 1.0e-12
  end

  late = wmPISO(Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false)), ();
                problem = wmPISOProblem())
  Oblique.setBC!(late.grid, :bottom, Oblique.NoSlipWall(model = Oblique.WallFunction()))
  @test occursin("attached after this run was made", refusalOf(() -> Oblique.step!(late)))

  checked = Oblique.CheckedExec()
  device = wmPISO(Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)), (:bottom,);
                  problem = wmPISOProblem(heated = true), scheme = jacobi, exec = checked, T = Float32,
                  Tw = Dict(:bottom => 1.0))
  wmStep!(device, 2)
  @test eltype(device.U) === Float32
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

# The mixing-length law of an equilibrium layer: solved to round-off, the
# viscous sublayer's u+ = y+ and T+ = Pr y+, the log law's slopes 1/kappa and
# Prt/kappa and with Kawai and Larsson's constants an intercept of 5.14, its
# integral within 3e-4 of one on 2000 points from y+ 0.1 to 1e6, and within
# 1.4% of Lee and Moser's profile at Re_tau 5186, nearer than Spalding's law.
@asfunction @testset "the mixing-length law of an equilibrium layer" begin
  ML, nu = Oblique.MixingLength(), 1.5e-5
  for Re in 10.0 .^ range(-2, 8, length = 41), U in (0.3, 70.0)
    y  = Re * nu / U
    ut = Oblique.frictionVelocity(ML, U, y, nu)
    @test Oblique.velocityPlus(ML, y * ut / nu) ≈ U / ut rtol = 1.0e-12
  end
  @test Oblique.velocityPlus(ML, 0.1) ≈ 0.1 rtol = 1.0e-5
  @test Oblique.temperaturePlus(ML, 0.1, 0.71) ≈ 0.071 rtol = 1.0e-5
  @test (Oblique.velocityPlus(ML, 1.0e4) - Oblique.velocityPlus(ML, 1.0e3)) / log(10) ≈ 1 / 0.41 rtol = 2.0e-3
  @test (Oblique.temperaturePlus(ML, 1.0e4, 0.71) - Oblique.temperaturePlus(ML, 1.0e3, 0.71)) / log(10) ≈
        0.9 / 0.41 rtol = 2.0e-3
  @test abs(Oblique.velocityPlus(ML, 1.0e4) - log(1.0e4) / 0.41 - 5.14) < 0.01
  fine = Oblique.MixingLength(points = 2000)
  ys = 10 .^ range(-1, 6, length = 71)
  @test maximum(abs(Oblique.velocityPlus(ML, y) / Oblique.velocityPlus(fine, y) - 1) for y in ys) < 3.0e-4
  @test maximum(abs(Oblique.temperaturePlus(ML, y, 0.71) / Oblique.temperaturePlus(fine, y, 0.71) - 1) for y in ys) < 3.0e-4
  yp, up = leeMoser5200()
  keep = findall(y -> 0.1 <= y <= 0.2 * 5186, yp)
  @test maximum(abs(Oblique.velocityPlus(ML, yp[i]) / up[i] - 1) for i in keep) < 0.014
  @test_throws ErrorException Oblique.MixingLength(points = 2)
  Oblique.frictionVelocity(ML, 2.0, 1.0e-3, 1.5e-5)
  @test (@allocated Oblique.frictionVelocity(ML, 2.0, 1.0e-3, 1.5e-5)) == 0
  u32 = Oblique.frictionVelocity(ML, 2.0f0, 1.0f-3, 1.5f-5)
  @test u32 isa Float32
  @test u32 ≈ Oblique.frictionVelocity(ML, 2.0, 1.0e-3, 1.5e-5) rtol = 1.0e-5
end

# An equilibrium layer at a varying density, a gas at 1 bar on Sutherland's
# law: at low speed its shear is the mixing-length law's at the wall's
# properties; at Pr = Prt = 1 its heat flux is the Reynolds analogy's,
# 'cp T + U^2/2' linear in U across the layer, and an adiabatic wall recovers
# 'U^2 / (2 cp)', whatever the density and viscosity do; at Pr 0.71 the
# recovery factor lies between sqrt(Pr) and Pr^(1/3); its shear and heat flux
# converge with its points; in Float32 it is the Float64 one's; and it
# allocates nothing.
function wmLayer(phys, fluid, law, U, Th, Tw; h = 1.0e-3)
  L = Oblique.layout(phys)
  v = zeros(eltype(fluid.bulk), Oblique.nPrims(phys))
  v[L.iT], v[L.iP], v[L.iu[1]] = Th, 1.0e5, U
  return Oblique.equilibriumLayer(law, fluid, phys, Oblique.SmallVec(Tuple(v)), eltype(v)(U), eltype(v)(h), Tw)
end

@asfunction @testset "an equilibrium layer at a varying density" begin
  for (Pr, Prt) in ((0.71, 0.9), (1.0, 1.0))
    fluid = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = Pr)
    phys  = Oblique.NavierStokes(dim = 2, thermo = WM_GAS, transport = fluid)
    law   = Oblique.MixingLength(Prt = Prt)
    tau, q, _ = wmLayer(phys, fluid, law, 0.1, 300.0, 300.0)
    rho = 1.0e5 / (WM_GAS.R * 300.0)
    mu  = Oblique.cellViscosity(fluid.law, phys, Oblique.SmallVec(Tuple([300.0; zeros(Oblique.nPrims(phys) - 1)])))
    @test tau ≈ rho * Oblique.frictionVelocity(law, 0.1, 1.0e-3, mu / rho)^2 rtol = 1.0e-7
    if Pr == 1.0
      for (U, Th, Tw) in ((300.0, 320.0, 250.0), (500.0, 300.0, 300.0), (50.0, 300.0, 400.0))
        tau, q, _ = wmLayer(phys, fluid, law, U, Th, Tw)
        @test q ≈ tau * (WM_GAS.Cp * (Tw - Th) - U^2 / 2) / U rtol = 1.0e-11
      end
      tau, q, Tw = wmLayer(phys, fluid, law, 300.0, 320.0, nothing)
      @test q == 0
      @test Tw ≈ 320.0 + 300.0^2 / (2 * WM_GAS.Cp) rtol = 1.0e-13
    else
      _, _, Tw = wmLayer(phys, fluid, law, 300.0, 320.0, nothing)
      r = (Tw - 320.0) / (300.0^2 / (2 * WM_GAS.Cp))
      @test sqrt(0.71) < r < cbrt(0.71)
      coarse, fine = wmLayer(phys, fluid, law, 300.0, 320.0, 250.0),
                     wmLayer(phys, fluid, Oblique.MixingLength(Prt = Prt, points = 96), 300.0, 320.0, 250.0)
      @test coarse[1] ≈ fine[1] rtol = 1.0e-3
      @test coarse[2] ≈ fine[2] rtol = 1.0e-3
      phys32 = Oblique.withFloatType(Float32, phys)
      single = wmLayer(phys32, phys32.transport, law, 300.0f0, 320.0f0, 250.0)
      @test single[1] isa Float32
      @test single[1] ≈ coarse[1] rtol = 1.0e-4
      @test single[2] ≈ coarse[2] rtol = 1.0e-4
      v = Oblique.SmallVec(Tuple([320.0; 300.0; 0.0; 1.0e5; zeros(Oblique.nPrims(phys) - 4)]))
      Oblique.equilibriumLayer(law, fluid, phys, v, 300.0, 1.0e-3, 250.0)
      @test (@allocated Oblique.equilibriumLayer(law, fluid, phys, v, 300.0, 1.0e-3, 250.0)) == 0
    end
  end
end

# What an equilibrium wall gives a wall in the compressible spaces: each
# face's layer from its cell's state, the force along x and the heat into the
# wall, and the pressure's force apart.
function wmEquilibriumExpected(integ, wall, Tw)
  g, phys = integ.grid, integ.problem.physics
  fluid, L = phys.transport, Oblique.layout(phys)
  group = g.boundaryGroup[wall]
  fx, px, heat = 0.0, 0.0, 0.0
  for ib = 1:group.nf
    f, c = group.bface[ib], group.bcell[ib]
    (f <= Oblique.nComputedFaces(g) && Oblique.isOwned(g, c)) || continue
    A = Oblique.faceArea(g, f)
    A > 0 || continue
    n  = Oblique.faceNormal(g, f) * (Oblique.LCell(g, f) == c ? 1.0 : -1.0)
    v  = Oblique.SmallVec(Tuple(integ.V[c, :]))
    u  = [v[L.iu[1]], v[L.iu[2]]]
    ut = u - (u' * n) * n
    Ut = sqrt(ut' * ut)
    tau, q, _ = Oblique.equilibriumLayer(Oblique.MixingLength(), fluid, phys, v, Ut,
                                     Oblique.gradientDistance(g, f) / 2, Tw)
    fx   += A * tau * ut[1] / Ut
    px   += A * v[L.iP] * n[1]
    heat -= A * q
  end
  return fx, px, heat
end

# An equilibrium wall in the compressible spaces states each face's layer, on
# the box, a tree refined to the wall, skewed quadrilaterals and an inclined
# cut wall; under PISO it is the mixing-length law's wall function bit for
# bit; decomposed bit for bit and admissible in Float32.
@asfunction @testset "an equilibrium wall in both spaces" begin
  builds = (("box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)), :bottom),
            ("tree", () -> Oblique.OctreeGrid([0.0, 0.0], [0.08, 0.08]; level = 3, maxLevel = 4,
                                          refine = (x, l) -> x[2] < 0.02), :bottom),
            ("skewed quadrilaterals", () -> wmSkewed(9, 7), :bottom),
            ("cut wall", wmCut, :wall))
  for (name, build, wall) in builds
    @testset "$name" begin
      integ, _ = wmStream(build(), wall, 200.0, 300.0, 350.0; model = Oblique.EquilibriumWall())
      loads = Oblique.surfaceLoads(integ, wall)
      fx, px, heat = wmEquilibriumExpected(integ, wall, 350.0)
      @test loads.force[1] - px ≈ fx rtol = (px == 0 ? 1.0e-12 : 1.0e-6)
      @test loads.heat ≈ heat rtol = 1.0e-12
    end
  end

  piso(model) = wmStep!(wmPISO(Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)),
                               (:bottom,); U = 10.0, problem = wmPISOProblem(heated = true),
                               Tw = Dict(:bottom => 1.0), model = model), 3)
  a = piso(Oblique.EquilibriumWall())
  b = piso(Oblique.WallFunction(law = Oblique.MixingLength(), thermal = Oblique.MixingLength()))
  @test a.U == b.U
  @test Oblique.surfaceLoads(a, :bottom) == Oblique.surfaceLoads(b, :bottom)

  N, x0, x1 = [12, 8], [0.0, 0.0], [0.12, 0.08]
  physics = Oblique.NavierStokes(dim = 2, thermo = WM_GAS,
                             transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.71))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected())
  problem, scheme = Oblique.Problem(physics, space), Oblique.SSPRK3()
  function run(g)
    for s in keys(g.boundaryGroup)
      g.boundaryGroup[s].boundaryCondition isa Oblique.Periodic && continue
      Oblique.setBC!(g, s, s == :top ? Oblique.NoSlipWall(model = Oblique.EquilibriumWall()) :
                                   Oblique.NoSlipWall(temperature = 250.0, model = Oblique.EquilibriumWall()))
    end
    integ = testRun(problem, scheme, g)
    rho = 1.0e5 / (WM_GAS.R * 300.0)
    for c = 1:g.nCells
      y = Oblique.cellCentroid(g, c)[2]
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [250.0 * sin(pi * y / 0.08), 2.0], 300.0, Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:5; Oblique.step!(integ, Inf); end
    return integ
  end
  dec(nR, procs) = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, periodic = (true, false),
                                              haloDepth = Oblique.haloDepth(problem, scheme))
  one = run(Oblique.partitionedGrid(dec(1, (1, 1)), 0))
  @test all(isfinite, one.U)
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  grids, world = Oblique.loopbackGrids(dec(2, (1, 2)))
  integs = Vector{Any}(undef, 2)
  Oblique.lockstep(world) do r
    integs[r] = run(grids[r])
  end
  @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)] for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))

  checked = Oblique.CheckedExec()
  device, _ = wmStream(Oblique.CartesianGrid([8, 6], [0.0, 0.0], [0.08, 0.06]; periodic = (true, false)), :bottom,
                       200.0, 300.0, 350.0; exec = checked, wsT = Float32, model = Oblique.EquilibriumWall())
  for _ = 1:3; Oblique.step!(device, Inf); end
  @test all(isfinite, device.U)
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end
