# Ducts: the 1D unstructured mesh, whose faces carry a cross-section. Its
# geometry against the integrals of the section; a duct of unit section against
# the 1D box, under the multidimensional limiters and the 1D ones; the 1D
# limiters on uneven spacing; decomposed, restarted and written; and conduction
# along a tapered duct against its exact steady solution.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# Anderson's nozzle, and the integrals of its section and of its first moment.
andersonArea(x) = 1 + 2.2 * (x - 1.5)^2
andersonVolume(a, b) = (b - a) + 2.2 * ((b - 1.5)^3 - (a - 1.5)^3) / 3
andersonMoment(x) = x^2 / 2 + 2.2 * (x^4 / 4 - x^3 + 1.125 * x^2)

ductTotals(integ) = [sum(integ.U[c, k] * Oblique.cellVolume(integ.grid, c)
                         for c in Oblique.ownedCells(integ.grid)) for k = 1:size(integ.U, 2)]

# A closed tube on a 1D grid, a jump of density and pressure at x = 0.37 and
# slip walls at both ends, run 'nSteps' whole steps.
function ductTube(grid, scheme, flux, reconstruction; nSteps = 12)
  for s in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  integ   = testRun(eulerProblem(1; flux = flux, reconstruction = reconstruction), scheme, grid; cfl = 0.5)
  physics = integ.problem.physics
  R = Oblique.gasConstant(physics.thermo)
  for c = 1:grid.nCells
    rho, p = Oblique.cellCentroid(grid, c)[1] < 0.37 ? (4.0, 4.0e5) : (1.0, 1.0e5)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], p / (rho * R), Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:nSteps
    Oblique.step!(integ, Inf)
  end
  Oblique.sync!(integ)
  return integ
end

# A run's owned rows from left to right.
leftToRight(integ) = integ.U[sort(Oblique.ownedCells(integ.grid);
                                  by = c -> Oblique.cellCentroid(integ.grid, c)[1]), :]

ductHeat() = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 2.0, rhoCapacity = 1.0)),
                         Oblique.DiffusionFV())

const ONED_LIMITERS = (Oblique.Minmod(), Oblique.Superbee(), Oblique.MC(), Oblique.Osher(), Oblique.VanAlbada(),
                       Oblique.VanLeer(), Oblique.Ospre(), Oblique.GenMinmod(1.5), Oblique.Unlimited())

# Burgers' equation on a 1D grid under a 1D limiter: a square pulse on a floor,
# carried to t = 0.3, its shock and rarefaction inside the duct.
function ductPulse(grid, reconstruction; exec = Oblique.SerialExec(), T = Float64)
  for s in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, s, Oblique.Zerograd())
  end
  problem = Oblique.Problem(Oblique.Burgers(direction = [1.0]),
                        Oblique.FiniteVolume(flux = Oblique.GodunovFlux(), reconstruction = reconstruction,
                                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  integ = Oblique.init(problem, Oblique.MUSCLHancock(), grid; exec = exec,
                   ws = Oblique.Workspace(200 * grid.nCells; T = T),
                   control = Oblique.StepControl(cfl = 0.4, endPolicy = Oblique.LandOnEnd()))
  for c = 1:grid.nCells
    integ.U[c, 1] = 0.2 < Oblique.cellCentroid(grid, c)[1] < 0.45 ? 1.0 : 0.25
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.3)
  return integ
end

# Points from 0 to 1 whose spacing changes from cell to cell by up to 3.6 times.
unevenPoints(n) = (w = [1.0 + 0.6 * sin(2.3 * i) for i = 1:n]; vcat(0.0, cumsum(w) ./ sum(w)))

# A gentler nozzle than Anderson's, subsonic throughout at a back pressure of
# 0.93 of the reservoir's.
gentleArea(x) = 1 + 0.2 * (x - 1.5)^2

# A nozzle on [0, 3], Anderson's by default, between a reservoir at 1 bar and
# 300 K and a back pressure, from a pressure falling linearly at rest, stepped
# until the state moves by less than 'tol' of itself, and refused if it has not
# by 'maxSteps'.
function andersonNozzle(n, pBack; area = andersonArea, flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                        boundary = Oblique.CellBoundary(), tol = 1.0e-12, maxSteps = 50_000)
  g = Oblique.UnstructGrid(range(0.0, 3.0, length = n + 1); area = area)
  Oblique.setBC!(g, :left, Oblique.TotalPressure(totalPressure = 1.0e5, totalTemperature = 300.0,
                                         velocity = [0.0]))
  Oblique.setBC!(g, :right, Oblique.Outlet(pressure = pBack))
  space = Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                           reconstructVars = Oblique.PrimitiveVars(), boundary = boundary)
  integ = testRun(Oblique.Problem(Oblique.Euler(dim = 1, thermo = TEST_GAS), space), Oblique.MUSCLHancock(), g;
                  cfl = 0.8)
  R = Oblique.gasConstant(TEST_GAS)
  for c = 1:g.nCells
    p = 1.0e5 + (pBack - 1.0e5) * Oblique.cellCentroid(g, c)[1] / 3
    T = 300.0 * (p / 1.0e5)^(0.4 / 1.4)
    Oblique.setConservedFromPrimitive!(integ.problem.physics, integ.U, c, p / (R * T), [0.0], T, Float64[])
  end
  Oblique.sync!(integ)
  change = Inf
  while change > tol
    integ.step < maxSteps ||
      error("the nozzle has not settled in ", maxSteps, " steps; its state still moves by ", change)
    U0 = copy(integ.U)
    Oblique.step!(integ, Inf)
    change = maximum(abs.(integ.U .- U0)) / maximum(abs.(integ.U))
  end
  Oblique.sync!(integ)
  return integ
end

# A nozzle run's pressure error against the exact flow, in L1 over the cells,
# leaving out the cells within 'skip' of a shock.
function nozzleError(integ, flow; skip = 0.0)
  g, L = integ.grid, Oblique.layout(integ.physics)
  own  = Oblique.ownedCells(g)
  far  = [c for c in own if abs(Oblique.cellCentroid(g, c)[1] - flow.xShock) > skip]
  return sum(abs(integ.V[c, L.iP] - nozzleState(flow, Oblique.cellCentroid(g, c)[1])[3]) for c in far) /
         (length(own) * flow.p0)
end

# A run's face fluxes from its synced state, each along +x, as its step's first
# stage computes them.
function ductFaceFluxes(integ)
  g, problem, ws = integ.grid, integ.problem, integ.data.ws
  nf, nv = Oblique.nComputedFaces(g), size(integ.U, 2)
  m = Oblique.mark!(ws)
  U_fL, U_fR, F_f = Oblique.alloc!(ws, nf, nv), Oblique.alloc!(ws, nf, nv), Oblique.alloc!(ws, nf, nv)
  slope = Oblique.alloc!(ws, g.nCells, nv, 1)
  Oblique.reconstruct2nd!(U_fL, U_fR, g, slope, integ.U, integ.V, false, problem, ws, integ.exec)
  Oblique.faceFlux!(F_f, g, U_fL, U_fR, integ.t, problem, integ.dt, integ.exec)
  along = [F_f[f, k] * Oblique.faceNormal(g, f)[1] for f = 1:nf, k = 1:nv]
  Oblique.release!(ws, m)
  return along
end

@asfunction @testset "ducts: the geometry of a section" begin
  # A unit section: each cell its segment, the centroid its midpoint and its
  # size its length; each ghost a cell's length from its cell across the face,
  # each boundary normal into the duct, every internal one along +x.
  x = range(0.0, 1.0, length = 11)
  g = Oblique.UnstructGrid(x)
  n = g.nInteriorCells
  @test (n, g.nCells, g.nFaces) == (10, 12, 11)
  @test Oblique.ductSection(g) === nothing
  @test all(Oblique.cellVolume(g, c) == x[c + 1] - x[c] for c = 1:n)
  @test all(Oblique.cellCentroid(g, c)[1] == 0.5 * (x[c] + x[c + 1]) for c = 1:n)
  @test all(==(1.0), g.faceArea)
  @test all(Oblique.faceNormal(g, f)[1] == 1.0 for f = 1:g.nInternalFaces)
  left, right = g.boundaryGroup[:left], g.boundaryGroup[:right]
  @test collect(left.bcell) == [1] && collect(right.bcell) == [n]
  @test Oblique.faceNormal(g, left.bface[1])[1] == 1.0
  @test Oblique.faceNormal(g, right.bface[1])[1] == -1.0
  @test left.dx[1] ≈ x[2] - x[1] && right.dx[1] ≈ x[end] - x[end - 1]
  @test [collect(Oblique.stencil(g, c, Oblique.FaceNeighbours())) for c = 1:3] == [[2], [1, 3], [2, 4]]
  dx = zeros(g.nCells)
  Oblique.deltaX!(g, dx)
  @test dx[1:n] == [x[c + 1] - x[c] for c = 1:n]
  @test all(isinf, dx[n+1:end])

  # Anderson's quadratic section: Simpson's rule makes each volume and centroid
  # the section's own integrals, and the step's size is twice the volume over
  # the two faces' areas.
  x = range(0.0, 3.0, length = 31)
  d = Oblique.UnstructGrid(x; area = andersonArea)
  @test Oblique.ductSection(d) isa Oblique.DuctSection
  @test all(Oblique.faceArea(d, f) == andersonArea(Oblique.faceCentroid(d, f)[1]) for f = 1:d.nFaces)
  dx = zeros(d.nCells)
  Oblique.deltaX!(d, dx)
  for c = 1:d.nInteriorCells
    V = andersonVolume(x[c], x[c + 1])
    @test isapprox(Oblique.cellVolume(d, c), V; rtol = 1.0e-13)
    @test isapprox(Oblique.cellCentroid(d, c)[1], (andersonMoment(x[c + 1]) - andersonMoment(x[c])) / V;
                   atol = 1.0e-13)
    @test dx[c] == 2 * Oblique.cellVolume(d, c) / (andersonArea(x[c]) + andersonArea(x[c + 1]))
  end
  @test sum(Oblique.cellVolume(d, c) for c = 1:d.nInteriorCells) ≈ andersonVolume(0.0, 3.0)

  # A cylindrical duct, 'area = r', closed at the axis: the first cell's volume
  # h^2/2 and its centroid 2h/3, and every cell's size its length.
  h = 1 / 8
  r = Oblique.UnstructGrid(range(0.0, 1.0, length = 9); area = identity)
  @test Oblique.faceArea(r, r.boundaryGroup[:left].bface[1]) == 0.0
  @test Oblique.cellVolume(r, 1) ≈ h^2 / 2
  @test Oblique.cellCentroid(r, 1)[1] ≈ 2h / 3
  dx = zeros(r.nCells)
  Oblique.deltaX!(r, dx)
  @test all(c -> isapprox(dx[c], h; rtol = 1.0e-14), 1:r.nInteriorCells)

  # What is refused, by name.
  @test occursin("increasing order", refusalOf(() -> Oblique.UnstructGrid([0.0, 0.5, 0.4])))
  @test occursin("two points", refusalOf(() -> Oblique.UnstructGrid([0.0])))
  @test occursin("not negative",
                 refusalOf(() -> Oblique.UnstructGrid(range(0.0, 1.0, length = 5); area = x -> x - 0.5)))
  @test occursin("only an end",
                 refusalOf(() -> Oblique.UnstructGrid(range(0.0, 1.0, length = 5);
                                                  area = x -> abs(x - 0.5))))
  @test occursin("1D mesh's",
                 refusalOf(() -> Oblique.UnstructGrid(zeros(3, 2), Oblique.CSRList([[1, 2]]), [1], Int[],
                                                  [:a => 1:1]; area = x -> 1.0)))
  @test occursin("no periodic pairing",
                 refusalOf(() -> Oblique.UnstructGrid(reshape([0.0, 1.0], :, 1), Oblique.CSRList([[1], [2]]),
                                                  [1, 1], Int[], [:left => 1:1, :right => 2:2];
                                                  periodic = [(:left, :right) => [1.0]])))
end

@asfunction @testset "ducts: a duct of unit section is the 1D box" begin
  # The same cells, conditions and fluxes, so the same run to round-off: every
  # flux at first order, and both multidimensional limiters at second, where a
  # cell beside a wall is bounded by its wall's ghost on both meshes.
  runs = Any[(Oblique.EulerExplicit(), flux, Oblique.BarthJespersen())
             for flux in (Oblique.LaxFlux(), Oblique.RoeFlux(), Oblique.AUSMFlux(), Oblique.AUSMPlusFlux(),
                          Oblique.SLAU2Flux(), Oblique.HLLCFlux(), Oblique.HLLCLMFlux(), Oblique.RusanovFlux(),
                          Oblique.CentralUpwindFlux())]
  push!(runs, (Oblique.MUSCLHancock(), Oblique.RoeFlux(), Oblique.BarthJespersen()),
              (Oblique.MUSCLHancock(), Oblique.HLLCFlux(), Oblique.Venkatakrishnan(0.3)),
              (Oblique.SSPRK3(), Oblique.AUSMPlusFlux(), Oblique.BarthJespersen()))
  for (scheme, flux, reconstruction) in runs
    box  = ductTube(Oblique.CartesianGrid([40], [0.0], [1.0]), scheme, flux, reconstruction)
    duct = ductTube(Oblique.UnstructGrid(range(0.0, 1.0, length = 41)), scheme, flux, reconstruction)
    @test isapprox(duct.t, box.t; rtol = 1.0e-14)
    B, D = leftToRight(box), leftToRight(duct)
    @test size(B) == size(D)
    @test maximum(abs(D[i, k] - B[i, k]) / maximum(abs.(B[:, k])) for i in axes(B, 1), k in axes(B, 2)
                  if maximum(abs.(B[:, k])) > 0) <= 1.0e-12
  end
end

@asfunction @testset "ducts: the 1D limiters on a duct of unit section are the box's" begin
  # Each cell's pair, across its two faces, is the box's pair, and on even
  # spacing the slope is the box's arithmetic: every 1D limiter, to round-off.
  for reconstruction in ONED_LIMITERS
    box  = ductTube(Oblique.CartesianGrid([40], [0.0], [1.0]), Oblique.MUSCLHancock(), Oblique.RoeFlux(),
                    reconstruction)
    duct = ductTube(Oblique.UnstructGrid(range(0.0, 1.0, length = 41)), Oblique.MUSCLHancock(),
                    Oblique.RoeFlux(), reconstruction)
    @test isapprox(duct.t, box.t; rtol = 1.0e-14)
    B, D = leftToRight(box), leftToRight(duct)
    @test maximum(abs(D[i, k] - B[i, k]) / maximum(abs.(B[:, k])) for i in axes(B, 1), k in axes(B, 2)
                  if maximum(abs.(B[:, k])) > 0) <= 1.0e-12
  end
end

@asfunction @testset "ducts: the 1D limiters on uneven spacing" begin
  # On spacing that changes by up to 3.6 times from cell to cell, a linear
  # field's limited slope is its gradient under every limiter, in the cells
  # beside the ends too, which under CellBoundary keep none. Minmod keeps
  # every face value between its cell's neighbours, as the one-sided slopes it
  # picks between bound it to, and a Burgers pulse within its initial range;
  # the others, whose bounds are those of even spacing, overshoot there (by a
  # measured 0.01 on the pulse's 0.75 under Superbee, MC and Osher), and on a
  # mesh graded by 5% a cell keep the pulse within its range too.
  x = unevenPoints(60)
  g = Oblique.UnstructGrid(x)
  nc = g.nCells
  inner = [c for c = 1:g.nInteriorCells if !Oblique.cellHasBoundary(g, c)]
  at(c) = Oblique.cellCentroid(g, c)[1]
  ws = Oblique.Workspace(10 * nc)
  for reconstruction in ONED_LIMITERS
    U = [2.0 + 3.0 * k * at(c) for c = 1:nc, k = 1:3]
    s = zeros(nc, 3, 1)
    Oblique.buildSlopes!(reconstruction, s, g, U, copy(U), eulerProblem(1; reconstruction = reconstruction), ws, Oblique.SerialExec())
    @test maximum(abs(s[c, k, 1] - 3.0 * k) for c = 1:g.nInteriorCells, k = 1:3) <= 1.0e-12
    problem = eulerProblem(1; reconstruction = reconstruction, boundary = Oblique.CellBoundary())
    Oblique.buildSlopes!(reconstruction, s, g, U, copy(U), problem, ws, Oblique.SerialExec())
    @test all(iszero, s[[1, g.nInteriorCells], :, 1])
  end

  minmod = eulerProblem(1; reconstruction = Oblique.Minmod())
  s = zeros(nc, 3, 1)
  worst = 0.0
  for trial = 1:50
    U = [sin(17.0 * trial * at(c) + k) for c = 1:nc, k = 1:3]
    Oblique.buildSlopes!(Oblique.Minmod(), s, g, U, copy(U), minmod, ws, Oblique.SerialExec())
    for c in inner, k = 1:3, i = 1:2
      nbrs = (c, Oblique.cellFaceGeom(g, c, 1)[1], Oblique.cellFaceGeom(g, c, 2)[1])
      f, _ = Oblique.cellFace(g, c, i)
      uf = U[c, k] + s[c, k, 1] * (Oblique.faceCentroid(g, f)[1] - at(c))
      worst = max(worst, uf - maximum(U[n, k] for n in nbrs), minimum(U[n, k] for n in nbrs) - uf)
    end
  end
  @test worst <= 4 * eps()
  lo, hi = extrema(ductPulse(g, Oblique.Minmod()).U[Oblique.ownedCells(g), 1])
  @test lo >= 0.25 - 1.0e-14 && hi <= 1.0 + 1.0e-14

  w = [1.05^i for i = 0:59]
  graded = Oblique.UnstructGrid(vcat(0.0, cumsum(w) ./ sum(w)))
  for reconstruction in ONED_LIMITERS
    reconstruction isa Oblique.Unlimited && continue
    lo, hi = extrema(ductPulse(graded, reconstruction).U[Oblique.ownedCells(graded), 1])
    @test lo >= 0.25 - 1.0e-14 && hi <= 1.0 + 1.0e-14
  end
end

@asfunction @testset "ducts: the 1D limiters' loop body could run on a device" begin
  # Admissible, allocating nothing and widening nothing in Float32, on uneven
  # spacing and with Euler's state as with Burgers'.
  checked = Oblique.CheckedExec()
  integ = ductPulse(Oblique.UnstructGrid(unevenPoints(40)), Oblique.VanLeer(); exec = checked, T = Float32)
  @test eltype(integ.U) === Float32
  rep = checked.report
  @test Oblique.nKernels(rep) > 5
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)

  checked = Oblique.CheckedExec()
  g = Oblique.UnstructGrid(unevenPoints(40))
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  integ = Oblique.init(eulerProblem(1; reconstruction = Oblique.MC()), Oblique.MUSCLHancock(), g; exec = checked,
                   ws = Oblique.Workspace(200 * g.nCells; T = Float32),
                   control = Oblique.StepControl(cfl = 0.4))
  physics = integ.problem.physics
  R = Oblique.gasConstant(physics.thermo)
  for c = 1:g.nCells
    rho, p = Oblique.cellCentroid(g, c)[1] < 0.37 ? (4.0, 4.0e5) : (1.0, 1.0e5)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], p / (rho * R), Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:5
    Oblique.step!(integ, Inf)
  end
  rep = checked.report
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

@asfunction @testset "ducts: the 1D limiters are refused on other face-based meshes" begin
  # A 2D unstructured cell and a cell beside a refined one have no single pair.
  function why(grid)
    problem = eulerProblem(grid.dim; reconstruction = Oblique.Minmod())
    nv, np  = Oblique.nVars(problem.physics), Oblique.nPrims(problem.physics)
    return refusalOf(() -> Oblique.buildSlopes!(Oblique.Minmod(), zeros(grid.nCells, nv, grid.dim), grid,
                                            zeros(grid.nCells, nv), zeros(grid.nCells, np),
                                            problem, Oblique.Workspace(100), Oblique.SerialExec()))
  end
  for grid in (smallUnstruct(), Oblique.OctreeGrid([0.0], [1.0]; level = 4))
    @test occursin("requires a CartesianGrid or a 1D UnstructGrid", why(grid))
    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
    atInit = refusalOf(() -> testRun(eulerProblem(grid.dim; reconstruction = Oblique.Minmod()),
                                     Oblique.MUSCLHancock(), grid))
    @test occursin("requires a CartesianGrid or a 1D UnstructGrid", atInit)
    @test occursin("Minmod(ratio = UpwindGradient())", atInit)
  end
end

@asfunction @testset "ducts: a closed duct conserves" begin
  # Mass and energy to round-off in a duct of unit section closed by slip walls,
  # and heat in a tapered duct closed by adiabatic ends, the wall adiabatic to
  # conduction too.
  for (scheme, flux) in ((Oblique.MUSCLHancock(), Oblique.RoeFlux()), (Oblique.SSPRK2(), Oblique.SLAU2Flux()))
    g = Oblique.UnstructGrid(range(0.0, 1.0, length = 41))
    before = ductTotals(ductTube(g, scheme, flux, Oblique.BarthJespersen(); nSteps = 0))
    after  = ductTotals(ductTube(g, scheme, flux, Oblique.BarthJespersen(); nSteps = 20))
    L = Oblique.layout(Oblique.Euler(dim = 1, thermo = TEST_GAS))
    @test abs(after[L.irho] - before[L.irho]) <= 1.0e-14 * before[L.irho]
    @test abs(after[L.irhoEt] - before[L.irhoEt]) <= 1.0e-14 * before[L.irhoEt]
  end
  for scheme in (Oblique.EulerExplicit(), Oblique.ImplicitEuler(Oblique.DirectLU()))
    g = Oblique.UnstructGrid(range(0.0, 3.0, length = 31); area = andersonArea)
    Oblique.setBC!(g, :left, Oblique.Zerograd())
    Oblique.setBC!(g, :right, Oblique.Zerograd())
    integ = testRun(ductHeat(), scheme, g; fo = scheme isa Oblique.EulerExplicit ? 0.4 : 20.0)
    for c = 1:g.nCells
      integ.U[c, 1] = exp(-(Oblique.cellCentroid(g, c)[1] - 1.0)^2 / 0.1)
    end
    Oblique.sync!(integ)
    before = ductTotals(integ)[1]
    for _ = 1:15
      Oblique.step!(integ, Inf)
    end
    @test abs(ductTotals(integ)[1] - before) <= 1.0e-13 * before
  end
end

@asfunction @testset "ducts: what flows in a duct with a section" begin
  # Every rank holds the section, so each refuses alike. Compressible flow,
  # which states its wall's flux, and diffusion, to which the wall is adiabatic,
  # run in a duct with a section; Burgers' equation, which states none, and a
  # viscous flow, whose wall would need its friction, are refused, and Burgers'
  # equation still runs in a duct of unit section.
  d = Oblique.UnstructGrid(range(0.0, 3.0, length = 31); area = andersonArea)
  u = Oblique.UnstructGrid(range(0.0, 3.0, length = 31))
  for g in (d, u), s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  @test refusalOf(() -> testRun(eulerProblem(1), Oblique.MUSCLHancock(), d)) == ""
  viscous = Oblique.Problem(Oblique.NavierStokes(dim = 1, thermo = TEST_GAS,
                                         transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0e-3),
                                                                        Pr = 0.72)),
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                                         faceGradient = Oblique.Corrected()))
  why = refusalOf(() -> testRun(viscous, Oblique.MUSCLHancock(), d))
  @test occursin("NavierStokes cannot run on this grid", why) && occursin("friction", why)
  for g in (d, u), s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.Zerograd())
  end
  burgers = Oblique.Problem(Oblique.Burgers(direction = [1.0]),
                        Oblique.FiniteVolume(flux = Oblique.GodunovFlux(), reconstruction = Oblique.Minmod(),
                                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  why = refusalOf(() -> testRun(burgers, Oblique.MUSCLHancock(), d))
  @test occursin("Burgers cannot run on this grid", why) && occursin("ductWallFlux", why)
  @test refusalOf(() -> testRun(burgers, Oblique.MUSCLHancock(), u)) == ""
  @test refusalOf(() -> testRun(ductHeat(), Oblique.EulerExplicit(), d; fo = 0.4)) == ""
end

@asfunction @testset "ducts: a gas at rest stays at rest" begin
  # Each face's momentum flux is the pressure, which the wall's term takes back
  # through the same face's normal, so a gas at rest in a nozzle and in a
  # cylindrical duct closed at its axis stays at rest exactly, under every flux,
  # at first and second order, carrying a passive scalar. SSP Runge-Kutta's
  # convex combinations round a steady state on any mesh, so there it holds to
  # round-off.
  sections = (("Anderson's nozzle", 3.0, andersonArea), ("a cylinder's axis", 1.0, identity))
  fluxes = (Oblique.RoeFlux(), Oblique.AUSMFlux(), Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.HLLCFlux(),
            Oblique.HLLCLMFlux(), Oblique.RusanovFlux(), Oblique.CentralUpwindFlux(), Oblique.LaxFlux())
  physics = Oblique.Euler(dim = 1, thermo = TEST_GAS, passiveScalars = 1)
  R = Oblique.gasConstant(TEST_GAS)
  runs = Any[(Oblique.MUSCLHancock(), flux, Oblique.VanLeer()) for flux in fluxes]
  push!(runs, (Oblique.EulerExplicit(), Oblique.HLLCFlux(), Oblique.Minmod()),
              (Oblique.MUSCLMidpoint(), Oblique.SLAU2Flux(), Oblique.BarthJespersen()),
              (Oblique.SSPRK3(), Oblique.RoeFlux(), Oblique.MC()))
  for (name, len, area) in sections, (scheme, flux, reconstruction) in runs
    g = Oblique.UnstructGrid(range(0.0, len, length = 41); area = area)
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, Oblique.SlipWall())
    end
    problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction,
                                                   gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
    integ = testRun(problem, scheme, g; cfl = 0.5)
    for c = 1:g.nCells
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [0.0], 1.0e5 / (1.2 * R), Float64[];
                                     Z = [0.3])
    end
    Oblique.sync!(integ)
    U0 = copy(integ.U)
    for _ = 1:30
      Oblique.step!(integ, Inf)
    end
    if scheme isa Oblique.SSPRK3
      @test maximum(abs(integ.U[c, k] - U0[c, k]) for c in Oblique.ownedCells(g), k in axes(U0, 2)) <=
            1.0e-14 * maximum(abs.(U0))
    else
      @test integ.U == U0
    end
  end
end

@asfunction @testset "ducts: a closed nozzle conserves mass and energy" begin
  # The wall carries momentum alone, so a pulse in a closed nozzle keeps its mass
  # and energy to round-off while its momentum is pushed by the wall.
  for (scheme, flux, reconstruction) in ((Oblique.MUSCLHancock(), Oblique.RoeFlux(), Oblique.VanLeer()),
                                  (Oblique.SSPRK2(), Oblique.SLAU2Flux(), Oblique.BarthJespersen()),
                                  (Oblique.EulerExplicit(), Oblique.HLLCFlux(), Oblique.Minmod()))
    g = Oblique.UnstructGrid(range(0.0, 3.0, length = 61); area = andersonArea)
    before = ductTotals(ductTube(g, scheme, flux, reconstruction; nSteps = 0))
    after  = ductTotals(ductTube(g, scheme, flux, reconstruction; nSteps = 40))
    L = Oblique.layout(Oblique.Euler(dim = 1, thermo = TEST_GAS))
    @test abs(after[L.irho] - before[L.irho]) <= 1.0e-14 * before[L.irho]
    @test abs(after[L.irhoEt] - before[L.irhoEt]) <= 1.0e-14 * before[L.irhoEt]
    @test abs(after[L.irhou[1]] - before[L.irhou[1]]) > 1.0
  end
end

@asfunction @testset "ducts: a steady nozzle's mass flow is one" begin
  # At a steady state each cell's faces carry equal mass and energy, the wall
  # carrying neither: the mass flow is the same through every face to the
  # residual, isentropic and through a standing shock.
  for pBack in (0.01e5, 0.6784e5)
    integ = andersonNozzle(60, pBack)
    F = ductFaceFluxes(integ)
    L = Oblique.layout(integ.physics)
    g = integ.grid
    for k in (L.irho, L.irhoEt)
      flow = [Oblique.faceArea(g, f) * F[f, k] for f = 1:g.nFaces]
      @test (maximum(flow) - minimum(flow)) / maximum(abs.(flow)) <= 1.0e-9
    end
  end
end

@asfunction @testset "ducts: the wall's gather could run on a device" begin
  # Admissible, allocating nothing and widening nothing in Float32.
  checked = Oblique.CheckedExec()
  g = Oblique.UnstructGrid(range(0.0, 3.0, length = 41); area = andersonArea)
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  integ = Oblique.init(eulerProblem(1; reconstruction = Oblique.VanLeer()), Oblique.MUSCLHancock(), g; exec = checked,
                   ws = Oblique.Workspace(200 * g.nCells; T = Float32),
                   control = Oblique.StepControl(cfl = 0.4))
  physics = integ.problem.physics
  R = Oblique.gasConstant(physics.thermo)
  for c = 1:g.nCells
    rho, p = Oblique.cellCentroid(g, c)[1] < 0.9 ? (4.0, 4.0e5) : (1.0, 1.0e5)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], p / (rho * R), Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:5
    Oblique.step!(integ, Inf)
  end
  rep = checked.report
  @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
  F, F_f, U = zeros(Float32, g.nCells, 3), ones(Float32, g.nFaces, 3), integ.U
  @test allocOf(() -> Oblique.gatherFaceFluxes!(F, g, F_f, U, physics, Oblique.SerialExec())) == 0
end

@asfunction @testset "ducts: decomposed bit for bit" begin
  # Each piece keeps the whole duct's section, and a decomposed run equals the
  # serial one on every owned cell: Euler in a duct of unit section and in
  # Anderson's nozzle, whose wall's pressure the gather adds, and implicit
  # conduction under Jacobi in the nozzle.
  eulerScheme = Oblique.MUSCLHancock()
  eulerProb   = eulerProblem(1)
  heatScheme  = Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 30))
  function euler(g)
    for s in keys(g.boundaryGroup)
      Oblique.setBC!(g, s, Oblique.SlipWall())
    end
    integ   = testRun(eulerProb, eulerScheme, g; cfl = 0.5)
    physics = integ.problem.physics
    R = Oblique.gasConstant(physics.thermo)
    for c = 1:g.nCells
      rho, p = Oblique.cellCentroid(g, c)[1] < 0.37 ? (4.0, 4.0e5) : (1.0, 1.0e5)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], p / (rho * R), Float64[])
    end
    Oblique.sync!(integ)
    return integ
  end
  function heat(g)
    Oblique.setBC!(g, :left, Oblique.FixedValue(1.0))
    Oblique.setBC!(g, :right, Oblique.FixedValue(0.0))
    integ = testRun(ductHeat(), heatScheme, g; fo = 4.0)
    for c = 1:g.nCells
      integ.U[c, 1] = exp(-(Oblique.cellCentroid(g, c)[1] - 1.0)^2 / 0.1)
    end
    Oblique.sync!(integ)
    return integ
  end
  cases = (("Euler", () -> Oblique.UnstructGrid(range(0.0, 1.0, length = 41)), euler,
            Oblique.haloDepth(eulerProb, eulerScheme), 3.0e-4),
           ("Euler in a nozzle", () -> Oblique.UnstructGrid(range(0.0, 3.0, length = 61);
                                                        area = andersonArea),
            euler, Oblique.haloDepth(eulerProb, eulerScheme), 1.0e-3),
           ("conduction", () -> Oblique.UnstructGrid(range(0.0, 3.0, length = 31); area = andersonArea),
            heat, Oblique.haloDepth(ductHeat(), heatScheme), 0.05))
  for (name, build, run, depth, tEnd) in cases
    gg     = build()
    serial = run(gg)
    tS     = Oblique.solve!(serial, tEnd)
    @test serial.step > 3
    ref = Dict(Oblique.domainCellId(gg, c) => serial.U[c, :] for c in Oblique.ownedCells(gg))
    for (label, owner) in (("blocks, 3", Oblique.blockPartition(gg, 3)),
                           ("bisection, 2", Oblique.bisectionPartition(gg, 2)),
                           ("bisection, 4", Oblique.bisectionPartition(gg, 4)))
      @testset "$name, $label" begin
        nR = maximum(owner) + 1
        grids, world = Oblique.loopbackUnstructGrids(gg, owner; haloDepth = depth)
        @test all(g -> Oblique.ductSection(g) === Oblique.ductSection(gg), grids)
        integs = Vector{Any}(undef, nR)
        times  = zeros(nR)
        Oblique.lockstep(world) do r
          integs[r] = run(grids[r])
          times[r]  = Oblique.solve!(integs[r], tEnd)
        end
        @test all(==(tS), times)
        @test sum(length(Oblique.ownedCells(g)) for g in grids) == length(ref)
        @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
                  for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
      end
    end
  end
end

@asfunction @testset "ducts: a restart continues and checks the section" begin
  # Stopped, written, read and continued, conduction in Anderson's nozzle ends
  # on the uninterrupted run bit for bit; the file records the section, and a
  # duct of another section, or none, refuses it.
  scheme = Oblique.ImplicitEuler(Oblique.DirectLU())
  function setup(area; callbacks = ())
    g = Oblique.UnstructGrid(range(0.0, 3.0, length = 31); area = area)
    Oblique.setBC!(g, :left, Oblique.FixedValue(1.0))
    Oblique.setBC!(g, :right, Oblique.Zerograd())
    integ = testRun(ductHeat(), scheme, g; fo = 3.0, callbacks = callbacks)
    for c = 1:g.nCells
      integ.U[c, 1] = exp(-(Oblique.cellCentroid(g, c)[1] - 1.0)^2 / 0.1)
    end
    Oblique.sync!(integ)
    return integ
  end
  mktempdir() do dir
    tMid, tEnd = 0.02, 0.05
    iA = setup(andersonArea)
    tA = Oblique.solve!(iA, tEnd)
    iB = setup(andersonArea; callbacks = (Oblique.Restart(dir),))
    Oblique.solve!(iB, tMid)
    n = Oblique.latestRestartStep(dir)
    @test n > 0
    Oblique.openRestartFile(Oblique.restartFileName(dir, n)) do f
      @test length(Oblique.restartFloats(f, "section.area")) == length(Oblique.restartFloats(f, "section.x"))
      @test all(0.0 .<= Oblique.restartFloats(f, "section.x") .<= 3.0)
    end
    iC = setup(andersonArea)
    Oblique.readRestart!(iC, dir, n)
    @test iC.U == iB.U
    @test Oblique.solve!(iC, tEnd) === tA
    @test iC.U == iA.U

    @test occursin("another cross-section",
                   refusalOf(() -> Oblique.readRestart!(setup(x -> 1 + 2.0 * (x - 1.5)^2), dir, n)))
    @test occursin("this grid has none", refusalOf(() -> Oblique.readRestart!(setup(nothing), dir, n)))
  end
  mktempdir() do dir
    iB = setup(nothing; callbacks = (Oblique.Restart(dir),))
    Oblique.solve!(iB, 0.02)
    @test occursin("without a cross-section",
                   refusalOf(() -> Oblique.readRestart!(setup(andersonArea), dir,
                                                    Oblique.latestRestartStep(dir))))
  end
end

@asfunction @testset "ducts: the .vtu" begin
  # Each cell a line between its two points, and the file the same in every
  # encoding.
  g = Oblique.UnstructGrid(range(0.0, 3.0, length = 13); area = andersonArea)
  T = Float64[Oblique.cellCentroid(g, c)[1]^2 + 0.1234567890123456 for c = 1:g.nCells]
  mktempdir() do dir
    arrays = [begin
                Oblique.outputVTK(g, "s$e", dir, [(name = "T", var = T)]; encoding = e)
                readVTKArrays(joinpath(dir, "outs$e.vtu"))
              end for e in (:binary, :compressed, :ascii)]
    @test all(arrays[1][i].vals == arrays[2][i].vals == arrays[3][i].vals for i in eachindex(arrays[1]))
    named = readVTKNamed(joinpath(dir, "outsbinary.vtu"))
    @test all(==(0x03), named["types"].vals)
    @test named["connectivity"].vals == vcat([[c - 1, c] for c = 1:12]...)
    @test named["T"].vals == T[1:g.nInteriorCells]
  end
end

@asfunction @testset "ducts: conduction along a tapered duct" begin
  # Steady conduction between two temperatures through the section 1 + x
  # carries one heat flow, so T = 1 - log(1 + x) / log(2): second order in the
  # maximum at the cells' centroids, the faces' areas and the cells' distances
  # both entering.
  exact(x) = 1 - log1p(x) / log(2)
  errors = map((16, 32, 64)) do n
    g = Oblique.UnstructGrid(range(0.0, 1.0, length = n + 1); area = x -> 1 + x)
    Oblique.setBC!(g, :left, Oblique.FixedValue(1.0))
    Oblique.setBC!(g, :right, Oblique.FixedValue(0.0))
    integ = testRun(ductHeat(), Oblique.ImplicitEuler(Oblique.DirectLU()), g; fo = 1.0e8)
    integ.U .= 0.5
    Oblique.sync!(integ)
    for _ = 1:4
      Oblique.step!(integ, Inf)
    end
    maximum(abs(integ.U[c, 1] - exact(Oblique.cellCentroid(g, c)[1])) for c in Oblique.ownedCells(g))
  end
  @test errors[3] < 1.0e-4
  @test all(log2(errors[i] / errors[i + 1]) > 1.9 for i = 1:2)
end

@asfunction @testset "ducts: the exact nozzle solution holds together" begin
  # Its mass flow and total enthalpy are the same at every section, its exit
  # pressure is the back pressure where the exit is subsonic, and the regime is
  # the one the back pressure asks for: Anderson's 0.6784 stands a shock at
  # x = 2.099, his figure.
  R, gamma = TEST_GAS.R, TEST_GAS.gamma
  for (pBack, kind) in ((0.995e5, :subsonic), (0.6784e5, :shock), (0.01e5, :supersonic))
    flow = nozzleFlow(andersonArea, 1.5, 3.0, 1.0e5, 300.0, pBack; gamma = gamma, R = R)
    @test flow.kind === kind
    xs = range(0.0, 3.0, length = 301)
    mdot = [(s = nozzleState(flow, x); s[1] * s[2] * andersonArea(x)) for x in xs]
    Ht   = [(s = nozzleState(flow, x); gamma / (gamma - 1) * s[3] / s[1] + s[2]^2 / 2) for x in xs]
    @test (maximum(mdot) - minimum(mdot)) <= 1.0e-13 * maximum(mdot)
    @test (maximum(Ht) - minimum(Ht)) <= 1.0e-13 * maximum(Ht)
    kind === :supersonic || @test nozzleState(flow, 3.0)[3] ≈ pBack rtol = 1.0e-13
    kind === :shock && @test round(flow.xShock, digits = 3) == 2.099
  end
end

@asfunction @testset "ducts: a nozzle from a reservoir converges at second order" begin
  # When the conditions answer at their faces ('FaceBoundary'), the pressure's
  # L1 error falls at second order, subsonic in the gentle nozzle and choked in
  # Anderson's, under a 1D limiter and a multidimensional one alike: 2.0 to
  # 2.39, and choked under van Leer's 1.81 and 1.90, rising to 1.95 at 240
  # cells. Answering to their cells ('CellBoundary') the order is second too,
  # the reservoir's inflow taking only the leaving wave's invariant from the
  # cell, and the error larger: 24 times under van Leer subsonic at 120 cells,
  # twice choked. Copying the cell's velocity there had cost the order.
  R, gamma = TEST_GAS.R, TEST_GAS.gamma
  cases = (("subsonic", gentleArea, 0.93e5), ("choked", andersonArea, 0.01e5))
  orders(errors) = [log2(errors[i] / errors[i + 1]) for i = 1:length(errors)-1]
  for (name, area, pBack) in cases
    flow = nozzleFlow(area, 1.5, 3.0, 1.0e5, 300.0, pBack; gamma = gamma, R = R)
    face = Float64[]
    for reconstruction in (Oblique.VanLeer(), Oblique.BarthJespersen())
      e = [nozzleError(andersonNozzle(n, pBack; area = area, reconstruction = reconstruction,
                                      boundary = Oblique.FaceBoundary()), flow) for n in (30, 60, 120)]
      @test all(>(1.75), orders(e))
      push!(face, e[end])
    end
    e = [nozzleError(andersonNozzle(n, pBack; area = area), flow) for n in (30, 60, 120)]
    @test all(>(1.9), orders(e))
    @test e[end] > 1.5 * face[1]
  end
end

@asfunction @testset "ducts: a standing shock is captured where it stands" begin
  # Anderson's back pressure of 0.6784 stands a normal shock at x = 2.099; the
  # largest jump in the pressure is within a tenth of a cell of it at every
  # resolution, and away from it the error falls toward second order: 1.61
  # and 1.81, and 1.90 to 320 cells, from below.
  R, gamma = TEST_GAS.R, TEST_GAS.gamma
  flow = nozzleFlow(andersonArea, 1.5, 3.0, 1.0e5, 300.0, 0.6784e5; gamma = gamma, R = R)
  away = Float64[]
  for n in (40, 80, 160)
    integ = andersonNozzle(n, 0.6784e5; boundary = Oblique.FaceBoundary())
    g, L = integ.grid, Oblique.layout(integ.physics)
    own  = sort(Oblique.ownedCells(g); by = c -> Oblique.cellCentroid(g, c)[1])
    x    = [Oblique.cellCentroid(g, c)[1] for c in own]
    p    = integ.V[own, L.iP]
    j    = argmax(p[2:end] .- p[1:end-1])
    @test abs((x[j] + x[j + 1]) / 2 - flow.xShock) <= 0.1 * 3 / n
    push!(away, nozzleError(integ, flow; skip = 4 * 3 / n))
  end
  @test all(log2(away[i] / away[i + 1]) > 1.55 for i = 1:2)
end

@asfunction @testset "ducts: the reacting gas in a duct conserves" begin
  # A pocket of hot gas ignites in a closed nozzle: the reaction moves the
  # composition, and the mass and the total energy, which the wall's pressure
  # does no work on, are kept to round-off.
  physics = Oblique.Euler(dim = 1, nScalars = 1,
                      thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6),
                      source = Oblique.OneStepReaction(A = 1.0e5, Ta = 1.0e4))
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                           reconstructVars = Oblique.PrimitiveVars(), boundary = Oblique.FaceBoundary())
  g = Oblique.UnstructGrid(range(0.0, 3.0, length = 61); area = andersonArea)
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  integ = testRun(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), g; cfl = 0.4)
  for c = 1:g.nCells
    T = abs(Oblique.cellCentroid(g, c)[1] - 1.0) < 0.2 ? 2000.0 : 300.0
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0e5 / (physics.thermo.R_u * T), [0.0], T, [0.0])
  end
  Oblique.sync!(integ)
  before = ductTotals(integ)
  Oblique.solve!(integ, 2.0e-3)
  after = ductTotals(integ)
  L = Oblique.layout(physics)
  @test abs(after[L.irho] - before[L.irho]) <= 1.0e-13 * before[L.irho]
  @test abs(after[L.irhoEt] - before[L.irhoEt]) <= 1.0e-13 * abs(before[L.irhoEt])
  @test before[L.irhoY[1]] == 0.0 && after[L.irhoY[1]] > 1.0e-3 * after[L.irho]
  own = Oblique.ownedCells(g)
  @test all(0.0 .<= integ.V[own, L.iY[1]] .<= 1.0)
end
