# Flow through a nozzle: the quasi-one-dimensional Euler equations on a duct,
# against the exact steady flow.
#
# A duct is a 1D 'UnstructGrid' whose faces carry the cross-section; its wall
# closes each cell. A reservoir at 1 bar and 300 K ('TotalPressure') feeds the
# nozzle and an 'Outlet' holds the back pressure. Three regimes, marched from
# rest to a steady state, against 'test/unit/exactNozzle.jl': subsonic
# throughout, on a gentle nozzle (A = 1 + 0.2 (x - 1.5)^2), since Anderson's
# (A = 1 + 2.2 (x - 1.5)^2, its exit 5.95 times its throat) is subsonic only
# above 0.9934 p0 and slow over most of its length, settling slowly (172 000
# steps at 0.995); a standing shock in Anderson's at 0.6784 p0, at x = 2.0993
# in the exact flow; and supersonic to its exit at 0.01 p0. MUSCL-Hancock, Roe's flux,
# van Leer's limiter on the primitive variables.
#
# WHAT IT MEASURES, the pressure's L1 error over p0, away from a shock by four
# cells, at 60, 120 and 240 cells, and the orders between them:
#
#   regime        FaceBoundary (default)          CellBoundary
#   subsonic      2.9e-5 6.4e-6 1.5e-6  2.2 2.1   6.1e-4 1.6e-4 3.9e-5  2.0 2.0
#   shock         1.6e-4 4.7e-5 1.3e-5  1.8 1.9   4.3e-4 2.6e-4 2.9e-5  (not steady at 120)
#   supersonic    1.7e-4 4.5e-5 1.2e-5  1.9 2.0   3.8e-4 9.6e-5 2.4e-5  2.0 2.0
#
# - Both reconstructions are second order away from the shock where they settle;
#   answering the conditions at their faces makes the error 2 to 26 times
#   smaller.
# - The shock stands within 0.03 cells of the exact position at 120 cells.
#   Under 'CellBoundary' at 120 cells it never settles, the state moving 3e-4
#   to 2e-3 of itself a step.
# - The study also runs 'blast_2D.jl''s cylindrical blast in a duct whose section
#   is the radius, closed at the axis, at 4000 cells, and reads the 2D box at
#   80, 160 and 320 cells against it at 0.15 ms, before the shock meets the
#   box's walls: L1 6.99e-3, 3.70e-3 and 1.87e-3 of the blast's pressure, first
#   order (0.92, 0.99), as a flow with a shock converges.
#
# The default run is the three regimes at 120 cells, about twenty seconds.

using Oblique
include(joinpath(@__DIR__, "..", "test", "unit", "exactNozzle.jl"))
using Printf

# THE STUDY IN THIS FILE IS OFF BY DEFAULT, being about two minutes. To
# reproduce the tables:
#
#     OBLIQUE_STUDIES=1 julia examples/nozzle_1D.jl
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

# --- The nozzle. Anderson's, from a reservoir at 1 bar and 300 K. -----------
const GAS      = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
const P0, T0   = 1.0e5, 300.0            # Pa, K: the reservoir
const LEN      = 3.0                     # m
const XTHROAT  = 1.5
andersonArea(x) = 1 + 2.2 * (x - XTHROAT)^2
gentleArea(x)   = 1 + 0.2 * (x - XTHROAT)^2
const CASES = ((gentleArea, 0.93, "subsonic throughout"), (andersonArea, 0.6784, "a standing shock"),
               (andersonArea, 0.01, "supersonic to the exit"))

problem(boundary) = Oblique.Problem(Oblique.Euler(dim = 1, thermo = GAS),
                                Oblique.FiniteVolume(flux            = Oblique.RoeFlux(),
                                                 reconstruction  = Oblique.VanLeer(),
                                                 gradient        = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                                                 reconstructVars = Oblique.PrimitiveVars(),
                                                 boundary        = boundary))
const L = Oblique.layout(problem(Oblique.FaceBoundary()).physics)

# The nozzle 'area' on 'n' cells between the reservoir and the back pressure
# 'pb' (a fraction of P0), marched from a pressure falling linearly along it,
# the gas at rest at the reservoir's entropy, until a step moves the state by
# less than 'tol' of itself, or 'maxSteps' have not settled it.
function main(area, pb; n = 120, boundary = Oblique.FaceBoundary(), tol = 1.0e-11, maxSteps = 100_000)
  grid = Oblique.UnstructGrid(range(0.0, LEN, length = n + 1); area = area)
  Oblique.setBC!(grid, :left, Oblique.TotalPressure(totalPressure = P0, totalTemperature = T0,
                                            velocity = [0.0]))
  Oblique.setBC!(grid, :right, Oblique.Outlet(pressure = pb * P0))

  integ = Oblique.init(problem(boundary), Oblique.MUSCLHancock(), grid;
                   ws = Oblique.Workspace(60 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.8))
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    p = P0 * (1 + (pb - 1) * x / LEN)
    T = T0 * (p / P0)^((GAS.gamma - 1) / GAS.gamma)
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, p / (GAS.R * T), [0.0], T, Float64[])
  end
  Oblique.sync!(integ)

  t0 = time()
  change = Inf
  while change > tol && integ.step < maxSteps
    U0 = copy(integ.U)
    Oblique.step!(integ, Inf)
    change = maximum(abs.(integ.U .- U0)) / maximum(abs.(integ.U))
  end
  Oblique.sync!(integ)
  return integ, merge(measure(integ, area, pb, time() - t0), (settled = change <= tol,))
end

# The run against the exact flow: the pressure's L1 error over P0 and the
# spread of the cells' mass flow rho u A, both away from a shock by four cells,
# and where the largest pressure jump is.
function measure(integ, area, pb, wall)
  grid = integ.grid
  flow = nozzleFlow(area, XTHROAT, LEN, P0, T0, pb * P0; gamma = GAS.gamma, R = GAS.R)
  own  = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  x    = [Oblique.cellCentroid(grid, c)[1] for c in own]
  p    = integ.V[own, L.iP]
  h    = LEN / length(own)
  far  = [i for i in eachindex(own) if abs(x[i] - flow.xShock) > 4h]
  err  = sum(abs(p[i] - nozzleState(flow, x[i])[3]) for i in far) / (length(own) * P0)
  mdot = [integ.U[own[i], L.irhou[1]] * area(x[i]) for i in far]
  j    = argmax(p[2:end] .- p[1:end-1])
  xJump = flow.kind === :shock ? (x[j] + x[j + 1]) / 2 : NaN
  return (kind = flow.kind, steps = integ.step, wall = wall, err = err,
          spread = (maximum(mdot) - minimum(mdot)) / maximum(mdot),
          xShock = flow.xShock, xJump = xJump, h = h)
end

function row(pb, label, r)
  shock = isnan(r.xJump) ? "" :
          @sprintf("   shock at %.4f (exact %.4f, %.2f cells)", r.xJump, r.xShock,
                   abs(r.xJump - r.xShock) / r.h)
  @printf("p_b/p0 %-6g %-24s %6d steps %6.1f s   L1 error %.3e   mass flow spread %.1e%s\n",
          pb, label, r.steps, r.wall, r.err, r.spread, shock)
end

##
# The three regimes at 120 cells.
results = [(area, pb, label, main(area, pb)) for (area, pb, label) in CASES]
for (_, pb, label, (_, r)) in results
  row(pb, label, r)
end

# A cylindrical blast, 'blast_2D.jl''s: a disc of radius 0.15 m at 10 bar in
# air at 1 bar, at 0.15 ms, before it meets the box's walls. In a duct whose
# section is the radius, closed at the axis, it is the radial flow alone,
# against which the box's cells are read at their radii.
const BLAST = (radius = 0.15, rhoIn = 1.0, pIn = 1.0e6, rhoOut = 0.125, pOut = 1.0e5, tEnd = 1.5e-4)
const BLAST_PROBLEM = Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
                                  Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Venkatakrishnan(0.3),
                                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

function blastRun(grid, problem, r)
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end
  integ = Oblique.init(problem, Oblique.MUSCLHancock(), grid;
                   ws = Oblique.Workspace(60 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.3, endPolicy = Oblique.LandOnEnd()))
  th = problem.physics.thermo
  for c = 1:grid.nCells
    inside = r(Oblique.cellCentroid(grid, c)) <= BLAST.radius
    rho, p = inside ? (BLAST.rhoIn, BLAST.pIn) : (BLAST.rhoOut, BLAST.pOut)
    Oblique.setConservedFromPrimitive!(problem.physics, integ.U, c, rho, zeros(grid.dim),
                                   p / (rho * th.R), Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, BLAST.tEnd)
  return integ
end

function radialBlast(n)
  grid = Oblique.UnstructGrid(range(0.0, 0.5, length = n + 1); area = identity)
  problem = Oblique.Problem(Oblique.Euler(dim = 1, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  integ = blastRun(grid, problem, x -> x[1])
  own = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  r   = [Oblique.cellCentroid(grid, c)[1] for c in own]
  p   = integ.V[own, Oblique.layout(problem.physics).iP]
  return function (x)
    i = clamp(searchsortedlast(r, x), 1, length(r) - 1)
    w = (x - r[i]) / (r[i + 1] - r[i])
    return (1 - w) * p[i] + w * p[i + 1]
  end
end

# The box's L1 difference from the duct's pressure, over BLAST.pIn, in the
# cells within 0.45 m of the centre.
function boxAgainstDuct(n, pDuct)
  grid  = Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0])
  r(x)  = sqrt((x[1] - 0.5)^2 + (x[2] - 0.5)^2)
  integ = blastRun(grid, BLAST_PROBLEM, r)
  iP    = Oblique.layout(BLAST_PROBLEM.physics).iP
  cells = [c for c in Oblique.ownedCells(grid) if r(Oblique.cellCentroid(grid, c)) < 0.45]
  return sum(abs(integ.V[c, iP] - pDuct(r(Oblique.cellCentroid(grid, c)))) for c in cells) /
         (length(cells) * BLAST.pIn)
end

##
# THE STUDY: each regime at 60, 120 and 240 cells under both boundary
# reconstructions, and the orders between them; then the cylindrical blast in
# the box at three spacings against the duct at 4000 cells.
if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  println()
  for (area, pb, label) in CASES, (name, boundary) in (("FaceBoundary", Oblique.FaceBoundary()),
                                                 ("CellBoundary", Oblique.CellBoundary()))
    rs = [main(area, pb; n = n, boundary = boundary)[2] for n in (60, 120, 240)]
    e  = [r.err for r in rs]
    unsteady = [n for (n, r) in zip((60, 120, 240), rs) if !r.settled]
    @printf("p_b/p0 %-6g %-24s %-12s L1 %.2e %.2e %.2e   orders %.2f %.2f%s\n", pb, label, name,
            e..., log2(e[1] / e[2]), log2(e[2] / e[3]),
            isempty(unsteady) ? "" : "   (not steady at " * join(unsteady, ", ") * " cells)")
  end
  println()
  pDuct = radialBlast(4000)
  e = [boxAgainstDuct(n, pDuct) for n in (80, 160, 320)]
  @printf("cylindrical blast, the box against the duct: L1 %.2e %.2e %.2e at 80, 160, 320   orders %.2f %.2f\n",
          e..., log2(e[1] / e[2]), log2(e[2] / e[3]))
end

##
using Plots

pPlot = plot(xlabel = "x [m]", ylabel = "p/p0", legend = :bottomleft)
mPlot = plot(xlabel = "x [m]", ylabel = "Mach number", legend = :topleft)
xs = range(0.0, LEN, length = 600)
for (area, pb, label, (integ, r)) in results
  flow = nozzleFlow(area, XTHROAT, LEN, P0, T0, pb * P0; gamma = GAS.gamma, R = GAS.R)
  grid = integ.grid
  own  = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  x    = [Oblique.cellCentroid(grid, c)[1] for c in own]
  exact = [nozzleState(flow, xi) for xi in xs]
  plot!(pPlot, xs, [s[3] / P0 for s in exact], color = :black, label = "")
  scatter!(pPlot, x, integ.V[own, L.iP] ./ P0, ms = 2, label = label)
  c(s) = sqrt(GAS.gamma * s[3] / s[1])
  plot!(mPlot, xs, [s[2] / c(s) for s in exact], color = :black, label = "")
  scatter!(mPlot, x, [integ.V[k, L.iu[1]] / sqrt(GAS.gamma * GAS.R * integ.V[k, L.iT]) for k in own],
           ms = 2, label = label)
end
plot(pPlot, mPlot, layout = (2, 1), size = (700, 700))
