# A Mach 6 bow shock on a cylinder, and the face fluxes that hold it.
#
# This is the example for the face fluxes built beside Roe's: the AUSM family's,
# HLLC and HLLC-LM, and the two written for every physics, Rusanov's and the
# central-upwind flux. A Mach 6 stream meets a
# cylinder of radius R that the mesh does not fit, a cut-cell octree on
# [-2R, 2R]^2, and a detached bow shock stands ahead of it. Billig's
# correlation (1967), a fit to experiments, gives the shock's stand-off on the
# stagnation line and its shape:
#
#     stand-off  0.386 exp(4.67/M^2) R = 0.4395 R
#     shape      x = Rc (M^2 - 1) (sqrt(1 + y^2/((M^2 - 1) Rc^2)) - 1),  Rc = 1.386 exp(1.8/(M - 1)^0.75) R
#
# The 'nose' below is how far the stagnation line's shock stands ahead of the
# shock on the rows nearest y = 0.25 R, 0.014 to 0.015 R on Billig's shape.
#
# WHAT IT MEASURES, the stand-off and the nose at 36 R/u from rest ('wandering':
# the stand-off moved by a tenth of a cell or more over the last 3 R/u; 'asym':
# a forebody cell's pressure differs from its mirror's in y = 0 by a hundredth
# of the normal shock's or more):
#
#   D/h, scheme          Roe                          AUSM            AUSM+           SLAU2
#   64, first order      0.225 R, nose -0.109 R,      0.462, 0.019    0.471, 0.010    0.464, 0.012
#                        wandering
#   128, first order     0.034 R, no nose             0.454, 0.015    0.456, 0.010    0.456, 0.014
#   64, MUSCL-Hancock    0.472, 0.042                 0.466, 0.031,   0.462, 0.025,   0.467, 0.029
#                                                     wandering       asym
#   128, MUSCL-Hancock   0.461, 0.006, asym,          0.452, 0.016,   0.452, 0.015,   0.456, 0.018,
#                        wandering                    asym            asym            asym, wandering
#
#   D/h, scheme          HLLC                  HLLC-LM         central-upwind   Rusanov, CFL 0.22
#   64, first order      0.466, 0.018          0.464, 0.017    0.468, 0.016     0.469, 0.017
#   128, first order     0.459, 0.018, asym,   0.457, 0.016,   0.457, 0.015     0.459, 0.015
#                        wandering             asym
#   64, MUSCL-Hancock    0.467, 0.028          0.465, 0.016,   0.450, 0.014     0.453, 0.017
#                                              asym, wandering
#   128, MUSCL-Hancock   0.451, 0.013          0.451, 0.015,   0.450, 0.015     0.450, 0.015
#                                              asym, wandering
#
# - At first order Roe's flux forms the carbuncle: the shock on the stagnation
#   line collapses onto the body, at D/128 to 0.034 R of it, and on the rows at
#   0.25 R the pressure ahead of the body nowhere reaches halfway to the normal
#   shock's, so there is no nose to measure. The three AUSM fluxes are steady,
#   symmetric to round-off and on Billig's shape, their stand-off 3.2% to 3.8%
#   above his at D/128.
# - At second order AUSM, AUSM+, HLLC, HLLC-LM, the central-upwind and
#   Rusanov's fluxes hold the stand-off at 0.450 to 0.452 R at D/128, 2.4% to
#   2.9% above Billig's, and SLAU2 and Roe's flux at 0.456 and 0.461 R. Under
#   those two the shock beside the stagnation line falls out of mirror symmetry
#   there and moves, by 0.17 and 0.78 of a cell over the last 3 R/u, and under
#   AUSM and AUSM+ it falls out of symmetry and is steady (a cut cell's wall row
#   is first order, and Barth and Jespersen's limiter reads it, not yet
#   resolved).
# - HLLC, exact at a contact as Roe's flux is, forms no carbuncle here, but at
#   first order at D/128 the shock beside the stagnation line wanders and falls
#   out of mirror symmetry (2.4e-1); with MUSCL-Hancock it is steady and
#   symmetric to 4e-4 and 8e-4 at the two spacings. HLLC-LM falls out of
#   symmetry at first order at D/128, steady (2.7e-1), and with MUSCL-Hancock
#   wanders out of symmetry at both spacings (1.7e-1, 3.3e-1). The
#   central-upwind flux and Rusanov's, which resolve no contact, hold the shock
#   steady and symmetric to round-off at both spacings and orders, 2.3% to 3.0%
#   above Billig's at second order.
# - A row that wanders or falls out of symmetry is a moment of a shock that has
#   not settled, and moves with any change: a cell beside the inlet limited
#   along it and toward it apart, which moved the steady rows by nothing in
#   their printed digits, moved those by up to a cell, and the step taken as
#   the faces' sum of wave speeds, the same, settled four of them and unsettled
#   one that had settled.
# - Rusanov's flux needs half the others' CFL number here, 0.22 against 0.45:
#   the first step is taken from the gas at rest, and its dissipation at the
#   inlet face runs at the stream's speed, 6.5 times the sound speed there,
#   which at the others' drives the first cell's pressure negative.
# - The stream enters through the inlet into gas at rest. Started with the
#   stream everywhere, the gas leaving the cylinder's back exceeds the escape
#   speed 2c/(gamma - 1) and opens a vacuum there, which SLAU2 fails and Roe and
#   AUSM+ run. HLLC runs it at both orders; HLLC-LM,
#   Rusanov's and the central-upwind flux at first order only.
# - The drag, from the cut cells' wall facets, still moves by several percent
#   at 36 R/u as the flow behind the body settles; it is printed, not measured.
#
# The default run is AUSM+ at D/64 and first order, then Roe, SLAU2 and the
# central-upwind flux beside it: about a minute on one thread.

using Oblique
using Printf

# THE RESOLUTION STUDY IN THIS FILE IS OFF BY DEFAULT. Without its D/128 rows it
# is about four minutes at four threads, and with them twenty-five:
#
#     OBLIQUE_STUDIES=1 julia -t 4 bow_shock_2D.jl     # D/64
#     OBLIQUE_STUDIES=all julia -t 4 bow_shock_2D.jl   # the whole tables
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

const GAS        = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
const MACH       = 6.0
const R          = 1.0
const HALF       = 2.0                                    # the box is [-2R, 2R]^2
const P1, RHO1   = 1.0e5, 1.0
const U1         = MACH * sqrt(GAS.gamma * P1 / RHO1)
const P2         = P1 * (2 * GAS.gamma * MACH^2 - (GAS.gamma - 1)) / (GAS.gamma + 1)
const T_END      = 36 * R / U1

const BILLIG     = 0.386 * exp(4.67 / MACH^2) * R
const BILLIG_RC  = 1.386 * exp(1.8 / (MACH - 1)^0.75) * R
billigShape(y)   = BILLIG_RC * (MACH^2 - 1) * (sqrt(1 + y^2 / ((MACH^2 - 1) * BILLIG_RC^2)) - 1)

problem(flux) = Oblique.Problem(Oblique.Euler(dim = 2, thermo = GAS),
                            Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.BarthJespersen(),
                                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                             reconstructVars = Oblique.PrimitiveVars()))
const L = Oblique.layout(problem(Oblique.RoeFlux()).physics)

# A uniform tree with the cylinder cut into it; the stream enters on the left
# and leaves wherever it reaches the box.
function cylinderGrid(level)
  grid = Oblique.OctreeGrid([-HALF, -HALF], [HALF, HALF]; level = level)
  Oblique.embedBoundary!(grid, Oblique.Sphere([0.0, 0.0], R); names = :cylinder)
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = P1, density = RHO1, velocity = [U1, 0.0]))
  for side in (:right, :top, :bottom)
    Oblique.setBC!(grid, side, Oblique.Zerograd())
  end
  Oblique.setBC!(grid, :cylinder, Oblique.SlipWall())
  return grid
end

# The shock on the row of cells centred at height y: from the inflow, where the
# pressure first passes halfway between the free stream and the normal shock's,
# interpolated between centroids.
function shockAt(integ, y)
  grid = integ.grid
  half = (P1 + P2) / 2
  row  = sort([(Oblique.cellCentroid(grid, c)[1], integ.V[c, L.iP]) for c = 1:grid.nInteriorCells
               if Oblique.isOwned(grid, c) && Oblique.cellVolume(grid, c) > 0 &&
                  abs(Oblique.cellCentroid(grid, c)[2] - y) < 1.0e-9 && Oblique.cellCentroid(grid, c)[1] < 0])
  for k = 2:length(row)
    if row[k][2] > half
      (x0, p0), (x1, p1) = row[k - 1], row[k]
      return x0 + (half - p0) / (p1 - p0) * (x1 - x0)
    end
  end
  return NaN
end

# The two rows at +-y, averaged: the line y = 0 is a line of faces.
shockPair(integ, y) = (shockAt(integ, -y) + shockAt(integ, y)) / 2
cellWidth(integ)    = Oblique.cellSize(integ.grid, 1)[1]

standoff(integ) = -R - shockPair(integ, cellWidth(integ) / 2)

# The nose: the stagnation line's shock against the rows nearest y = 0.25 R.
function nose(integ)
  h  = cellWidth(integ)
  yq = h * (floor(0.25 * R / h) + 0.5)
  return shockPair(integ, yq) - shockPair(integ, h / 2), billigShape(yq)
end

# The largest difference in pressure between a forebody cell and its mirror in
# y = 0, over the normal shock's pressure.
function asymmetry(integ)
  grid = integ.grid
  at   = Dict{Tuple{Int,Int},Int}()
  for c = 1:grid.nInteriorCells
    Oblique.isOwned(grid, c) && Oblique.cellVolume(grid, c) > 0 || continue
    x = Oblique.cellCentroid(grid, c)
    x[1] < 0 && (at[(round(Int, x[1] * 1e6), round(Int, x[2] * 1e6))] = c)
  end
  worst = 0.0
  for ((i, j), c) in at
    m = get(at, (i, -j), 0)
    m == 0 || (worst = max(worst, abs(integ.V[c, L.iP] - integ.V[m, L.iP]) / P2))
  end
  return worst
end

# The drag coefficient, from the cut cells' own wall facets: the momentum the
# scheme puts into the body.
function drag(integ)
  grid = integ.grid
  fx   = 0.0
  for k = 1:length(grid.cut)
    c = grid.cut.cutCell[k]
    Oblique.isOwned(grid, c) && (fx += integ.V[c, L.iP] * grid.cut.wallAreaVec[k, 1])
  end
  return fx / (0.5 * RHO1 * U1^2 * 2R)
end

function main(; flux = Oblique.AUSMPlusFlux(), level = 7, scheme = Oblique.EulerExplicit(), cfl = 0.45,
                verbose = true, vtk = false,
                exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec())
  grid  = cylinderGrid(level)
  name  = string(nameof(typeof(flux)))

  # The stand-off at each output, so a run can say whether it still moves.
  history = Float64[]
  diagnostics = function (integ, n)
    push!(history, standoff(integ))
    verbose || return
    @printf("%-12s t u/R %5.1f  step %5d  stand-off %.4f R  Cd %.4f  max P %.4g Pa\n", name,
            integ.t * U1 / R, integ.step, standoff(integ), drag(integ),
            Oblique.reduceMax(integ.grid, integ.V, L.iP))
  end
  output = function (integ, n)
    vtk || return
    nc = integ.grid.nCells
    Oblique.outputVTK(integ.grid, n, "outBowShock2D",
                  [(var = view(integ.U, 1:nc, L.irho), name = "Density[kg/m3]"),
                   (var = view(integ.V, 1:nc, L.iP), name = "Pressure[Pa]"),
                   (var = view(integ.V, 1:nc, L.iT), name = "Temperature[K]")],
                  [(var = view(integ.V, 1:nc, L.iu), name = "Velocity[m/s]")])
  end

  every = Oblique.EveryTime(T_END / 12)
  integ = Oblique.init(problem(flux), scheme, grid; ws = Oblique.Workspace(150 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = cfl), exec = exec,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # Gas at rest everywhere, the cylinder's covered cells included.
  for c = 1:grid.nCells
    integ.U[c, L.irho]   = RHO1
    integ.U[c, L.irhou] .= 0.0
    integ.U[c, L.irhoEt] = RHO1 * GAS.Cv * P1 / (RHO1 * GAS.R)
  end
  Oblique.sync!(integ)

  t0 = time()
  Oblique.solve!(integ, T_END)
  wall = time() - t0
  dn, dnB = nose(integ)
  return integ, (flux = name, steps = integ.step, wall = wall, standoff = standoff(integ),
                 nose = dn, noseBillig = dnB, asymmetry = asymmetry(integ), Cd = drag(integ),
                 moved = abs(history[end] - history[end - 1]) / cellWidth(integ))
end

# 'moved' is how far, in cells, the stand-off moved over the last 3 R/u.
function row(label, r)
  @printf("%-30s %5d %6.1fs   stand-off %.4f R (%+5.1f%%)   nose %+.3f R (Billig %.3f)   asymmetry %.1e   moved %.2f   Cd %.4f\n",
          label, r.steps, r.wall, r.standoff, 100 * (r.standoff / BILLIG - 1), r.nose, r.noseBillig,
          r.asymmetry, r.moved, r.Cd)
end

##
# AUSM+ at sixty-four cells across the diameter, first order.
@printf("Billig's stand-off %.4f R\n", BILLIG)
integ, res = main(vtk = true);

##
# Roe's, SLAU2's and the central-upwind flux's beside it: the carbuncle, and the
# shock it does not form.
println()
row("AUSM+, D/64, first order", res)
for flux in (Oblique.RoeFlux(), Oblique.SLAU2Flux(), Oblique.CentralUpwindFlux())
  row(string(nameof(typeof(flux)), ", D/64, first order"), main(flux = flux, verbose = false)[2])
end

##
# THE TABLES: eight fluxes at two spacings, first and second order.
if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  println()
  for (scheme, order) in ((Oblique.EulerExplicit(), "first order"), (Oblique.MUSCLHancock(), "MUSCL-Hancock")),
      level in (FINEST ? (7, 8) : (7,)),
      flux in (Oblique.RoeFlux(), Oblique.AUSMFlux(), Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.HLLCFlux(),
               Oblique.HLLCLMFlux(), Oblique.CentralUpwindFlux(), Oblique.RusanovFlux())
    cfl = flux isa Oblique.RusanovFlux ? 0.22 : 0.45
    r = main(flux = flux, level = level, scheme = scheme, cfl = cfl, verbose = false)[2]
    row(@sprintf("%s, D/%d, %s", r.flux, 2^(level - 1), order), r)
  end
  FINEST || println("(D/128 is skipped; OBLIQUE_STUDIES=all runs it)")
end

##
using Plots

# The pressure field, cell by cell, and the shock found on each row against
# Billig's shape.
grid   = integ.grid
pField = plot(xlims = (-HALF, HALF), ylims = (-HALF, HALF), aspect_ratio = :equal, legend = :topright,
              xlabel = "x / R", ylabel = "y / R", title = "Pressure, AUSM+, D/64")
for c = 1:grid.nCells
  Oblique.isOwned(grid, c) && Oblique.cellVolume(grid, c) > 0 || continue
  xc = Oblique.cellCentroid(grid, c); h = Oblique.cellSize(grid, c)
  v  = clamp((integ.V[c, L.iP] - P1) / (1.2 * P2 - P1), 0, 1)
  plot!(pField, Shape(xc[1] .+ 0.5 * h[1] * [-1, 1, 1, -1], xc[2] .+ 0.5 * h[2] * [-1, -1, 1, 1]),
        c = cgrad(:turbo)[v], lw = 0, lc = :match, label = false)
end
h  = cellWidth(integ)
ys = [h * (k + 0.5) for k = -round(Int, 1.5R / h):round(Int, 1.5R / h) - 1]
xs = [shockAt(integ, y) for y in ys]
x0 = -R - BILLIG
plot!(pField, x0 .+ billigShape.(ys), ys, lw = 2, c = :white, label = "Billig")
scatter!(pField, xs, ys, ms = 2, mc = :black, msw = 0, label = "shock")
