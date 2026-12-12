# Steady viscous flow past a circular cylinder, on cut cells, at Re = 20 and 40.
#
# This is the example for the viscous terms on a cut mesh: a no-slip wall that
# is not a face of the mesh, the drag 'surfaceLoads' reads off it, and the step
# the explicit viscous term allows beside it. Air at Mach 0.2 flows past a
# cylinder of unit diameter in a box of 32 diameters, on an octree graded from
# one cell per diameter in the far field to D/16 or D/32 at the wall. Below
# Re = 47 the flow is steady and symmetric, with two attached eddies behind the
# body.
#
# The published values, all for incompressible flow, are computations by
# Fornberg (1980), Dennis & Chang (1970), Linnick & Fasel (2005) and Taira &
# Colonius (2007), and Coutanceau & Bouard's (1977) measured wakes:
#
#   Re   Cd             L/D, the wake's length from the rear of the body
#   20   2.00 to 2.06   0.91 to 0.94
#   40   1.50 to 1.54   2.13 to 2.35
#
# WHAT IT MEASURES: the drag and the wake, averaged over the last 20 of 60
# convective times D/U, at four threads:
#
#   mesh              Re   cells    Cd      L/D     |Cl|     time
#   D/16, 32 D box    20    2774   2.110   1.026   3e-14    108 s
#   D/32, 32 D box    20    8860   2.003   0.981   5e-14    777 s
#   D/32, 64 D box    20   21148   2.009   0.981   6e-14   1234 s
#   D/16, 32 D box    40    2774   1.696   2.366   4e-13     67 s
#   D/32, 32 D box    40    8860   1.553   2.382   5e-14    424 s
#
# - At D/32 the drag is at the published spread's lower end at Re 20 and 0.8%
#   above its upper end at Re 40. It has not converged, having fallen 5.1% and
#   8.4% from D/16; a third spacing would cost about ten times the second,
#   since the viscous step falls as h^2.
# - The wake is 4% longer than the spread at Re 20 and 1% at Re 40.
# - The box costs 0.3% of the drag: 64 diameters move Cd from 2.003 to 2.009.
# - The flow is symmetric to round-off: |Cl| is 4e-13 at most.
#
# THE STEP. The explicit viscous limit counts the cylinder's wall face, as a box
# counts its boundary faces, because a no-slip ghost couples to its cell across
# 'gradientDistance'. A step 1.4 times too long for the wall's cells cost Re 20
# its symmetry (Cl swinging by 0.1, the drag about 3% low), and Re 40, whose
# viscous limit binds less, does not show it. So did a CFL number of 1.4 at
# D/32 (|Cl| 0.46), the wall cells' viscous limit binding there; 0.8 holds it.
#
# THE FAR FIELD HOLDS A PRESSURE, and a held pressure reflects sound. The
# start's sound sloshes in the box long after the wake is steady, moving the
# drag by about 1% either way, which is why each row is an average; the ranges
# are printed with it. A non-reflecting far field would remove it.
#
# The default run is Re 40 at D/16 for 50 convective times: about two minutes on
# one thread.

using Oblique
using Printf

# THE RESOLUTION STUDY IN THIS FILE IS OFF BY DEFAULT. Without its D/32 rows it
# is about a minute at four threads, and with them 22 minutes:
#
#     OBLIQUE_STUDIES=1 julia -t 4 examples/cylinder_compressible_2D.jl     # D/16
#     OBLIQUE_STUDIES=all julia -t 4 examples/cylinder_compressible_2D.jl   # the whole table
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

# --- The flow. Air at Mach 0.2 past a cylinder of unit diameter. -----------
const GAS          = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
const T_INF, P_INF = 300.0, 1.0e5                      # K, Pa
const RHO_INF      = P_INF / (GAS.R * T_INF)
const MACH         = 0.2
const U_INF        = MACH * sqrt(GAS.gamma * P_INF / RHO_INF)
const DIAM         = 1.0                               # m
const PR           = 0.72
const G1           = GAS.gamma - 1
const P0           = P_INF * (1 + G1 / 2 * MACH^2)^(GAS.gamma / G1)   # the reservoir
const T0           = T_INF * (1 + G1 / 2 * MACH^2)

# The box is 'box' diameters square, the cylinder ten diameters from the inflow
# and on the box's centre line, which is a line of faces at every level.
centre(box) = [10.0 * DIAM, box / 2]

# An octree graded towards the body: a cell is split while it is within four of
# its own widths of the surface, down to 'wallLevel', and the near wake, four
# diameters of it, is held one level coarser. The far field is 'wallLevel - 4'.
function cylinderMesh(wallLevel; box = 32.0)
  geom = Oblique.Sphere(centre(box), DIAM / 2)
  h(l) = box / 2.0^l
  c    = centre(box)
  refine = function (x, l)
    abs(Oblique.signedDistance(geom, x, 0.0)) < 4 * h(l) && return true
    return l < wallLevel - 1 && c[1] - DIAM < x[1] < c[1] + 4 * DIAM && abs(x[2] - c[2]) < 1.5 * DIAM
  end
  grid = Oblique.OctreeGrid([0.0, 0.0], [box, box]; level = wallLevel - 4, maxLevel = wallLevel,
                        refine = refine)
  Oblique.embedBoundary!(grid, geom; names = :cylinder)

  # A reservoir upstream, the ambient pressure downstream and to the sides, and
  # a no-slip, adiabatic cylinder.
  Oblique.setBC!(grid, :left,   Oblique.TotalPressure(totalPressure = P0, totalTemperature = T0,
                                              velocity = [1.0, 0.0]))
  Oblique.setBC!(grid, :right,  Oblique.Outlet(pressure = P_INF))
  for side in (:top, :bottom)
    Oblique.setBC!(grid, side, Oblique.Pressure(pressure = P_INF, density = RHO_INF, velocity = [U_INF, 0.0]))
  end
  Oblique.setBC!(grid, :cylinder, Oblique.NoSlipWall())
  return grid
end

# The length of the recirculation behind the body, in diameters from its rear:
# where u on the row of cells just above the centre line changes sign.
function wakeLength(integ, box)
  grid = integ.grid
  L    = Oblique.layout(integ.physics)
  c    = centre(box)
  row  = Tuple{Float64,Float64}[]
  for k = 1 : grid.nCells
    Oblique.isOwned(grid, k) || continue
    x = Oblique.cellCentroid(grid, k)
    (x[1] > c[1] + DIAM / 2 && 0 < x[2] - c[2] <= Oblique.cellSize(grid, k)[2] / 2 + 1.0e-12) || continue
    push!(row, (x[1], integ.V[k, L.iu[1]]))
  end
  sort!(row)
  for k = 1 : length(row) - 1
    if row[k][2] < 0 && row[k + 1][2] >= 0
      (xa, ua), (xb, ub) = row[k], row[k + 1]
      return (xa - (xb - xa) * ua / (ub - ua) - (c[1] + DIAM / 2)) / DIAM
    end
  end
  return 0.0
end

function main(; Re = 40.0, wallLevel = 9, box = 32.0, tEnd = 50.0, average = 20.0,
                verbose = true, exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec())
  mu   = RHO_INF * U_INF * DIAM / Re
  grid = cylinderMesh(wallLevel; box = box)
  problem = Oblique.Problem(
      Oblique.NavierStokes(dim = 2, thermo = GAS,
                       transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu),
                                                      Pr = PR)),
      Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Venkatakrishnan(5.0),
                       gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                       faceGradient = Oblique.Corrected()))
  L = Oblique.layout(problem.physics)
  q = 0.5 * RHO_INF * U_INF^2 * DIAM

  # Cd, Cl and the wake once a convective time, U t / D, after the start.
  history = NTuple{4,Float64}[]
  record = function (integ, n)
    F = Oblique.surfaceLoads(integ, :cylinder).force
    s = (integ.t * U_INF / DIAM, F[1] / q, F[2] / q, wakeLength(integ, box))
    push!(history, s)
    verbose && n % 10 == 0 &&
      @printf("Re %3.0f  t U/D %5.1f  step %6d  Cd %.4f  Cl %+.4f  L/D %.3f\n", Re, s[1],
              integ.step, s[2], s[3], s[4])
  end

  integ = Oblique.init(problem, Oblique.MUSCLHancock(), grid;
                   ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.8), exec = exec,
                   callbacks = (Oblique.Callback(Oblique.EveryTime(DIAM / U_INF), record),))

  # The free stream everywhere, the cylinder's covered cells included.
  E = GAS.Cv * T_INF + 0.5 * U_INF^2
  for c = 1 : grid.nCells
    integ.U[c, L.irho]     = RHO_INF
    integ.U[c, L.irhou[1]] = RHO_INF * U_INF
    integ.U[c, L.irhou[2]] = 0.0
    integ.U[c, L.irhoEt]   = RHO_INF * E
  end
  Oblique.sync!(integ)

  cells = count(c -> Oblique.isOwned(grid, c), 1 : grid.nCells)
  verbose && @printf("Re %.0f: %d cells, D/%d at the wall, minFraction %.2e\n", Re, cells,
                     round(Int, DIAM / (box / 2.0^wallLevel)), Oblique.cutReport(grid.cut).minFraction)
  t0 = time()
  Oblique.solve!(integ, tEnd * DIAM / U_INF)
  wall = time() - t0

  # The mean and the spread over the last 'average' convective times: the
  # boundaries hold a pressure, which reflects sound, and the start's sound
  # sloshes in the box long after the wake is steady.
  last = [s for s in history if s[1] >= tEnd - average - 1.0e-9]
  stat(k) = (sum(s[k] for s in last) / length(last), minimum(s[k] for s in last), maximum(s[k] for s in last))
  res = (Re = Re, cells = cells, steps = integ.step, wall = wall, Cd = stat(2), Cl = stat(3),
         wake = stat(4))
  verbose && @printf("Re %.0f after %.0f D/U, %d steps, %.0f s: Cd %.3f (%.3f to %.3f), L/D %.3f (%.3f to %.3f), |Cl| <= %.1e\n",
                     Re, tEnd, integ.step, wall, res.Cd..., res.wake..., maximum(abs, res.Cl[2:3]))
  return integ, res, history
end

##
# Re = 40 at sixteen cells across the diameter.
integ, res, history = main();

##
# THE TABLE: both Reynolds numbers at two wall spacings, and the larger box.
function row(label, r)
  @printf("%-14s %3.0f %7d %7d %7.0fs   %.3f  %.3f-%.3f   %.3f  %.3f-%.3f   %.1e\n", label, r.Re, r.cells,
          r.steps, r.wall, r.Cd..., r.wake..., maximum(abs, r.Cl[2:3]))
end

if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  @printf("\n%-14s %3s %7s %7s %8s   %-18s   %-18s   %s\n", "mesh", "Re", "cells", "steps", "time",
          "Cd, mean and range", "L/D, mean and range", "|Cl|")
  for Re in (20.0, 40.0), lev in (FINEST ? (9, 10) : (9,))
    row(@sprintf("D/%d, 32 D", 2^(lev - 5)), main(Re = Re, wallLevel = lev, tEnd = 60.0, verbose = false)[2])
  end
  if FINEST
    row("D/32, 64 D", main(Re = 20.0, wallLevel = 11, box = 64.0, tEnd = 60.0, verbose = false)[2])
  else
    println("(D/32 is skipped; OBLIQUE_STUDIES=all runs it)")
  end
end

##
using Plots

# The drag and the wake through the run: the start, then the sound in the box.
t = [s[1] for s in history]
plot(t, [s[2] for s in history], label = "Cd", lw = 2, xlabel = "U t / D")
plot!(t, [s[4] for s in history], label = "L/D", lw = 2)
