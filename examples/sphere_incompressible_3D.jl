# Steady incompressible flow past a sphere at Re = 50 and 100, on cut cells in
# 3D.
#
# This is the example for a three-dimensional run: PISO on an octree graded to a
# body the mesh does not fit, the drag 'surfaceLoads' reads off it, and threads.
# A uniform stream of unit speed passes a sphere of unit diameter at the centre
# of a cube 16 diameters wide, its sides slip walls, on an octree graded over
# four levels from the far field to D/8, D/16 or D/32 at the wall, a level
# coarser in the first three diameters of the wake. Below Re = 210 the flow is
# steady and axisymmetric, with a ring vortex behind the body.
#
# The published values, computations by Johnson & Patel (1999) and Mittal
# (1999) and Taneda's (1956) measured wake:
#
#   Re    Cd             L/D, the wake from the rear    separation, from the front
#   50    1.57           0.40 to 0.44
#   100   1.08 to 1.13   0.86 to 0.92, Taneda 0.89      about 127 degrees
#
# WHAT IT MEASURES, at 40 convective times, steady to 1e-5 in the drag, four
# threads:
#
#   mesh   Re    cells  steps    time   Cd      L/D     separation
#   D/8    50    15356    347     28 s  1.526   0.335   150.1 deg
#   D/16   50    33216    699    118 s  1.523   0.407   143.6 deg
#   D/32   50   128612   1405    919 s  1.544   0.384   139.6 deg
#   D/8    100   15356    354     29 s  1.095   0.745   137.2 deg
#   D/16   100   33216    717    124 s  1.080   0.807   130.1 deg
#   D/32   100  128612   1449    965 s  1.074   0.838   127.9 deg
#
# - At Re 100 the drag falls through the published spread's lower end, by 0.015
#   and then 0.006 a halving, to 0.6% below it at D/32; the separation
#   converges on the published angle; the wake grows by 8% and 4% a halving and
#   is 3% short of the spread at D/32, where the near wake is held a level
#   coarser than the wall.
# - At Re 50 the drag is within 3% of the published value at every spacing.
#   The wake, a third of a diameter, is three to six cells long at D/8 and
#   D/16 and does not converge monotonically.
# - The flow is steady by about 20 convective times. A step of PISO on the
#   D/32 mesh's 128 612 cells took about 0.65 s at four threads.
#
# The default run is Re 100 at D/8: about a minute and a half on one thread.

using Oblique
using Printf

# THE RESOLUTION STUDY IN THIS FILE IS OFF BY DEFAULT. Without its D/32 rows it
# is about six minutes at four threads, and with them forty:
#
#     OBLIQUE_STUDIES=1 julia -t 4 sphere_incompressible_3D.jl     # D/8 and D/16
#     OBLIQUE_STUDIES=all julia -t 4 sphere_incompressible_3D.jl   # the whole table
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

const DIAM   = 1.0
const BOX    = 16.0
const CENTRE = [BOX / 2, BOX / 2, BOX / 2]      # on a line of faces at every level
const BODY   = Oblique.Sphere(CENTRE, DIAM / 2)

# An octree graded towards the body: a cell is split while it is within four of
# its own widths of the surface, down to 'wallLevel', and the first three
# diameters of the wake are held one level coarser. The far field is
# 'wallLevel - 4'.
function sphereMesh(wallLevel)
  h(l) = BOX / 2.0^l
  c    = CENTRE
  refine = function (x, l)
    abs(Oblique.signedDistance(BODY, x, 0.0)) < 4 * h(l) && return true
    return l < wallLevel - 1 && c[1] - DIAM < x[1] < c[1] + 3 * DIAM &&
           hypot(x[2] - c[2], x[3] - c[3]) < DIAM
  end
  grid = Oblique.OctreeGrid([0.0, 0.0, 0.0], [BOX, BOX, BOX]; level = wallLevel - 4,
                        maxLevel = wallLevel, refine = refine)
  # No state redistribution: the momentum solve is implicit.
  Oblique.embedBoundary!(grid, BODY; names = :sphere, redistribute = false)

  Oblique.setBC!(grid, :left,  Oblique.VelocityInlet(velocity = [1.0, 0.0, 0.0]))
  Oblique.setBC!(grid, :right, Oblique.PressureOutlet(pressure = 0.0))
  for side in (:bottom, :top, :front, :back)
    Oblique.setBC!(grid, side, Oblique.SlipWall())
  end
  Oblique.setBC!(grid, :sphere, Oblique.NoSlipWall())
  return grid
end

problem(Re) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = DIAM / Re),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                     faceGradient = Oblique.Corrected()))

# The drag coefficient, the dynamic pressure 1/2 rho U^2 over the frontal area.
dragCoefficient(integ) = Oblique.surfaceLoads(integ, :sphere).force[1] / (0.5 * pi * DIAM^2 / 4)

# The length of the recirculation behind the body, in diameters from its rear:
# where u changes sign along the cells beside the axis, which is a line of
# cell edges.
function wakeLength(integ)
  grid = integ.grid
  row  = Tuple{Float64,Float64}[]
  for k in Oblique.ownedCells(grid)
    x = Oblique.cellCentroid(grid, k)
    h = Oblique.cellSize(grid, k)
    (x[1] > CENTRE[1] + DIAM / 2 && 0 < x[2] - CENTRE[2] <= h[2] / 2 + 1.0e-12 &&
     0 < x[3] - CENTRE[3] <= h[3] / 2 + 1.0e-12) || continue
    push!(row, (x[1], integ.U[k, 1]))
  end
  sort!(row)
  for k = 1 : length(row) - 1
    if row[k][2] < 0 && row[k + 1][2] >= 0
      (xa, ua), (xb, ub) = row[k], row[k + 1]
      return (xa - (xb - xa) * ua / (ub - ua) - (CENTRE[1] + DIAM / 2)) / DIAM
    end
  end
  return 0.0
end

# Where the boundary layer separates, in degrees from the front stagnation
# point: the angle at which the velocity along the surface changes sign, read
# from the cut cells beside the plane z = centre.
function separationAngle(integ)
  grid = integ.grid
  pts  = Tuple{Float64,Float64}[]
  for k in Oblique.ownedCells(grid)
    Oblique.isCutCell(grid.cut, k) || continue
    x = Oblique.valueLocation(grid, k) .- CENTRE
    h = Oblique.cellSize(grid, k)
    (0 < Oblique.cellCentroid(grid, k)[3] - CENTRE[3] <= h[3] / 2 + 1.0e-12 && x[2] > 0) || continue
    th = atan(x[2], -x[1])                         # 0 at the front, pi at the rear
    ut = integ.U[k, 1] * sin(th) + integ.U[k, 2] * cos(th)
    push!(pts, (th, ut))
  end
  sort!(pts)
  for k = length(pts) - 1 : -1 : 1
    if pts[k][2] > 0 && pts[k + 1][2] <= 0
      (ta, ua), (tb, ub) = pts[k], pts[k + 1]
      return rad2deg(ta - (tb - ta) * ua / (ub - ua))
    end
  end
  return NaN
end

# Steady flow, marched from a uniform stream at a Courant number of one until
# the drag stops changing.
function steady(; Re = 100.0, wallLevel = 7, tEnd = 40.0, verbose = true,
                  exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec())
  grid    = sphereMesh(wallLevel)
  history = Tuple{Float64,Float64}[]
  record = function (integ, n)
    push!(history, (integ.t, dragCoefficient(integ)))
    verbose && n % 5 == 0 && @printf("Re %3.0f  t U/D %5.1f  step %5d  Cd %.4f  L/D %.3f\n",
                                     Re, integ.t, integ.step, history[end][2], wakeLength(integ))
  end
  scheme = Oblique.PISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true))
  integ  = Oblique.init(problem(Re), scheme, grid; ws = Oblique.Workspace(200 * grid.nCells),
                    control = Oblique.StepControl(cfl = 1.0), exec = exec,
                    callbacks = (Oblique.Callback(Oblique.EveryTime(1.0), record),))
  for c = 1 : grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3], integ.U[c, 4] = 1.0, 0.0, 0.0, 0.0
  end
  Oblique.sync!(integ)
  cells = length(Oblique.ownedCells(grid))
  verbose && @printf("Re %.0f: %d cells, D/%d at the wall, minFraction %.2e\n", Re, cells,
                     round(Int, 2.0^wallLevel / BOX), Oblique.cutReport(grid.cut).minFraction)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  wall = time() - t0
  Cd    = dragCoefficient(integ)
  drift = abs(Cd - history[max(1, end - 10)][2])          # over the last ten convective times
  res = (Re = Re, cells = cells, steps = integ.step, wall = wall, Cd = Cd,
         wake = wakeLength(integ), separation = separationAngle(integ), drift = drift)
  verbose && @printf("Re %.0f, D/%d, %d cells: %d steps, %.0f s: Cd %.4f (drift %.0e), L/D %.3f, separation %.1f deg\n",
                     Re, round(Int, 2.0^wallLevel / BOX), cells, res.steps, wall, Cd, drift,
                     res.wake, res.separation)
  return integ, res, history
end

##
# Re = 100 at eight cells across the diameter.
integ, res, history = steady();

##
# THE TABLE: two Reynolds numbers at two wall spacings.
if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  @printf("\n%-6s %4s %7s %6s %7s   %s\n", "mesh", "Re", "cells", "steps", "time", "result")
  for Re in (50.0, 100.0), lev in (FINEST ? (7, 8, 9) : (7, 8))
    r = steady(Re = Re, wallLevel = lev, verbose = false)[2]
    @printf("D/%-4d %4.0f %7d %6d %6.0fs   Cd %.3f  L/D %.3f  separation %.1f deg  (drift %.0e)\n",
            round(Int, 2.0^lev / BOX), Re, r.cells, r.steps, r.wall, r.Cd, r.wake, r.separation,
            r.drift)
  end
  FINEST || println("(D/32 is skipped; OBLIQUE_STUDIES=all runs it)")
end

##
using Plots

# The drag through the run, and u along the cells beside the axis.
pCd = plot([h[1] for h in history], [h[2] for h in history], label = "Cd", lw = 2,
           xlabel = "U t / D", ylims = (0, 3))
grid = integ.grid
axis = sort([(Oblique.cellCentroid(grid, k)[1], integ.U[k, 1]) for k in Oblique.ownedCells(grid)
             if 0 < Oblique.cellCentroid(grid, k)[2] - CENTRE[2] <= Oblique.cellSize(grid, k)[2] / 2 + 1.0e-12 &&
                0 < Oblique.cellCentroid(grid, k)[3] - CENTRE[3] <= Oblique.cellSize(grid, k)[3] / 2 + 1.0e-12])
pU = plot(first.(axis) .- CENTRE[1], last.(axis), label = "u beside the axis", lw = 2,
          xlabel = "x / D from the centre", xlims = (-4, 6))
plot(pCd, pU, layout = (1, 2), size = (1000, 420))
