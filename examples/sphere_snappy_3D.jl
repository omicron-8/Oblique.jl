# Steady incompressible flow past a sphere at Re = 50 and 100, on a mesh
# snappyHexMesh made.
#
# This is the example for a 3D mesh made by another program, the flow of
# 'sphere_incompressible_3D.jl' on a mesh that fits the body. OpenFOAM's
# snappyHexMesh cut a cube 16 diameters wide, of cells one diameter wide, around
# a sphere of unit diameter at its centre, refined it towards the sphere as that
# example's octree is, each level reaching four of its cells from the surface,
# down to D/8 or D/16 at the wall with the first three diameters of the wake a
# level coarser, and moved the points nearest the surface onto it
# ('meshes/sphereD8', 'meshes/sphereD16'; 'meshes/make.sh' makes them again).
# What is left is hexahedra, and polyhedra where a coarse cell meets refined
# ones or the surface cut through, its patches named as the box's sides. A
# uniform stream of unit speed enters on the left; the sides are slip walls.
#
# The published values, computations by Johnson & Patel (1999) and Mittal
# (1999) and Taneda's (1956) measured wake:
#
#   Re    Cd             L/D, the wake from the rear    separation, from the front
#   50    1.57           0.40 to 0.44
#   100   1.08 to 1.13   0.86 to 0.92, Taneda 0.89      about 127 degrees
#
# WHAT IT MEASURES, at 40 convective times, steady to 2e-5 in the drag, four
# threads; with OpenFOAM's 'simpleFoam' on the same meshes, laminar, its
# convection linear upwind, and the cut cells of 'sphere_incompressible_3D.jl':
#
#   mesh           Re    cells  polyhedra  steps   time   Cd      L/D     separation
#   snapped D/8    50     8324       976     497    23 s  1.543   0.310   152.0 deg
#   snapped D/16   50    19560      2512     715    73 s  1.578   0.375   140.4 deg
#   snapped D/8    100    8324       976     567    26 s  1.104   0.509   147.0 deg
#   snapped D/16   100   19560      2512     918    94 s  1.129   0.831   126.2 deg
#   snapped D/32   100   92995                              1.100   0.868   126.5 deg
#
#   OpenFOAM       D/8: 1.498 (Re 50); 1.032, 0.572, 147.3 deg (Re 100)
#                  D/16: 1.580 (Re 50); 1.098, 0.832, 127.3 deg
#                  D/32: 1.094, 0.867, 127.3 deg
#   cut cells      D/8, D/16, D/32, Re 100: Cd 1.095, 1.080, 1.074; L/D 0.745,
#                  0.807, 0.838; separation 137.2, 130.1, 127.9 deg
#
# - At D/32, a mesh made by the same dictionary a level deeper and not kept,
#   the drag is inside the published spread, the wake and the separation on
#   it, and all three within 0.5%, 0.1% and one degree of OpenFOAM's on the
#   same mesh; that row was measured while linear upwind's limiter bounded a
#   wall cell's gradient by the cells' values alone, which moved the D/16 row
#   by 0.4% in the drag.
# - On the coarser meshes the drag is 7% (D/8) and 3% (D/16) above
#   OpenFOAM's. With first-order upwind convection the two agree to 1.7% at
#   D/8 (1.317 and 1.340): the difference is linear upwind's correction in the
#   cells against the wall, from a least-squares gradient here and a Gauss
#   gradient there, on a boundary layer a cell or two thick, and it converges
#   away. The wake and separation agree at D/16 to 0.2% and a degree, and at
#   Re 50 the drag to 0.1%.
# - The snapped wall's cells are skewed to their faces: the line from a
#   centroid to its wall face leans a mean 20 to 24 degrees off the normal,
#   and up to 38. The
#   distance across a wall face is therefore twice the centroid's normal
#   distance, the ghost holding the cell's mirror image; with the full
#   distance, as the mesh had it before this example, Oblique read OpenFOAM's own
#   solution with a viscous drag 6% and 10% below OpenFOAM's reading of it,
#   and with the normal one 0.4% and 1.3%.
# - At the same wall spacing the snapped mesh has half the cut mesh's cells,
#   a wall of 744 faces at D/16 against the cut cells' slivers, and a wake
#   nearer its converged length (0.831 against 0.807 at D/16); its drag stays
#   at the spread's upper end, where the cut cells' falls through its lower.
#
# The default run is Re 100 at D/8: about a minute on one thread.

using Oblique
using Printf

# THE STUDY IN THIS FILE IS OFF BY DEFAULT, being about four minutes at four
# threads. To reproduce the table's first four rows:
#
#     OBLIQUE_STUDIES=1 julia -t 4 sphere_snappy_3D.jl
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

const DIAM   = 1.0
const CENTRE = [8.0, 8.0, 8.0]

# The mesh, with the conditions of 'sphere_incompressible_3D.jl'.
function sphereMesh(perDiameter)
  grid = Oblique.readPolyMesh(joinpath(@__DIR__, "meshes", "sphereD$perDiameter"))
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

# The drag coefficient, the dynamic pressure 1/2 rho U^2 over the sphere's
# frontal area.
dragCoefficient(integ) = Oblique.surfaceLoads(integ, :sphere).force[1] / (0.5 * pi * DIAM^2 / 4)

# The length of the recirculation behind the body, in diameters from its rear:
# where u changes sign along the cells beside the axis, a line of cell edges,
# the cells at each place along it averaged.
function wakeLength(integ)
  grid = integ.grid
  at   = Dict{Float64,Vector{Float64}}()
  for k in Oblique.ownedCells(grid)
    x = Oblique.cellCentroid(grid, k)
    (x[1] > CENTRE[1] + DIAM / 2 &&
     hypot(x[2] - CENTRE[2], x[3] - CENTRE[3]) < 0.75 * cbrt(Oblique.cellVolume(grid, k))) || continue
    push!(get!(at, round(x[1], digits = 9), Float64[]), integ.U[k, 1])
  end
  row = sort([(x, sum(u) / length(u)) for (x, u) in at])
  for k = 1 : length(row) - 1
    if row[k][2] < 0 && row[k + 1][2] >= 0
      (xa, ua), (xb, ub) = row[k], row[k + 1]
      return (xa - (xb - xa) * ua / (ub - ua) - (CENTRE[1] + DIAM / 2)) / DIAM
    end
  end
  return 0.0
end

# Where the boundary layer separates, in degrees from the front stagnation
# point: the angle at which the velocity along the meridian changes sign, read
# from every cell on the sphere and averaged around the axis in bins of five
# degrees.
function separationAngle(integ)
  grid = integ.grid
  bins = zeros(36); count = zeros(36)
  for k in grid.boundaryGroup[:sphere].bcell
    r   = Oblique.cellCentroid(grid, k) .- CENTRE
    rho = hypot(r[2], r[3])
    th  = atan(rho, -r[1])                        # 0 at the front, pi at the rear
    ut  = integ.U[k, 1] * sin(th) + cos(th) * (integ.U[k, 2] * r[2] + integ.U[k, 3] * r[3]) / rho
    b   = clamp(floor(Int, rad2deg(th) / 5) + 1, 1, 36)
    bins[b] += ut; count[b] += 1
  end
  pts = [(5.0 * (b - 0.5), bins[b] / count[b]) for b = 1:36 if count[b] > 0]
  for k = length(pts) - 1 : -1 : 1
    if pts[k][2] > 0 && pts[k + 1][2] <= 0
      (ta, ua), (tb, ub) = pts[k], pts[k + 1]
      return ta - (tb - ta) * ua / (ub - ua)
    end
  end
  return NaN
end

# Steady flow, marched from a uniform stream at a Courant number of one until
# the drag stops changing.
function steady(; Re = 100.0, perDiameter = 8, tEnd = 40.0, verbose = true,
                  exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec())
  grid    = sphereMesh(perDiameter)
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
  verbose && @printf("Re %.0f: %d cells, D/%d at the wall\n", Re, cells, perDiameter)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  wall = time() - t0
  Cd    = dragCoefficient(integ)
  drift = abs(Cd - history[max(1, end - 10)][2])          # over the last ten convective times
  res = (Re = Re, cells = cells, steps = integ.step, wall = wall, Cd = Cd,
         wake = wakeLength(integ), separation = separationAngle(integ), drift = drift)
  verbose && @printf("Re %.0f, D/%d, %d cells: %d steps, %.0f s: Cd %.4f (drift %.0e), L/D %.3f, separation %.1f deg\n",
                     Re, perDiameter, cells, res.steps, wall, Cd, drift, res.wake, res.separation)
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
  for Re in (50.0, 100.0), n in (8, 16)
    r = steady(Re = Re, perDiameter = n, verbose = false)[2]
    @printf("D/%-4d %4.0f %7d %6d %6.0fs   Cd %.3f  L/D %.3f  separation %.1f deg  (drift %.0e)\n",
            n, Re, r.cells, r.steps, r.wall, r.Cd, r.wake, r.separation, r.drift)
  end
end

##
using Plots

# The drag through the run, and u along the cells beside the axis.
pCd = plot([h[1] for h in history], [h[2] for h in history], label = "Cd", lw = 2,
           xlabel = "U t / D", ylims = (0, 3))
grid = integ.grid
axis = sort([(Oblique.cellCentroid(grid, k)[1], integ.U[k, 1]) for k in Oblique.ownedCells(grid)
             if hypot(Oblique.cellCentroid(grid, k)[2] - CENTRE[2], Oblique.cellCentroid(grid, k)[3] - CENTRE[3]) <
                0.75 * cbrt(Oblique.cellVolume(grid, k))])
pU = scatter(first.(axis) .- CENTRE[1], last.(axis), label = "u beside the axis", ms = 2,
             xlabel = "x / D from the centre", xlims = (-4, 6))
plot(pCd, pU, layout = (1, 2), size = (1000, 420))
