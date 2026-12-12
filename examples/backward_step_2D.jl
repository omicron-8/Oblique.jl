# Flow over a backward-facing step: Gartling's test at Re = 800 and Armaly's
# measured reattachment from Re = 100 to 350, on a mesh of two blocks.
#
# This is the example for a mesh of blocks under incompressible flow: two
# blocks stated to 'BlockMesh', graded to the walls, to the line from the
# step's corner and along the channel to the step, and PISO marched to a steady
# state. A channel of unit height and thirty long has a step of half its height
# on its floor at the inflow plane: the stream enters over the upper half with
# Poiseuille's profile, mean speed one, and leaves at the far end at a fixed
# pressure. The Reynolds number is the mean speed times the channel's height
# over the kinematic viscosity, Armaly's and Gartling's both.
#
# Gartling (1990), Int. J. Numer. Methods Fluids 11, 953-967, computed it at
# Re = 800 as a test of outflow conditions, and Gresho et al. (1993) showed
# the flow steady there. The flow separates at the step's corner and reattaches
# on the floor at X1, and a second bubble lies on the roof from X2 to X3; in
# step heights:
#
#   Gartling (1990)          X1 12.20   X2 9.70   X3 20.96
#   Barkley et al. (2002)    X1 11.9    X2 9.5    X3 20.6
#
# Armaly, Durst, Pereira & Schonung (1983), J. Fluid Mech. 127, 473-496,
# measured the reattachment behind a step of expansion ratio 1.94, 2 here,
# laminar and two-dimensional below Re = 400; read from their figure:
#
#   Re      101.6   173.9   300.3   350.0
#   X1/S     3.05    4.36    6.73    7.97
#
# WHAT IT MEASURES, one thread, at Re = 800 on n cells across the step:
#
#   n      cells   steps    time      X1      X2      X3
#   8       1536    1630     8 s    9.69    7.42   18.08
#   16      6144    2868    79 s   11.58    9.14   20.68
#   32     24576    5526   742 s   12.04    9.56   20.94
#   extrapolated from 16 and 32    12.19    9.71   21.02
#
# and at Armaly's Reynolds numbers, X1 on 16 and 32 cells:
#
#   Re        101.6   173.9   300.3   350.0
#   16         3.26    4.80    7.05    7.80
#   32         3.26    4.82    7.12    7.89
#   Armaly     3.05    4.36    6.73    7.97
#
# - SECOND ORDER: halving the cells cuts each length's error about fourfold
#   (1.89 and then 0.46 in X1), and Richardson's extrapolation from 16 and 32
#   cells gives Gartling's three lengths to 0.3%. At 32 cells they are 1.3%,
#   1.4% and 0.1% short of his.
# - AGAINST ARMALY the lengths are converged to 1.1% at 16 cells and lie 6% to
#   11% above his up to Re 300 and 1% below at 350. The stream enters here at
#   the step with Poiseuille's profile, as Gartling's does; Armaly's came down
#   a channel, whose development there shortens the bubble by a few percent,
#   and his expansion ratio is 1.94, not 2. His values are read from a figure.
# - THE MESH is two blocks of rectangles, so its faces are orthogonal; its
#   cells beside the walls at the outflow are 22 times as long as tall.
# - THE CELL VELOCITY'S CORRECTION is PISO's default, the pressure's cell
#   gradient weighted by inverse distance. Unweighted, the flow grew without
#   bound in those long cells as it reached them, at Re 101.6 on 16 cells and at
#   101.6, 173.9 and 300.3 on 32, and at Re 101.6 on 32 at Courant numbers of 3
#   and 6 too. Corrected from the faces ('FaceReconstruction') the lengths
#   are these to 0.5% at Re 800 (X1 11.56 and 12.05 on 16 and 32 cells) and
#   Armaly's to the digits printed. The gradient takes the outlet's faces, where
#   the condition states the pressure: without them the outflow's last column,
#   its cells 12 to 22 times as long as tall about the centreline, fitted the
#   pressure one-sided along its long side, and at Re 101.6 on 32 cells it kept
#   oscillating with the flow reversed there, the bubble holding its length.
# - THE STEADY STATE does not depend on the step: at Re 800 on 16 cells,
#   Courant numbers of 3, 6 and 12 gave the lengths to their printed digits, so
#   the runs take 12. At Re 800 the flow changes by less than 1e-5 a unit time
#   after about fifteen passes through the channel.
#
# The default run is Gartling's case on 16 cells: a minute and a half on one
# thread.

using Oblique
using Printf

# THE STUDY IN THIS FILE IS OFF BY DEFAULT. Without its rows on 32 cells it is
# about three minutes on one thread, and with them half an hour, fifteen minutes
# of it Re 800:
#
#     OBLIQUE_STUDIES=1 julia backward_step_2D.jl     # 8 and 16 cells across the step
#     OBLIQUE_STUDIES=all julia backward_step_2D.jl   # the whole table
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

const LENGTH = 30.0         # the channel, in its heights
const STEP   = 0.5          # the step, half the channel's height

# The channel from x = 0 to LENGTH and y = -STEP to STEP, the step's face on
# x = 0 below y = 0, in two blocks, below the line from the step's corner and
# above it, 'n' cells across each. In y each block is graded to both its
# sides, a wall and the corner's line, its middle cells 'gradeY' times as tall
# as those at its sides; in x both are graded to the step, the cells at the
# outflow 'gradeX' times as long as those beside it.
function stepBlocks(n; gradeX = 8.0, gradeY = 3.0)
  v  = [0.0 -STEP; LENGTH -STEP; LENGTH 0.0; 0.0 0.0; LENGTH STEP; 0.0 STEP]
  gy = [(0.5, 0.5, gradeY), (0.5, 0.5, 1 / gradeY)]
  mesh = Oblique.BlockMesh(v, [Oblique.MeshBlock((1, 2, 3, 4), (12n, n); grading = (gradeX, gy)),
                           Oblique.MeshBlock((4, 3, 5, 6), (12n, n); grading = (gradeX, gy))];
                       patches = [:inlet  => [(4, 6)], :step => [(1, 4)],
                                  :outlet => [(2, 3), (3, 5)],
                                  :bottom => [(1, 2)], :top => [(5, 6)]])
  return attachConditions!(Oblique.UnstructGrid(mesh))
end

# Poiseuille's profile over the inlet, mean speed one; the outflow at a fixed
# pressure; every other side a no-slip wall.
function attachConditions!(grid)
  Oblique.setBC!(grid, :inlet, Oblique.VelocityInlet(velocity = x -> (24 * x[2] * (STEP - x[2]), 0.0)))
  Oblique.setBC!(grid, :outlet, Oblique.PressureOutlet(pressure = 0.0))
  for wall in (:step, :bottom, :top)
    Oblique.setBC!(grid, wall, Oblique.NoSlipWall())
  end
  return grid
end

problem(Re) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / Re),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# Where u changes sign along a wall, in step heights from the step: the cells
# against it in their order along it, the crossing between two centroids
# interpolated, and whether u turns forward (+1) or back (-1) there.
function crossings(integ, wall)
  grid = integ.grid
  g    = grid.boundaryGroup[wall]
  row  = sort([(Oblique.cellCentroid(grid, g.bcell[i])[1], integ.U[g.bcell[i], 1]) for i = 1 : g.nf])
  found = Tuple{Float64,Int}[]
  for k = 1 : length(row) - 1
    (xa, ua), (xb, ub) = row[k], row[k + 1]
    (ua < 0) == (ub < 0) && continue
    push!(found, ((xa - (xb - xa) * ua / (ub - ua)) / STEP, ub >= 0 ? 1 : -1))
  end
  return found
end

# X1, the last point where the floor's flow turns forward, and X2 and X3, the
# first point where the roof's turns back and the next where it turns forward;
# NaN where there is none.
function bubbles(integ)
  floor = [x for (x, s) in crossings(integ, :bottom) if s > 0]
  roof  = crossings(integ, :top)
  i2 = findfirst(c -> c[2] < 0, roof)
  i3 = i2 === nothing ? nothing : findnext(c -> c[2] > 0, roof, i2)
  return (X1 = isempty(floor) ? NaN : floor[end],
          X2 = i2 === nothing ? NaN : roof[i2][1],
          X3 = i3 === nothing ? NaN : roof[i3][1])
end

# A steady flow, marched from rest until the velocity changes by less than
# 'steady' a unit time.
function stepFlow(; Re = 800.0, n = 16, cfl = 12.0, steady = 1.0e-5, maxSteps = 100_000,
                  verbose = true)
  grid  = stepBlocks(n)
  integ = Oblique.init(problem(Re), Oblique.PISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4,
                                                                         symmetric = true)),
                   grid; ws = Oblique.Workspace(200 * grid.nCells), control = Oblique.StepControl(cfl = cfl))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  own  = Oblique.ownedCells(grid)
  prev = zeros(length(own), 2)
  rate = Inf
  wall = @elapsed while integ.step < maxSteps
    prev .= integ.U[own, 1:2]
    Oblique.step!(integ)
    rate = maximum(abs, integ.U[own, 1:2] .- prev) / integ.dt
    verbose && integ.step % 500 == 0 &&
      @printf("Re %.0f  step %6d  t %7.2f  rate %.1e  X1 %.2f\n", Re, integ.step, integ.t, rate,
              bubbles(integ).X1)
    rate < steady && break
  end
  rate < steady || @warn "not steady after $maxSteps steps: the velocity changes by $rate a unit time"
  Oblique.sync!(integ)
  b   = bubbles(integ)
  res = (Re = Re, n = n, cells = length(own), steps = integ.step, wall = wall, X1 = b.X1,
         X2 = b.X2, X3 = b.X3)
  verbose && @printf("Re %.0f, %d cells across the step, %d cells: %d steps, %.0f s: X1 %.2f, X2 %.2f, X3 %.2f\n",
                     Re, n, res.cells, res.steps, wall, b.X1, b.X2, b.X3)
  return integ, res
end

##
# Gartling's test, sixteen cells across the step.
integ, res = stepFlow();

##
# THE TABLES: Re 800 at three spacings, and Armaly's Reynolds numbers.
if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  @printf("\n%5s %4s %7s %6s %7s   %s\n", "Re", "n", "cells", "steps", "time", "X1, X2, X3 / S")
  spacings = FINEST ? (8, 16, 32) : (8, 16)
  rows = [stepFlow(Re = 800.0, n = n, verbose = false)[2] for n in spacings]
  for r in rows
    @printf("%5.0f %4d %7d %6d %6.0fs   %.2f  %.2f  %.2f\n", r.Re, r.n, r.cells, r.steps, r.wall,
            r.X1, r.X2, r.X3)
  end
  if FINEST   # Richardson's extrapolation from the two finest, at second order
    a, b = rows[2], rows[3]
    @printf("%5s %4s %29s   %.2f  %.2f  %.2f\n", "", "", "extrapolated", b.X1 + (b.X1 - a.X1) / 3,
            b.X2 + (b.X2 - a.X2) / 3, b.X3 + (b.X3 - a.X3) / 3)
  end
  for Re in (101.6, 173.9, 300.3, 350.0), n in spacings[2:end]
    r = stepFlow(Re = Re, n = n, verbose = false)[2]
    @printf("%5.1f %4d %7d %6d %6.0fs   %.2f\n", r.Re, r.n, r.cells, r.steps, r.wall, r.X1)
  end
  FINEST || println("(32 cells across the step are skipped; OBLIQUE_STUDIES=all runs them)")
end

##
using Plots

# The streamwise velocity, the bubbles where it is negative.
grid = integ.grid
own  = Oblique.ownedCells(grid)
x    = [Oblique.cellCentroid(grid, c)[1] for c in own]
y    = [Oblique.cellCentroid(grid, c)[2] for c in own]
scatter(x, y, zcolor = integ.U[own, 1], markersize = 1.5, markerstrokewidth = 0, xlims = (0, 15),
        aspect_ratio = 2, xlabel = "x", ylabel = "y", colorbar_title = "u", label = "")
