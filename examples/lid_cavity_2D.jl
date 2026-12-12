# The lid-driven cavity: incompressible flow in a unit square whose lid slides
# at unit speed, against the published centreline profiles.
#
# The flow is steady at these Reynolds numbers, a primary vortex filling the
# box and secondary ones in its lower corners, and it is the standard first
# test of an incompressible solver: Ghia, Ghia & Shin (1982) tabulate u along
# the vertical centreline and v along the horizontal one at Re 100 to 10000 on
# a 129 x 129 grid, and Botella & Peyret (1998) give a spectral solution at
# Re 1000, accurate to every digit printed. Ghia's tables are themselves
# accurate to a few thousandths, so they are the comparison at Re 100 and 400
# and Botella & Peyret's the convergence test at 1000.
#
# THE RUN. PISO with linear-upwind convection, from rest, stepped at a Courant
# number of 3 until the velocity changes by less than 1e-5 of the lid speed per
# unit time. Choi's correction makes the steady answer nearly independent of
# the step, which is what lets the steps be large. The momentum predictor is
# four symmetric Gauss-Seidel sweeps: the corrections overwrite it, and it is
# 1.2 to 1.5 times cheaper a step than the default, BiCGStab with the
# multigrid, for the same answer. The pressure takes PISO's default, conjugate
# gradients with the multigrid. Each
# profile point is the value of the cell holding it, carried there with the
# cell's gradient.
#
# WHAT IT MEASURES. The largest deviation from the published profiles over
# their interior points (ROWS), against Ghia and, at Re 1000, against Botella &
# Peyret (one thread):
#
#   run                  cells  steps   time   Ghia u    v       Botella u   v
#   Re 100,  box 64^2     4096    712   19 s   0.0047   0.0087
#   Re 400,  box 64^2     4096   1612   22 s   0.0070   0.0057
#   Re 1000, box 64^2     4096   2239   32 s   0.0218   0.0209     0.0265   0.0361
#   Re 1000, tree 5/6     2644   3274   42 s   0.0409   0.0242     0.0441   0.0391
#
# At Re 100 and 400 the 64^2 box is within Ghia's own accuracy. The resolution
# study at Re 1000, against Botella & Peyret:
#
#   run                  cells  steps   time   Botella u (order)   v (order)
#   box 32^2              1024   1388    5 s   0.1154              0.1192
#   box 64^2              4096   2239   32 s   0.0265  (2.12)      0.0361  (1.72)
#   box 128^2            16384   5648  314 s   0.0065  (2.03)      0.0076  (2.25)
#   tree 4/5               592   1481    4 s   0.1639              0.1479
#   tree 5/6              2644   3274   35 s   0.0441  (1.89)      0.0391  (1.92)
#   tree 6/7             10576   5980  246 s   0.0086  (2.36)      0.0083  (2.24)
#
# Second order on both meshes. The 128^2 box is as close to Botella & Peyret as
# Ghia's table is in u (0.0063) and closer in v (Ghia's is 0.0185 off, near the
# right wall). The tree,
# a level finer within 0.15 of the walls, reaches the box's accuracy on about
# two thirds of its cells, the core being a level coarser. A limiter costs
# accuracy here, the flow being smooth: Barth and Jespersen's, whose range
# beside a wall holds the wall's value at its face, makes the 64^2 box 8% worse
# in u at Re 1000 and as near in v (38% and 48% worse while its range held the
# cells' values alone), so the runs are unlimited. Van Leer's limiter
# with its ratio from the upwind cell's gradient,
# LinearUpwind(VanLeer(ratio = UpwindGradient())), the ratio's gradient the face
# neighbours' by default, whose central difference the ratio wants, is as near
# Botella & Peyret as the unlimited runs at 128^2, and nearer
# in v at 64^2, where it takes 1.2 times their steps to settle:
#
#   run                  cells  steps   time   Botella u (order)   v (order)
#   BJ, box 64^2          4096   2374   35 s   0.0286              0.0353
#   BJ, box 128^2        16384   5704  320 s   0.0068  (2.07)      0.0079  (2.16)
#   van Leer, box 64^2    4096   2637   46 s   0.0284              0.0290
#   van Leer, box 128^2  16384   5743  322 s   0.0069  (2.04)      0.0076  (1.93)
#
# At 128^2 and Re 100 and 400 all three are within 0.0003 of one another
# against Ghia (u 0.0048 and 0.0013 to 0.0015, v 0.0091 and 0.0043 to 0.0046).
# The study runs the 64^2 rows.
#
# STEP SIZE. The steady answer moves with the step only through the
# pressure-velocity coupling's coefficient, which Choi's correction makes
# nearly independent of it: between Courant numbers 0.5 and 4, at Re 100, the
# mean velocity differs by 1.6e-5 of the lid speed on 32^2 and 4.2e-6 on 64^2,
# second order with the mesh, and by 5.1e-4 and 6.6e-5 at most beyond 0.1 of
# the lid's corners. In the cells beside a corner it differs by up to 7.0e-4 and
# 5.7e-4 and does not converge: the lid's velocity jumps there, and the
# pressure is singular.
#
#     OBLIQUE_STUDIES=1 julia examples/lid_cavity_2D.jl     # but 128^2 and the tree 6/7
#     OBLIQUE_STUDIES=all julia examples/lid_cavity_2D.jl   # the whole study
#
# run the resolution study as well, in about four minutes without its finest
# rows and fifteen with them.

using Oblique
using Printf

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

# --- The published profiles. -----------------------------------------------
# Ghia, Ghia & Shin (1982), Tables I and II: u along x = 0.5 at GHIA_Y and v
# along y = 0.5 at GHIA_X, for the lid at y = 1 moving at u = 1.
const GHIA_Y = [1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000,
                0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000]
const GHIA_U = Dict(
  100  => [1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
           -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000],
  400  => [1.00000, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477,
           -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186, 0.00000],
  1000 => [1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080,
           -0.10648, -0.27805, -0.38289, -0.29730, -0.22220, -0.20196, -0.18109, 0.00000])
const GHIA_X = [1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000,
                0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000]
const GHIA_V = Dict(
  100  => [0.00000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533,
           0.05454, 0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233, 0.00000],
  400  => [0.00000, -0.12146, -0.15663, -0.19254, -0.22847, -0.23827, -0.44993, -0.38598,
           0.05188, 0.30174, 0.30203, 0.28124, 0.22965, 0.20920, 0.19713, 0.18360, 0.00000],
  1000 => [0.00000, -0.21388, -0.27669, -0.33714, -0.39188, -0.51550, -0.42665, -0.31966,
           0.02526, 0.32235, 0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485, 0.00000])

# Botella & Peyret (1998), Tables 9 and 10, Re 1000, at Ghia's points.
const BOTELLA_U = [1.0000000, 0.6644227, 0.5808359, 0.5169277, 0.4723329, 0.3372212,
                   0.1886747, 0.0570178, -0.0620561, -0.1081999, -0.2803696, -0.3885691,
                   -0.3004561, -0.2228955, -0.2023300, -0.1812881, 0.0000000]
const BOTELLA_V = [0.0000000, -0.2279225, -0.2936869, -0.3553213, -0.4103754, -0.5264392,
                   -0.4264545, -0.3202137, 0.0257995, 0.3253592, 0.3339924, 0.3769189,
                   0.3330442, 0.3099097, 0.2962703, 0.2807056, 0.0000000]

# The points compared: every one but the walls, where the profiles are the
# conditions. Ghia's v at x = 0.9063 for Re 400 is left out too: it breaks the
# monotone run of its neighbours and is taken to be a misprint.
const ROWS = 2:16
rowsV(Re) = Re == 400 ? [i for i in ROWS if i != 6] : collect(ROWS)

# --- The run. -----------------------------------------------------------------
function cavity(grid; Re, convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                faceGradient = Oblique.Uncorrected(), cfl = 3.0, steady = 1.0e-5,
                momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true),
                maxSteps = 50_000)
  Oblique.setBC!(grid, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
  for s in (:left, :right, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall())
  end
  physics = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / Re)
  space   = Oblique.PressureVelocityFV(convection = convection, faceGradient = faceGradient,
                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.PISO(momentumSolver = momentumSolver),
                   grid; ws = Oblique.Workspace(200 * grid.nCells),
                   control = Oblique.StepControl(cfl = cfl))
  fill!(integ.U, 0.0)               # at rest: the lid's ghost sets the first step
  Oblique.sync!(integ)

  own  = Oblique.ownedCells(grid)
  prev = zeros(length(own), 2)
  rate = Inf
  wall = @elapsed while integ.step < maxSteps
    prev .= integ.U[own, 1:2]
    Oblique.step!(integ)
    rate = maximum(abs, integ.U[own, 1:2] .- prev) / integ.dt
    rate < steady && break
  end
  rate < steady || @warn "not steady after $maxSteps steps: the velocity changes by $rate a unit time"
  Oblique.sync!(integ)
  return integ, wall
end

# The value of U's columns 'cols' at point x: the owned cell holding x, its
# value carried to x with its least-squares gradient. Works on any mesh whose
# cells are boxes.
function sampler(grid, U, cols)
  own = Oblique.ownedCells(grid)
  G   = zeros(grid.nCells, length(cols), 2)
  Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), grid, U[:, cols], Oblique.SerialExec();
            cells = grid.mesh.needsGradient, neighbours = Oblique.realStateMask(grid))
  boxes = map(own) do c
    vs = [Oblique.cellVertex(grid, c, i) for i = 1:Oblique.nCellVerts(grid, c)]
    (minimum(first, vs), maximum(first, vs), minimum(last, vs), maximum(last, vs))
  end
  return function (x, k)
    i  = findfirst(b -> b[1] <= x[1] <= b[2] && b[3] <= x[2] <= b[4], boxes)
    c  = own[i]
    xc = Oblique.valueLocation(grid, c)
    return U[c, cols[k]] + G[c, k, 1] * (x[1] - xc[1]) + G[c, k, 2] * (x[2] - xc[2])
  end
end

# The two centreline profiles of a finished run, at the published points.
function profiles(integ)
  s = sampler(integ.grid, integ.U, [1, 2])
  return [s([0.5, y], 1) for y in GHIA_Y], [s([x, 0.5], 2) for x in GHIA_X]
end

deviation(u, ref, rows) = maximum(abs(u[i] - ref[i]) for i in rows)

# A refined tree: level 'level' in the core and one finer within 0.15 of a wall,
# where the boundary layers and the corner eddies are.
refinedTree(level) = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level, maxLevel = level + 1,
                                    refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.15)

function row(label, Re, integ, wall)
  u, v = profiles(integ)
  @printf("%-22s %6d  %5d  %6.2f s  Ghia u %.4f  v %.4f", label, length(Oblique.ownedCells(integ.grid)),
          integ.step, wall, deviation(u, GHIA_U[Re], ROWS), deviation(v, GHIA_V[Re], rowsV(Re)))
  Re == 1000 && @printf("   Botella u %.4f  v %.4f", deviation(u, BOTELLA_U, ROWS),
                        deviation(v, BOTELLA_V, ROWS))
  println()
  return u, v
end

## The cavity at three Reynolds numbers on a 64^2 box, and at 1000 on a tree.
@printf("%-22s %6s  %5s  %8s  %s\n", "Re 100, 400, 1000", "cells", "steps", "time",
        "largest deviation from the published profiles")
results = Dict{Int,Any}()
for Re in (100, 400, 1000)
  finished = cavity(Oblique.CartesianGrid([64, 64], [0.0, 0.0], [1.0, 1.0]); Re = Re)
  results[Re] = row("Re $Re, box 64^2", Re, finished...)
  Re == 1000 && (global lastRun = finished[1])
end
row("Re 1000, tree 5/6", 1000, cavity(refinedTree(5); Re = 1000, faceGradient = Oblique.Corrected())...)

# The last box run, for ParaView.
let integ = lastRun, nc = lastRun.grid.nCells, L = Oblique.layout(lastRun.physics)
  Oblique.outputVTK(integ.grid, 0, "outLidCavity2D",
                [(var = view(integ.U, 1:nc, L.iP), name = "Pressure[Pa]")],
                [(var = view(integ.U, 1:nc, L.iu), name = "Velocity[m/s]")])
end

## The resolution study at Re 1000, against Botella & Peyret.
if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  println()
  for n in (FINEST ? (32, 64, 128) : (32, 64))
    row("Re 1000, box $(n)^2", 1000,
        cavity(Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]); Re = 1000)...)
  end
  for level in (FINEST ? (4, 5, 6) : (4, 5))
    row("Re 1000, tree $level/$(level + 1)", 1000,
        cavity(refinedTree(level); Re = 1000, faceGradient = Oblique.Corrected())...)
  end
  FINEST || println("(the box at 128^2 and the tree 6/7 are skipped; OBLIQUE_STUDIES=all runs them)")

  # The limiters: Barth and Jespersen's gradient, and van Leer's limiter with
  # its ratio from the upwind cell's gradient, the face neighbours' by default.
  println()
  row("BJ, box 64^2", 1000,
      cavity(Oblique.CartesianGrid([64, 64], [0.0, 0.0], [1.0, 1.0]); Re = 1000,
             convection = Oblique.LinearUpwind(Oblique.BarthJespersen()))...)
  row("van Leer, box 64^2", 1000,
      cavity(Oblique.CartesianGrid([64, 64], [0.0, 0.0], [1.0, 1.0]); Re = 1000,
             convection = Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient())))...)
end

##
using Plots

u, v = profiles(lastRun)
pU = plot(BOTELLA_U, GHIA_Y, label = "Botella & Peyret", lw = 2, color = :black,
          xlabel = "u at x = 0.5", ylabel = "y", legend = :bottomright)
scatter!(pU, GHIA_U[1000], GHIA_Y, label = "Ghia et al.", ms = 4)
scatter!(pU, u, GHIA_Y, label = "Oblique, 64^2", ms = 3)
pV = plot(GHIA_X, BOTELLA_V, label = "Botella & Peyret", lw = 2, color = :black,
          xlabel = "x", ylabel = "v at y = 0.5", legend = :bottomleft)
scatter!(pV, GHIA_X, GHIA_V[1000], label = "Ghia et al.", ms = 4)
scatter!(pV, GHIA_X, v, label = "Oblique, 64^2", ms = 3)
plot(pU, pV, layout = (1, 2), size = (1000, 420))
