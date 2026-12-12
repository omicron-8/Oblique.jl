# Burgers' equation in two dimensions, against its exact solution.
#
# This is the example for adding a physics. 'Burgers' (src/physics/burgersEq.jl)
# is the shortest one in the code: its variables, its flux, its time step and its
# restart signature, and nothing else. Everything this file runs it on -- three
# kinds of mesh, a mesh that follows the solution, the limiter, the time march --
# is the finite-volume code every physics shares, which is the point: a physics
# that needed one of those rewritten for it would have found code that was not
# generic. It is the file to copy when adding one.
#
# The equation is u_t + div(u^2/2 * b) = 0 with a fixed direction b = (1, 0.5):
# a scalar carried along b at its own speed u|b|, so its large values overtake
# its small ones. A bump of compact support steepens at its front until the
# characteristics cross, at t = 0.116, and from then on carries a shock, with an
# expansion behind it.
#
# IT HAS AN EXACT SOLUTION, SHOCK INCLUDED. Along each line parallel to b the
# equation is 1D Burgers, whose entropy solution is Lax and Oleinik's minimum
# ('exactSolution'): the solution the characteristics give before the shock, to
# 3e-15, and the right shock after it. At t = 0.4 it peaks at 0.847 at the shock
# and drops to zero across it.
#
# WHAT IT MEASURES. The L1 error against that solution, on the box:
#
#   box        L1, t = 0.1   order    L1, t = 0.4   order    mass drift
#   32x32       1.303e-03             4.180e-03               7e-16
#   64x64       3.040e-04    2.10     2.030e-03     1.04      7e-16
#   128x128     8.071e-05    1.91     9.044e-04     1.17      1e-15
#   256x256     1.870e-05    2.11     4.914e-04     0.88      7e-15
#
# Second order while the solution is smooth and first order once it carries a
# shock, which is what a captured shock allows: the shock is smeared over a
# cell or two, and an O(1) error over O(h) of the area is O(h) in L1. The total
# is conserved to round-off throughout.
#
# And the same run at t = 0.4 on every mesh kind (one thread):
#
#   mesh                        cells   steps   L1 error   max u    time
#   CartesianGrid 128x128       16384     198   9.044e-04  0.8254   1.3 s
#   UnstructGrid 128x128        16384     198   9.044e-04  0.8254   0.6 s
#   OctreeGrid, level 7         16384     198   9.044e-04  0.8254   0.9 s
#   OctreeGrid, levels 4 to 7    3871     198   9.220e-04  0.8265   1.2 s
#
# The uniform tree is the box in another face order and matches it to
# round-off, and so does the unstructured mesh of the box's cells, whose faces
# give it the box's step. The adaptive tree follows the shock (Lohner's
# criterion, regridding every third step), and its error is 2% above the
# uniform finest mesh's on 4.2 times fewer cells. On every mesh u
# stays in [0, 1], its initial range: Godunov's flux with a limited
# reconstruction does not overshoot, and the peak sits 2.5% under the exact
# 0.847 because the shock is smeared.
#
# The whole file takes about a minute on one thread, mostly the 256x256 rows.

using Oblique
using LinearAlgebra, Printf

# --- The equation and the bump it carries. ----------------------------------
# u_t + div(u^2/2 * b) = 0 with a fixed direction b, and a bump of compact
# support, zero beyond RADIUS of its centre, so nothing reaches the box's sides
# and the total is conserved to round-off.
const DIRECTION = [1.0, 0.5]
const SPEED     = hypot(DIRECTION...)           # |b|
const ALONG     = DIRECTION ./ SPEED
const ACROSS    = [-ALONG[2], ALONG[1]]
const CENTRE    = [0.35, 0.4]
const RADIUS    = 0.2
const T_SMOOTH  = 0.1                           # before the shock forms...
const T_SHOCK   = 0.4                           # ...and well after it

bump(x) = (r2 = sum(abs2, x .- CENTRE) / RADIUS^2; r2 < 1 ? (1 - r2)^2 : 0.0)

# The time the first characteristics cross: 1/(|b| max(-du0/ds)) along b.
const T_BREAK = 1 / (SPEED * maximum(q -> 4q * (1 - q^2), range(0, 1, length = 100001)) / RADIUS)

# The exact solution, shocks included. Along each line parallel to b the
# equation is 1D Burgers in s = x.b/|b| and tau = |b| t, and its entropy
# solution is Lax and Oleinik's: u = (s - y)/tau, y the minimiser of
#     G(y) = (s - y)^2/(2 tau) + U0(y),   U0(y) = integral of u0 up to y,
# which for this bump is a polynomial. Since 0 <= u <= 1, y lies in
# [s - tau, s]: a scan finds the global minimum, which picks the right side of
# a shock, and bisection on G'(y) = 0 places it to round-off.
function exactSolution(x, t)
  t == 0 && return bump(x)
  s, delta = dot(x .- CENTRE, ALONG), dot(x .- CENTRE, ACROSS)
  a2 = RADIUS^2 - delta^2
  a2 <= 0 && return 0.0
  a, tau = sqrt(a2), SPEED * t
  u0(y) = abs(y) < a ? ((a2 - y^2) / RADIUS^2)^2 : 0.0
  U0(y) = (z = clamp(y, -a, a); (a2^2 * (z + a) - 2a2 * (z^3 + a^3) / 3 + (z^5 + a^5) / 5) / RADIUS^4)
  G(y)  = (s - y)^2 / (2tau) + U0(y)
  dG(y) = (y - s) / tau + u0(y)
  n  = 400
  ys = range(s - tau, s, length = n)
  k  = argmin(G.(ys))
  lo, hi = ys[max(k - 1, 1)], ys[min(k + 1, n)]
  if dG(lo) < 0 < dG(hi)
    for _ = 1 : 100
      mid = (lo + hi) / 2
      dG(mid) < 0 ? (lo = mid) : (hi = mid)
    end
  else
    lo = hi = ys[k]
  end
  return (s - (lo + hi) / 2) / tau
end

# --- The run. Nothing below is Burgers' own beyond the 'Problem'. -----------
const PROBLEM = Oblique.Problem(
    Oblique.Burgers(direction = DIRECTION),
    Oblique.FiniteVolume(flux           = Oblique.GodunovFlux(),             # the exact Riemann flux
                     reconstruction = Oblique.BarthJespersen(),          # one limiter for every mesh
                     gradient       = Oblique.LeastSquares(Oblique.WideNeighbours())))

# A refinement criterion on the solution: Lohner's, which sees the shock and the
# bump's edges, between levels 4 and 7.
const ADAPTATION = Oblique.Adaptation(
    criterion = Oblique.LohnerCriterion(state -> view(state.V, :, 1); epsilon = 0.02),
    minLevel = 4, maxLevel = 7, refineAbove = 0.1, coarsenBelow = 0.03,
    bufferLayers = 2, interval = 3)

function unstructuredBox(n)
  vc = zeros(n + 1, n + 1, 2)
  for j = 1 : n + 1, i = 1 : n + 1
    vc[i, j, 1] = (i - 1) / n
    vc[i, j, 2] = (j - 1) / n
  end
  return Oblique.UnstructGrid(vc)
end

function main(grid; tEnd = T_SHOCK, adapt = false,
              exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec())
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.Zerograd())
  end
  callbacks = adapt ? (Oblique.Regrid(ADAPTATION),) : ()
  integ = Oblique.init(PROBLEM, Oblique.MUSCLHancock(), grid;
                   ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.37, endPolicy = Oblique.LandOnEnd()),
                   exec = exec, callbacks = callbacks)
  setBump!(integ) = (for c = 1 : grid.nCells; integ.U[c, 1] = bump(Oblique.cellCentroid(grid, c)); end)
  setBump!(integ)
  if adapt
    # The initial mesh is adapted to the bump, not remapped onto it: a regrid
    # moves a cell by one level at most, so each pass sets the bump again.
    for _ = 1 : 3
      Oblique.sync!(integ)
      Oblique.regrid!(integ, ADAPTATION)
      setBump!(integ)
    end
  end
  Oblique.sync!(integ)
  m0 = total(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  wall = time() - t0
  return integ, (cells = count(c -> Oblique.isOwned(grid, c), 1 : grid.nCells), steps = integ.step,
                 error = l1Error(integ), drift = (total(integ) - m0) / m0, wall = wall,
                 range = extrema(integ.U[c, 1] for c = 1 : grid.nCells if Oblique.isOwned(grid, c)))
end

total(integ) = sum(integ.U[c, 1] * Oblique.cellVolume(integ.grid, c)
                   for c = 1 : integ.grid.nCells if Oblique.isOwned(integ.grid, c))

# The error in the L1 norm against the exact solution at each cell's centroid.
l1Error(integ) = sum(abs(integ.U[c, 1] - exactSolution(Oblique.cellCentroid(integ.grid, c), integ.t)) *
                     Oblique.cellVolume(integ.grid, c)
                     for c = 1 : integ.grid.nCells if Oblique.isOwned(integ.grid, c))

box(n) = Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0])

##
# THE STUDY: the box at four spacings, before the shock and after it.
@printf("shock forms at t = %.4f\n", T_BREAK)
@printf("\n%-9s %14s %6s   %14s %6s %12s\n", "box", "L1, t = 0.1", "order", "L1, t = 0.4", "order",
        "mass drift")
let previous = nothing
  for n in (32, 64, 128, 256)
    _, smooth = main(box(n); tEnd = T_SMOOTH)
    _, shock  = main(box(n); tEnd = T_SHOCK)
    order(e, k) = previous === nothing ? "" : @sprintf("%.2f", log2(previous[k] / e))
    @printf("%4dx%-4d %14.3e %6s   %14.3e %6s %12.1e\n", n, n, smooth.error, order(smooth.error, 1),
            shock.error, order(shock.error, 2), max(abs(smooth.drift), abs(shock.drift)))
    previous = (smooth.error, shock.error)
  end
end

##
# THE SAME RUN ON EVERY MESH, at t = 0.4.
@printf("\n%-26s %7s %6s %12s %12s %24s %8s\n", "mesh", "cells", "steps", "L1 error", "mass drift",
        "range of u", "time")
runs = (("CartesianGrid 128x128",       box(128),                 false),
        ("UnstructGrid 128x128",        unstructuredBox(128),     false),
        ("OctreeGrid, level 7",         Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 7), false),
        ("OctreeGrid, levels 4 to 7",   Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 7),
                                                                   true))
results = Dict{String,Any}()
for (name, grid, adapt) in runs
  integ, r = main(grid; adapt = adapt)
  results[name] = integ
  @printf("%-26s %7d %6d %12.3e %12.1e %11.2e %11.6f %7.1fs\n", name, r.cells, r.steps, r.error,
          r.drift, r.range[1], r.range[2], r.wall)
end

##
using Plots

# The solution along the line through the bump's centre, parallel to b, against
# the exact one: the shock at the front, the expansion behind it.
integ = results["CartesianGrid 128x128"]
g     = integ.grid
h     = 1 / 128
line  = [c for c = 1 : g.nCells if Oblique.isOwned(g, c) &&
         abs(dot(Oblique.cellCentroid(g, c) .- CENTRE, ACROSS)) < h / 2]
s     = [dot(Oblique.cellCentroid(g, c) .- CENTRE, ALONG) for c in line]
order = sortperm(s)
sx    = range(-0.3, 0.7, length = 801)
plot(sx, [exactSolution(CENTRE .+ x .* ALONG, integ.t) for x in sx], label = "exact", lw = 2,
     color = :black, xlabel = "distance along b from the bump's centre", ylabel = "u")
scatter!(s[order], integ.U[line[order], 1], label = "CartesianGrid 128x128", ms = 3)
plot!(sx, [bump(CENTRE .+ x .* ALONG) for x in sx], label = "t = 0", ls = :dash, color = :gray)
