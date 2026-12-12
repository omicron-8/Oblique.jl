# The differentially heated square cavity: natural convection between a hot and
# a cold wall, against de Vahl Davis's benchmark.
#
# A square of side L, its left wall at Th and its right at Tc, the top and the
# bottom adiabatic, gravity downward, Pr = 0.71: the standard test of a
# Boussinesq solver. de Vahl Davis (1983) gives the mean Nusselt number and the
# velocity maxima on the two centrelines at Ra = 1e3 to 1e6, extrapolated from
# finite differences and accurate to about 1% at 1e6 (Le Quere's spectral
# 8.825 against his 8.800):
#
#   Ra     Nu      u max on x = 0.5 (at y)    v max on y = 0.5 (at x)
#   1e3    1.118    3.649  (0.813)              3.697  (0.178)
#   1e4    2.243   16.178  (0.823)             19.617  (0.119)
#   1e5    4.519   34.73   (0.855)             68.59   (0.066)
#   1e6    8.800   64.63   (0.850)            219.36   (0.0379)
#
# THE UNITS are the thermal diffusivity's: L = alpha = Th - Tc = 1, so the
# viscosity is Pr and g beta = Ra Pr. The temperature is the flow's one scalar,
# carried with diffusivity alpha, and the Boussinesq model reads it.
#
# THE FORMULATION. The pressure column holds p_rgh = p - rho b (g.x), with
# b = -beta (T - Tref), so what is left of the buoyancy is -rho (g.x) grad b,
# a face flux formed with the pressure's own face gradient; the cell velocity
# takes its correction from its faces ('FaceReconstruction()'). A fluid at rest
# stratified along g then stays at rest to round-off on a box, where a buoyancy
# force on the cells instead left the same fluid started from
# zero pressure moving at 0.14% of its free-fall speed beside the walls.
#
# THE RUN. PISO with unlimited linear-upwind convection for the momentum and
# the temperature, from rest with the conduction profile, at a Courant number
# of one until the temperature changes by less than 1e-4 a unit time. The
# Nusselt number is the hot wall's heat flux through the scheme's own wall
# faces; at steady state the cold wall's and the cavity's mean agree with it to
# 4e-5. Each centreline maximum is sampled from the cell holding a point,
# carried there with its gradient.
#
# WHAT IT MEASURES, one thread:
#
#   mesh       Ra    cells  steps    time   Nu               u max (at y)     v max (at x)
#   box 64^2   1e3    4096    443     8 s   1.1181 (+0.01%)   3.656 (0.813)    3.702 (0.172)
#   box 128^2  1e3   16384   1289    94 s   1.1177 (-0.03%)   3.652 (0.812)    3.700 (0.180)
#   box 64^2   1e4    4096    609    10 s   2.2496 (+0.29%)  16.209 (0.828)   19.649 (0.125)
#   box 128^2  1e4   16384   1620   114 s   2.2460 (+0.13%)  16.188 (0.821)   19.643 (0.118)
#   box 64^2   1e5    4096   1397    23 s   4.5567 (+0.84%)  35.027 (0.859)   69.544 (0.0625)
#   box 128^2  1e5   16384   2954   206 s   4.5304 (+0.25%)  34.804 (0.852)   68.740 (0.0625)
#   tree 6/7   1e5    6292   2741    93 s   4.5242 (+0.11%)  34.950 (0.859)   70.783 (0.0625)
#   box 64^2   1e6    4096   3361    55 s   9.0550 (+2.90%)  66.445 (0.844)  230.334 (0.0310)
#   box 128^2  1e6   16384   6103   411 s   8.8838 (+0.95%)  65.280 (0.852)  222.656 (0.0390)
#   tree 6/8   1e6   16852  12160  1101 s   8.8271 (+0.31%)  64.936 (0.844)  220.119 (0.0355)
#
# - Every Rayleigh number is within 1% of de Vahl Davis on the 128^2 box, and the
#   mean Nusselt number converges at about second order (at 1e4 2.2639, 2.2496
#   and 2.2460 at 32^2, 64^2 and 128^2).
# - At 1e6, where the boundary layers are thin, the tree graded to the walls
#   (D/256 there, 1/64 in the core) is 0.31% above de Vahl Davis and 0.02% from
#   Le Quere's spectral 8.825, on as many cells as the 128^2 box at 0.95%; it
#   takes twice the steps, its step being its finest cells'.
# - The centreline maxima and where they lie agree with his to about 1% on the
#   finest meshes. The tree's v at 1e5 is 3% high: its maximum lies in the
#   tree's coarse band, at the base level, and is sampled there.
#
# The default run is Ra 1e4 and 1e5 on a 64^2 box, about a minute.

using Oblique
using Printf

# THE RESOLUTION STUDY IN THIS FILE IS OFF BY DEFAULT. Without its finest rows,
# the box at 128^2 and the tree 6/8, it is about three minutes on one thread,
# and with them thirty-five:
#
#     OBLIQUE_STUDIES=1 julia examples/heated_cavity_2D.jl     # 64^2 and the tree 6/7
#     OBLIQUE_STUDIES=all julia examples/heated_cavity_2D.jl   # the whole table
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

const PR = 0.71

# de Vahl Davis (1983): the mean Nusselt number, and the largest u on x = 0.5
# and v on y = 0.5 with where they are.
const DE_VAHL_DAVIS = Dict(
  1e3 => (Nu = 1.118, u = 3.649,  y = 0.813, v = 3.697,  x = 0.178),
  1e4 => (Nu = 2.243, u = 16.178, y = 0.823, v = 19.617, x = 0.119),
  1e5 => (Nu = 4.519, u = 34.73,  y = 0.855, v = 68.59,  x = 0.066),
  1e6 => (Nu = 8.800, u = 64.63,  y = 0.850, v = 219.36, x = 0.0379))

problem(Ra; faceGradient = Oblique.Uncorrected()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = PR,
                                             passiveScalars = 1, diffusivity = 1.0,
                                             buoyancy = Oblique.Boussinesq(beta = 1.0, Tref = 0.5,
                                                                       gravity = [0.0, -Ra * PR])),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                     faceGradient = faceGradient,
                                     velocityCorrection = Oblique.FaceReconstruction(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# A tree graded towards the walls, where the boundary layers are: level 6 in the
# core, 'top' within 0.04 of a wall and one coarser within 0.12.
wallDistance(x) = min(x[1], 1 - x[1], x[2], 1 - x[2])
gradedTree(top) = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 6, maxLevel = top,
                                 refine = (x, l) -> (wallDistance(x) < 0.04 && l < top) ||
                                                    (wallDistance(x) < 0.12 && l < top - 1))

# The run to steady state.
function heatedCavity(grid, Ra; faceGradient = Oblique.Uncorrected(), tol = 1e-4, tMax = 3.0)
  Oblique.setBC!(grid, :left, Oblique.NoSlipWall(temperature = 1.0))
  Oblique.setBC!(grid, :right, Oblique.NoSlipWall(temperature = 0.0))
  for side in (:top, :bottom)
    Oblique.setBC!(grid, side, Oblique.NoSlipWall())
  end
  scheme = Oblique.PISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true))
  integ  = Oblique.init(problem(Ra; faceGradient = faceGradient), scheme, grid;
                    ws = Oblique.Workspace(300 * grid.nCells),
                    control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-2))
  L = Oblique.layout(integ.physics)
  fill!(integ.U, 0.0)
  for c = 1 : grid.nCells
    integ.U[c, L.iT] = 1.0 - Oblique.cellCentroid(grid, c)[1]
  end
  Oblique.sync!(integ)
  own  = Oblique.ownedCells(grid)
  wall = @elapsed while integ.t < tMax
    T0, t0 = integ.U[own, L.iT], integ.t
    Oblique.solve!(integ, integ.t + 0.02)
    maximum(abs, integ.U[own, L.iT] .- T0) / (integ.t - t0) < tol && break
  end
  return integ, wall
end

# The mean Nusselt number: the hot wall's heat flux, alpha = 1.
function nusselt(integ)
  g, U, iT = integ.grid, integ.U, Oblique.layout(integ.physics).iT
  wall = g.boundaryGroup[:left]
  return sum(Oblique.faceArea(g, wall.bface[i]) * (U[wall.gcell[i], iT] - U[wall.bcell[i], iT]) /
             Oblique.faceDistance(g, wall.bface[i]) for i = 1 : wall.nf)
end

# The value of U's column 'col' at x: the owned cell holding x, its value carried
# there with its least-squares gradient.
function sampler(grid, U, col)
  own = Oblique.ownedCells(grid)
  G   = zeros(grid.nCells, 2)
  Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), grid, view(U, :, col), Oblique.SerialExec();
            cells = grid.mesh.needsGradient, neighbours = Oblique.realStateMask(grid))
  boxes = map(own) do c
    vs = [Oblique.cellVertex(grid, c, i) for i = 1 : Oblique.nCellVerts(grid, c)]
    (minimum(first, vs), maximum(first, vs), minimum(last, vs), maximum(last, vs))
  end
  return function (x)
    c  = own[findfirst(b -> b[1] <= x[1] <= b[2] && b[3] <= x[2] <= b[4], boxes)]
    xc = Oblique.valueLocation(grid, c)
    return U[c, col] + G[c, 1] * (x[1] - xc[1]) + G[c, 2] * (x[2] - xc[2])
  end
end

# The largest u on x = 0.5 and v on y = 0.5, and where they are.
function centrelineMaxima(integ)
  s  = range(0.0, 1.0; length = 2001)
  su = sampler(integ.grid, integ.U, 1)
  sv = sampler(integ.grid, integ.U, 2)
  u  = [su([0.5, y]) for y in s]
  v  = [sv([x, 0.5]) for x in s]
  return (u = maximum(u), y = s[argmax(u)], v = maximum(v), x = s[argmax(v)])
end

function row(label, Ra, integ, wall)
  ref = DE_VAHL_DAVIS[Ra]
  Nu  = nusselt(integ)
  m   = centrelineMaxima(integ)
  @printf("Ra %.0e  %-10s %6d cells %6d steps %6.0f s   Nu %.4f (%+.2f%%)   u %.3f (%.3f)   v %.3f (%.4f)\n",
          Ra, label, length(Oblique.ownedCells(integ.grid)), integ.step, wall, Nu,
          100 * (Nu / ref.Nu - 1), m.u, m.y, m.v, m.x)
  return Nu
end

##
# Ra 1e4 and 1e5 on a 64^2 box.
for Ra in (1e4, 1e5)
  finished = heatedCavity(Oblique.CartesianGrid([64, 64], [0.0, 0.0], [1.0, 1.0]), Ra)
  row("box 64^2", Ra, finished...)
  Ra == 1e5 && (global lastRun = finished[1])
end

# The last run, for ParaView.
let integ = lastRun, nc = lastRun.grid.nCells, L = Oblique.layout(lastRun.physics)
  Oblique.outputVTK(integ.grid, 0, "outHeatedCavity2D",
                [(var = view(integ.U, 1:nc, L.iT), name = "Temperature"),
                 (var = view(integ.U, 1:nc, L.iP), name = "p_rgh")],
                [(var = view(integ.U, 1:nc, L.iu), name = "Velocity")])
end

##
# THE TABLE: every Rayleigh number on boxes of two sizes, and 1e5 and 1e6 on trees
# graded towards the walls.
if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  println()
  for Ra in (1e3, 1e4, 1e5, 1e6), n in (FINEST ? (64, 128) : (64,))
    row("box $(n)^2", Ra, heatedCavity(Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0]), Ra)...)
  end
  for (Ra, top) in (FINEST ? ((1e5, 7), (1e6, 8)) : ((1e5, 7),))
    row("tree 6/$top", Ra, heatedCavity(gradedTree(top), Ra; faceGradient = Oblique.Corrected())...)
  end
  FINEST || println("(the box at 128^2 and the tree 6/8 are skipped; OBLIQUE_STUDIES=all runs them)")
end

##
using Plots

# The temperature and the vertical velocity along y = 0.5 at Ra 1e5.
s  = range(0.0, 1.0; length = 401)
sT = sampler(lastRun.grid, lastRun.U, Oblique.layout(lastRun.physics).iT)
sv = sampler(lastRun.grid, lastRun.U, 2)
pT = plot(s, [sT([x, 0.5]) for x in s], xlabel = "x", ylabel = "T at y = 0.5", legend = false)
pv = plot(s, [sv([x, 0.5]) for x in s], xlabel = "x", ylabel = "v at y = 0.5", legend = false)
plot(pT, pv, layout = (1, 2), size = (1000, 420))
