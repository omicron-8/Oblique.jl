# Woodward and Colella's Mach 3 wind tunnel with a step, on OpenFOAM's mesh.
#
# This is the example for a mesh made by another program. The mesh is the
# 'rhoCentralFoam' tutorial 'forwardStep' of OpenFOAM 10, three 'blockMesh'
# blocks of square cells, h = 1/80, read from its 'polyMesh' directory
# ('meshes/forwardStep'; 'meshes/make.sh' makes it again). The tunnel is
# [0, 3] x [0, 1] with a step 0.2 high from x = 0.6 on; a Mach 3 stream of
# density 1.4 and pressure 1, the sound speed 1, enters on the left and fills
# the tunnel at t = 0, and the flow is followed to t = 4 (Woodward and Colella,
# J. Comput. Phys. 54, 1984). OpenFOAM's 'symmetryPlane' and 'slip' patches
# are slip walls here, and its outlet, which the stream leaves supersonic, a
# zero gradient.
#
# The step's corner is the centre of an expansion fan, and a scheme loses
# entropy there: the gas running along the step carries too much of it, a
# numerical boundary layer, and the shock that reflects onto the step meets
# it. Woodward and Colella treated the corner as nearly steady: after each
# step the first four cells beyond it in the first row above the step and the
# first two in the second take the entropy and the total enthalpy of the cell
# just below and to the left of it, keeping their pressure and the direction of
# their velocity. That is the 'corner' below.
#
# WHAT IT MEASURES. The flow's history, as Woodward and Colella describe it and
# FLASH's user guide gives it in numbers: the bow shock's reflection from the
# top wall at x ~ 0.95 at t = 1, and its second reflection, from the step, at
# x ~ 1.65 at t = 2. AUSM+, the corner treated, on OpenFOAM's mesh and on the
# meshes the study below builds:
#
#   h       reflection on the top wall at t = 1   reflection on the step at t = 2
#   1/80    0.935                                 1.688
#   1/160   0.944                                 1.675
#   1/320   0.949                                 1.672
#
# At t = 4, with OpenFOAM's own run of the tutorial on its mesh ('rhoCentralFoam',
# Kurganov, Noelle and Petrova's central-upwind flux, no corner treatment) and Rayleigh's
# pitot pressure, 12.06 at Mach 3, for the stagnation point on the step's face.
# The entropy is p/rho^1.4 over the corner's reference cell's, the mean in each
# of the first three rows above the step from x = 0.75 to 1:
#
#   t = 4                       bow shock   Mach stem   reflection    face       entropy along
#                               on y = 0    on y = 1    on the step   pressure   the step
#   AUSM+, 1/80, treated        0.3012      0.5971      1.313         12.76      1.21 1.01 1.01
#   AUSM+, 1/80, untreated      0.3009      0.6066      1.300         12.75      1.35 1.05 1.03
#   AUSM+, 1/160, treated       0.3116      0.5916      1.313         12.35      1.24 1.03 1.02
#   AUSM+, 1/160, untreated     0.3118      0.5916      1.313         12.39      1.30 1.04 1.02
#   AUSM+, 1/320, treated       0.3083      0.5893      1.316         12.28      1.14 0.99 1.02
#   AUSM+, 1/320, untreated     0.3064      0.5865      1.319         12.74      1.14 0.98 1.02
#   OpenFOAM, 1/80              0.3048      0.6012      1.313         12.01      1.27 1.18 1.08
#   central-upwind, 1/80, untreated  0.3090  0.6085      1.325         11.92      1.25 1.14 1.05
#   central-upwind, 1/80, treated    0.3089  0.6083      1.337         11.93      1.23 1.10 1.02
#   Rusanov, 1/80, untreated    0.3103      0.6198      1.288         11.77      1.30 1.20 1.12
#   upwind VanLeer, 1/80, untreated  0.3082  0.6065      1.300         12.09      1.14 1.13 1.09
#
# - On OpenFOAM's mesh the bow shock and the foot of the Mach stem are where
#   OpenFOAM puts them to within half a cell, and the stem converges on 0.589.
#   The face's pressure is the largest in the column of cells against it, which
#   swings by 5% in the step log (12.10 to 12.76 from t = 1 at h = 1/80): it is
#   1.8% to 5.8% above Rayleigh's at t = 4.
# - The corner hardly moves the reflection on the step: treated or not, it
#   stands at 1.300 to 1.319 at every spacing, at OpenFOAM's 1.313 at h = 1/80,
#   and the gas a row or two off the step carries its source's entropy to 5%.
#   The row against the step carries 1.14 to 1.35 times, 1.21 treated and 1.35
#   untreated at h = 1/80 and alike at 1/320. The numerical boundary layer
#   Woodward and Colella's treatment answers was mostly the wall row's own: with
#   the cells against a wall reconstructed at first order ('CellBoundary'),
#   untreated, the row against the step carried 1.7 to 1.9 times, the rows
#   above 14% to 43% more than treated, and the reflection stood 0.29 to 0.31
#   upstream at every spacing.
# - The study's meshes are the tutorial's three blocks stated to 'BlockMesh'
#   ('stepMesh'): at 80 cells per unit OpenFOAM's mesh cell for cell and
#   numbered alike, its centroids to 6e-12, the precision OpenFOAM wrote its
#   points at, and its numbers those of the mesh read. At 1/320, against a
#   mesh of the same cells numbered otherwise, the face's pressure moved by
#   0.43 treated and 0.15 untreated, the bow shock by an eighth of a cell and
#   the entropy in its last digit, and nothing else:
#   the sums run in another order, and the face's pressure swings in time.
# - Reconstructing the conserved variables, Roe's flux, SLAU2 and AUSM+ each
#   take a cell to a negative pressure before t = 4, Roe's and SLAU2 at the foot
#   of the bow shock and AUSM+ on the step just beyond the corner;
#   reconstructing the primitive ones, as here, all three run.
# - At h = 1/80, treated, SLAU2 puts the stem at 0.6205 and the reflection at
#   1.238, Roe's flux at 0.6336 and 1.325; behind a reflected shock in 1D all
#   three are within 0.05% of the exact pressure.
# - 'CentralUpwindFlux' is OpenFOAM's flux here ('fluxScheme Kurganov' in the
#   tutorial), so the two codes meet on one flux and one mesh, the
#   reconstruction and the time march differing. Untreated, as OpenFOAM's run
#   is, it puts the bow shock and the Mach stem within 0.35 and 0.6 of a cell of
#   OpenFOAM's, the face's pressure within 0.8% of it, and the reflection on the
#   step one cell downstream of OpenFOAM's, where AUSM+ puts it one cell
#   upstream. Rusanov's flux, OpenFOAM's other choice ('Tadmor'), puts the foot
#   of the Mach stem a cell and a half downstream and holds the face's pressure
#   2.0% below OpenFOAM's.
# - With OpenFOAM's reconstruction too, van Leer's limiter with its ratio from
#   the upwind cell's gradient ('VanLeer(ratio = UpwindGradient())', its
#   gradient the face neighbours', the central difference on these cells, and
#   OpenFOAM's 'vanLeerV' for the velocity aside), under SSPRK2 since the
#   reconstruction keeps no slope MUSCLHancock could reuse, and
#   'CentralUpwindFlux', the row 'upwind VanLeer': the bow shock 0.27 of a cell
#   and the Mach stem 0.42 downstream of OpenFOAM's, the reflection on the step
#   a cell upstream of it and the face's pressure 0.7% above it; the rows above
#   the step carry a little less entropy than OpenFOAM's. Under it AUSM+ takes
#   the row against the step just past the corner to a negative pressure by
#   t = 0.2, as AUSM+ does in the conserved variables under Barth and
#   Jespersen's limiter, and runs to t = 4 with the positivity limiter
#   ('positivity = PositivityLimiter()'); a wide stencil's gradient, whose
#   smoothed slope does not keep a line TVD, failed at the step's corner by
#   t = 0.03.
#
# The default run is AUSM+ with the corner treated and then untreated: about
# two minutes on one thread.

using Oblique
using Printf

# THE STUDY IN THIS FILE IS OFF BY DEFAULT. Without its rows at 1/320 it is about
# fifteen minutes at four threads, and with them fifty-five:
#
#     OBLIQUE_STUDIES=1 julia -t 4 forward_step_2D.jl     # 1/80 and 1/160
#     OBLIQUE_STUDIES=all julia -t 4 forward_step_2D.jl   # the whole tables
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

const GAS    = Oblique.IdealGas(Cp = 2.5, gamma = 1.4)     # R = 1/1.4: the sound speed is 1 at T = 1
const RHO1   = 1.4
const P1     = 1.0
const U1     = 3.0
const T_END  = 4.0
const G      = GAS.gamma

# Rayleigh's pitot pressure: the stagnation pressure behind a normal shock.
const PITOT  = P1 * ((G + 1) * U1^2 / 2)^(G / (G - 1)) /
               (2G * U1^2 / (G + 1) - (G - 1) / (G + 1))^(1 / (G - 1))

problem(flux; reconstruction = Oblique.BarthJespersen(), gradient = Oblique.LeastSquares(Oblique.WideNeighbours())) =
  Oblique.Problem(Oblique.Euler(dim = 2, thermo = GAS),
              Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, gradient = gradient,
                               reconstructVars = Oblique.PrimitiveVars()))
const L = Oblique.layout(problem(Oblique.RoeFlux()).physics)

# OpenFOAM's patches: the inlet and outlet, 'bottom' and 'top', and the
# 'obstacle', the step's face and its top.
function attachConditions!(grid)
  Oblique.setBC!(grid, :inlet, Oblique.Inlet(pressure = P1, density = RHO1, velocity = [U1, 0.0]))
  Oblique.setBC!(grid, :outlet, Oblique.Zerograd())
  for side in (:bottom, :top, :obstacle)
    Oblique.setBC!(grid, side, Oblique.SlipWall())
  end
  return grid
end

foamStep() = attachConditions!(Oblique.readPolyMesh(joinpath(@__DIR__, "meshes", "forwardStep")))

inBox(grid, c, x0, x1, y0, y1) = (x = Oblique.cellCentroid(grid, c); x0 < x[1] < x1 && y0 < x[2] < y1)

# Woodward and Colella's corner treatment, for a mesh of square cells of side h.
function cornerTreatment(grid, h)
  cells = [c for c in Oblique.ownedCells(grid) if inBox(grid, c, 0.6, 0.6 + 4h, 0.2, 0.2 + h) ||
                                              inBox(grid, c, 0.6, 0.6 + 2h, 0.2 + h, 0.2 + 2h)]
  ref   = only(c for c in Oblique.ownedCells(grid) if inBox(grid, c, 0.6 - h, 0.6, 0.2 - h, 0.2))
  treat = function (integ, n)
    U, V = integ.U, integ.V
    s0   = V[ref, L.iP] / U[ref, L.irho]^G             # the reference's entropy
    H0   = V[ref, L.iHt]                               # and total enthalpy
    for c in cells
      p   = V[c, L.iP]
      rho = (p / s0)^(1 / G)
      q   = sqrt(max(2 * (H0 - G / (G - 1) * p / rho), 0.0))
      u   = (V[c, L.iu[1]], V[c, L.iu[2]])
      s   = hypot(u...)
      Oblique.setConservedFromPrimitive!(integ.physics, U, c, rho,
                                     s > 0 ? [q * u[1] / s, q * u[2] / s] : [q, 0.0],
                                     p / (rho * GAS.R), Float64[])
    end
  end
  return Oblique.Callback(Oblique.EveryStep(1), treat)
end

# A row of owned cells between two heights, as (x, value) in order of x.
rowOf(integ, F, y0, y1; x0 = -Inf, x1 = Inf) =
  sort!([(Oblique.cellCentroid(integ.grid, c)[1], F[c]) for c in Oblique.ownedCells(integ.grid)
         if inBox(integ.grid, c, x0, x1, y0, y1)])

# Where a row's value first rises through 'level', interpolated between centroids.
function rise(row, level)
  for k = 2:length(row)
    (x0, v0), (x1, v1) = row[k - 1], row[k]
    v0 < level <= v1 && return x0 + (level - v0) / (v1 - v0) * (x1 - x0)
  end
  return NaN
end

# Where a row's value rises most steeply between neighbours: a shock's place.
steepest(row) = (k = argmax(k -> row[k][2] - row[k - 1][2], 2:length(row));
                 (row[k - 1][1] + row[k][1]) / 2)

# The bow shock on the bottom wall and its Mach stem on the top one, where the
# density passes 3 and 2 coming from the stream; the reflection on the step,
# downstream of the corner's expansion; and the highest pressure on the step's
# face, its stagnation point.
function features(integ, h)
  rho = view(integ.U, :, L.irho)
  return (bow     = rise(rowOf(integ, rho, 0.0, h; x1 = 0.6), 3.0),
          stem    = rise(rowOf(integ, rho, 1 - h, 1.0), 2.0),
          reflect = steepest(rowOf(integ, rho, 0.2, 0.2 + h; x0 = 0.6 + 8h)),
          face    = maximum(last, rowOf(integ, view(integ.V, :, L.iP), 0.0, 0.2; x0 = 0.6 - h, x1 = 0.6)))
end

# The entropy p/rho^gamma over that of the corner's reference cell, the mean
# in each of the first three rows of cells above the step from x = 0.75 to 1:
# the numerical boundary layer, ahead of the reflection.
function entropyLayer(integ, h)
  U, V, grid = integ.U, integ.V, integ.grid
  s(c) = V[c, L.iP] / U[c, L.irho]^G
  ref  = only(c for c in Oblique.ownedCells(grid) if inBox(grid, c, 0.6 - h, 0.6, 0.2 - h, 0.2))
  mean(r) = (cs = [c for c in Oblique.ownedCells(grid) if inBox(grid, c, 0.75, 1.0, 0.2 + (r - 1) * h, 0.2 + r * h)];
             sum(s(c) for c in cs) / (length(cs) * s(ref)))
  return ntuple(mean, 3)
end

function main(; grid = foamStep(), h = 1 / 80, flux = Oblique.AUSMPlusFlux(), corner = true,
                verbose = true, vtk = false, scheme = Oblique.MUSCLHancock(),
                reconstruction = Oblique.BarthJespersen(), gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec())
  name  = string(nameof(typeof(flux)), corner ? ", corner treated" : ", untreated")
  early = Dict{Float64,Float64}()                      # the reflections at t = 1 and 2

  diagnostics = function (integ, n)
    f = features(integ, h)
    verbose && @printf("%-28s t %4.2f  step %5d  bow %.4f  stem %.4f  reflection %.4f  face %.3f  min rho %.3f\n",
                       name, integ.t, integ.step, f.bow, f.stem, f.reflect, f.face,
                       Oblique.reduceMin(integ.grid, integ.U, L.irho))
    n == 2 && (early[1.0] = f.stem)                    # t = 1: the top wall's reflection
    n == 4 && (early[2.0] = f.reflect)                 # t = 2: the step's
  end
  series = vtk ? Oblique.PVDCollection("outForwardStep2D", "forwardStep") : nothing
  output = function (integ, n)
    vtk || return
    nc = integ.grid.nCells
    Oblique.outputVTK(integ.grid, n, "outForwardStep2D",
                  [(var = view(integ.U, 1:nc, L.irho), name = "Density"),
                   (var = view(integ.V, 1:nc, L.iP), name = "Pressure")],
                  [(var = view(integ.V, 1:nc, L.iu), name = "Velocity")];
                  collection = series, timestep = integ.t)
  end

  every     = Oblique.EveryTime(0.5)
  callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output))
  corner && (callbacks = (cornerTreatment(grid, h), callbacks...))
  integ = Oblique.init(problem(flux; reconstruction, gradient), scheme, grid;
                   ws = Oblique.Workspace(120 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.35), exec = exec, callbacks = callbacks)

  # The stream everywhere at the start.
  for c = 1:grid.nCells
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, RHO1, [U1, 0.0], P1 / (RHO1 * GAS.R),
                                   Float64[])
  end
  Oblique.sync!(integ)

  t0 = time()
  Oblique.solve!(integ, T_END)
  wall = time() - t0
  return integ, merge((name = name, steps = integ.step, wall = wall, top1 = early[1.0], step2 = early[2.0],
                       entropy = entropyLayer(integ, h)), features(integ, h))
end

function row(label, r)
  @printf("%-34s %5d %6.1fs   t=1 %.3f  t=2 %.3f   bow %.4f  stem %.4f  reflection %.3f  face %.2f (%+.1f%%)  entropy %.2f %.2f %.2f\n",
          label, r.steps, r.wall, r.top1, r.step2, r.bow, r.stem, r.reflect, r.face,
          100 * (r.face / PITOT - 1), r.entropy...)
end

##
# AUSM+ on OpenFOAM's mesh, the corner treated.
@printf("Rayleigh's pitot pressure %.3f\n", PITOT)
integ, treated = main(vtk = true);

##
# And untreated: the numerical boundary layer, and where the reflection moves.
_, untreated = main(corner = false, verbose = false)
println()
row("AUSM+, h = 1/80, corner treated", treated)
row("AUSM+, h = 1/80, untreated", untreated)

##
# THE STUDY: OpenFOAM's three blocks made here at 80, 160 and 320 cells per
# unit length, the corner treated and untreated, and the other fluxes at 80.
# At n = 80 the mesh is the tutorial's, cell for cell and numbered alike.
function stepMesh(n)
  v = [0.0 0.0; 0.6 0.0; 0.0 0.2; 0.6 0.2; 3.0 0.2; 0.0 1.0; 0.6 1.0; 3.0 1.0]
  mesh = Oblique.BlockMesh(v, [Oblique.MeshBlock((1, 2, 4, 3), (6n ÷ 10, 2n ÷ 10)),
                           Oblique.MeshBlock((3, 4, 7, 6), (6n ÷ 10, 8n ÷ 10)),
                           Oblique.MeshBlock((4, 5, 8, 7), (24n ÷ 10, 8n ÷ 10))];
                       patches = [:inlet    => [(1, 3), (3, 6)],
                                  :outlet   => [(5, 8)],
                                  :bottom   => [(1, 2)],
                                  :top      => [(6, 7), (7, 8)],
                                  :obstacle => [(2, 4), (4, 5)]])
  return attachConditions!(Oblique.UnstructGrid(mesh))
end

if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  println()
  for n in (FINEST ? (80, 160, 320) : (80, 160)), corner in (true, false)
    r = main(grid = stepMesh(n), h = 1 / n, corner = corner, verbose = false)[2]
    row(@sprintf("AUSM+, h = 1/%d, %s", n, corner ? "corner treated" : "untreated"), r)
  end
  for flux in (Oblique.SLAU2Flux(), Oblique.RoeFlux(), Oblique.CentralUpwindFlux())
    r = main(flux = flux, verbose = false)[2]
    row(@sprintf("%s, h = 1/80, corner treated", nameof(typeof(flux))), r)
  end
  for flux in (Oblique.CentralUpwindFlux(), Oblique.RusanovFlux())
    r = main(flux = flux, corner = false, verbose = false)[2]
    row(@sprintf("%s, h = 1/80, untreated", nameof(typeof(flux))), r)
  end
  # OpenFOAM's reconstruction: van Leer's limiter from the upwind cell's
  # gradient, the central difference on these square cells, under SSPRK2,
  # since MUSCLHancock refuses it.
  r = main(flux = Oblique.CentralUpwindFlux(), corner = false, verbose = false, scheme = Oblique.SSPRK2(),
           reconstruction = Oblique.VanLeer(ratio = Oblique.UpwindGradient()))[2]
  row("central-upwind, VanLeer upwind, untreated", r)
  FINEST || println("(h = 1/320 is skipped; OBLIQUE_STUDIES=all runs it)")
end

##
using Plots

# The density at t = 4 in thirty-seven contours from 1 to 6.4, the levels
# later papers draw Woodward and Colella's figure with.
grid = integ.grid
h    = 1 / 80
rho  = fill(NaN, 240, 80)
for c in Oblique.ownedCells(grid)
  x = Oblique.cellCentroid(grid, c)
  rho[round(Int, x[1] / h + 0.5), round(Int, x[2] / h + 0.5)] = integ.U[c, L.irho]
end
contour(h * (0.5:239.5), h * (0.5:79.5), rho', levels = 1.0:0.15:6.4, c = :black, lw = 0.6,
        aspect_ratio = :equal, xlims = (0, 3), ylims = (0, 1), colorbar = false, legend = false,
        xlabel = "x", ylabel = "y", title = "Density at t = 4, AUSM+, h = 1/80")
plot!(Shape([0.6, 3.0, 3.0, 0.6], [0.0, 0.0, 0.2, 0.2]), c = :gray, lw = 0)
