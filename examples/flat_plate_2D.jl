# A laminar boundary layer on a flat plate, against Blasius.
#
# This is the example for the viscous terms: 'NewtonianFluid' on 'NavierStokes', the
# no-slip wall, and the force a surface feels ('surfaceLoads'). Air at Mach 0.3
# flows along a plate one metre long at Re_L = 1e4. The plate is the whole floor
# of a box 0.15 m high, from the inflow plane to the outflow, and its layer grows
# to about 4.5 cm; the top lets the gas the layer displaces leave.
#
# It has an answer in the limit of large Reynolds number and small Mach number,
# Blasius' similarity solution, u/u_e = f'(eta) with eta = y sqrt(u_e/(nu x)):
#
#     Cf    = 0.664 / sqrt(Re_x)        the local skin friction
#     theta = 0.664 x / sqrt(Re_x)      the momentum thickness
#     CD    = 1.328 / sqrt(Re_L)        the drag of one side of the plate
#
# and Imai's correction for the leading edge adds 2.326/Re_L to CD, 1.75% here.
# Neither limit is reached at Re_x = 2000 to 8000 and Mach 0.3, so the table
# measures how close the solver comes rather than an order against an exact
# answer.
#
# WHAT IT MEASURES, at six flow-through times, which is steady: eight move no
# figure below by more than 0.1 points, four by 0.4. Each station is read
# against the stream at its own edge, which runs up to 0.5% faster than the free
# stream at x = 0.2 and within 0.1% of it at x = 0.8, and theta and the profile
# across the layer, to eta = 8. Four threads.
#
#   cells     Cf error, x = 0.2 ... 0.8    theta error, x = 0.2 ... 0.8   profile error             drag: Blasius  Imai    time
#   25x40    -3.0%  -2.6%  -1.6%  -1.3%    +3.0%  +0.8%  -0.2%  -0.4%   0.010 0.006 0.005 0.004    +1.97%  +0.22%    6.7 s
#   50x80    +4.0%  +0.5%  -0.2%  -0.3%    -3.0%  -2.5%  -2.1%  -1.9%   0.018 0.007 0.004 0.003    +2.57%  +0.80%   40.2 s
#   100x160  +5.1%  +0.8%  -0.1%  -0.3%    -4.8%  -3.0%  -2.1%  -1.5%   0.023 0.009 0.004 0.002    +3.34%  +1.56%    304 s
#
# Read it by station.
#
# - DOWNSTREAM, x >= 0.6, the skin friction is within 0.3% of Blasius' from
#   50x80 on, and the profile within 0.004 of u_e, 0.002 at x = 0.8 at 100x160.
# - NEAR THE LEADING EDGE, x = 0.2 (Re_x = 1900), the skin friction climbs to
#   5.1% ABOVE Blasius' and has not settled, and at x = 0.4 to 0.8% above. That
#   is where his approximation is weakest, and where Imai's correction comes
#   from.
# - THE DRAG has not converged. It climbs 0.6 and then 0.75 points a halving,
#   past Imai's value, because the leading edge is a singularity, the shear going
#   as 1/sqrt(x), and a uniform mesh resolves it slowly. At 100x160 it is 1.56%
#   above Imai's value.
# - THETA, the integral of the profile, is 1.5% to 3.0% below Blasius' downstream
#   at both finer meshes, and further at x = 0.2, as the skin friction there is
#   high.
#
# ON A MESH OF BLOCKS, the plate's box stated to 'BlockMesh' as one block
# ('plateBlocks'), uniform and graded towards the leading edge and the wall, its
# cells at the outflow 8 times as long as at the inflow and those at the top 4
# times as tall as at the wall. An unstructured mesh refuses 'VanAlbada', its
# cells having no left and right along an axis, so these rows run
# Venkatakrishnan's limiter, K = 0.3:
#
#   mesh    cells     Cf error, x = 0.2 ... 0.8    theta error, x = 0.2 ... 0.8   profile error             drag: Blasius  Imai    time
#   uniform 25x40    +1.7%  +2.1%  +2.4%  +3.2%    -1.2%  -3.6%  -4.5%  -4.8%   0.019 0.020 0.020 0.020    +6.16%  +4.34%   20 s
#   uniform 50x80    +7.1%  +3.1%  +1.9%  +1.8%    -6.2%  -5.4%  -4.6%  -4.0%   0.035 0.022 0.016 0.013    +5.75%  +3.93%   48 s
#   uniform 100x160  +6.7%  +1.8%  +0.6%  +0.4%    -6.5%  -4.2%  -2.9%  -2.1%   0.032 0.015 0.008 0.005    +5.20%  +3.39%  308 s
#   graded  25x40    +7.3%  +3.6%  +1.6%  +1.3%    -7.0%  -5.3%  -3.4%  -2.7%   0.038 0.025 0.014 0.011    +6.66%  +4.82%   20 s
#   graded  50x80    +6.9%  +1.5%  +0.2%  -0.1%    -6.1%  -3.2%  -1.9%  -1.3%   0.032 0.012 0.005 0.002    +5.63%  +3.81%  103 s
#   graded  100x160  +5.2%  +0.4%  -0.5%  -0.7%    -4.2%  -2.1%  -1.2%  -0.9%   0.022 0.006 0.001 0.002    +4.88%  +3.08%  706 s
#
# - The uniform block mesh has the box's cells, so beside the box's rows it
#   measures the limiter: Venkatakrishnan's holds the drag 1.8 to 4.2 points
#   above van Albada's (+5.20% of Blasius against +3.34% at 100x160) and the
#   skin friction downstream 0.7 points (+0.4% at x = 0.8 against -0.3%).
# - Graded, at the same counts and under the same limiter, the profile across
#   the layer is 2 to 8 times nearer Blasius' downstream at 50x80 and 100x160
#   (0.001 against 0.008 at x = 0.6 at 100x160), theta's error halves, and the
#   drag falls 0.1 and 0.3 points. At 25x40 it is nearer downstream too, and
#   further off at x = 0.2 and 0.4 and in the drag. The drag stays above Imai's
#   value, the leading edge being a singularity. The graded 100x160 took 706 s, the box 333 s in the
#   same study: its first cells take a smaller step.
#
# ON A GRADED BOX, the box graded as the graded block mesh is ('mesh =
# :gradedBox'), whose cells are the block mesh's to round-off and keep their
# lines, so the box's 1D limiter runs on it as on a duct:
#
#   limiter    cells     Cf error, x = 0.2 ... 0.8    theta error, x = 0.2 ... 0.8   profile error             drag: Blasius  Imai    time
#   Venkat.    25x40    +7.3%  +3.6%  +1.6%  +1.3%    -7.0%  -5.3%  -3.4%  -2.7%   0.038 0.025 0.014 0.011    +6.66%  +4.82%    36 s
#   Venkat.    50x80    +6.9%  +1.5%  +0.2%  -0.1%    -6.1%  -3.2%  -1.9%  -1.3%   0.032 0.012 0.005 0.002    +5.63%  +3.81%   151 s
#   Venkat.   100x160   +5.2%  +0.4%  -0.5%  -0.7%    -4.2%  -2.1%  -1.2%  -0.9%   0.022 0.006 0.001 0.002    +4.88%  +3.08%  1146 s
#   van Albada 25x40    +3.8%  +1.0%  -0.3%  -0.6%    -3.4%  -2.7%  -1.7%  -1.4%   0.018 0.010 0.003 0.002    +2.98%  +1.21%    29 s
#   van Albada 50x80    +5.5%  +0.7%  -0.4%  -0.7%    -4.7%  -2.5%  -1.4%  -0.9%   0.024 0.008 0.002 0.002    +3.57%  +1.79%   120 s
#   van Albada 100x160  +4.9%  +0.3%  -0.6%  -0.9%    -3.9%  -1.9%  -1.1%  -0.8%   0.021 0.005 0.001 0.003    +3.90%  +2.11%   963 s
#
# - Under Venkatakrishnan's limiter each row is the graded block mesh's to
#   every printed digit, in 151 s at 50x80 against the block mesh's 110 s in
#   the same session: the box recomputes its geometry, the block mesh reads it.
# - Under van Albada's limiter the grading does for the box what it did for the
#   block mesh. At 50x80 and 100x160 the momentum thickness at x = 0.8 is half
#   as far from Blasius' as on the uniform box (-0.9% and -0.8% against -1.9%
#   and -1.5%), and the profile at x = 0.6 is nearer (0.001 against 0.004 at
#   100x160). The skin friction at x = 0.8 falls 0.4 to 0.6 points further
#   below Blasius', the cells there being 8 times as long. The drag rises 0.6 to
#   1.0 points above the uniform box's, as it does with refinement, the leading
#   edge being a singularity, and is 1.0 to 3.7 points below the block mesh's,
#   which is the 1D limiter's difference from Venkatakrishnan's, as on the
#   uniform box. At 25x40 the uniform box's momentum thickness is the nearer.
#
# THE FLUX is SLAU2, whose velocity dissipation scales with the flow speed
# rather than the sound speed. Under Roe's flux the same table read, at 100x160,
# Cf +4.4%, +0.1%, -0.7%, -0.8% and the drag 1.75% above Imai's (at 50x80,
# -0.9% at x = 0.8 and 1.30% above): SLAU2 is nearer Blasius downstream and in
# the drag at both spacings, and 0.7 points further at x = 0.2.
#
# THE INFLOW CONDITION IS PART OF THE ANSWER. The study's last row is the same
# run with 'Inlet', which holds the velocity and the density at the inflow plane
# and lets the pressure follow:
#
#   inflow          Cf error, x = 0.2 ... 0.8   drag      u_e/U at x = 0.5
#   TotalPressure   +4.0%  +0.5%  -0.2%  -0.3%    +2.57%    1.0021
#   Inlet           +2.3%  -0.3%  +1.1%  +2.8%   +27.94%    1.0664
#
# 'Inlet' holds U at every point of the plane, the one against the wall
# included, which is where the plate starts. At 50x80 the first column's lowest
# cell runs at 0.74 U against 0.38 U with 'TotalPressure', the plate's first four
# cells carry 1.25 to 2.4 times Blasius' shear against 1.1 to 1.35, and the
# outer stream leaves 6.7% fast. What the gas upstream of a leading edge holds is
# a reservoir's total pressure and temperature; 'TotalPressure' imposes those
# and lets the speed at the plane be part of the solution.
#
# THE ADIABATIC WALL RECOVERS ITS TEMPERATURE, which nothing in the run asks
# for: the ghost copies the interior temperature, so no heat crosses the wall,
# and the viscous work heats the gas against it. The default run's wall reaches
# 304.58 K at x = 0.8, the laminar recovery factor sqrt(Pr)'s 304.58 K: it
# recovers 0.85 of the stagnation rise U^2/(2 cp) = 5.40 K, as sqrt(Pr)
# predicts.
#
# HOW IT IS SET UP.
#
# - 'faceGradient = Corrected()' is required with a transport model, and costs
#   nothing on a box, where the correction is exactly zero.
# - The reconstruction is limited ('VanAlbada'); the viscous gradients are not.
# - The skin friction is read off the first cell: the no-slip ghost holds -u,
#   so mu*u_1/(dy/2) is exactly the shear the solver applies, and
#   'surfaceLoads' sums the same faces for the drag.
# - The step is explicit, so it respects the viscous limit as well as the
#   acoustic one, combined harmonically.
#
# The default run is 50x80 at four flow-through times: 85 s on one thread, and
# within 0.4 points of the table's row.

using Oblique
using Printf

# THE RESOLUTION STUDY IN THIS FILE IS OFF BY DEFAULT. Without its rows at
# 100x160 it is about fourteen minutes at four threads, and with them an hour,
# twelve minutes of it the graded block mesh's 100x160 and 35 the graded box's:
#
#     OBLIQUE_STUDIES=1 julia -t 4 examples/flat_plate_2D.jl     # 25x40 and 50x80
#     OBLIQUE_STUDIES=all julia -t 4 examples/flat_plate_2D.jl   # the whole tables
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

# --- The flow. Air at Mach 0.3 along a plate one metre long. ----------------
const GAS            = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
const T_INF, P_INF   = 300.0, 1.0e5                 # K, Pa
const RHO_INF        = P_INF / (GAS.R * T_INF)
const MACH           = 0.3
const U_INF          = MACH * sqrt(GAS.gamma * P_INF / RHO_INF)
const LEN, HGT       = 1.0, 0.15                    # m, the plate and the box above it
const RE_L           = 1.0e4
const MU             = RHO_INF * U_INF * LEN / RE_L # Pa s, chosen to give RE_L
const PR             = 0.72
const STATIONS       = (0.2, 0.4, 0.6, 0.8)          # x/L where the layer is read

const PROBLEM = Oblique.Problem(
    Oblique.NavierStokes(dim = 2, thermo = GAS,
                     transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(MU),
                                                    Pr = PR)),
    Oblique.FiniteVolume(flux           = Oblique.SLAU2Flux(),
                     reconstruction = Oblique.VanAlbada(),
                     gradient       = Oblique.LeastSquares(Oblique.WideNeighbours()),
                     faceGradient   = Oblique.Corrected()))   # required with a transport model
const SCHEME  = Oblique.MUSCLHancock()
const CONTROL = Oblique.StepControl(cfl = 0.69)             # the fraction of the combined limit
const L       = Oblique.layout(PROBLEM.physics)

# The plate's box as one block, its sides the box's names: uniform, or graded
# towards the plate's leading edge and towards its surface, the cells at the
# outflow GRADE_X times as long as at the inflow and those at the top GRADE_Y
# times as tall as at the wall. An unstructured mesh refuses the 1D limiter, its
# cells having no left and right along an axis, so a block mesh's run takes
# Venkatakrishnan's.
const GRADE_X, GRADE_Y = 8.0, 4.0
plateBlocks(nx, ny; gradeX = 1.0, gradeY = 1.0) =
  Oblique.BlockMesh([0.0 0.0; LEN 0.0; LEN HGT; 0.0 HGT],
                [Oblique.MeshBlock((1, 2, 3, 4), (nx, ny); grading = (gradeX, gradeY))];
                patches = [:left => [(4, 1)], :right => [(2, 3)], :bottom => [(1, 2)], :top => [(3, 4)]])
const PROBLEM_BLOCKS = Oblique.Problem(PROBLEM.physics,
    Oblique.FiniteVolume(flux           = Oblique.SLAU2Flux(),
                     reconstruction = Oblique.Venkatakrishnan(0.3),
                     gradient       = Oblique.LeastSquares(Oblique.WideNeighbours()),
                     faceGradient   = Oblique.Corrected()))

# Blasius' similarity solution: f''' + f f''/2 = 0, f(0) = f'(0) = 0, f'(inf) = 1,
# integrated from the known wall value f''(0) = 0.332057336... by fourth-order
# Runge-Kutta. Returns u/U = f'(eta) as a function of eta = y sqrt(U/(nu x)).
function blasius(; deta = 1.0e-3, etaMax = 12.0)
  n   = round(Int, etaMax / deta)
  F   = zeros(n + 1, 3)
  F[1, :] = [0.0, 0.0, 0.33205733621519]
  rhs(y) = [y[2], y[3], -0.5 * y[1] * y[3]]
  for i = 1 : n
    y  = F[i, :]
    k1 = rhs(y)
    k2 = rhs(y .+ deta / 2 .* k1)
    k3 = rhs(y .+ deta / 2 .* k2)
    k4 = rhs(y .+ deta .* k3)
    F[i + 1, :] = y .+ deta / 6 .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
  end
  return function (eta)
    eta >= etaMax && return 1.0
    i = floor(Int, eta / deta)
    w = eta / deta - i
    return (1 - w) * F[i + 1, 2] + w * F[i + 2, 2]
  end
end
const FPRIME = blasius()

blasiusCf(x) = 0.664 / sqrt(RHO_INF * U_INF * x / MU)
const Q_INF        = 0.5 * RHO_INF * U_INF^2
const DRAG_BLASIUS = 1.328 / sqrt(RE_L) * Q_INF * LEN                  # N per metre of span
const DRAG_IMAI    = (1.328 / sqrt(RE_L) + 2.326 / RE_L) * Q_INF * LEN  # with the leading edge's
# The temperature an adiabatic wall recovers, with the laminar recovery factor sqrt(Pr).
const T_RECOVERY   = T_INF + sqrt(PR) * U_INF^2 / (2 * GAS.Cp)

# The inflow plane. 'TotalPressure' holds what a reservoir holds, the total
# pressure and temperature of the free stream, and lets the speed follow the
# pressure the flow sets there. 'Inlet' holds the velocity and the density
# instead. See the header for what that does to this case.
inflow(kind) =
  kind === :total ? Oblique.TotalPressure(totalPressure    = P_INF * (1 + (GAS.gamma - 1) / 2 * MACH^2)^(GAS.gamma / (GAS.gamma - 1)),
                                      totalTemperature = T_INF * (1 + (GAS.gamma - 1) / 2 * MACH^2),
                                      velocity         = [1.0, 0.0]) :
  kind === :velocity ? Oblique.Inlet(pressure = P_INF, density = RHO_INF, velocity = [U_INF, 0.0]) :
  error("unknown inflow $kind, expected :total or :velocity")

# The boundary layer at each station, read off one column of cells against the
# stream at its edge, the column's fastest cell, as boundary-layer theory reads
# it: the skin friction from the first cell, whose two-point derivative across
# the no-slip ghost is the wall shear the solver applies; the momentum thickness
# and the largest error of the profile against Blasius, across the layer, to
# eta = 8, where Blasius' u is U to 1e-7 (above it the stream varies by a few
# tenths of a per cent, which over the box's height would swamp a momentum
# thickness of millimetres); and the wall's temperature, which an adiabatic ghost
# makes the first cell's.
function layer(integ, nx, ny)
  grid = integ.grid
  out  = []
  for xs in STATIONS
    col    = column(grid, nx, xs)
    x      = Oblique.cellCentroid(grid, col[1])[1]
    ue, ie = findmax(c -> integ.V[c, L.iu[1]], col)
    rhoe   = integ.U[col[ie], L.irho]
    Rex    = rhoe * ue * x / MU
    tauW   = MU * integ.V[col[1], L.iu[1]] / Oblique.cellCentroid(grid, col[1])[2]
    cf     = tauW / (0.5 * rhoe * ue^2)
    scale  = sqrt(Rex) / x
    inside = [c for c in col if Oblique.cellCentroid(grid, c)[2] * scale <= 8.0]
    theta  = sum(integ.U[c, L.irhou[1]] / (rhoe * ue) * (1 - integ.V[c, L.iu[1]] / ue) *
                 cellHeight(grid, c) for c in inside)
    prof   = maximum(abs(integ.V[c, L.iu[1]] / ue - FPRIME(Oblique.cellCentroid(grid, c)[2] * scale))
                     for c in inside)
    push!(out, (x = x, Rex = Rex, ue = ue, cf = cf, cfB = 0.664 / sqrt(Rex),
                theta = theta, thetaB = 0.664 * x / sqrt(Rex), profile = prof,
                Tw = integ.V[col[1], L.iT]))
  end
  return out
end

# The column of cells a station is read off, bottom to top: the one whose
# centre is nearest the centre of the box's column nearest the station, so the
# box and a uniform block mesh read one column and a graded mesh its nearest.
function column(grid, nx, xs)
  target = (round(Int, xs * nx + 0.5) - 0.5) * LEN / nx
  wall   = collect(grid.boundaryGroup[:bottom].bcell)
  x0     = Oblique.cellCentroid(grid, wall[argmin([abs(Oblique.cellCentroid(grid, c)[1] - target)
                                               for c in wall])])[1]
  col    = [c for c = 1 : grid.nCells if Oblique.isOwned(grid, c) &&
            abs(Oblique.cellCentroid(grid, c)[1] - x0) <= 1.0e-9 * LEN]
  return sort!(col, by = c -> Oblique.cellCentroid(grid, c)[2])
end

cellHeight(grid, c) = (y = Oblique.cellVertexes(grid, c)[:, 2]; maximum(y) - minimum(y))

# The largest u/U across the column at mid-plate: the free stream's speed at
# the edge of the layer, which Blasius takes to be U.
edgeSpeed(integ, nx) = maximum(integ.V[c, L.iu[1]] for c in column(integ.grid, nx, 0.5)) / U_INF

# 'mesh' is ':box', the box graded as the graded block mesh is ':gradedBox', or
# a block mesh ':uniform' or ':graded'; 'problem' takes van Albada's limiter on
# a box and Venkatakrishnan's on a block mesh unless it is given.
function main(; nx = 50, ny = 80, flows = 4.0, inlet = :total, mesh = :box, verbose = true,
                problem = mesh in (:box, :gradedBox) ? PROBLEM : PROBLEM_BLOCKS,
                vtk = false, exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec())
  grid =
    mesh === :box       ? Oblique.CartesianGrid([nx, ny], [0.0, 0.0], [LEN, HGT]) :
    mesh === :gradedBox ? Oblique.CartesianGrid([nx, ny], [0.0, 0.0], [LEN, HGT];
                                            grading = (GRADE_X, GRADE_Y)) :
    mesh === :uniform   ? Oblique.UnstructGrid(plateBlocks(nx, ny)) :
    mesh === :graded    ? Oblique.UnstructGrid(plateBlocks(nx, ny; gradeX = GRADE_X, gradeY = GRADE_Y)) :
    error("unknown mesh $mesh, expected :box, :gradedBox, :uniform or :graded")
  Oblique.setBC!(grid, :left,   inflow(inlet))
  Oblique.setBC!(grid, :right,  Oblique.Outlet(pressure = P_INF))
  # The top may let the gas the layer displaces out, or draw it in.
  Oblique.setBC!(grid, :top,    Oblique.Pressure(pressure = P_INF, density = RHO_INF, velocity = [U_INF, 0.0]))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())        # adiabatic, at rest

  tEnd = flows * LEN / U_INF

  diagnostics = function (integ, n)
    verbose || return
    drag = Oblique.surfaceLoads(integ, :bottom).force[1]
    @printf("t U/L = %4.2f  step %6d  drag %8.4f N/m (Blasius %+6.2f%%)  edge u/U %.4f  max T %.3f K\n",
            integ.t * U_INF / LEN, integ.step, drag, 100 * (drag / DRAG_BLASIUS - 1),
            edgeSpeed(integ, nx), Oblique.reduceMax(integ.grid, integ.V, L.iT))
  end

  output = function (integ, n)
    vtk || return
    nc   = integ.grid.nCells
    scal = [(var = view(integ.V, 1:nc, L.iP), name = "Pressure[Pa]"),
            (var = view(integ.V, 1:nc, L.iT), name = "Temperature[K]")]
    vect = [(var = view(integ.V, 1:nc, L.iu), name = "Velocity[m/s]")]
    Oblique.outputVTK(integ.grid, n, "outFlatPlate2D", scal, vect)
  end

  every = Oblique.EveryTime(tEnd / 6)
  integ = Oblique.init(problem, SCHEME, grid; ws = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control = CONTROL, exec = exec,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # The free stream everywhere, the plate switched on at t = 0.
  E = GAS.Cv * T_INF + 0.5 * U_INF^2
  for c = 1 : grid.nCells
    integ.U[c, L.irho]     = RHO_INF
    integ.U[c, L.irhou[1]] = RHO_INF * U_INF
    integ.U[c, L.irhou[2]] = 0.0
    integ.U[c, L.irhoEt]   = RHO_INF * E
  end
  Oblique.sync!(integ)

  t0   = time()
  Oblique.solve!(integ, tEnd)
  wall = time() - t0

  st   = layer(integ, nx, ny)
  drag = Oblique.surfaceLoads(integ, :bottom).force[1]
  if verbose
    @printf("\n%d x %d cells, %d steps, %.1f s\n", nx, ny, integ.step, wall)
    for s in st
      @printf("  x = %.2f  Re_x %5.0f  u_e/U %.4f  Cf %.5f (Blasius %.5f, %+5.1f%%)  theta %.3e m (%+5.1f%%)  profile %.4f  T_w %.2f K\n",
              s.x, s.Rex, s.ue / U_INF, s.cf, s.cfB, 100 * (s.cf / s.cfB - 1),
              s.theta, 100 * (s.theta / s.thetaB - 1), s.profile, s.Tw)
    end
    @printf("  drag %.4f N/m: Blasius %.4f (%+.2f%%), with the leading edge %.4f (%+.2f%%)\n", drag,
            DRAG_BLASIUS, 100 * (drag / DRAG_BLASIUS - 1), DRAG_IMAI, 100 * (drag / DRAG_IMAI - 1))
    @printf("  adiabatic wall temperature %.2f K at x = %.2f, recovery %.2f K\n", st[end].Tw, st[end].x,
            T_RECOVERY)
  end
  return integ, (stations = st, drag = drag, edge = edgeSpeed(integ, nx), wall = wall,
                 steps = integ.step, cells = nx * ny)
end

##
# The plate at 50 x 80 cells, four flow-through times.
integ, res = main();

##
# THE TABLE: three spacings with the total-pressure inflow, at six flow-through
# times; the middle one at four and eight, to show what is left of the
# transient; and the velocity inflow.
function row(label, nx, ny, r)
  @printf("%-11s %4dx%-4d %6d %6.1fs  %s   %s   %s  %+6.2f%% %+6.2f%%  %.4f\n", label, nx, ny,
          r.steps, r.wall,
          join([@sprintf("%+5.1f%%", 100 * (s.cf / s.cfB - 1)) for s in r.stations], " "),
          join([@sprintf("%+5.1f%%", 100 * (s.theta / s.thetaB - 1)) for s in r.stations], " "),
          join([@sprintf("%.4f", s.profile) for s in r.stations], " "),
          100 * (r.drag / DRAG_BLASIUS - 1), 100 * (r.drag / DRAG_IMAI - 1), r.edge)
end

if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  @printf("\n%-11s %9s %6s %7s  %-27s   %-27s   %-27s  %-15s  %s\n", "inflow", "cells", "steps",
          "time", "Cf error at x = 0.2 ... 0.8", "theta error", "profile error",
          "drag: Blasius, Imai", "u_e/U")
  meshes = FINEST ? ((25, 40), (50, 80), (100, 160)) : ((25, 40), (50, 80))
  for (nx, ny) in meshes
    row("total", nx, ny, main(nx = nx, ny = ny, flows = 6.0, verbose = false)[2])
  end
  for f in (4.0, 8.0)
    row(@sprintf("total, %.0fL/U", f), 50, 80, main(flows = f, verbose = false)[2])
  end
  row("velocity", 50, 80, main(inlet = :velocity, flows = 6.0, verbose = false)[2])
  # block meshes, uniform and graded towards the leading edge and the wall,
  # under Venkatakrishnan's limiter
  for mesh in (:uniform, :graded), (nx, ny) in meshes
    row(string(mesh), nx, ny, main(nx = nx, ny = ny, flows = 6.0, mesh = mesh, verbose = false)[2])
  end
  # the box graded as the graded block mesh, under van Albada's limiter and
  # under the block mesh's
  for (label, problem) in (("gradedBox", PROBLEM), ("gradedBox V", PROBLEM_BLOCKS)), (nx, ny) in meshes
    row(label, nx, ny, main(nx = nx, ny = ny, flows = 6.0, mesh = :gradedBox, problem = problem,
                            verbose = false)[2])
  end
  FINEST || println("(100x160 is skipped; OBLIQUE_STUDIES=all runs it)")
end

##
using Plots

# The profiles at the four stations in Blasius' variable, where they should be
# one curve.
eta  = range(0.0, 8.0, length = 200)
pProf = plot(FPRIME.(eta), eta, label = "Blasius", lw = 2, color = :black,
             xlabel = "u/u_e", ylabel = "eta = y sqrt(u_e/(nu x))", legend = :topleft)
grid = integ.grid
for xs in STATIONS
  col = column(grid, 50, xs)
  x   = Oblique.cellCentroid(grid, col[1])[1]
  s   = res.stations[findfirst(s -> s.x == x, res.stations)]
  scatter!(pProf, integ.V[col, L.iu[1]] ./ s.ue,
           [Oblique.cellCentroid(grid, c)[2] * sqrt(s.Rex) / x for c in col],
           label = @sprintf("x = %.2f", x), ms = 3)
end
ylims!(pProf, 0, 8)

pCf = plot(x -> blasiusCf(x), 0.05, LEN, label = "Blasius, at the free stream", lw = 2,
           color = :black, xlabel = "x [m]", ylabel = "Cf")
scatter!(pCf, [s.x for s in res.stations], [s.cf for s in res.stations], label = "Oblique, at the edge")
plot(pProf, pCf, layout = (1, 2), size = (1000, 420))
