# The Taylor-Green vortex at Re 1600: a periodic box whose single mode of
# vortices stretches, breaks down into turbulence and decays, the standard test
# of how much a scheme dissipates (the high-order workshop's case, Wang et al.
# 2013), against the dissipation rate of a spectral DNS (van Rees et al. 2011;
# Brachet et al. 1983), whose peak is 0.0127 near t = 9.
#
# THE CASE. On [0, 2 pi]^3, periodic on every side,
#
#   u =  sin x cos y cos z,   v = -cos x sin y cos z,   w = 0,
#   p = p0 + (cos 2x + cos 2y)(cos 2z + 2)/16,
#
# the density p / (R T0) at one temperature, in units of the velocity, the
# length and the density, at Mach 0.1 (p0 = 1/(gamma M^2)), Re = 1/mu = 1600
# and Pr = 0.71. The kinetic energy's rate of change, -dE_k/dt, is the
# dissipation rate, taken here from E_k every 0.05 by central differences.
#
# THE RUN. The finite-difference space, PointValueFD: KEEP's split flux of
# order 6, the viscous and heat fluxes at the same order, SSPRK3 at a CFL
# number of 2.0. The space adds no dissipation of its own where the flow is
# resolved, so what takes the energy is the viscosity and, once the cascade
# reaches the mesh, the scheme's truncation. The flow moves at a tenth of the
# sound speed, which sets the step, so the step hardly matters to it: at a CFL
# number of 1.0 the 32^3 curve below is the same to the printed digits, in
# twice the steps. A 32^3 run to t = 10 takes 3 minutes on four threads
# ('julia -t 4'), 8 on one.
#
# WHAT IT MEASURES. The largest dissipation rate and its time, and the rate at
# t = 9, against the spectral 0.0127 (four threads, beside other runs):
#
#   run              peak       at t      at t = 9   from 0.0127   steps    time
#   order 2, 32^3    0.00892    rising    0.00866      -31.8%        802     95 s
#   order 4, 32^3    0.01002    8.90      0.01001      -21.2%       1100    154 s
#   order 6, 32^3    0.01093    9.10      0.01092      -14.0%       1270    263 s
#   order 8, 32^3    0.01129    9.10      0.01129      -11.1%       1385    377 s
#   order 6, 64^3    0.01296    8.80      0.01294       +1.9%       2551   1677 s
#   order 8, 64^3    0.01337    8.55      0.01267       -0.2%       2783   2114 s
#
# On 32^3 each order takes the peak further toward the spectral one, and from
# order 4 on to its time; order 2's rate is still rising at t = 10, and in a
# run to t = 20 peaked near 10.75, late as a dissipative scheme's does. On 64^3
# order 6's peak is within 2% of the spectral one, slightly above it, and order
# 8's 5% above it and early, at t = 8.55, though at t = 9 it is on it. 128^3
# was not run. Order 2 is the finite-volume box's run under CellStates, bit for
# bit.
#
# WITH A SUBGRID MODEL. The same run at order 6 with each pointwise model at its
# default constant, the fluid's 'subgrid', and the dynamic one, whose
# coefficient Germano's identity takes from the flow, and the rate at t = 3,
# while the flow is still laminar:
#
#   run                 peak       at t     at t = 3   at t = 9   from 0.0127
#   none, 32^3          0.01093    9.10     0.00111    0.01092      -14.0%
#   Smagorinsky, 32^3   0.01305    5.96     0.00418    0.00869      -31.6%
#   WALE, 32^3          0.01273    7.46     0.00203    0.01058      -16.7%
#   Vreman, 32^3        0.01279    5.81     0.00358    0.00892      -29.8%
#   Sigma, 32^3         0.01261    6.45     0.00371    0.00898      -29.3%
#   dynamic, 32^3       0.01208    8.55     0.00251    0.01036      -18.4%
#   none, 64^3          0.01296    8.80        -       0.01294       +1.9%
#   Smagorinsky, 64^3   0.01188    8.40     0.00202    0.01094      -13.9%
#   WALE, 64^3          0.01241    8.25     0.00136    0.01164       -8.3%
#   Vreman, 64^3        0.01201    8.35     0.00181    0.01115      -12.2%
#   Sigma, 64^3         0.01221    8.35     0.00185    0.01127      -11.2%
#   dynamic, 64^3       0.01259    8.10     0.00150    0.01141      -10.2%
#
# No model improves on the run without one here. Each acts on the smooth vortex
# before it has broken down, where there is nothing below the mesh to stand
# for: on 32^3 the rate at t = 3 is two to four times the run's without, the
# vortex breaks down early, the peak comes at t = 5.8 to 7.5 and by t = 9 the
# flow has decayed past it. On 64^3 the peaks are 4% to 8% low and half a time
# unit early. WALE is the nearest at both spacings and Smagorinsky's the
# furthest, in the order of how much each acts in a laminar strain. That a
# pointwise eddy viscosity dissipates through this transition is the case's
# known result, and what a dynamic coefficient is for. The dynamic model's
# peak on 64^3 is the nearest of every run's, 1% low, but early, at t = 8.10,
# and on 32^3 it acts on the laminar vortex too: in a laminar strain that
# stretches vortices Germano's identity gives a coefficient that refinement
# does not remove, a ratio of the velocity gradient's invariants, and it
# vanishes only where those do, as in a parallel or a two-dimensional flow.
# The default run carries no model.
#
# INCOMPRESSIBLE, UNDER PISO. The same vortex at unit density under PISO,
# 'taylorGreenPISO': central convection with the symmetry-preserving coupling,
# BDF2 at a Courant number of 0.5 and the default solvers, second order, each
# model in the physics (four threads, beside other runs):
#
#   run                 peak       at t     at t = 3   at t = 9   from 0.0127   steps    time
#   none, 32^3          0.01075    8.40     0.00162    0.01039      -18.2%        98     74 s
#   Smagorinsky, 32^3   0.01169    6.40     0.00398    0.00891      -29.8%        86     81 s
#   WALE, 32^3          0.01077    8.69     0.00250    0.01037      -18.3%        92     83 s
#   Vreman, 32^3        0.01119    6.45     0.00361    0.00898      -29.3%        88     81 s
#   Sigma, 32^3         0.01124    6.23     0.00383    0.00864      -31.9%        88     82 s
#   dynamic, 32^3       0.01107    8.23     0.00296    0.01039      -18.2%        90     86 s
#   none, 64^3          0.01039    8.18     0.00120    0.00983      -22.6%       208    736 s
#   Smagorinsky, 64^3   0.01056    7.64     0.00204    0.00960      -24.4%       191    775 s
#   WALE, 64^3          0.01060    7.83     0.00144    0.00957      -24.7%       201    806 s
#   Vreman, 64^3        0.01017    7.75     0.00186    0.00933      -26.5%       193    779 s
#   Sigma, 64^3         0.01022    7.75     0.00190    0.00911      -28.3%       193    783 s
#   dynamic, 64^3       0.01062    8.19     0.00159    0.00971      -23.5%       198    826 s
#
# On 32^3 WALE and the dynamic model hardly act on the laminar vortex and
# follow the run without a model, 18% below the spectral rate at t = 9; the
# other three act on it and peak early, as above. On 64^3 the run without a
# model peaks at 8.18 and is the nearest at t = 9, 23% low: each model lowers
# the rate there, the dynamic model least, and its peak is the nearest in
# value and time, 0.01062 at 8.19. No run reaches the spectral peak: the
# coupling dissipates in proportion to the step, where the order-6 space did
# not.
#
#     OBLIQUE_STUDIES=1 julia -t 4 taylor_green_3D.jl     # orders 2, 4 and 8 and the models on 32^3, both spaces
#     OBLIQUE_STUDIES=all julia -t 4 taylor_green_3D.jl   # and orders 6 and 8 and the models on 64^3
#
# run the study, in about 45 minutes on four threads, and with 64^3 in about
# six hours.

using Oblique
using Printf

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"

const GAMMA = 1.4
const MACH  = 0.1
const GAS   = Oblique.IdealGas(Cp = GAMMA / (GAMMA - 1), gamma = GAMMA)   # R = 1
const P0    = 1 / (GAMMA * MACH^2)
const T0    = P0                                                     # rho0 = 1
const SPECTRAL_PEAK = 0.0127

# The vortex on n^3 cells at the given order, to tEnd, with a subgrid model or
# none: the times and kinetic energies recorded every 0.05, the step count and
# the wall time.
function taylorGreen(n, order; tEnd = 10.0, output = false, subgrid = Oblique.NoSubgrid())
  fluid   = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1 / 1600), Pr = 0.71, subgrid = subgrid)
  physics = Oblique.NavierStokes(dim = 3, thermo = GAS, transport = fluid)
  problem = Oblique.Problem(physics, Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux()))
  scheme  = Oblique.SSPRK3()
  L       = Oblique.layout(physics)

  # A periodic box is built as a one-rank decomposed one: above order 2 the
  # space reads across a periodic side further than the serial box's ghosts.
  grid = Oblique.partitionedGrid(Oblique.CartesianDecomposition([n, n, n], [0.0, 0.0, 0.0], [2pi, 2pi, 2pi];
                                                        nRanks = 1, periodic = (true, true, true),
                                                        haloDepth = Oblique.haloDepth(problem, scheme)), 0)
  own  = Oblique.ownedCells(grid)

  times, energies = Float64[], Float64[]
  record = function (integ, k)
    e = 0.0
    for c in own
      e += 0.5 * sum(abs2, view(integ.U, c, L.irhou)) / integ.U[c, L.irho]
    end
    push!(times, integ.t)
    push!(energies, e / length(own))
  end
  snapshot = function (integ, k)
    nc = integ.grid.nCells
    Oblique.outputVTK(integ.grid, k, "outTaylorGreen3D",
                  [(var = view(integ.U, 1:nc, L.irho), name = "Density"),
                   (var = view(integ.V, 1:nc, L.iP), name = "Pressure")],
                  [(var = view(integ.V, 1:nc, L.iu), name = "Velocity")])
  end
  callbacks = (Oblique.Callback(Oblique.EveryTime(0.05), record),)
  output && (callbacks = (callbacks..., Oblique.Callback(Oblique.EveryTime(5.0), snapshot)))
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(250 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 2.0, endPolicy = Oblique.LandOnEnd()),
                   exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec(),
                   callbacks = callbacks)

  for c = 1:grid.nCells
    x, y, z = Oblique.cellCentroid(grid, c)
    p = P0 + (cos(2x) + cos(2y)) * (cos(2z) + 2) / 16
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, p / T0,
                                   [sin(x) * cos(y) * cos(z), -cos(x) * sin(y) * cos(z), 0.0], T0,
                                   Float64[])
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  return times, energies, integ.step, time() - t0
end

# The vortex incompressible under PISO on n^3 cells, at unit density: central
# convection with the symmetry-preserving coupling, BDF2 at a Courant number of
# 0.5 and the default solvers, with a subgrid model or none. The same record.
function taylorGreenPISO(n; tEnd = 10.0, subgrid = Oblique.NoSubgrid())
  physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1 / 1600,
                                           subgrid = subgrid)
  space   = Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                   velocityCorrection = Oblique.SymmetryPreserving(),
                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.PISO(timeDerivative = Oblique.BDF2())
  grid = Oblique.partitionedGrid(Oblique.CartesianDecomposition([n, n, n], [0.0, 0.0, 0.0], [2pi, 2pi, 2pi];
                                                        nRanks = 1, periodic = (true, true, true),
                                                        haloDepth = Oblique.haloDepth(problem, scheme)), 0)
  own  = Oblique.ownedCells(grid)

  times, energies = Float64[], Float64[]
  record = function (integ, k)
    e = 0.0
    for c in own
      e += 0.5 * (integ.U[c, 1]^2 + integ.U[c, 2]^2 + integ.U[c, 3]^2)
    end
    push!(times, integ.t)
    push!(energies, e / length(own))
  end
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd()),
                   exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec(),
                   callbacks = (Oblique.Callback(Oblique.EveryTime(0.05), record),))
  for c = 1:grid.nCells
    x, y, z = Oblique.cellCentroid(grid, c)
    integ.U[c, 1] = sin(x) * cos(y) * cos(z)
    integ.U[c, 2] = -cos(x) * sin(y) * cos(z)
    integ.U[c, 3] = 0.0
    integ.U[c, 4] = (cos(2x) + cos(2y)) * (cos(2z) + 2) / 16
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  return times, energies, integ.step, time() - t0
end

# The dissipation rate at the recorded times but the two ends.
dissipation(times, energies) =
  (times[2:end-1], [-(energies[i + 1] - energies[i - 1]) / (times[i + 1] - times[i - 1])
                    for i = 2:length(times) - 1])

function report(label, run)
  times, energies, steps, seconds = run
  t, eps = dissipation(times, energies)
  i, i9 = argmax(eps), argmin(abs.(t .- 9))
  peak = i > length(t) - 5 ? @sprintf("rising at t = %5.2f", t[end]) : @sprintf("peak at t = %5.2f", t[i])
  @printf("%-18s %.5f, %s   at t = 9: %.5f (%+.1f%% from %.4f)   %5d steps  %4.0f s\n",
          label, eps[i], peak, eps[i9], 100 * (eps[i9] / SPECTRAL_PEAK - 1), SPECTRAL_PEAK, steps, seconds)
  return t, eps
end

# The subgrid models, each with its default constant, and the dynamic one.
const SUBGRID_MODELS = (("Smagorinsky", Oblique.Smagorinsky()), ("WALE", Oblique.WALE()),
                        ("Vreman", Oblique.Vreman()), ("Sigma", Oblique.Sigma()),
                        ("dynamic", Oblique.DynamicSmagorinsky()))

## The default run: order 6 on 32^3.
curves = Dict{String,Any}()
curves["order 6, 32^3"] = report("order 6, 32^3", taylorGreen(32, 6; output = true))

## The study: the order on 32^3, the subgrid models at order 6, and the mesh.
if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  for order in (2, 4, 8)
    label = "order $order, 32^3"
    curves[label] = report(label, taylorGreen(32, order))
  end
  for (name, subgrid) in SUBGRID_MODELS
    label = "$name, 32^3"
    curves[label] = report(label, taylorGreen(32, 6; subgrid = subgrid))
  end
  for (name, subgrid) in (("none", Oblique.NoSubgrid()), SUBGRID_MODELS...)
    label = "PISO, $name, 32^3"
    curves[label] = report(label, taylorGreenPISO(32; subgrid = subgrid))
  end
  if FINEST
    for order in (6, 8)
      label = "order $order, 64^3"
      curves[label] = report(label, taylorGreen(64, order))
    end
    for (name, subgrid) in SUBGRID_MODELS
      label = "$name, 64^3"
      curves[label] = report(label, taylorGreen(64, 6; subgrid = subgrid))
    end
    for (name, subgrid) in (("none", Oblique.NoSubgrid()), SUBGRID_MODELS...)
      label = "PISO, $name, 64^3"
      curves[label] = report(label, taylorGreenPISO(64; subgrid = subgrid))
    end
  else
    println("(64^3 is skipped; OBLIQUE_STUDIES=all runs it)")
  end
end

##
using Plots

p = plot(xlabel = "t", ylabel = "-dE_k/dt", legend = :topleft, xlims = (0, 10))
for (label, (t, eps)) in sort(collect(curves); by = first)
  plot!(p, t, eps, label = label, lw = 2)
end
scatter!(p, [9.0], [SPECTRAL_PEAK], label = "spectral DNS, peak", color = :black, ms = 5)
p
