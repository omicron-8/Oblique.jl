# Decaying isotropic turbulence: Comte-Bellot and Corrsin's grid turbulence
# (1971), the standard case a subgrid model is judged on without walls. Behind
# a grid of mesh M = 5.08 cm in a stream of U0 = 10 m/s, M U0 / nu = 34000,
# they measured the three-dimensional energy spectrum at tU0/M = 42, 98 and 171;
# a periodic box moving with the stream decays as the turbulence there does.
#
# THE CASE. In the units of the large-eddy literature, the length 11 M / (2 pi)
# and the velocity sqrt(3/2) u'(42) = 27.19 cm/s, the box of 11 M is [0, 2 pi]^3,
# periodic on every side, nu = 6.18e-4, and the stations fall at t = 0, 0.870
# and 2.003. Their Table 3 is read as a power law between its points at the
# box's shells k = 1, 2, ... The meshes are 32^3 and 64^3, holding 58% and 77%
# of the first station's energy.
#
# THE START, one field for every run. A random field of the first station's
# spectrum to k = 32 ('TurbulentVelocity') runs on 64^3 under PISO without a
# model for 0.5, every shell to k = 32 rescaled to the spectrum after each 0.1
# and the shells beyond cleared ('rescaleSpectrum!'): its phases take the
# flow's structure, the velocity derivative's skewness going from 0 to -0.20,
# which a random field's lack. 32^3 takes the field's modes to k = 16
# ('FourierField'), rescaled again. A k-equation starts from the energy the
# spectrum puts above the cutoff, uniform. A compressible run takes PISO's
# pressure, its density isentropic, at Mach 0.1 on the velocity scale.
#
# THE RUNS. Under PISO, 'Central' convection with the symmetry-preserving
# coupling, BDF2 at a Courant number of 0.5 and the default solvers; on the
# finite-difference space at order 6, KEEP's flux and SSPRK3 at a CFL number of
# 2. Each subgrid model at its default constants, Smagorinsky's swept over its
# constant, the dynamic model with its coefficient averaged along the pathlines
# too ('LagrangianAverage'), its two averages convected upwind under PISO, and
# none.
#
# WHAT IT MEASURES. The spectrum at the two later stations against the table at
# the box's shells, read as the mean of |ln(E / E_exp)| over the shells from 4
# to N/2, which tells the models apart; the box's three largest shells differ
# from the experiment's alike in every run. At tU0/M = 98 and 171:
#
#   run                   PISO, 32^3   PISO, 64^3   order 6, 32^3   order 6, 64^3
#   none                  0.80, 1.05   0.71, 0.93     0.87, 1.29      0.80, 1.01
#   Smagorinsky, 0.10     0.65, 0.78   0.48, 0.58     0.47, 0.51      0.20, 0.22
#   Smagorinsky, 0.125    0.57, 0.66   0.37, 0.41     0.29, 0.26      0.05, 0.18
#   Smagorinsky, 0.15     0.48, 0.52   0.24, 0.23     0.11, 0.08      0.23, 0.34
#   Smagorinsky, 0.17     0.39, 0.55   0.13, 0.11     0.08, 0.23      0.39, 0.51
#   Smagorinsky, 0.20     0.26, 0.21   0.13, 0.24     0.30, 0.51      0.64, 0.76
#   WALE                  0.58, 0.69   0.40, 0.45     0.37, 0.33      0.11, 0.10
#   Vreman                0.42, 0.42   0.17, 0.14     0.04, 0.16      0.31, 0.41
#   Sigma                 0.42, 0.43   0.17, 0.14     0.04, 0.16      0.32, 0.41
#   dynamic Smagorinsky   0.25, 0.21   0.09, 0.08     0.39, 0.35      0.10, 0.12
#   dynamic, Lagrangian   0.20, 0.18   0.08, 0.09     0.31, 0.20      0.04, 0.17
#   k-equation            0.13, 0.16   0.22, 0.24     0.29, 0.50      0.51, 0.61
#   dynamic k-equation    0.17, 0.34   0.31, 0.42     0.36, 0.32      0.13, 0.12
#
# The dynamic model's mean Cs is 0.20 and 0.18 under PISO and 0.11 at order 6
# on both meshes, and averaged along the pathlines 0.20, 0.18 and 0.13. Each run also prints the spectrum at the cutoff against the
# experiment's at the last station, 6.6 to 12.7 times it without a model.
#
# Without a model the energy piles up at the cutoff, five to thirteen times the
# experiment's at the last station. Under PISO the second-order gradient sees
# little of the shortest waves, so a model of the strain acts too little there
# and Smagorinsky's needs Cs = 0.2 on 32^3 and 0.17 on 64^3; the k-equation,
# whose eddy viscosity reads no strain, and the dynamic model, whose
# coefficient Germano's identity takes at about that, are the nearest. At order
# 6 Smagorinsky's best constant falls from 0.15 on 32^3 to 0.125 on 64^3, the
# mesh reaching the dissipation range at the last station, and the nearest
# model with it: Vreman's and the Sigma model on 32^3, WALE and the dynamic
# model on 64^3. No model is the nearest everywhere. Averaged along the
# pathlines the dynamic model is nearer the experiment on 32^3 in both spaces,
# and alike on 64^3.
#
# The default run develops the start and runs 32^3 under PISO without a model
# and with the dynamic one, in about five minutes on four threads
# ('julia -t 4'), most of it the start;
#
#     OBLIQUE_STUDIES=1 julia -t 4 isotropic_turbulence_3D.jl     # every run on 32^3
#     OBLIQUE_STUDIES=all julia -t 4 isotropic_turbulence_3D.jl   # and on 64^3
#
# run the study, in about 20 minutes, and with 64^3 in about four hours. A PISO
# run's step is shortened to land on each station, and the step after it, which
# BDF2 cannot take from one so much shorter, is taken by backward Euler and says
# so.

using Oblique
using Printf, Statistics

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"

# Comte-Bellot & Corrsin (1971), Table 3: E(k) in cm^3/s^2 at k in cm^-1, at
# tU0/M = 42, 98 and 171, the gaps where they give none.
const CBC_K = [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.00, 1.50, 2.00, 2.50, 3.00, 4.00, 6.00,
               8.00, 10.00, 12.50, 15.00, 17.50, 20.00]
const CBC_E = (
  [NaN, 129, 230, 322, 435, 457, 380, 270, 168, 120, 89.0, 70.3, 47.0, 24.7, 12.6, 7.42, 3.96, 2.33, 1.34, 0.80],
  [NaN, 106, 196, 195, 202, 168, 127, 79.2, 47.8, 34.6, 28.6, 23.1, 14.3, 5.95, 2.23, 0.900, 0.363, 0.162, 0.0660, 0.0330],
  [49.7, 92.0, 120, 125, 98.0, 81.5, 60.2, 39.4, 24.1, 16.5, 12.5, 9.12, 5.62, 1.69, 0.520, 0.161, 0.0520, 0.0141, NaN, NaN])
const M_GRID   = 5.08                         # cm
const U0       = 1000.0                       # cm/s
const L_REF    = 11 * M_GRID / (2pi)          # cm: the box is 2 pi
const U_REF    = sqrt(1.5) * 22.2             # cm/s
const NU       = M_GRID * U0 / 34000 / (U_REF * L_REF)
const STATIONS = (42, 98, 171)
const T_STATION = [(s - 42) * M_GRID / U0 * U_REF / L_REF for s in STATIONS]

# The table at a station as a function of the wavenumber in the box's units,
# a power law between its points, the end segments extended.
function measured(station)
  j  = findfirst(==(station), STATIONS)
  ok = .!isnan.(CBC_E[j])
  k  = CBC_K[ok] .* L_REF
  E  = CBC_E[j][ok] ./ (U_REF^2 * L_REF)
  return function (kk)
    i = clamp(searchsortedlast(k, kk), 1, length(k) - 1)
    a = log(E[i + 1] / E[i]) / log(k[i + 1] / k[i])
    return E[i] * (kk / k[i])^a
  end
end
const E42 = measured(42)

# The energy above the wavenumber k0, the last segment's power law to infinity.
function energyAbove(Ef, k0; kend = 20.0 * L_REF)
  ks = exp.(range(log(k0), log(kend), length = 4001))
  s  = sum((ks[i + 1] - ks[i]) * (Ef(ks[i]) + Ef(ks[i + 1])) / 2 for i = 1:length(ks) - 1)
  a  = log(Ef(kend) / Ef(0.9 * kend)) / log(1 / 0.9)
  return s + Ef(kend) * kend / (-a - 1)
end

const GAMMA = 1.4
const MACH  = 0.1
const GAS   = Oblique.IdealGas(Cp = GAMMA / (GAMMA - 1), gamma = GAMMA)     # R = 1
const P0    = 1 / (GAMMA * MACH^2)

const MODELS = (("none", Oblique.NoSubgrid()),
                ("Smagorinsky, 0.10", Oblique.Smagorinsky(Cs = 0.10)),
                ("Smagorinsky, 0.125", Oblique.Smagorinsky(Cs = 0.125)),
                ("Smagorinsky, 0.15", Oblique.Smagorinsky(Cs = 0.15)),
                ("Smagorinsky, 0.17", Oblique.Smagorinsky(Cs = 0.17)),
                ("Smagorinsky, 0.20", Oblique.Smagorinsky(Cs = 0.20)),
                ("WALE", Oblique.WALE()), ("Vreman", Oblique.Vreman()), ("Sigma", Oblique.Sigma()),
                ("dynamic Smagorinsky", Oblique.DynamicSmagorinsky()),
                ("dynamic, Lagrangian", Oblique.DynamicSmagorinsky(average = Oblique.LagrangianAverage())),
                ("k-equation", Oblique.KEquation()), ("dynamic k-equation", Oblique.DynamicKEquation()))

# The Lagrangian average's scalars are convected upwind, as in the channel.
lagrangian(subgrid) = subgrid isa Oblique.DynamicSmagorinsky && subgrid.average isa Oblique.LagrangianAverage

execBackend() = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

pisoProblem(subgrid) = Oblique.Problem(
  Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = NU, subgrid = subgrid),
  Oblique.PressureVelocityFV(convection = Oblique.Central(),
                         scalarConvection = lagrangian(subgrid) ? Oblique.Upwind() : Oblique.Central(),
                         velocityCorrection = Oblique.SymmetryPreserving(),
                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# The periodic box of N^3 cells for a problem and scheme, built as a one-rank
# decomposed box so it reaches across its periodic sides through its halo.
periodicBox(N, problem, scheme) =
  Oblique.partitionedGrid(Oblique.CartesianDecomposition([N, N, N], [0.0, 0.0, 0.0], [2pi, 2pi, 2pi]; nRanks = 1,
                                                 periodic = (true, true, true),
                                                 haloDepth = Oblique.haloDepth(problem, scheme)), 0)

# A cell's place on the box of N cells a side, by global index, and a state's
# owned rows as an N^3 array of four columns, the velocity and the pressure,
# which every run's grid reads by place whatever its halo.
cellIndex(grid, c, N) = CartesianIndex(ntuple(d -> round(Int, Oblique.cellCentroid(grid, c)[d] / (2pi / N) + 0.5), 3))
function byPlace(grid, U, N)
  A = zeros(N, N, N, 4)
  for c in Oblique.ownedCells(grid)
    A[cellIndex(grid, c, N), :] .= U[c, 1:4]
  end
  return A
end

# --- The start. ----------------------------------------------------------------
# The velocity and pressure on N^3, developed under PISO: a run of each
# interval from the last state, rescaled after each.
function developedStart(N; tdev = 0.5, interval = 0.1)
  problem = pisoProblem(Oblique.NoSubgrid())
  scheme  = Oblique.PISO(timeDerivative = Oblique.BDF2())
  grid    = periodicBox(N, problem, scheme)
  field   = Oblique.TurbulentVelocity(E42; lengths = (2pi, 2pi, 2pi), kmax = N ÷ 2)
  U = zeros(grid.nCells, 4)
  cells = collect(1:grid.nCells)
  Threads.@threads for c in cells
    U[c, 1:3] .= field(Oblique.cellCentroid(grid, c))
  end
  for cycle = 0:round(Int, tdev / interval)
    Oblique.rescaleSpectrum!(grid, view(U, :, 1:3), E42; kmax = N ÷ 2)
    cycle == round(Int, tdev / interval) && break
    integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(70 * max(grid.nCells, grid.nFaces)),
                     exec = execBackend(), control = Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd()))
    copyto!(integ.U, U)
    Oblique.sync!(integ)
    Oblique.solve!(integ, interval)
    U .= integ.U
  end
  return grid, U
end

# The start on a coarser box, the developed field's modes it holds, rescaled.
function coarserStart(grid, U, N)
  field  = Oblique.FourierField(grid, U; kmax = N ÷ 2)
  coarse = periodicBox(N, pisoProblem(Oblique.NoSubgrid()), Oblique.PISO())
  V = zeros(coarse.nCells, 4)
  cells = collect(1:coarse.nCells)
  Threads.@threads for c in cells
    V[c, :] .= field(Oblique.cellCentroid(coarse, c))
  end
  Oblique.rescaleSpectrum!(coarse, view(V, :, 1:3), E42; kmax = N ÷ 2)
  return coarse, V
end

# --- A run. ---------------------------------------------------------------------
# One space, 'piso' or 'order 6', on the start's mesh with a subgrid model: the
# spectra at the three stations, the steps and the wall time, and for a dynamic
# model its mean coefficient over the run.
function decay(space, start, subgrid)
  N   = size(start, 1)
  isk = subgrid isa Union{Oblique.KEquation,Oblique.DynamicKEquation}
  k0  = isk ? energyAbove(E42, N ÷ 2 + 0.5) : 0.0
  if space == "piso"
    problem = pisoProblem(subgrid)
    scheme  = Oblique.PISO(timeDerivative = Oblique.BDF2())
    control = Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd())
  else
    fluid   = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(NU), Pr = 0.71, subgrid = subgrid)
    problem = Oblique.Problem(Oblique.NavierStokes(dim = 3, thermo = GAS, transport = fluid),
                          Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()))
    scheme  = Oblique.SSPRK3()
    control = Oblique.StepControl(cfl = 2.0, endPolicy = Oblique.LandOnEnd())
  end
  grid = periodicBox(N, problem, scheme)
  L    = Oblique.layout(problem.physics)
  own  = Oblique.ownedCells(grid)
  coefficients = Float64[]
  record = (integ, n) -> push!(coefficients, mean(clamp.(Oblique.dynamicCoefficient(integ)[own, 1], 0.0,
                                                         subgrid.CsMax^2)))
  callbacks = subgrid isa Oblique.DynamicSmagorinsky ? (Oblique.Callback(Oblique.EveryTime(0.1), record),) : ()
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(70 * max(grid.nCells, grid.nFaces)),
                   control = control, exec = execBackend(), callbacks = callbacks)
  for c in own
    i = cellIndex(grid, c, N)
    u, p = start[i, 1:3], start[i, 4]
    if space == "piso"
      integ.U[c, 1:3] .= u
      integ.U[c, 4] = p
      integ.U[c, L.iK] .= isk ? k0 : 0.0
    else
      P   = P0 + p
      rho = (P / P0)^(1 / GAMMA)
      K   = isk ? [k0] : zeros(length(L.iK))
      Oblique.setConservedFromPrimitive!(problem.physics, integ.U, c, rho, u, P / rho, Float64[]; K = K)
    end
  end
  Oblique.sync!(integ)
  velocity(integ) = space == "piso" ? view(integ.U, :, 1:3) : view(integ.V, :, L.iu)
  spectra = [Oblique.energySpectrum(grid, velocity(integ)).E]
  t0 = time()
  for ts in T_STATION[2:3]
    Oblique.solve!(integ, ts)
    push!(spectra, Oblique.energySpectrum(grid, velocity(integ)).E)
  end
  return (; spectra, steps = integ.step, seconds = time() - t0,
          Cs = isempty(coefficients) ? NaN : sqrt(mean(coefficients)))
end

# The mean of |ln(E / E_exp)| over the shells from 4 to N/2 at a station.
function logError(E, station, N)
  Ec = measured(station)
  return mean(abs(log(E[s] / Ec(s))) for s = 4:N ÷ 2)
end

function report(label, run, N)
  e98, e171 = logError(run.spectra[2], 98, N), logError(run.spectra[3], 171, N)
  cutoff = run.spectra[3][N ÷ 2] / measured(171)(N ÷ 2)
  @printf("%-34s %.2f, %.2f   at the cutoff at 171: %5.2f%s   %4d steps %5.0f s\n", label, e98, e171,
          cutoff, isnan(run.Cs) ? "" : @sprintf("   mean Cs %.3f", run.Cs), run.steps, run.seconds)
  flush(stdout)
  return run
end

## The start, developed on 64^3, and on 32^3 its modes.
t0 = time()
fineGrid, fineU     = developedStart(64)
coarseGrid, coarseU = coarserStart(fineGrid, fineU, 32)
fine, coarse = byPlace(fineGrid, fineU, 64), byPlace(coarseGrid, coarseU, 32)
resolved(grid, U) = sum(Oblique.energySpectrum(grid, view(U, :, 1:3)).E)
@printf("the start: energy %.4f on 64^3 and %.4f on 32^3, the spectrum's %.4f in all; %.0f s\n",
        resolved(fineGrid, fineU), resolved(coarseGrid, coarseU), energyAbove(E42, 0.5), time() - t0)

## The default run: 32^3 under PISO without a model and with the dynamic one.
runs = Dict{String,Any}()
for (name, subgrid) in (MODELS[1], MODELS[10])
  label = "PISO, $name, 32^3"
  runs[label] = report(label, decay("piso", coarse, subgrid), 32)
end

## The study: every model under both spaces on 32^3, and on 64^3.
if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  meshes = FINEST ? ((32, coarse), (64, fine)) : ((32, coarse),)
  for (N, start) in meshes, (space, title) in (("piso", "PISO"), ("order 6", "order 6")),
      (name, subgrid) in MODELS
    label = "$title, $name, $(N)^3"
    haskey(runs, label) && continue
    runs[label] = report(label, decay(space, start, subgrid), N)
  end
  FINEST || println("(64^3 is skipped; OBLIQUE_STUDIES=all runs it)")
end

##
using Plots

N = 32
ks = 1:N ÷ 2
p = plot(xscale = :log10, yscale = :log10, xlabel = "k", ylabel = "E(k)", legend = :bottomleft)
for st in STATIONS[2:3]
  plot!(p, ks, measured(st).(ks), label = "Comte-Bellot & Corrsin, $st", color = :black, ls = :dash)
end
for (label, run) in sort(collect(runs); by = first)
  endswith(label, "32^3") && plot!(p, ks, run.spectra[3][ks], label = label)
end
p
