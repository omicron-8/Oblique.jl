# The turbulent channel at Re_tau 180 and 395: the flow between two walls a
# subgrid model is judged on beside isotropic turbulence, against the direct
# numerical simulation of Moser, Kim & Mansour (1999).
#
# THE CASE. Walls at y = -1 and 1, periodic along x and z, at unit density,
# driven by a uniform force of 1 along x ('UniformForce'), the mean pressure
# gradient a channel between periodic ends needs; the walls' shear balances it,
# so u_tau = 1 in the half height's units and Re_tau = 1/nu, 178.12 and 392.24,
# the DNS's own. The box is 2 pi x 2 x pi at 180 and pi x 2 x pi/2 at 395.
#
# THE MESH. A graded box, 'grading = (1, g, 1)', g the tanh stretching whose
# first cell is one wall unit high: 32 x 48 x 32 at 180 (Delta x+ 35, Delta z+
# 17.5, Delta y+ 16 at the centre), 48^3 (23, 12, 16) and 32 x 64 x 32 at 395
# (38.5, 19, 30).
#
# THE RUN. PISO with 'Central' convection, the symmetry-preserving coupling,
# BDF2 and the default solvers, at a Courant number of 0.5 by the faces'
# measure, 'FaceCourant': the isotropic one takes the wall cells' one wall unit
# against the speed along them, a step five to nine times shorter. Each subgrid
# model at its default constants, Smagorinsky's at 0.10 too, the Sigma model
# with the largest spacing for its width too, the dynamic model with its
# coefficient averaged along the pathlines too ('LagrangianAverage'), its two
# averages convected upwind, and none.
#
# THE START. Reichardt's profile with the streaks and spanwise waves of de
# Villiers' perturbation and a random field of 'TurbulentVelocity' damped
# toward the walls, run without a model to t = 35 h/u_tau: the flow turns
# turbulent within six units and its bulk velocity, which rises past the
# turbulent one while the walls' shear is low, settles over about ten more.
# Every run starts from that state, runs 20 units for its own bulk velocity to
# settle, and averages 15 more: the plane means of u, v, w, their products and
# the eddy viscosity every 10 steps, both halves folded, and the walls' shear.
#
# WHAT IT MEASURES. The bulk velocity against the DNS's, the mean velocity in
# wall units at y+ 10, 30 and 100, the peaks of u', v', w' and of the resolved
# shear -u'v', the modelled shear nu_t dU/dy at the resolved shear's peak, and
# nu_t / nu at y+ 5:
#
#   run                   Ub              U+ at y+ 10, 30, 100   u'    v'    w'    -u'v'  modelled nu_t/nu
#   DNS, Re_tau 180       15.68            8.52, 13.87, 17.15    2.66  0.84  1.09  0.723
#   none                  16.21  +3.4%     +1.9,  +3.4,  +3.6%   2.97  0.76  1.04  0.699
#   Smagorinsky, 0.17     14.23  -9.2%    -46.7, -24.7,  -4.0%   2.46  0.60  0.70  0.511   0.091   1.29
#   Smagorinsky, 0.10     15.27  -2.6%    -30.2,  -9.5,  +0.1%   2.54  0.65  0.79  0.590   0.048   0.61
#   WALE                  16.83  +7.3%     +3.4,  +8.1,  +7.7%   3.15  0.71  0.95  0.685   0.020   0.001
#   Vreman                17.87 +14.0%     -0.3, +13.2, +15.2%   3.15  0.66  0.82  0.614   0.061   0.083
#   Sigma                 17.18  +9.6%     +3.5, +10.1, +10.1%   3.17  0.68  0.89  0.659   0.028   0.002
#   Sigma, MaxSpacing     18.28 +16.6%     +5.1, +18.0, +17.3%   3.34  0.63  0.80  0.609   0.099   0.009
#   dynamic Smagorinsky   16.84  +7.4%     +1.9,  +7.9,  +7.9%   3.10  0.69  0.91  0.648   0.019   0.008
#   dynamic, Lagrangian   16.75  +6.8%     +2.3,  +6.6,  +7.2%   3.07  0.70  0.94  0.664   0.015   0.009
#   k-equation            14.22  -9.3%    -43.1, -22.9,  -4.8%   2.41  0.59  0.71  0.490   0.086   1.14
#   dynamic k-equation    16.73  +6.7%     +2.2,  +7.5,  +7.1%   3.13  0.71  0.92  0.658   0.020   0.004
#   none, 48^3            15.74  +0.4%     +0.1,  +0.7,  +0.4%   2.76  0.80  1.01  0.700
#   WALE, 48^3            16.11  +2.7%     +1.3,  +3.6,  +2.8%   2.80  0.78  1.00  0.695   0.016   0.001
#   Sigma, 48^3           16.38  +4.4%     +1.9,  +4.4,  +4.6%   2.82  0.75  0.99  0.683   0.026   0.003
#   DNS, Re_tau 395       17.55            8.44, 13.49, 16.53    2.74  1.00  1.29  0.837
#   none, 395             17.84  +1.7%     +2.6,  +3.5,  +3.0%   3.12  0.92  1.22  0.817
#   WALE, 395             18.30  +4.3%     +3.0,  +6.4,  +6.3%   3.23  0.88  1.12  0.803   0.017   0.001
#   Sigma, 395            18.60  +6.0%     +3.8,  +9.3,  +8.9%   3.27  0.86  1.11  0.782   0.028   0.003
#
# The DNS's peaks of u', v', w' and -u'v' lie at y+ 15, 52, 35 and 30 at 180 and
# 14, 69, 40 and 42 at 395. No model improves on the run without one. On
# 32 x 48 x 32 it is 3.4% fast in the bulk, its cross-stream peaks 10% and 5%
# low; each model that vanishes at the wall lowers v', w' and the resolved
# shear by more than its modelled shear gives back, so the mean profile
# steepens above the buffer layer, 6.7% to 14% in the bulk, the Sigma model
# with the cell's largest spacing for its width the furthest. On 48^3, Delta x+
# 23, the run without a model is the DNS's to within its average, a coarse DNS,
# and WALE and the Sigma model come nearer it with the mesh, 2.7% and 4.4%; at
# Re_tau 395 the same, 1.7%, 4.3% and 6.0%. Smagorinsky's model without wall
# damping, which Oblique does not build, puts an eddy viscosity of the molecular
# one's size at the first cell and is 47% low at y+ 10, its near-wall peaks
# moved out to y+ 38 to 123; the constant k-equation fails alike, and at
# Cs = 0.10 the bulk is near the DNS's with the wall's profile still 30% low.
# The dynamic coefficient is below zero, clipped, in 31% of the samples under
# the filter's average; averaged along the pathlines it is held at zero in 7%,
# 18% with its averages convected centrally, and the statistics hardly move.
# The walls' mean shear is the force's to 1.3% over every average but
# Smagorinsky's, 3.6%.
#
# 'channel_wallmodel_3D.jl' runs the channel with a wall model, its walls'
# shear from the law of the wall at a first cell tens of wall units out, at
# Re_tau 395 to 5200 on a uniform box.
#
# The default run starts the channel on 32 x 48 x 32 at Re_tau 180 and runs to
# t = 3, where the streaks are breaking down, in about five minutes on four
# threads ('julia -t 4');
#
#     OBLIQUE_STUDIES=1 julia -t 4 channel_3D.jl     # every model on 32 x 48 x 32
#     OBLIQUE_STUDIES=all julia -t 4 channel_3D.jl   # and none, WALE and Sigma on 48^3 and at Re_tau 395
#     OBLIQUE_STUDIES=1 OBLIQUE_ROW=2 julia -t 16 channel_3D.jl   # one case, 1 to 3 in that order
#
# run the study, about eighteen hours on four threads, and the finer rows about
# forty more. 'OBLIQUE_ROW' runs one case alone, its start included, as a job
# array on a cluster runs them.

using Oblique
using Printf, Statistics

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"

# The DNS (Moser, Kim & Mansour 1999): the bulk and centre velocities, U+ at
# y+ 10, 30 and 100, and the peaks of u', v', w' and -u'v' with their y+.
const DNS = Dict(
  180 => (Re = 178.12, Ub = 15.679, Uc = 18.30, Uplus = (8.522, 13.868, 17.147),
          peaks = ((2.658, 15.3), (0.836, 52.2), (1.087, 35.1), (0.723, 30.0)), box = (2, 1)),
  395 => (Re = 392.24, Ub = 17.545, Uc = 20.13, Uplus = (8.440, 13.493, 16.534),
          peaks = ((2.739, 14.2), (0.997, 68.8), (1.289, 39.7), (0.837, 41.9)), box = (1, 0.5)))

const MODELS = (("none", Oblique.NoSubgrid()),
                ("Smagorinsky, 0.17", Oblique.Smagorinsky()), ("Smagorinsky, 0.10", Oblique.Smagorinsky(Cs = 0.10)),
                ("WALE", Oblique.WALE()), ("Vreman", Oblique.Vreman()), ("Sigma", Oblique.Sigma()),
                ("Sigma, MaxSpacing", Oblique.Sigma(filter = Oblique.MaxSpacing())),
                ("dynamic Smagorinsky", Oblique.DynamicSmagorinsky()),
                ("dynamic, Lagrangian", Oblique.DynamicSmagorinsky(average = Oblique.LagrangianAverage())),
                ("k-equation", Oblique.KEquation()), ("dynamic k-equation", Oblique.DynamicKEquation()))

# The Lagrangian average's scalars are convected upwind: held at zero in 7% of
# the samples, where central convection leaves 18%.
lagrangian(subgrid) = subgrid isa Oblique.DynamicSmagorinsky && subgrid.average isa Oblique.LagrangianAverage

execBackend() = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

# The tanh grading of [0, 1] whose first cell, of ny across the height 2, is h1.
function gradingParameter(ny, h1)
  f(g) = (1 + tanh(g * (2 / ny - 1)) / tanh(g)) - h1
  lo, hi = 1.0e-3, 10.0
  for _ = 1:200
    m = (lo + hi) / 2
    f(m) > 0 ? (lo = m) : (hi = m)
  end
  return (lo + hi) / 2
end

# The case: its Reynolds number, box and mesh, the grid, and each owned cell's
# level of y.
function channelCase(Re, N)
  dns  = DNS[Re]
  L    = (dns.box[1] * pi, 2.0, dns.box[2] * pi)
  g    = gradingParameter(N[2], 1 / dns.Re)
  yGrading(s) = (1 + tanh(g * (2s - 1)) / tanh(g)) / 2
  return (; dns, N, L, yGrading)
end

function channelProblem(case, subgrid)
  physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1 / case.dns.Re,
                                           subgrid = subgrid, force = Oblique.UniformForce((1.0, 0.0, 0.0)))
  space = Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                 scalarConvection = lagrangian(subgrid) ? Oblique.Upwind() : Oblique.Central(),
                                 velocityCorrection = Oblique.SymmetryPreserving(),
                                 gradient = Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                                 courant = Oblique.FaceCourant())
  return Oblique.Problem(physics, space)
end
const SCHEME = Oblique.PISO(timeDerivative = Oblique.BDF2())

function channelGrid(case, problem)
  dec = Oblique.CartesianDecomposition(collect(case.N), [0.0, -1.0, 0.0], [case.L[1], 1.0, case.L[3]];
                                   nRanks = 1, periodic = (true, false, true),
                                   grading = (1, case.yGrading, 1),
                                   haloDepth = Oblique.haloDepth(problem, SCHEME))
  grid = Oblique.partitionedGrid(dec, 0)
  for side in (:bottom, :top)
    Oblique.setBC!(grid, side, Oblique.NoSlipWall())
  end
  return grid
end

# A cell's place in the box by global index, along x and z by its spacing and
# along y by its level.
function places(case, grid)
  own  = Oblique.ownedCells(grid)
  ys   = sort(unique(round(Oblique.cellCentroid(grid, c)[2], digits = 12) for c in own))
  jOf  = Dict(y => j for (j, y) in enumerate(ys))
  hx, hz = case.L[1] / case.N[1], case.L[3] / case.N[3]
  place(c) = (x = Oblique.cellCentroid(grid, c);
              CartesianIndex(round(Int, x[1] / hx + 0.5), jOf[round(x[2], digits = 12)], round(Int, x[3] / hz + 0.5)))
  return own, ys, [place(c) for c in own]
end

# Reichardt's profile in wall units, with the streaks and spanwise waves of de
# Villiers' perturbation, which take a channel from laminar to turbulent.
reichardt(yp) = log(1 + 0.4 * yp) / 0.4 + 7.8 * (1 - exp(-yp / 11) - yp / 11 * exp(-yp / 3))
function startVelocity(x, Re)
  yp = (1 - abs(x[2])) * Re
  xp, zp = x[1] * Re, x[3] * Re
  u = reichardt(yp) + 2.0 * cos(2pi / 500 * zp) * yp / 30 * exp(-0.00055 * yp^2 + 0.5)
  w = 0.08 * sin(2pi / 200 * xp) * yp * exp(-0.00055 * yp^2)
  return (u, 0.0, w)
end

# --- A run. ---------------------------------------------------------------------
# The channel with a subgrid model from 'start', the velocity and pressure by
# place (or from the profile when it is 'nothing'), to 'tEnd', its statistics
# taken from 'tAverage' on; its last state by place beside them.
function channel(case, subgrid; start = nothing, tAverage = Inf, tEnd, report = 1.0)
  problem = channelProblem(case, subgrid)
  grid    = channelGrid(case, problem)
  L       = Oblique.layout(problem.physics)
  own, ys, place = places(case, grid)
  NY  = case.N[2]
  isk = subgrid isa Union{Oblique.KEquation,Oblique.DynamicKEquation}

  # Time averages of the velocity, its products and (with a subgrid model) the
  # eddy viscosity, accumulated in the run's storage every 10 steps once
  # averaging, and plane-averaged once at the end; the walls' shear beside it.
  avgFields = subgrid isa Oblique.NoSubgrid ? [Oblique.VelocityField()] :
                                              [Oblique.VelocityField(), Oblique.EddyViscosityField()]
  avg = Oblique.RunningAverage(avgFields;
                               products = [(Oblique.VelocityField(), Oblique.VelocityField())],
                               start = tAverage, every = 10)
  samples = Ref(0); shear = Ref(0.0)
  wallShear(integ) = (Oblique.surfaceLoads(integ, :bottom).force[1] + Oblique.surfaceLoads(integ, :top).force[1]) /
                     (2 * case.L[1] * case.L[3])
  sampleShear = function (integ, n)
    integ.t >= tAverage || return
    samples[] += 1
    shear[] += wallShear(integ)
  end
  bulk(integ) = sum(integ.U[c, 1] * Oblique.cellVolume(grid, c) for c in own) / (2 * case.L[1] * case.L[3])
  progress = function (integ, n)
    @printf("  t %6.2f  step %6d  dt %.2e  Ub %.3f  tau_w %.4f\n", integ.t, integ.step, integ.dt, bulk(integ),
            wallShear(integ))
    flush(stdout)
  end
  integ = Oblique.init(problem, SCHEME, grid; ws = Oblique.Workspace(90 * max(grid.nCells, grid.nFaces)),
                   exec = execBackend(), control = Oblique.StepControl(cfl = 0.5),
                   callbacks = (avg, Oblique.Callback(Oblique.EveryStep(10), sampleShear),
                                Oblique.Callback(Oblique.EveryTime(report), progress)))
  if start === nothing
    noise = Oblique.TurbulentVelocity(k -> k^4 * exp(-2 * (k / 8)^2) * 1.0e-4; lengths = case.L, kmax = 12, seed = 3)
    for c in own
      x = Oblique.cellCentroid(grid, c)
      u, n = startVelocity(x, case.dns.Re), noise(x)
      damp = 1 - x[2]^2
      integ.U[c, 1:3] .= (u[1] + damp * n[1], u[2] + damp * n[2], u[3] + damp * n[3])
      integ.U[c, 4] = 0.0
      integ.U[c, L.iK] .= isk ? 0.5 * damp : 0.0
    end
  else
    for (k, c) in enumerate(own)
      integ.U[c, 1:4] .= start[place[k], :]
      integ.U[c, L.iK] .= isk ? 0.5 * (1 - Oblique.cellCentroid(grid, c)[2]^2) : 0.0
    end
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  last = zeros(case.N..., 4)
  for (k, c) in enumerate(own)
    last[place[k], :] .= integ.U[c, 1:4]
  end
  plane = zeros(NY, 8)
  if avg.weight > 0
    # <u>, and <uu>, <uv>, <uw>, <vv>, <vw>, <ww>: the upper triangle of u with itself.
    mU  = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.VelocityField()))
    mUU = Oblique.evaluateField(integ, Oblique.ProductMeanField(avg, Oblique.VelocityField(), Oblique.VelocityField()))
    mE  = subgrid isa Oblique.NoSubgrid ? nothing :
          Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.EddyViscosityField()))
    ncol = case.N[1] * case.N[3]
    for (k, c) in enumerate(own)
      j = place[k][2]
      plane[j, 1] += mU[c, 1]; plane[j, 2] += mU[c, 2]; plane[j, 3] += mU[c, 3]
      plane[j, 4] += mUU[c, 1]; plane[j, 5] += mUU[c, 4]; plane[j, 6] += mUU[c, 6]
      plane[j, 7] += mUU[c, 2]
      mE === nothing || (plane[j, 8] += mE[c])
    end
    plane ./= ncol
  end
  return (; case, ys, mean = plane, samples = samples[],
          tau = shear[] / max(samples[], 1), last, steps = integ.step, seconds = time() - t0)
end

# --- What a run measured. -------------------------------------------------------
lerp(x, y, xi) = (i = clamp(searchsortedlast(x, xi), 1, length(x) - 1);
                  y[i] + (y[i + 1] - y[i]) * (xi - x[i]) / (x[i + 1] - x[i]))

function report(label, run)
  case = run.case
  Re, NY = case.dns.Re, case.N[2]
  h = NY ÷ 2
  m = run.mean
  sym(k)  = [(m[j, k] + m[NY + 1 - j, k]) / 2 for j = 1:h]
  yw = run.ys[1:h] .+ 1
  U  = sym(1)
  uu = sym(4) .- U .^ 2
  vv = sym(5) .- [(m[j, 2]^2 + m[NY + 1 - j, 2]^2) / 2 for j = 1:h]
  ww = sym(6) .- [(m[j, 3]^2 + m[NY + 1 - j, 3]^2) / 2 for j = 1:h]
  uv = [(m[j, 7] - m[NY + 1 - j, 7]) / 2 for j = 1:h] .-
       [(m[j, 1] * m[j, 2] - m[NY + 1 - j, 1] * m[NY + 1 - j, 2]) / 2 for j = 1:h]
  E  = sym(8)
  yp = yw .* Re
  faces = [case.yGrading(j / NY) for j = 0:NY] .* 2 .- 1
  Ub = sum(m[j, 1] * (faces[j + 1] - faces[j]) for j = 1:NY) / 2
  Uplus = [(lerp(yp, U, y) / u - 1) * 100 for (y, u) in zip((10.0, 30.0, 100.0), case.dns.Uplus)]
  peak(v) = (i = argmax(v); (v[i], yp[i]))
  rms = (peak(sqrt.(max.(uu, 0))), peak(sqrt.(max.(vv, 0))), peak(sqrt.(max.(ww, 0))), peak(-uv))
  dUdy = [j == 1 ? U[1] / yw[1] : (U[j] - U[j - 1]) / (yw[j] - yw[j - 1]) for j = 1:h]
  Em   = [j == 1 ? E[1] / 2 : (E[j] + E[j - 1]) / 2 for j = 1:h]
  modelled = (Em .* dUdy)[argmax(-uv)]
  @printf("%-32s Ub %6.3f %+5.1f%%  U+ %+5.1f%% %+5.1f%% %+5.1f%%  u' v' w' %.2f %.2f %.2f  -u'v' %.3f  modelled %.3f  nu_t/nu %.3f  tau_w %.3f  %d steps %.0f s\n",
          label, Ub, (Ub / case.dns.Ub - 1) * 100, Uplus..., rms[1][1], rms[2][1], rms[3][1], rms[4][1], modelled,
          lerp(yp, E, 5.0) * Re, run.tau, run.steps, run.seconds)
  return run
end

## The default run: the channel from rest on 32 x 48 x 32 at Re_tau 180, to t = 3,
## which a job running one case of the study skips.
case180 = channelCase(180, (32, 48, 32))
if isempty(get(ENV, "OBLIQUE_ROW", ""))
  println("the channel at Re_tau 180 on 32 x 48 x 32, from Reichardt's profile:")
  first3 = channel(case180, Oblique.NoSubgrid(); tEnd = 3.0)
  @printf("  %d steps in %.0f s\n", first3.steps, first3.seconds)
end

## The study: for each case the start at t = 35 without a model, then each of its
## models from it. The first case, or with OBLIQUE_STUDIES=all every case, or the
## one 'OBLIQUE_ROW' names.
const CASES = ((case180, MODELS), (channelCase(180, (48, 48, 48)), MODELS[[1, 4, 6]]),
               (channelCase(395, (32, 64, 32)), MODELS[[1, 4, 6]]))
if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  runs = Dict{String,Any}()
  rowArg = get(ENV, "OBLIQUE_ROW", "")
  picks = !isempty(rowArg) ? [parse(Int, rowArg)] : FINEST ? (1:length(CASES)) : (1:1)
  for k in picks
    1 <= k <= length(CASES) || error("OBLIQUE_ROW is ", k, "; the study's cases are 1 to ", length(CASES), ".")
    case, models = CASES[k]
    start = channel(case, Oblique.NoSubgrid(); tEnd = 35.0, report = 5.0).last
    for (name, subgrid) in models
      label = "$name, $(join(case.N, " x ")), $(case.dns.Re)"
      runs[label] = report(label, channel(case, subgrid; start = start, tAverage = 20.0, tEnd = 35.0,
                                          report = 5.0))
    end
  end
  FINEST || !isempty(rowArg) || println("(48^3 and Re_tau 395 are skipped; OBLIQUE_STUDIES=all runs them)")
end
