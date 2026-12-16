# A turbulent boundary layer developing along a flat plate with a wall model,
# its turbulence recycled into its own inflow (Lund, Wu & Squires 1998): its
# skin friction against Coles and Fernholz's relation in the constants of
# Nagib, Chauhan & Monkewitz (2007) and Schultz-Grunow's (1941) law, and the
# growth of its momentum thickness against the momentum integral.
#
# THE CASE. In units of the inflow's thickness delta and the free stream's
# speed U_inf, a box 12 x 3 x 3, the plate y = 0, periodic across the span z.
# The inflow ('Recycling') is the plane at x = 8 rescaled to a thickness of 1,
# its mean taken over 10 delta/U_inf; the top is held at the free stream's
# pressure ('PressureOutlet'), through which the layer's displacement leaves;
# the exit is a 'ConvectiveOutlet'; the plate is 'NoSlipWall(model =
# WallFunction())', Spalding's law. Re_delta = U_inf delta / nu = 20000 at the
# inflow, Re_theta about 2000, and the first cell's centre near y+ 40.
#
# THE RUN. PISO with 'Central' convection, the symmetry-preserving coupling,
# BDF2 and the faces' Courant measure at 0.5, no subgrid model, from the
# one-seventh power profile and a random field inside the layer. Its
# statistics are taken from 'tAverage' to the end: the mean of u across the
# span and over time in every column of cells, and the wall's shear at each of
# its faces as the model states it.
#
# WHAT IT MEASURES. At stations along the plate, its thickness delta_99, its
# momentum thickness theta, the shape factor and Re_theta, and the skin
# friction against Coles and Fernholz's C_f = 2 [ln(Re_theta)/0.384 +
# 4.127]^-2 and Schultz-Grunow's 0.370 (log10 Re_x)^-2.584, Re_x from theta by
# the one-seventh power law, theta/x = 0.036 Re_x^-0.2; the momentum integral,
# the slope of theta(x) against the mean C_f/2 between the stations, which a
# layer at zero pressure gradient holds; and the mean velocity in wall units
# at y/delta 0.1 and 0.2 against the log law, ln(y+)/0.41 + 5.0.
#
# Measured on 96 x 32 x 24 (Delta x = delta/8, the first cell's centre at
# y+ 40 to 45), averaged from t = 100 to 250 (33 minutes on eight threads),
# the layer settled from t = 100 at delta_99 1.17 at the plane:
#
#   x      delta_99  theta   H     Re_theta  C_f      Coles-Fernholz  Schultz-Grunow
#   1.94   1.051     0.1046  1.25  2092      0.00398  +15.1%          +8.3%
#   5.94   1.127     0.1124  1.25  2248      0.00387  +13.5%          +6.9%
#   9.94   1.208     0.1204  1.25  2407      0.00380  +13.0%          +6.6%
#
# The momentum integral holds: d theta/dx 0.00196 against C_f/2 0.00194,
# +0.9%. The mean profile at x = 6 is 4.4% above the log law at y+ 124 and
# 0.4% below it at 206. The skin friction is 13% to 15% above Coles and
# Fernholz's, the shape factor 1.25 full: the log-layer mismatch of a law
# matched at the first cell, whose velocity the outer flow's LES makes too
# fast (Kawai & Larsson 2012). On 96 x 32 x 48, the span twice as fine (83
# minutes on eight threads), the excess grows, 18% to 22% at Re_theta 2194 to
# 2511, the momentum integral holding to 3.0%. On 192 x 64 x 48, twice as
# fine along the stream and across the layer too, the first cell's centre at
# y+ 19 (3.7 hours on sixteen threads), it is gone:
#
#   x      delta_99  theta   H     Re_theta  C_f      Coles-Fernholz  Schultz-Grunow
#   1.97   1.031     0.1247  1.37  2494      0.00340  +1.9%           -3.8%
#   5.97   1.085     0.1309  1.37  2619      0.00329  -0.2%           -5.7%
#   9.97   1.142     0.1378  1.37  2755      0.00324  -0.6%           -6.0%
#
# the momentum integral to 1.6%, U+ within 2.8% of the log law at y+ 95 and
# 171, the shape factor 1.37. So the mismatch is the coarse mesh's, ten cells
# across the layer, and twenty need no matching point off the wall.
#
# THE COMPRESSIBLE LAYER. The same layer in a gas at Mach 0.3 and 2, in units
# of the free stream's density and speed and delta, R = 1 and gamma 1.4, the
# viscosity the power 0.76 of the temperature: the plate an adiabatic
# 'EquilibriumWall', the inflow a recycled 'Inlet', the top a 'Pressure'
# opening and the exit a 'NonReflectingOutlet' at Mach 0.3 and an 'Outlet' at
# 2, HLLC-LM's flux with van Albada's limiter under SSPRK3, from Crocco and
# Busemann's temperature and a random field a quarter the incompressible
# one's, whose cross-stream velocities at Mach 2 otherwise launch waves that
# leave a wall cell's state undefined within t = 1.5. At Mach 2 the skin
# friction and Re_theta are taken through van Driest's second transformation
# to the incompressible relations, the adiabatic wall at the recovery
# temperature, r = 0.89. Measured on 96 x 32 x 24 on the cluster, to t = 250
# averaged from 100, 19 and 73 minutes on sixteen threads:
#
#   Mach  Re_theta     transformed  C_f, transformed  Coles-Fernholz    momentum integral
#   2     1900 - 2080  1262 - 1382  0.00340 - 0.00337  -12.2% to -11.2%  -5.7%
#   0.3   2616 - 2795  2616 - 2795  0.00240 - 0.00233  -27.4% to -28.4%  -6.3%
#
# Both hold the momentum integral to 6%. At Mach 2 the transformed skin
# friction is 11% to 12% below the relation's. At Mach 0.3 its resolved
# turbulence is weak, the largest velocity across the layer 0.05 to 0.06 of
# the stream's against 0.1 to 0.13 at Mach 2 and 0.2 to 0.4 under PISO on the
# same mesh, and its profile tends to a laminar one's shape, theta 0.13 of
# delta_99. HLLC-LM scales away its acoustic dissipation only below a normal
# Mach number of 0.1, and above it the dissipation of a jump of the normal
# velocity goes as the sound speed, 6.7 times the stream's at Mach 0.3 and
# half of it at Mach 2, so the sixth and seventh rows raise the limit to 0.5
# and 1, 'HLLCLMFlux(machLimit = ...)', with Poinsot and Lele's transverse
# terms at the exit,
# 'NonReflectingOutlet(...; beta = 1)', and the top a 'NonReflectingOutlet' with
# beta 1, its length the box's height and its sigma 60, which holds the box's
# pressure. On 96 x 32 x 24 under the raised limit the exit's default share of
# the transverse terms gave way in the wall's cells beside it at t = 22, and
# the top 'Pressure' opening let a disturbance grow from its cells from
# t = 110, at a limit of 1 failing at t = 130. In every row the recycling
# holds the inflow's free stream at the stated one, which under the
# non-reflecting top, unheld, rose 3% to 6% by t = 250. Measured on the
# cluster, 113 and 90 minutes on sixteen and more threads:
#
#   Mach  limit  Re_theta     C_f                Coles-Fernholz    momentum integral
#   0.3   0.5    2513 - 2677  0.00259 - 0.00257  -22.4% to -21.6%  -19.4%
#   0.3   1      2306 - 2455  0.00247 - 0.00246  -27.3% to -26.3%  -22.8%
#
# the limit of 0.5 five to seven points nearer the relation than the default,
# theta still 0.12 of delta_99, and the limit of 1, the seventh row, five
# points further: the two rows differ in the limit alone, so the flux's
# dissipation is not what holds the skin friction low at Mach 0.3. Under
# these openings the momentum integral is 19% and 23% off, where the fourth
# row's, under the default ones, holds to 6%.
#
# The default run starts the layer on 96 x 32 x 24 and runs to t = 10, about
# four minutes on six threads;
#
#     OBLIQUE_STUDIES=1 julia -t 6 boundary_layer_3D.jl             # every row in turn
#     OBLIQUE_STUDIES=1 OBLIQUE_ROW=2 julia -t 16 boundary_layer_3D.jl  # one row
#
# runs the study, the layer to t = 250, averaged from 100: under PISO on
# 96 x 32 x 24 (about an hour on eight threads), 96 x 32 x 48 and 192 x 64 x 48,
# and compressible at Mach 0.3 and 2 on 96 x 32 x 24 and at Mach 0.3 with
# HLLC-LM's limit raised, rows 1 to 7, a cluster's but the first.

using Oblique
using Printf

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

execBackend() = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

const BOX     = (12.0, 3.0, 3.0)
const STATION = 8.0
const STATIONS = (2.0, 4.0, 6.0, 8.0, 10.0)

function layerProblem(ReD)
  physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1 / ReD)
  space = Oblique.PressureVelocityFV(convection = Oblique.Central(), velocityCorrection = Oblique.SymmetryPreserving(),
                                 gradient = Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                                 courant = Oblique.FaceCourant())
  return Oblique.Problem(physics, space)
end
const SCHEME = Oblique.PISO(timeDerivative = Oblique.BDF2())

# The layer from 0 to tEnd, its statistics from tAverage: each column's mean u
# by height, and the wall's mean shear along x.
function layer(N; ReD = 20000.0, tAverage = Inf, tEnd, report = 5.0, wall = Oblique.WallFunction())
  problem = layerProblem(ReD)
  dec = Oblique.CartesianDecomposition(collect(N), [0.0, 0.0, 0.0], collect(BOX); nRanks = 1,
                                   periodic = (false, false, true), haloDepth = Oblique.haloDepth(problem, SCHEME))
  grid = Oblique.partitionedGrid(dec, 0)
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0, 0.0]))
  Oblique.setBC!(grid, :right, Oblique.ConvectiveOutlet())
  Oblique.setBC!(grid, :top, Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(model = wall))
  rec = Oblique.Recycling(station = STATION, thickness = 1.0, average = 10.0, freestream = 1.0)

  own = Oblique.ownedCells(grid)
  xs  = sort(unique(Oblique.cellCentroid(grid, c)[1] for c in own))
  ys  = sort(unique(Oblique.cellCentroid(grid, c)[2] for c in own))
  iOf, jOf = Dict(x => i for (i, x) in enumerate(xs)), Dict(y => j for (j, y) in enumerate(ys))
  ij = [(iOf[Oblique.cellCentroid(grid, c)[1]], jOf[Oblique.cellCentroid(grid, c)[2]]) for c in own]
  group = grid.boundaryGroup[:bottom]
  faces = [(group.bface[b], group.bcell[b]) for b = 1:group.nf if Oblique.isOwned(grid, group.bcell[b])]
  faceI = [iOf[Oblique.cellCentroid(grid, c)[1]] for (f, c) in faces]
  nu    = 1 / ReD
  law   = Oblique.momentumLaw(wall)

  avg   = Oblique.RunningAverage([Oblique.VelocityField()]; start = tAverage, every = 10)
  shear = zeros(N[1]); samples = Ref(0)
  sample = function (integ, n)
    integ.t >= tAverage || return
    for (k, (f, c)) in enumerate(faces)
      u  = [integ.U[c, 1], integ.U[c, 3]]
      Ut = sqrt(u' * u)
      ut = Oblique.frictionVelocity(law, Ut, Oblique.gradientDistance(grid, f) / 2, nu)
      shear[faceI[k]] += Ut > 0 ? ut^2 * u[1] / Ut : 0.0
    end
    samples[] += 1
  end
  progress = function (integ, n)
    @printf("  t %6.1f  step %6d  dt %.2e  at the plane: delta_99 %.3f  theta %.4f  max|v| %.3f\n", integ.t,
            integ.step, integ.dt, Oblique.thickness99(rec.heights, rec.mean[:, 1], 1.0),
            Oblique.momentumThickness(rec.heights, rec.mean[:, 1], 1.0), maximum(abs, integ.U[own, 2]))
    flush(stdout)
  end
  integ = Oblique.init(problem, SCHEME, grid; ws = Oblique.Workspace(90 * max(grid.nCells, grid.nFaces)),
                   exec = execBackend(), control = Oblique.StepControl(cfl = 0.5),
                   callbacks = (rec, avg, Oblique.Callback(Oblique.EveryStep(10), sample),
                                Oblique.Callback(Oblique.EveryTime(report), progress)))
  noise = Oblique.TurbulentVelocity(k -> k^4 * exp(-2 * (k / 3)^2); lengths = BOX, kmax = 6, seed = 7)
  fill!(integ.U, 0.0)
  for c in own
    x = Oblique.cellCentroid(grid, c)
    y = x[2]
    n, damp = noise(x), y < 1 ? 0.08 * (1 - y) : 0.0
    integ.U[c, 1] = (y < 1 ? y^(1 / 7) : 1.0) + damp * n[1]
    integ.U[c, 2] = damp * n[2]
    integ.U[c, 3] = damp * n[3]
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  Uplane = zeros(N[1], N[2])
  if avg.weight > 0
    mU = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.VelocityField()))
    for (k, c) in enumerate(own)
      Uplane[ij[k]...] += mU[c, 1]
    end
    Uplane ./= N[3]
  end
  m = max(samples[], 1)
  return (; ReD, N, xs, ys, U = Uplane, tau = shear ./ (m * N[3]), samples = samples[],
          steps = integ.step, seconds = time() - t0)
end

# --- What a run measured. -------------------------------------------------------
colesFernholz(Ret) = 2 / (log(Ret) / 0.384 + 4.127)^2
schultzGrunow(Ret) = 0.370 / log10((Ret / 0.036)^1.25)^2.584

function stationAt(run, x)
  i = argmin(abs.(run.xs .- x))
  U = run.U[i, :]
  d99   = Oblique.thickness99(run.ys, U, 1.0)
  theta = Oblique.momentumThickness(run.ys, U, 1.0)
  dstar = (s = 0.0; yl = 0.0; fl = 0.0;
           for j in eachindex(run.ys); f = 1 - U[j]; s += (run.ys[j] - yl) * (f + fl) / 2; yl, fl = run.ys[j], f; end; s)
  return (; x = run.xs[i], d99, theta, H = dstar / theta, Ret = theta * run.ReD, Cf = 2 * run.tau[i], U, i)
end

function report(label, run)
  println(label, ": ", run.samples, " samples, ", run.steps, " steps, ", round(Int, run.seconds), " s")
  st = [stationAt(run, x) for x in STATIONS]
  for s in st
    @printf("  x %5.2f  delta_99 %.3f  theta %.4f  H %.2f  Re_theta %6.0f  C_f %.5f  Coles-Fernholz %+5.1f%%  Schultz-Grunow %+5.1f%%\n",
            s.x, s.d99, s.theta, s.H, s.Ret, s.Cf, (s.Cf / colesFernholz(s.Ret) - 1) * 100,
            (s.Cf / schultzGrunow(s.Ret) - 1) * 100)
  end
  xs, th = [s.x for s in st], [s.theta for s in st]
  slope = sum((xs .- sum(xs) / 5) .* (th .- sum(th) / 5)) / sum((xs .- sum(xs) / 5) .^ 2)
  half  = sum(s.Cf for s in st) / 10
  @printf("  momentum integral: d theta/dx %.5f against C_f/2 %.5f, %+5.1f%%\n", slope, half, (slope / half - 1) * 100)
  s = st[3]
  ut = sqrt(s.Cf / 2)
  for yd in (0.1, 0.2)
    j = argmin(abs.(run.ys .- yd * s.d99))
    yp = run.ys[j] * ut * run.ReD
    @printf("  at x %.1f, y/delta %.2f (y+ %.0f): U+ %.2f against the log law's %.2f\n", s.x, run.ys[j] / s.d99, yp,
            s.U[j] / ut, log(yp) / 0.41 + 5.0)
  end
  return st
end

# --- The compressible layer. ---------------------------------------------------------
# The same layer in a gas at the free stream's Mach number M, in units of its
# density and speed and delta, R = 1 and gamma 1.4, the viscosity the power 0.76
# of the temperature, Re_delta 20000; the plate an adiabatic 'EquilibriumWall',
# the inflow a recycled 'Inlet', the top a 'Pressure' opening and the exit a
# 'NonReflectingOutlet' when subsonic or an 'Outlet', HLLC-LM's flux and van
# Albada's limiter under SSPRK3, from Crocco and Busemann's temperature.
const RECOVERY = 0.89

function compressibleLayer(N, M; ReD = 20000.0, tAverage = Inf, tEnd, report = 5.0, machLimit = 0.1,
                           outletBeta = nothing, topSigma = nothing)
  gamma = 1.4
  gas   = Oblique.IdealGas(Cp = gamma / (gamma - 1), gamma = gamma)
  Tinf  = 1 / (gamma * M^2)
  fluid = Oblique.NewtonianFluid(law = Oblique.PowerLawViscosity(mu = 1 / ReD, Tref = Tinf, n = 0.76), Pr = 0.72)
  physics = Oblique.NavierStokes(dim = 3, thermo = gas, transport = fluid)
  space   = Oblique.FiniteVolume(flux = Oblique.HLLCLMFlux(machLimit = machLimit), reconstruction = Oblique.VanAlbada(),
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected())
  problem, scheme = Oblique.Problem(physics, space), Oblique.SSPRK3()
  dec = Oblique.CartesianDecomposition(collect(N), [0.0, 0.0, 0.0], collect(BOX); nRanks = 1,
                                   periodic = (false, false, true), haloDepth = Oblique.haloDepth(problem, scheme))
  grid = Oblique.partitionedGrid(dec, 0)
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = Tinf, density = 1.0, velocity = [1.0, 0.0, 0.0]))
  Oblique.setBC!(grid, :right, M < 1 ? Oblique.NonReflectingOutlet(pressure = Tinf, length = BOX[1], beta = outletBeta) :
                                   Oblique.Outlet(pressure = Tinf))
  Oblique.setBC!(grid, :top, topSigma === nothing ?
                         Oblique.Pressure(pressure = Tinf, density = 1.0, velocity = [1.0, 0.0, 0.0]) :
                         Oblique.NonReflectingOutlet(pressure = Tinf, length = BOX[2], sigma = topSigma, beta = 1.0))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(model = Oblique.EquilibriumWall()))
  rec = Oblique.Recycling(station = STATION, thickness = 1.0, average = 10.0, freestream = 1.0)
  Lay = Oblique.layout(physics)

  own = Oblique.ownedCells(grid)
  xs  = sort(unique(Oblique.cellCentroid(grid, c)[1] for c in own))
  ys  = sort(unique(Oblique.cellCentroid(grid, c)[2] for c in own))
  iOf, jOf = Dict(x => i for (i, x) in enumerate(xs)), Dict(y => j for (j, y) in enumerate(ys))
  ij = [(iOf[Oblique.cellCentroid(grid, c)[1]], jOf[Oblique.cellCentroid(grid, c)[2]]) for c in own]
  group = grid.boundaryGroup[:bottom]
  faces = [(group.bface[b], group.bcell[b]) for b = 1:group.nf if Oblique.isOwned(grid, group.bcell[b])]
  faceI = [iOf[Oblique.cellCentroid(grid, c)[1]] for (f, c) in faces]

  avg   = Oblique.RunningAverage([Oblique.ConservedField(Lay.irhou[1]), Oblique.VelocityField()];
                                 start = tAverage, every = 10)
  shear = zeros(N[1]); samples = Ref(0)
  sample = function (integ, n)
    integ.t >= tAverage || return
    for (k, (f, c)) in enumerate(faces)
      v  = Oblique.SmallVec(Tuple(integ.V[c, :]))
      u  = [v[Lay.iu[1]], v[Lay.iu[3]]]
      Ut = sqrt(u' * u)
      tau, _, _ = Oblique.equilibriumLayer(Oblique.MixingLength(), fluid, physics, v, Ut, Oblique.gradientDistance(grid, f) / 2,
                                       nothing)
      shear[faceI[k]] += Ut > 0 ? tau * u[1] / Ut : 0.0
    end
    samples[] += 1
  end
  progress = function (integ, n)
    @printf("  t %6.1f  step %6d  dt %.2e  at the plane: delta_99 %.3f  max|v| %.3f\n", integ.t, integ.step,
            integ.dt, Oblique.thickness99(rec.heights, rec.mean[:, 1], 1.0), maximum(abs, integ.V[own, Lay.iu[2]]))
    flush(stdout)
  end
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces)),
                   exec = execBackend(), control = Oblique.StepControl(cfl = 0.5),
                   callbacks = (rec, avg, Oblique.Callback(Oblique.EveryStep(10), sample),
                                Oblique.Callback(Oblique.EveryTime(report), progress)))
  noise = Oblique.TurbulentVelocity(k -> k^4 * exp(-2 * (k / 3)^2); lengths = BOX, kmax = 6, seed = 7)
  fill!(integ.U, 0.0)
  for c in own
    x = Oblique.cellCentroid(grid, c)
    y = x[2]
    n, damp = noise(x), y < 1 ? 0.02 * (1 - y) : 0.0
    u = (y < 1 ? y^(1 / 7) : 1.0) + damp * n[1]
    T = Tinf * (1 + RECOVERY * (gamma - 1) / 2 * M^2 * (1 - u^2))
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, Tinf / T, [u, damp * n[2], damp * n[3]], T, Float64[])
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  rhoUplane = zeros(N[1], N[2]); Uplane = zeros(N[1], N[2])
  if avg.weight > 0
    mRhoU = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.ConservedField(Lay.irhou[1])))
    mU    = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.VelocityField()))
    for (k, c) in enumerate(own)
      rhoUplane[ij[k]...] += mRhoU[c]
      Uplane[ij[k]...]    += mU[c, 1]
    end
    rhoUplane ./= N[3]; Uplane ./= N[3]
  end
  m = max(samples[], 1)
  Taw = Tinf * (1 + RECOVERY * (gamma - 1) / 2 * M^2)
  return (; ReD, N, M, xs, ys, rhoU = rhoUplane, U = Uplane,
          tau = shear ./ (m * N[3]), samples = samples[], Tinf, Taw,
          muRatio = (Taw / Tinf)^0.76, steps = integ.step, seconds = time() - t0)
end

# Van Driest's second transformation, its adiabatic wall at the recovery
# temperature: C_f,inc = F_c C_f and Re_theta,inc = Re_theta mu_inf / mu_w.
function vanDriestII(run)
  a  = sqrt((run.Taw - run.Tinf) / run.Taw)
  Fc = (run.Taw / run.Tinf - 1) / asin(a)^2
  return Fc, 1 / run.muRatio
end

function compressibleReport(label, run)
  println(label, ": ", run.samples, " samples, ", run.steps, " steps, ", round(Int, run.seconds), " s")
  Fc, Ftheta = run.M < 0.5 ? (1.0, 1.0) : vanDriestII(run)
  thetas, xsSt, Cfs = Float64[], Float64[], Float64[]
  for x in STATIONS
    i = argmin(abs.(run.xs .- x))
    U, rU = run.U[i, :], run.rhoU[i, :]
    theta = (s = 0.0; yl = 0.0; fl = 0.0;
             for j in eachindex(run.ys); f = rU[j] * (1 - U[j]); s += (run.ys[j] - yl) * (f + fl) / 2; yl, fl = run.ys[j], f; end; s)
    Ret, Cf = theta * run.ReD, 2 * run.tau[i]
    @printf("  x %5.2f  theta %.4f  Re_theta %6.0f  C_f %.5f  transformed: Re_theta %6.0f  C_f %.5f  Coles-Fernholz %+5.1f%%\n",
            run.xs[i], theta, Ret, Cf, Ftheta * Ret, Fc * Cf, (Fc * Cf / colesFernholz(Ftheta * Ret) - 1) * 100)
    push!(thetas, theta); push!(xsSt, run.xs[i]); push!(Cfs, Cf)
  end
  xm, tm = sum(xsSt) / 5, sum(thetas) / 5
  slope = sum((xsSt .- xm) .* (thetas .- tm)) / sum((xsSt .- xm) .^ 2)
  @printf("  momentum integral: d theta/dx %.5f against C_f/2 %.5f, %+5.1f%%\n", slope, sum(Cfs) / 10,
          (slope / (sum(Cfs) / 10) - 1) * 100)
end

## The default run: the layer on 96 x 32 x 24, to t = 10, which a job running one row skips.
if isempty(get(ENV, "OBLIQUE_ROW", ""))
  println("the boundary layer at Re_delta 20000 on 96 x 32 x 24, Spalding's law:")
  first10 = layer((96, 32, 24); tEnd = 10.0, report = 2.0)
  @printf("  %d steps in %.0f s\n", first10.steps, first10.seconds)
end

## The study: the layer to t = 250, averaged from 100, on each mesh, and the
## compressible one at Mach 0.3 and 2 and at Mach 0.3 with HLLC-LM's Mach limit
## at 0.5 and 1, the exit's 'beta' at 1 and a non-reflecting top, or the row
## 'OBLIQUE_ROW' names: Mach, limit, the exit's beta, the top's sigma.
const ROWS = ((96, 32, 24), (96, 32, 48), (192, 64, 48))
const COMPRESSIBLE = ((0.3, 0.1, nothing, nothing), (2.0, 0.1, nothing, nothing), (0.3, 0.5, 1.0, 60.0),
                      (0.3, 1.0, 1.0, 60.0))
if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  rowArg = get(ENV, "OBLIQUE_ROW", "")
  nRows = length(ROWS) + length(COMPRESSIBLE)
  for k in (isempty(rowArg) ? (1:nRows) : [parse(Int, rowArg)])
    if k <= length(ROWS)
      report(join(ROWS[k], " x "), layer(ROWS[k]; tAverage = 100.0, tEnd = 250.0, report = 10.0))
    elseif k <= nRows
      M, limit, beta, sigma = COMPRESSIBLE[k - length(ROWS)]
      label = @sprintf("Mach %.1f, 96 x 32 x 24, HLLC-LM's Mach limit %.1f", M, limit) *
              (beta === nothing ? "" : @sprintf(", the exit's beta %.1f", beta)) *
              (sigma === nothing ? "" : @sprintf(", a non-reflecting top, sigma %.0f", sigma))
      compressibleReport(label, compressibleLayer((96, 32, 24), M; tAverage = 100.0, tEnd = 250.0, report = 10.0,
                                                  machLimit = limit, outletBeta = beta, topSigma = sigma))
    else
      error("OBLIQUE_ROW is ", k, "; the study's rows are 1 to ", nRows, ".")
    end
  end
end
