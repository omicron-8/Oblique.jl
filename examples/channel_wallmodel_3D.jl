# The turbulent channel with a wall model: the walls' shear taken from the law
# of the wall at the first cell, at Reynolds numbers a resolved wall cannot
# reach, against the direct numerical simulations of Moser, Kim & Mansour
# (1999) at Re_tau 395 and Lee & Moser (2015) at 1000, 2000 and 5200; and the
# compressible channel, at Coleman, Kim & Moser's (1995) Mach 1.5 between
# isothermal walls.
#
# THE CASE. As 'channel_3D.jl': walls at y = -1 and 1, periodic along x and
# z, at unit density, driven by a uniform force of 1 along x ('UniformForce'),
# so u_tau = 1 and Re_tau = 1/nu, the DNS's own, in a box 2 pi x 2 x pi.
#
# THE MESH. A uniform box, 48 x NY x 48 (Delta x = 0.13 h, Delta z = 0.065 h),
# NY the count across whose first cell's centre lies near y+ 50: 8 at 395, 20
# at 1000, 40 at 2000, and 52 at 5200, there y+ 100. A wall model needs no cell
# in the viscous sublayer, so the mesh is the outer layer's alone, and the cost
# of a Reynolds number is its thickness's, not its viscous length's.
#
# THE RUN. PISO as 'channel_3D.jl's: 'Central' convection, the
# symmetry-preserving coupling, BDF2 and the faces' Courant measure at 0.5.
# The walls are 'NoSlipWall(model = WallFunction())', Spalding's law, or
# 'NoSlipWall(model = EquilibriumWall())', Kawai and Larsson's layer, each with
# no subgrid model, wall-modelled implicit LES, and with WALE's. Each row starts
# from Spalding's profile and a random field damped toward the walls, runs to
# t = 40 h/u_tau, and averages from there to t = 70 ('OBLIQUE_TAVERAGE',
# 'OBLIQUE_TEND'): the plane means of u, its products and the walls' shear every
# 10 steps, both halves folded. Averaged from t = 10 to 30 instead, the bulk
# velocity was still moving by 1% to 3% over the last ten units at Re_tau 1000
# and above, and by 9% at 395.
#
# WHAT IT MEASURES. The bulk velocity against the DNS's; the mean velocity in
# wall units at y/h = 0.1, 0.2 and 0.5 against the DNS's at the same height;
# the first cell's against the DNS's at its y+, the log-layer mismatch the law
# matched there leaves (Kawai & Larsson 2012); and the walls' mean shear
# against the force's 1; and the bulk velocity's drift, its mean over the
# averaging's second half against its first, which says whether the window
# was stationary. The rows are a cluster's, 1 to 11 hours each on sixteen
# threads. Measured against the DNS, every window stationary, the bulk
# velocity's drift within 0.6% and the walls' mean shear within 1.1% of the
# force's:
#
#   Re_tau  NY  wall         model  U_b      U+ at y/h 0.1   0.2      0.5      first cell
#   395     8   Spalding     none   +16.2%   -2.8%           +5.5%    +18.7%   -1.4% (y+ 49)
#   395     8   Spalding     WALE   +17.1%   -1.5%           +6.2%    +19.6%   -0.4%
#   395     8   equilibrium  none   +15.9%   -2.8%           +5.3%    +18.1%   -1.5%
#   395     8   equilibrium  WALE   +16.5%   -3.3%           +5.1%    +19.2%   -2.0%
#   1000    20  Spalding     none   -4.0%    -1.4%           -2.1%    -6.0%    -1.0% (y+ 50)
#   1000    20  Spalding     WALE   +2.7%    +1.6%           +4.3%    +1.8%    -1.1%
#   1000    20  equilibrium  none   -4.5%    -2.0%           -2.6%    -6.5%    -1.7%
#   1000    20  equilibrium  WALE   +2.4%    +1.0%           +3.7%    +1.5%    -1.9%
#   2000    40  Spalding     none   -8.9%    -2.6%           -7.2%    -10.4%   -1.3% (y+ 50)
#   2000    40  Spalding     WALE   -1.2%    +3.7%           +0.5%    -1.9%    -1.3%
#   2000    40  equilibrium  none   -9.5%    -3.0%           -7.6%    -11.0%   -2.0%
#   2000    40  equilibrium  WALE   -1.5%    +3.3%           +0.2%    -2.2%    -1.9%
#   5200    52  Spalding     none   -11.9%   -4.9%           -8.9%    -13.2%   +0.9% (y+ 100)
#   5200    52  Spalding     WALE   -1.2%    +2.8%           +0.2%    -2.0%    +0.8%
#   5200    52  equilibrium  none   -13.1%   -6.6%           -10.3%   -14.4%   -1.4%
#   5200    52  equilibrium  WALE   -2.6%    +1.2%           -1.3%    -3.3%    -1.5%
#
# With WALE's model the bulk velocity is within 2.7% of the DNS's from Re_tau
# 1000 to 5200 and the profile within 4.3%; without a model it is 4% slow at
# 1000 and 13% at 5200, the outer layer's flow too slow, central convection
# with nothing to take the energy at the mesh's scale. The first cell is
# within 2% of the DNS in every row, so the law matched there leaves little
# log-layer mismatch. The two wall models agree within 1.5%, as at a constant
# density they should. At Re_tau 395 the eight cells across hold too little of
# the outer layer: 16% to 17% fast.
#
# THE COMPRESSIBLE CHANNEL. Coleman, Kim & Moser's case A: walls held at T_w,
# Pr 0.7, gamma 1.4 and a viscosity of the power 0.7 of the temperature
# ('PowerLawViscosity'), at a bulk Mach number of 1.5 and a bulk Reynolds
# number, rho_b U_b h / mu_w, of 3000, in units of the bulk density and
# velocity, h and the wall's temperature, so R = 1 and T_w = 1/(gamma M^2).
# Their mass flux is held; here the force is, at what their table gives the
# walls, rho_w u_tau^2 for Re_tau 222 and rho_w / rho_b 1.355, so the walls'
# shear is theirs and the bulk velocity, the walls' heat flux B_q = q_w /
# (rho_w c_p u_tau T_w), the centre's temperature and the walls' density are
# the outcomes, against their -0.049, 1.378 T_w and 1.355 rho_b. A box 4 pi x 2
# x 4 pi/3, 48 x 8 x 32, the first cell near y+ 28, the finite volumes with
# HLLC's flux and van Albada's limiter under SSPRK3, the walls an
# 'EquilibriumWall', which takes the heat the flow's dissipation makes out
# through the walls. Run to t = 300 h/U_b, averaged from 100 (31 minutes on
# four threads):
#
#   run                         U_b    Re_b   Re_tau   B_q     T_c/T_w  rho_w/rho_b
#   Coleman, Kim & Moser, A     1      3000   222      -0.049  1.378    1.355
#   equilibrium wall, 8 across  1.006  2911   217      -0.051  1.387    1.383
#
# The walls' shear being theirs, the wall model carries the heat the flow
# makes to the walls as their DNS did, within 4% in B_q and 2% in the walls'
# density, on eight cells across the channel.
#
# The default run starts the channel at Re_tau 2000 on 32 x 40 x 32 with
# Spalding's law and runs to t = 1, about eight minutes on four threads; the
# study is the cluster's,
#
#     OBLIQUE_STUDIES=1 julia -t 16 channel_wallmodel_3D.jl       # every row in turn
#     OBLIQUE_STUDIES=1 OBLIQUE_ROW=7 julia -t 16 channel_wallmodel_3D.jl   # one row, as a job array runs them
#
# each row's line printed and written to 'outChannelWallModel3D/rows.txt'.

using Oblique
using Printf, Statistics

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
T_AVERAGE = parse(Float64, get(ENV, "OBLIQUE_TAVERAGE", "40"))
T_END     = parse(Float64, get(ENV, "OBLIQUE_TEND", "70"))

execBackend() = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

# The DNS's mean profiles in wall units, y+ and U+, half the channel.
const DATA = joinpath(@__DIR__, "..", "test", "data", "channel")
function dnsProfile(file)
  rows = [parse.(Float64, split(l)) for l in eachline(joinpath(DATA, file))
          if !startswith(l, "%") && !isempty(strip(l))]
  yp, up = [r[1] for r in rows], [r[2] for r in rows]
  Re = yp[end]
  Ub = sum((yp[i + 1] - yp[i]) / Re * (up[i] + up[i + 1]) / 2 for i = 1:length(yp) - 1)
  return (; Re, Ub, yp, up)
end
const DNS = Dict(395 => dnsProfile("MKM_Channel_0395_mean_prof.dat"),
                 1000 => dnsProfile("LM_Channel_1000_mean_prof.dat"),
                 2000 => dnsProfile("LM_Channel_2000_mean_prof.dat"),
                 5200 => dnsProfile("LM_Channel_5200_mean_prof.dat"))

lerp(x, y, xi) = (i = clamp(searchsortedlast(x, xi), 1, length(x) - 1);
                  y[i] + (y[i + 1] - y[i]) * (xi - x[i]) / (x[i + 1] - x[i]))

# --- The incompressible channel. --------------------------------------------------
function channelProblem(Re, subgrid)
  physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1 / Re, subgrid = subgrid,
                                           force = Oblique.UniformForce((1.0, 0.0, 0.0)))
  space = Oblique.PressureVelocityFV(convection = Oblique.Central(), velocityCorrection = Oblique.SymmetryPreserving(),
                                 gradient = Oblique.WeightedLeastSquares(Oblique.WideNeighbours()),
                                 courant = Oblique.FaceCourant())
  return Oblique.Problem(physics, space)
end
const SCHEME = Oblique.PISO(timeDerivative = Oblique.BDF2())

# The box as a one-rank decomposition, periodic through its halo, its walls
# modelled.
function channelGrid(N, L, problem, scheme, wall)
  dec = Oblique.CartesianDecomposition(collect(N), [0.0, -1.0, 0.0], [L[1], 1.0, L[3]]; nRanks = 1,
                                   periodic = (true, false, true), haloDepth = Oblique.haloDepth(problem, scheme))
  grid = Oblique.partitionedGrid(dec, 0)
  for side in (:bottom, :top)
    Oblique.setBC!(grid, side, wall(side))
  end
  return grid
end

# Each owned cell's row, by its distance from the walls.
function rows(grid)
  own = Oblique.ownedCells(grid)
  ys  = sort(unique(Oblique.cellCentroid(grid, c)[2] for c in own))
  jOf = Dict(y => j for (j, y) in enumerate(ys))
  return own, ys, [jOf[Oblique.cellCentroid(grid, c)[2]] for c in own]
end

wallShear(integ, L) = (Oblique.surfaceLoads(integ, :bottom).force[1] + Oblique.surfaceLoads(integ, :top).force[1]) /
                      (2 * L[1] * L[3])

function channel(Re, N, wall, subgrid; tAverage = T_AVERAGE, tEnd = T_END, report = 1.0)
  L = (2pi, 2.0, pi)
  problem = channelProblem(Re, subgrid)
  grid    = channelGrid(N, L, problem, SCHEME, side -> Oblique.NoSlipWall(model = wall))
  own, ys, row = rows(grid)
  bulk(integ) = sum(integ.U[c, 1] * Oblique.cellVolume(grid, c) for c in own) / (2 * L[1] * L[3])
  avg = Oblique.RunningAverage([Oblique.VelocityField()];
                               products = [(Oblique.VelocityField(), Oblique.VelocityField())],
                               start = tAverage, every = 10)
  samples = Ref(0); shear = Ref(0.0); bulks = Float64[]
  sample = function (integ, n)
    integ.t >= tAverage || return
    samples[] += 1
    shear[] += wallShear(integ, L)
    push!(bulks, bulk(integ))
  end
  progress = function (integ, n)
    @printf("  t %6.2f  step %6d  dt %.2e  Ub %.3f  tau_w %.4f\n", integ.t, integ.step, integ.dt, bulk(integ),
            wallShear(integ, L))
    flush(stdout)
  end
  integ = Oblique.init(problem, SCHEME, grid; ws = Oblique.Workspace(90 * max(grid.nCells, grid.nFaces)),
                   exec = execBackend(), control = Oblique.StepControl(cfl = 0.5),
                   callbacks = (avg, Oblique.Callback(Oblique.EveryStep(10), sample),
                                Oblique.Callback(Oblique.EveryTime(report), progress)))
  noise = Oblique.TurbulentVelocity(k -> k^4 * exp(-2 * (k / 4)^2); lengths = L, kmax = 8, seed = 3)
  fill!(integ.U, 0.0)
  for c in own
    x = Oblique.cellCentroid(grid, c)
    n, damp = noise(x), 3 * (1 - x[2]^2)
    integ.U[c, 1] = Oblique.velocityPlus(Oblique.Spalding(), (1 - abs(x[2])) * Re) + damp * n[1]
    integ.U[c, 2] = damp * n[2]
    integ.U[c, 3] = damp * n[3]
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  plane = zeros(N[2], 4)
  if avg.weight > 0
    # <u>, and <uu>, <uv>, <uw>, <vv>, <vw>, <ww>: the upper triangle of u with itself.
    mU  = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.VelocityField()))
    mUU = Oblique.evaluateField(integ, Oblique.ProductMeanField(avg, Oblique.VelocityField(), Oblique.VelocityField()))
    ncol = N[1] * N[3]
    for (k, c) in enumerate(own)
      j = row[k]
      plane[j, 1] += mU[c, 1]
      plane[j, 2] += mUU[c, 1]
      plane[j, 3] += mUU[c, 4]
      plane[j, 4] += mUU[c, 2]
    end
    plane ./= ncol
  end
  half  = length(bulks) ÷ 2
  drift = half > 0 ? (mean(bulks[half+1:end]) / mean(bulks[1:half]) - 1) * 100 : NaN
  return (; Re, N, ys, mean = plane, samples = samples[],
          tau = shear[] / max(samples[], 1), drift, steps = integ.step, seconds = time() - t0)
end

# The bulk velocity and its drift, U+ at y/h 0.1, 0.2 and 0.5 and at the first
# cell against the DNS's, the walls' shear.
function report(label, run)
  dns = DNS[run.Re]
  NY, h = run.N[2], run.N[2] ÷ 2
  U  = [(run.mean[j, 1] + run.mean[NY + 1 - j, 1]) / 2 for j = 1:h]
  yw = run.ys[1:h] .+ 1
  Ub = sum(run.mean[:, 1]) / NY
  dnsU(y) = lerp(dns.yp, dns.up, y * dns.Re)
  at(y)   = (lerp(yw, U, y) / dnsU(y) - 1) * 100
  first   = (U[1] / dnsU(yw[1]) - 1) * 100
  line = @sprintf("%-44s Ub %6.3f %+5.1f%% (drift %+4.1f%%)  U+ at y/h 0.1, 0.2, 0.5 %+5.1f%% %+5.1f%% %+5.1f%%  first cell (y+ %.0f) %+5.1f%%  tau_w %.3f  %d steps %.0f s",
                  label, Ub, (Ub / dns.Ub - 1) * 100, run.drift, at(0.1), at(0.2), at(0.5), yw[1] * run.Re, first,
                  run.tau, run.steps, run.seconds)
  println(line)
  return line
end

# --- The compressible channel, Coleman, Kim and Moser's case A. ---------------------
const CKM = (M = 1.5, Re = 3000.0, ReTau = 222.0, rhoWall = 1.355, Bq = -0.049, Tc = 1.378, Pr = 0.7, gamma = 1.4)

function ckmChannel(N; tAverage = 100.0, tEnd = 300.0, report = 10.0, wall = Oblique.EquilibriumWall())
  L     = (4pi, 2.0, 4pi / 3)
  gamma = CKM.gamma
  gas   = Oblique.IdealGas(Cp = gamma / (gamma - 1), gamma = gamma)      # R = 1
  Tw    = 1 / (gamma * CKM.M^2)
  muW   = 1 / CKM.Re
  uTau  = CKM.ReTau * muW / CKM.rhoWall
  force = CKM.rhoWall * uTau^2                                         # rho_b = 1, h = 1
  fluid = Oblique.NewtonianFluid(law = Oblique.PowerLawViscosity(mu = muW, Tref = Tw, n = 0.7), Pr = CKM.Pr)
  physics = Oblique.NavierStokes(dim = 3, thermo = gas, transport = fluid, source = Oblique.UniformForce((force, 0.0, 0.0)))
  space   = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanAlbada(),
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected())
  problem, scheme = Oblique.Problem(physics, space), Oblique.SSPRK3()
  grid = channelGrid(N, L, problem, scheme, side -> Oblique.NoSlipWall(temperature = Tw, model = wall))
  own, ys, row = rows(grid)
  Lay = Oblique.layout(physics)
  avg = Oblique.RunningAverage([Oblique.DensityField(), Oblique.ConservedField(Lay.irhou[1]),
                                Oblique.TemperatureField()]; start = tAverage, every = 10)
  samples = Ref(0); shear = Ref(0.0); heat = Ref(0.0)
  sample = function (integ, n)
    integ.t >= tAverage || return
    samples[] += 1
    b, t = Oblique.surfaceLoads(integ, :bottom), Oblique.surfaceLoads(integ, :top)
    shear[] += (b.force[1] + t.force[1]) / (2 * L[1] * L[3])
    heat[]  += (b.heat + t.heat) / (2 * L[1] * L[3])
  end
  bulk(integ) = sum(integ.U[c, Lay.irhou[1]] * Oblique.cellVolume(grid, c) for c in own) / (2 * L[1] * L[3])
  progress = function (integ, n)
    @printf("  t %7.2f  step %6d  dt %.2e  rho_b U_b %.4f\n", integ.t, integ.step, integ.dt, bulk(integ))
    flush(stdout)
  end
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces)),
                   exec = execBackend(), control = Oblique.StepControl(cfl = 0.5),
                   callbacks = (avg, Oblique.Callback(Oblique.EveryStep(10), sample),
                                Oblique.Callback(Oblique.EveryTime(report), progress)))
  noise = Oblique.TurbulentVelocity(k -> k^4 * exp(-2 * (k / 4)^2); lengths = L, kmax = 8, seed = 3)
  fill!(integ.U, 0.0)
  Tc = CKM.Tc * Tw
  for c in own
    x = Oblique.cellCentroid(grid, c)
    n, damp = noise(x), 0.05 * (1 - x[2]^2)
    T = Tw + (Tc - Tw) * (1 - x[2]^2)
    P = 1.0 * Tw * 1.2                                                 # rho about 1
    u = 1.15 * (1 - x[2]^8) + damp * n[1]
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, P / T, [u, damp * n[2], damp * n[3]], T, Float64[])
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  m = zeros(N[2], 3)
  if avg.weight > 0
    mRho  = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.DensityField()))
    mRhoU = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.ConservedField(Lay.irhou[1])))
    mT    = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.TemperatureField()))
    for (k, c) in enumerate(own)
      j = row[k]
      m[j, 1] += mRho[c]
      m[j, 2] += mRhoU[c]
      m[j, 3] += mT[c]
    end
    m ./= (N[1] * N[3])
  end
  return (; N, ys, mean = m, tau = shear[] / max(samples[], 1), heat = heat[] / max(samples[], 1), Tw, muW,
          gas, steps = integ.step, seconds = time() - t0)
end

function ckmReport(label, run)
  NY = run.N[2]
  rho, rhou, T = run.mean[:, 1], run.mean[:, 2], run.mean[:, 3]
  rhob, Ub = sum(rho) / NY, sum(rhou) / sum(rho)
  Tc = (T[NY ÷ 2] + T[NY ÷ 2 + 1]) / 2
  rhoW = rho[1] * T[1] / run.Tw                         # the first cell's pressure at the wall's temperature
  uTau = sqrt(run.tau / rhoW)
  Bq   = -run.heat / (rhoW * run.gas.Cp * uTau * run.Tw)
  line = @sprintf("%-44s U_b %.3f  Re_b %.0f  Re_tau %.0f  B_q %+.3f  T_c/T_w %.3f  rho_w/rho_b %.3f  %d steps %.0f s",
                  label, Ub, rhob * Ub / run.muW, rhoW * uTau / run.muW, Bq, Tc / run.Tw, rhoW / rhob,
                  run.steps, run.seconds)
  println(line)
  return line
end

## The default run: the channel at Re_tau 2000 on 32 x 40 x 32 with Spalding's law, to t = 1,
## which a job running one row of the study skips.
if isempty(get(ENV, "OBLIQUE_ROW", ""))
  println("the channel at Re_tau 2000 on 32 x 40 x 32, Spalding's law, no subgrid model:")
  start = channel(2000, (32, 40, 32), Oblique.WallFunction(), Oblique.NoSubgrid(); tAverage = Inf, tEnd = 1.0, report = 0.25)
  @printf("  %d steps in %.0f s\n", start.steps, start.seconds)
end

## The study: every row, or the one 'OBLIQUE_ROW' names.
const ROWS = [(Re, N, wname, wall, sname, sgs)
              for (Re, N) in ((395, (48, 8, 48)), (1000, (48, 20, 48)), (2000, (48, 40, 48)), (5200, (48, 52, 48)))
              for (wname, wall) in (("Spalding", Oblique.WallFunction()), ("equilibrium", Oblique.EquilibriumWall()))
              for (sname, sgs) in (("none", Oblique.NoSubgrid()), ("WALE", Oblique.WALE()))]

if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  out = "outChannelWallModel3D"
  mkpath(out)
  rowArg = get(ENV, "OBLIQUE_ROW", "")
  picks = isempty(rowArg) ? (1:length(ROWS) + 1) : [parse(Int, rowArg)]
  for k in picks
    line = if k <= length(ROWS)
      Re, N, wname, wall, sname, sgs = ROWS[k]
      report(@sprintf("Re_tau %d, %s, %s, %s", Re, join(N, " x "), wname, sname), channel(Re, N, wall, sgs))
    elseif k == length(ROWS) + 1
      ckmReport("Coleman, Kim and Moser A, 48 x 8 x 32", ckmChannel((48, 8, 32)))
    else
      error("OBLIQUE_ROW is ", k, "; the study's rows are 1 to ", length(ROWS) + 1, ".")
    end
    open(io -> println(io, k, "  ", line), joinpath(out, "rows.txt"), "a")
  end
end
