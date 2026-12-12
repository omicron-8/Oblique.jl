# A premixed flame in decaying turbulence: a one-step flame standing in a
# stream of fresh gas, first laminar, its speed and thickness against the mesh,
# then wrinkled by turbulence that decays around it, its consumption speed and
# its length against the turbulence's intensity.
#
# THE GAS. The reacting gas of 'detonation_1D.jl', one-step Arrhenius kinetics,
# omega = rho A exp(-Ta/T)(1 - Y), fresh at 300 K and 1 bar and burnt at 1300 K
# (Q = 1e6 J/kg, Cp = 1000 J/(kg K), Ta = 5000 K, A = 5.5e8 /s), with a
# viscosity of 2.5e-4 Pa s at Pr 0.72 and unit Lewis number. A compressible run
# steps at the sound speed, about c / S_L steps a cell the flame crosses, so the
# flame is a fast and thin one, to keep the runs short.
#
# THE RUN. The finite-difference space, PointValueFD: KEEP's split flux of
# order 6 and the transport terms at the same order, with no shock capturing,
# SSPRK3 at a CFL number of 1.0. The fresh gas enters through a
# NonReflectingInlet at the flame's speed and the burnt gas leaves through a
# NonReflectingOutlet. The inlet holds its velocity stiffly (sigma = 40): a
# flame standing in a stream needs the stream's speed held, and at the default
# sigma = 0.25 the inflow drifted with the burning rate's transient, and the
# flame with it, out through the inlet.
#
# PART 1, THE LAMINAR FLAME, in a tube 0.8 mm long: the consumption speed, the
# reaction's integral over the fresh gas's density, and the thermal thickness,
# the temperature's rise over its largest gradient, the gradient of order 6
# and its peak read on its interpolant. The default run lights the flame from a
# tanh on the strip's mesh and runs 100 us. The study starts every mesh from a
# profile converged at 2 um and runs 30 us, averaging the speed over the last
# 10 us: after a start the gas column between the stiff inlet and the outlet
# rings, the speed swinging by 2% at 20 us and by 1e-4 m/s 30 us after a start
# this near its answer. The flame stands far from both ends, so their closures,
# second order, see uniform gas, and the flame converges at the space's order:
#
#   order   speed, m/s, at h = 8, 4, 2, 1 um          thickness, um
#     2     17.4121  17.3597  17.3460  17.3426      43.005 42.960 43.044 43.066
#     4     17.3361  17.3410  17.3414  17.3414      43.314 43.075 43.073 43.073
#     6     17.3409  17.3414  17.3414  17.3414      43.344 43.080 43.073 43.073
#     8     17.3430  17.3414  17.3414  17.3414      43.353 43.080 43.074 43.073
#
# S_L = 17.3414 m/s and delta_L = 43.073 um, its time delta_L / S_L 2.48 us.
# Order 2's speed converges at 1.94 and 1.98 and order 4's at 3.5 and 4.3;
# orders 6 and 8, 0.003% and 0.009% off at 8 um, five cells to the thickness,
# are within 4e-5 m/s of the finest at 4 um and 6e-6 at 2 um, the
# measurement's floor. At 8 um the
# thickness is 0.6% high at every order above 2, read from so few cells, and
# within 2e-4 by 4 um. The fresh gas reacts slowly at 300 K, adding about
# 0.01 m/s to the speed from the inlet to the flame, alike on every mesh.
#
# PART 2, THE TURBULENT FLAME, on a strip 1.6 by 0.8 mm periodic across, the
# laminar flame across it at x = 0.8 mm, and a solenoidal velocity filling the
# strip but beside its ends, from a streamfunction whose spectrum peaks at a
# wavelength of 0.4 mm, about 9 flame thicknesses, scaled to an initial
# intensity u'. Smaller eddies die before they wrinkle the flame: at 0.1 mm
# the turbulence lost two thirds of its intensity in one flame time. Every half
# flame time the run prints the consumption speed Sc/SL, the flame's length,
# the Y = 1/2 isoline's, over the strip's width, A/Ly, their ratio, the
# transverse velocity's rms in the fresh gas, v'/SL, and the composition's
# range. The largest length in four flame times (h = 8 um, four threads):
#
#   u'/SL    peak A/Ly   at t/tau   Sc/SL there   ratio   steps    time
#     1       1.127        2.5        1.080       0.96     4924    93 s
#     2       1.312        2.0        1.200       0.91     5038   103 s
#     4       2.282        4.0        2.013       0.88     5158    97 s
#
# The flame lengthens with the intensity and, as the turbulence decays,
# shortens again; at u'/SL = 4 the turbulence still holds 2.1 SL at four flame
# times and the length is rising. The consumption speed follows the length,
# Damkohler's flamelet ratio, 2% to 18% below it, except at u'/SL = 4 at two
# flame times, where the ratio is 1.16 and the length then falls by 0.19 in
# half a flame time.
# The composition stays within [5e-6, 1], and counted at u'/SL = 4 the
# reacting gas's clamp never acted: the split form holds the flame without a
# filter. The mesh: from part 1's converged flame, the strip on h = 4 um is
# h = 8 um's to 0.37% in Sc/SL and 0.12% in A/Ly over the four flame times,
# both peaking at 1.307. From the flame lit on each mesh instead the two
# differed by 1.4%, which is the starts' difference.
#
# PAST THE TURBULENCE. Run on to eight flame times at u'/SL = 2, the length
# grows from 1.24 to 2.71 while the turbulence falls from 0.89 SL to 0.42 SL:
# the flame's own Darrieus-Landau instability, which a strip 19 flame
# thicknesses wide does not suppress, folds it with nothing left to drive it.
# So the turbulence's measure is its first four flame times.
#
#     OBLIQUE_STUDIES=1 julia -t 4 flame_turbulence_2D.jl     # but 1 um, order 8 and part 2's mesh and last rows
#     OBLIQUE_STUDIES=all julia -t 4 flame_turbulence_2D.jl   # the whole study
#
# run the study, in about 20 minutes on four threads, and with its finest rows
# in about an hour. The default run takes 5 minutes on one thread.

using Oblique
using Printf

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"

# --- The gas and the flame. ----------------------------------------------------
const P0, T0, TA, AR = 1.0e5, 300.0, 5.0e3, 5.5e8
const GAS  = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
const MU   = 2.5e-4
const RHO0 = P0 / (Oblique.gasConstant(GAS; Y = [0.0]) * T0)
const SL   = 17.34       # m/s, the laminar flame's speed (part 1's study)
const LEN  = 0.8e-3      # the tube's length, and the strip's width

physics(dim) = Oblique.NavierStokes(dim = dim, thermo = GAS, nScalars = 1,
                                source = Oblique.OneStepReaction(A = AR, Ta = TA),
                                transport = Oblique.CompositeTransport(
                                  Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(MU), Pr = 0.72),
                                  Oblique.FickianDiffusion(diffusivity = MU / (RHO0 * 0.72))))
space(order) = Oblique.PointValueFD(order = order, flux = Oblique.KEEPFlux())
execution()  = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

# The reaction's integral over the fresh gas's density, per unit of the flame's
# projected area: its consumption speed.
reactionRate(rho, T, Y) = rho * AR * exp(-TA / T) * (1 - Y)

# Six-point Lagrange interpolation of samples on a uniform lattice, which moves
# a profile from one mesh to another at the scheme's order.
function resample(xs, vs, x)
  h = xs[2] - xs[1]
  i = clamp(floor(Int, (x - xs[1]) / h) + 1, 3, length(xs) - 3)
  s = 0.0
  for j = i-2:i+3
    w = 1.0
    for k = i-2:i+3
      k == j || (w *= (x - xs[k]) / (xs[j] - xs[k]))
    end
    s += w * vs[j]
  end
  return s
end

# The thermal thickness of a profile: the temperature's rise over its largest
# gradient, the gradient of order 6 and its peak found on its interpolant.
function thermalThickness(x, T, h)
  dT = zeros(length(T))
  for i = 4:length(T) - 3
    dT[i] = (45 * (T[i + 1] - T[i - 1]) - 9 * (T[i + 2] - T[i - 2]) + (T[i + 3] - T[i - 3])) / (60h)
  end
  i = argmax(dT)
  peak = maximum(resample(x, dT, x[i] + s * h) for s in range(-1.0, 1.0, length = 401))
  return (T[end] - T0) / peak
end

# --- Part 1: the laminar flame. --------------------------------------------------
# A flame standing in a stream at SL, entering at x = 0: lit from a tanh at
# x = 0.35 mm, or started from 'start', a profile (x, rho, u, p, Y). Returns the
# consumption speed every microsecond, the thickness at the end and the final
# profile.
function laminarFlame(order, h; start = nothing, tEnd)
  ph   = physics(1)
  L    = Oblique.layout(ph)
  grid = Oblique.CartesianGrid([round(Int, LEN / h)], [0.0], [LEN])
  Oblique.setBC!(grid, :left, Oblique.NonReflectingInlet(velocity = [SL], temperature = T0, Y = [0.0],
                                                 length = LEN, sigma = 40.0))
  Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = P0, length = LEN))
  own = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  speeds = Float64[]
  record(integ, n) = push!(speeds, sum(reactionRate(integ.U[c, L.irho], integ.V[c, L.iT],
                                                    integ.V[c, L.iY[1]]) * h for c in own) / RHO0)
  integ = Oblique.init(Oblique.Problem(ph, space(order)), Oblique.SSPRK3(), grid;
                   ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 1.0, endPolicy = Oblique.LandOnEnd()),
                   callbacks = (Oblique.Callback(Oblique.EveryTime(1.0e-6), record),))
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    if start === nothing
      Y   = 0.5 * (1 + tanh((x - 0.35e-3) / 21.5e-6))
      T   = T0 + 1000 * Y
      rho = P0 / (Oblique.gasConstant(GAS; Y = [Y]) * T)
      u   = RHO0 * SL / rho
    else
      rho, u, p, Y = (resample(start.x, getfield(start, k), x) for k in (:rho, :u, :p, :Y))
      T = p / (rho * Oblique.gasConstant(GAS; Y = [Y]))
    end
    Oblique.setConservedFromPrimitive!(ph, integ.U, c, rho, [u], T, [Y])
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  x = [Oblique.cellCentroid(grid, c)[1] for c in own]
  profile = (x = x, rho = [integ.U[c, L.irho] for c in own], u = [integ.V[c, L.iu[1]] for c in own],
             p = [integ.V[c, L.iP] for c in own], Y = [integ.V[c, L.iY[1]] for c in own])
  return (speeds = speeds, thickness = thermalThickness(x, [integ.V[c, L.iT] for c in own], h),
          profile = profile, steps = integ.step, seconds = time() - t0)
end

lastMean(v, n) = sum(v[end-n+1:end]) / n

## Part 1, the default: the flame lit on the strip's mesh.
const H = 8.0e-6
lit = laminarFlame(6, H; tEnd = 1.0e-4)
const DELTA = lit.thickness
const FLAME_TIME = DELTA / SL
@printf("laminar flame, order 6, h = %.0f um: consumption speed %.4f m/s (the last 20 us), thickness %.2f um, flame time %.2f us   %d steps  %.0f s\n",
        H * 1e6, lastMean(lit.speeds, 20), DELTA * 1e6, FLAME_TIME * 1e6, lit.steps, lit.seconds)

## Part 1, the study: the speed and thickness against the mesh, at each order.
if STUDIES
  # The flame converged at 2 um, from which every row starts.
  ref = laminarFlame(6, 2.0e-6; tEnd = 2.0e-4).profile
  spacings = FINEST ? (8.0e-6, 4.0e-6, 2.0e-6, 1.0e-6) : (8.0e-6, 4.0e-6, 2.0e-6)
  for order in (FINEST ? (2, 4, 6, 8) : (2, 4, 6))
    rows = [laminarFlame(order, h; start = ref, tEnd = 3.0e-5) for h in spacings]
    @printf("order %d   speed %s m/s   thickness %s um\n", order,
            join([@sprintf("%.6f", lastMean(r.speeds, 10)) for r in rows], " "),
            join([@sprintf("%.4f", r.thickness * 1e6) for r in rows], " "))
  end
end

# --- Part 2: the turbulent flame. -----------------------------------------------
const LX, LY, XF = 2LEN, LEN, LEN            # the strip, and the flame's place
const XA, XB, XR = 0.15e-3, 1.45e-3, 0.03e-3  # where the turbulence is, and its edges

# A deterministic generator, so the field is the same on any Julia.
mutable struct Generator
  state :: UInt64
end
uniform!(g::Generator) = (g.state = g.state * 0x5851f42d4c957f2d + 0x14057b7ef767814f;
                          Float64(g.state >> 11) / 2.0^53)

# The streamfunction's modes on the strip's lattice of wavenumbers, each with
# its amplitude and a random phase, for the energy spectrum
# E(k) ~ (k/k0)^4 exp(-2 (k/k0)^2).
function streamModes(k0)
  g = Generator(0x2545f4914f6cdd1d)
  modes = NTuple{4,Float64}[]
  for m = -16:16, n = 0:16
    (n == 0 && m <= 0) && continue
    kx, ky = 2pi * m / LX, 2pi * n / LY
    k = hypot(kx, ky)
    push!(modes, (kx, ky, sqrt((k / k0)^4 * exp(-2 * (k / k0)^2) / k) / k, 2pi * uniform!(g)))
  end
  return modes
end

# The velocity of the streamfunction times a window W(x) that is one inside
# [XA, XB] and falls to zero beside the inlet and the outlet, u = d(W psi)/dy,
# v = -d(W psi)/dx, so it is free of divergence.
window(x)  = (1 + tanh((x - XA) / XR)) * (1 + tanh((XB - x) / XR)) / 4
dwindow(x) = ((1 - tanh((x - XA) / XR)^2) * (1 + tanh((XB - x) / XR)) -
              (1 + tanh((x - XA) / XR)) * (1 - tanh((XB - x) / XR)^2)) / (4XR)
function turbulence(modes, x, y)
  psi, psix, psiy = 0.0, 0.0, 0.0
  for (kx, ky, a, phase) in modes
    s, c = sincos(kx * x + ky * y + phase)
    psi += a * c; psix -= a * kx * s; psiy -= a * ky * s
  end
  return window(x) * psiy, -(dwindow(x) * psi + window(x) * psix)
end

# The length of the Y = 1/2 isoline, by marching squares over the cell centres,
# across the periodic sides too.
function flameLength(Y, h)
  nx, ny = size(Y)
  len = 0.0
  for i = 1:nx-1, j = 1:ny
    jn = j == ny ? 1 : j + 1
    corners = ((0.0, 0.0, Y[i, j]), (1.0, 0.0, Y[i+1, j]), (1.0, 1.0, Y[i+1, jn]), (0.0, 1.0, Y[i, jn]))
    cuts = NTuple{2,Float64}[]
    for e = 1:4
      (xa, ya, a), (xb, yb, b) = corners[e], corners[e % 4 + 1]
      if (a < 0.5) != (b < 0.5)
        s = (0.5 - a) / (b - a)
        push!(cuts, (xa + s * (xb - xa), ya + s * (yb - ya)))
      end
    end
    for k = 1:2:length(cuts) - 1
      len += hypot(cuts[k][1] - cuts[k+1][1], cuts[k][2] - cuts[k+1][2]) * h
    end
  end
  return len
end

# The strip on spacing h, the turbulence's intensity u'/SL, to tEnd: every half
# flame time the consumption speed and the flame's length over the strip's
# width, the transverse velocity's rms in the fresh gas, and the composition's
# range.
function turbulentFlame(h, intensity, laminar; tEnd, output = false)
  ph      = physics(2)
  L       = Oblique.layout(ph)
  problem = Oblique.Problem(ph, space(6))
  scheme  = Oblique.SSPRK3()
  nx, ny  = round(Int, LX / h), round(Int, LY / h)
  grid = Oblique.partitionedGrid(Oblique.CartesianDecomposition([nx, ny], [0.0, 0.0], [LX, LY]; nRanks = 1,
                                                        periodic = (false, true),
                                                        haloDepth = Oblique.haloDepth(problem, scheme)), 0)
  Oblique.setBC!(grid, :left, Oblique.NonReflectingInlet(velocity = [SL, 0.0], temperature = T0, Y = [0.0],
                                                 length = LX, sigma = 40.0))
  Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = P0, length = LX))
  own = Oblique.ownedCells(grid)
  ij(c) = (x = Oblique.cellCentroid(grid, c); (round(Int, x[1] / h + 0.5), round(Int, x[2] / h + 0.5)))

  rows = NamedTuple[]
  record = function (integ, n)
    w, vv, nf, Ymin, Ymax = 0.0, 0.0, 0, Inf, -Inf
    Yc = zeros(nx, ny)
    for c in own
      Y = integ.V[c, L.iY[1]]
      w += reactionRate(integ.U[c, L.irho], integ.V[c, L.iT], Y) * h^2
      Yc[ij(c)...] = Y
      Ymin, Ymax = min(Ymin, Y), max(Ymax, Y)
      if Y < 0.01 && Oblique.cellCentroid(grid, c)[1] > XA + 2XR
        vv += integ.V[c, L.iu[2]]^2
        nf += 1
      end
    end
    row = (t = integ.t / FLAME_TIME, speed = w / (RHO0 * LY) / SL, length = flameLength(Yc, h) / LY,
           v = sqrt(vv / max(nf, 1)) / SL, Ymin = Ymin, Ymax = Ymax)
    push!(rows, row)
    @printf("  t/tau %5.2f   Sc/SL %.4f   A/Ly %.4f   ratio %.4f   v'/SL %.3f   Y in [%.1e, 1 %+.1e]\n",
            row.t, row.speed, row.length, row.speed / row.length, row.v, Ymin, Ymax - 1)
  end
  collection = Oblique.PVDCollection("outFlameTurbulence2D", "flame")
  snapshot = function (integ, n)
    nc = integ.grid.nCells
    Oblique.outputVTK(integ.grid, n, "outFlameTurbulence2D",
                  [(var = view(integ.V, 1:nc, L.iT), name = "Temperature[K]"),
                   (var = view(integ.V, 1:nc, L.iY[1]), name = "Progress"),
                   (var = view(integ.V, 1:nc, L.iP), name = "Pressure[Pa]")],
                  [(var = view(integ.V, 1:nc, L.iu), name = "Velocity[m/s]")];
                  collection = collection, timestep = integ.t)
  end
  callbacks = (Oblique.Callback(Oblique.EveryTime(FLAME_TIME / 2), record),)
  output && (callbacks = (callbacks..., Oblique.Callback(Oblique.EveryTime(FLAME_TIME), snapshot)))
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 1.0, endPolicy = Oblique.LandOnEnd()),
                   exec = execution(), callbacks = callbacks)

  # The laminar flame moved to XF, and the turbulence on top, scaled to its
  # intensity over the window's plateau.
  front = laminar.x[findfirst(>(0.5), laminar.Y)]
  modes = streamModes(2pi * 2 / LY)
  plateau = [Oblique.cellCentroid(grid, c) for c in own if window(Oblique.cellCentroid(grid, c)[1]) > 0.99]
  scale = intensity * SL / sqrt(sum(sum(abs2, turbulence(modes, x...)) / 2 for x in plateau) / length(plateau))
  for c = 1:grid.nCells
    x, y = Oblique.cellCentroid(grid, c)
    xl = clamp(x - XF + front, laminar.x[1], laminar.x[end])
    rho, u, p, Y = (resample(laminar.x, getfield(laminar, k), xl) for k in (:rho, :u, :p, :Y))
    du, dv = scale .* turbulence(modes, x, y)
    Oblique.setConservedFromPrimitive!(ph, integ.U, c, rho, [u + du, dv], p / (rho * Oblique.gasConstant(GAS; Y = [Y])),
                                   [Y])
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  return (rows = rows, steps = integ.step, seconds = time() - t0)
end

function summary(label, run)
  turbulent = [r for r in run.rows if r.t <= 4.01]
  i = argmax([r.length for r in turbulent])
  @printf("%-28s peak A/Ly %.3f at t/tau %.1f, Sc/SL %.3f there   %d steps  %.0f s\n", label,
          turbulent[i].length, turbulent[i].t, turbulent[i].speed, run.steps, run.seconds)
end

## Part 2, the default: u'/SL = 2 on the strip's mesh, to four flame times.
println("\nturbulent flame, u'/SL = 2, h = $(round(Int, H * 1e6)) um:")
runs = Dict{String,Any}()
runs["u'/SL = 2"] = turbulentFlame(H, 2.0, lit.profile; tEnd = 4FLAME_TIME, output = true)
summary("u'/SL = 2, h = 8 um", runs["u'/SL = 2"])

## Part 2, the study: the intensity, the mesh, and the flame past the turbulence.
if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  for intensity in (1.0, 4.0)
    label = "u'/SL = $(round(Int, intensity))"
    println("\nturbulent flame, $label, h = 8 um:")
    runs[label] = turbulentFlame(H, intensity, lit.profile; tEnd = 4FLAME_TIME)
    summary("$label, h = 8 um", runs[label])
  end
  if FINEST
    # The mesh: both spacings from part 1's converged flame, so the start
    # differs between them by the mesh alone.
    for h in (H, H / 2)
      label = "u'/SL = 2, h = $(round(Int, h * 1e6)) um, converged start"
      println("\nturbulent flame, $label:")
      runs[label] = turbulentFlame(h, 2.0, ref; tEnd = 4FLAME_TIME)
      summary(label, runs[label])
    end
    println("\nturbulent flame, u'/SL = 2, h = 8 um, past the turbulence:")
    runs["u'/SL = 2, to 8 tau"] = turbulentFlame(H, 2.0, lit.profile; tEnd = 8FLAME_TIME)
  else
    println("(the 4 um strip and the run to eight flame times are skipped; OBLIQUE_STUDIES=all runs them)")
  end
end

##
using Plots

pS = plot(xlabel = "t / flame time", ylabel = "Sc/SL, A/Ly", legend = :topleft)
for (label, run) in sort(collect(runs); by = first)
  plot!(pS, [r.t for r in run.rows], [r.speed for r in run.rows], label = "Sc/SL, $label", lw = 2)
  plot!(pS, [r.t for r in run.rows], [r.length for r in run.rows], label = "A/Ly, $label", lw = 1, ls = :dash)
end
pS
