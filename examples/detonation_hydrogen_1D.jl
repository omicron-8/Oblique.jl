# A detonation in hydrogen, oxygen and argon, 2:1:7 by mole at 298 K and
# 6.67 kPa, the mixture of Oran, Weber, Stefaniw, Lefebvre & Anderson (1998),
# on Li et al.'s mechanism, against Chapman and Jouguet's speed from Cantera's
# equilibrium and the ZND structure ('test/data/cantera/detonations', made by
# 'make.py'): D_CJ = 1616.65 m/s, the von Neumann state 1901.6 K and 174.6 kPa,
# the induction length 1.729 mm to the peak heating of a constant-volume
# reactor of the structure's state (1.659 mm to the peak thermicity).
#
# The run starts from the ZND structure in the laboratory's frame, the shock at
# 0.2 m moving into fresh gas at rest, the gas behind it moving at D - w, and
# the structure carried until the burnt gas moves at 0.95 of its speed relative
# to the wave, 120 induction lengths behind the shock. The recombination at
# this pressure is slow: 90% of that speed is reached 58 induction lengths
# behind, 99% at 0.87 m. Behind the structure an 'Inlet' holds its last state.
# Signals from there reach the front at c - w, 45 m/s near the end, so over a
# run of 40 us the front sees its own structure alone: an unsupported start
# from a closed end, the structure cut at ten induction lengths, decayed to 14%
# slow, the rarefaction from the wall catching the wave where the flow behind
# it is still subsonic. The space is HLLC with van Leer's limiter on the
# primitive variables, or the finite-difference space at order 6 under KEEP's
# flux with its shock capturing, each with the positivity limiter, which keeps
# every partial density non-negative, SSPRK3 inside 'Strang' with
# Rodas5P. The front is where the pressure crosses halfway from the fresh gas's
# to the von Neumann pressure; its speed is fitted over the run's second half,
# and the induction length is the distance from it to the peak heating of the
# cells' own reactors.
#
# MEASURED over 40 us, the speed against D_CJ and the induction length against
# the structure's, on four threads:
#
#   space            cells an induction length   D, m/s              induction, mm    steps   time
#   finite volumes        5                      1634.48 (+1.10%)    0.748 (-57%)       520    31 s
#                        10                      1609.50 (-0.44%)    1.982 (+15%)      1000    61 s
#                        20                      1615.26 (-0.086%)   1.879 (+8.7%)     1960   133 s
#                        40                      1615.46 (-0.074%)   1.808 (+4.6%)     3885   499 s
#   order 6               5                      1635.83 (+1.19%)    0.697 (-60%)       800    65 s
#                        10                      1617.09 (+0.027%)   1.676 (-3.1%)     1560    62 s
#                        20                      1616.60 (-0.003%)   1.777 (+2.8%)     3085   218 s
#                        40                      1616.24 (-0.025%)   1.734 (+0.3%)     6164   825 s
#
# and over 100 us in a tube 0.4 m long, the split step against the explicit
# route, the finite volumes on meshes as coarse as the induction zone and
# coarser:
#
#   cells an induction length   split, D against D_CJ   explicit (its steps)
#      2                        +0.564%                 +0.562% (75566)
#      1                        +0.597%                 +0.595% (75708)
#      0.5                      -0.133%                 -0.132% (74994)
#      0.25                     -1.019%                 -1.010% (74774)
#      0.1                      +2.948%                 +2.894% (94446)
#
# - From 10 cells an induction length the speed is within 0.5% of Chapman and
#   Jouguet's, and at order 6 within 0.03%, the fit's own scatter; the
#   finite volumes' induction length converges at first order, order 6's to
#   0.3% at 40. On 5 cells the front is still overdriven at 40 us, relaxing
#   from its start on a coarse mesh, its heating moved toward the shock. The
#   temperature behind the front on 20 cells is within 1.5% of the structure's
#   from half an induction length on.
# - On Burks and Oran's mechanism without ozone, Oran et al.'s own
#   ('OBLIQUE_MECH=burksoran1981'), Cantera's D_CJ is 1617.76 m/s and its induction
#   length 1.462 mm: the finite volumes on 20 cells an induction length give
#   1615.84 m/s (-0.118%) and 1.600 mm (+9.5%), as on Li et al.'s.
# - The split step is the explicit route to 0.06% on every mesh, down to a
#   tenth of a cell an induction length: the coarse front's error is the
#   mesh's, the same under both, and LeVeque and Yee's front moving a cell a
#   step does not appear. The induction time, 4.2 us, is as long as a step
#   even on the coarsest mesh. The explicit route takes 75 000 steps where the
#   split step takes 40 to 520, its step the chemistry's, about 1.3e-9 s.
# - The positivity limiter keeps every partial density non-negative. Under
#   the finite volumes the mixture's clamp never acts on this run, with the
#   limiter or without; at order 6 on 20 cells it acts 444 times with it, the
#   worst partial density -2e-38 of the density, and 17 633 times without,
#   the worst -6e-24, the speed the same to every printed digit.
#
#     OBLIQUE_STUDIES=1 julia -t 4 detonation_hydrogen_1D.jl     # but the 40-cell rows
#     OBLIQUE_STUDIES=all julia -t 4 detonation_hydrogen_1D.jl   # the whole study
#     OBLIQUE_MECH=burksoran1981 julia -t 4 detonation_hydrogen_1D.jl   # on Oran et al.'s mechanism
#
# run the study, in 20 minutes on four threads, and with its 40-cell rows in
# 45. The default run, the finite volumes on 20 cells an induction length for
# 40 us, takes 3 minutes on four threads.

using Oblique
using Printf

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"

const DATA = joinpath(@__DIR__, "..", "test", "data")

# A detonation of 'test/data/cantera/detonations': its species, the fresh
# state, the Chapman-Jouguet and von Neumann states, the induction lengths and
# the ZND structure, a point each t, x, T, p, rho, w, the thermicity and the
# mass fractions.
function readDetonation(name)
  d = Dict{String,Any}("points" => Vector{Vector{Float64}}())
  for line in eachline(joinpath(DATA, "cantera", "detonations", name * ".txt"))
    startswith(line, "#") && continue
    t = split(line)
    if t[1] == "species"
      d["species"] = String.(t[2:end])
    elseif t[1] == "point"
      push!(d["points"], parse.(Float64, t[2:end]))
    else
      d[t[1]] = parse.(Float64, t[2:end])
    end
  end
  return d
end

# Linear interpolation of a profile at x, held beyond its ends.
function interpolate(xs, vs, x)
  x <= xs[1] && return vs[1]
  x >= xs[end] && return vs[end]
  i = searchsortedlast(xs, x)
  s = (x - xs[i]) / (xs[i + 1] - xs[i])
  return vs[i] + s * (vs[i + 1] - vs[i])
end

# The mechanism, 'OBLIQUE_MECH': Li et al.'s ('li2003', the default) or Burks and
# Oran's without ozone, Oran et al.'s own ('burksoran1981'), each with Cantera's
# detonation of it.
const MECHANISM = get(ENV, "OBLIQUE_MECH", "li2003")
MECHANISM in ("li2003", "burksoran1981") || error("OBLIQUE_MECH is li2003 or burksoran1981, not ", MECHANISM)
const MECH = Oblique.readCantera(joinpath(DATA, "mechanisms", MECHANISM, MECHANISM * ".yaml"))
const ZND  = readDetonation(MECHANISM * "_H2-O2-7Ar_6670Pa")

spaceOf(name) = name === :fd6 ?
  Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), positivity = Oblique.PositivityLimiter(),
                   shocks = Oblique.ShockCapturing(flux = Oblique.HLLCFlux())) :
  Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                   gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                   positivity = Oblique.PositivityLimiter())

execution() = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

# The detonation on 'perInduction' cells an induction length, in a tube of
# length 'len' with the shock at 'xs', run to 'tEnd'. 'route' is :split, the
# reaction split around the flow's step, or :explicit, the reaction in each
# stage with the chemical limit on the step.
function detonationRun(perInduction; tEnd = 4.0e-5, route = :split, space = :fv, len = 0.28, xs = 0.2,
                       cfl = 0.5, outputs = 40)
  N   = length(MECH.species)
  gas = Oblique.IdealGasMixture(MECH)
  kin = Oblique.Kinetics(MECH)
  physics = Oblique.Euler(dim = 1, thermo = gas, source = kin)
  L   = Oblique.layout(physics)
  xi  = ZND["induction"][4]
  h   = xi / perInduction
  grid = Oblique.CartesianGrid([round(Int, len / h)], [0.0], [len])
  D   = ZND["cj"][1]
  pts = ZND["points"]
  px  = [p[2] for p in pts]
  last = pts[end]
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = last[4], density = last[5], velocity = [D - last[6]],
                                    Y = last[8:end]))
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  scheme = route === :explicit ? Oblique.SSPRK3() : Oblique.Strang(Oblique.SSPRK3())
  integ = Oblique.init(Oblique.Problem(physics, spaceOf(space)), scheme, grid; exec = execution(),
                   ws = Oblique.Workspace((200 + 40 * N) * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = cfl, endPolicy = Oblique.LandOnEnd()))
  fresh = ZND["initial"]
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    if x > xs
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, fresh[3], [0.0], fresh[1], fresh[4:end])
    else
      s   = xs - x
      Y   = [interpolate(px, [p[7 + j] for p in pts], s) for j = 1:N]
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, interpolate(px, [p[5] for p in pts], s),
                                     [D - interpolate(px, [p[6] for p in pts], s)],
                                     interpolate(px, [p[3] for p in pts], s), Y ./ sum(Y))
    end
  end
  Oblique.sync!(integ)
  own  = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  x    = [Oblique.cellCentroid(grid, c)[1] for c in own]
  pmid = (fresh[2] + ZND["vn"][2]) / 2
  front() = begin
    i = findlast(c -> integ.V[c, L.iP] > pmid, own)
    p1, p2 = integ.V[own[i], L.iP], integ.V[own[i + 1], L.iP]
    x[i] + (pmid - p1) / (p2 - p1) * (x[i + 1] - x[i])
  end
  times, fronts = Float64[], Float64[]
  t0 = time()
  for k = 1:outputs
    Oblique.solve!(integ, k * tEnd / outputs)
    push!(times, integ.t)
    push!(fronts, front())
  end
  seconds = time() - t0
  fit(r) = (tm = sum(times[r]) / length(r); xm = sum(fronts[r]) / length(r);
            sum((times[r] .- tm) .* (fronts[r] .- xm)) / sum((times[r] .- tm) .^ 2))
  speed = fit(outputs ÷ 2 + 1 : outputs)

  # The induction length: the front to the peak heating of the cells' own
  # constant-volume reactors, a parabola through the three cells about it.
  xf = fronts[end]
  reactor = Oblique.Reactor(kin.table, gas, zeros(N), zeros(N))
  rates = zeros(N + 1)
  heat = map(own) do c
    Oblique.stiffRHS!(rates, reactor, [[integ.U[c, L.irhoY[k]] / MECH.molarMass[k] for k = 1:N]; integ.V[c, L.iT]])
    rates[N + 1]
  end
  behind = findall(i -> xf - 6xi < x[i] < xf, eachindex(x))
  induction = NaN
  if length(behind) >= 3
    j = behind[argmax(heat[behind])]
    a, b, c = heat[j - 1], heat[j], heat[j + 1]
    induction = xf - (x[j] + h * (a - c) / (2 * (a - 2b + c)))
  end
  T = [integ.V[c, L.iT] for c in own]
  behindT = [(d, T[searchsortedlast(x, xf - d * xi)], interpolate(px, [p[3] for p in pts], d * xi))
             for d in (0.5, 1.0, 2.0, 5.0, 10.0, 30.0)]
  return (speed = speed, induction = induction, behindT = behindT, steps = integ.step, seconds = seconds,
          h = h, route = route, space = space, perInduction = perInduction)
end

function report(r)
  D, xi = ZND["cj"][1], ZND["induction"][4]
  @printf("%-8s %-4s %5.2f per induction length (h %.2e m): D %.2f m/s (%+.3f%%), induction %.3f mm (%+.1f%%);  %d steps  %.0f s\n",
          r.route, r.space, r.perInduction, r.h, r.speed, 100 * (r.speed / D - 1), 1e3 * r.induction,
          100 * (r.induction / xi - 1), r.steps, r.seconds)
end

## The default run: the finite volumes on 20 cells an induction length.

r = detonationRun(20.0)
report(r)
for (d, T, Tznd) in r.behindT
  @printf("  %4.1f induction lengths behind the front: T %.1f K, the ZND structure's %.1f K\n", d, T, Tznd)
end

## The study: each space on finer meshes, and the split step against the
## explicit route on meshes coarser than the induction zone.

if !STUDIES
  println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  for space in (:fv, :fd6), n in (FINEST ? (5.0, 10.0, 20.0, 40.0) : (5.0, 10.0, 20.0))
    report(detonationRun(n; space = space))
  end
  for n in (2.0, 1.0, 0.5, 0.25, 0.1), route in (:split, :explicit)
    report(detonationRun(n; route = route, tEnd = 1.0e-4, len = 0.4))
  end
end
