# The thermodiffusive instability of a lean hydrogen flame, against Berger,
# Attili and Pitsch's (2022) dispersion relations: a planar flame displaced by
# a small cosine across a strip periodic across, whose growth rate against the
# wavenumber is its dispersion relation.
#
# THE FLAME is theirs: hydrogen in air at 298 K and 1 bar, at an equivalence
# ratio of 0.5 ('Ref') or 0.4 ('Eq040'), on Burke et al.'s mechanism
# ('test/data/mechanisms/burke2012'), the mixture's viscosity and conductivity
# by Wilke's and Mathur, Tondon and Saxena's rules, each species diffusing at a
# constant Lewis number, the burnt gas's of the mixture-averaged flame, and the
# light species' Soret effect by Chemkin's ratios, theirs by Schlup and
# Blanquart's model of the same. It runs on the finite volumes, HLLC and van
# Leer's limiter on the primitive variables, the reaction split by Strang's
# splitting around SSPRK3 and integrated by Rodas5P, and starts from Cantera's
# mixture-averaged flame ('test/data/cantera/flames'), relaxed first in 1D on
# the strip's mesh, which gives its speed, its thickness
# 'l_F = (T_b - T_u) / max dT/dx' and its time 'tau_F = l_F / s_L'.
#
# THE STRIP is theirs: the fresh gas entering through a NonReflectingInlet at
# the 1D flame's speed, held stiffly (sigma = 40), and leaving burnt through a
# NonReflectingOutlet, 12 l_F along the stream with the flame 5 l_F from the
# inlet; across it one wavelength, periodic; the flame the 1D one displaced by
# 'A0 cos(k y)', A0 = 0.04 l_F. THE GROWTH RATE: the 1000 K isotherm's place
# along each row of cells, its mode at the strip's wavenumber by the discrete
# Fourier transform, and 'omega = d ln A / dt' fitted from 0.75 tau_F, past
# the start's transient, while A stays below a twentieth of the wavelength.
#
# MEASURED for 'Ref' on ten cells a thickness, each wavenumber and growth rate
# in its own flame's l_F and tau_F, Berger et al.'s read from their Fig. 9a:
#
#   k l_F            0.523   0.785   1.055   1.314   1.740   2.076   2.384   2.682
#   omega tau_F     +1.064  +1.457  +1.692  +1.726  +1.356  +0.615  -0.322  -1.801
#   Berger et al.    0.93    1.25    1.43    1.46
#
# The peak at 4.8 l_F as theirs, the cut-off at 2.76 l_F against their 2.6,
# the curve 14% to 18% above theirs. The Soret effect raises the peak's growth
# by 23%: without it, at their Lewis numbers, it is 1.406, within 4% of
# theirs, Chemkin's ratios being 1.6 times the multicomponent coefficients
# (docs, *Transport*); at unity Lewis numbers 0.390, below the Darrieus-Landau
# rate of 1.55 at that wavenumber, the thermodiffusive mechanism damping. The
# 1D flame: 0.5012 m/s and 449 um on ten cells, 0.4923 m/s on twenty, against
# their 0.452 m/s and 438 um; at their Lewis numbers without the Soret effect
# 0.5347 m/s, Cantera's mixture-averaged flame 0.5272 m/s, as they say their
# Lewis numbers approximate it. The difference is not the Lewis numbers,
# whose effective one, 0.377, is their 0.37: their species' conductivity is
# Eucken's, 5% to 10% below the corrected one here through the flame, which
# would slow the flame by about 4.5%, and their Soret model is theirs. A
# wavelength costs 3.3 to 11 hours on three or four threads, the wider strips
# the dearer; 'Eq040', whose flame time is 4.5 times as long, and twenty cells
# a thickness, eight times the cost, are a cluster's.
#
# MEASURED for 'Eq040' on ten cells a thickness, on a cluster's node, eight
# wavelengths side by side at eight threads, 3.1 to 11 hours each:
#
#   k l_F            0.523   0.784   1.055   1.318   1.758   2.072   2.417   2.762
#   omega tau_F     +1.235  +1.712  +1.963  +1.943  +1.332  +0.320  -1.278  -1.853
#
# Its peak 1.99 near k l_F 1.17, 5.4 l_F, by a parabola through the three
# highest, against their 1.65 at 4.83 l_F, 20% above theirs as 'Ref''s is
# 18%, and its cut-off at 2.93 l_F against their 2.74, their wavelengths read
# from their Fig. 6 as 1.007 and 1.055 of 'Ref''s. The 1D flame 0.2182 m/s and
# 659 um against their 0.174 m/s and 714 um, Cantera's mixture-averaged
# 0.2113 m/s: 25% faster than theirs, where 'Ref''s is 11%.
#
#     julia -t 4 thermodiffusive_2D.jl                       # Ref's 1D flame and its strip's start, 25 minutes
#     OBLIQUE_WAVELENGTH=4.8 julia -t 4 thermodiffusive_2D.jl    # one wavelength's growth rate, three flame times
#     OBLIQUE_STUDIES=1 julia -t 4 thermodiffusive_2D.jl         # the dispersion relation, one wavelength after another
#     OBLIQUE_TRANSPORT=lewis OBLIQUE_WAVELENGTH=4.8 julia -t 4 thermodiffusive_2D.jl   # no Soret effect ('unity': Lewis numbers one)
#     OBLIQUE_CASE=Eq040 OBLIQUE_WAVELENGTH=6 julia -t 4 thermodiffusive_2D.jl          # the leaner flame
#
# 'OBLIQUE_WAVELENGTH' is in units of l_F and 'OBLIQUE_CELLS' the cells a thickness, ten
# by default. Each wavelength is a run of its own, so a dispersion relation is
# several processes side by side: on a cluster's node of 64 cores, eight
# wavelengths each 'julia -t 8'.

using Oblique
using Printf

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

const DATA = joinpath(@__DIR__, "..", "test", "data")
const P0   = 1.0e5
const MECH = Oblique.readCantera(joinpath(DATA, "mechanisms", "burke2012", "burke2012.yaml"))
const NSP  = length(MECH.species)
const TISO = 1000.0
# Berger et al.'s Table 1 and their peaks: the speed, thickness and peak
# growth rate, and the wavenumbers of the peak and the cut-off, 'Eq040''s read
# from their Fig. 6.
const CASES = Dict("Ref" => (phi = 0.5, sL = 0.452, lF = 438.0e-6, omegaMax = 1.46, kMax = 2pi / 4.8,
                             kCut = 2pi / 2.6),
                   "Eq040" => (phi = 0.4, sL = 0.174, lF = 714.0e-6, omegaMax = 1.65, kMax = 2pi / 4.83,
                               kCut = 2pi / 2.74))

# Cantera's mixture-averaged flame of 'test/data/cantera/flames' at the case's
# equivalence ratio: its speed, profile and the burnt gas's Lewis numbers.
function readFlame(name)
  speeds, speed, lewis = Float64[], nothing, Float64[]
  x, T, Y = Float64[], Float64[], Vector{Float64}[]
  for line in eachline(joinpath(DATA, "cantera", "flames", name * ".txt"))
    startswith(line, "#") && continue
    t = split(line)
    if t[1] == "speeds"
      speeds = parse.(Float64, t[3:2:end])
    elseif t[1] == "speed"
      speed = parse(Float64, t[2])
    elseif t[1] == "lewis"
      lewis = parse.(Float64, t[2:end])
    elseif t[1] == "point"
      v = parse.(Float64, t[2:end])
      push!(x, v[1]); push!(T, v[3]); push!(Y, v[4:end])
    end
  end
  return (speed = something(speed, speeds[end]), lewis = lewis, x = x, T = T, Y = Y)
end
flameOf(case) = readFlame(@sprintf("burke2012_phi%g_298K_1bar", CASES[case].phi))

# Linear interpolation of a profile at x, held beyond its ends.
function interpolate(xs, vs, x)
  x <= xs[1] && return vs[1]
  x >= xs[end] && return vs[end]
  i = searchsortedlast(xs, x)
  s = (x - xs[i]) / (xs[i + 1] - xs[i])
  return vs[i] + s * (vs[i + 1] - vs[i])
end

thickness(x, T) = (T[end] - T[1]) / maximum((T[i + 1] - T[i]) / (x[i + 1] - x[i]) for i = 1:length(x) - 1)

# Berger et al.'s transport, 'soret'; their Lewis numbers without the Soret
# effect, 'lewis'; or every Lewis number one, 'unity'.
const TRANSPORT = get(ENV, "OBLIQUE_TRANSPORT", "soret")

function physicsOf(lewis, dim)
  fits  = Oblique.TransportFits(MECH)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
  species = TRANSPORT == "unity" ? Oblique.UnityLewis(fluid) :
            TRANSPORT == "lewis" ? Oblique.ConstantLewis(fluid, lewis) :
            Oblique.ConstantLewis(fluid, lewis; soret = Oblique.ThermalDiffusionRatios(MECH))
  return Oblique.NavierStokes(dim = dim, thermo = Oblique.IdealGasMixture(MECH), source = Oblique.Kinetics(MECH),
                          transport = Oblique.CompositeTransport(fluid, species))
end
const SPACE  = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                                gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected(),
                                reconstructVars = Oblique.PrimitiveVars())
const SCHEME = Oblique.Strang(Oblique.SSPRK3())
execution() = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()
workspace(grid) = Oblique.Workspace((200 + 40 * NSP) * max(grid.nCells, grid.nFaces))

# The 1D flame on spacing h in a tube of length len, its mid isotherm at xf,
# from Cantera's profile run to tEnd: its cells' places and primitive states,
# its speed, the mass burning rate through the mid isotherm over the run's
# last half, its thickness and its time.
function flame1D(ref; h, len, xf, tEnd)
  physics = physicsOf(ref.lewis, 1)
  L   = Oblique.layout(physics)
  gas = physics.thermo
  grid = Oblique.CartesianGrid([round(Int, len / h)], [0.0], [len])
  Oblique.setBC!(grid, :left, Oblique.NonReflectingInlet(velocity = [ref.speed], temperature = ref.T[1], Y = ref.Y[1],
                                                 length = len, sigma = 40.0))
  Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = P0, length = len))
  own   = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  rhoU  = P0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(ref.Y[1]))) * ref.T[1])
  Tmid  = (ref.T[1] + ref.T[end]) / 2
  marks = NTuple{4,Float64}[]
  record(integ, n) = begin
    T = [integ.V[c, L.iT] for c in own]
    i = findfirst(>(Tmid), T)
    w = (Tmid - T[i - 1]) / (T[i] - T[i - 1])
    at(f) = f(own[i - 1]) + w * (f(own[i]) - f(own[i - 1]))
    push!(marks, (integ.t, at(c -> Oblique.cellCentroid(grid, c)[1]), at(c -> integ.U[c, L.irhou[1]]),
                  at(c -> integ.U[c, L.irho])))
  end
  integ = Oblique.init(Oblique.Problem(physics, SPACE), SCHEME, grid; exec = execution(), ws = workspace(grid),
                   control = Oblique.StepControl(cfl = 1.0, endPolicy = Oblique.LandOnEnd()),
                   callbacks = (Oblique.Callback(Oblique.EveryTime(tEnd / 100), record),))
  shift = xf - ref.x[findfirst(>(Tmid), ref.T)]
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1] - shift
    T = interpolate(ref.x, ref.T, x)
    Y = [interpolate(ref.x, getindex.(ref.Y, j), x) for j = 1:NSP]
    Y ./= sum(Y)
    rho = P0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [rhoU * ref.speed / rho], T, Y)
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  # The burning rate in the isotherm's frame, over the last half.
  m  = marks[end ÷ 2 + 1:end]
  t  = first.(m); xi = getindex.(m, 2)
  tm, xm = sum(t) / length(t), sum(xi) / length(xi)
  drift = sum((t .- tm) .* (xi .- xm)) / sum((t .- tm) .^ 2)
  speed = sum(r[3] - r[4] * drift for r in m) / length(m) / rhoU
  x  = [Oblique.cellCentroid(grid, c)[1] for c in own]
  T  = [integ.V[c, L.iT] for c in own]
  lF = thickness(x, T)
  # The profile in the flame's own frame, its velocity less the drift.
  return (x = x, p = [integ.V[c, L.iP] for c in own], u = [integ.V[c, L.iu[1]] - drift for c in own], T = T,
          Y = [[integ.V[c, L.iY[j]] for c in own] for j = 1:NSP], speed = speed, thickness = lF,
          time = lF / speed, lewis = ref.lewis)
end

# The 1000 K isotherm's place along each row of a field T[i, j], i along the
# stream from the inlet, the first crossing interpolated linearly.
function frontPlaces(T, h)
  nx, ny = size(T)
  return map(1:ny) do j
    i = findfirst(>(TISO), view(T, :, j))
    (i - 1.5 + (TISO - T[i - 1, j]) / (T[i, j] - T[i - 1, j])) * h
  end
end

# A row's mode at the strip's wavenumber, the amplitude of its cosine.
modeAmplitude(xf) = (ny = length(xf); abs(sum(xf[j] * cis(-2pi * (j - 0.5) / ny) for j = 1:ny)) * 2 / ny)

# The strip of one wavelength, a whole number of cells about 'lambda', from
# the 1D flame 'base' displaced by A0 cos(k y), run to tEnd: the isotherm's
# mode and mean against time.
function strip(base, lambda; h, len, tEnd, amplitude = 0.04 * base.thickness)
  physics = physicsOf(base.lewis, 2)
  L   = Oblique.layout(physics)
  nx, ny = round(Int, len / h), round(Int, lambda / h)
  lambda = ny * h
  k = 2pi / lambda
  grid = Oblique.partitionedGrid(Oblique.CartesianDecomposition([nx, ny], [0.0, 0.0], [len, lambda]; nRanks = 1,
                                                        periodic = (false, true),
                                                        haloDepth = Oblique.haloDepth(Oblique.Problem(physics, SPACE), SCHEME)), 0)
  Yu = [base.Y[j][1] for j = 1:NSP]
  Oblique.setBC!(grid, :left, Oblique.NonReflectingInlet(velocity = [base.speed, 0.0], temperature = base.T[1], Y = Yu,
                                                 length = len, sigma = 40.0))
  Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = P0, length = len))
  own = Oblique.ownedCells(grid)
  ij(c) = (x = Oblique.cellCentroid(grid, c); (round(Int, x[1] / h + 0.5), round(Int, x[2] / h + 0.5)))
  rows = NamedTuple[]
  record = function (integ, n)
    T = zeros(nx, ny)
    for c in own
      T[ij(c)...] = integ.V[c, L.iT]
    end
    xf = frontPlaces(T, h)
    push!(rows, (t = integ.t, A = modeAmplitude(xf), mean = sum(xf) / ny))
  end
  integ = Oblique.init(Oblique.Problem(physics, SPACE), SCHEME, grid; exec = execution(), ws = workspace(grid),
                   control = Oblique.StepControl(cfl = 1.0, endPolicy = Oblique.LandOnEnd()),
                   callbacks = (Oblique.Callback(Oblique.EveryTime(base.time / 40), record),))
  for c = 1:grid.nCells
    x, y = Oblique.cellCentroid(grid, c)
    xl = x - amplitude * cos(k * y)
    Y = [interpolate(base.x, base.Y[j], xl) for j = 1:NSP]
    Y ./= sum(Y)
    T = interpolate(base.x, base.T, xl)
    rho = interpolate(base.x, base.p, xl) / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [interpolate(base.x, base.u, xl), 0.0], T, Y)
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  return (k = k, lambda = lambda, rows = rows, amplitude = amplitude, steps = integ.step, seconds = time() - t0)
end

# The growth rate, the slope of ln A against time by least squares from
# 0.75 tau_F while A stays below a twentieth of the wavelength; nothing if
# that leaves fewer than four samples.
function growthRate(run, tau)
  s = [r for r in run.rows if r.t >= 0.75tau && r.A <= run.lambda / 20]
  length(s) < 4 && return nothing
  t = [r.t for r in s]; a = [log(r.A) for r in s]
  tm, am = sum(t) / length(t), sum(a) / length(a)
  return sum((t .- tm) .* (a .- am)) / sum((t .- tm) .^ 2)
end

function report(label, base, run)
  w = growthRate(run, base.time)
  last = run.rows[end]
  @printf("%-24s k l_F %.3f  omega tau_F %s   A/A0 %.3g at t/tau_F %.2f   %d steps  %.0f s\n", label,
          run.k * base.thickness, w === nothing ? "  -   " : @sprintf("%+.3f", w * base.time),
          last.A / run.amplitude, last.t / base.time, run.steps, run.seconds)
  return w
end

## The 1D flame of the case on the strip's mesh, ten cells a thickness of
## Berger et al.'s, and the strip at 'Ref''s peak's wavelength for a quarter of
## a flame time, the growth's start; 'OBLIQUE_WAVELENGTH' measures one wavelength
## over three flame times.
case    = get(ENV, "OBLIQUE_CASE", "Ref")
ref     = flameOf(case)
lF      = CASES[case].lF
const H   = lF / parse(Float64, get(ENV, "OBLIQUE_CELLS", "10"))
const LEN = 12lF
base = flame1D(ref; h = H, len = LEN, xf = 5lF, tEnd = 3lF / CASES[case].sL)
@printf("%s, %s: the 1D flame %.4f m/s (Berger et al. %.3f), l_F %.0f um (%.0f), tau_F %.3f ms; Cantera's mixture-averaged %.4f m/s\n",
        case, TRANSPORT, base.speed, CASES[case].sL, 1e6 * base.thickness, 1e6 * lF, 1e3 * base.time, ref.speed)
measured = haskey(ENV, "OBLIQUE_WAVELENGTH")
lambda = parse(Float64, get(ENV, "OBLIQUE_WAVELENGTH", "4.8"))
report(@sprintf("%s, %s, lambda %.2f l_F", case, TRANSPORT, lambda), base,
       strip(base, lambda * base.thickness; h = H, len = LEN, tEnd = (measured ? 3 : 0.25) * base.time))

## The study: the dispersion relation, one wavelength after another.
if STUDIES
  for lambda in (12.0, 8.0, 6.0, 4.8, 3.6, 3.0, 2.6, 2.3)
    report(@sprintf("%s, %s, lambda %.2f l_F", case, TRANSPORT, lambda), base,
           strip(base, lambda * base.thickness; h = H, len = LEN, tEnd = 3base.time))
  end
end
