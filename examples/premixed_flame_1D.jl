# Laminar premixed flames of detailed chemistry against Cantera's freely
# propagating ones: hydrogen in air on Li et al.'s mechanism and methane in air
# on GRI-Mech 3.0 and Smooke's skeletal mechanism, each standing in a stream of
# its fresh gas between a non-reflecting inlet and outlet.
#
# THE FLAMES. Fresh gas at 300 K and one atmosphere, air O2:1, N2:3.76. Every
# number from outside is Cantera 3.1's, made by 'test/data/cantera/make.py':
# its FreeFlame under mixture-averaged transport refined seven times, each to
# twice the points, its finest of some 10,000 points the reference, its last
# refinement moving it by 0.004% to 0.034%; and the profile of its third
# refinement, which starts every run here and is the profiles' reference. The
# lean hydrogen flames are Cantera's on uniform grids of 4, 2 and 1 um,
# extrapolated to no spacing at the first order they show, and the finest
# flame's profile: on its adaptive grid, whose neighbouring spacings differ by
# up to twice, its balances do not telescope, and the lean flame's burnt gas
# held 0.2% less hydrogen than its fresh gas, a flame 0.59% slow at an
# equivalence ratio of 0.5 and 1.53% at 0.4. Its other flames lose 0.004% to
# 0.11% of their hydrogen, or gain up to 0.09% in methane, which moves their
# speeds less than the comparisons below resolve.
#
# THE RUN. A tube of fresh gas entering through a NonReflectingInlet at
# Cantera's speed, held stiffly (sigma = 40) as 'flame_turbulence_2D.jl' holds
# its one-step flame, and leaving burnt through a NonReflectingOutlet, both of
# which take the sound speed of the mixture's own state; Cantera's profile is
# placed with its mid temperature 3 mm into a tube 16 mm long. The gas is the
# mechanism's IdealGasMixture with its Kinetics, the transport its
# TransportFits: Wilke's viscosity, Mathur, Tondon and Saxena's conductivity
# and each species' mixture-averaged diffusivity with a correction velocity.
# The reaction is split from the flow by Strang's splitting around SSPRK3, each
# cell's chemistry integrated by Rodas5P, at the step the flow allows, which a
# hydrogen atom's diffusion in the burnt gas sets. The spaces: the
# finite-difference space at order 6 under KEEP's split flux, or the finite
# volumes under HLLC with van Leer's limiter on the primitive variables.
#
# THE SPEED is the mass burning rate through the mid isotherm, the mass flux
# there less the density times the isotherm's own velocity, over the fresh
# gas's density, averaged over the run's last half. The consumption speed, the
# fuel's (in a rich flame the oxygen's) consumption over the tube against what
# the stream carries in less what it carries out, is printed beside it: it is
# a balance over the whole tube, which holds only once the burnt gas the stream
# carries out has settled too, and in a tube 4 mm long run 60 us it read the
# stoichiometric flame 0.43% slow, where the burning rate read it 0.14% slow
# and in the 16 mm tube 0.03%.
#
# MEASURED, the burning rate against Cantera's finest, order 6 unless stated:
#
#   flame                 Cantera, m/s      20 um              10 um              run
#   H2, phi 0.5           0.55564         0.55566 (+0.003%)       -             6 ms
#   H2, phi 1             2.29512         2.29605 (+0.04%)   2.29525 (+0.006%)   300 us
#   H2, phi 1, volumes                    2.28628 (-0.39%)   2.29286 (-0.10%)    300 us
#   H2, phi 2             2.98584         2.98338 (-0.08%)        -            300 us
#   H2, phi 1, Le = 1     1.68062         1.67983 (-0.05%)        -            300 us
#   CH4, phi 1, Smooke    0.41428         0.41452 (+0.06%)        -            2.4 ms, 8 mm tube
#   CH4, phi 1, GRI 3.0   0.37349         0.37381 (+0.09%)        -            1.2 ms, 8 mm tube
#   CH4, phi 0.7, Smooke  0.20233         0.20251 (+0.09%)        -            8 ms, 8 mm tube
#   CH4, phi 1.3, Smooke  0.12426 (u)     0.12419 (-0.06%, 40 um)  -           20 ms, 16 mm tube
#
# The stoichiometric hydrogen flame converges on Cantera's speed, at order 6
# within 0.006% on 10 um, and the finite volumes at second order, their two
# rows extrapolating to 2.29505 (-0.003%); unity Lewis numbers, Cantera's
# 'unity-Lewis-number' transport, within 0.05%. The lean flame, from the
# uniform grids' profile, settles within a flame time and holds within 0.003%
# over eight; from the adaptive grid's, which lacks the hydrogen, it climbed
# over its three flame times, still by 0.2% a flame time at 3 ms. Every methane flame
# starts from Cantera's third refinement, 0.42% to 0.54% fast, and relaxes from
# it by about an e-fold a flame time: Smooke's stoichiometric flame is run 2.4
# of its flame times and GRI-Mech's one, still falling, and the lean and rich
# ones 2.5 and 2.3 of theirs, 3175 and 8829 us, the lean one at 2.4 ms still
# 0.24% fast. The rich one is the slowest and the thickest, and the hydrogen
# it makes diffuses upstream over D/S_L, about 0.6 mm: with its inlet 2 mm
# upstream, as the others' are, the inlet held the fresh composition inside
# that tail, hydrogen diffused out through it, the burnt gas held 0.73% less
# hydrogen than the fresh, and the flame settled 0.86% fast, at 0.12533 m/s on
# 40 um and 0.12531 on 20 um. Its inlet is 6 mm upstream in a tube 16 mm long:
# it settles from 12 ms at 0.12419 m/s on 40 um, 0.06% below Cantera's flame on
# uniform grids, 0.12426 extrapolated ('(u)'; its adaptive grid's is 0.12406),
# the inlet's cell at 300 K to 5e-6 K. Those runs held the inlet's mass
# fractions at its face; an inflow now states each species' whole flux,
# Danckwerts' condition as Cantera's inlet does, under which the flame with its
# inlet 2 mm upstream burns within 0.02% of the 6 mm run and the two inlets'
# 6 mm runs agree to 2e-6.
# The temperature is
# within 0.6% of its rise of Cantera's profile and OH and H within 1% of their
# peaks in the hydrogen flames, 1% to 4% in the methane flames, partly
# Cantera's third refinement's own error. THE SPLITTING: in the 4 mm tube the
# stoichiometric flame's speed at CFL numbers 1, 0.5 and 0.25 is 2.28534,
# 2.28535 and 2.28535 m/s, so Strang's splitting moves it by less than 5e-6 of
# itself at the step a run takes, far below the mesh's error, and the additive
# method that would remove it is not needed. THE SORET EFFECT, at an
# equivalence ratio of 0.4 on 40 um: mixture-averaged, the flame is 0.23727
# m/s against Cantera's 0.23711 (+0.07%), settled within a flame time of its
# 2.65 ms; with the light species' thermal diffusion by Chemkin's ratios it
# is started from Cantera's multicomponent flame with the Soret effect, 0.23182
# m/s, and relaxes over its 36 ms to about 0.2209 m/s, its consumption speed
# still falling by 0.00021 m/s in its last 3 ms: 6.9% slower than without, where
# Cantera's multicomponent flame is 4.35% slower than its own without, Chemkin's
# mixture-averaged ratios being 1.6 times the multicomponent coefficients in
# that flame (docs, *Transport*). THE COST of a flame time,
# delta / S_L from Cantera's profile, wall clock: the stoichiometric hydrogen
# flame (154 us) 430 s on 20 um and 1890 s on 10 um, the lean one (752 us)
# 1290 s, all on three threads; Smooke's methane flame (1015 us, 16 species)
# 1520 s on two threads; GRI-Mech 3.0's (1170 us, 53 species) 6900 s on two
# threads, a step 3.9 times Smooke's.
#
#     OBLIQUE_STUDIES=1 julia -t 4 premixed_flame_1D.jl     # but the 10 um, lean and GRI-Mech rows
#     OBLIQUE_STUDIES=all julia -t 4 premixed_flame_1D.jl   # the whole study
#
# run the study, in about three hours on four threads, and with its finest rows
# in about twenty-four, Smooke's rich flame alone nine and the Soret flame
# three. The default run, the stoichiometric hydrogen flame on 20 um
# for 100 us, takes 4 minutes on four threads.

using Oblique
using Printf

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"

const DATA = joinpath(@__DIR__, "..", "test", "data")
const P0   = 101325.0

# A Cantera flame of 'test/data/cantera/flames': its species, its speed at each
# refinement or uniform spacing, its reference speed, the finest refinement's or
# the spacings' extrapolation, and its profile, each point's position,
# velocity, temperature and mass fractions.
function readFlame(name)
  species, speeds, speed = String[], Float64[], nothing
  x, u, T, Y = Float64[], Float64[], Float64[], Vector{Float64}[]
  for line in eachline(joinpath(DATA, "cantera", "flames", name * ".txt"))
    startswith(line, "#") && continue
    t = split(line)
    if t[1] == "species"
      species = String.(t[2:end])
    elseif t[1] == "speeds"
      speeds = parse.(Float64, t[3:2:end])
    elseif t[1] == "speed"
      speed = parse(Float64, t[2])
    elseif t[1] == "point"
      v = parse.(Float64, t[2:end])
      push!(x, v[1]); push!(u, v[2]); push!(T, v[3]); push!(Y, v[4:end])
    end
  end
  uniform = speed !== nothing
  return (species = species, speeds = speeds, speed = something(speed, speeds[end]), uniform = uniform,
          x = x, u = u, T = T, Y = Y)
end

# The reference's own uncertainty: how far its last refinement, to twice the
# points, moved it, or on uniform grids how far the finest spacing is from the
# extrapolation.
lastChange(ref) = ref.uniform ? ref.speeds[end] / ref.speed - 1 : ref.speeds[end] / ref.speeds[end - 1] - 1

# Linear interpolation of a profile at x, held beyond its ends.
function interpolate(xs, vs, x)
  x <= xs[1] && return vs[1]
  x >= xs[end] && return vs[end]
  i = searchsortedlast(xs, x)
  s = (x - xs[i]) / (xs[i + 1] - xs[i])
  return vs[i] + s * (vs[i + 1] - vs[i])
end

# The mechanisms, each read once, and their flames.
const MECHANISMS = Dict(
  "li2003" => Oblique.readCantera(joinpath(DATA, "mechanisms", "li2003", "li2003.yaml")),
  "gri30"  => Oblique.readCantera(joinpath(DATA, "mechanisms", "gri30", "gri30.yaml")),
  "smooke" => Oblique.readChemkin(joinpath(DATA, "mechanisms", "smooke", "smooke.inp");
                              thermo = "thermo.dat", transport = "tran.dat"))

function transportOf(mech, model)
  fits  = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
  species = model === :unityLewis ? Oblique.UnityLewis(fluid) :
            model === :soret ? Oblique.MixtureAveraged(fits; soret = Oblique.ThermalDiffusionRatios(mech)) :
            Oblique.MixtureAveraged(fits)
  return Oblique.CompositeTransport(fluid, species)
end

spaceOf(name) = name === :fd6 ? Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()) :
  Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                   gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected(),
                   reconstructVars = Oblique.PrimitiveVars())

execution() = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

# A flame of mechanism 'mech' and Cantera's flame 'flame' in a tube of length
# 'len' on spacing h, 'fuel' the species whose consumption measures its speed,
# run to tEnd from Cantera's profile: its consumption speed every 'every', the
# steps and seconds, and its final profile.
function flameRun(mech, flame, fuel; space = :fd6, h, len = 1.6e-2, xf = 3.0e-3, tEnd, cfl = 1.0,
                  every = 2.0e-6, transport = :mixtureAveraged, sigma = 40.0)
  ref = readFlame(flame)
  m   = MECHANISMS[mech]
  ref.species == m.species || error("the flame's species are not the mechanism's")
  N   = length(m.species)
  gas = Oblique.IdealGasMixture(m)
  kin = Oblique.Kinetics(m)
  physics = Oblique.NavierStokes(dim = 1, thermo = gas, source = kin, transport = transportOf(m, transport))
  L   = Oblique.layout(physics)
  SL  = ref.speed
  Yu  = ref.Y[1]
  grid = Oblique.CartesianGrid([round(Int, len / h)], [0.0], [len])
  Oblique.setBC!(grid, :left, Oblique.NonReflectingInlet(velocity = [SL], temperature = ref.T[1], Y = Yu,
                                                 length = len, sigma = sigma))
  Oblique.setBC!(grid, :right, Oblique.NonReflectingOutlet(pressure = P0, length = len))
  own  = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  rhoU = P0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Yu))) * ref.T[1])
  k    = findfirst(==(fuel), m.species)
  W    = m.molarMass
  reactor = Oblique.Reactor(kin.table, gas, zeros(N), zeros(N))
  rates   = zeros(N + 1)
  speeds  = Float64[]
  Tmid    = (ref.T[1] + ref.T[end]) / 2
  marks   = NTuple{4,Float64}[]          # t, the mid isotherm's place, rho u and rho there
  record(integ, n) = begin
    T = [integ.V[c, L.iT] for c in own]
    i = findfirst(>(Tmid), T)
    w = (Tmid - T[i - 1]) / (T[i] - T[i - 1])
    at(f) = f(own[i - 1]) + w * (f(own[i]) - f(own[i - 1]))
    push!(marks, (integ.t, at(c -> Oblique.cellCentroid(grid, c)[1]), at(c -> integ.U[c, L.irhou[1]]),
                  at(c -> integ.U[c, L.irho])))
    s = 0.0
    for c in own
      y = [[integ.U[c, L.irhoY[j]] / W[j] for j = 1:N]; integ.V[c, L.iT]]
      Oblique.stiffRHS!(rates, reactor, y)
      s -= rates[k] * W[k] * h
    end
    out = own[end]
    push!(speeds, s / (rhoU * (Yu[k] - integ.U[out, L.irhoY[k]] / integ.U[out, L.irho])))
  end
  integ = Oblique.init(Oblique.Problem(physics, spaceOf(space)), Oblique.Strang(Oblique.SSPRK3()), grid; exec = execution(),
                   ws = Oblique.Workspace((200 + 40 * N) * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = cfl, endPolicy = Oblique.LandOnEnd()),
                   callbacks = (Oblique.Callback(Oblique.EveryTime(every), record),))
  shift = xf - ref.x[findfirst(>(Tmid), ref.T)]
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1] - shift
    T = interpolate(ref.x, ref.T, x)
    Y = [interpolate(ref.x, getindex.(ref.Y, j), x) for j = 1:N]
    Y ./= sum(Y)
    rho = P0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [rhoU * SL / rho], T, Y)
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  x = [Oblique.cellCentroid(grid, c)[1] for c in own]
  profile = (x = x, T = [integ.V[c, L.iT] for c in own],
             Y = [[integ.V[c, L.iY[j]] for c in own] for j = 1:N])
  return (ref = ref, speeds = speeds, steps = integ.step, seconds = time() - t0, profile = profile,
          species = m.species, burning = burningSpeed(marks, rhoU))
end

# The flame's speed by its mass burning rate through the mid isotherm, the
# mass flux there less the density times the isotherm's own velocity,
# 'rho (u - v_iso) / rho_u', over the run's last half, the isotherm's velocity
# the slope of a line through its places. It is local to the flame, where the
# consumption speed is a balance over the whole tube, which holds only once the
# burnt gas the stream carries out has settled too.
function burningSpeed(marks, rhoU)
  m  = marks[end ÷ 2 + 1:end]
  t  = first.(m); x = getindex.(m, 2)
  tm, xm = sum(t) / length(t), sum(x) / length(x)
  v  = sum((t .- tm) .* (x .- xm)) / sum((t .- tm) .^ 2)
  return sum(r[3] - r[4] * v for r in m) / length(m) / rhoU
end

# The speed over the run's last half.
lastHalf(v) = sum(v[end ÷ 2 + 1:end]) / (length(v) - length(v) ÷ 2)

# The final profile against Cantera's, placed where the run's mid temperature
# stands: the temperature's largest difference over the flame's rise, and the
# OH and H mass fractions' over their peaks.
function profileErrors(run)
  ref, p = run.ref, run.profile
  Tmid = (ref.T[1] + ref.T[end]) / 2
  i    = findfirst(>(Tmid), p.T)
  xr   = p.x[i - 1] + (Tmid - p.T[i - 1]) / (p.T[i] - p.T[i - 1]) * (p.x[i] - p.x[i - 1])
  shift = xr - ref.x[findfirst(>(Tmid), ref.T)]
  rise = ref.T[end] - ref.T[1]
  dT = maximum(abs(p.T[n] - interpolate(ref.x, ref.T, p.x[n] - shift)) for n in eachindex(p.x)) / rise
  err(name) = begin
    j = findfirst(==(name), run.species)
    yr = getindex.(ref.Y, j)
    maximum(abs(p.Y[j][n] - interpolate(ref.x, yr, p.x[n] - shift)) for n in eachindex(p.x)) / maximum(yr)
  end
  return (T = dT, OH = err("OH"), H = err("H"))
end

function report(label, run)
  ref = run.ref
  S  = run.burning
  Sc = lastHalf(run.speeds)
  e  = profileErrors(run)
  @printf("%-34s S %.5f m/s (consumption %.5f), Cantera %.5f (%+.3f%%, its own uncertainty %+.3f%%); T %.1e, OH %.1e, H %.1e;  %d steps  %.0f s\n",
          label, S, Sc, ref.speed, 100 * (S / ref.speed - 1), 100 * lastChange(ref),
          e.T, e.OH, e.H, run.steps, run.seconds)
  return S
end

## The default: the stoichiometric hydrogen flame at order 6 on 20 um.
run = flameRun("li2003", "li2003_phi1", "H2"; h = 2.0e-5, tEnd = 1.0e-4)
report("H2 phi 1, order 6, 20 um", run)

## The study: each flame against the mesh and both spaces, the splitting's
## error against the step, unity Lewis numbers and the methane flames.
if STUDIES
  hydrogen = (("li2003_phi0.5", "H2", 6.0e-3), ("li2003_phi1", "H2", 3.0e-4), ("li2003_phi2", "O2", 3.0e-4))
  for (flame, fuel, tEnd) in hydrogen, space in (:fd6, :fv)
    (flame == "li2003_phi0.5" && (space === :fv || !FINEST)) && continue
    for h in (FINEST ? (2.0e-5, 1.0e-5) : (2.0e-5,))
      report(@sprintf("%s, %s, %.0f um", flame, space, h * 1e6),
             flameRun("li2003", flame, fuel; space = space, h = h, tEnd = tEnd, every = tEnd / 150))
    end
  end
  for cfl in (1.0, 0.5, 0.25)
    report(@sprintf("li2003_phi1, fd6, 20 um, cfl %.2f", cfl),
           flameRun("li2003", "li2003_phi1", "H2"; h = 2.0e-5, tEnd = 3.0e-4, cfl = cfl))
  end
  report("li2003_phi1, unity Lewis, fd6, 20 um",
         flameRun("li2003", "li2003_phi1_unity-Lewis-number", "H2"; h = 2.0e-5, tEnd = 3.0e-4,
                  transport = :unityLewis))
  if FINEST
    report("li2003_phi0.4, fd6, 40 um",
           flameRun("li2003", "li2003_phi0.4", "H2"; h = 4.0e-5, tEnd = 1.2e-2, every = 1.2e-2 / 150))
    report("li2003_phi0.4, Soret, fd6, 40 um",
           flameRun("li2003", "li2003_phi0.4_multicomponent_soret", "H2"; h = 4.0e-5, tEnd = 3.6e-2,
                    every = 3.6e-2 / 150, transport = :soret))
  end
  methane = FINEST ? (("smooke", 1.0, "CH4"), ("gri30", 1.0, "CH4"), ("smooke", 0.7, "CH4"),
                      ("smooke", 1.3, "O2")) : (("smooke", 1.0, "CH4"),)
  for (mech, phi, fuel) in methane
    flame = @sprintf("%s_phi%g", mech, phi)
    tEnd  = mech == "gri30" ? 1.2e-3 : phi == 0.7 ? 8.0e-3 : phi == 1.3 ? 2.0e-2 : 2.4e-3
    rich = phi == 1.3
    h, len, xf = rich ? (4.0e-5, 1.6e-2, 6.0e-3) : (2.0e-5, 8.0e-3, 2.0e-3)
    report(@sprintf("%s, fd6, %.0f um, %.0f mm", flame, 1e6 * h, 1e3 * len),
           flameRun(mech, flame, fuel; h = h, len = len, xf = xf, tEnd = tEnd, every = 2.0e-5))
  end
end
