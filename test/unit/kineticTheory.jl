# The transport properties from the kinetic theory of gases: each species' and
# pair's fits, and the mixture rules, against Cantera's.

# A transport fixture of 'test/data/cantera/transport': the species, and by
# mode Cantera's fits and its properties at the states.
function readTransportFixture(path)
  modes = Dict{String,Any}()
  species = String[]
  cur, st = nothing, nothing
  for line in eachline(path)
    startswith(line, "#") && continue
    t = split(line)
    tag = t[1]
    if tag == "species"
      species = String.(t[2:end])
    elseif tag == "mode"
      cur = Dict("visc" => Dict{Int,Vector{Float64}}(), "cond" => Dict{Int,Vector{Float64}}(),
                 "diff" => Dict{Tuple{Int,Int},Vector{Float64}}(), "states" => Any[])
      modes[t[2]] = cur
    elseif tag == "visc" || tag == "cond"
      cur[tag][parse(Int, t[2])] = parse.(Float64, t[3:end])
    elseif tag == "diff"
      cur["diff"][(parse(Int, t[2]), parse(Int, t[3]))] = parse.(Float64, t[4:end])
    elseif tag == "state"
      v  = parse.(Float64, t[2:end])
      st = Dict{String,Any}("T" => v[1], "P" => v[2], "X" => v[3:end])
      push!(cur["states"], st)
    elseif tag == "muk" || tag == "D" || tag == "B"
      st[tag] = parse.(Float64, t[2:end])
    elseif tag == "mix"
      v = parse.(Float64, t[2:end])
      st["mu"], st["lambda"] = v[1], v[2]
    end
  end
  return species, modes
end

const TRANSPORT_MECHANISMS = (("li2003", ("mechanisms", "li2003", "li2003.yaml")),
                              ("h2o2", ("cantera", "files-3.1.0", "h2o2.yaml")),
                              ("gri30", ("mechanisms", "gri30", "gri30.yaml")))
const TRANSPORT_FORMS = (("cantera", Oblique.CanteraFits()), ("chemkin", Oblique.ChemkinFits()))

# A fit's value at T from its coefficients, as the mixture rules evaluate one.
fitAt(c, T) = (P = Oblique.logPowers(T); sum(c[i] * P[i] for i in eachindex(c)))

# The fits with Cantera's coefficients in place of their own, the rest kept.
function withCanteraCoefficients(f::Oblique.TransportFits{N,F}, m) where {N,F}
  visc = copy(f.viscosity); cond = copy(f.conductivity); diff = copy(f.diffusion)
  for k = 1:N
    visc[:, k] = m["visc"][k]
    cond[:, k] = m["cond"][k]
    for j = k:N
      diff[:, k, j] = m["diff"][(k, j)]
      diff[:, j, k] = m["diff"][(k, j)]
    end
  end
  return Oblique.TransportFits{N,F,Vector{Float64},Matrix{Float64},Array{Float64,3}}(
    f.form, f.range, f.molarMass, visc, cond, diff, f.wilkeQ, f.wilkeS, f.wilkeR, f.signature)
end

# The worst relative differences of the mixture's properties from Cantera's at
# a fixture's states: each species' viscosity, the mixture's viscosity and
# conductivity, each species' diffusivity where the rest hold more than 1e-8
# of the moles, and each pair's binary diffusivity.
function mixtureDifferences(f::Oblique.TransportFits{N}, m) where {N}
  worst = Dict("muk" => 0.0, "mu" => 0.0, "lambda" => 0.0, "D" => 0.0, "B" => 0.0)
  rel(a, b) = abs(a / b - 1)
  for s in m["states"]
    T, P, X = s["T"], s["P"], s["X"]
    W = f.molarMass
    Y = X .* W ./ sum(X .* W)
    Xf, Wm = Oblique.moleFractions(f, Y)
    Pw = Oblique.logPowers(T)
    worst["muk"] = max(worst["muk"], maximum(rel(first(Oblique.speciesViscosity(f, k, T, Pw)), s["muk"][k])
                                             for k = 1:N))
    worst["mu"] = max(worst["mu"], rel(Oblique.mixtureViscosity(f, T, Xf), s["mu"]))
    worst["lambda"] = max(worst["lambda"], rel(Oblique.mixtureConductivity(f, T, Xf), s["lambda"]))
    D = Oblique.mixtureDiffusivities(f, T, P, Xf, Wm)
    worst["D"] = max(worst["D"], maximum(rel(D[k], s["D"][k]) for k = 1:N if 1 - X[k] > 1e-8))
    if haskey(s, "B")
      i = 0
      for k = 1:N, j = k:N
        i += 1
        worst["B"] = max(worst["B"], rel(Oblique.binaryDiffusion(f, k, j, T, Pw) / P, s["B"][i]))
      end
    end
  end
  return worst
end

# ---------------------------------------------------------------------------
# Each species' viscosity and conductivity and each pair's binary diffusion,
# fitted from its molecular parameters, Cantera's fit over the fits' range, on
# Li et al.'s hydrogen, Cantera's hydrogen and oxygen and GRI-Mech 3.0, under
# Cantera's fits and its Chemkin mode: the two are least-squares solutions of
# one system, and agree to its round-off. Measured: the values within 1.1e-12
# under Cantera's fits and 2.3e-11 under Chemkin's, whose logarithms put the
# conductivity's round-off in an exponent; the coefficients, which the
# powers of ln T condition badly, within 5.3e-9 and 3.0e-11.
@asfunction @testset "Each species' and pair's fits Cantera's" begin
  for (name, path) in TRANSPORT_MECHANISMS
    mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, path...))
    species, modes = readTransportFixture(joinpath(CHEMISTRY_DATA, "cantera", "transport", name * ".txt"))
    @test species == mech.species
    N = length(species)
    for (label, form) in TRANSPORT_FORMS
      m = modes[label]
      f = Oblique.TransportFits(mech; form = form)
      Ts = range(f.range[1], f.range[2], length = 100)
      worst(ours, theirs) = maximum(abs(fitAt(ours, T) / fitAt(theirs, T) - 1) for T in Ts)
      bound = form isa Oblique.CanteraFits ? 5e-12 : 1e-10
      @test (name, label, maximum(worst(f.viscosity[:, k], m["visc"][k]) for k = 1:N) <= bound) ==
            (name, label, true)
      @test (name, label, maximum(worst(f.conductivity[:, k], m["cond"][k]) for k = 1:N) <= bound) ==
            (name, label, true)
      @test (name, label, maximum(worst(f.diffusion[:, k, j], m["diff"][(k, j)]) for k = 1:N for j = k:N) <=
             bound) == (name, label, true)
      @test f.diffusion == permutedims(f.diffusion, (1, 3, 2))
    end
  end
end

# ---------------------------------------------------------------------------
# The mixture's properties Cantera's at its states, on its own coefficients and
# on ours: each species' viscosity, Wilke's mixture viscosity, Mathur, Tondon
# and Saxena's conductivity, each species' mixture-averaged diffusivity and the
# binary ones, at random temperatures from 250 K to 3500 K, pressures from 0.1
# to 10 atm and compositions, pure species and a binary mixture among them.
# Measured on Cantera's coefficients, the mixture rules alone, within 2.0e-15,
# each species' viscosity under Cantera's fits bit for bit; on ours within
# 3.4e-13. A species nearly pure is left out of the diffusivities:
# its numerator here is the others' share, which Cantera forms as a difference.
@asfunction @testset "The mixture's properties Cantera's" begin
  for (name, path) in TRANSPORT_MECHANISMS
    mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, path...))
    _, modes = readTransportFixture(joinpath(CHEMISTRY_DATA, "cantera", "transport", name * ".txt"))
    for (label, form) in TRANSPORT_FORMS
      m = modes[label]
      f = Oblique.TransportFits(mech; form = form)
      for (fits, bound) in ((withCanteraCoefficients(f, m), 1e-14), (f, 1e-12))
        for (what, d) in mixtureDifferences(fits, m)
          @test (name, label, bound, what, d <= bound) == (name, label, bound, what, true)
        end
      end
    end
  end
end

# ---------------------------------------------------------------------------
# A species alone holds its diffusivity in a trace of the rest, the limit of
# its diffusivity as their fractions vanish, where a difference of the mean
# molar mass would cancel to a round-off divided by the floor; a gas of one
# species has its self-diffusivity. A function of the fits allocates nothing,
# and in 'Float32' a loop body holding them is admissible, widens nothing and
# agrees with 'Float64' to the single precision's round-off.
@asfunction @testset "The mixture rules' limits, allocation and admissibility" begin
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "li2003", "li2003.yaml"))
  f = Oblique.TransportFits(mech)
  N = length(mech.species)
  T, p = 1200.0, 101325.0
  for k in (1, 9, 13)
    pure  = [j == k ? 1.0 : 0.0 for j = 1:N]
    trace = [j == k ? 1.0 - 1e-9 * (N - 1) : 1e-9 for j = 1:N]
    massFractions(X) = X .* f.molarMass ./ sum(X .* f.molarMass)
    Dp = Oblique.mixtureDiffusivities(f, T, p, Oblique.moleFractions(f, massFractions(pure))...)[k]
    Dt = Oblique.mixtureDiffusivities(f, T, p, Oblique.moleFractions(f, massFractions(trace))...)[k]
    @test isfinite(Dp) && abs(Dp / Dt - 1) < 1e-6
  end

  Y = Oblique.SmallVec(ntuple(k -> 1 / N, Val(N)))
  X, Wm = Oblique.moleFractions(f, Y)
  @test allocOf(() -> Oblique.moleFractions(f, Y)) == 0
  @test allocOf(() -> Oblique.mixtureViscosity(f, T, X)) == 0
  @test allocOf(() -> Oblique.mixtureConductivity(f, T, X)) == 0
  @test allocOf(() -> Oblique.mixtureDiffusivities(f, T, p, X, Wm)) == 0

  ref = (Oblique.mixtureViscosity(f, T, X), Oblique.mixtureConductivity(f, T, X),
         Oblique.mixtureDiffusivities(f, T, p, X, Wm))
  for F in (Float64, Float32)
    g  = Oblique.withFloatType(F, f)
    Ts = F.(range(300.0, 3000.0, length = 32))
    out = zeros(F, 32, 2 + N)
    pF  = F(p)
    checked = Oblique.CheckedExec()
    Oblique.forEachCell(checked, 1:32) do c
      Xc, Wc = Oblique.moleFractions(g, Y)
      out[c, 1] = Oblique.mixtureViscosity(g, Ts[c], Xc)
      out[c, 2] = Oblique.mixtureConductivity(g, Ts[c], Xc)
      D = Oblique.mixtureDiffusivities(g, Ts[c], pF, Xc, Wc)
      for k = 1:N
        out[c, 2 + k] = D[k]
      end
    end
    @test Oblique.admissible(checked.report)
    @test isempty(checked.report.widened)
    @test all(isfinite, out)
    if F == Float32
      g64 = Oblique.withFloatType(Float64, f)
      X64, W64 = Oblique.moleFractions(g64, Y)
      at = (Oblique.mixtureViscosity(g64, Float64(Ts[1]), X64), Oblique.mixtureConductivity(g64, Float64(Ts[1]), X64),
            Oblique.mixtureDiffusivities(g64, Float64(Ts[1]), p, X64, W64))
      @test abs(out[1, 1] / at[1] - 1) < 2e-6
      @test abs(out[1, 2] / at[2] - 1) < 2e-6
      @test maximum(abs.(out[1, 3:end] ./ collect(at[3]) .- 1)) < 2e-5
    end
  end
  @test all(isfinite, ref[3])
end

# ---------------------------------------------------------------------------
# Chemkin's thermal diffusion ratios of the light species against Cantera's
# ('test/data/cantera/thermal'): each pair's fits of A*, B* and C* in ln T*
# Cantera's own under its fits and its Chemkin mode, their values from T* 0.3
# to 60 within 2e-13, and each light species' ratio over its mole fraction at
# the fixture's states, which applies Chemkin's formula to Cantera's fits,
# within 1e-11, on Li et al.'s mechanism and GRI-Mech 3.0's, random states and
# a lean hydrogen flame's. Against Cantera's multicomponent thermal diffusion
# coefficients along that flame, the mixture-averaged one,
# 'rho Y_k D_k Theta_k / X_k', is of the same sign and 1.55 to 1.62 times it
# for H2 and 1.63 to 1.74 for H: the approximation's, measured.
function readThermalFixture(name)
  modes = Dict{String,Any}()
  species, light = String[], Int[]
  mode = nothing
  for line in eachline(joinpath(CHEMISTRY_DATA, "cantera", "thermal", name * ".txt"))
    startswith(line, "#") && continue
    t = split(line)
    if t[1] == "species"
      species = String.(t[2:end])
    elseif t[1] == "light"
      light = parse.(Int, t[2:end])
    elseif t[1] == "mode"
      mode = Dict{String,Any}("star" => Dict{Tuple{String,Int,Int},Vector{Float64}}(), "states" => Any[])
      modes[t[2]] = mode
    elseif t[1] == "star"
      mode["star"][(t[2], parse(Int, t[3]), parse(Int, t[4]))] = parse.(Float64, t[5:end])
    elseif t[1] == "state"
      v = parse.(Float64, t[2:end])
      push!(mode["states"], Dict{String,Any}("T" => v[1], "p" => v[2], "X" => v[3:end]))
    else
      mode["states"][end][t[1]] = parse.(Float64, t[2:end])
    end
  end
  return species, light, modes
end

@asfunction @testset "Chemkin's thermal diffusion ratios against Cantera's" begin
  polyval(c, x) = sum(c[i] * x^(i - 1) for i in eachindex(c))
  for (name, file) in (("li2003", LI_MECHANISM), ("gri30", GRI_MECHANISM), ("li2003_flame", LI_MECHANISM))
    mech = Oblique.readCantera(file)
    species, light, modes = readThermalFixture(name)
    @test species == mech.species
    for (label, form) in (("cantera", Oblique.CanteraFits()), ("chemkin", Oblique.ChemkinFits()))
      r = Oblique.ThermalDiffusionRatios(mech; form = form)
      @test collect(r.light) == light
      m = modes[label]
      fits = 0.0
      for (l, k) in enumerate(light), j in eachindex(species), (what, c) in (("A", r.astar), ("B", r.bstar), ("C", r.cstar))
        j == k && continue
        ref = m["star"][(what, k, j)]
        fits = max(fits, maximum(abs(Oblique.starValue(c, x, l, j) / polyval(ref, x) - 1)
                                 for x in range(log(0.3), log(60.0); length = 25)))
      end
      @test (name, label, fits <= 2e-13) == (name, label, true)
      worst = maximum(maximum(abs(f / q - 1) for (f, q) in
                              zip(Oblique.thermalDiffusionFactors(r, s["T"], Oblique.SmallVec(Tuple(s["X"]))), s["ratio"]))
                      for s in m["states"])
      @test (name, label, worst <= 1e-11) == (name, label, true)
    end
  end
  # Against the multicomponent coefficients along the lean flame.
  mech = Oblique.readCantera(LI_MECHANISM)
  _, light, modes = readThermalFixture("li2003_flame")
  r = Oblique.ThermalDiffusionRatios(mech)
  f = Oblique.TransportFits(mech)
  W = mech.molarMass
  for (l, k) in enumerate(light)
    mech.species[k] == "HE" && continue                 # absent from the flame
    q = map(modes["cantera"]["states"]) do s
      X, T, p = s["X"], s["T"], s["p"]
      Wm = sum(X .* W)
      Y = X .* W ./ Wm
      Xs, _ = Oblique.moleFractions(f, Oblique.SmallVec(Tuple(Y)))
      D = Oblique.mixtureDiffusivities(f, T, p, Xs, Wm)
      p * Wm / (Oblique.MOLAR_GAS_CONSTANT * T) * Y[k] * D[k] * Oblique.thermalDiffusionFactors(r, T, Xs)[l] / s["DT"][k]
    end
    lo, hi = mech.species[k] == "H2" ? (1.5, 1.65) : (1.6, 1.8)
    @test (mech.species[k], all(x -> lo < x < hi, q)) == (mech.species[k], true)
  end
  # A mechanism of no light species is refused.
  air = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "air.yaml"))
  @test_throws ErrorException Oblique.ThermalDiffusionRatios(air)
end
