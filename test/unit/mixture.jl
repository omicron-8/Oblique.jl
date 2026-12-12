# The ideal mixture of thermally perfect gases: its properties against
# Cantera's, the temperature from the energy, the one-step gas as a mixture of
# two species, and a loop body that holds it.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# A mixture fixture: the phase's species, then each composition's mass
# fractions and rows of T, cp, cv, h, e and the mean molar mass, per kilogram.
function readMixtureFixture(path)
  species, comps = String[], []
  for l in eachline(path)
    startswith(l, "#") && continue
    t = split(l)
    if t[1] == "species"
      species = String.(t[2:end])
    elseif t[1] == "composition"
      push!(comps, (label = String(t[2]), Y = parse.(Float64, t[3:end]), rows = Vector{Float64}[]))
    else
      push!(comps[end].rows, parse.(Float64, t))
    end
  end
  return species, comps
end

# The size of the energy polynomial's terms at T, per kilogram: what its rounding
# is relative to, the terms cancelling to a hundredth of it at high temperature.
function energyScale(gas, T, Y)
  w, S = Oblique.mixtureWeights(gas, Y)
  a = Oblique.mixturePolynomial(gas.table, w, Oblique.tableInterval(gas.table, T), S)
  t = abs(a[7] * T^4 / 5) + abs(a[6] * T^3 / 4) + abs(a[5] * T^2 / 3) + abs(a[4] * T / 2) + abs(a[3]) +
      abs(a[8] / T) + abs(a[2] * log(T) / T) + abs(a[1] / T^2)
  return Oblique.MOLAR_GAS_CONSTANT * T * t
end

asComposition(Y, ::Val{N}) where {N} = Oblique.SmallVec(ntuple(k -> Y[k], Val(N)))

function mixtureAgainstCantera(name, mech, ::Val{N}) where {N}
  gas = Oblique.IdealGasMixture(mech)
  species, comps = readMixtureFixture(joinpath(CHEMISTRY_DATA, "cantera", "mixtures", name * ".txt"))
  @test species == mech.species
  n = 0
  for c in comps
    Y = asComposition(c.Y, Val(N))
    present = findall(>(0), c.Y)
    lo = maximum(k -> mech.thermo[k].ranges[1], present)
    hi = minimum(k -> mech.thermo[k].ranges[end], present)
    R  = Oblique.gasConstant(gas; Y = Y)
    @test isapprox(Oblique.MOLAR_GAS_CONSTANT / R, c.rows[1][6]; rtol = 1e-15)
    for (T, cp, cv, h, e, W) in c.rows
      lo <= T <= hi || continue
      s = energyScale(gas, T, Y)
      @test (c.label, T, isapprox(Oblique.cpEff(gas; T = T, Y = Y), cp; rtol = 1e-13)) == (c.label, T, true)
      @test (c.label, T, isapprox(Oblique.cpEff(gas; T = T, Y = Y) - R, cv; rtol = 1e-13)) == (c.label, T, true)
      @test (c.label, T, abs(Oblique.enthalpy(gas; T = T, Y = Y) - h) <= 1e-14 * s) == (c.label, T, true)
      @test (c.label, T, abs(Oblique.internalEnergy(gas; T = T, Y = Y) - e) <= 1e-14 * s) == (c.label, T, true)
      @test Oblique.gammaEff(gas; T = T, Y = Y) ≈ cp / cv rtol = 1e-13
      n += 1
    end
  end
  return n
end

# ---------------------------------------------------------------------------
# A mixture's heat capacities, enthalpy, energy and molar mass per kilogram
# against Cantera's, wherever every species present is within its fit: air,
# methane and hydrogen with air, a methane flame's equilibrium products and
# every species alike on GRI-Mech 3.0, and air and ionised air of NASA's
# nine-coefficient fits to 20000 K. Measured: GRI-Mech's within 7.5e-16
# relative in cp and cv and 5.3e-16 of its energy polynomial's terms in h and
# e; the nine-coefficient air's cp within 1.3e-14, its terms cancelling more.
# At 250 K, below the fits of nitrogen and argon, Cantera extrapolates their
# polynomials where Oblique holds their heat capacities, so the two part by 3e-3.
@asfunction @testset "A mixture's properties against Cantera's" begin
  gri  = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "gri30.yaml"))
  air9 = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "airNASA9.yaml"))
  @test mixtureAgainstCantera("gri30", gri, Val(53)) >= 35
  @test mixtureAgainstCantera("airNASA9", air9, Val(11)) >= 12

  # The composition by mole fractions, normalised, Cantera's mass fractions.
  _, comps = readMixtureFixture(joinpath(CHEMISTRY_DATA, "cantera", "mixtures", "gri30.txt"))
  Y = Oblique.composition(gri; X = ["O2" => 0.21, "N2" => 0.78, "AR" => 0.01])
  @test isapprox(Y, comps[1].Y; rtol = 1e-15)
  @test Oblique.composition(gri; Y = ["CH4" => 2.0, "O2" => 6.0]) ≈
        [k == Oblique.speciesIndex(gri, "CH4") ? 0.25 : k == Oblique.speciesIndex(gri, "O2") ? 0.75 : 0.0
         for k = 1:53]
  @test_throws ErrorException Oblique.speciesIndex(gri, "UNOBTAINIUM")
  @test_throws ErrorException Oblique.composition(gri; X = ["O2" => 1.0], Y = ["O2" => 1.0])
end

# ---------------------------------------------------------------------------
# The temperature from the energy, and from the enthalpy, by Newton's method:
# from 20 K to 25000 K, through every interval and beyond the fits' ends,
# within the energy's own rounding of the temperature, eight ulps of its
# polynomial's terms over cv and eight of the temperature (measured within
# 0.27 of that); the same from a guess of the state alone, so twice the same
# bits; nothing allocated; and in 'Float32' within its own rounding.
# The worst error of the temperature from the energy and from the enthalpy over
# 'temps', as a fraction of the energy's own rounding of the temperature.
function roundTrips(gas, Y, temps)
  worst = 0.0
  for T in temps
    cv = Oblique.cpEff(gas; T = T, Y = Y) - Oblique.gasConstant(gas; Y = Y)
    bound = 8 * eps(typeof(T)) * energyScale(gas, T, Y) / cv + 8 * eps(T)
    e = Oblique.internalEnergy(gas; T = T, Y = Y)
    h = Oblique.enthalpy(gas; T = T, Y = Y)
    worst = max(worst, abs(Oblique.temperatureFromE(gas; e = e, Y = Y) - T) / bound,
                abs(Oblique.temperatureFromH(gas; h = h, Y = Y) - T) / bound)
  end
  return worst
end

@asfunction @testset "The temperature from the energy" begin
  gri = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "gri30.yaml"))
  gas = Oblique.IdealGasMixture(gri)
  _, comps = readMixtureFixture(joinpath(CHEMISTRY_DATA, "cantera", "mixtures", "gri30.txt"))
  temps = range(20.0, 25000.0, length = 2001)
  for c in comps
    @test (c.label, roundTrips(gas, asComposition(c.Y, Val(53)), temps) <= 1) == (c.label, true)
  end
  air9 = Oblique.IdealGasMixture(Oblique.readCantera(joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0",
                                                      "airNASA9.yaml")))
  _, comps9 = readMixtureFixture(joinpath(CHEMISTRY_DATA, "cantera", "mixtures", "airNASA9.txt"))
  for c in comps9
    @test (c.label, roundTrips(air9, asComposition(c.Y, Val(11)), temps) <= 1) == (c.label, true)
  end

  Y = asComposition(comps[2].Y, Val(53))
  e = Oblique.internalEnergy(gas; T = 1800.0, Y = Y)
  @test Oblique.temperatureFromE(gas; e = e, Y = Y) === Oblique.temperatureFromE(gas; e = e, Y = Y)
  @test allocOf(() -> Oblique.temperatureFromE(gas; e = e, Y = Y)) == 0
  @test allocOf(() -> Oblique.internalEnergy(gas; T = 1800.0, Y = Y)) == 0

  # Beyond the fits' ends the energy rises with the held heat capacities.
  es = [Oblique.internalEnergy(gas; T = T, Y = Y) for T in (5.0, 50.0, 150.0, 199.0, 7000.0, 9.0e4)]
  @test issorted(es; lt = <=)

  gas32 = Oblique.withFloatType(Float32, gas)
  @test gas32 isa Oblique.IdealGasMixture{53,Float32}
  Y32 = Oblique.SmallVec(ntuple(k -> Float32(Y[k]), Val(53)))
  @test roundTrips(gas32, Y32, Float32.(range(50.0, 6000.0, length = 301))) <= 1
  @test Oblique.temperatureFromE(gas32; e = Float32(e), Y = Y32) isa Float32
end

# ---------------------------------------------------------------------------
# The one-step gas is a mixture of two species of constant heat capacity, the
# burnt one's enthalpy lower by Q: stated as one in Cantera's YAML, the mixture
# gives its energy, temperature, pressure, ratio of heat capacities and sound
# speed to round-off, at any burnt fraction.
@asfunction @testset "The one-step gas as a mixture of two species" begin
  Cpu = 1000.0
  one = ONE_STEP_GAS
  mech = oneStepMechanism(one)
  @test isapprox(mech.molarMass, Oblique.MOLAR_GAS_CONSTANT ./ [one.R_u, one.R_b]; rtol = 1e-15)
  gas = Oblique.IdealGasMixture(mech)
  for Yb in (0.0, 0.3, 1.0), T in (250.0, 1200.0, 3000.0)
    Y1, Y2 = Oblique.SmallVec(Yb), Oblique.SmallVec(1 - Yb, Yb)
    e = Oblique.internalEnergy(one; T = T, Y = Y1)
    @test isapprox(Oblique.internalEnergy(gas; T = T, Y = Y2), e; rtol = 1e-14, atol = 1e-14 * Cpu * T)
    @test isapprox(Oblique.enthalpy(gas; T = T, Y = Y2), Oblique.enthalpy(one; T = T, Y = Y1);
                   rtol = 1e-14, atol = 1e-14 * Cpu * T)
    @test isapprox(Oblique.temperatureFromE(gas; e = e, Y = Y2), T; rtol = 1e-13)
    @test isapprox(Oblique.pressure(gas; rho = 1.1, T = T, Y = Y2), Oblique.pressure(one; rho = 1.1, T = T, Y = Y1);
                   rtol = 1e-14)
    @test isapprox(Oblique.gammaEff(gas; T = T, Y = Y2), Oblique.gammaEff(one; T = T, Y = Y1); rtol = 1e-14)
    p = Oblique.pressure(one; rho = 1.1, T = T, Y = Y1)
    @test isapprox(Oblique.soundSpeed(gas; rho = 1.1, p = p, T = T, Y = Y2),
                   Oblique.soundSpeed(one; rho = 1.1, p = p, T = T, Y = Y1); rtol = 1e-14)
  end
end

# ---------------------------------------------------------------------------
# A loop body that holds the gas is admissible on a device and widens nothing
# in 'Float32': its table is a struct of arrays the launch converts, and every
# function of it allocates nothing.
@asfunction @testset "A loop body holding the mixture is admissible" begin
  gri = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "gri30.yaml"))
  for F in (Float64, Float32)
    gas = Oblique.withFloatType(F, Oblique.IdealGasMixture(gri))
    Y   = Oblique.SmallVec(ntuple(k -> F(1 / 53), Val(53)))
    e   = F.(range(2.0e5, 3.0e6, length = 64))
    T   = zeros(F, 64)
    checked = Oblique.CheckedExec()
    Oblique.forEachCell(checked, 1:64) do c
      T[c] = Oblique.temperatureFromE(gas; e = e[c], Y = Y)
    end
    @test Oblique.admissible(checked.report)
    @test isempty(checked.report.widened)
    @test all(isfinite, T)
  end
end
