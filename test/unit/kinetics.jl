# A mechanism's kinetics: its tables, its rate constants, equilibrium
# constants and production rates against Cantera's, what they conserve, and a
# loop body that evaluates them.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

relativeTo(a, b) = a == b ? 0.0 : abs(a - b) / max(abs(a), abs(b))

# The worst relative difference from Cantera of each quantity over a
# fixture's states: kf, kr and Kc each against its own, converted from kmol
# for its order; a rate of progress against its forward rate, and a production
# rate against the largest forward rate of the state.
function rateDifferences(name, mech)
  species, states = readRateFixture(joinpath(CHEMISTRY_DATA, "cantera", "rates", name * ".txt"))
  gas, kin = Oblique.IdealGasMixture(mech), Oblique.KineticsTable(mech)
  N = length(species)
  third(r) = r.rate isa Oblique.ArrheniusRate && r.collider != 0 ? 1.0 : 0.0
  nf = [Oblique.reactionOrder(r.reactants) + third(r) for r in mech.reactions]
  nr = [Oblique.reactionOrder(r.products) + third(r) for r in mech.reactions]
  dnu = [sum(last, r.products; init = 0.0) - sum(last, r.reactants; init = 0.0) for r in mech.reactions]
  worst = Dict("kf" => 0.0, "kr" => 0.0, "Kc" => 0.0, "q" => 0.0, "wdot" => 0.0)
  g, w = zeros(N), zeros(N)
  for st in states
    C, T = 1000 .* st["C"], st["T"]
    Oblique.speciesGibbs!(g, gas, T)
    rc = Oblique.rateConstants(kin, T, C, g)
    Oblique.productionRates!(w, kin, T, C, g)
    top = maximum(abs, st["qf"]; init = 0.0)
    for i in eachindex(mech.reactions)
      worst["kf"] = max(worst["kf"], relativeTo(rc.kf[i] * 1000.0^(nf[i] - 1), st["kf"][i]))
      worst["kr"] = max(worst["kr"], relativeTo(rc.kr[i] * 1000.0^(nr[i] - 1), st["kr"][i]))
      worst["Kc"] = max(worst["Kc"], relativeTo(rc.Kc[i] * 1e-3^dnu[i], st["Kc"][i]))
      # against the larger of its two directions, Cantera's qf and qf - q
      scale = max(abs(st["qf"][i]), abs(st["qf"][i] - st["q"][i]), floatmin())
      worst["q"] = max(worst["q"], abs(rc.q[i] / 1000 - st["q"][i]) / scale)
    end
    for k = 1:N
      worst["wdot"] = max(worst["wdot"], abs(w[k] / 1000 - st["wdot"][k]) / max(top, floatmin()))
    end
  end
  return worst, length(states)
end

# ---------------------------------------------------------------------------
# Every reaction's forward and reverse rate constants and equilibrium constant,
# its net rate of progress and every species' net production rate against
# Cantera 3.1's ('test/data/cantera/rates', 'make.py'), at states of random
# temperature from 300 K to 2800 K, pressure from 0.01 to 100 atm and
# composition, and at equilibrium states: GRI-Mech 3.0's, Li et al.'s,
# Cantera's h2o2 and the mechanism of every kind, PLOG, Chebyshev, SRI, Troe
# and chemical activation among them. Measured: within 1.1e-13 of Cantera's.
@asfunction @testset "Rates against Cantera's" begin
  for (name, path) in RATE_MECHANISMS
    worst, n = rateDifferences(name, Oblique.readCantera(joinpath(CHEMISTRY_DATA, path...)))
    @test n >= 50
    for (k, v) in worst
      @test (name, k, v <= 1e-12) == (name, k, true)
    end
  end
end

# What a state's Gibbs energies and production rates allocate, behind a
# function barrier.
function stateRateAllocations(g, w, gas, kin, T, C)
  f() = (Oblique.speciesGibbs!(g, gas, T); Oblique.productionRates!(w, kin, T, C, g))
  f()
  return @allocated f()
end

# ---------------------------------------------------------------------------
# The production rates conserve mass and every element to round-off of their
# terms; at Cantera's equilibrium states every reversible reaction's net rate
# of progress is as near zero as Cantera's own (1e-14 of its forward rate); and
# a state's rates allocate nothing.
@asfunction @testset "What the rates conserve, and equilibrium" begin
  for (name, path) in RATE_MECHANISMS
    mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, path...))
    _, states = readRateFixture(joinpath(CHEMISTRY_DATA, "cantera", "rates", name * ".txt"))
    gas, kin = Oblique.IdealGasMixture(mech), Oblique.KineticsTable(mech)
    N = length(mech.species)
    g, w = zeros(N), zeros(N)
    mass, elem, eq = 0.0, 0.0, 0.0
    for st in states
      C, T = 1000 .* st["C"], st["T"]
      Oblique.speciesGibbs!(g, gas, T)
      Oblique.productionRates!(w, kin, T, C, g)
      mass = max(mass, abs(sum(w .* mech.molarMass)) / sum(abs.(w .* mech.molarMass)))
      for e in axes(mech.atoms, 2)
        t = w .* mech.atoms[:, e]
        sum(abs, t) > 0 && (elem = max(elem, abs(sum(t)) / sum(abs, t)))
      end
      st["kind"] == "equilibrium" || continue
      rc = Oblique.rateConstants(kin, T, C, g)
      for (i, r) in enumerate(mech.reactions)
        r.reversible && st["qf"][i] > 0 && (eq = max(eq, abs(rc.q[i]) / (1000 * st["qf"][i])))
      end
    end
    @test (name, mass <= 2e-15, elem <= 2e-15) == (name, true, true)
    @test (name, eq <= 1e-12) == (name, true)
    st = states[1]
    @test stateRateAllocations(g, w, gas, kin, st["T"], 1000 .* st["C"]) == 0
  end
end

# ---------------------------------------------------------------------------
# The table: its reactions ordered by kind, each kind one range, every row a
# reaction of the mechanism once; a coefficient that is not whole, a side of
# more than four molecules and species stating two reference pressures are
# refused by name.
@asfunction @testset "The kinetics' tables" begin
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "kinds", "kinds.yaml"))
  kin  = Oblique.KineticsTable(mech)
  @test sort(kin.order) == 1:length(mech.reactions)
  @test reduce(vcat, collect.(kin.ranges)) == 1:length(mech.reactions)
  for (kind, range) in zip(Oblique.REACTION_KINDS, kin.ranges), r in range
    @test Oblique.reactionKind(mech.reactions[kin.order[r]]) === kind
  end
  @test count(!isempty, kin.ranges) == 8
  refused(f, what) = try
    f()
    false
  catch err
    occursin(what, sprint(showerror, err))
  end
  r = mech.reactions[1]
  half = Oblique.Reaction(r.equation, [r.reactants[1].first => 0.5, r.reactants[2].first => 1.0], r.products,
                      r.reversible, false, r.rate, 0, Pair{Int,Float64}[], 0.0)
  five = Oblique.Reaction(r.equation, [r.reactants[1].first => 5.0], r.products, r.reversible, false, r.rate, 0,
                      Pair{Int,Float64}[], 0.0)
  with(rs) = Oblique.Mechanism(mech.name, mech.elements, mech.atomicMass, mech.species, mech.atoms, mech.molarMass,
                           mech.thermo, rs)
  @test refused(() -> Oblique.KineticsTable(with([half])), "only whole ones")
  @test refused(() -> Oblique.KineticsTable(with([five])), "more than four molecules")
  t = mech.thermo[1]
  bar = copy(mech.thermo)
  bar[1] = Oblique.NASAPolynomials(t.ranges, t.coefficients, t.nine, 1.0e5)
  @test refused(() -> Oblique.KineticsTable(Oblique.Mechanism(mech.name, mech.elements, mech.atomicMass, mech.species,
                                                      mech.atoms, mech.molarMass, bar, mech.reactions)),
                "reference pressures")
end

# Every cell's production rates on its own row of W, a loop body of the
# backend's.
function ratesOnCells!(exec, W, G, C, T, gas, kin)
  Oblique.forEachCell(exec, 1:length(T)) do c
    g = view(G, c, :)
    Oblique.speciesGibbs!(g, gas, T[c])
    Oblique.productionRates!(view(W, c, :), kin, T[c], view(C, c, :), g)
  end
  return W
end

# ---------------------------------------------------------------------------
# A loop body evaluating every cell's production rates, each on its own row of
# arrays, is admissible on a device, allocates nothing and widens nothing in
# 'Float32', the tables in the state's float type, each A held as its
# logarithm (GRI-Mech's 1.58e45 is past 'Float32''s range); and the 'Float32'
# rates are the 'Float64' ones to its precision, 2.5e-5 of the largest
# forward rate, where no reverse factor passes its range.
@asfunction @testset "A loop body of the rates is admissible" begin
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "gri30.yaml"))
  _, states = readRateFixture(joinpath(CHEMISTRY_DATA, "cantera", "rates", "gri30.txt"))
  n, N = length(states), length(mech.species)
  rates = Dict{DataType,Matrix}()
  for F in (Float64, Float32)
    gas = Oblique.withFloatType(F, Oblique.IdealGasMixture(mech))
    kin = Oblique.withFloatType(F, Oblique.KineticsTable(mech))
    @test eltype(kin.logA) === F && eltype(kin.slots) === Int32
    T = F[st["T"] for st in states]
    C = F[1000 * st["C"][k] for st in states, k = 1:N]
    G, W = zeros(F, n, N), zeros(F, n, N)
    checked = Oblique.CheckedExec()
    ratesOnCells!(checked, W, G, C, T, gas, kin)
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
    rates[F] = W
  end
  # 'Float32' against 'Float64', over each state's largest forward rate, at
  # the random states where no reaction's reverse factor 1/Kc passes
  # 'Float32''s range, which caps it at 3.4e38 where 'Float64' takes 1e300
  # (those states 1e-3 to 5e-2 off).
  gas, kin = Oblique.IdealGasMixture(mech), Oblique.KineticsTable(mech)
  worst, kept = 0.0, 0
  for (c, st) in enumerate(states)
    st["kind"] == "random" || continue
    g = Oblique.speciesGibbs!(zeros(N), gas, st["T"])
    rc = Oblique.rateConstants(kin, st["T"], 1000 .* st["C"], g)
    any(i -> mech.reactions[i].reversible && 1 / rc.Kc[i] > floatmax(Float32), eachindex(mech.reactions)) && continue
    scale = 1000 * maximum(st["qf"])
    worst = max(worst, maximum(abs.(rates[Float32][c, :] .- rates[Float64][c, :])) / scale)
    kept += 1
  end
  @test kept >= 40
  @test worst < 1e-4
end
