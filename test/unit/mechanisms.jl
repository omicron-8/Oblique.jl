# Mechanisms: the reader of the YAML Cantera writes, the readers of Chemkin's
# and Cantera's mechanisms, and each species' thermodynamics against Cantera's.
# The fixtures are test/data/cantera's, made by its make.py with Cantera 3.1.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

using SHA

# The canonical dump make.py hashes: a line a node, its path, its type and its
# value, floats as their 64-bit patterns and strings as their UTF-8 bytes, in hex.
function canonicalYAML!(out, node, path)
  hexOf(s) = bytes2hex(codeunits(String(s)))
  if node isa Oblique.YAMLMapping
    push!(out, "$path\tmap\t$(length(node))")
    for (k, v) in node
      canonicalYAML!(out, v, path * "/k" * hexOf(k))
    end
  elseif node isa Vector
    push!(out, "$path\tseq\t$(length(node))")
    for (i, v) in enumerate(node)
      canonicalYAML!(out, v, path * "/i$(i - 1)")
    end
  elseif node isa Bool
    push!(out, "$path\tbool\t$(node ? "true" : "false")")
  elseif node isa Int
    push!(out, "$path\tint\t$node")
  elseif node isa Float64
    push!(out, "$path\tfloat\t$(string(reinterpret(UInt64, node), base = 16, pad = 16))")
  elseif node === nothing
    push!(out, "$path\tnull\t")
  else
    push!(out, "$path\tstr\t$(hexOf(node))")
  end
  return out
end

# A thermodynamics fixture: each species' molar mass, its fit's range and
# reference pressure, and rows of T, cp, h and s, molar and in SI units.
function readThermoFixture(path)
  rows = Dict{String,Any}()
  order = String[]
  current = ""
  for l in eachline(path)
    (startswith(l, "#") || startswith(l, "temperatures")) && continue
    t = split(l)
    if t[1] == "species"
      current = String(t[2])
      push!(order, current)
      rows[current] = (W = parse(Float64, t[3]), lo = parse(Float64, t[4]),
                       hi = parse(Float64, t[5]), p = parse(Float64, t[6]), values = Vector{Float64}[])
    else
      push!(rows[current].values, parse.(Float64, t))
    end
  end
  return order, rows
end

# ---------------------------------------------------------------------------
# The YAML reader takes every file it is gated on exactly as ruamel.yaml,
# Cantera's own YAML library, does: every node, its type, its value to the bit
# and every key in order, through the canonical dump's hash. The files are
# every one of Cantera 3.1's with an ideal-gas phase, and what
# ck2yaml makes of GRI-Mech 3.0.
@asfunction @testset "The YAML reader parses as Cantera's own library" begin
  n = 0
  for line in eachline(joinpath(CHEMISTRY_DATA, "cantera", "yaml.txt"))
    startswith(line, "#") && continue
    rel, leaves, sha = split(line, '\t')
    out  = canonicalYAML!(String[], Oblique.readYAML(joinpath(CHEMISTRY_DATA, rel)), "")
    text = join(out, "\n") * "\n"
    @test (rel, length(out)) == (rel, parse(Int, leaves))
    @test (rel, bytes2hex(sha256(text))) == (rel, sha)
    n += 1
  end
  @test n >= 20
end

# ---------------------------------------------------------------------------
# What the reader does not read it refuses by name, and the constructs Cantera
# writes it reads to their values: a flow collection over several lines,
# literal and folded blocks with their chomping, quoted scalars and their
# escapes, a quote inside a plain scalar, and YAML 1.2's typing.
@asfunction @testset "The YAML reader's subset" begin
  refused(text, what) = try
    Oblique.parseYAML(text)
    false
  catch err
    occursin(what, sprint(showerror, err))
  end
  @test refused("a: &x 1\n", "anchor")
  @test refused("a: 1\nb: *x\n", "alias")
  @test refused("a: !tag 1\n", "tag")
  @test refused("a: 1\n---\nb: 2\n", "second document")
  @test refused("a:\n\tb: 1\n", "tab")
  @test refused("? a\n: b\n", "complex key")
  @test refused("a: 1\na: 2\n", "twice")
  @test refused("a: [1, 2\n", "not closed")

  doc = Oblique.parseYAML("""
    # a comment
    data:
    - [1.5, -2, 3.0e+05,
      4, 'q''s', "d\\"q"]
    - {H: 2, O: 1}
    names: [O''(ox), OH'(ox), H2O]
    lit: |-
      first line # kept
        indented

      after a blank
    fold: >
      one
      two
        kept
      three
    plain: 1 atm   # trailing comment
    flags: [true, false, null, ~, .inf, 0.5, .5, 1e5, "1e5"]
    """)
  @test doc["data"][1] == Any[1.5, -2, 3.0e5, 4, "q's", "d\"q"]
  @test doc["data"][1][2] isa Int && doc["data"][1][1] isa Float64
  @test collect(doc["data"][2]) == ["H" => 2, "O" => 1]
  @test doc["names"] == ["O''(ox)", "OH'(ox)", "H2O"]
  @test doc["lit"] == "first line # kept\n  indented\n\nafter a blank"
  @test doc["fold"] == "one two\n  kept\nthree\n"
  @test doc["plain"] == "1 atm"
  @test isequal(doc["flags"], Any[true, false, nothing, nothing, Inf, 0.5, 0.5, 1.0e5, "1e5"])
  @test collect(keys(doc)) == ["data", "names", "lit", "fold", "plain", "flags"]
end

# ---------------------------------------------------------------------------
# A mechanism's Chemkin files and the YAML Cantera's ck2yaml makes of them are
# one mechanism, every table bit for bit: the elements, their masses, the
# species in order, their atoms and molar masses, and each species' ranges,
# coefficients and reference pressure.
@asfunction @testset "Chemkin's files and ck2yaml's YAML of them give one mechanism" begin
  gri = joinpath(CHEMISTRY_DATA, "mechanisms", "gri30")
  c = Oblique.readChemkin(joinpath(gri, "grimech30.dat"); thermo = "thermo30.dat")
  y = Oblique.readCantera(joinpath(gri, "gri30.yaml"))
  @test length(c.species) == 53 && c.elements == ["O", "H", "C", "N", "Ar"]
  for f in (:elements, :atomicMass, :species, :atoms, :molarMass)
    @test (f, getfield(c, f)) == (f, getfield(y, f))
  end
  for k in eachindex(c.species)
    a, b = c.thermo[k], y.thermo[k]
    @test (c.species[k], a.ranges, a.coefficients, a.nine, a.referencePressure) ==
          (c.species[k], b.ranges, b.coefficients, b.nine, b.referencePressure)
  end
  tc, ty = Oblique.ThermoTable(c.thermo), Oblique.ThermoTable(y.thermo)
  @test tc.breakpoints == ty.breakpoints && tc.coefficients == ty.coefficients
end

# ---------------------------------------------------------------------------
# The species' molecular parameters: GRI-Mech 3.0's, Li et al.'s and Smooke's
# transport files and the YAML ck2yaml makes of them one set bit for bit, in SI
# as Cantera converts them, and none where no file states them. Smooke's files
# give one mechanism whole, as the flames of test/data/cantera/flames read it.
@asfunction @testset "Both formats give the same molecular parameters" begin
  gri = joinpath(CHEMISTRY_DATA, "mechanisms", "gri30")
  li  = joinpath(CHEMISTRY_DATA, "mechanisms", "li2003")
  both = ((Oblique.readChemkin(joinpath(gri, "grimech30.dat"); thermo = "thermo30.dat",
                           transport = "transport.dat"),
           Oblique.readCantera(joinpath(gri, "gri30.yaml"))),
          (Oblique.readChemkin(joinpath(li, "Li_2003.inp"); transport = "tran.dat"),
           Oblique.readCantera(joinpath(li, "li2003.yaml"))),
          (Oblique.readChemkin(joinpath(CHEMISTRY_DATA, "mechanisms", "smooke", "smooke.inp");
                           thermo = "thermo.dat", transport = "tran.dat"),
           Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "smooke", "smooke.yaml"))))
  for (c, y) in both
    @test all(!isnothing, c.transport)
    @test c.transport == y.transport
  end
  smC, smY = both[3]
  for f in (:elements, :atomicMass, :species, :atoms, :molarMass)
    @test (f, getfield(smC, f)) == (f, getfield(smY, f))
  end
  @test all((a.ranges, a.coefficients) == (b.ranges, b.coefficients) for (a, b) in zip(smC.thermo, smY.thermo))
  c = both[1][1]
  @test c.transport[findfirst(==("H2O"), c.species)] ==
        Oblique.SpeciesTransport(2, 1.380649e-23 * 572.4, 1e-10 * 2.605, 1e-21 / 299792458.0 * 1.844,
                             0.0, 4.0)
  @test c.transport[findfirst(==("H2"), c.species)] ==
        Oblique.SpeciesTransport(1, 1.380649e-23 * 38.0, 1e-10 * 2.92, 0.0, 1e-30 * 0.79, 280.0)
  @test all(isnothing, Oblique.readChemkin(joinpath(gri, "grimech30.dat"); thermo = "thermo30.dat").transport)
end

# ---------------------------------------------------------------------------
# Every ideal-gas phase in the files of Cantera 3.1 gated on is read,
# its species Cantera's in Cantera's order, a phase that leaves out the species
# holding an element it does not declare included. One phase takes its species
# from a file not kept here, and is refused naming it.
@asfunction @testset "Every ideal-gas phase Cantera ships, its species Cantera's" begin
  n = 0
  for line in eachline(joinpath(CHEMISTRY_DATA, "cantera", "phases.txt"))
    startswith(line, "#") && continue
    rel, phase, names = split(line, '\t')
    path = joinpath(CHEMISTRY_DATA, rel)
    if phase == "KOH_plasma"
      @test_throws ErrorException Oblique.readCantera(path; phase = String(phase))
      continue
    end
    m = Oblique.readCantera(path; phase = String(phase))
    @test (rel, phase, m.species) == (rel, phase, split(names))
    @test all(p -> all(isfinite, p.coefficients), m.thermo)
    @test all(t -> t === nothing || t.diameter > 0, m.transport)
    n += 1
  end
  @test n >= 13
end

# ---------------------------------------------------------------------------
# Each species' molar mass, cp, h and s against Cantera's, at temperatures from
# 200 K to 5000 K within its fit's range: GRI-Mech 3.0 read from its Chemkin
# files, and Cantera's air, its air of NASA's nine-coefficient fits, its
# hydrogen and oxygen and its GRI-Mech of extended ranges. Measured: the molar
# masses within 2.4e-16 relative, cp/R within 1.7e-14, h/(RT) within 2.8e-13
# and s/R within 4.1e-14 absolute. At a nine-coefficient fit's inner breakpoint
# Cantera takes the interval above, where it takes the one below for seven, and
# Oblique takes the one below for both; the two fits differ there by about 1e-8, so
# those points are left out. The table of every species' merged intervals is
# each species' own polynomials bit for bit within its range, but at its lowest
# temperature, where it holds the continuation below, equal to round-off.
@asfunction @testset "Each species' thermodynamics against Cantera's" begin
  gri  = joinpath(CHEMISTRY_DATA, "mechanisms", "gri30")
  ship = joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0")
  R = Oblique.MOLAR_GAS_CONSTANT
  for (name, mech) in (("gri30_chemkin", Oblique.readChemkin(joinpath(gri, "grimech30.dat");
                                                         thermo = "thermo30.dat")),
                       ("air", Oblique.readCantera(joinpath(ship, "air.yaml"))),
                       ("airNASA9", Oblique.readCantera(joinpath(ship, "airNASA9.yaml"))),
                       ("h2o2", Oblique.readCantera(joinpath(ship, "h2o2.yaml"))),
                       ("gri30_highT", Oblique.readCantera(joinpath(ship, "gri30_highT.yaml"))))
    order, fx = readThermoFixture(joinpath(CHEMISTRY_DATA, "cantera", "thermo", name * ".txt"))
    @test mech.species == order
    tab = Oblique.ThermoTable(mech.thermo)
    for (k, sp) in enumerate(mech.species)
      f, p = fx[sp], mech.thermo[k]
      @test isapprox(mech.molarMass[k], f.W; rtol = 1e-15)
      @test p.referencePressure == f.p && p.ranges[1] == f.lo && p.ranges[end] == f.hi
      for row in f.values
        T = row[1]
        f.lo <= T <= f.hi || continue
        p.nine && T in p.ranges[2:end-1] && continue
        own = Oblique.speciesThermo(p, T)
        @test (sp, T, abs(own.cp - row[2]) <= 1e-13 * R) == (sp, T, true)
        @test (sp, T, abs(own.h - row[3]) <= 1e-12 * R * T) == (sp, T, true)
        @test (sp, T, abs(own.s - row[4]) <= 1e-13 * R) == (sp, T, true)
        T > f.lo && @test Oblique.speciesThermo(tab, k, T) == own
      end
    end
  end
end

# ---------------------------------------------------------------------------
# Beyond a species' fit the table holds its heat capacity at the end's value
# and continues its enthalpy and entropy from there, so the energy keeps
# rising with the temperature: below GRI-Mech's 200 K and above its 3500 K
# for hydrogen, through the intervals other species reach and beyond them all.
@asfunction @testset "Beyond its range a species' heat capacity is held" begin
  gri  = joinpath(CHEMISTRY_DATA, "mechanisms", "gri30")
  mech = Oblique.readChemkin(joinpath(gri, "grimech30.dat"); thermo = "thermo30.dat")
  tab  = Oblique.ThermoTable(mech.thermo)
  k    = findfirst(==("H2"), mech.species)
  @test mech.thermo[k].ranges == [200.0, 1000.0, 3500.0]
  @test tab.breakpoints[1] == 200.0 && tab.breakpoints[end] == 6000.0 && !tab.nine
  for (Te, Ts) in ((3500.0, (3600.0, 5000.0, 6000.0, 1.0e4)), (200.0, (150.0, 50.0)))
    e = Oblique.speciesThermo(mech.thermo[k], Te)
    for T in Ts
      t = Oblique.speciesThermo(tab, k, T)
      @test isapprox(t.cp, e.cp; rtol = 1e-14)
      @test isapprox(t.h, e.h + e.cp * (T - Te); rtol = 1e-13, atol = 1e-9 * abs(e.h))
      @test isapprox(t.s, e.s + e.cp * log(T / Te); rtol = 1e-13)
    end
  end
end

# ---------------------------------------------------------------------------
# A constant heat capacity is a polynomial of the table's kind: its cp, h and s
# are the closed forms, in the units the file states or its defaults; and the
# readers refuse, naming it, what they do not read.
@asfunction @testset "Constant heat capacities, and what the readers refuse" begin
  dir = mktempdir()
  yaml(name, text) = (p = joinpath(dir, name); write(p, text); p)
  p = yaml("cp.yaml", """
    units: {length: cm, quantity: mol, activation-energy: cal/mol}
    phases:
    - name: two
      thermo: ideal-gas
      elements: [O, N]
      species: [A, B]
    species:
    - name: A
      composition: {N: 2}
      thermo: {model: constant-cp, T0: 300 K, h0: -1.5 kcal/mol, s0: 190.0, cp0: 29.0}
    - name: B
      composition: {O: 2}
      thermo: {model: constant-cp, h0: 250.0 J/mol, cp0: 0.035 kJ/mol/K}
    """)
  m = Oblique.readCantera(p)
  @test m.species == ["A", "B"]
  for T in (100.0, 300.0, 2500.0)
    a = Oblique.speciesThermo(m.thermo[1], T)
    @test a.cp ≈ 29.0 rtol = 1e-14
    @test a.h ≈ -1.5 * 4184 + 29.0 * (T - 300) rtol = 1e-13
    @test a.s ≈ 190.0 + 29.0 * log(T / 300) rtol = 1e-13
    b = Oblique.speciesThermo(m.thermo[2], T)
    @test b.cp ≈ 35.0 rtol = 1e-14
    @test b.h ≈ 250.0 + 35.0 * (T - 298.15) rtol = 1e-13
  end

  refused(f, what) = try
    f()
    false
  catch err
    occursin(what, sprint(showerror, err))
  end
  liquid = yaml("liquid.yaml", "phases:\n- name: water\n  thermo: liquid-water-IAPWS95\n  species: [H2O]\n")
  @test refused(() -> Oblique.readCantera(liquid; phase = "water"), "not an ideal gas")
  shomate = yaml("shomate.yaml", """
    phases:
    - {name: g, thermo: ideal-gas, elements: [O], species: [O2]}
    species:
    - {name: O2, composition: {O: 2}, thermo: {model: Shomate, temperature-ranges: [298, 6000], data: []}}
    """)
  @test refused(() -> Oblique.readCantera(shomate), "'Shomate' is not read")
  unit = yaml("unit.yaml", """
    phases:
    - {name: g, thermo: ideal-gas, elements: [O], species: [O2]}
    species:
    - {name: O2, composition: {O: 2}, thermo: {model: constant-cp, h0: 1.0 furlong/mol}}
    """)
  @test refused(() -> Oblique.readCantera(unit), "'furlong'")
  plasma = joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "KOH.yaml")
  @test refused(() -> Oblique.readCantera(plasma; phase = "KOH_plasma"), "nasa_gas.yaml")

  # Chemkin: entries taken from GRI-Mech's own thermodynamic file.
  gri   = readlines(joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "thermo30.dat"))
  entry(name) = (i = findfirst(l -> startswith(l, rpad(name, 18)[1:length(name) + 1]) &&
                                     length(l) >= 80 && l[80] == '1', gri); gri[i:i + 3])
  chem(name, sections...) = (p = joinpath(dir, name); write(p, join(sections, "\n") * "\n"); p)
  thermo(entries...) = "THERMO\n   300.000  1000.000  5000.000\n" * join(vcat(entries...), "\n") * "\nEND"
  ok = chem("ok.inp", "ELEMENTS H O END", "SPECIES H2 O2 END", thermo(entry("H2"), entry("O2")))
  @test Oblique.readChemkin(ok).species == ["H2", "O2"]
  @test refused(() -> Oblique.readChemkin(chem("none.inp", "ELEMENTS H O END", "SPECIES H2 OH END",
                                           thermo(entry("H2")))), "OH has no thermodynamic data")
  @test refused(() -> Oblique.readChemkin(chem("twice.inp", "ELEMENTS H O END", "SPECIES H2 H2 END",
                                            thermo(entry("H2")))), "named twice")
  @test refused(() -> Oblique.readChemkin(chem("dup.inp", "ELEMENTS H O END", "SPECIES H2 END",
                                          thermo(entry("H2"), entry("H2")))), "twice in one source")
  @test refused(() -> Oblique.readChemkin(chem("elem.inp", "ELEMENTS H END", "SPECIES O2 END",
                                           thermo(entry("O2")))), "which the ELEMENTS section does not name")
  solid = copy(entry("O2"))
  solid[1] = solid[1][1:44] * "S" * solid[1][46:end]
  @test refused(() -> Oblique.readChemkin(chem("solid.inp", "ELEMENTS O END", "SPECIES O2 END",
                                            thermo(solid))), "a solid")
  @test refused(() -> Oblique.readChemkin(chem("xx.inp", "ELEMENTS Xx END", "SPECIES A END")),
                "no standard atomic weight")
  # A thermodynamic database's species the mechanism does not use are not read,
  # a condensed one among them, as Smooke's methane mechanism's 'therm.dat' holds.
  db = joinpath(dir, "therm.dat")
  ice = copy(solid)
  ice[1] = rpad("O2(S)", 18) * ice[1][19:end]
  write(db, join(vcat("THERMO", "   300.000  1000.000  5000.000", entry("H2"), ice, entry("O2"), "END"), "\n") * "\n")
  used = chem("used.inp", "ELEMENTS H O END", "SPECIES H2 O2 END")
  @test Oblique.readChemkin(used; thermo = "therm.dat").species == ["H2", "O2"]

  # Transport data: a file's species the mechanism does not hold skipped, a
  # species' second line ignored as ck2yaml ignores it, a TRANSPORT section of
  # the input file read alike; a species without a line, a line of five
  # numbers, a geometry that is none of the three or that its atoms do not
  # allow and a negative parameter refused.
  tran(name, rows...) = (p = joinpath(dir, name); write(p, join(rows, "\n") * "\n"); name)
  h2 = "H2     1   38.000   2.920   0.000   0.790  280.000"
  o2 = "O2     1  107.400   3.458   0.000   1.600    3.800"
  m = Oblique.readChemkin(used; thermo = "therm.dat",
                      transport = tran("ok.dat", "CH4 2 141.4 3.746 0.0 2.6 13.0", h2, o2,
                                       "H2 1 1.0 1.0 0.0 0.0 0.0"))
  @test m.transport[1] == Oblique.SpeciesTransport(1, 1.380649e-23 * 38.0, 2.92e-10, 0.0, 1e-30 * 0.79, 280.0)
  inline = chem("inline.inp", "ELEMENTS H O END", "SPECIES H2 O2 END", "TRANSPORT", h2, o2, "END")
  @test Oblique.readChemkin(inline; thermo = "therm.dat").transport == m.transport
  bad(rows...) = () -> Oblique.readChemkin(used; thermo = "therm.dat", transport = tran("bad.dat", rows...))
  @test refused(bad(h2), "O2 has no transport data")
  @test refused(bad(h2, "O2 1 107.4 3.458 0.0 1.6"), "six numbers, not 5")
  @test refused(bad(h2, "O2 3 107.4 3.458 0.0 1.6 3.8"), "none of an atom")
  @test refused(bad(h2, "O2 0 107.4 3.458 0.0 1.6 3.8"), "an atom of 2 atoms")
  @test refused(bad(h2, "O2 2 107.4 3.458 0.0 1.6 3.8"), "a nonlinear molecule of 2 atoms")
  @test refused(bad(h2, "O2 1 107.4 -3.458 0.0 1.6 3.8"), "a diameter not positive")
  @test refused(bad(h2, "O2 1 107.4 3.458 0.0 1.6 x"), "six numbers")
  sp(tr) = yaml("tr.yaml", """
    phases:
    - {name: g, thermo: ideal-gas, elements: [O], species: [O2]}
    species:
    - {name: O2, composition: {O: 2}, thermo: {model: constant-cp}, transport: $tr}
    """)
  @test Oblique.readCantera(sp("{model: gas, geometry: linear, well-depth: 107.4, diameter: 3.458}")).transport[1] ==
        Oblique.SpeciesTransport(1, 1.380649e-23 * 107.4, 1e-10 * 3.458, 0.0, 0.0, 0.0)
  @test refused(() -> Oblique.readCantera(sp("{model: ionized-gas, geometry: linear, well-depth: 1, diameter: 1}")),
                "'ionized-gas' is not read")
  @test refused(() -> Oblique.readCantera(sp("{model: gas, geometry: linear, well-depth: 107.4}")),
                "states no diameter")
  @test refused(() -> Oblique.readCantera(sp("{model: gas, geometry: bent, well-depth: 1, diameter: 1}")),
                "'bent' is none of")
end

# ===========================================================================
# The reactions.

# Two reactions alike in every field but the equation's text, which each format
# writes its own way; floats compared by their bits.
sameReaction(a, b) =
  a.reactants == b.reactants && a.products == b.products && a.reversible == b.reversible &&
  a.duplicate == b.duplicate && a.collider == b.collider && a.efficiencies == b.efficiencies &&
  isequal(a.defaultEfficiency, b.defaultEfficiency) && sameParts(a.rate, b.rate)
sameParts(a::Union{Oblique.ReactionRate,Oblique.Arrhenius,Oblique.FalloffForm}, b) =
  typeof(a) == typeof(b) && all(f -> sameParts(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))
sameParts(a::AbstractVector{Oblique.Arrhenius}, b) = length(a) == length(b) && all(sameParts.(a, b))
sameParts(a, b) = isequal(a, b)

# ---------------------------------------------------------------------------
# A mechanism's Chemkin files and the YAML ck2yaml makes of them give the same
# reactions bit for bit: GRI-Mech 3.0's 325, Li et al.'s 25, Burks and Oran's
# 48, in molecules and kelvins, each direction a reaction of its own, and the
# 20 of a mechanism written to hold every kind read, in Chemkin's default
# units, in kelvins and molecules and in kilojoules, its stated reverse rate a
# reaction of its own after the one it reverses.
@asfunction @testset "Both formats give the same reactions, bit for bit" begin
  dir = joinpath(CHEMISTRY_DATA, "mechanisms")
  for (inp, yml, n, kw) in (("gri30/grimech30.dat", "gri30/gri30.yaml", 325, (thermo = "thermo30.dat",)),
                            ("li2003/Li_2003.inp", "li2003/li2003.yaml", 25, ()),
                            ("burksoran1981/burksoran1981.inp", "burksoran1981/burksoran1981.yaml", 48, ()),
                            ("smooke/smooke.inp", "smooke/smooke.yaml", 35,
                             (thermo = "thermo.dat", transport = "tran.dat")),
                            ("kinds/kinds.inp", "kinds/kinds.yaml", 20, ()),
                            ("kinds/kindsUnits.inp", "kinds/kindsUnits.yaml", 20, ()),
                            ("kinds/kindsKJ.inp", "kinds/kindsKJ.yaml", 20, ()))
    c = Oblique.readChemkin(joinpath(dir, inp); kw...)
    y = Oblique.readCantera(joinpath(dir, yml))
    @test (inp, length(c.reactions), length(y.reactions)) == (inp, n, n)
    @test (inp, count(sameReaction(a, b) for (a, b) in zip(c.reactions, y.reactions))) == (inp, n)
  end
  kinds = Oblique.readChemkin(joinpath(dir, "kinds", "kinds.inp"))
  kindOf(r) = r.rate isa Oblique.FalloffRate ? (nameof(typeof(r.rate.form)), r.rate.activated) :
              (nameof(typeof(r.rate)), r.collider)
  @test Set(kindOf.(kinds.reactions)) ⊇ Set([(:ArrheniusRate, 0), (:ArrheniusRate, -1), (:Lindemann, false),
                                             (:Troe, false), (:SRI, false), (:Troe, true), (:PlogRate, 0),
                                             (:ChebyshevRate, 0)])
  @test any(r -> r.rate isa Oblique.ArrheniusRate && r.collider > 0, kinds.reactions)
  @test any(r -> r.rate isa Oblique.FalloffRate && r.collider > 0, kinds.reactions)
  @test count(r -> r.duplicate, kinds.reactions) == 2 && count(r -> !r.reversible, kinds.reactions) == 5
end

# The fixture of every phase's reactions as Cantera reads them, in its units.
function readReactionFixture(path)
  phases = []
  r = nothing
  for line in eachline(path)
    startswith(line, "#") && continue
    f = split(line, '\t')
    if f[1] == "phase"
      push!(phases, (file = String(f[2]), phase = String(f[3]), count = parse(Int, f[4]), reactions = []))
    elseif f[1] == "reaction"
      r = Dict{String,Any}("equation" => f[2], "type" => f[3], "reversible" => f[4] == "1",
                           "duplicate" => f[5] == "1", "rates" => [])
      push!(phases[end].reactions, r)
    elseif f[1] in ("reactants", "products")
      t = split(f[2])
      r[f[1]] = Dict(String(t[i]) => parse(Float64, t[i + 1]) for i = 1:2:length(t))
    elseif f[1] == "third"
      t = length(f) >= 4 ? split(f[4]) : String[]
      r["third"] = (name = String(f[2]), default = parse(Float64, f[3]),
                    eff = Dict(String(t[i]) => parse(Float64, t[i + 1]) for i = 1:2:length(t)))
    elseif f[1] == "falloff"
      r["falloff"] = (form = String(f[2]), activated = f[3] == "1", coeffs = parse.(Float64, split(f[4])))
    elseif f[1] == "chebyshev"
      h = parse.(Float64, split(f[2]))
      r["chebyshev"] = (T = h[1:2], P = h[3:4],
                        data = permutedims(reshape(parse.(Float64, split(f[3])), Int(h[6]), Int(h[5]))))
    elseif f[1] != "end"
      push!(r["rates"], (String(f[1]), parse.(Float64, split(f[2]))))
    end
  end
  return phases
end

nearly(a, b; rtol = 1e-14) = a == b || abs(a - b) <= rtol * max(abs(a), abs(b))
# An Arrhenius expression in mol against Cantera's in kmol, of a rate of order n.
nearlyK(k::Oblique.Arrhenius, c, n) = nearly(k.A * 1000.0^(n - 1), c[1]) && nearly(k.b, c[2]) &&
                                  nearly(k.Ea * 1000, c[3])

# The fields of a reaction that differ from Cantera's reading of it.
function reactionDifferences(ours, c, species)
  bad = String[]
  name(k) = species[k]
  Dict(name(k) => v for (k, v) in ours.reactants) == c["reactants"] || push!(bad, "reactants")
  Dict(name(k) => v for (k, v) in ours.products) == c["products"] || push!(bad, "products")
  ours.reversible == c["reversible"] || push!(bad, "reversible")
  ours.duplicate == c["duplicate"] || push!(bad, "duplicate")
  n = Oblique.reactionOrder(ours.reactants)
  if haskey(c, "third")
    th = c["third"]
    if th.name == "M"
      # Cantera keeps an efficiency for a species the phase does not declare,
      # which acts on nothing; Oblique leaves it out.
      ours.collider == -1 || push!(bad, "collider M")
      Dict(name(k) => v for (k, v) in ours.efficiencies) == filter(p -> p.first in species, th.eff) ||
        push!(bad, "efficiencies")
      ours.defaultEfficiency == th.default || push!(bad, "default efficiency")
    else
      ours.collider > 0 && name(ours.collider) == th.name || push!(bad, "collider " * th.name)
    end
  else
    ours.collider == 0 || push!(bad, "a collider")
  end
  t, rate = c["type"], ours.rate
  if t in ("Arrhenius", "three-body-Arrhenius")
    rate isa Oblique.ArrheniusRate && nearlyK(rate.k, c["rates"][1][2], n + (ours.collider == 0 ? 0 : 1)) ||
      push!(bad, "Arrhenius")
  elseif startswith(t, "falloff") || startswith(t, "chemically-activated")
    rate isa Oblique.FalloffRate || return push!(bad, t)
    f = c["falloff"]
    rate.activated == f.activated || push!(bad, "activated")
    nearlyK(rate.high, c["rates"][1][2], rate.activated ? n - 1 : n) || push!(bad, "high")
    nearlyK(rate.low, c["rates"][2][2], rate.activated ? n : n + 1) || push!(bad, "low")
    form, x = rate.form, f.coeffs
    ok = f.form == "TroeRate" ? form isa Oblique.Troe && all(nearly.((form.A, form.T3, form.T1), x[1:3])) &&
                                (length(x) == 3 ? form.T2 == Inf : nearly(form.T2, x[4])) :
         f.form == "SriRate" ? form isa Oblique.SRI &&
                               all(nearly.((form.a, form.b, form.c, form.d, form.e)[1:length(x)], x)) :
         form isa Oblique.Lindemann
    ok || push!(bad, "falloff form")
  elseif t == "pressure-dependent-Arrhenius"
    rate isa Oblique.PlogRate && length(rate.rates) == length(c["rates"]) || return push!(bad, t)
    for (i, (role, v)) in enumerate(c["rates"])
      nearly(rate.pressures[i], parse(Float64, split(role)[2])) && nearlyK(rate.rates[i], v, n) ||
        push!(bad, "PLOG")
    end
  elseif t == "Chebyshev"
    rate isa Oblique.ChebyshevRate || return push!(bad, t)
    ch = c["chebyshev"]
    shifted = copy(rate.coefficients)
    shifted[1, 1] += 3 * (n - 1)
    all(nearly.((rate.Tmin, rate.Tmax, rate.Pmin, rate.Pmax), (ch.T..., ch.P...))) &&
      size(shifted) == size(ch.data) && all(nearly.(shifted, ch.data; rtol = 1e-13)) || push!(bad, "Chebyshev")
  else
    push!(bad, "a type not compared: " * t)
  end
  return bad
end

# ---------------------------------------------------------------------------
# Every reaction of every ideal-gas phase with kinetics in Cantera 3.1's
# files, in GRI-Mech 3.0's and Li et al.'s YAML and in the mechanism of
# every kind, as Cantera 3.1 reads it ('test/data/cantera/reactions.txt'): its
# species and coefficients, reversibility, duplicate flag, type, third body and
# efficiencies over the declared species, and its rate's parameters to
# round-off. A section of another file is read in that file's units; a phase
# taking its declared species' reactions leaves out the rest, and their
# efficiencies; an explicit collider is Cantera's, a species on both sides of a
# reaction whose sides hold different numbers of molecules, one molecule of it.
@asfunction @testset "Every reaction Cantera reads, read as it reads it" begin
  total = 0
  for ph in readReactionFixture(joinpath(CHEMISTRY_DATA, "cantera", "reactions.txt"))
    mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, ph.file); phase = ph.phase)
    @test (ph.file, ph.phase, length(mech.reactions)) == (ph.file, ph.phase, ph.count)
    length(mech.reactions) == ph.count || continue
    for (ours, c) in zip(mech.reactions, ph.reactions)
      @test (ph.file, c["equation"], reactionDifferences(ours, c, mech.species)) ==
            (ph.file, c["equation"], String[])
    end
    total += ph.count
  end
  @test total > 2000
end

# ---------------------------------------------------------------------------
# What the reaction readers refuse, naming it: a keyword not read (FORD), a
# word that is neither keyword nor species, a reaction whose elements do not
# balance, duplicates not marked, a duplicate marked with no partner, an
# explicit collider beside M whose efficiency for it is not zero, unmarked, M
# on one side, efficiencies without M, a limit without a falloff collider, a
# stated reverse rate on a falloff reaction, a unit of the REACTIONS line not
# read; and in YAML a type not read, 'orders', and a negative A not declared.
@asfunction @testset "What the reaction readers refuse" begin
  dir = mktempdir()
  gri = readlines(joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "thermo30.dat"))
  entry(name) = (i = findfirst(l -> startswith(l, rpad(name, 18)[1:length(name) + 1]) &&
                                     length(l) >= 80 && l[80] == '1', gri); gri[i:i + 3])
  names = ["H", "O", "OH", "H2", "O2", "H2O", "HO2", "AR", "N2"]
  head = "ELEMENTS H O N AR END\nSPECIES " * join(names, " ") * " END\nTHERMO\n   300.000  1000.000  5000.000\n" *
         join(vcat(entry.(names)...), "\n") * "\nEND\n"
  chem(reactions; units = "") = (p = joinpath(dir, "r" * string(hash((reactions, units))) * ".inp");
                                 write(p, head * "REACTIONS " * units * "\n" * reactions * "\nEND\n"); p)
  refused(f, what) = try
    f()
    false
  catch err
    occursin(what, sprint(showerror, err))
  end
  ok(text) = length(Oblique.readChemkin(chem(text)).reactions)
  @test ok("H+O2=O+OH 3.5E+15 -0.4 16600.\nH2+O=H+OH 5.08E+04 2.67 6290.") == 2
  @test refused(() -> Oblique.readChemkin(chem("H+O2=O+OH 3.5E+15 -0.4 16600.\n FORD/H 1.0/")), "FORD is not read")
  @test refused(() -> Oblique.readChemkin(chem("H+O2=O+OH 3.5E+15 -0.4 16600.\n XYZ/1.0/")), "'XYZ' is no keyword")
  @test refused(() -> Oblique.readChemkin(chem("H+O2=OH+OH 3.5E+15 -0.4 16600.")), "does not balance")
  @test refused(() -> Oblique.readChemkin(chem("H+O2=O+OH 3.5E+15 -0.4 16600.\nH+O2=O+OH 1.0E+13 0. 0.")),
                "duplicates not marked")
  @test refused(() -> Oblique.readChemkin(chem("H+O2=O+OH 3.5E+15 -0.4 16600.\n DUP")), "no other reaction")
  @test refused(() -> Oblique.readChemkin(chem("H+O2+M=HO2+M 2.8E+18 -0.86 0.\nH+O2+AR=HO2+AR 7.0E+17 -0.8 0.")),
                "duplicates not marked")
  @test ok("H+O2+M=HO2+M 2.8E+18 -0.86 0.\n AR/0.0/\nH+O2+AR=HO2+AR 7.0E+17 -0.8 0.") == 2
  @test refused(() -> Oblique.readChemkin(chem("H+O2+M=HO2 2.8E+18 -0.86 0.")), "on one side only")
  @test refused(() -> Oblique.readChemkin(chem("H+O2=O+OH 3.5E+15 -0.4 16600.\n H2/2.0/")), "has no third body M")
  @test refused(() -> Oblique.readChemkin(chem("H+O2=HO2 4.6E+12 0.44 0.\n LOW/6.4E+20 -1.72 525./")),
                "marks no falloff collider")
  @test refused(() -> Oblique.readChemkin(chem("H+O2(+M)=HO2(+M) 4.6E+12 0.44 0.\n LOW/6.4E+20 -1.72 525./\n REV/1.0 0. 0./")),
                "not a reversible Arrhenius reaction")
  @test refused(() -> Oblique.readChemkin(chem("H+O2=O+OH 3.5E+15 -0.4 16600."; units = "FURLONGS")),
                "FURLONGS is not read")

  yaml(name, text) = (p = joinpath(dir, name); write(p, text); p)
  cp(joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "gri30.yaml"), joinpath(dir, "gri.yaml"); force = true)
  phase = """
    units: {length: cm, quantity: mol, activation-energy: cal/mol}
    phases:
    - {name: g, thermo: ideal-gas, elements: [O, H], species: [{gri.yaml/species: [H, O, OH, H2, O2]}],
       kinetics: gas, reactions: all}
    """
  @test refused(() -> Oblique.readCantera(yaml("bm.yaml", phase * """
    reactions:
    - {equation: H + O2 <=> O + OH, type: Blowers-Masel, rate-constant: {A: 1.0e13, b: 0, Ea0: 1000, w: 1e9}}
    """)), "'Blowers-Masel' is not read")
  @test refused(() -> Oblique.readCantera(yaml("ord.yaml", phase * """
    reactions:
    - {equation: H + O2 <=> O + OH, rate-constant: {A: 1.0e13, b: 0, Ea: 1000}, orders: {H: 1.5}}
    """)), "'orders'")
  @test refused(() -> Oblique.readCantera(yaml("neg.yaml", phase * """
    reactions:
    - {equation: H + O2 <=> O + OH, rate-constant: {A: -1.0e13, b: 0, Ea: 1000}}
    """)), "negative-A")
  @test length(Oblique.readCantera(yaml("negok.yaml", phase * """
    reactions:
    - {equation: H + O2 <=> O + OH, rate-constant: {A: -1.0e13, b: 0, Ea: 1000}, negative-A: true}
    """)).reactions) == 1
end
