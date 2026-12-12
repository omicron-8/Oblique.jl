# Cantera's YAML mechanisms [Cantera]: a phase's elements, species and their
# thermodynamics, NASA polynomials of seven or nine coefficients or a constant
# heat capacity, and their molecular parameters, and its reactions.

"""
    readCantera(path; phase = nothing)

The elements, species, thermodynamics and reactions of an ideal-gas phase of
a YAML file as Cantera writes it [Cantera](@cite), in SI units: `phase` names
the phase, by default the file's only ideal gas. A phase's species may come
from another file beside it, as `{gri30.yaml/species: [...]}` names them, and a
phase that says `skip-undeclared-elements` leaves out a species holding an
element it does not name. A species' fit is `NASA7`, `NASA9` or `constant-cp`.
A species' `transport` entry of the `gas` model gives its molecular
parameters, in the customary units Cantera reads them in, kelvins, angstroms,
debyes and cubic angstroms. A phase with `kinetics: gas` takes its reactions as Cantera does, from the
sections its `reactions` names, by default those of the `reactions` section
whose species it declares: elementary, three-body, falloff and chemically
activated by Lindemann, Troe and SRI, `pressure-dependent-Arrhenius` and
`Chebyshev`. Any other model or type, a phase that is not an ideal gas, a
quantity in a unit not known here, a reaction whose elements do not balance
and a duplicate not marked as one are refused by name.
"""
function readCantera(path::AbstractString; phase = nothing)
  doc = readYAML(path)
  doc isa YAMLMapping && haskey(doc, "phases") ||
    error("Cantera YAML ", path, ": the file defines no phases")
  gases = [p for p in doc["phases"] if get(p, "thermo", nothing) == "ideal-gas"]
  if phase === nothing
    length(gases) == 1 ||
      error("Cantera YAML ", path, ": the file defines ", length(gases), " ideal-gas phases (",
            join([p["name"] for p in gases], ", "), "); name one with 'phase'")
    ph = gases[1]
  else
    i = findfirst(p -> get(p, "name", nothing) == phase, doc["phases"])
    i === nothing && error("Cantera YAML ", path, ": no phase is named ", phase)
    ph = doc["phases"][i]
    get(ph, "thermo", nothing) == "ideal-gas" ||
      error("Cantera YAML ", path, ": the phase ", phase, " is '", get(ph, "thermo", "?"),
            "', not an ideal gas")
  end
  units = yamlUnits(get(doc, "units", nothing))

  elements = [String(e) for e in get(ph, "elements", String[])]
  isempty(elements) && error("Cantera YAML ", path, ": the phase ", ph["name"], " names no elements")
  custom = Dict{String,Float64}()
  for e in get(doc, "elements", Any[])
    custom[String(e["symbol"])] = yamlQuantity(e["atomic-weight"], 1.0, units, path)
  end
  masses = [haskey(custom, e) ? custom[e] / 1000 : standardAtomicMass(e) for e in elements]

  entries = phaseSpecies(doc, ph, path)
  if get(ph, "skip-undeclared-elements", false) == true
    # As Cantera does: a species holding an element the phase does not name is
    # left out of it.
    entries = [s for s in entries if all(el -> el in elements, keys(get(s, "composition", YAMLMapping())))]
  end
  names   = [String(s["name"]) for s in entries]
  for (i, n) in enumerate(names)
    n in names[1:i - 1] && error("Cantera YAML ", path, ": the species ", n, " is named twice")
  end
  atoms = zeros(length(names), length(elements))
  fits  = NASAPolynomials[]
  parameters = Union{Nothing,SpeciesTransport}[nothing for _ in names]
  for (s, sp) in enumerate(entries)
    for (el, count) in get(sp, "composition", YAMLMapping())
      e = findfirst(==(el), elements)
      e === nothing && error("Cantera YAML ", path, ": the species ", names[s], " holds ", el,
                             ", which the phase ", ph["name"], " does not name")
      atoms[s, e] = Float64(count)
    end
    push!(fits, yamlThermo(sp, units, path))
    parameters[s] = yamlTransport(sp, nonElectronAtoms(atoms, elements, s), path)
  end
  molar = [molarMassOf(view(atoms, s, :), masses) for s in eachindex(names)]
  reactions = yamlReactions(doc, ph, names, units, path)
  checkReactions(reactions, atoms, names, "Cantera YAML " * path)
  return Mechanism(String(ph["name"]), elements, masses, names, atoms, molar, fits, reactions,
                   parameters)
end

# A species' molecular parameters, or nothing where it states none: the keys
# Cantera's gas model reads, the well depth and the diameter required and the
# rest zero by default.
function yamlTransport(sp, nAtoms, path)
  tr = get(sp, "transport", nothing)
  tr === nothing && return nothing
  where = string("Cantera YAML ", path, ": the species ", sp["name"])
  get(tr, "model", "?") == "gas" ||
    error(where, "'s transport model '", get(tr, "model", "?"), "' is not read; gas is")
  for key in ("geometry", "well-depth", "diameter")
    haskey(tr, key) || error(where, "'s transport data states no ", key)
  end
  geometry = findfirst(==(tr["geometry"]), ("atom", "linear", "nonlinear"))
  geometry === nothing && error(where, "'s geometry '", tr["geometry"], "' is none of atom, ",
                                "linear and nonlinear")
  number(key) = Float64(get(tr, key, 0.0))
  return customaryTransport(geometry - 1, number("well-depth"), number("diameter"),
                            number("dipole"), number("polarizability"),
                            number("rotational-relaxation"), nAtoms, where)
end

# The phase's species entries in its order: 'all' of the file's 'species'
# section, a list of its names, or a list of single mappings each naming a
# section, of this file or of one beside it as 'file.yaml/section', and 'all'
# or a list of names from it.
function phaseSpecies(doc, ph, path)
  spec = get(ph, "species", "all")
  pick(section, names, where) = names == "all" ? collect(section) :
    [begin
       i = findfirst(s -> s["name"] == n, section)
       i === nothing && error("Cantera YAML ", where, ": no species is named ", n)
       section[i]
     end for n in names]
  section(name) = begin
    if occursin('/', name)
      file, sec = split(name, '/'; limit = 2)
      other = joinpath(dirname(path), file)
      isfile(other) || error("Cantera YAML ", path, ": the species of ", name, " are in ", file,
                             ", which is not beside it")
      odoc = readYAML(other)
      haskey(odoc, sec) || error("Cantera YAML ", other, ": no section is named ", sec)
      odoc[sec], other
    else
      haskey(doc, name) || error("Cantera YAML ", path, ": no section is named ", name)
      doc[name], path
    end
  end
  if spec isa String || (spec isa Vector && all(x -> x isa String, spec))
    sec, where = section("species")
    return pick(sec, spec, where)
  end
  out = Any[]
  for m in spec
    m isa YAMLMapping && length(m) == 1 ||
      error("Cantera YAML ", path, ": a phase's species are a list of names or of sections")
    name, names = first(m)
    sec, where = section(name)
    append!(out, pick(sec, names, where))
  end
  return out
end

# A species' thermodynamics as NASA polynomials of nine coefficients.
function yamlThermo(sp, units, path)
  name = sp["name"]
  th   = get(sp, "thermo", nothing)
  th === nothing && error("Cantera YAML ", path, ": the species ", name, " has no thermo")
  model = get(th, "model", "?")
  pref  = haskey(th, "reference-pressure") ?
          yamlQuantity(th["reference-pressure"], 1.0, units, path) : ONE_ATMOSPHERE
  if model == "NASA7" || model == "NASA9"
    ranges = Float64.(th["temperature-ranges"])
    data   = th["data"]
    length(data) == length(ranges) - 1 ||
      error("Cantera YAML ", path, ": the species ", name, " has ", length(data),
            " sets of coefficients for ", length(ranges) - 1, " ranges")
    issorted(ranges; lt = <=) ||
      error("Cantera YAML ", path, ": the species ", name, "'s temperature ranges do not ascend")
    width = model == "NASA7" ? 7 : 9
    coef  = zeros(9, length(data))
    for (i, d) in enumerate(data)
      length(d) == width || error("Cantera YAML ", path, ": the species ", name, "'s ", model,
                                  " data has ", length(d), " coefficients, not ", width)
      coef[:, i] = width == 7 ? nineOfSeven(Float64.(d)) : Float64.(d)
    end
    return NASAPolynomials(ranges, coef, width == 9, pref)
  elseif model == "constant-cp"
    T0  = yamlQuantity(get(th, "T0", 298.15), 1.0, units, path)
    h0  = yamlQuantity(get(th, "h0", 0.0), energyPerQuantity(units), units, path)
    s0  = yamlQuantity(get(th, "s0", 0.0), energyPerQuantity(units), units, path)
    cp0 = yamlQuantity(get(th, "cp0", 0.0), energyPerQuantity(units), units, path)
    Tmin = yamlQuantity(get(th, "T-min", 0.1), 1.0, units, path)
    Tmax = yamlQuantity(get(th, "T-max", Inf), 1.0, units, path)
    return NASAPolynomials([Tmin, Tmax], reshape(constantCpCoefficients(T0, h0, s0, cp0), 9, 1),
                           false, pref)
  end
  error("Cantera YAML ", path, ": the species ", name, "'s thermo model '", model,
        "' is not read; NASA7, NASA9 and constant-cp are")
end

# A file's default units, Cantera's own where it states none: the energy, the
# quantity, the length, the time, the pressure, and the activation energy, by
# default the energy per quantity.
function yamlUnits(u)
  energy, quantity, len, time, pressure = "J", "kmol", "m", "s", "Pa"
  activation = nothing
  if u isa YAMLMapping
    energy     = String(get(u, "energy", energy))
    quantity   = String(get(u, "quantity", quantity))
    len        = String(get(u, "length", len))
    time       = String(get(u, "time", time))
    pressure   = String(get(u, "pressure", pressure))
    activation = get(u, "activation-energy", nothing)
  end
  activation = activation === nothing ? energy * "/" * quantity : String(activation)
  return (energy = energy, quantity = quantity, length = len, time = time, pressure = pressure,
          activation = activation)
end

# The SI factor of a molar energy written without its unit, in J/mol.
energyPerQuantity(units) = unitFactor(units.energy * "/" * units.quantity, "the file's units")

# A quantity in SI: a number in the file's default units, by 'default', or a
# string of a number and its unit.
yamlQuantity(x, default, units, path) = quantityAt(x, default, "Cantera YAML " * path)

# The same, an error naming 'where'.
function quantityAt(x, default, where)
  x isa Real && return Float64(x) * default
  m = match(r"^\s*([-+0-9.eE]+)\s+(.+)$", String(x))
  m === nothing && error(where, ": '", x, "' is no quantity")
  return parse(Float64, m.captures[1]) * unitFactor(m.captures[2], where)
end

# The reaction types read, as Cantera 2.5 and 3 write them; an entry with no
# type is elementary or, by its equation, three-body.
const YAML_REACTION_TYPES = ("elementary", "three-body", "falloff", "chemically-activated",
                             "pressure-dependent-Arrhenius", "Chebyshev")

# The keys of a reaction entry that change its rate and are not read.
const YAML_REACTION_REFUSED = ("orders", "negative-orders", "nonreactant-orders", "Tsang",
                               "rate-constant-units")

# A phase's reactions as Cantera takes them: none without 'kinetics'; with
# 'kinetics: gas' those of the sections its 'reactions' names, each 'all' of
# a section or its 'declared-species', the reactions whose species the phase
# declares, by default the 'reactions' section's declared species. A phase
# saying 'skip-undeclared-third-bodies' leaves out an efficiency for a species
# it does not declare.
function yamlReactions(doc, ph, species, units, path)
  kinetics = get(ph, "kinetics", nothing)
  kinetics === nothing && return Reaction[]
  kinetics == "gas" || error("Cantera YAML ", path, ": the phase ", ph["name"], "'s kinetics '", kinetics,
                             "' is not read; 'gas' is")
  spec = get(ph, "reactions", nothing)
  sources = if spec === nothing
    haskey(doc, "reactions") ? [("reactions", "declared-species")] : Tuple{String,String}[]
  elseif spec == "none"
    Tuple{String,String}[]
  elseif spec == "all" || spec == "declared-species"
    [("reactions", String(spec))]
  elseif spec isa Vector
    [m isa YAMLMapping ? (String(first(m)[1]), String(first(m)[2])) : (String(m), "all") for m in spec]
  else
    error("Cantera YAML ", path, ": the phase ", ph["name"], "'s reactions '", spec, "' are not read")
  end
  skip3 = get(ph, "skip-undeclared-third-bodies", false) == true
  out = Reaction[]
  for (name, mode) in sources
    mode in ("all", "declared-species") ||
      error("Cantera YAML ", path, ": the reactions of ", name, " are '", mode, "', not read")
    entries, where, sdoc = yamlSection(doc, name, path)
    # A section is read in its own file's units.
    u  = sdoc === doc ? units : yamlUnits(get(sdoc, "units", nothing))
    ru = reactionUnits(length = u.length, quantity = u.quantity, time = u.time, activation = u.activation,
                       pressure = u.pressure, where = where)
    declared = mode == "declared-species"
    for r in entries
      reaction = yamlReaction(r, species, ru, where; skipUndeclared = declared,
                              skipThirdBodies = skip3 || declared)
      reaction === nothing || push!(out, reaction)
    end
  end
  return out
end

# A section of this file, or of one beside it as 'file.yaml/section'.
function yamlSection(doc, name, path)
  if occursin('/', name)
    file, sec = split(name, '/'; limit = 2)
    other = joinpath(dirname(path), file)
    isfile(other) || error("Cantera YAML ", path, ": the reactions of ", name, " are in ", file,
                           ", which is not beside it")
    odoc = readYAML(other)
    haskey(odoc, sec) || error("Cantera YAML ", other, ": no section is named ", sec)
    return odoc[sec], "Cantera YAML " * other, odoc
  end
  haskey(doc, name) || error("Cantera YAML ", path, ": no section is named ", name)
  return doc[name], "Cantera YAML " * path, doc
end

# One reaction entry, or nothing for one naming a species the phase does not
# declare where it may skip it.
function yamlReaction(r, species, units, where; skipUndeclared, skipThirdBodies)
  eq = String(r["equation"])
  type = get(r, "type", nothing)
  type === nothing || type in YAML_REACTION_TYPES ||
    error(where, ": the reaction ", eq, "'s type '", type, "' is not read")
  for key in YAML_REACTION_REFUSED
    haskey(r, key) && error(where, ": the reaction ", eq, " states '", key, "', which is not read")
  end
  parsed = parseEquation(eq, species, where; undeclared = skipUndeclared ? :skip : :refuse)
  parsed === nothing && return nothing
  falloff = type in ("falloff", "chemically-activated")
  falloff == (parsed.falloff != 0) ||
    error(where, ": the reaction ", eq, falloff ? " is a falloff reaction and marks no collider" :
          " marks a falloff collider and is not a falloff reaction")
  arrhenius = type === nothing || type in ("elementary", "three-body")
  collider, reac, prod = colliderOf(parsed, arrhenius, eq, where)
  type == "three-body" && collider == 0 &&
    error(where, ": the reaction ", eq, " is a three-body reaction and names no third body")
  order = reactionOrder(reac)
  negative = get(r, "negative-A", false) == true
  k(entry, n) = yamlArrhenius(entry, units, n, eq, where, negative)
  rate = if falloff
    form = haskey(r, "Troe") ? (t = r["Troe"]; Troe(Float64(t["A"]), Float64(t["T3"]), Float64(t["T1"]),
                                                     Float64(get(t, "T2", Inf)))) :
           haskey(r, "SRI") ? (t = r["SRI"]; SRI(Float64(t["A"]), Float64(t["B"]), Float64(t["C"]),
                                                  Float64(get(t, "D", 1.0)), Float64(get(t, "E", 0.0)))) :
           Lindemann()
    # Chemically activated, the low-pressure limit is the reaction's own order.
    activated = type == "chemically-activated"
    FalloffRate(k(r["high-P-rate-constant"], activated ? order - 1 : order),
                k(r["low-P-rate-constant"], activated ? order : order + 1), form, activated)
  elseif type == "pressure-dependent-Arrhenius"
    rates = [(quantityAt(e["P"], units.pressure, where), k(e, order)) for e in r["rate-constants"]]
    sort!(rates; by = first)
    PlogRate(first.(rates), last.(rates))
  elseif type == "Chebyshev"
    T, P = r["temperature-range"], r["pressure-range"]
    data = r["data"]
    coefficients = [Float64(data[i][j]) for i in eachindex(data), j in eachindex(data[1])]
    siChebyshev(quantityAt(T[1], 1.0, where), quantityAt(T[2], 1.0, where),
                quantityAt(P[1], units.pressure, where), quantityAt(P[2], units.pressure, where),
                coefficients, units, order)
  else
    ArrheniusRate(k(r["rate-constant"], order + (collider == 0 ? 0 : 1)))
  end
  named = haskey(r, "efficiencies") ? [String(n) => Float64(e) for (n, e) in r["efficiencies"]] :
          Pair{String,Float64}[]
  isempty(named) || collider == -1 ||
    error(where, ": the reaction ", eq, " states efficiencies and has no third body M")
  effs = efficienciesOf(named, species, eq, where; skipUndeclared = skipThirdBodies)
  default = collider == -1 ? Float64(get(r, "default-efficiency", 1.0)) : 0.0
  return Reaction(eq, reac, prod, parsed.reversible, get(r, "duplicate", false) == true, rate, collider,
                  effs, default)
end

# An Arrhenius entry of a rate of the given order: numbers in the file's units,
# through the conversion Chemkin's reader shares, or quantities with their own.
function yamlArrhenius(e, units, order, eq, where, negative)
  A, b, Ea = e["A"], Float64(e["b"]), e["Ea"]
  k = if A isa Real && Ea isa Real
    siArrhenius(Float64(A), b, Float64(Ea), units, order)
  else
    a  = A isa Real ? Float64(A) * units.concentration^(1 - order) / units.time : quantityAt(A, 1.0, where)
    ea = Ea isa Real ? Float64(Ea) * units.activation :
         endswith(strip(String(Ea)), " K") ? quantityAt(Ea, 1.0, where) * MOLAR_GAS_CONSTANT :
         quantityAt(Ea, 1.0, where)
    Arrhenius(a, b, ea)
  end
  k.A >= 0 || negative || error(where, ": the reaction ", eq, " has a negative A and does not say 'negative-A'")
  return k
end
