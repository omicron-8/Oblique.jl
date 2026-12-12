# What both mechanism readers share: the units a mechanism is written in and
# their SI factors, a reaction's equation, and the checks Cantera makes of a
# mechanism's reactions. Both readers convert through the same functions, so a
# mechanism's tables do not depend on the format it came from, bit for bit.

# A species' molecular parameters from the customary units both formats write
# them in, converted as Cantera converts them: the well depth from kelvins to
# joules, the diameter from angstroms, the dipole moment from debyes and the
# polarizability from cubic angstroms. Cantera's checks: a geometry its atoms
# allow, the electron not counted, and no negative parameter.
function customaryTransport(geometry::Int, wellDepth, diameter, dipole, polarizability,
                            relaxation, nAtoms, where)
  n = isinteger(nAtoms) ? Int(nAtoms) : nAtoms
  geometry in (0, 1, 2) ||
    error(where, ": the geometry ", geometry, " is none of an atom (0), a linear (1) and a ",
          "nonlinear (2) molecule")
  geometry == 0 && n > 1 && error(where, ": an atom of ", n, " atoms")
  geometry == 1 && n < 2 && error(where, ": a linear molecule of ", n, " atom")
  geometry == 2 && n < 3 && error(where, ": a nonlinear molecule of ", n, " atoms")
  wellDepth >= 0 || error(where, ": a negative well depth")
  diameter > 0 || error(where, ": a diameter not positive")
  dipole >= 0 || error(where, ": a negative dipole moment")
  polarizability >= 0 || error(where, ": a negative polarizability")
  relaxation >= 0 || error(where, ": a negative rotational relaxation number")
  return SpeciesTransport(geometry, BOLTZMANN * wellDepth, 1e-10 * diameter,
                          1e-21 / LIGHT_SPEED * dipole, 1e-30 * polarizability, relaxation)
end

# A species' atoms for the geometry's check, the electron not counted.
nonElectronAtoms(atoms, elements, s) =
  sum(atoms[s, e] for e in eachindex(elements) if lowercase(elements[e]) != "e"; init = 0.0)

# The SI factor of each unit a quantity may be written in, molar ones per mole.
const UNIT_FACTORS = Dict{String,Float64}(
  "J" => 1.0, "kJ" => 1e3, "MJ" => 1e6, "cal" => 4.184, "kcal" => 4184.0, "erg" => 1e-7,
  "eV" => 96485.33212331001, "mol" => 1.0, "kmol" => 1e3, "gmol" => 1.0, "molec" => 1 / 6.02214076e23,
  "K" => 1.0, "Pa" => 1.0, "kPa" => 1e3, "MPa" => 1e6, "bar" => 1e5, "atm" => 101325.0,
  "dyn" => 1e-5, "m" => 1.0, "cm" => 1e-2, "mm" => 1e-3, "s" => 1.0, "ms" => 1e-3, "kg" => 1.0,
  "g" => 1e-3)

# A unit expression's SI factor: units joined by '*' and '/', each with an
# optional '^power'.
function unitFactor(expr::AbstractString, where)
  f = 1.0
  for (k, part) in enumerate(split(expr, '/'))
    for u in split(part, '*')
      u = strip(u)
      isempty(u) && continue
      base, power = occursin('^', u) ? split(u, '^') : (u, "1")
      haskey(UNIT_FACTORS, base) || error(where, ": the unit '", base, "' in '", expr,
                                          "' is not known here")
      p = parse(Float64, power)
      f *= UNIT_FACTORS[base]^(k == 1 ? p : -p)
    end
  end
  return f
end

# A reaction's units in SI: a concentration's, the time's, an activation
# energy's per mole and a pressure's, from the names a mechanism writes them in.
# An activation energy in kelvins is Ea/R.
function reactionUnits(; length, quantity, time = "s", activation, pressure = "Pa", where)
  return (concentration = unitFactor(quantity, where) / unitFactor(length, where)^3,
          time = unitFactor(time, where),
          activation = activation == "K" ? MOLAR_GAS_CONSTANT : unitFactor(activation, where),
          pressure = unitFactor(pressure, where))
end

# An Arrhenius expression of a rate of the given order, written in 'units', in
# SI.
siArrhenius(A, b, Ea, units, order) =
  Arrhenius(A * units.concentration^(1 - order) / units.time, b, Ea * units.activation)

# Chebyshev's coefficients of log10 k written in 'units', in SI: the units
# move the first.
function siChebyshev(Tmin, Tmax, Pmin, Pmax, coefficients, units, order)
  c = copy(coefficients)
  c[1, 1] += log10(units.concentration^(1 - order) / units.time)
  return ChebyshevRate(Tmin, Tmax, Pmin, Pmax, c)
end

# A reaction's equation: its reactants and products, merged and in the order
# written, by the species' index; whether it is reversible; whether a third
# body 'M' is written on both sides; and a falloff marker '(+M)' or '(+X)', -1
# for M and a species' index for X. The terms are joined by '+', with or
# without spaces, a coefficient before a species' name; a name that holds '+'
# is found by joining terms. 'undeclared' is what a species the mechanism does
# not hold does: ':refuse' it, or ':skip' the reaction, which returns nothing.
function parseEquation(text::AbstractString, species, where; undeclared = :refuse)
  eq = strip(text)
  reversible, sides = if occursin("<=>", eq)
    true, split(eq, "<=>")
  elseif occursin("=>", eq)
    false, split(eq, "=>")
  elseif occursin("<=", eq)
    error(where, ": the reaction ", eq, " runs backward ('<='), which no mechanism reader takes")
  elseif occursin('=', eq)
    true, split(eq, '=')
  else
    error(where, ": '", eq, "' is no reaction's equation")
  end
  length(sides) == 2 || error(where, ": the reaction ", eq, " has more than one arrow")
  markers = String[]
  sideTerms = map(sides) do side
    m = match(r"\(\s*\+\s*([^)\s]+)\s*\)", side)
    if m !== nothing
      push!(markers, m.captures[1])
      side = replace(side, m.match => "")
    end
    equationTerms(side, species, eq, where)
  end
  falloff = 0
  if !isempty(markers)
    length(markers) == 2 && markers[1] == markers[2] ||
      error(where, ": the reaction ", eq, " states its falloff collider on one side only, or two of them")
    name = markers[1]
    falloff = name == "M" ? -1 : something(findfirst(==(name), species), 0)
    if falloff == 0
      undeclared === :skip && return nothing
      error(where, ": the reaction ", eq, "'s collider ", name, " is no species of the mechanism")
    end
  end
  thirdBody = falloff == 0 && any(t -> t[1] == "M", sideTerms[1])
  thirdBody == any(t -> t[1] == "M", sideTerms[2]) ||
    error(where, ": the reaction ", eq, " writes its third body M on one side only")
  out = map(sideTerms) do terms
    merged = Pair{Int,Float64}[]
    for (name, coef) in terms
      name == "M" && continue
      k = findfirst(==(name), species)
      if k === nothing
        undeclared === :skip && return nothing
        error(where, ": the reaction ", eq, " names ", name, ", which is no species of the mechanism")
      end
      j = findfirst(p -> p.first == k, merged)
      j === nothing ? push!(merged, k => coef) : (merged[j] = k => merged[j].second + coef)
    end
    merged
  end
  (out[1] === nothing || out[2] === nothing) && return nothing
  return (reactants = out[1], products = out[2], reversible = reversible, thirdBody = thirdBody,
          falloff = falloff)
end

# One side's terms as (name, coefficient). Written with spaces around each
# '+', as Cantera writes it, the side splits there, so a name may hold '+'
# ('HCO+'); written without, as Chemkin may, it splits at every '+' and terms
# are joined again until each is a coefficient and a species or M.
function equationTerms(side, species, eq, where)
  if occursin(r"\s\+\s", side)
    return [begin
              t = strip(p)
              m = (t == "M" || t in species) ? nothing : match(r"^(\d+(?:\.\d*)?|\.\d+)\s+(.+)$", t)
              m === nothing ? (String(t), 1.0) : (String(m.captures[2]), parse(Float64, m.captures[1]))
            end for p in split(strip(side), r"\s+\+\s+")]
  end
  parts = split(side, '+')
  terms = Tuple{String,Float64}[]
  acc = ""
  for (i, p) in enumerate(parts)
    acc = isempty(acc) ? String(p) : acc * "+" * p
    t = equationTerm(strip(acc), species)
    if t !== nothing
      push!(terms, t)
      acc = ""
    elseif i == length(parts)
      # The last term names nothing known: a species of another phase, which
      # the caller refuses or skips by name.
      m = match(r"^(\d+(?:\.\d*)?|\.\d+)?\s*(.+)$", strip(acc))
      m === nothing && error(where, ": the reaction ", eq, " has a term '", acc, "' that names nothing")
      push!(terms, (String(m.captures[2]), m.captures[1] === nothing ? 1.0 : parse(Float64, m.captures[1])))
    end
  end
  return terms
end

function equationTerm(term, species)
  isempty(term) && return nothing
  (term == "M" || term in species) && return (String(term), 1.0)
  m = match(r"^(\d+(?:\.\d*)?|\.\d+)\s*(.+)$", term)
  m === nothing && return nothing
  name = String(strip(m.captures[2]))
  (name == "M" || name in species) || return nothing
  return (name, parse(Float64, m.captures[1]))
end

# Cantera's explicit third body: a species written on both sides of a reaction
# whose sides hold different numbers of molecules, 'H + O2 + N2 <=> HO2 + N2'
# or '2 H + H2 <=> H2 + H2', one molecule of it taken off each side as the
# reaction's collider; where the sides hold as many, 'CH2(S) + N2 <=> CH2 +
# N2', it is a reactant. Returns the collider's index, or 0, and the two sides
# without it.
function explicitCollider(reactants, products, eq, where)
  sum(last, reactants; init = 0.0) == sum(last, products; init = 0.0) && return 0, reactants, products
  candidates = [k for (k, c) in reactants if isinteger(c) && any(p -> p.first == k && isinteger(p.second), products)]
  isempty(candidates) && return 0, reactants, products
  length(candidates) == 1 ||
    error(where, ": the reaction ", eq, " holds more than one species on both sides, so its third body is ",
          "not known")
  k = candidates[1]
  less(side) = [p.first == k ? (k => p.second - 1) : p for p in side if !(p.first == k && p.second == 1)]
  return k, less(reactants), less(products)
end

# A rate's order: the reactants' molecules, and one more for a third body.
reactionOrder(reactants) = sum(last, reactants; init = 0.0)

# The efficiencies of a third body by species' name, as (index => efficiency);
# a name the mechanism does not hold is refused, or skipped where the phase
# says so.
function efficienciesOf(named, species, eq, where; skipUndeclared = false)
  out = Pair{Int,Float64}[]
  for (name, e) in named
    k = findfirst(==(name), species)
    if k === nothing
      skipUndeclared && continue
      error(where, ": the reaction ", eq, " has an efficiency for ", name, ", which is no species of the ",
            "mechanism")
    end
    push!(out, k => Float64(e))
  end
  return out
end

# The checks Cantera makes of a mechanism's reactions: every element balanced
# across each reaction; and two reactions of one type, the same species and the same third body, the one the reverse
# of the other where both are reversible, marked as duplicates, as a reaction
# marked as one must have one. An explicit collider X duplicates a reaction
# with M whose efficiency for X is not zero.
function checkReactions(reactions, atoms, species, where)
  for r in reactions
    for e in axes(atoms, 2)
      lhs = sum(c * atoms[k, e] for (k, c) in r.reactants; init = 0.0)
      rhs = sum(c * atoms[k, e] for (k, c) in r.products; init = 0.0)
      abs(lhs - rhs) <= 1e-6 * max(1.0, abs(lhs)) ||
        error(where, ": the reaction ", r.equation, " does not balance its elements")
    end
  end
  sides(r) = (sort(r.reactants; by = first), sort(r.products; by = first))
  kind(r) = (typeof(r.rate), r.collider == 0, r.rate isa FalloffRate && r.rate.activated)
  found = falses(length(reactions))
  for i in eachindex(reactions), j = i + 1 : length(reactions)
    a, b = reactions[i], reactions[j]
    kind(a) == kind(b) || continue
    (ra, pa), (rb, pb) = sides(a), sides(b)
    same = (ra == rb && pa == pb) || (a.reversible && b.reversible && ra == pb && pa == rb)
    same || continue
    if a.collider != b.collider
      # an explicit collider beside M duplicates it unless M's efficiency for it is zero
      m, x = a.collider == -1 ? (a, b) : b.collider == -1 ? (b, a) : (nothing, nothing)
      m === nothing && continue
      x.collider > 0 || continue
      eff = something(findfirst(p -> p.first == x.collider, m.efficiencies), 0)
      (eff == 0 ? m.defaultEfficiency : m.efficiencies[eff].second) == 0 && continue
    end
    a.duplicate && b.duplicate ||
      error(where, ": the reactions ", a.equation, " and ", b.equation, " are duplicates not marked as such")
    found[i] = found[j] = true
  end
  for (i, r) in enumerate(reactions)
    r.duplicate && !found[i] &&
      error(where, ": the reaction ", r.equation, " is marked a duplicate, and no other reaction is one of it")
  end
  return reactions
end

# A reaction's third body, from its equation: a falloff marker's, M's, or for
# an Arrhenius rate Cantera's explicit collider; with the sides it leaves.
function colliderOf(parsed, arrhenius::Bool, eq, where)
  parsed.falloff != 0 && return parsed.falloff, parsed.reactants, parsed.products
  parsed.thirdBody && return -1, parsed.reactants, parsed.products
  arrhenius && return explicitCollider(parsed.reactants, parsed.products, eq, where)
  return 0, parsed.reactants, parsed.products
end
