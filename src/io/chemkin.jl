# Chemkin's mechanism files [Kee1996]: the ELEMENTS, SPECIES, THERMO,
# REACTIONS and TRANSPORT sections of an input file, a thermodynamic file of
# NASA polynomials in Chemkin's fixed columns and a transport file of each
# species' molecular parameters [Kee1986].

"""
    readChemkin(mechanism; thermo = nothing, transport = nothing)

The elements, species, thermodynamics and reactions of a mechanism in
Chemkin's format [Kee1996](@cite), in SI units. `mechanism` is the path of its
input file, whose `ELEMENTS` and `SPECIES` sections name the elements and
species, whose `THERMO` section, if it has one, their NASA polynomials of seven
coefficients, and whose `REACTIONS` section, with its units, the reactions;
`thermo` is the path of a thermodynamic file such as `therm.dat`, relative to
the input file's directory, for the species the input file does not state;
`transport` is the path of a transport file such as `tran.dat` [Kee1986](@cite),
each line a species' name, its geometry (0, 1 or 2), its Lennard-Jones well
depth in K and diameter in angstroms, its dipole moment in debyes, its
polarizability in cubic angstroms and its rotational relaxation number, of
which the mechanism's species are taken, the first line for a species named
twice as Cantera's `ck2yaml` takes it; a `TRANSPORT` section of the input file
states the same. Where either is given every species needs a line. A
reaction may be reversible or not, state its reverse rate (`REV`), take a third
body `M` with efficiencies or a species as one, fall off between two limits
(`LOW` or `HIGH`, by Lindemann, `TROE` or `SRI`), or depend on the pressure
(`PLOG`, `CHEB` with `TCHEB` and `PCHEB`), and be a duplicate (`DUP`). A
species without thermodynamics, one stated twice in one source, a condensed
one, an element without a weight, a keyword not read here, a reaction whose
elements do not balance and a duplicate not marked as one are refused, naming
the line.
"""
function readChemkin(mechanism::AbstractString; thermo = nothing, transport = nothing)
  lines = readChemkinLines(mechanism)
  elements, masses = String[], Float64[]
  species = String[]
  inline  = Dict{String,Tuple{Vector{Float64},Matrix{Float64},Dict{String,Float64}}}()
  reactions = Reaction[]
  molecular = Dict{String,Tuple{Vector{Float64},String}}()
  stated    = false
  k = 1
  while k <= length(lines)
    n, text = lines[k]
    word = uppercase(first(split(text)))
    if startswith(word, "ELEM")
      k = chemkinTokens(lines, k, mechanism) do tok, n
        chemkinElement!(elements, masses, tok, mechanism, n)
      end
    elseif startswith(word, "SPEC")
      k = chemkinTokens(lines, k, mechanism) do tok, n
        tok in species && error("Chemkin ", mechanism, ", line ", n, ": the species ", tok,
                                " is named twice")
        push!(species, tok)
      end
    elseif startswith(word, "THER")
      k = readChemkinThermo!(inline, lines, k, mechanism)
    elseif startswith(word, "REAC")
      reactions, k = readChemkinReactions(lines, k, species, mechanism)
    elseif startswith(word, "TRAN")
      k = readChemkinTransport!(molecular, lines, k + 1, species, mechanism)
      stated = true
    else
      error("Chemkin ", mechanism, ", line ", n, ": '", word, "' begins no section read here: ",
            text)
    end
  end
  isempty(elements) && error("Chemkin ", mechanism, ": no ELEMENTS section")
  isempty(species) && error("Chemkin ", mechanism, ": no SPECIES section")

  database = Dict{String,Tuple{Vector{Float64},Matrix{Float64},Dict{String,Float64}}}()
  if thermo !== nothing
    path = isabspath(thermo) ? thermo : joinpath(dirname(mechanism), thermo)
    dbLines = readChemkinLines(path)
    isempty(dbLines) && error("Chemkin ", path, ": the thermodynamic file is empty")
    j = startswith(uppercase(dbLines[1][2]), "THER") ? 1 : 0
    wanted = Set(species)
    j == 1 ? readChemkinThermo!(database, dbLines, 1, path; wanted = wanted) :
             readChemkinThermo!(database, vcat([(0, "THERMO")], dbLines), 1, path; wanted = wanted)
  end

  fits  = NASAPolynomials[]
  atoms = zeros(length(species), length(elements))
  for (s, name) in enumerate(species)
    entry = get(inline, name, get(database, name, nothing))
    entry === nothing &&
      error("Chemkin ", mechanism, ": the species ", name, " has no thermodynamic data",
            thermo === nothing ? "; name a thermodynamic file with 'thermo'" : "")
    ranges, coefficients, composition = entry
    for (el, count) in composition
      e = findfirst(==(el), elements)
      e === nothing && error("Chemkin ", mechanism, ": the species ", name, " holds ", el,
                             ", which the ELEMENTS section does not name")
      atoms[s, e] += count
    end
    push!(fits, NASAPolynomials(ranges, coefficients, false, ONE_ATMOSPHERE))
  end
  masses ./= 1000
  molar = [molarMassOf(view(atoms, s, :), masses) for s in eachindex(species)]
  checkReactions(reactions, atoms, species, "Chemkin " * mechanism)

  if transport !== nothing
    path = isabspath(transport) ? transport : joinpath(dirname(mechanism), transport)
    tLines = readChemkinLines(path)
    j = !isempty(tLines) && startswith(uppercase(tLines[1][2]), "TRAN") ? 2 : 1
    readChemkinTransport!(molecular, tLines, j, species, path)
    stated = true
  end
  parameters = Union{Nothing,SpeciesTransport}[nothing for _ in species]
  if stated
    for (s, name) in enumerate(species)
      haskey(molecular, name) ||
        error("Chemkin ", mechanism, ": the species ", name, " has no transport data")
      p, where = molecular[name]
      parameters[s] = customaryTransport(Int(p[1]), p[2], p[3], p[4], p[5], p[6],
                                         nonElectronAtoms(atoms, elements, s), where)
    end
  end
  return Mechanism(splitext(basename(mechanism))[1], elements, masses, species, atoms, molar, fits,
                   reactions, parameters)
end

# A transport section or file from line k: each line a species' name and six
# numbers, the geometry first, until an END or the end of the lines, into
# 'into' by name, a species the mechanism does not hold skipped and a second
# line for a species ignored, as 'ck2yaml' reads it. Returns the line after it.
function readChemkinTransport!(into, lines, k, species, path)
  while k <= length(lines)
    n, text = lines[k]
    k += 1
    toks = split(text)
    uppercase(toks[1]) == "END" && return k
    toks[1] in species || continue
    haskey(into, toks[1]) && continue
    length(toks) == 7 ||
      error("Chemkin ", path, ", line ", n, ": a species' transport data is six numbers, not ",
            length(toks) - 1, ": ", text)
    values = map(t -> tryparse(Float64, replace(t, r"[dD]" => "E")), toks[2:7])
    any(isnothing, values) &&
      error("Chemkin ", path, ", line ", n, ": a species' transport data is six numbers: ", text)
    isinteger(values[1]) ||
      error("Chemkin ", path, ", line ", n, ": the geometry '", toks[2], "' is no whole number")
    into[String(toks[1])] = (Float64.(values), string("Chemkin ", path, ", line ", n))
  end
  return k
end

# The file's lines without comments, each with its number, blank ones left out.
function readChemkinLines(path)
  out = Tuple{Int,String}[]
  for (n, l) in enumerate(eachline(path))
    i = findfirst('!', l)
    body = rstrip(i === nothing ? l : l[1:prevind(l, i)])
    isempty(strip(body)) || push!(out, (n, String(body)))
  end
  return out
end

# An element's symbol as Cantera writes it, its first letter capital.
chemkinElementName(tok) = uppercase(tok[1:1]) * lowercase(tok[2:end])

function chemkinElement!(elements, masses, tok, path, n)
  m = match(r"^([A-Za-z]+)(/\s*([0-9.eEdD+-]+)\s*/)?$", tok)
  m === nothing && error("Chemkin ", path, ", line ", n, ": '", tok, "' is no element")
  name = chemkinElementName(m.captures[1])
  name in elements && error("Chemkin ", path, ", line ", n, ": the element ", name,
                            " is named twice")
  push!(elements, name)
  push!(masses, m.captures[3] === nothing ? 1000 * standardAtomicMass(name) :
                parse(Float64, replace(m.captures[3], r"[dD]" => "E")))
end

# The tokens of a section that names things, from its keyword to its END or
# the next section's keyword, handed to f with their line; a mass stated as
# 'D /2.014/' is joined to its symbol. Returns the line after the section.
function chemkinTokens(f, lines, k, path)
  first_ = true
  while k <= length(lines)
    n, text = lines[k]
    text = replace(text, r"\s*/\s*([^/]*?)\s*/" => s"/\1/")
    toks = split(text)
    if first_
      toks = toks[2:end]
      first_ = false
    elseif !isempty(toks) && startsWithSection(toks[1])
      return k
    end
    k += 1
    for tok in toks
      uppercase(tok) == "END" && return k
      f(String(tok), n)
    end
  end
  return k
end

startsWithSection(tok) = any(s -> startswith(uppercase(tok), s), ("ELEM", "SPEC", "THER", "REAC", "TRAN"))

# A THERMO section from its keyword at line k: the default temperatures if
# stated, then the species' entries, into 'into', those of 'wanted' alone
# where it is given, as a thermodynamic database holds species, condensed ones
# among them, that a mechanism does not use. Returns the line after it.
function readChemkinThermo!(into, lines, k, path; wanted = nothing)
  k += 1
  defaults = (300.0, 1000.0, 5000.0)
  if k <= length(lines)
    toks = split(lines[k][2])
    if length(toks) == 3 && all(t -> tryparse(Float64, t) !== nothing, toks)
      defaults = Tuple(parse.(Float64, toks))
      k += 1
    end
  end
  while k <= length(lines)
    n, text = lines[k]
    uppercase(strip(text)) == "END" && return k + 1
    startsWithSection(first(split(text))) && return k
    k + 3 <= length(lines) ||
      error("Chemkin ", path, ", line ", n, ": an entry of the THERMO section is cut short: ", text)
    entry = [rpad(lines[k + i][2], 80) for i = 0:3]
    if wanted !== nothing
      head = split(entry[1][1:24])
      if !isempty(head) && !(head[1] in wanted)
        k += 4
        continue
      end
    end
    for i = 1:4
      entry[i][80] == Char('0' + i) ||
        error("Chemkin ", path, ", line ", lines[k + i - 1][1], ": a THERMO entry's line ", i,
              " has no '", i, "' in column 80, which Chemkin's fixed columns need: ",
              lines[k + i - 1][2])
    end
    name, ranges, coefficients, composition = chemkinThermoEntry(entry, defaults, path, n)
    haskey(into, name) &&
      error("Chemkin ", path, ", line ", n, ": the species ", name,
            " has thermodynamic data twice in one source")
    into[name] = (ranges, coefficients, composition)
    k += 4
  end
  return k
end

# One species' four lines: its name, elements, phase and temperatures, and the
# polynomials of the high and the low range, seven coefficients each, in the
# columns Cantera's ck2yaml reads: the name the first word of columns 1-24, the
# elements four of five columns from 25, the middle temperature columns 66-75.
# A middle temperature at an end, or one set of coefficients given twice, is
# one range.
function chemkinThermoEntry(entry, defaults, path, n)
  head = entry[1]
  toks = split(head[1:24])
  isempty(toks) && error("Chemkin ", path, ", line ", n, ": a THERMO entry has no species name")
  name = String(toks[1])
  endswith(rstrip(head), "&") &&
    error("Chemkin ", path, ", line ", n, ": the species ", name,
          " continues its elements on another line, which is not read")
  composition = Dict{String,Float64}()
  for col in (25, 30, 35, 40)
    sym = strip(head[col:col + 1])
    cnt = strip(head[col + 2:col + 4])
    (isempty(sym) || isempty(cnt)) && continue
    c = trunc(parse(Float64, cnt))
    c == 0 && continue
    el = chemkinElementName(sym)
    composition[el] = get(composition, el, 0.0) + c
  end
  isempty(composition) &&
    error("Chemkin ", path, ", line ", n, ": the species ", name, " states no elements")
  phase = uppercase(head[45])
  phase == 'G' || error("Chemkin ", path, ", line ", n, ": the species ", name, " is ",
                        phase == 'S' ? "a solid" : phase == 'L' ? "a liquid" : "of no phase",
                        "; only a gas is read")
  field(s) = (t = strip(s); isempty(t) ? nothing : parse(Float64, replace(t, r"[dD]" => "E")))
  Tlow  = something(field(head[46:55]), defaults[1])
  Thigh = something(field(head[56:65]), defaults[3])
  Tmid  = something(field(head[66:75]), defaults[2])
  c = Float64[]
  for i = 2:4, j = 0:4
    i == 4 && j == 4 && break
    v = field(entry[i][15j + 1:15j + 15])
    v === nothing && error("Chemkin ", path, ", line ", n + i - 1, ": the species ", name,
                           " misses a coefficient in column ", 15j + 1)
    push!(c, v)
  end
  high = c[1:7]
  low  = c[8:14]
  if Tmid == Tlow || Tmid == Thigh || high == low
    one = all(iszero, low) ? high : low
    return name, [Tlow, Thigh], reshape(nineOfSeven(one), 9, 1), composition
  end
  Tlow < Tmid < Thigh ||
    error("Chemkin ", path, ", line ", n, ": the species ", name, "'s temperatures ", Tlow,
          ", ", Tmid, " and ", Thigh, " are not ascending")
  return name, [Tlow, Tmid, Thigh], hcat(nineOfSeven(low), nineOfSeven(high)), composition
end

# A number as Chemkin writes it, its exponent marked E or D.
chemkinNumber(s) = parse(Float64, replace(s, r"[dD]" => "E"))

# A line of the REACTIONS section that states a reaction: an equation and its
# three Arrhenius parameters.
function chemkinReactionLine(text)
  occursin('=', text) || return false
  toks = split(text)
  length(toks) >= 4 || return false
  return all(t -> tryparse(Float64, replace(t, r"[dD]" => "E")) !== nothing, toks[end - 2:end])
end

# The REACTIONS section from its keyword at line k: its units, then each
# reaction's line and the lines after it that qualify it. Returns the
# reactions, a stated reverse rate as an irreversible reaction of its own after
# the one it reverses, as Cantera's ck2yaml writes it, and the line after the
# section.
function readChemkinReactions(lines, k, species, path)
  n0, head = lines[k]
  energy, quantity = "cal/mol", "mol"
  for tok in split(head)[2:end]
    t = uppercase(tok)
    if startswith(t, "KCAL")
      energy = "kcal/mol"
    elseif startswith(t, "CAL")
      energy = "cal/mol"
    elseif startswith(t, "KJOU")
      energy = "kJ/mol"
    elseif startswith(t, "JOUL")
      energy = "J/mol"
    elseif startswith(t, "KELV")
      energy = "K"
    elseif startswith(t, "EVOL")
      energy = "eV"
    elseif startswith(t, "MOLEC")
      quantity = "molec"
    elseif startswith(t, "MOLE")
      quantity = "mol"
    else
      error("Chemkin ", path, ", line ", n0, ": the REACTIONS section's unit ", tok, " is not read")
    end
  end
  units = reactionUnits(length = "cm", quantity = quantity, activation = energy,
                        where = "Chemkin " * path)
  blocks = Tuple{Int,String,Vector{Tuple{Int,String}}}[]
  k += 1
  while k <= length(lines)
    n, text = lines[k]
    k += 1
    uppercase(strip(text)) == "END" && break
    if chemkinReactionLine(text)
      push!(blocks, (n, text, Tuple{Int,String}[]))
    else
      isempty(blocks) && error("Chemkin ", path, ", line ", n, ": '", text, "' qualifies no reaction")
      push!(blocks[end][3], (n, text))
    end
  end
  reactions = Reaction[]
  for (n, text, aux) in blocks
    append!(reactions, chemkinReaction(n, text, aux, species, units, path))
  end
  return reactions, k
end

const CHEMKIN_REFUSED = ("FORD", "RORD", "UNITS", "LT", "RLT", "TDEP", "EXCI", "JAN", "FIT1", "MOME",
                         "XSMI", "USRPROG", "COLLEFF", "EFFS")

# One reaction from its line and the lines that qualify it.
function chemkinReaction(n, text, aux, species, units, path)
  where = "Chemkin " * path * ", line " * string(n)
  toks = split(text)
  A, b, Ea = chemkinNumber.(toks[end - 2:end])
  eq = join(toks[1:end - 3])
  items = Tuple{String,String,Int}[]
  duplicate = false
  for (m, t) in aux
    for mm in eachmatch(r"([^\s/]+)\s*/([^/]*)/", t)
      push!(items, (String(mm.captures[1]), String(mm.captures[2]), m))
    end
    for w in split(replace(t, r"[^\s/]+\s*/[^/]*/" => " "))
      uppercase(w) in ("DUP", "DUPLICATE") ||
        error("Chemkin ", path, ", line ", m, ": the keyword ", w, " is not read")
      duplicate = true
    end
  end
  low = high = troe = sri = rev = tcheb = pcheb = nothing
  plog, cheb, named = Vector{Float64}[], Float64[], Pair{String,Float64}[]
  for (key, vals, m) in items
    K = uppercase(key)
    if key in species
      push!(named, key => chemkinNumber(strip(vals)))
      continue
    end
    K in CHEMKIN_REFUSED && error("Chemkin ", path, ", line ", m, ": the keyword ", key, " is not read")
    v = chemkinNumber.(split(vals))
    if K == "LOW"
      low = v
    elseif K == "HIGH"
      high = v
    elseif K == "TROE"
      troe = v
    elseif K == "SRI"
      sri = v
    elseif K == "REV"
      rev = v
    elseif K == "PLOG"
      push!(plog, v)
    elseif K == "CHEB"
      append!(cheb, v)
    elseif K == "TCHEB"
      tcheb = v
    elseif K == "PCHEB"
      pcheb = v
    else
      error("Chemkin ", path, ", line ", m, ": '", key, "' is no keyword read here and no species")
    end
  end
  low !== nothing && high !== nothing && error(where, ": the reaction ", eq, " states both LOW and HIGH")
  parsed = parseEquation(eq, species, where)
  arrhenius = low === nothing && high === nothing && isempty(plog) && isempty(cheb)
  collider, reac, prod = colliderOf(parsed, arrhenius, eq, where)
  (low !== nothing || high !== nothing) == (parsed.falloff != 0) ||
    error(where, ": the reaction ", eq, low === nothing && high === nothing ?
          " marks a falloff collider and states no LOW or HIGH limit" :
          " states a limit and marks no falloff collider")
  order = reactionOrder(reac)
  form = troe !== nothing ? Troe(troe[1], troe[2], troe[3], length(troe) == 4 ? troe[4] : Inf) :
         sri !== nothing ? SRI(sri[1], sri[2], sri[3], length(sri) == 5 ? sri[4] : 1.0,
                               length(sri) == 5 ? sri[5] : 0.0) : Lindemann()
  atm = unitFactor("atm", where)
  rate = if !isempty(plog)
    sorted = sort(plog; by = first)
    PlogRate([p[1] * atm for p in sorted], [siArrhenius(p[2], p[3], p[4], units, order) for p in sorted])
  elseif !isempty(cheb)
    nT, nP = Int(cheb[1]), Int(cheb[2])
    length(cheb) == 2 + nT * nP ||
      error(where, ": the reaction ", eq, "'s CHEB states ", length(cheb) - 2, " coefficients for ", nT,
            " by ", nP)
    T = something(tcheb, [300.0, 2500.0])
    P = something(pcheb, [0.001, 100.0])
    siChebyshev(T[1], T[2], P[1] * atm, P[2] * atm, [cheb[2 + (i - 1) * nP + j] for i = 1:nT, j = 1:nP],
                units, order)
  elseif low !== nothing
    FalloffRate(siArrhenius(A, b, Ea, units, order), siArrhenius(low[1], low[2], low[3], units, order + 1),
                form, false)
  elseif high !== nothing
    # Chemically activated: the low-pressure limit is the reaction's own order,
    # the high-pressure one an order less.
    FalloffRate(siArrhenius(high[1], high[2], high[3], units, order - 1), siArrhenius(A, b, Ea, units, order),
                form, true)
  else
    troe === nothing && sri === nothing ||
      error(where, ": the reaction ", eq, " states a falloff form and no limit")
    ArrheniusRate(siArrhenius(A, b, Ea, units, order + (collider == 0 ? 0 : 1)))
  end
  isempty(named) || collider == -1 ||
    error(where, ": the reaction ", eq, " states efficiencies and has no third body M")
  effs = efficienciesOf(named, species, eq, where)
  default = collider == -1 ? 1.0 : 0.0
  forward = Reaction(eq, reac, prod, parsed.reversible && rev === nothing, duplicate, rate, collider, effs,
                     default)
  rev === nothing && return [forward]
  parsed.reversible && rate isa ArrheniusRate ||
    error(where, ": the reaction ", eq, " states a reverse rate and is not a reversible Arrhenius reaction")
  lhs, rhs = split(replace(eq, "<=>" => "="), '=')
  reverse = Reaction(rhs * "=>" * lhs, prod, reac, false, duplicate,
                     ArrheniusRate(siArrhenius(rev[1], rev[2], rev[3], units,
                                               reactionOrder(prod) + (collider == 0 ? 0 : 1))),
                     collider, effs, default)
  return [forward, reverse]
end
