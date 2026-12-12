# A mechanism's kinetics as tables: its reactions ordered by kind, each kind's
# parameters arrays of their own, every reaction's species in four reactant
# and four product slots, so the rate loops run one kind after another, never
# branch on a reaction's kind, and read plain arrays a device holds. The rates
# are Cantera's: the forward constants of every kind, the equilibrium constants
# from the species' Gibbs energies at their reference pressure, the reverse
# constants, the rates of progress and the species' production rates, in mol,
# m and s.

# The kinds a reaction's rate takes, in the order the table holds them.
struct ElementaryKind end
struct ThreeBodyKind end
struct FalloffKind{F<:FalloffForm,Activated} end
struct PlogKind end
struct ChebyshevKind end

const REACTION_KINDS = (ElementaryKind(), ThreeBodyKind(),
                        FalloffKind{Lindemann,false}(), FalloffKind{Troe,false}(), FalloffKind{SRI,false}(),
                        FalloffKind{Lindemann,true}(), FalloffKind{Troe,true}(), FalloffKind{SRI,true}(),
                        PlogKind(), ChebyshevKind())

reactionKind(r::Reaction) = reactionKind(r.rate, r.collider)
reactionKind(::ArrheniusRate, collider) = collider == 0 ? ElementaryKind() : ThreeBodyKind()
reactionKind(rate::FalloffRate{F}, collider) where {F} = FalloffKind{F,rate.activated}()
reactionKind(::PlogRate, collider) = PlogKind()
reactionKind(::ChebyshevRate, collider) = ChebyshevKind()

# The largest equilibrium factor taken, Cantera's: past it a reaction runs one
# way only.
const KINETICS_BIG = 1e300

"""
    KineticsTable

A mechanism's reactions as tables, ordered by kind: each reaction's species in
four reactant and four product slots, a coefficient of two a species written
twice; its main Arrhenius expression (an elementary or three-body reaction's,
a falloff reaction's high-pressure limit) and a falloff reaction's other limit
and the parameters of its form, each A held as its logarithm and sign, so a
factor beyond 'Float32''s range (GRI-Mech's 1.58e45) meets T^b and the
exponential inside one exponential; its third body and the efficiencies of M; a
PLOG's points and a Chebyshev rate's coefficients, each a list by reaction;
the range of each kind; and each row's reaction in the mechanism's order.
Built from a `Mechanism`, its containers type parameters as a mesh's are.
"""
struct KineticsTable{VI<:AbstractVector,MI<:AbstractMatrix,VF<:AbstractVector,MF<:AbstractMatrix,
                     L<:CSRList,F<:Real}
  slots        :: MI          # (8, reactions), 0 empty
  reversible   :: VI          # 1 reversible, 0 not
  deltaNu      :: VF          # the products' molecules less the reactants'
  logA         :: VF          # log |A|
  signA        :: VF          # the sign of A: 1, -1 or 0
  b            :: VF
  Ta           :: VF          # Ea / R, K
  lowLogA      :: VF
  lowSignA     :: VF
  lowB         :: VF
  lowTa        :: VF
  form         :: MF          # (5, reactions): Troe's A, T3, T1, T2 or SRI's a to e
  collider     :: VI          # 0 none, -1 M, or the species
  default      :: VF          # M's default efficiency
  efficiency   :: L           # M's stated species by reaction
  effValue     :: VF          # their efficiencies, beside them
  plog         :: L           # a PLOG's points by reaction
  plogLogP     :: VF
  plogLogA     :: VF
  plogSignA    :: VF
  plogB        :: VF
  plogTa       :: VF
  cheb         :: L           # a Chebyshev rate's coefficients by reaction, temperature major
  chebSize     :: MI          # (2, reactions): its temperatures and pressures
  chebRange    :: MF          # (4, reactions): 1/Tmin, 1/Tmax, log10 Pmin, log10 Pmax
  chebCoef     :: VF
  ranges       :: NTuple{10,UnitRange{Int}}
  order        :: VI          # each row's reaction in the mechanism
  logPressure  :: F           # log of the species' reference pressure, Pa
end

launchConverted!(KineticsTable)

function KineticsTable(mech::Mechanism)
  refs = unique(p.referencePressure for p in mech.thermo)
  length(refs) <= 1 || error("Kinetics: the species of ", mech.name, " state their thermodynamics at ",
                             length(refs), " reference pressures; the equilibrium constants need one")
  ref = isempty(refs) ? ONE_ATMOSPHERE : refs[1]
  kindIndex = Dict(k => i for (i, k) in enumerate(REACTION_KINDS))
  rows = sort(collect(eachindex(mech.reactions)); by = r -> kindIndex[reactionKind(mech.reactions[r])])
  nr = length(rows)
  slots = zeros(Int32, 8, nr)
  rev   = zeros(Int32, nr)
  dnu   = zeros(nr)
  A, b, Ta, lA, lB, lT = (zeros(nr) for _ = 1:6)
  form  = zeros(5, nr)
  coll  = zeros(Int32, nr)
  dflt  = zeros(nr)
  effs, effv = Vector{Int}[], Float64[]
  plog, pLogP, pA, pB, pTa = Vector{Int}[], Float64[], Float64[], Float64[], Float64[]
  cheb, csz, crg, ccoef = Vector{Int}[], zeros(Int32, 2, nr), zeros(4, nr), Float64[]
  R = MOLAR_GAS_CONSTANT
  for (i, m) in enumerate(rows)
    r = mech.reactions[m]
    fillSlots!(view(slots, 1:4, i), r.reactants, r, mech)
    fillSlots!(view(slots, 5:8, i), r.products, r, mech)
    rev[i]  = r.reversible
    dnu[i]  = sum(last, r.products; init = 0.0) - sum(last, r.reactants; init = 0.0)
    coll[i] = r.collider
    dflt[i] = r.defaultEfficiency
    push!(effs, [k for (k, _) in r.efficiencies])
    append!(effv, [e for (_, e) in r.efficiencies])
    rate = r.rate
    points, coefs = Int[], Int[]
    if rate isa ArrheniusRate
      A[i], b[i], Ta[i] = rate.k.A, rate.k.b, rate.k.Ea / R
    elseif rate isa FalloffRate
      A[i], b[i], Ta[i] = rate.high.A, rate.high.b, rate.high.Ea / R
      lA[i], lB[i], lT[i] = rate.low.A, rate.low.b, rate.low.Ea / R
      f = rate.form
      f isa Troe && (form[:, i] = [f.A, f.T3, f.T1, f.T2 == 0 ? Inf : f.T2, 0.0])
      f isa SRI && (form[:, i] = [f.a, f.b, f.c, f.d, f.e])
    elseif rate isa PlogRate
      for (p, k) in zip(rate.pressures, rate.rates)
        push!(pLogP, log(p)); push!(pA, k.A); push!(pB, k.b); push!(pTa, k.Ea / R)
        push!(points, length(pLogP))
      end
    elseif rate isa ChebyshevRate
      c = rate.coefficients
      csz[:, i] = [size(c, 1), size(c, 2)]
      crg[:, i] = [1 / rate.Tmin, 1 / rate.Tmax, log10(rate.Pmin), log10(rate.Pmax)]
      for t = 1:size(c, 1), p = 1:size(c, 2)
        push!(ccoef, c[t, p])
        push!(coefs, length(ccoef))
      end
    end
    push!(plog, points)
    push!(cheb, coefs)
  end
  kinds = [kindIndex[reactionKind(mech.reactions[m])] for m in rows]
  ranges = ntuple(k -> (f = findfirst(==(k), kinds); f === nothing ? (1:0) : (f:findlast(==(k), kinds))), 10)
  logOf(a) = a == 0 ? 0.0 : log(abs(a))
  return KineticsTable(slots, rev, dnu, logOf.(A), Float64.(sign.(A)), b, Ta, logOf.(lA), Float64.(sign.(lA)),
                       lB, lT, form, coll, dflt, CSRList(effs), effv, CSRList(plog), pLogP, logOf.(pA),
                       Float64.(sign.(pA)), pB, pTa, CSRList(cheb), csz, crg, ccoef, ranges, Int32.(rows), log(ref))
end

# A side's species into four slots, a coefficient of n written n times.
function fillSlots!(slots, side, r, mech)
  i = 0
  for (k, c) in side
    isinteger(c) && c > 0 || error("Kinetics: the reaction ", r.equation, " of ", mech.name,
                                   " has a coefficient ", c, "; only whole ones are taken")
    for _ = 1:Int(c)
      i += 1
      i <= 4 || error("Kinetics: the reaction ", r.equation, " of ", mech.name,
                      " has more than four molecules on a side")
      slots[i] = k
    end
  end
  return slots
end

function withFloatType(::Type{T}, kin::KineticsTable) where {T}
  f(v) = convert(Array{T,ndims(v)}, v)
  return KineticsTable(kin.slots, kin.reversible, f(kin.deltaNu), f(kin.logA), f(kin.signA), f(kin.b), f(kin.Ta),
                       f(kin.lowLogA), f(kin.lowSignA), f(kin.lowB), f(kin.lowTa), f(kin.form), kin.collider,
                       f(kin.default), kin.efficiency, f(kin.effValue), kin.plog, f(kin.plogLogP), f(kin.plogLogA),
                       f(kin.plogSignA), f(kin.plogB), f(kin.plogTa), kin.cheb, kin.chebSize, f(kin.chebRange),
                       f(kin.chebCoef), kin.ranges, kin.order, convert(T, kin.logPressure))
end

function withStorage(like, kin::KineticsTable)
  s(v) = storeLike(like, v)
  l(c) = CSRList(s(c.offset), s(c.value))
  return KineticsTable(s(kin.slots), s(kin.reversible), s(kin.deltaNu), s(kin.logA), s(kin.signA), s(kin.b),
                       s(kin.Ta), s(kin.lowLogA), s(kin.lowSignA), s(kin.lowB), s(kin.lowTa), s(kin.form),
                       s(kin.collider), s(kin.default), l(kin.efficiency), s(kin.effValue), l(kin.plog),
                       s(kin.plogLogP), s(kin.plogLogA), s(kin.plogSignA), s(kin.plogB), s(kin.plogTa),
                       l(kin.cheb), s(kin.chebSize), s(kin.chebRange), s(kin.chebCoef), kin.ranges, s(kin.order),
                       kin.logPressure)
end

# Each species' standard Gibbs energy over RT at T, 'h/(RT) - s/R', into g.
@inline function speciesGibbs!(g, gas::IdealGasMixture{N}, T) where {N}
  tab = gas.table
  j = tableInterval(tab, T)
  for k = 1 : N
    a = TableColumn(tab.coefficients, k, j)
    g[k] = reducedEnthalpy(a, T, tab.nine) - reducedEntropy(a, T, tab.nine)
  end
  return g
end

# What every reaction reads of a state: its temperature, logarithms and
# reciprocal, its pressure and its logarithm, the total concentration and the
# log of the reference concentration P0/(RT).
@inline function kineticState(kin::KineticsTable, T, C)
  F = typeof(T)
  ctot = zero(F)
  for k in eachindex(C)
    ctot += C[k]
  end
  R = convert(F, MOLAR_GAS_CONSTANT)
  P = ctot * R * T
  logT = log(T)
  return (T = T, logT = logT, invT = one(F) / T, P = P, logP = log(P), ctot = ctot,
          logStandard = kin.logPressure - log(R * T))
end

@inline arrheniusConstant(sign, logA, b, Ta, s) = sign * exp(logA + b * s.logT - Ta * s.invT)

# The third body's concentration: M's, its stated efficiencies over the
# default; or the one collider's.
@inline function thirdBody(kin::KineticsTable, r, s, C)
  c = kin.collider[r]
  c > 0 && return C[c]
  d = kin.default[r]
  M = d * s.ctot
  for i = kin.efficiency.offset[r] : kin.efficiency.offset[r + 1] - 1
    k = kin.efficiency.value[i]
    M += (kin.effValue[i] - d) * C[k]
  end
  return M
end

# A reaction's forward constant, as Cantera gives it (a three-body reaction's
# without its [M]), and the factor its rates of progress take: [M] for a
# three-body reaction, one otherwise.
@inline forwardConstant(::ElementaryKind, kin, r, s, C) =
  (arrheniusConstant(kin.signA[r], kin.logA[r], kin.b[r], kin.Ta[r], s), one(s.T))

@inline forwardConstant(::ThreeBodyKind, kin, r, s, C) =
  (arrheniusConstant(kin.signA[r], kin.logA[r], kin.b[r], kin.Ta[r], s), thirdBody(kin, r, s, C))

@inline forwardConstant(kind::FalloffKind, kin, r, s, C) =
  (falloffConstant(kind, kin, r, s, thirdBody(kin, r, s, C)), one(s.T))

# A falloff reaction's constant at the third body's concentration M, which the
# Jacobian differentiates in M.
@inline function falloffConstant(::FalloffKind{F,Activated}, kin, r, s, M) where {F,Activated}
  high = arrheniusConstant(kin.signA[r], kin.logA[r], kin.b[r], kin.Ta[r], s)
  low  = arrheniusConstant(kin.lowSignA[r], kin.lowLogA[r], kin.lowB[r], kin.lowTa[r], s)
  Pr   = low * M / (high + tinyOf(typeof(high)))
  f    = falloffBroadening(F, kin, r, Pr, s)
  return Activated ? low * f / (1 + Pr) : high * Pr / (1 + Pr) * f
end

@inline falloffBroadening(::Type{Lindemann}, kin, r, Pr, s) = one(Pr)

# Cantera's small number, 1e-300, where the type holds it, and its least
# normal number where not: what a falloff's high-pressure limit and a
# logarithm's argument are kept off zero by.
@inline tinyOf(::Type{F}) where {F} = convert(F, 1e-300) > 0 ? convert(F, 1e-300) : floatmin(F)

# Troe's F: Cantera's arithmetic, its logarithms of a value at least 1e-300.
@inline function falloffBroadening(::Type{Troe}, kin, r, Pr, s)
  F = typeof(Pr)
  tiny = tinyOf(F)
  a, T3, T1, T2 = kin.form[1, r], kin.form[2, r], kin.form[3, r], kin.form[4, r]
  Fcent = (1 - a) * exp(-s.T / T3) + a * exp(-s.T / T1) + exp(-T2 * s.invT)
  lFc = log10(max(Fcent, tiny))
  lpr = log10(max(Pr, tiny))
  c = convert(F, -0.4) - convert(F, 0.67) * lFc
  n = convert(F, 0.75) - convert(F, 1.27) * lFc
  f1 = (lpr + c) / (n - convert(F, 0.14) * (lpr + c))
  return exp10(lFc / (1 + f1 * f1))
end

# SRI's F.
@inline function falloffBroadening(::Type{SRI}, kin, r, Pr, s)
  F = typeof(Pr)
  tiny = tinyOf(F)
  a, b, c, d, e = kin.form[1, r], kin.form[2, r], kin.form[3, r], kin.form[4, r], kin.form[5, r]
  lpr = log10(max(Pr, tiny))
  x = 1 / (1 + lpr * lpr)
  return d * exp(x * log(a * exp(-b * s.invT) + exp(-s.T / c)) + e * s.logT)
end

# PLOG: log k interpolated in log p between the stated pressures, the sum of
# a pressure's expressions, the ends held beyond them.
@inline function forwardConstant(::PlogKind, kin, r, s, C)
  lo, hi = kin.plog.offset[r], kin.plog.offset[r + 1] - 1
  first_ = kin.plog.value[lo]
  last_  = kin.plog.value[hi]
  logP = s.logP
  # the stated pressure at or below logP, and the one above, by their groups
  i1 = first_
  if logP <= kin.plogLogP[first_]
    k = plogSum(kin, first_, last_, kin.plogLogP[first_], s)
    return (k, one(s.T))
  elseif logP >= kin.plogLogP[last_]
    k = plogSum(kin, first_, last_, kin.plogLogP[last_], s)
    return (k, one(s.T))
  end
  for i = first_ : last_
    kin.plogLogP[i] <= logP && (i1 = i)
  end
  p1 = kin.plogLogP[i1]
  i2 = i1
  while kin.plogLogP[i2] == p1
    i2 += 1
  end
  p2 = kin.plogLogP[i2]
  l1 = log(plogSum(kin, first_, last_, p1, s))
  l2 = log(plogSum(kin, first_, last_, p2, s))
  return (exp(l1 + (l2 - l1) * (logP - p1) / (p2 - p1)), one(s.T))
end

@inline function plogSum(kin, first_, last_, logP, s)
  k = zero(s.T)
  for i = first_ : last_
    kin.plogLogP[i] == logP &&
      (k += arrheniusConstant(kin.plogSignA[i], kin.plogLogA[i], kin.plogB[i], kin.plogTa[i], s))
  end
  return k
end

# Chebyshev: log10 k as the double sum of Chebyshev polynomials of the reduced
# inverse temperature and log pressure.
@inline function forwardConstant(::ChebyshevKind, kin, r, s, C)
  F = typeof(s.T)
  nT, nP = kin.chebSize[1, r], kin.chebSize[2, r]
  iTmin, iTmax, lPmin, lPmax = kin.chebRange[1, r], kin.chebRange[2, r], kin.chebRange[3, r], kin.chebRange[4, r]
  Tr = (2 * s.invT - iTmin - iTmax) / (iTmax - iTmin)
  Pr = (2 * s.logP / log(convert(F, 10)) - lPmin - lPmax) / (lPmax - lPmin)
  base = kin.cheb.offset[r]
  logk = zero(F)
  Ta, Tb = one(F), Tr                     # T_0 and T_1 of Tr
  for t = 1 : nT
    Tt = t == 1 ? one(F) : t == 2 ? Tr : 2 * Tr * Tb - Ta
    if t > 2
      Ta, Tb = Tb, Tt
    end
    Pa, Pb = one(F), Pr
    row = zero(F)
    for p = 1 : nP
      Pp = p == 1 ? one(F) : p == 2 ? Pr : 2 * Pr * Pb - Pa
      if p > 2
        Pa, Pb = Pb, Pp
      end
      row += kin.chebCoef[kin.cheb.value[base + (t - 1) * nP + p - 1]] * Pp
    end
    logk += row * Tt
  end
  return (exp10(logk), one(s.T))
end

# The equilibrium constant's logarithm, '-sum nu g + dnu log(P0/(RT))', and
# the factor the reverse constant takes of the forward one, 1/Kc but at most
# Cantera's 1e300, nothing for an irreversible reaction.
@inline function reverseFactor(kin::KineticsTable, r, s, g)
  F = typeof(s.T)
  dg = zero(F)
  for j = 5 : 8
    k = kin.slots[j, r]
    k > 0 && (dg += g[k])
  end
  for j = 1 : 4
    k = kin.slots[j, r]
    k > 0 && (dg -= g[k])
  end
  logKc = -dg + kin.deltaNu[r] * s.logStandard
  kin.reversible[r] == 0 && return logKc, zero(F)
  big = convert(F, min(KINETICS_BIG, floatmax(F)))
  return logKc, min(exp(-logKc), big)
end

# A reaction's forward and reverse rates of progress, its [M] or the falloff
# within them.
@inline function ratesOfProgress(kind, kin::KineticsTable, r, s, C, g)
  kf, M = forwardConstant(kind, kin, r, s, C)
  _, rf = reverseFactor(kin, r, s, g)
  qf, qr = kf * M, kf * rf * M
  for j = 1 : 4
    k = kin.slots[j, r]
    k > 0 && (qf *= C[k])
    k = kin.slots[j + 4, r]
    k > 0 && (qr *= C[k])
  end
  return qf, qr
end

# The species' net production rates in mol/(m^3 s) into wdot, from the
# concentrations C in mol/m^3, at T, with g the species' Gibbs energies over RT
# there ('speciesGibbs!').
@inline function productionRates!(wdot, kin::KineticsTable, T, C, g)
  for k in eachindex(wdot)
    wdot[k] = zero(T)
  end
  addProductionRates!(wdot, kin, kineticState(kin, T, C), C, g)
  return wdot
end

# Every reaction's forward and reverse constants, equilibrium constant and
# net rate of progress, in the mechanism's order, as Cantera reports them.
function rateConstants(kin::KineticsTable, T, C, g)
  n = length(kin.order)
  kf, kr, Kc, q = zeros(typeof(T), n), zeros(typeof(T), n), zeros(typeof(T), n), zeros(typeof(T), n)
  s = kineticState(kin, T, C)
  for (kind, range) in zip(REACTION_KINDS, kin.ranges), r in range
    m = kin.order[r]
    k, _ = forwardConstant(kind, kin, r, s, C)
    logKc, rf = reverseFactor(kin, r, s, g)
    qf, qr = ratesOfProgress(kind, kin, r, s, C, g)
    kf[m], kr[m], Kc[m], q[m] = k, k * rf, exp(logKc), qf - qr
  end
  return (kf = kf, kr = kr, Kc = Kc, q = q)
end

# A cell's species' Gibbs energies over RT at T, on the stack: what a loop body
# holds of them.
@inline function speciesGibbs(gas::IdealGasMixture{N}, T) where {N}
  tab = gas.table
  j = tableInterval(tab, T)
  return SmallVec(k -> (a = TableColumn(tab.coefficients, k, j);
                        reducedEnthalpy(a, T, tab.nine) - reducedEntropy(a, T, tab.nine)), Val(N))
end

# A cell's row of a stage's source, which a reaction's net rate of progress
# reaches as each species' mass: 'W_k' times its molar rate added to the
# species' partial density's column.
struct MassRates{S,V}
  S     :: S
  c     :: Int
  first :: Int
  W     :: V
end

@inline addRate!(w::AbstractVector, k, q) = (w[k] += q; w)
@inline addRate!(m::MassRates, k, q) = (m.S[m.c, m.first + k - 1] += m.W[k] * q; m)

# Each species' net rate of production added into 'out', at a state 's'.
@inline function addProductionRates!(out, kin::KineticsTable, s, C, g)
  return progressKinds(out, REACTION_KINDS, kin.ranges, kin, s, C, g)
end

@inline progressKinds(out, ::Tuple{}, ::Tuple{}, kin, s, C, g) = out
@inline function progressKinds(out, kinds::Tuple, ranges::Tuple, kin, s, C, g)
  kind = first(kinds)
  for r in first(ranges)
    qf, qr = ratesOfProgress(kind, kin, r, s, C, g)
    q = qf - qr
    for j = 1 : 4
      k = kin.slots[j, r]
      k > 0 && addRate!(out, k, -q)
      k = kin.slots[j + 4, r]
      k > 0 && addRate!(out, k, q)
    end
  end
  return progressKinds(out, Base.tail(kinds), Base.tail(ranges), kin, s, C, g)
end

# Each species' rate of destruction in mol/(m^3 s) into d: the forward rates
# of the reactions it is a reactant of and the reverse rates of those it is a
# product of.
@inline function destructionRates!(d, kin::KineticsTable, T, C, g)
  for k in eachindex(d)
    d[k] = zero(T)
  end
  s = kineticState(kin, T, C)
  return destructionKinds(d, REACTION_KINDS, kin.ranges, kin, s, C, g)
end

@inline destructionKinds(d, ::Tuple{}, ::Tuple{}, kin, s, C, g) = d
@inline function destructionKinds(d, kinds::Tuple, ranges::Tuple, kin, s, C, g)
  kind = first(kinds)
  for r in first(ranges)
    qf, qr = ratesOfProgress(kind, kin, r, s, C, g)
    for j = 1 : 4
      k = kin.slots[j, r]
      k > 0 && (d[k] += qf)
      k = kin.slots[j + 4, r]
      k > 0 && (d[k] += qr)
    end
  end
  return destructionKinds(d, Base.tail(kinds), Base.tail(ranges), kin, s, C, g)
end

# Each species' rates of creation and destruction in mol/(m^3 s) into q and
# d: the forward rates of the reactions it is a product of and the reverse
# rates of those it is a reactant of create it, and the rest destroy it.
@inline function creationDestructionRates!(q, d, kin::KineticsTable, T, C, g)
  for k in eachindex(d)
    q[k] = zero(T)
    d[k] = zero(T)
  end
  s = kineticState(kin, T, C)
  return creationKinds(q, d, REACTION_KINDS, kin.ranges, kin, s, C, g)
end

@inline creationKinds(q, d, ::Tuple{}, ::Tuple{}, kin, s, C, g) = (q, d)
@inline function creationKinds(q, d, kinds::Tuple, ranges::Tuple, kin, s, C, g)
  kind = first(kinds)
  for r in first(ranges)
    qf, qr = ratesOfProgress(kind, kin, r, s, C, g)
    for j = 1 : 4
      k = kin.slots[j, r]
      k > 0 && (d[k] += qf; q[k] += qr)
      k = kin.slots[j + 4, r]
      k > 0 && (q[k] += qf; d[k] += qr)
    end
  end
  return creationKinds(q, d, Base.tail(kinds), Base.tail(ranges), kin, s, C, g)
end

"""
    Kinetics(mech)

The reactions of the mechanism `mech` as the source of the compressible flow
of an `IdealGasMixture` of its species: in each stage of an explicit scheme
every species' net production rate, as Cantera computes it, times its molar
mass, is added to its partial density's row, and the energy's row is left
alone, the chemical energy being in the state's energy. The step is limited by
the fastest destruction a cell holds, each present species' concentration over
the rate it is consumed at, at the step's fraction, joined with the convective
limit as the transport limit is: `1/dt = 1/dt_conv + 1/dt_chem`. That is the
explicit step's stability; a species made from nothing limits nothing, so a
reactor at rest takes `StepControl`'s `maxStep` for its accuracy. The gas must
be the mixture of the same mechanism, which `init` checks.
"""
struct Kinetics{K<:KineticsTable,V<:AbstractVector} <: SourceModel
  table        :: K
  molarMass    :: V          # each species', kg/mol
  signature    :: UInt32     # a CRC32 of the reactions' tables
  gasSignature :: UInt32     # the signature of the mixture of the mechanism's species
end

launchConverted!(Kinetics)

function Kinetics(mech::Mechanism)
  tab = KineticsTable(mech)
  crc = UInt32(0)
  for a in (tab.slots, tab.reversible, tab.deltaNu, tab.logA, tab.signA, tab.b, tab.Ta, tab.lowLogA,
            tab.lowSignA, tab.lowB, tab.lowTa, tab.form, tab.collider, tab.default, tab.efficiency.offset,
            tab.efficiency.value, tab.effValue, tab.plog.offset, tab.plog.value, tab.plogLogP, tab.plogLogA,
            tab.plogSignA, tab.plogB, tab.plogTa, tab.cheb.offset, tab.cheb.value, tab.chebSize, tab.chebRange,
            tab.chebCoef, tab.order)
    crc = crc32Of(crc, a)
  end
  return Kinetics(tab, copy(mech.molarMass), crc, IdealGasMixture(mech).signature)
end

withFloatType(::Type{T}, k::Kinetics) where {T} =
  Kinetics(withFloatType(T, k.table), convert(Vector{T}, k.molarMass), k.signature, k.gasSignature)

withStorage(like, k::Kinetics) =
  Kinetics(withStorage(like, k.table), storeLike(like, k.molarMass), k.signature, k.gasSignature)

# A restart names the kinetics by its reactions' count and their tables' CRC32.
stableName(k::Kinetics) =
  "Kinetics{" * string(length(k.molarMass)) * " species," * string(length(k.table.order)) *
  " reactions,crc " * string(k.signature, base = 16, pad = 8) * "}"

checkSource(k::Kinetics, physics) =
  error("Kinetics: the reactions are the source of compressible flow of the mixture of their species, ",
        "NavierStokes or Euler with an IdealGasMixture")

function checkSource(k::Kinetics, physics::NavierStokes)
  gas = physics.thermo
  gas isa IdealGasMixture ||
    error("Kinetics: the reactions need the mixture of their species, an IdealGasMixture, not ",
          nameof(typeof(gas)))
  gas.signature == k.gasSignature ||
    error("Kinetics: the gas is the mixture of another mechanism's species than the reactions'")
  return nothing
end

# Each owned and halo cell's reactions, from the stage's temperature and its
# partial densities.
function addSource!(source::Kinetics, physics::NavierStokes, U, V, S, mask, exec, stage)
  L   = layout(physics)
  gas = physics.thermo
  kin = source.table
  W   = source.molarMass
  N   = Val(nComposition(physics))
  first_ = first(L.irhoY)
  forEachCell(exec, axes(U, 1)) do c
    mask[c] || return
    T = V[c, L.iT]
    C = cellConcentrations(U, c, L, W, N)
    g = speciesGibbs(gas, T)
    addProductionRates!(MassRates(S, c, first_, W), kin, kineticState(kin, T, C), C, g)
  end
  return
end

# A cell's concentrations in mol/m^3, from its partial densities.
@inline cellConcentrations(U, c, L, W, ::Val{N}) where {N} = SmallVec(k -> U[c, L.irhoY[k]] / W[k], Val(N))

# The chemical limit on the step, explicit integration's stability: over the
# owned cells, the least of each present species' concentration over its rate
# of destruction, the inverse of the rate it relaxes at, at the step's
# fraction, joined harmonically with the step's other limits. A species made
# from nothing limits nothing, which stability does not need: a reactor at
# rest, whose radicals are not yet there, takes the run's 'maxStep'.
sourceLimit(physics::NavierStokes, dt, problem, integ) = sourceLimit(physics.source, physics, dt, integ)
sourceLimit(::SourceModel, physics, dt, integ) = dt

function sourceLimit(source::Kinetics, physics::NavierStokes, dt, integ)
  grid, data, exec = integ.grid, integ.data, integ.exec
  U, V = data.U, data.V
  L    = layout(physics)
  gas  = physics.thermo
  kin  = source.table
  W    = source.molarMass
  n    = nComposition(physics)
  N    = Val(n)
  mask = ownedMask(grid, exec)
  m    = mark!(data.ws)
  D    = alloc!(data.ws, grid.nCells, n)
  big  = floatmax(eltype(U))
  tmin = reduceChunks(min, big, exec, grid.nCells) do lo, hi, _
    ts = big
    for c = lo : hi
      mask[c] || continue
      T = V[c, L.iT]
      C = cellConcentrations(U, c, L, W, N)
      d = destructionRates!(view(D, c, :), kin, T, C, speciesGibbs(gas, T))
      for k = 1 : length(d)
        d[k] > 0 && C[k] > 0 && (ts = min(ts, C[k] / d[k]))
      end
    end
    return ts
  end
  release!(data.ws, m)
  dtChem = integ.control.fraction * globalMin(grid, tmin)
  checkTimeStep(dtChem, "chemical condition")
  return 1 / (1 / dt + 1 / dtChem)
end
