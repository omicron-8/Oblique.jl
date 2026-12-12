# A mixture of thermally perfect gases: each species' heat capacity, enthalpy
# and entropy from its NASA polynomials, those polynomials taken onto one set
# of temperature intervals for every species, and the gas of the mixture.

# cp/R, h/(RT) and s/R of nine coefficients at T, in the float type of T. A
# fit of seven ('nine' false, its first two coefficients zero) is evaluated as
# seven, which takes no logarithm for the enthalpy.
@inline function reducedCp(a, T)
  return ((a[7] * T + a[6]) * T + a[5]) * T * T + a[4] * T + a[3] + (a[2] + a[1] / T) / T
end

# A temperature at or below zero, which only a step of Newton's method can
# reach, lies below every fit's range, where every species is held and its two
# leading coefficients are zero; the logarithm is not taken there.
@inline function reducedEnthalpy(a, T, nine::Bool)
  poly = (((a[7] * T / 5 + a[6] / 4) * T + a[5] / 3) * T + a[4] / 2) * T + a[3] + a[8] / T
  return nine && T > 0 ? poly + (a[2] * log(T) - a[1] / T) / T : poly
end

@inline function reducedEntropy(a, T, nine::Bool)
  poly = (((a[7] * T / 4 + a[6] / 3) * T + a[5] / 2) * T + a[4]) * T + a[3] * log(T) + a[9]
  return nine ? poly - (a[1] / (2 * T) + a[2]) / T : poly
end

# A species' fit's coefficients on the interval of its own ranges that holds T,
# T at a breakpoint taking the interval below, as Cantera does.
function fitInterval(p::NASAPolynomials, T)
  n = size(p.coefficients, 2)
  for i = 1 : n - 1
    T <= p.ranges[i + 1] && return i
  end
  return n
end

# A species' cp in J/(mol K), h in J/mol and s in J/(mol K) at T within its fit's
# ranges, from its own polynomials.
function speciesThermo(p::NASAPolynomials, T)
  a = view(p.coefficients, :, fitInterval(p, T))
  R = MOLAR_GAS_CONSTANT
  return (cp = R * reducedCp(a, T), h = R * T * reducedEnthalpy(a, T, p.nine),
          s = R * reducedEntropy(a, T, p.nine))
end

"""
    ThermoTable

Every species' polynomials on one set of intervals [RMS](@cite): the species'
breakpoints pooled and sorted, and on each interval each species' nine
coefficients there, so a temperature finds one interval for every species.
Beyond a species' own ranges its heat capacity is held at the end's value and
its enthalpy and entropy continue from there, itself a polynomial, so the
first interval reaches below the lowest breakpoint and the last above the
highest. Its containers are parameters, so a device copy is the same type.
"""
struct ThermoTable{V<:AbstractVector,A<:AbstractArray}
  breakpoints  :: V            # ascending, finite
  coefficients :: A            # (nine, species, interval), intervals one more than breakpoints
  nine         :: Bool         # whether any species was fitted with nine
end

const ThermoTableH = ThermoTable{Vector{Float64},Array{Float64,3}}
launchConverted!(ThermoTable)

# The constant-cp continuation of a fit beyond its end Te, from the interval
# whose coefficients are a.
function heldCoefficients(a, Te, nine)
  R  = MOLAR_GAS_CONSTANT
  cp = R * reducedCp(a, Te)
  h  = R * Te * reducedEnthalpy(a, Te, nine)
  s  = R * reducedEntropy(a, Te, nine)
  return constantCpCoefficients(Te, h, s, cp)
end

function ThermoTable(thermo::AbstractVector{NASAPolynomials})
  points = sort!(unique!(filter(isfinite, reduce(vcat, (p.ranges for p in thermo)))))
  ns, ni = length(thermo), length(points) + 1
  nine   = any(p -> p.nine, thermo)
  coef   = zeros(9, ns, ni)
  for (k, p) in enumerate(thermo)
    lo, hi = p.ranges[1], p.ranges[end]
    for j = 1 : ni
      # The interval j runs from points[j - 1] to points[j]; its middle decides.
      left  = j == 1  ? -Inf : points[j - 1]
      right = j == ni ? Inf  : points[j]
      if right <= lo && isfinite(lo)
        coef[:, k, j] = heldCoefficients(view(p.coefficients, :, 1), lo, p.nine)
      elseif left >= hi && isfinite(hi)
        coef[:, k, j] = heldCoefficients(view(p.coefficients, :, size(p.coefficients, 2)), hi, p.nine)
      else
        i = fitInterval(p, isfinite(right) ? right : left)
        coef[:, k, j] = p.coefficients[:, i]
      end
    end
  end
  return ThermoTable(points, coef, nine)
end

# The interval of the table that holds T: the first whose upper breakpoint is
# at or above it.
@inline function tableInterval(tab::ThermoTable, T)
  bp = tab.breakpoints
  for j = 1 : length(bp)
    T <= bp[j] && return j
  end
  return length(bp) + 1
end

# Species k's cp in J/(mol K), h in J/mol and s in J/(mol K) at T from the table,
# within its ranges its own polynomials' and beyond them held.
function speciesThermo(tab::ThermoTable, k, T)
  a = view(tab.coefficients, :, k, tableInterval(tab, T))
  R = MOLAR_GAS_CONSTANT
  return (cp = R * reducedCp(a, T), h = R * T * reducedEnthalpy(a, T, tab.nine),
          s = R * reducedEntropy(a, T, tab.nine))
end

# One species' nine coefficients on one interval of the table, read in place.
struct TableColumn{A}
  coef :: A
  k    :: Int
  j    :: Int
end
@inline Base.getindex(c::TableColumn, i) = c.coef[i, c.k, c.j]

"""
    IdealGasMixture(mech)

An ideal mixture of the thermally perfect species of `mech`: each species'
heat capacity and enthalpy its NASA polynomials [McBride2002](@cite), the
mixture's their sums weighted by the mass fractions and its pressure the sum
of the partial ones. Its composition is every species' mass fraction, in the
mechanism's order (`speciesIndex`, `composition`). Its temperature is found
from the energy by Newton's method on one polynomial, the mixture's on the
interval of temperature it lies in, from a guess that depends on the state
alone. Beyond a species' fit its heat capacity is held at the end's value.
"""
struct IdealGasMixture{N,T,TB<:ThermoTable,V<:AbstractVector} <: ThermoModel
  table     :: TB          # the species' coefficients on one set of intervals
  inverseW  :: V           # each species' inverse molar mass, mol/kg
  signature :: UInt32      # a CRC32 of the species, their masses and the tables
end

launchConverted!(IdealGasMixture)

function IdealGasMixture(mech::Mechanism)
  tab = ThermoTable(mech.thermo)
  crc = crc32Of(UInt32(0), join(mech.species, " "))
  crc = crc32Of(crc, mech.molarMass)
  crc = crc32Of(crc, tab.breakpoints)
  crc = crc32Of(crc, tab.coefficients)
  return IdealGasMixture{length(mech.species),Float64,typeof(tab),Vector{Float64}}(
    tab, 1 ./ mech.molarMass, crc)
end

function withFloatType(::Type{T}, th::IdealGasMixture{N}) where {T,N}
  tab = ThermoTable(convert(Vector{T}, th.table.breakpoints),
                    convert(Array{T,3}, th.table.coefficients), th.table.nine)
  return IdealGasMixture{N,T,typeof(tab),Vector{T}}(tab, convert(Vector{T}, th.inverseW),
                                                     th.signature)
end

# The gas in the storage of 'like', the workspace's, so a device run reads a
# device copy of its tables.
function withStorage(like, th::IdealGasMixture{N,T}) where {N,T}
  tab = ThermoTable(storeLike(like, th.table.breakpoints), storeLike(like, th.table.coefficients),
                    th.table.nine)
  inv = storeLike(like, th.inverseW)
  return IdealGasMixture{N,T,typeof(tab),typeof(inv)}(tab, inv, th.signature)
end

# A restart names the gas by its species' count and its tables' CRC32, not by
# the containers or the file it came from.
stableName(th::IdealGasMixture{N}) where {N} =
  "IdealGasMixture{$N,crc $(string(th.signature, base = 16, pad = 8))}"

@inline gasComposition(::IdealGasMixture{N}) where {N} = N

# The species' weights in the mixture, Y_k / W_k, and their sum, whose product
# with the molar gas constant is the mixture's gas constant.
@inline function mixtureWeights(th::IdealGasMixture{N,T}, Y) where {N,T}
  w = SmallVec(k -> convert(T, Y[k]) * th.inverseW[k], Val(N))
  S = zero(T)
  for k = 1 : N
    S += w[k]
  end
  return w, S
end

# The mixture's nine coefficients on interval j, the species' weighted by w,
# the constant term less 'shift': with shift the weights' sum, its enthalpy's
# polynomial is the internal energy's and its heat capacity's is cv's.
@inline function mixturePolynomial(tab::ThermoTable, w::SmallVec{N,T}, j, shift) where {N,T}
  a = ntuple(_ -> zero(T), Val(9))
  for k = 1 : N
    a = addWeighted(a, w[k], tab.coefficients, k, j)
  end
  return lessConstant(a, shift)
end

# Each a function of its own, so the closure captures no name the loop above
# assigns, which would be boxed.
@inline addWeighted(a::NTuple{9,T}, wk, coef, k, j) where {T} =
  ntuple(i -> a[i] + wk * coef[i, k, j], Val(9))
@inline lessConstant(a::NTuple{9}, shift) = SmallVec(ntuple(i -> i == 3 ? a[i] - shift : a[i], Val(9)))

# The energy of a polynomial, J/kg, and its slope, at T.
@inline mixtureEnergy(a, T, nine, Ru) = Ru * T * reducedEnthalpy(a, T, nine)
@inline mixtureSlope(a, T, Ru) = Ru * reducedCp(a, T)

# The temperature at which the mixture holds the energy 'target': the internal
# energy with shift the weights' sum, the enthalpy with zero. Newton's method
# within an interval; a step that would leave it goes to its breakpoint, and on
# into the next interval only if the target lies beyond the breakpoint there;
# a target between two fits that do not meet at a breakpoint takes the
# breakpoint. The guess is 1000 K, so the answer depends on the state alone. It
# stops at a step of a few ulps, or near the answer at a step no shorter than
# the one before: the energy's own rounding is then what moves the iterate, a
# polynomial's terms at high temperature cancelling to a hundredth of their
# size.
@inline function mixtureTemperature(th::IdealGasMixture{N,T}, target, w, shift) where {N,T}
  tab  = th.table
  bp   = tab.breakpoints
  nb   = length(bp)
  Ru   = convert(T, MOLAR_GAS_CONSTANT)
  Tk   = convert(T, 1000)
  j    = tableInterval(tab, Tk)
  a    = mixturePolynomial(tab, w, j, shift)
  step = convert(T, Inf)
  for it = 1 : 60
    f  = mixtureEnergy(a, Tk, tab.nine, Ru) - target
    Tn = Tk - f / mixtureSlope(a, Tk, Ru)
    hi = j > nb ? convert(T, Inf) : bp[j]
    lo = j == 1 ? convert(T, -Inf) : bp[j - 1]
    if Tn > hi
      if mixtureEnergy(a, hi, tab.nine, Ru) < target
        j += 1
        a  = mixturePolynomial(tab, w, j, shift)
        mixtureEnergy(a, hi, tab.nine, Ru) > target && return hi
      end
      Tk = hi
    elseif Tn <= lo
      if mixtureEnergy(a, lo, tab.nine, Ru) > target
        j -= 1
        a  = mixturePolynomial(tab, w, j, shift)
        mixtureEnergy(a, lo, tab.nine, Ru) < target && return lo
      end
      Tk = lo
    else
      dT = abs(Tn - Tk)
      (dT <= 4 * eps(abs(Tn)) || (dT < sqrt(eps(T)) * abs(Tn) && dT >= step)) && return Tn
      step = dT
      Tk   = Tn
    end
  end
  return Tk
end

@inline function temperatureFromE(th::IdealGasMixture; rho = nothing, e, Y)
  w, S = mixtureWeights(th, Y)
  return mixtureTemperature(th, e, w, S)
end

@inline function temperatureFromH(th::IdealGasMixture{N,F}; rho = nothing, h, Y) where {N,F}
  w, _ = mixtureWeights(th, Y)
  return mixtureTemperature(th, h, w, zero(F))
end

@inline function internalEnergy(th::IdealGasMixture{N,F}; rho = nothing, T, Y) where {N,F}
  w, S = mixtureWeights(th, Y)
  a = mixturePolynomial(th.table, w, tableInterval(th.table, T), S)
  return mixtureEnergy(a, T, th.table.nine, convert(F, MOLAR_GAS_CONSTANT))
end

@inline function enthalpy(th::IdealGasMixture{N,F}; rho = nothing, T, Y) where {N,F}
  w, _ = mixtureWeights(th, Y)
  a = mixturePolynomial(th.table, w, tableInterval(th.table, T), zero(F))
  return mixtureEnergy(a, T, th.table.nine, convert(F, MOLAR_GAS_CONSTANT))
end

@inline function cpEff(th::IdealGasMixture{N,F}; T, Y) where {N,F}
  w, _ = mixtureWeights(th, Y)
  a = mixturePolynomial(th.table, w, tableInterval(th.table, T), zero(F))
  return mixtureSlope(a, T, convert(F, MOLAR_GAS_CONSTANT))
end

@inline function gammaEff(th::IdealGasMixture{N,F}; T, Y) where {N,F}
  w, S = mixtureWeights(th, Y)
  a  = mixturePolynomial(th.table, w, tableInterval(th.table, T), zero(F))
  Ru = convert(F, MOLAR_GAS_CONSTANT)
  cp = mixtureSlope(a, T, Ru)
  return cp / (cp - Ru * S)
end

@inline function gasConstant(th::IdealGasMixture{N,F}; Y) where {N,F}
  _, S = mixtureWeights(th, Y)
  return convert(F, MOLAR_GAS_CONSTANT) * S
end

@inline function speciesGasConstantDerivatives(th::IdealGasMixture{N,F}, Y) where {N,F}
  Ru = convert(F, MOLAR_GAS_CONSTANT)
  return SmallVec(k -> Ru * th.inverseW[k], Val(N))
end

@inline pressure(th::IdealGasMixture; rho, T, Y) = rho * gasConstant(th; Y = Y) * T

@inline internalEnergyFromRhoP(th::IdealGasMixture; rho, p, Y) =
  internalEnergy(th; T = p / (rho * gasConstant(th; Y = Y)), Y = Y)

# Each species' enthalpy per kilogram at T, what its diffusion flux carries.
@inline function speciesEnthalpy(th::IdealGasMixture{N,F}, T, Y) where {N,F}
  j  = tableInterval(th.table, T)
  Ru = convert(F, MOLAR_GAS_CONSTANT)
  return SmallVec(k -> Ru * T * reducedEnthalpy(TableColumn(th.table.coefficients, k, j), T,
                                                 th.table.nine) * th.inverseW[k], Val(N))
end

# The isentrope of a thermally perfect gas at fixed composition: its entropy
# per kilogram at a pressure is 'phi(T) - R ln p', 'phi' the species' standard
# entropies weighted, and along it the Riemann invariant 'u - G(T)' with
# 'dG = cp dT / c', 'c^2 = cp R T / cv' a function of the temperature alone.

# Gauss and Legendre's rule of eight points on [-1, 1], nodes and weights,
# found by Newton's method on the Legendre polynomial.
function gaussLegendre(n)
  x, w = zeros(n), zeros(n)
  for i = 1 : n
    z, dp = cos(pi * (i - 0.25) / (n + 0.5)), 0.0
    for _ = 1 : 100
      p0, p1 = 1.0, z
      for k = 2 : n
        p0, p1 = p1, ((2k - 1) * z * p1 - (k - 1) * p0) / k
      end
      dp = n * (z * p1 - p0) / (z^2 - 1)
      dz = p1 / dp
      z -= dz
      abs(dz) <= 4 * eps() && break
    end
    x[i], w[i] = z, 2 / ((1 - z^2) * dp^2)
  end
  return Tuple(x), Tuple(w)
end

const GAUSS_NODES   = gaussLegendre(8)[1]
const GAUSS_WEIGHTS = gaussLegendre(8)[2]

# The mixture's 'phi(T)', per kilogram.
@inline function entropyFunction(th::IdealGasMixture{N,F}, w, T) where {N,F}
  a = mixturePolynomial(th.table, w, tableInterval(th.table, T), zero(F))
  return convert(F, MOLAR_GAS_CONSTANT) * reducedEntropy(a, T, th.table.nine)
end

function staticFromTotal(th::IdealGasMixture{N,F}; p0, T0, speed, Y) where {N,F}
  w, S = mixtureWeights(th, Y)
  h0 = enthalpy(th; T = T0, Y = Y)
  T  = temperatureFromH(th; h = h0 - speed^2 / 2, Y = Y)
  T > 0 || return p0, T
  R = convert(F, MOLAR_GAS_CONSTANT) * S
  return p0 * exp((entropyFunction(th, w, T) - entropyFunction(th, w, T0)) / R), T
end

# G(Tb) - G(Ta), as 2 sqrt(cp cv / R) over s = sqrt(T), smooth where cp / c is
# not, by the rule on each interval's part of the span, cut into parts no
# longer than a quarter of their distance from zero: whole, NASA's fits of high
# temperature were 4e-10 off.
@inline function invariantIntegral(th::IdealGasMixture{N,F}, w, S, Ta, Tb) where {N,F}
  tab = th.table
  bp  = tab.breakpoints
  Ru  = convert(F, MOLAR_GAS_CONSTANT)
  R   = Ru * S
  lo, hi = min(Ta, Tb), max(Ta, Tb)
  total = zero(F)
  t = lo
  while t < hi
    j = 1
    while j <= length(bp) && bp[j] <= t
      j += 1
    end
    top = j > length(bp) ? hi : min(hi, bp[j])
    total += invariantSegment(mixturePolynomial(tab, w, j, zero(F)), Ru, R, sqrt(t), sqrt(top))
    t = top
  end
  return Tb >= Ta ? total : -total
end

@inline function invariantSegment(a, Ru, R, s1::F, s2::F) where {F}
  parts = s2 - s1 <= s1 / 4 ? 1 : s2 - s1 >= 4 * s1 ? 16 : ceil(Int, 4 * (s2 - s1) / s1)
  width = (s2 - s1) / parts
  total = zero(F)
  for p = 1 : parts
    total += invariantPart(a, Ru, R, s1 + (p - 1) * width, p == parts ? s2 : s1 + p * width)
  end
  return total
end

@inline function invariantPart(a, Ru, R, s1::F, s2::F) where {F}
  mid, half = (s1 + s2) / 2, (s2 - s1) / 2
  sum = zero(F)
  for i = 1 : 8
    s  = mid + half * convert(F, GAUSS_NODES[i])
    cp = Ru * reducedCp(a, s * s)
    sum += convert(F, GAUSS_WEIGHTS[i]) * 2 * sqrt(cp * (cp - R) / R)
  end
  return half * sum
end

@inline function invariantRise(th::IdealGasMixture; Ta, ca, Tb, cb, Y)
  w, S = mixtureWeights(th, Y)
  return invariantIntegral(th, w, S, Ta, Tb)
end

# The speed keeping the leaving wave's invariant on the reservoir's isentrope:
# 'h(T_b) + (u_b^2 + u_t^2)/2 = h0' with 'u_b = vel + G(T_b) - G(T)', by
# Newton's method from the reservoir's temperature, the larger root, whose
# slope 'cp (1 + u_b / c_b)' is positive; where none is, no state of the
# reservoir's keeps the invariant, and it is at rest.
function reservoirInflowSpeed(th::IdealGasMixture{N,F}; T0, vel, c, T, ut2, Y) where {N,F}
  w, S = mixtureWeights(th, Y)
  tab = th.table
  Ru  = convert(F, MOLAR_GAS_CONSTANT)
  R   = Ru * S
  h0  = enthalpy(th; T = T0, Y = Y)
  Tb  = T0
  for _ = 1 : 40
    ub = vel + invariantIntegral(th, w, S, T, Tb)
    a  = mixturePolynomial(tab, w, tableInterval(tab, Tb), zero(F))
    cp = mixtureSlope(a, Tb, Ru)
    cb = sqrt(cp * R * Tb / (cp - R))
    f  = mixtureEnergy(a, Tb, tab.nine, Ru) - h0 + (ub^2 + ut2) / 2
    df = cp * (1 + ub / cb)
    df > 0 || return zero(F)
    Tn = max(Tb - f / df, Tb / 2)
    abs(Tn - Tb) <= 4 * eps(Tn) && return vel + invariantIntegral(th, w, S, T, Tn)
    Tb = Tn
  end
  return vel + invariantIntegral(th, w, S, T, Tb)
end

"""
    speciesIndex(mech, name)

The index of the species `name` in `mech`: its place in a composition.
"""
function speciesIndex(mech::Mechanism, name::AbstractString)
  k = findfirst(==(name), mech.species)
  k === nothing && error("the mechanism ", mech.name, " has no species named ", name)
  return k
end

"""
    composition(mech; X = nothing, Y = nothing)

A composition's mass fractions in the order of `mech`'s species, from mole
fractions `X` or mass fractions `Y`, each pairs `name => amount`; the amounts
are normalised, and a species not named is absent.
"""
function composition(mech::Mechanism; X = nothing, Y = nothing)
  (X === nothing) == (Y === nothing) &&
    error("composition: give the mole fractions X or the mass fractions Y")
  amounts = X === nothing ? Y : X
  out = zeros(length(mech.species))
  for (name, amount) in amounts
    amount >= 0 || error("composition: the amount of ", name, " is negative")
    out[speciesIndex(mech, String(name))] += amount
  end
  X === nothing || (out .*= mech.molarMass)
  total = sum(out)
  total > 0 || error("composition: the amounts sum to zero")
  return out ./ total
end

# How the internal energy per volume moves at fixed pressure, as the flow's
# Roe waves and characteristic basis read it: with the density at fixed
# composition, e - cv T, and with each composition density rho Y_k at fixed
# density, e_k - cv T R_k / R, the temperature p / (rho R) moving with both.
# So the frozen sound speed is kappa (h - e_rho) with kappa = R / cv, as the
# basis takes it.
@inline function energyAtFixedPressure(th::IdealGasMixture{N,F}, T, Y) where {N,F}
  w, S = mixtureWeights(th, Y)
  j  = tableInterval(th.table, T)
  Ru = convert(F, MOLAR_GAS_CONSTANT)
  a  = mixturePolynomial(th.table, w, j, S)
  e  = mixtureEnergy(a, T, th.table.nine, Ru)
  cv = mixtureSlope(a, T, Ru)
  R  = Ru * S
  eY = SmallVec(k -> Ru * T * (reducedEnthalpy(TableColumn(th.table.coefficients, k, j), T,
                                               th.table.nine) - one(F)) * th.inverseW[k] -
                     cv * T * Ru * th.inverseW[k] / R, Val(N))
  return (e - cv * T, eY)
end

# A face state's partial densities scaled to sum to its density, a negative one
# taken as none: a limited reconstruction keeps neither the sum nor the sign, and
# the fluxes carry each species on the mass flux, so the species' fluxes then sum
# to it.
@inline function faceComposition(th::IdealGasMixture{N}, physics, u::SmallVec) where {N}
  L = layout(physics)
  return replaceRange(u, L.irhoY, normalComposition(th, SmallVec(k -> u[L.irhoY[k]], Val(N)),
                                                    u[L.irho]))
end

@inline function normalComposition(::IdealGasMixture{N}, Y::SmallVec{N,F}, total) where {N,F}
  tot = positiveSum(Y)
  tot > 0 || return Y
  return SmallVec(k -> total * max(Y[k], zero(F)) / tot, Val(N))
end

@inline function positiveSum(Y::SmallVec{N,F}) where {N,F}
  tot = zero(F)
  for k = 1 : N
    tot += max(Y[k], zero(F))
  end
  return tot
end

# A mixture's partial densities, which the positivity limiter keeps
# non-negative beside the density and the pressure.
# The density and the partial densities, which sum to it, limited together
# through a regrid.
limitedTogether(th::IdealGasMixture, physics::NavierStokes) =
  ((layout(physics).irho, layout(physics).irhoY...),)

@inline boundedPartials(th::IdealGasMixture{N}, physics::NavierStokes, u) where {N} =
  SmallVec(k -> u[layout(physics).irhoY[k]], Val(N))

# The state's bound: a negative partial density, which a limited prolongation
# or round-off at a front can leave, is set to none and the species rescaled to
# the density; a state of no negative one is left as it was, bit for bit.
function constrainU!(th::IdealGasMixture{N}, physics::NavierStokes, U, mask, exec) where {N}
  L = layout(physics)
  return reduceChunks(mergeFailure, SolverFailure(), exec, size(U, 1)) do lo, hi, _
    fail = SolverFailure()
    for c = lo:hi
      mask[c] || continue
      rho = U[c, L.irho]
      if rho <= zero(rho)
        fail = recordFailure(fail, NEGATIVE_DENSITY, c, rho)
        continue
      end
      clampSpecies!(U, c, rho, L, Val(N))
    end
    return fail
  end
end

@inline function clampSpecies!(U, c, rho, L, ::Val{N}) where {N}
  negative = false
  tot = zero(rho)
  for k = 1 : N
    s = U[c, L.irhoY[k]]
    negative |= s < 0
    tot += max(s, zero(rho))
  end
  (negative && tot > 0) || return
  for k = 1 : N
    U[c, L.irhoY[k]] = max(U[c, L.irhoY[k]], zero(rho)) * rho / tot
  end
  return
end
