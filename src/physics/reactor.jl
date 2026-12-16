# A cell's chemistry as a constant-volume adiabatic reactor, the problem the
# stiff integrator is handed: its state the species' concentrations, mol/m^3,
# and the temperature, at the cell's density, its rates the kinetics' and
# '-sum_k u_k w_k / sum_k c_k cv_k' for the temperature, u_k and cv_k molar.
# The concentrations' rates are mass action's own and their sums by mass and
# by element vanish exactly, so every method keeps the density and each
# element to round-off. The Jacobian's species columns are analytic, reaction
# by reaction over the slots; the temperature column is a dual number's
# derivative through the rate code; the temperature row follows by the chain
# rule. A falloff's constant is differentiated in its third body and a
# pressure-dependent one in the pressure, each by a dual number.

# The reactor of one cell: the kinetics, the gas, and two scratch vectors of
# the species' length, the Gibbs energies over RT and their temperature
# derivatives, and after them the species' molar energies and heat capacities.
struct Reactor{K,G,V}
  kin :: K
  gas :: G
  a   :: V
  b   :: V
end

# A species' molar energy and heat capacity at constant volume.
@inline speciesEnergy(a, T, nine, R) = R * T * (reducedEnthalpy(a, T, nine) - 1)
@inline speciesCv(a, T, R) = R * (reducedCp(a, T) - 1)

# A stage's state with no positive temperature or total concentration, which
# a substep too long can reach, has no rates: they are NaN, and the error test
# rejects the substep.
@inline function physicalReactorState(y, N)
  ctot = zero(eltype(y))
  for k = 1:N
    ctot += y[k]
  end
  return y[N + 1] > 0 && ctot > 0 && isfinite(ctot) && isfinite(y[N + 1])
end

@inline function unphysicalRates!(du)
  for k in eachindex(du)
    du[k] = convert(eltype(du), NaN)
  end
  return du
end

function stiffRHS!(du, rc::Reactor, y)
  N = length(rc.a)
  physicalReactorState(y, N) || return unphysicalRates!(du)
  T = y[N + 1]
  C = view(y, 1:N)
  speciesGibbs!(rc.a, rc.gas, T)
  w = view(du, 1:N)
  productionRates!(w, rc.kin, T, C, rc.a)
  tab = rc.gas.table
  j = tableInterval(tab, T)
  R = convert(typeof(T), MOLAR_GAS_CONSTANT)
  num, den = zero(T), zero(T)
  for k = 1:N
    col = TableColumn(tab.coefficients, k, j)
    num += speciesEnergy(col, T, tab.nine, R) * w[k]
    den += C[k] * speciesCv(col, T, R)
  end
  du[N + 1] = -num / den
  return du
end

# The Gibbs energies with their temperature derivatives, as the rate code
# reads them.
struct DualGibbs{V}
  v :: V
  d :: V
end
@inline Base.getindex(g::DualGibbs, k) = Dual(g.v[k], g.d[k])

# The rates and the temperature column at once: each reaction's net rate's
# value into du and its temperature derivative into J's last column.
struct TemperatureColumn{V,A}
  du  :: V
  J   :: A
  col :: Int
end
@inline function addRate!(o::TemperatureColumn, k, q)
  o.du[k] += value(q)
  o.J[k, o.col] += partial(q)
  return o
end

function stiffJacobian!(J, du, rc::Reactor, y)
  N   = length(rc.a)
  if !physicalReactorState(y, N)
    unphysicalRates!(du)
    for i in eachindex(J)
      J[i] = du[1]
    end
    return J
  end
  T   = y[N + 1]
  F   = eltype(y)
  C   = view(y, 1:N)
  kin = rc.kin
  tab = rc.gas.table
  TD  = Dual(T, one(F))
  j   = tableInterval(tab, T)
  for k = 1:N
    col = TableColumn(tab.coefficients, k, j)
    g = reducedEnthalpy(col, TD, tab.nine) - reducedEntropy(col, TD, tab.nine)
    rc.a[k], rc.b[k] = value(g), partial(g)
  end
  for c = 1:N + 1, r = 1:N + 1
    J[r, c] = zero(F)
  end
  for k = 1:N + 1
    du[k] = zero(F)
  end
  addProductionRates!(TemperatureColumn(du, J, N + 1), kin, kineticState(kin, TD, C), C,
                      DualGibbs(rc.a, rc.b))
  speciesColumns!(J, REACTION_KINDS, kin.ranges, kin, kineticState(kin, T, C), C, rc.a, N)
  temperatureRow!(J, du, rc, T, C, N)
  return J
end

@inline speciesColumns!(J, ::Tuple{}, ::Tuple{}, kin, s, C, g, N) = J
@inline function speciesColumns!(J, kinds::Tuple, ranges::Tuple, kin, s, C, g, N)
  kind = first(kinds)
  for r in first(ranges)
    reactionColumns!(J, kind, kin, r, s, C, g, N)
  end
  return speciesColumns!(J, Base.tail(kinds), Base.tail(ranges), kin, s, C, g, N)
end

# One reaction's part of the species' columns: its net rate's derivative in
# each species, spread onto the species it makes and consumes. Through the
# concentrations' products, slot by slot, a species in two slots counted in
# each; and through the third body or the pressure.
@inline function reactionColumns!(J, kind, kin, r, s, C, g, N)
  F = typeof(s.T)
  kf, M = forwardConstant(kind, kin, r, s, C)
  _, rf = reverseFactor(kin, r, s, g)
  Pf, Pr = one(F), one(F)
  for j = 1:4
    k = kin.slots[j, r]
    k > 0 && (Pf *= C[k])
    k = kin.slots[j + 4, r]
    k > 0 && (Pr *= C[k])
  end
  kM = kf * M
  for slot = 1:8
    sp = kin.slots[slot, r]
    sp > 0 || continue
    lo = slot <= 4 ? 1 : 5
    d = one(F)
    for j = lo:lo + 3
      k = kin.slots[j, r]
      j != slot && k > 0 && (d *= C[k])
    end
    spreadColumn!(J, kin, r, sp, slot <= 4 ? kM * d : -kM * rf * d)
  end
  constantColumns!(J, kind, kin, r, s, C, kf, Pf - rf * Pr, N)
  return J
end

@inline function spreadColumn!(J, kin, r, col, dq)
  for j = 1:4
    k = kin.slots[j, r]
    k > 0 && (J[k, col] -= dq)
    k = kin.slots[j + 4, r]
    k > 0 && (J[k, col] += dq)
  end
  return J
end

@inline function spreadEvery!(J, kin, r, dq, N)
  for col = 1:N
    spreadColumn!(J, kin, r, col, dq)
  end
  return J
end

# The third body's derivative in each species: one for its one collider, or
# the default efficiency and each stated one's difference from it.
@inline function spreadThirdBody!(J, kin, r, dqdM, N)
  c = kin.collider[r]
  c > 0 && return spreadColumn!(J, kin, r, c, dqdM)
  d = kin.default[r]
  spreadEvery!(J, kin, r, dqdM * d, N)
  for i = kin.efficiency.offset[r] : kin.efficiency.offset[r + 1] - 1
    spreadColumn!(J, kin, r, kin.efficiency.value[i], dqdM * (kin.effValue[i] - d))
  end
  return J
end

@inline constantColumns!(J, ::ElementaryKind, kin, r, s, C, kf, net, N) = J
@inline constantColumns!(J, ::ThreeBodyKind, kin, r, s, C, kf, net, N) =
  spreadThirdBody!(J, kin, r, kf * net, N)

@inline function constantColumns!(J, kind::FalloffKind, kin, r, s, C, kf, net, N)
  F = typeof(s.T)
  dk = partial(falloffConstant(kind, kin, r, s, Dual(thirdBody(kin, r, s, C), one(F))))
  return spreadThirdBody!(J, kin, r, dk * net, N)
end

# A pressure-dependent constant's derivative in the log of the pressure, which
# moves with every concentration as one over their total.
@inline function constantColumns!(J, kind::Union{PlogKind,ChebyshevKind}, kin, r, s, C, kf, net, N)
  F = typeof(s.T)
  z = zero(F)
  sP = (T = Dual(s.T, z), logT = Dual(s.logT, z), invT = Dual(s.invT, z), P = Dual(s.P, s.P),
        logP = Dual(s.logP, one(F)), ctot = Dual(s.ctot, z), logStandard = Dual(s.logStandard, z))
  dk = partial(first(forwardConstant(kind, kin, r, sP, C)))
  return spreadEvery!(J, kin, r, net * dk / s.ctot, N)
end

# The temperature's rate and its row: -sum u_k w_k / Cv with Cv = sum c_k cv_k,
# its derivative in c_j -(sum_k u_k J[k,j] + rate cv_j) / Cv and in T
# -(sum_k (cv_k w_k + u_k J[k,T]) + rate sum_k c_k dcv_k/dT) / Cv. The
# reactor's scratch then holds each species' u_k and cv_k.
@inline function temperatureRow!(J, du, rc, T, C, N)
  F   = typeof(T)
  tab = rc.gas.table
  R   = convert(F, MOLAR_GAS_CONSTANT)
  TD  = Dual(T, one(F))
  j   = tableInterval(tab, T)
  num, dnum, den, dden = zero(F), zero(F), zero(F), zero(F)
  for k = 1:N
    col = TableColumn(tab.coefficients, k, j)
    u   = speciesEnergy(col, TD, tab.nine, R)
    cv  = speciesCv(col, TD, R)
    rc.a[k], rc.b[k] = value(u), value(cv)
    num  += value(u) * du[k]
    dnum += partial(u) * du[k] + value(u) * J[k, N + 1]
    den  += C[k] * value(cv)
    dden += C[k] * partial(cv)
  end
  rate = -num / den
  du[N + 1] = rate
  J[N + 1, N + 1] = -(dnum + rate * dden) / den
  for c = 1:N
    s = zero(F)
    for k = 1:N
      s += rc.a[k] * J[k, c]
    end
    J[N + 1, c] = -(s + rate * rc.b[c]) / den
  end
  return J
end

# The reactor for the quasi-steady-state method: the species advanced by their
# rates of creation and destruction, and after each stage the concentrations
# scaled to the reactor's density and the temperature taken from its energy
# by Newton's method, both those of the substep's start, so the density and
# the energy are kept to round-off and the elements to the method's tolerance.
quasiSteadyCount(rc::Reactor) = length(rc.a)

function stiffCreationDestruction!(q, d, rc::Reactor, y)
  N = length(rc.a)
  physicalReactorState(y, N) || return (unphysicalRates!(q), unphysicalRates!(d))
  T = y[N + 1]
  speciesGibbs!(rc.a, rc.gas, T)
  creationDestructionRates!(view(q, 1:N), view(d, 1:N), rc.kin, T, view(y, 1:N), rc.a)
  return q, d
end

function stiffClose!(y, rc::Reactor, y0)
  N   = length(rc.a)
  F   = eltype(y)
  tab = rc.gas.table
  iW  = rc.gas.inverseW
  R   = convert(F, MOLAR_GAS_CONSTANT)
  m0, m, e0 = zero(F), zero(F), zero(F)
  T0 = y0[N + 1]
  j0 = tableInterval(tab, T0)
  for k = 1:N
    m0 += y0[k] / iW[k]
    m  += y[k] / iW[k]
    e0 += y0[k] * speciesEnergy(TableColumn(tab.coefficients, k, j0), T0, tab.nine, R)
  end
  scale = m0 / m
  for k = 1:N
    y[k] *= scale
  end
  T = y[N + 1]
  for _ = 1:20
    j = tableInterval(tab, T)
    e, cv = zero(F), zero(F)
    for k = 1:N
      col = TableColumn(tab.coefficients, k, j)
      e  += y[k] * speciesEnergy(col, T, tab.nine, R)
      cv += y[k] * speciesCv(col, T, R)
    end
    dT = (e0 - e) / cv
    T += dT
    abs(dT) <= 4 * eps(F) * T && break
  end
  y[N + 1] = T
  return y
end

# A relative error below an ulp of the state's type cannot be reached: in
# 'Float32' at 1e-8 a methane reactor wandered until its 'maxSteps', where at
# the default 1e-6 its ignition delay was within 9e-6 of Cantera's.
checkTolerance(method::StiffMethod, ::Type{T}) where {T} =
  method.rtol >= eps(T) ||
    error(nameof(typeof(method)), ": the relative tolerance ", method.rtol, " is below an ulp of the state's ",
          T, " (eps = ", eps(T), "), which its error test cannot reach. Ask for one the type can.")

# The cells 'reactCells!' visits, in that order: every cell, or where the
# backend orders that many cells of 'width' species by cost ('ordersByCost'),
# as a device does a large mesh or mechanism, the owned cells by their last
# substep, the shortest first and those with none before them, so a warp's
# threads integrate cells alike, a warp waiting for its slowest. A stable
# counting sort on the substep's binary exponent, on the host's copy of the
# substeps, one copy each way, into arrays the backend keeps from one call to
# the next. In a shared pass, the owned cells this rank keeps, in the same way,
# or every cell up to the last it keeps, the loop skipping those it does not own.
function costOrder(hostGrid, substep, exec, width)
  nc = hostGrid.nCells
  nOwned = count(c -> isOwned(hostGrid, c), 1:nc)
  ordersByCost(exec, nOwned, width) || return 1:nc
  return sortedByCost(hostGrid, substep, exec, (c for c = 1:nc if isOwned(hostGrid, c)), nOwned, nOwned)
end

cellOrder(hostGrid, ::Nothing, substep, exec, width) = costOrder(hostGrid, substep, exec, width)

function cellOrder(hostGrid, share::CellShare, substep, exec, width)
  ordersByCost(exec, share.nKept, width) &&
    return sortedByCost(hostGrid, substep, exec, (c for c = 1:share.last if isOwned(hostGrid, c)), share.nKept,
                        share.nKept + nSent(share))
  return 1:share.last
end

function sortedByCost(hostGrid, substep, exec, cells, n, nOwned)
  nc = hostGrid.nCells
  T  = eltype(substep)
  h, order, stored = keptFor(k -> length(k[1]) == nc && length(k[2]) == nOwned, exec, (:costOrder, T)) do
    (Vector{T}(undef, nc), Vector{Int}(undef, nOwned), deviceStore(exec, zeros(Int, nOwned)))
  end
  copyto!(h, substep)
  sortByCost!(order, h, cells)
  n == nOwned || (copyto!(stored, 1, order, 1, n); return view(stored, 1:n))
  copyto!(stored, order)
  return stored
end

function sortByCost!(order, h, cells)
  e0, e1 = typemax(Int), typemin(Int)
  for c in cells
    if h[c] > 0
      e0 = min(e0, exponent(h[c]))
      e1 = max(e1, exponent(h[c]))
    end
  end
  e0 > e1 && (e0 = e1 = 0)
  start = zeros(Int, e1 - e0 + 3)
  for c in cells
    start[costBucket(h[c], e0) + 1] += 1
  end
  cumsum!(start, start)
  for c in cells
    b = costBucket(h[c], e0)
    start[b] += 1
    order[start[b]] = c
  end
  return order
end

@inline costBucket(h, e0) = h > 0 ? exponent(h) - e0 + 2 : 1

# The numbers of scratch a cell's integration takes: the method's work arrays,
# the reactor's two of the species and the state.
reactionScratch(method::StiffMethod, physics) =
  stiffScratch(method, nComposition(physics) + 1) + 3 * nComposition(physics) + 1

"""
    reactCells!(method, physics, U, V, dt, substep, grid, ws, exec; cost = nothing,
                sharing = KeepCells())

Integrate each owned cell's chemistry over `dt` as a constant-volume adiabatic
reactor with the stiff `method`, its density and energy fixed: the partial
densities of `U` are written and its energy left as it was, its temperature
from `V` and its first substep from `substep`, a cell array the last substep is
written back to, a cell's zero meaning `dt` and a cell that failed holding its
outcome negated. Returns the failure record, a collective's input.

`cost`, a cell array, has each cell's substeps written to it, taken and
rejected. On a decomposed grid `sharing` decides which rank integrates each
cell: under [`ShareCells`](@ref) the ranks share the cells by `cost` as it
stands, each cell predicted to cost what it cost last, and the call is a
collective; the answer is the same whichever rank integrates a cell.

On a device a thread integrates from eight cells to one, as the free part of
the workspace `ws` has room for each thread's work arrays.
"""
function reactCells!(method::StiffMethod, physics::NavierStokes, U, V, dt, substep, hostGrid, ws, exec;
                     cost = nothing, sharing::CellSharing = KeepCells())
  source = physics.source
  N  = nComposition(physics)
  M  = N + 1
  L  = layout(physics)
  nc = hostGrid.nCells
  ns = stiffScratch(method, M)
  per = reactionScratch(method, physics)
  T = eltype(U)
  checkTolerance(method, T)
  step = convert(T, dt)
  owned = ownedMask(hostGrid, exec)
  kin, gas, W = source.table, physics.thermo, source.molarMass
  m = mark!(ws)
  share = shareCells(sharing, hostGrid, cost)
  order = cellOrder(hostGrid, share, substep, exec, N)
  # The cells another rank integrates: each one's state and first substep.
  away = sendCells(share, hostGrid, ws, exec, M + 1) do rows, i, c
    for j = 1:N
      rows[j, i] = U[c, L.irhoY[j]] / W[j]
    end
    rows[M, i] = V[c, L.iT]
    rows[M + 1, i] = substep[c] > 0 ? substep[c] : step
  end
  incoming = away.rows
  results  = alloc!(ws, M + 2, size(incoming, 2))
  nOwn = length(order)
  n    = nOwn + size(incoming, 2)
  lay  = scratchLayout(exec)
  nch  = scratchChunks(exec, n, per, unusedLength(ws))
  scratch = chunkScratch!(ws, lay, per, nch)
  # A chunked loop and not a reduction, whose device work items are a
  # reduction's few: a cell that fails leaves its outcome in its substep,
  # negated, and a reduction over the cells gathers them. The cells this rank
  # keeps come first, then those it was sent, each a column of 'incoming' whose
  # result is a column of 'results'.
  forEachChunk(exec, n, nch) do lo, hi, ichunk
    buf = chunkSlice(scratch, lay, ichunk)
    w   = stiffWork(method, view(buf, 1:ns), M)
    rc  = Reactor(kin, gas, view(buf, ns + 1 : ns + N), view(buf, ns + N + 1 : ns + 2 * N))
    y   = view(buf, ns + 2 * N + 1 : ns + 2 * N + M)
    for k = lo:hi
      if k <= nOwn
        c = order[k]
        owned[c] || continue
        for j = 1:N
          y[j] = U[c, L.irhoY[j]] / W[j]
        end
        y[M] = V[c, L.iT]
        h0  = substep[c] > 0 ? substep[c] : step
        out = stiffIntegrate!(y, method, rc, step, h0, w)
        substep[c] = out.status == STIFF_DONE ? out.step : -oftype(step, out.status)
        cost === nothing || (cost[c] = out.steps + out.rejected)
        for j = 1:N
          U[c, L.irhoY[j]] = y[j] * W[j]
        end
      else
        e = k - nOwn
        for j = 1:M
          y[j] = incoming[j, e]
        end
        out = stiffIntegrate!(y, method, rc, step, incoming[M + 1, e], w)
        for j = 1:M
          results[j, e] = y[j]
        end
        results[M + 1, e] = out.status == STIFF_DONE ? out.step : -oftype(step, out.status)
        results[M + 2, e] = out.steps + out.rejected
      end
    end
  end
  # The cells another rank integrated, their results back in their own.
  returnCells(away, hostGrid, ws, exec, results) do rows, i, c
    for j = 1:N
      U[c, L.irhoY[j]] = rows[j, i] * W[j]
    end
    substep[c] = rows[M + 1, i]
    cost === nothing || (cost[c] = rows[M + 2, i])
  end
  release!(ws, m)
  return reduceChunks(mergeFailure, SolverFailure(), exec, nc) do lo, hi, ichunk
    f = SolverFailure()
    for c = lo:hi
      owned[c] && substep[c] < 0 && (f = recordFailure(f, CHEMISTRY_NOT_INTEGRATED, c, -substep[c]))
    end
    f
  end
end

# ---------------------------------------------------------------------------
# Constant-pressure (isobaric) adiabatic reactor for low-Mach reacting flow.
#
# State vector y (length N + 1): mass fractions Y_1..Y_N and temperature T (K),
# at fixed thermodynamic pressure p0 (Pa). Optional constant forcing (fY, fh)
# represents advection + diffusion tendencies during a low-Mach PIMPLE step
# (PeleLM / Day & Bell 2000): fY_k in 1/s, fh in J/(kg s). Without forcing
# (fY = nothing, fh = 0), total enthalpy h(T, Y) and sum(Y_k) = 1 are exact
# invariants.

struct IsobaricReactor{K,G,V,F,FY}
  kin :: K
  gas :: G
  p0  :: F
  a   :: V    # scratch length N: Gibbs over RT, then mass enthalpy h_k
  b   :: V    # scratch length N: d(Gibbs/RT)/dT, then mass heat capacity cp_k
  c   :: V    # scratch length N: molar concentrations C_k (mol/m^3)
  fY  :: FY   # nothing, or length-N transport forcing on Y_k (1/s)
  fh  :: F    # transport forcing on total enthalpy h (J/(kg s))
end

IsobaricReactor(kin, gas, p0, a, b, c) =
  IsobaricReactor(kin, gas, p0, a, b, c, nothing, zero(p0))

@inline speciesMolarEnthalpy(a, T, nine, R) = R * T * reducedEnthalpy(a, T, nine)
@inline speciesMolarCp(a, T, R) = R * reducedCp(a, T)

# Dual concentration wrapper for exact isobaric temperature derivative:
# at fixed (p0, Y), C_k = p0 / (R T) * (Y_k / W_k) / S => dC_k/dT = -C_k / T,
# and P = (sum C_k) R T = Dual(p0, 0) automatically.
struct IsobaricConc{V,F}
  C    :: V
  invT :: F
end
@inline Base.getindex(ic::IsobaricConc, k) = Dual(ic.C[k], -ic.C[k] * ic.invT)
@inline Base.eachindex(ic::IsobaricConc) = eachindex(ic.C)
@inline Base.length(ic::IsobaricConc) = length(ic.C)

@inline function physicalIsobaricState(y, iW, N)
  T = y[N + 1]
  (T > 0 && isfinite(T)) || return false
  S = zero(T)
  for k = 1:N
    yk = y[k]
    isfinite(yk) || return false
    S += yk * iW[k]
  end
  return S > 0 && isfinite(S)
end

@inline function isobaricConcentrations!(C, y, iW, p0, T, N)
  R = convert(typeof(T), MOLAR_GAS_CONSTANT)
  S = zero(T)
  for k = 1:N
    S += y[k] * iW[k]
  end
  rho = p0 / (R * S * T)
  for k = 1:N
    C[k] = rho * y[k] * iW[k]
  end
  return rho, S
end

@inline forcingAt(::Nothing, k) = false
@inline forcingAt(fY::AbstractVector, k) = fY[k]

function stiffRHS!(du, rc::IsobaricReactor, y)
  N  = length(rc.a)
  iW = rc.gas.inverseW
  physicalIsobaricState(y, iW, N) || return unphysicalRates!(du)
  T  = y[N + 1]
  rho, _ = isobaricConcentrations!(rc.c, y, iW, rc.p0, T, N)
  speciesGibbs!(rc.a, rc.gas, T)
  w = view(du, 1:N)
  productionRates!(w, rc.kin, T, rc.c, rc.a)
  tab = rc.gas.table
  j   = tableInterval(tab, T)
  R   = convert(typeof(T), MOLAR_GAS_CONSTANT)
  num, den = zero(T), zero(T)
  invRho = one(T) / rho
  for k = 1:N
    col = TableColumn(tab.coefficients, k, j)
    fk  = w[k] * invRho / iW[k] + (rc.fY === nothing ? zero(T) : rc.fY[k])
    du[k] = fk
    hk  = speciesMolarEnthalpy(col, T, tab.nine, R) * iW[k]
    cpk = speciesMolarCp(col, T, R) * iW[k]
    num += hk * fk
    den += y[k] * cpk
  end
  du[N + 1] = (rc.fh - num) / den
  return du
end

function stiffJacobian!(J, du, rc::IsobaricReactor, y)
  N  = length(rc.a)
  iW = rc.gas.inverseW
  if !physicalIsobaricState(y, iW, N)
    unphysicalRates!(du)
    for i in eachindex(J)
      J[i] = du[1]
    end
    return J
  end
  T   = y[N + 1]
  F   = eltype(y)
  kin = rc.kin
  tab = rc.gas.table
  rho, S = isobaricConcentrations!(rc.c, y, iW, rc.p0, T, N)
  invRho = one(F) / rho
  invT   = one(F) / T
  invS   = one(F) / S

  TD = Dual(T, one(F))
  j  = tableInterval(tab, T)
  for k = 1:N
    col = TableColumn(tab.coefficients, k, j)
    g = reducedEnthalpy(col, TD, tab.nine) - reducedEntropy(col, TD, tab.nine)
    rc.a[k], rc.b[k] = value(g), partial(g)
  end
  for c = 1:N + 1, r = 1:N + 1
    J[r, c] = zero(F)
  end
  for k = 1:N + 1
    du[k] = zero(F)
  end

  # Exact molar rates w_k into du[1:N] and isobaric dw_k/dT|_{p0,Y} into J[1:N, N+1].
  CD = IsobaricConc(rc.c, invT)
  addProductionRates!(TemperatureColumn(du, J, N + 1), kin, kineticState(kin, TD, CD), CD,
                      DualGibbs(rc.a, rc.b))
  # Molar species Jacobian dw_k/dC_j into J[1:N, 1:N].
  speciesColumns!(J, REACTION_KINDS, kin.ranges, kin, kineticState(kin, T, rc.c), rc.c, rc.a, N)

  # Chain rule from C_j to Y_m and conversion from w_k to f_k = w_k / (rho * iW[k]) + fY_k:
  #   dC_j/dY_m = (rho * iW[j]) delta_{jm} - C_j * iW[m] / S
  #   df_k/dY_m = (1 / (rho * iW[k])) * (dw_k/dY_m + w_k * iW[m] / S)
  #   df_k/dT   = (1 / (rho * iW[k])) * (dw_k/dT + w_k / T)
  for k = 1:N
    wk   = du[k]
    sJC  = zero(F)
    for m = 1:N
      sJC += J[k, m] * rc.c[m]
    end
    scaleK = invRho / iW[k]
    for m = 1:N
      dw_dYm = J[k, m] * (rho * iW[m]) - sJC * (iW[m] * invS)
      J[k, m] = scaleK * (dw_dYm + wk * (iW[m] * invS))
    end
    J[k, N + 1] = scaleK * (J[k, N + 1] + wk * invT)
    du[k] = wk * scaleK + (rc.fY === nothing ? zero(F) : rc.fY[k])
  end

  # Temperature row: f_T = (fh - sum_k h_k f_k) / sum_k Y_k cp_k.
  R = convert(F, MOLAR_GAS_CONSTANT)
  num, dnum, den, dden = zero(F), zero(F), zero(F), zero(F)
  for k = 1:N
    col = TableColumn(tab.coefficients, k, j)
    hk  = speciesMolarEnthalpy(col, TD, tab.nine, R) * iW[k]
    cpk = speciesMolarCp(col, TD, R) * iW[k]
    rc.a[k], rc.b[k] = value(hk), value(cpk)
    num  += value(hk) * du[k]
    dnum += partial(hk) * du[k] + value(hk) * J[k, N + 1]
    den  += y[k] * value(cpk)
    dden += y[k] * partial(cpk)
  end
  rate = (rc.fh - num) / den
  du[N + 1] = rate
  J[N + 1, N + 1] = -(dnum + rate * dden) / den
  for m = 1:N
    s = zero(F)
    for k = 1:N
      s += rc.a[k] * J[k, m]
    end
    J[N + 1, m] = -(s + rate * rc.b[m]) / den
  end
  return J
end

quasiSteadyCount(rc::IsobaricReactor) = length(rc.a)

function stiffCreationDestruction!(q, d, rc::IsobaricReactor, y)
  N  = length(rc.a)
  iW = rc.gas.inverseW
  physicalIsobaricState(y, iW, N) || return (unphysicalRates!(q), unphysicalRates!(d))
  T  = y[N + 1]
  rho, _ = isobaricConcentrations!(rc.c, y, iW, rc.p0, T, N)
  speciesGibbs!(rc.a, rc.gas, T)
  creationDestructionRates!(view(q, 1:N), view(d, 1:N), rc.kin, T, rc.c, rc.a)
  invRho = one(T) / rho
  for k = 1:N
    scale = invRho / iW[k]
    q[k] *= scale
    d[k] *= scale
    if rc.fY !== nothing
      fk = rc.fY[k]
      if fk >= zero(T)
        q[k] += fk
      else
        d[k] -= fk
      end
    end
  end
  return q, d
end

function stiffClose!(y, rc::IsobaricReactor, y0)
  N   = length(rc.a)
  F   = eltype(y)
  tab = rc.gas.table
  iW  = rc.gas.inverseW
  R   = convert(F, MOLAR_GAS_CONSTANT)
  sY  = zero(F)
  h0  = zero(F)
  T0  = y0[N + 1]
  j0  = tableInterval(tab, T0)
  for k = 1:N
    sY += y[k]
    h0 += y0[k] * speciesMolarEnthalpy(TableColumn(tab.coefficients, k, j0), T0, tab.nine, R) * iW[k]
  end
  invS = one(F) / sY
  for k = 1:N
    y[k] *= invS
  end
  T = y[N + 1]
  for _ = 1:20
    j = tableInterval(tab, T)
    h, cp = zero(F), zero(F)
    for k = 1:N
      col = TableColumn(tab.coefficients, k, j)
      h  += y[k] * speciesMolarEnthalpy(col, T, tab.nine, R) * iW[k]
      cp += y[k] * speciesMolarCp(col, T, R) * iW[k]
    end
    dT = (h0 - h) / cp
    T += dT
    abs(dT) <= 4 * eps(F) * T && break
  end
  y[N + 1] = T
  return y
end

# Scratch per cell for isobaric reactor integration: stiff work + 3 species
# scratch vectors + state vector (N+1) + optional forcing vector (N).
isobaricReactionScratch(method::StiffMethod, N::Integer) =
  stiffScratch(method, N + 1) + 5 * N + 1

# Explicit chemical rate check for the optional hybrid bypass (skipTolerance > 0):
# evaluates pure chemical rates at (y[1:N], y[N+1]) without transport forcing.
# If the relative species and temperature changes over dt are both below
# skipTolerance (and the forcing temperature drift is moderate), advances y by
# one explicit step with exact transport forcing and returns true.
@inline function tryExplicitIsobaricStep!(y, rc::IsobaricReactor, step, skipTol)
  N  = length(rc.a)
  iW = rc.gas.inverseW
  physicalIsobaricState(y, iW, N) || return false
  T  = y[N + 1]
  rho, _ = isobaricConcentrations!(rc.c, y, iW, rc.p0, T, N)
  speciesGibbs!(rc.a, rc.gas, T)
  productionRates!(rc.b, rc.kin, T, rc.c, rc.a)
  tab = rc.gas.table
  j   = tableInterval(tab, T)
  R   = convert(typeof(T), MOLAR_GAS_CONSTANT)
  invRho = one(T) / rho
  num, den = zero(T), zero(T)
  maxRelY  = zero(T)
  floorY   = convert(typeof(T), 1e-8)
  for k = 1:N
    wk  = rc.b[k] * invRho / iW[k]
    rc.b[k] = wk
    rel = abs(step * wk) / max(abs(y[k]), floorY)
    rel > maxRelY && (maxRelY = rel)
    col = TableColumn(tab.coefficients, k, j)
    hk  = speciesMolarEnthalpy(col, T, tab.nine, R) * iW[k]
    cpk = speciesMolarCp(col, T, R) * iW[k]
    num += hk * wk
    den += y[k] * cpk
  end
  relTChem = abs(step * num) / (den * T)
  relTForc = abs(step * rc.fh) / (den * T)
  if maxRelY <= skipTol && relTChem <= skipTol && relTForc < convert(typeof(T), 0.05)
    for k = 1:N
      fk   = rc.fY === nothing ? zero(T) : rc.fY[k]
      y[k] = y[k] + step * (rc.b[k] + fk)
    end
    return true
  end
  return false
end

@inline makeIsobaricReactor(kin, gas, p0T, a, b, cc, fbuf, ::Nothing, fh, c) =
  IsobaricReactor(kin, gas, p0T, a, b, cc)
@inline function makeIsobaricReactor(kin, gas, p0T, a, b, cc, fbuf, fY::AbstractMatrix, fh, c)
  for k = 1 : length(a)
    fbuf[k] = fY[c, k]
  end
  fhc = fh === nothing ? zero(p0T) : fh[c]
  return IsobaricReactor(kin, gas, p0T, a, b, cc, fbuf, fhc)
end

# A reactor whose forcing a shared cell's column carries, from row 'off + 1':
# none, or its species' and its enthalpy's.
@inline rowIsobaricReactor(kin, gas, p0T, a, b, cc, fbuf, ::Nothing, rows, e, off) =
  IsobaricReactor(kin, gas, p0T, a, b, cc)
@inline function rowIsobaricReactor(kin, gas, p0T, a, b, cc, fbuf, ::AbstractMatrix, rows, e, off)
  for k = 1 : length(a)
    fbuf[k] = rows[off + k, e]
  end
  return IsobaricReactor(kin, gas, p0T, a, b, cc, fbuf, rows[off + length(a) + 1, e])
end

@inline forcingColumns(::Nothing, N) = 0
@inline forcingColumns(::AbstractMatrix, N) = N + 1

# One cell's isobaric reaction over 'step' from the first substep 'h0': the
# explicit bypass where 'sTol' allows it, else the stiff method. Returns the
# substep to start the next with, or the failure negated, and the substeps
# taken and rejected.
@inline function integrateIsobaric!(y, method, rc, step, h0, w, sTol)
  sTol > zero(sTol) && tryExplicitIsobaricStep!(y, rc, step, sTol) && return step, 0
  out = stiffIntegrate!(y, method, rc, step, h0, w)
  return (out.status == STIFF_DONE ? out.step : -oftype(step, out.status)), out.steps + out.rejected
end

# Integrate owned cells' chemistry as an isobaric reactor at thermodynamic
# pressure p0 over dt, starting from (Y0, T0) with optional transport forcing
# (fY, fh), writing final mass fractions into YOut. Collective failure input.
# 'cost' and 'sharing' are 'reactCells!''s: the substeps each cell took, and
# which rank integrates it, a shared cell carrying its forcing with its state.
function reactCellsIsobaric!(method::StiffMethod, kinetics::Kinetics, gas::IdealGasMixture{N},
                             p0::Real, YOut, Y0, T0, fY, fh, dt, substep, hostGrid, ws,
                             exec; skipTolerance::Real = 0.0, cost = nothing,
                             sharing::CellSharing = KeepCells()) where {N}
  M   = N + 1
  nc  = hostGrid.nCells
  ns  = stiffScratch(method, M)
  per = isobaricReactionScratch(method, N)
  T   = eltype(YOut)
  checkTolerance(method, T)
  step  = convert(T, dt)
  p0T   = convert(T, p0)
  sTol  = convert(T, skipTolerance)
  owned = ownedMask(hostGrid, exec)
  kin   = kinetics.table
  m     = mark!(ws)
  share = shareCells(sharing, hostGrid, cost)
  order = cellOrder(hostGrid, share, substep, exec, N)
  # The cells another rank integrates: each one's state, first substep and forcing.
  away = sendCells(share, hostGrid, ws, exec, M + 1 + forcingColumns(fY, N)) do rows, i, c
    for k = 1:N
      rows[k, i] = Y0[c, k]
    end
    rows[M, i] = T0[c]
    rows[M + 1, i] = substep[c] > 0 ? substep[c] : step
    if fY !== nothing
      for k = 1:N
        rows[M + 1 + k, i] = fY[c, k]
      end
      rows[M + N + 2, i] = fh === nothing ? zero(p0T) : fh[c]
    end
  end
  incoming = away.rows
  results  = alloc!(ws, N + 2, size(incoming, 2))
  nOwn    = length(order)
  n       = nOwn + size(incoming, 2)
  lay     = scratchLayout(exec)
  nch     = scratchChunks(exec, n, per, unusedLength(ws))
  scratch = chunkScratch!(ws, lay, per, nch)
  forEachChunk(exec, n, nch) do lo, hi, ichunk
    buf  = chunkSlice(scratch, lay, ichunk)
    w    = stiffWork(method, view(buf, 1:ns), M)
    a    = view(buf, ns + 1 : ns + N)
    b    = view(buf, ns + N + 1 : ns + 2 * N)
    cc   = view(buf, ns + 2 * N + 1 : ns + 3 * N)
    y    = view(buf, ns + 3 * N + 1 : ns + 3 * N + M)
    fbuf = view(buf, ns + 3 * N + M + 1 : ns + 4 * N + M)
    for idx = lo:hi
      if idx <= nOwn
        c = order[idx]
        owned[c] || continue
        for k = 1:N
          y[k] = Y0[c, k]
        end
        y[M] = T0[c]
        rc = makeIsobaricReactor(kin, gas, p0T, a, b, cc, fbuf, fY, fh, c)
        h, taken = integrateIsobaric!(y, method, rc, step, substep[c] > 0 ? substep[c] : step, w, sTol)
        substep[c] = h
        cost === nothing || (cost[c] = taken)
        for k = 1:N
          YOut[c, k] = y[k]
        end
      else
        e = idx - nOwn
        for k = 1:M
          y[k] = incoming[k, e]
        end
        rc = rowIsobaricReactor(kin, gas, p0T, a, b, cc, fbuf, fY, incoming, e, M + 1)
        h, taken = integrateIsobaric!(y, method, rc, step, incoming[M + 1, e], w, sTol)
        for k = 1:N
          results[k, e] = y[k]
        end
        results[N + 1, e] = h
        results[N + 2, e] = taken
      end
    end
  end
  # The cells another rank integrated, their results back in their own.
  returnCells(away, hostGrid, ws, exec, results) do rows, i, c
    for k = 1:N
      YOut[c, k] = rows[k, i]
    end
    substep[c] = rows[N + 1, i]
    cost === nothing || (cost[c] = rows[N + 2, i])
  end
  release!(ws, m)
  return reduceChunks(mergeFailure, SolverFailure(), exec, nc) do lo, hi, _
    f = SolverFailure()
    for c = lo:hi
      owned[c] && substep[c] < 0 && (f = recordFailure(f, CHEMISTRY_NOT_INTEGRATED, c, -substep[c]))
    end
    f
  end
end
