"""
    CWENOZ(; fallback = BarthJespersen(), stencil = WideNeighbours(), centralWeight = 0.85,
           power = 1)

Central WENO-Z on every mesh in 2D and 3D [LevyPuppoRusso1999](@cite)
[SempliceCocoRusso2016](@cite) [CraveroSempliceVisconti2019](@cite): in each
cell CENO's quadratic blended, variable by variable, with linear fits on each
quadrant, or octant in 3D, about the cell, by nonlinear weights, the quadratic's
linear weight `centralWeight`. Where the field is smooth the weights are near
the linear ones and the blend near the quadratic; across a discontinuity the
fits that do not cross it take the weight. Every polynomial keeps the cell's
average, and a cell whose fits fail keeps the `fallback`'s slope, as CENO's
does. `power`, 1 or 2, is the weights': the first keeps a barely resolved
smooth field nearer the quadratic, the second a front sharper. It takes CENO's
refusals; PISO's convection takes it as `WENOUpwind(CWENOZ())`.
"""
struct CWENOZ{L<:MultiDLimiter,K<:StencilKind} <: QuadraticReconstruction
  fallback      :: L
  stencil       :: K
  centralWeight :: Float64
  power         :: Int
end

function CWENOZ(; fallback::MultiDLimiter = BarthJespersen(), stencil::StencilKind = WideNeighbours(),
                centralWeight::Real = 0.85, power::Integer = 1)
  0 < centralWeight < 1 ||
    error("CWENOZ: the quadratic's linear weight lies in (0, 1), not ", centralWeight, ".")
  power in (1, 2) || error("CWENOZ: the weights' power is 1 or 2, not ", power, ".")
  return CWENOZ(fallback, stencil, Float64(centralWeight), Int(power))
end

# The quadrants or octants about a cell's centroid. A neighbour belongs to
# every sector it reaches into, its extent along each axis the half width
# 'sqrt(3 M_aa)' of its moments (Semplice, Coco & Russo): a coarse neighbour
# beside a refined cell reaches into both sectors on its side, and on the box a
# cell along an axis into the two sectors it borders. A neighbour that reaches
# the plane through the centroid to within 1e-6 of the cell's length reaches it.
@inline sectorCount(::Val{2}) = Val(4)
@inline sectorCount(::Val{3}) = Val(8)
const SECTOR_REACH = 1.0e-6

@inline function inSector(s, a::SmallVec{D,T}, e::SmallVec{D,T}) where {D,T}
  reach = -convert(T, SECTOR_REACH)
  return all(ntuple(i -> (iszero(((s - 1) >> (i - 1)) & 1) ? a[i] : -a[i]) + e[i] > reach, Val(D)))
end

# One cell's blend.
@inline function quadraticCell!(slope, hess, rec::CWENOZ, grid, W::AbstractMatrix{T}, moment, c, rv,
                                physics, ::Val{D}, ::Val{NM}, ::Val{K}, ::Val{NV}) where {T,D,NM,K,NV}
  kind = rec.stencil
  x_c, M_c, invl = fitFrame(grid, moment, c, Val(D), Val(NM))
  invl > zero(T) || return
  A, m, cut = fitMatrix(grid, moment, x_c, M_c, c, kind, invl, Val(D), Val(NM), Val(K))
  (cut || m <= K) && return
  L, ok = choleskyFactor(A, Val(K))
  ok || return
  bsum, _ = quadraticSums(grid, W, moment, x_c, M_c, c, kind, invl, Val(D), Val(NM), Val(K), Val(NV))
  x = ntuple(v -> choleskySolve(L, SmallVec(j -> bsum[(v-1)*K + j], Val(K)), Val(K)), Val(NV))

  VS = sectorCount(Val(D))
  As, bs, counts, wmax = sectorSums(grid, W, moment, x_c, c, kind, invl, Val(D), Val(NV), VS)
  fits = ntuple(s -> sectorFit(As, bs, counts, s, Val(D), Val(NV)), VS)
  active = sum(ntuple(s -> fits[s][1] ? 1 : 0, VS))
  active > 0 || return

  Ms = M_c * (invl * invl)
  d0 = convert(T, rec.centralWeight)
  dk = (1 - d0) / active
  p    = rec.power
  blend = ntuple(v -> cwenozBlend(x[v], fits, v, Ms, d0, dk, active, wmax[v], p, Val(D), Val(NM), VS), Val(NV))
  g = ntuple(v -> blend[v][1] * invl, Val(NV))
  h = ntuple(v -> blend[v][2] * (invl * invl), Val(NV))
  writeQuadratic!(slope, hess, grid, W, x_c, M_c, c, g, h, rv, physics, Val(D), Val(NM), Val(NV))
  return
end

# Every sector's normal equations for its linear fit, its D x D matrix at
# '(s-1) D^2' and its right-hand sides at '(s-1) D NV + (v-1) D', in units of
# the cell's length; how many neighbours each holds; and each variable's
# largest magnitude over the stencil and the cell.
@inline function sectorSums(grid, W::AbstractMatrix{T}, moment, x_c, c, kind, invl, ::Val{D}, ::Val{NV},
                            ::Val{NS}) where {T,D,NV,NS}
  DD, DV = D * D, D * NV
  A    = SmallVec(k -> zero(T), Val(NS * DD))
  b    = SmallVec(k -> zero(T), Val(NS * DV))
  n    = SmallVec(s -> 0, Val(NS))
  wmax = SmallVec(v -> abs(W[c, v]), Val(NV))
  for cc in stencil(grid, c, kind)
    hasRealState(grid, cc) || continue
    a = convert(SmallVec{D,T}, valueLocation(grid, cc) - x_c) * invl
    e = SmallVec(i -> sqrt(3 * moment[cc, i]) * invl, Val(D))
    member = SmallVec(s -> inSector(s, a, e) ? one(T) : zero(T), Val(NS))
    A = A + SmallVec(k -> member[(k-1)÷DD + 1] * a[((k-1)%DD)÷D + 1] * a[(k-1)%D + 1], Val(NS * DD))
    b = b + SmallVec(k -> member[(k-1)÷DV + 1] * a[(k-1)%D + 1] *
                          (W[cc, ((k-1)%DV)÷D + 1] - W[c, ((k-1)%DV)÷D + 1]), Val(NS * DV))
    n = n + SmallVec(s -> member[s] > zero(T) ? 1 : 0, Val(NS))
    wmax = largerOf(wmax, SmallVec(v -> abs(W[cc, v]), Val(NV)))
  end
  return A, b, n, wmax
end

@inline largerOf(a::SmallVec{N}, b::SmallVec{N}) where {N} = SmallVec(i -> max(a[i], b[i]), Val(N))

# Sector s's linear fit: whether it holds D neighbours spanning D directions,
# and each variable's gradient, in units of the cell's length.
@inline function sectorFit(A::SmallVec{NA,T}, b, n, s, ::Val{D}, ::Val{NV}) where {NA,T,D,NV}
  DD, DV = D * D, D * NV
  L, factored = choleskyFactor(SmallVec(k -> A[(s-1)*DD + k], Val(DD)), Val(D))
  ok = factored && n[s] >= D
  G = ntuple(v -> ok ? choleskySolve(L, SmallVec(i -> b[(s-1)*DV + (v-1)*D + i], Val(D)), Val(D)) :
                       SmallVec(i -> zero(T), Val(D)), Val(NV))
  return ok, G
end

# One variable's blend, in units of the cell's length: its gradient and
# Hessian. The smoothness indicators are Jiang and Shu's, each derivative's
# mean square over the cell times the length to its order: '|g|^2' for a linear
# fit, and for the quadratic '|g|^2 + tr(H M H) + sum H_ab^2', each entry of H
# once. The global indicator is Cravero, Semplice and Visconti's,
# 'tau = |sum I_k - n I_opt|', of fourth order in the cell's length on the box,
# where the sectors' third-order terms cancel. The weights are
# 'd_k (1 + (tau/(I_k + eps))^p)'. The first power, the least they allow and
# the default, holds the isentropic vortex's error at 32 cells a side 18% below
# Barth and Jespersen's, where the square, the paper's, leaves it 28% above,
# the weights leaving the quadratic where the vortex is barely resolved; the
# square holds a dye's front within 1.5e-4 of its bounds, where the first power
# lets it overshoot by 1%. The small constant is the box WENO's, 1e-6 times the
# square of the stencil's largest value, with a floor that keeps the weights
# finite in 'Float32': Cravero et al.'s, proportional to the square of the
# cell's length, keeps the weights linear at a smooth field's critical points,
# but needs a length to compare the cell with, and softens a front as the first
# power does.
@inline function cwenozBlend(x::SmallVec{K,T}, fits, v, Ms, d0, dk, active, wmax, p, ::Val{D}, ::Val{NM},
                             ::Val{NS}) where {K,T,D,NM,NS}
  Gopt = SmallVec(d -> x[d], Val(D))
  Hopt = SmallVec(k -> x[D + k], Val(NM))
  Iopt = dot(Gopt, Gopt) + hessianMomentTrace(Hopt, Ms, Val(D)) + dot(Hopt, Hopt)
  Ik   = ntuple(s -> fits[s][1] ? dot(fits[s][2][v], fits[s][2][v]) : zero(T), Val(NS))
  tau  = abs(sum(Ik) - active * Iopt)
  eps  = convert(T, 1.0e-6) * wmax * wmax + convert(T, 1000) * sqrt(floatmin(T))
  a0   = d0 * (1 + weightPower(tau / (Iopt + eps), p))
  ak   = ntuple(s -> fits[s][1] ? dk * (1 + weightPower(tau / (Ik[s] + eps), p)) : zero(T), Val(NS))
  total = a0 + sum(ak)
  w0   = a0 / total
  G    = (w0 / d0) * Gopt +
         sum(ntuple(s -> (fits[s][1] ? ak[s] / total - w0 * dk / d0 : zero(T)) * fits[s][2][v], Val(NS)))
  return G, (w0 / d0) * Hopt
end

@inline weightPower(r, p) = p == 1 ? r : r * r

# 'tr(H M H)' of two symmetric matrices held as their independent entries.
@inline function hessianMomentTrace(H::SmallVec{NM,T}, M::SmallVec{NM,T}, ::Val{D}) where {NM,T,D}
  t = zero(T)
  for a = 1 : D, b = 1 : D
    hm = zero(T)
    for e = 1 : D
      hm += H[momentIndex(a, e, Val(D))] * M[momentIndex(e, b, Val(D))]
    end
    t += hm * H[momentIndex(b, a, Val(D))]
  end
  return t
end
