"""
    CENO(; fallback = BarthJespersen(), stencil = WideNeighbours(), cutoff = 4000)

Central essentially non-oscillatory reconstruction [IvanGroth2014](@cite) on
every mesh in 2D and 3D: in each cell the quadratic, fitted in least squares to
the averages of the cells `stencil` names, that keeps the cell's average, taken
where Ivan and Groth's smoothness indicator reaches `cutoff` for every variable
and every face state it extrapolates is usable, and the `fallback`'s limited
slope elsewhere. A cell beside a condition and a cut cell take the fallback.
With one flux a face it is second order at a smaller error; with
`GaussPoints()`, third. It runs under `SSPRK3`, `SSPRK2` or `MUSCLMidpoint`,
not `MUSCLHancock`, and is refused in 1D.
"""
struct CENO{L<:MultiDLimiter,K<:StencilKind} <: QuadraticReconstruction
  fallback :: L
  stencil  :: K
  cutoff   :: Float64
end

function CENO(; fallback::MultiDLimiter = BarthJespersen(), stencil::StencilKind = WideNeighbours(),
              cutoff::Real = 4000.0)
  cutoff > 0 || error("CENO: the smoothness cutoff must be positive, not ", cutoff, ".")
  return CENO(fallback, stencil, Float64(cutoff))
end

# One cell's fit and switch. The smoothness indicator is Ivan and Groth's,
# 'alpha / (1 - alpha) (N - K)/(K - 1)', alpha the share of the stencil's
# variation about its mean the fit accounts for, N the cells and K the
# coefficients with the mean.
@inline function quadraticCell!(slope, hess, ceno::CENO, grid, W::AbstractMatrix{T}, moment, c, rv,
                                physics, ::Val{D}, ::Val{NM}, ::Val{K}, ::Val{NV}) where {T,D,NM,K,NV}
  kind   = ceno.stencil
  cutoff = convert(T, ceno.cutoff)
  x_c, M_c, invl = fitFrame(grid, moment, c, Val(D), Val(NM))
  invl > zero(T) || return
  A, m, cut = fitMatrix(grid, moment, x_c, M_c, c, kind, invl, Val(D), Val(NM), Val(K))
  (cut || m <= K) && return
  L, ok = choleskyFactor(A, Val(K))
  ok || return

  # Every variable's right-hand side and the stencil's mean; a name a closure
  # reads is assigned once.
  bsum, wsum = quadraticSums(grid, W, moment, x_c, M_c, c, kind, invl, Val(D), Val(NM), Val(K), Val(NV))
  mean = wsum / (m + 1)
  x = ntuple(v -> choleskySolve(L, SmallVec(j -> bsum[(v-1)*K + j], Val(K)), Val(K)), Val(NV))

  res, tot = cenoResiduals(grid, W, moment, x_c, M_c, c, kind, invl, x, mean, Val(D), Val(NM), Val(K),
                           Val(NV))

  # The cell keeps the fit if every variable's is smooth, one decision for the
  # cell: decided variable by variable, the switch's branches differed between
  # mirrored cells by round-off near a Mach 6 bow shock, which never settled
  # and lost its symmetry. And only if every face state it then extrapolates
  # is usable: a shock smeared over two or three cells can look smooth, and the
  # quadratic's overshoot at its upstream face took the stream's pressure below
  # zero.
  dof = convert(T, m - K) / K
  all(ntuple(v -> smoothFit(res[v], tot[v], dof, cutoff), Val(NV))) || return
  g = ntuple(v -> SmallVec(d -> x[v][d] * invl, Val(D)), Val(NV))
  h = ntuple(v -> SmallVec(k -> x[v][D + k] * invl * invl, Val(NM)), Val(NV))
  writeQuadratic!(slope, hess, grid, W, x_c, M_c, c, g, h, rv, physics, Val(D), Val(NM), Val(NV))
  return
end

# Every variable's residual of the fit over the stencil, and the stencil's
# variation about its mean.
@inline function cenoResiduals(grid, W::AbstractMatrix{T}, moment, x_c, M_c, c, kind, invl, x, mean,
                               ::Val{D}, ::Val{NM}, ::Val{K}, ::Val{NV}) where {T,D,NM,K,NV}
  res = SmallVec(v -> zero(T), Val(NV))
  tot = SmallVec(v -> (W[c, v] - mean[v]) * (W[c, v] - mean[v]), Val(NV))
  for cc in stencil(grid, c, kind)
    hasRealState(grid, cc) || continue
    a = quadraticRow(grid, moment, x_c, M_c, cc, invl, Val(D), Val(NM), Val(K))
    r = SmallVec(v -> (W[cc, v] - W[c, v]) - dot(a, x[v]), Val(NV))
    res = res + SmallVec(v -> r[v] * r[v], Val(NV))
    tot = tot + SmallVec(v -> (W[cc, v] - mean[v]) * (W[cc, v] - mean[v]), Val(NV))
  end
  return res, tot
end

# Whether a fit is smooth: a stencil with no variation is, and otherwise the
# indicator reaches the cutoff.
@inline function smoothFit(res::T, tot::T, dof, cutoff) where {T}
  tot > zero(T) || return true
  alpha = 1 - res / tot
  return alpha / max(1 - alpha, eps(T)) * dof >= cutoff
end
