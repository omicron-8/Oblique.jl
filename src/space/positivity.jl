# A positivity-preserving limiter on the face fluxes (Hu, Adams & Shu
# 2013): each face flux pulled toward Rusanov's first-order flux between its
# two cells' states, by the least that keeps every cell's update at a positive
# density and pressure, and a mixture's partial densities non-negative. A
# cell's update is the mean of its faces' shares,
# u -+ dt (sum_g A_g / V) F_f weighted by A_f / sum_g A_g, and Rusanov's flux keeps
# each share admissible for a step that moves no wave across the cell; so a
# face limited against both its cells' shares keeps both updates admissible,
# with no reduction and every face written apart. The cells' states are those
# the stage's update is applied to, not the face states the flux was formed
# from, so it works with any reconstruction and flux. A face that needs no
# limiting keeps its flux bit for bit. Sources, state redistribution, a duct's
# wall and the transport term act outside the shares.
abstract type PositivityLimit end

"""
    NoPositivityLimit()

No limit on the face fluxes: the default.
"""
struct NoPositivityLimit <: PositivityLimit end

"""
    PositivityLimiter()

Hu, Adams and Shu's positivity-preserving limiter [HuAdamsShu2013](@cite): each
face flux pulled toward Rusanov's first-order flux between its two cells'
states, by the least that keeps both cells' updates at a positive density and
pressure, and a mixture's every partial density non-negative, the floors a
small fraction of each cell's own. It works with any
reconstruction and flux, on every mesh; a face that needs nothing keeps its
flux bit for bit. It holds under the strong-stability-preserving schemes at a
CFL number to about 0.5, not under `LSRK3` and `LSRK4`. Sources, state
redistribution, a duct's wall and the transport terms act outside it.
`Richtmyer` and Burgers' equation refuse it.
"""
struct PositivityLimiter <: PositivityLimit end

# How far the limiter reads: a cell across a face from an owned one needs its
# whole face list.
positivityReach(::NoPositivityLimit) = 0
positivityReach(::PositivityLimiter) = 2

# Why a physics cannot take the limiter, or nothing.
positivityRefusal(::NoPositivityLimit, physics) = nothing
positivityRefusal(::PositivityLimiter, physics) =
  positivityStated(physics) ? nothing :
  "$(nameof(typeof(physics))) states no density and pressure for the positivity limiter " *
  "to keep positive."

# A restart names the limiter only where there is one, so a file written before
# the choice names its equation as it did.
positivitySignature(::NoPositivityLimit) = ()
positivitySignature(p::PositivityLimit) = ("positivity " * stableName(p),)

limitPositivity!(::NoPositivityLimit, F_f, grid, U, problem, dt, ws, exec) = nothing

function limitPositivity!(::PositivityLimiter, F_f, hostGrid, U::AbstractMatrix{T}, problem, dt, ws,
                          exec) where {T}
  physics = problem.physics
  grid    = gridView(hostGrid, exec)
  m       = mark!(ws)
  share   = alloc!(ws, hostGrid.nCells)
  step    = convert(T, dt)

  # Each cell's dt sum_f A_f / V; a periodic image's is its cell's, so the two
  # faces of a periodic seam are limited alike.
  forEachCell(exec, 1 : hostGrid.nCells) do c
    image = periodicImage(grid, c)
    cell  = image == 0 ? c : image
    if isNotGhost(grid, cell)
      a = zero(T)
      for i = 1 : nCellFaces(grid, cell)
        f, _ = cellFace(grid, cell, i)
        a += convert(T, faceArea(grid, f))
      end
      share[c] = step * a / convert(T, cellVolume(grid, cell))
    else
      share[c] = zero(T)
    end
  end

  # L loses the face's flux and R gains it. A face whose shares keep their floors
  # needs no first-order flux.
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    aL, aR = hasRealState(grid, cL), hasRealState(grid, cR)
    F      = loadState(F_f, f, physics)
    uL, uR = loadState(U, cL, physics), loadState(U, cR, physics)
    keepsL = !aL || aboveFloors(physics, uL - share[cL] * F, positivityFloors(physics, uL)...)
    keepsR = !aR || aboveFloors(physics, uR + share[cR] * F, positivityFloors(physics, uR)...)
    if !(keepsL && keepsR)
      Flo   = fluxBetweenCells(rotation(physics), physics, RusanovFlux(), grid, f, U, cL, cR, dt)
      theta = one(T)
      aL && (theta = min(theta, positivityFactor(physics, uL, -share[cL], F, Flo)))
      aR && (theta = min(theta, positivityFactor(physics, uR, share[cR], F, Flo)))
      theta < 1 && storeState!(F_f, f, Flo + theta * (F - Flo))
    end
  end
  release!(ws, m)
  return
end

# A share's floors are a fraction sqrt(eps) of its cell's own density and
# pressure, so the data's units do not decide them and they stand above the
# rounding of the pressure in 'Float32'. The density is tested first: a
# pressure read from a negative density means nothing.
@inline function positivityFloors(physics, u::SmallVec{N,T}) where {N,T}
  margin = sqrt(eps(T))
  return margin * boundedDensity(physics, u), margin * boundedPressure(physics, u),
         partialFloors(boundedPartials(physics, u), margin)
end

@inline partialFloors(::Nothing, margin) = nothing
@inline partialFloors(q::SmallVec, margin) = margin * q

# The partial densities are tested before the pressure, which a state holding
# a negative one does not define.
@inline aboveFloors(physics, q, floorRho, floorP, floorS) =
  boundedDensity(physics, q) >= floorRho && partialsAbove(boundedPartials(physics, q), floorS) &&
  boundedPressure(physics, q) >= floorP
@inline positiveShare(physics, q) =
  boundedDensity(physics, q) > 0 && partialsAbove(boundedPartials(physics, q), nothing) &&
  boundedPressure(physics, q) > 0

@inline partialsAbove(::Nothing, floor) = true
@inline function partialsAbove(q::SmallVec{M,T}, floor) where {M,T}
  for k = 1 : M
    q[k] >= (floor === nothing ? zero(T) : floor[k]) || return false
  end
  return true
end

# Each partial density is linear in theta, as the density is: the least theta
# over those whose share would fall below its floor.
@inline partialsFactor(theta, ::Nothing, ::Nothing, ::Nothing) = theta
@inline function partialsFactor(theta::T, lo::SmallVec{M}, hi::SmallVec{M}, floor::SmallVec{M}) where {T,M}
  for k = 1 : M
    hi[k] >= floor[k] && continue
    theta = min(theta, max(zero(T), (lo[k] - floor[k]) / (lo[k] - hi[k])))
  end
  return theta
end

# The largest theta in [0, 1] for which a cell's share u + s (Flo + theta (F - Flo))
# keeps its floors. The density and a mixture's partial densities are linear in
# theta and the pressure concave, so each bound is where the line from the
# first-order share crosses it, the pressure's taken along the line the
# densities' leaves. Where the pressure is
# not concave and the line misses its bound, the factor is 0. A first-order
# share below the floors, which a step too long for Rusanov's flux gives, keeps
# the flux whose share is positive, if either is.
@inline function positivityFactor(physics, u::SmallVec{N,T}, s, F, Flo) where {N,T}
  lo = u + s * Flo
  hi = u + s * F
  floorRho, floorP, floorS = positivityFloors(physics, u)
  aboveFloors(physics, lo, floorRho, floorP, floorS) || return positiveShare(physics, hi) ? one(T) : zero(T)
  rlo = boundedDensity(physics, lo)
  rhi = boundedDensity(physics, hi)
  thetaRho = rhi >= floorRho ? one(T) : (rlo - floorRho) / (rlo - rhi)
  thetaRho = partialsFactor(thetaRho, boundedPartials(physics, lo), boundedPartials(physics, hi), floorS)
  plo   = boundedPressure(physics, lo)
  pmid  = boundedPressure(physics, lo + thetaRho * (hi - lo))
  theta = pmid >= floorP ? thetaRho : thetaRho * (plo - floorP) / (plo - pmid)
  return positiveShare(physics, lo + theta * (hi - lo)) ? theta : zero(T)
end
