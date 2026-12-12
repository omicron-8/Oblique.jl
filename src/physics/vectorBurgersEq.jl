# The vector Burgers equation in D dimensions, u_t + (u.grad)u = 0, for a
# velocity that is a gradient, u = grad(phi). For such a field (u.grad)u is
# grad(|u|^2/2), so each component obeys a conservation law,
#     u_t + div(|u|^2/2 I) = 0,
# whose flux through a face of normal n is |u|^2/2 n. The curl of u is constant
# in time, so a field that starts curl-free stays so, and the solution the
# vanishing-viscosity limit picks is the gradient of the viscosity solution of
# phi_t + |grad(phi)|^2/2 = 0, which the Hopf-Lax formula gives, shocks
# included. Like 'Burgers' it states the pointwise contract alone; unlike it,
# its flux is rotationally invariant.

"""
    VectorBurgers(; dim)

The vector Burgers equation `du/dt + (u . grad) u = 0` for a velocity that is a
gradient, which makes each component a conservation law with the flux `|u|²/2`
along its own axis; a velocity that starts as a gradient stays one. `U` has
`dim` columns, the velocity. Its flux is `RusanovFlux()`.
"""
struct VectorBurgers{D} end

VectorBurgers(; dim) = VectorBurgers{dim}()

# The velocity is both the conserved and the primitive vector.
@inline nVars(::VectorBurgers{D}) where {D}  = D
@inline nPrims(::VectorBurgers{D}) where {D} = D
@inline primitives(::VectorBurgers, u::SmallVec) = u
@inline layout(::VectorBurgers{D}) where {D} = (nv = D, np = D, iu = 1:D)

# The velocity is the state's one vector, and the flux is taken in the face
# frame, whose first axis is the face normal.
@inline rotation(::VectorBurgers) = RotatedFrame()
@inline toFaceFrame(frame, ::VectorBurgers, u::SmallVec)   = toFrame(frame, u)
@inline fromFaceFrame(frame, ::VectorBurgers, u::SmallVec) = fromFrame(frame, u)

# In the face frame the flux is |u|^2/2 along the normal and nothing along the
# tangents. Its Jacobian has the eigenvalue u_n, which carries the normal
# component, and 0, D - 1 times, which leaves the tangential ones in place:
# those are the curl's waves. Rusanov's flux ('space/centralFluxes.jl') damps
# every component at the largest normal speed, so a tangential jump a shock
# leaves behind is damped wherever the flow crosses it. An upwind flux leaves it
# standing, and grid-scale curl then accumulates wherever the shocks have passed.
@inline function physicalFlux(::VectorBurgers{D}, u::SmallVec, v::SmallVec) where {D}
  z = zero(eltype(u))
  q = sum(ntuple(i -> u[i]^2, Val(D))) / 2
  return SmallVec(i -> i == 1 ? q : z, Val(D))
end

@inline waveSpeeds(::VectorBurgers, u::SmallVec, v::SmallVec) =
  (min(u[1], zero(u[1])), max(u[1], zero(u[1])))

# The CFL condition: the fastest wave along a face's normal moves at |u.n|,
# summed over a cell's faces ('cellConvectiveStep').
function getTimeStep(physics::VectorBurgers{D}, U, V, grid, mask, cfl, exec) where {D}
  init = (floatmax(eltype(U)), SolverFailure())
  dt, fail = reduceChunks((a, b) -> (min(a[1], b[1]), mergeFailure(a[2], b[2])), init,
                          exec, size(U, 1)) do lo, hi, _
    ts = floatmax(eltype(U))
    fl = SolverFailure()
    for c = lo:hi
      mask[c] || continue
      speed2 = sum(ntuple(i -> U[c, i]^2, Val(D)))
      if !isfinite(speed2)
        fl = recordFailure(fl, NONFINITE_STATE, c, speed2)
        continue
      end
      ts = min(ts, cellConvectiveStep(physics, grid, c, loadState(U, c, physics)))
    end
    return (ts, fl)
  end
  return cfl * dt, fail
end

equationSignature(problem::Problem{<:VectorBurgers{D},<:FiniteVolume}, scheme, ::Type{T},
                  dim) where {D,T} = join((
  "VectorBurgers", "dim $D", "float $T",
  "FiniteVolume", "flux " * stableName(problem.space.flux),
  "reconstruct " * stableName(problem.space.reconstructVars),
  "limiter " * stableName(problem.space.reconstruction),
  "gradient " * stableName(problem.space.gradient),
  "faceGradient " * stableName(problem.space.faceGradient),
  boundarySignature(problem.space.boundary)...,
  quadratureSignature(problem.space.faceQuadrature)...,
  "march " * stableName(scheme)), "; ")

equationSignature(problem::Problem{<:VectorBurgers{D},<:PointValueFD}, scheme, ::Type{T},
                  dim) where {D,T} = join((
  "VectorBurgers", "dim $D", "float $T", spaceSignature(problem.space)...,
  "march " * stableName(scheme)), "; ")
