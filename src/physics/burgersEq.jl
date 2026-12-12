# Burgers' equation in D dimensions, u_t + div(u^2/2 * b) = 0, for a fixed
# direction 'b'. It is written against the pointwise contract alone: the grids,
# the halo, the cut cells, the regrid, the restart and the backends are the
# finite-volume code every physics shares.

"""
    Burgers(; direction)

The inviscid Burgers equation along a fixed direction `b`,
`du/dt + div(b u²/2) = 0`, in as many dimensions as `b` has. `U` has one
column. Its fluxes are `GodunovFlux()`, `RusanovFlux()` and
`CentralUpwindFlux()`. Its file states what a physics must and nothing else:
the worked example of adding one.
"""
struct Burgers{D}
  direction :: SmallVec{D,Float64}
end

Burgers(; direction) = Burgers{length(direction)}(SmallVec(Tuple(Float64.(direction))))

# One conserved variable, which is also the one primitive.
@inline nVars(::Burgers)  = 1
@inline nPrims(::Burgers) = 1
@inline primitives(::Burgers, u::SmallVec) = u

# The flux has a fixed direction, so it is not rotationally invariant: it is
# taken in the global frame and receives the face normal.
@inline rotation(::Burgers) = GlobalFrame()

"""
    GodunovFlux()

Godunov's flux for Burgers' equation, the flux of the exact solution at the
face: the least of the flux over `[u_L, u_R]` when `u_L <= u_R`, the largest
over `[u_R, u_L]` otherwise.
"""
struct GodunovFlux <: FluxScheme end

# The direction meets the face normal, which is the mesh's and Float64, and the
# product is taken in the state's float type.
@inline function numericalFlux(::GodunovFlux, physics::Burgers, uL, vL, uR, vR, aux, n)
  a  = convert(eltype(uL), dot(physics.direction, n))
  z  = zero(a)
  qL = a / 2 * uL[1]^2
  qR = a / 2 * uR[1]^2
  if uL[1] <= uR[1]
    q = uL[1] <= z <= uR[1] ? min(qL, qR, z) : min(qL, qR)
  else
    q = uR[1] <= z <= uL[1] ? max(qL, qR, z) : max(qL, qR)
  end
  return SmallVec((q,))
end

# The flux through a face of normal n and its one wave speed, (b.n) u, which
# Rusanov's flux and the central-upwind flux read ('space/centralFluxes.jl').
@inline function physicalFlux(physics::Burgers, u::SmallVec, v::SmallVec, n)
  a = convert(eltype(u), dot(physics.direction, n))
  return SmallVec((a / 2 * u[1]^2,))
end

@inline function waveSpeeds(physics::Burgers, u::SmallVec, v::SmallVec, n)
  s = convert(eltype(u), dot(physics.direction, n)) * u[1]
  return (s, s)
end

# The CFL condition: the characteristic speed is u (b.n) along each face's normal,
# summed over a cell's faces ('cellConvectiveStep').
function getTimeStep(physics::Burgers, U, V, grid, mask, cfl, exec)
  init = (floatmax(eltype(U)), SolverFailure())
  dt, fail = reduceChunks((a, b) -> (min(a[1], b[1]), mergeFailure(a[2], b[2])), init,
                          exec, size(U, 1)) do lo, hi, _
    ts = floatmax(eltype(U))
    fl = SolverFailure()
    for c = lo:hi
      mask[c] || continue
      u = U[c, 1]
      if !isfinite(u)
        fl = recordFailure(fl, NONFINITE_STATE, c, u)
        continue
      end
      ts = min(ts, cellConvectiveStep(physics, grid, c, loadState(U, c, physics)))
    end
    return (ts, fl)
  end
  return cfl * dt, fail
end

equationSignature(problem::Problem{<:Burgers{D},<:FiniteVolume}, scheme, ::Type{T},
                  dim) where {D,T} = join((
  "Burgers", "dim $D", "float $T",
  "FiniteVolume", "flux " * stableName(problem.space.flux),
  "reconstruct " * stableName(problem.space.reconstructVars),
  "limiter " * stableName(problem.space.reconstruction),
  "gradient " * stableName(problem.space.gradient),
  "faceGradient " * stableName(problem.space.faceGradient),
  boundarySignature(problem.space.boundary)...,
  quadratureSignature(problem.space.faceQuadrature)...,
  "march " * stableName(scheme)), "; ")

equationSignature(problem::Problem{<:Burgers{D},<:PointValueFD}, scheme, ::Type{T},
                  dim) where {D,T} = join((
  "Burgers", "dim $D", "float $T", spaceSignature(problem.space)...,
  "march " * stableName(scheme)), "; ")
