# Compressible flow in 1, 2 and 3 dimensions

"""
    NavierStokes(; dim, thermo, transport, nScalars, passiveScalars = 0,
                 source = NoSource())

The compressible Navier-Stokes equations in `dim` dimensions for the gas
`thermo`, with the transport model `transport`, `nScalars` composition scalars
the gas reads, by default its species for an `IdealGasMixture`, which refuses
another count, and none for any other gas, `passiveScalars` scalars only the
flow carries, and the source
`source`. The fluxes and the reconstruction carry every scalar alike; the gas,
the composition's bounds and the reaction read the composition alone. A
transport model needs a corrected face gradient. `layout(physics)` names the
columns of the state.
"""
struct NavierStokes{D,NS,NZ,TM<:ThermoModel,SM<:SourceModel,TR<:TransportModel}
  thermo    :: TM
  source    :: SM
  transport :: TR
end

launchConverted!(NavierStokes)

NavierStokes{D,NS,NZ}(thermo::ThermoModel, source::SourceModel,
                      transport::TransportModel) where {D,NS,NZ} =
  NavierStokes{D,NS,NZ,typeof(thermo),typeof(source),typeof(transport)}(thermo, source,
                                                                        transport)

# 'nScalars' is the composition, 'passiveScalars' the scalars after it, and a
# subgrid model's own scalars follow them. The transport model has no default: a
# flow without one is built by 'Euler'.
function NavierStokes(; dim::Integer, thermo::ThermoModel, nScalars = nothing,
                      passiveScalars::Integer = 0, source::SourceModel = NoSource(),
                      transport::TransportModel)
  species = gasComposition(thermo)
  species === nothing || nScalars === nothing || nScalars == species ||
    error("NavierStokes: the gas has ", species, " species, so nScalars is ", species, ", not ",
          nScalars, ".")
  nScalars = nScalars === nothing ? something(species, 0) : nScalars
  nScalars >= 0 && passiveScalars >= 0 ||
    error("nScalars and passiveScalars count scalars, so neither can be negative.")
  NK = nModelScalars(subgridModel(transport))
  D, NS, NZ = Int(dim), Int(nScalars + passiveScalars + NK), Int(passiveScalars)
  return NavierStokes{D,NS,NZ}(thermo, source, transport)
end

"""
    Euler(; dim, thermo, nScalars, passiveScalars = 0, source = NoSource())

The compressible Euler equations: `NavierStokes` with `transport = Inviscid()`.
"""
Euler(; dim::Integer, thermo::ThermoModel, nScalars = nothing, passiveScalars::Integer = 0,
      source::SourceModel = NoSource()) =
  NavierStokes(; dim, thermo, nScalars, passiveScalars, source, transport = Inviscid())

withFloatType(::Type{T}, e::NavierStokes{D,NS,NZ}) where {T,D,NS,NZ} =
  NavierStokes{D,NS,NZ}(withFloatType(T, e.thermo), withFloatType(T, e.source),
                        withFloatType(T, e.transport))

withStorage(like, e::NavierStokes{D,NS,NZ}) where {D,NS,NZ} =
  NavierStokes{D,NS,NZ}(withStorage(like, e.thermo), withStorage(like, e.source),
                        withStorage(like, e.transport))

@inline physicsSource(physics::NavierStokes) = physics.source

@inline faceState(physics::NavierStokes, u) = faceComposition(physics.thermo, physics, u)

@inline transportModel(physics::NavierStokes) = physics.transport

"""
    layout(physics)

The columns of a physics's state, by name. For compressible flow: in `U`,
`irho`, `irhou` (a range of `dim` columns), `irhoEt`, and the scalars `irhoS`,
the composition `irhoY`, the passive `irhoZ` and a subgrid model's own
`irhoK`, such as `KEquation`'s subgrid energy; in `V`, `iT`, `iu`, `iP`, the
total enthalpy `iHt`, the kinetic energy `iu2`, and `iS`, `iY`, `iZ`, `iK`. For
incompressible flow `iu`, `iP`, `iZ`, `iK` and a buoyancy model's `iT`; for a
physics of one variable, column 1.
"""
@inline layout(physics::NavierStokes{D,NS,NZ}) where {D,NS,NZ} =
  flowLayout(D, NS, NZ, nModelScalars(physics))

# How many of the scalars are the gas's composition, and how many are a subgrid
# model's own, the block after the passive scalars.
@inline nComposition(physics::NavierStokes{D,NS,NZ}) where {D,NS,NZ} =
  NS - NZ - nModelScalars(physics)
@inline nModelScalars(physics::NavierStokes) = nModelScalars(subgridModel(physics.transport))

# The physics is named as a driver builds it, 'Euler' without a transport model,
# and the passive scalars are named only where there are some, so an inviscid
# file written before 'NavierStokes' or the passive scalars existed names its
# equation the same way.
equationSignature(problem::Problem{<:NavierStokes{D,NS,NZ},<:FiniteVolume}, scheme,
                  ::Type{T}, dim) where {D,NS,NZ,T} = join((
  problem.physics.transport isa Inviscid ? "Euler" : "NavierStokes", "dim $D",
  scalarSignature(NS, NZ, nModelScalars(problem.physics)), "float $T",
  "thermo " * stableName(problem.physics.thermo),
  "source " * stableName(problem.physics.source),
  "transport " * stableName(problem.physics.transport),
  "FiniteVolume", "flux " * stableName(problem.space.flux),
  "reconstruct " * stableName(problem.space.reconstructVars),
  "limiter " * stableName(problem.space.reconstruction),
  "gradient " * stableName(problem.space.gradient),
  "faceGradient " * stableName(problem.space.faceGradient),
  boundarySignature(problem.space.boundary)...,
  positivitySignature(problem.space.positivity)...,
  hybridSignature(problem.space.hybrid)...,
  quadratureSignature(problem.space.faceQuadrature)...,
  doubleFluxSignature(problem.space.doubleFlux)...,
  "march " * stableName(scheme)), "; ")

equationSignature(problem::Problem{<:NavierStokes{D,NS,NZ},<:PointValueFD}, scheme,
                  ::Type{T}, dim) where {D,NS,NZ,T} = join((
  problem.physics.transport isa Inviscid ? "Euler" : "NavierStokes", "dim $D",
  scalarSignature(NS, NZ, nModelScalars(problem.physics)), "float $T",
  "thermo " * stableName(problem.physics.thermo),
  "source " * stableName(problem.physics.source),
  "transport " * stableName(problem.physics.transport),
  spaceSignature(problem.space)...,
  "march " * stableName(scheme)), "; ")

# The scalars, the passive ones named where there are some and a subgrid
# model's where there are some.
scalarSignature(NS, NZ, NK) =
  NK > 0 ? "scalars $NS, passive $NZ, model $NK" : NZ == 0 ? "scalars $NS" : "scalars $NS, passive $NZ"

# Lengths of one cell's conserved and primitive vectors. They depend on type
# parameters only, so they are compile-time constants.
@inline nVars(::NavierStokes{D,NS}) where {D,NS}  = 2 + D + NS
@inline nPrims(::NavierStokes{D,NS}) where {D,NS} = 4 + D + NS

# The vector-valued blocks of the state, which a reflection turns: the momentum.
@inline vectorRanges(physics::NavierStokes) = (SmallVec(layout(physics).irhou),)

# The variable layout as a function of (D, NS, NZ, NK). Called with type
# parameters, every index is a constant.
#   conserved U: rho, rho*u (D), rho*Et, rho*Y (NY), rho*Z (NZ), rho*K (NK)
#   primitive V: T, u (D), P, Ht, |u|^2, Y (NY), Z (NZ), K (NK)
# 'irhoS' and 'iS' are the whole scalar block of NS = NY + NZ + NK, which the
# fluxes carry alike; 'irhoY' and 'iY' the composition the gas sees, 'irhoZ' and
# 'iZ' the passive scalars, 'irhoK' and 'iK' a subgrid model's own.
@inline function flowLayout(D, NS, NZ, NK = 0)
  NY = NS - NZ - NK
  return (nv = 2 + D + NS, irho = 1, irhou = 2:(1 + D), irhoEt = 2 + D,
          irhoS = (3 + D):(2 + D + NS), irhoY = (3 + D):(2 + D + NY),
          irhoZ = (3 + D + NY):(2 + D + NY + NZ), irhoK = (3 + D + NY + NZ):(2 + D + NS),
          np = 4 + D + NS, iT = 1, iu = 2:(1 + D), iP = 2 + D, iHt = 3 + D, iu2 = 4 + D,
          iS = (5 + D):(4 + D + NS), iY = (5 + D):(4 + D + NY),
          iZ = (5 + D + NY):(4 + D + NY + NZ), iK = (5 + D + NY + NZ):(4 + D + NS))
end

# The composition: the first entries of a vector of all the scalars.
@inline composition(physics::NavierStokes, S::SmallVec) =
  SmallVec(k -> S[k], Val(nComposition(physics)))

# The equations are rotationally invariant: the momentum is the one vector in
# the state, and the inviscid flux is taken in the face frame.
@inline rotation(::NavierStokes) = RotatedFrame()

@inline function toFaceFrame(frame, physics::NavierStokes{D,NS,NZ}, u::SmallVec) where {D,NS,NZ}
  r = layout(physics).irhou
  return replaceRange(u, r, toFrame(frame, SmallVec(i -> u[r[i]], Val(D))))
end

@inline function fromFaceFrame(frame, physics::NavierStokes{D,NS,NZ},
                               u::SmallVec) where {D,NS,NZ}
  r = layout(physics).irhou
  return replaceRange(u, r, fromFrame(frame, SmallVec(i -> u[r[i]], Val(D))))
end

# Storage for the source term, its members, the physics' own source and what
# its subgrid model adds, and whether they add anything.
sourceArray(physics::NavierStokes, ws, n) = alloc!(ws, n, nVars(physics))
@inline sourceMembers(physics::NavierStokes) =
  (physics.source, modelSource(subgridModel(physics.transport)))
@inline hasSource(physics::NavierStokes) =
  !(physics.source isa NoSource && modelSource(subgridModel(physics.transport)) isa NoSource)

# State bounds belong to the thermodynamic model because admissibility depends
# on the gas rather than the marching scheme, and a subgrid model bounds its
# own scalars. Return a SolverFailure for a collective check.
constrainU!(physics::NavierStokes, U, mask, exec) =
  mergeFailure(constrainU!(physics.thermo, physics, U, mask, exec),
               modelConstraint!(subgridModel(physics.transport), physics, U, mask, exec))

# Whether a state is physical: positive density and temperature.
@inline function admissibleState(physics::NavierStokes{D,NS,NZ}, u::SmallVec) where {D,NS,NZ}
  L = layout(physics)
  return u[L.irho] > 0 && primitives(physics, u)[L.iT] > 0
end

# What a positivity limiter keeps positive: the density and the pressure.
@inline positivityStated(::NavierStokes) = true
@inline boundedDensity(physics::NavierStokes{D,NS,NZ}, u) where {D,NS,NZ} = u[layout(physics).irho]
@inline boundedPressure(physics::NavierStokes{D,NS,NZ}, u) where {D,NS,NZ} =
  primitives(physics, u)[layout(physics).iP]
@inline boundedPartials(physics::NavierStokes, u) = boundedPartials(physics.thermo, physics, u)
@inline boundedPartials(th::ThermoModel, physics, u) = nothing
limitedTogether(physics::NavierStokes) = limitedTogether(physics.thermo, physics)
limitedTogether(th::ThermoModel, physics) = ()

# What a hybrid's sensor differentiates: the velocity.
@inline velocityStated(::NavierStokes) = true
@inline velocityColumns(physics::NavierStokes) = layout(physics).iu

# One cell's primitive vector from its conserved vector, in flowLayout's order.
@inline function primitives(physics::NavierStokes{D,NS,NZ}, u::SmallVec) where {D,NS,NZ}
  th = physics.thermo
  L  = layout(physics)

  rho   = u[L.irho]
  rhoEt = u[L.irhoEt]

  vel  = SmallVec(i -> u[L.irhou[i]] / rho, Val(D))
  vel2 = zero(rho)
  for i = 1:D
    vel2 += vel[i]^2
  end

  S     = SmallVec(k -> u[L.irhoS[k]] / rho, Val(NS))
  Y     = composition(physics, S)
  e     = rhoEt / rho - vel2 / 2
  T     = temperatureFromE(th, e=e, Y=Y)
  Ht    = enthalpy(th, T=T, Y=Y) + vel2 / 2
  P     = pressure(th, rho=rho, T=T, Y=Y)

  return vcat(SmallVec((T, vel.data..., P, Ht, vel2)), S)
end

function reconstructionVars!(rv::PrimitiveVars, physics::NavierStokes, U, V, ws, exec)
  W = alloc!(ws, size(U,1), nVars(physics))
  forEachCell(exec, axes(U,1)) do c
    storeState!(W, c, reconstructionState(rv, physics, loadState(U, c, physics),
                                          loadPrimitives(V, c, physics)))
  end
  return W
end

# The pressure is V's, already computed by updatePrimitives!. A cell without a
# positive density is not a usable state: its velocity and scalars are zero, and
# the face-state guard rejects anything built from it.
@inline function reconstructionState(::PrimitiveVars, physics::NavierStokes{D,NS,NZ}, u,
                                     v) where {D,NS,NZ}
  L   = layout(physics)
  rho = u[L.irho]
  vel = SmallVec(i -> rho > 0 ? u[L.irhou[i]] / rho : zero(rho), Val(D))
  S   = SmallVec(k -> rho > 0 ? u[L.irhoS[k]] / rho : zero(rho), Val(NS))
  return vcat(SmallVec((rho, vel.data..., v[L.iP])), S)
end

@inline function faceStateOrCell(rv::PrimitiveVars, physics::NavierStokes{D,NS,NZ}, w,
                                 uCell) where {D,NS,NZ}
  L = layout(physics)
  (w[L.irho] > 0 && w[L.irhoEt] > 0) || return uCell
  u = conservedState(rv, physics, w)
  return admissibleState(physics, u) ? u : uCell
end

@inline function usableFaceState(rv::PrimitiveVars, physics::NavierStokes{D,NS,NZ}, w) where {D,NS,NZ}
  L = layout(physics)
  (w[L.irho] > 0 && w[L.irhoEt] > 0) || return false
  return admissibleState(physics, conservedState(rv, physics, w))
end

# The conserved state from a reconstruction state, whose irhoEt slot holds P.
@inline function conservedState(::PrimitiveVars, physics::NavierStokes{D,NS,NZ},
                                w) where {D,NS,NZ}
  L   = layout(physics)
  rho = w[L.irho]

  vel2 = zero(rho)
  for i = 1:D
    vel2 += w[L.irhou[i]]^2
  end
  W = SmallVec(k -> w[L.irhoS[k]], Val(NS))
  Y = normalComposition(physics.thermo, composition(physics, W), one(rho))
  S = SmallVec(k -> k <= nComposition(physics) ? Y[k] : W[k], Val(NS))
  e = internalEnergyFromRhoP(physics.thermo; rho = rho, p = w[L.irhoEt], Y = Y)

  mom = SmallVec(i -> rho * w[L.irhou[i]], Val(D))
  return vcat(SmallVec((rho, mom.data..., rho * (e + vel2/2))), rho * S)
end

# The CFL condition: each owned cell's convective step, its faces' sum of the
# fastest waves ('cellConvectiveStep'), the least of them times 'cfl'.
@views function getTimeStep(physics::NavierStokes{D,NS,NZ}, U, V, grid, mask, cfl,
                             exec) where {D,NS,NZ}
  L    = layout(physics)

  rho  = U[:,L.irho]
  vel2 = V[:,L.iu2]

  # Chunked reduction: (dt, fail) partials combined in chunk order, both halves
  # exact (min and the failure merge are associative), so the result does not
  # depend on the chunk or thread count.
  init = (floatmax(eltype(rho)), SolverFailure())

  timeStep, fail = reduceChunks(
    (a, b) -> (min(a[1], b[1]), mergeFailure(a[2], b[2])), init,
    exec, length(rho)) do lo, hi, _

    ts = floatmax(eltype(rho))
    fl = SolverFailure()
    for c = lo:hi
      if mask[c]
        p = V[c, L.iP]
        # Checked before p < 0: NaN < 0 is false, so a NaN pressure would
        # otherwise pass as a successful (NaN) time step.
        if !isfinite(p) || !isfinite(rho[c]) || !isfinite(vel2[c])
          fl = recordFailure(fl, NONFINITE_STATE, c,
                             isfinite(p) ? (isfinite(rho[c]) ? vel2[c] : rho[c]) : p)
          continue
        end
        if p < 0
          # Record and move on: raising here would hang a partitioned run.
          fl = recordFailure(fl, NEGATIVE_PRESSURE, c, p)
          continue
        end
        ts = min(ts, cellConvectiveStep(physics, grid, c, loadState(U, c, physics)))
      end
    end
    return (ts, fl)
  end

  timeStep *= cfl

  return timeStep, fail
end # getTimeStep


# The Euler flux along the first axis of the frame the state is given in, in
# flowLayout's order: rho*u, rho*u*u + P, rho*u*v..., rho*u*Ht, rho*u*S...
@inline function physicalFlux(physics::NavierStokes{D,NS,NZ}, u::SmallVec,
                              v::SmallVec) where {D,NS,NZ}
  L = layout(physics)

  rhovel = u[L.irhou[1]]
  vel    = v[L.iu[1]]

  mom = SmallVec(i -> i == 1 ? rhovel * vel + v[L.iP] : u[L.irhou[i]] * vel, Val(D))
  Ss  = SmallVec(k -> u[L.irhoS[k]] * vel, Val(NS))

  return vcat(SmallVec((rhovel, mom.data..., rhovel * v[L.iHt])), Ss)
end

# The smallest and largest eigenvalue of that flux's Jacobian, u -+ c, on the
# sound speed the CFL condition takes.
@inline function waveSpeeds(physics::NavierStokes{D,NS,NZ}, u::SmallVec,
                            v::SmallVec) where {D,NS,NZ}
  L = layout(physics)
  c = soundSpeed(physics.thermo; rho=u[L.irho], p=v[L.iP], T=v[L.iT],
                 Y=SmallVec(k -> v[L.iY[k]], Val(nComposition(physics))))
  return (v[L.iu[1]] - c, v[L.iu[1]] + c)
end

# The eigenvectors of that flux's Jacobian in the conserved variables, Roe's waves
# at a state: the acoustic waves 'u -+ c', the entropy wave, a shear wave per
# tangential direction and a wave per scalar, the last three at 'u' and at fixed
# pressure ('energyAtFixedPressure', the gas's statement, so a reacting gas's
# composition wave carries its chemical energy). With 'kappa = dp/d(rho E)', the
# pressure's change along a change of state is the linear form
#   P(dq) = p_rho drho - kappa u.dm + kappa dE - kappa sum_k e_k ds_k,
# 'p_rho = kappa (|u|^2/2 - e_rho + sum_k e_k S_k)', and the waves' strengths, the
# left eigenvectors, are the acoustic '(P -+ rho c du_n)/2c^2', the entropy wave's
# 'drho - P/c^2', a shear wave's 'dm_t - u_t drho' and a scalar's 'ds_k - S_k drho'.
# They invert the right eigenvectors where 'c^2 = kappa (h - e_rho)', the frozen
# sound speed of a calorically perfect gas, a blend of two included.
struct FlowCharacteristics{D,NS,NZ,T}
  rho   :: T
  u     :: SmallVec{D,T}
  S     :: SmallVec{NS,T}
  H     :: T
  c     :: T
  kappa :: T
  eRho  :: T
  eS    :: SmallVec{NS,T}
end

@inline characteristicProjection(::NavierStokes) = Characteristic()

@inline function characteristicBasis(physics::NavierStokes{D,NS,NZ}, u::SmallVec{N,T},
                                     v::SmallVec) where {D,NS,NZ,N,T}
  L   = layout(physics)
  th  = physics.thermo
  vel = SmallVec(i -> v[L.iu[i]], Val(D))
  S   = SmallVec(k -> v[L.iS[k]], Val(NS))
  Y   = composition(physics, S)
  Tm  = v[L.iT]
  h   = v[L.iHt] - v[L.iu2] / 2
  kappa = gammaEff(th; T = Tm, Y = Y) - 1
  eRho, eY = energyAtFixedPressure(th, Tm, Y)
  eS  = SmallVec(k -> k <= nComposition(physics) ? eY[k] : zero(T), Val(NS))
  return FlowCharacteristics{D,NS,NZ,T}(u[L.irho], vel, S, v[L.iHt], sqrtOrNaN(kappa * (h - eRho)),
                                        kappa, eRho, eS)
end

# The characteristic values of a vector, in flowLayout's slots: the entropy wave
# in the density's, the acoustic waves 'u - c' and 'u + c' in the normal
# momentum's and the energy's, each shear wave in its momentum's and each
# scalar's wave in its own.
@inline function toCharacteristic(b::FlowCharacteristics{D,NS,NZ,T},
                                  q::SmallVec{N,T}) where {D,NS,NZ,N,T}
  L   = flowLayout(D, NS, NZ)
  rho = q[L.irho]
  m   = SmallVec(i -> q[L.irhou[i]], Val(D))
  eSS, eSs = zero(T), zero(T)
  for k = 1 : NS
    eSS += b.eS[k] * b.S[k]
    eSs += b.eS[k] * q[L.irhoS[k]]
  end
  P  = b.kappa * (((dot(b.u, b.u) / 2 - b.eRho + eSS) * rho + (q[L.irhoEt] - dot(b.u, m))) - eSs)
  c2 = b.c * b.c
  dn = b.c * (m[1] - b.u[1] * rho)
  am, ap = (P - dn) / (2 * c2), (P + dn) / (2 * c2)
  shear  = SmallVec(i -> i == 1 ? am : m[i] - b.u[i] * rho, Val(D))
  scalar = SmallVec(k -> q[L.irhoS[k]] - b.S[k] * rho, Val(NS))
  return vcat(SmallVec((rho - P / c2, shear.data..., ap)), scalar)
end

@inline function fromCharacteristic(b::FlowCharacteristics{D,NS,NZ,T},
                                    w::SmallVec{N,T}) where {D,NS,NZ,N,T}
  L  = flowLayout(D, NS, NZ)
  a0, am, ap = w[L.irho], w[L.irhou[1]], w[L.irhoEt]
  rho = (am + ap) + a0
  un  = b.u[1]
  mom = SmallVec(i -> i == 1 ? (am * (un - b.c) + ap * (un + b.c)) + a0 * un :
                               b.u[i] * rho + w[L.irhou[i]], Val(D))
  E = (am * (b.H - un * b.c) + ap * (b.H + un * b.c)) + a0 * (dot(b.u, b.u) / 2 + b.eRho)
  for i = 2 : D
    E += b.u[i] * w[L.irhou[i]]
  end
  for k = 1 : NS
    E += b.eS[k] * w[L.irhoS[k]]
  end
  scalar = SmallVec(k -> b.S[k] * rho + w[L.irhoS[k]], Val(NS))
  return vcat(SmallVec((rho, mom.data..., E)), scalar)
end

# The numerical flux in the face frame, from the left and right states and their
# primitives.

"""
    LaxFlux()

The classical Lax-Friedrichs flux [Lax1954](@cite), `(F_L + F_R)/2 - (dx/(D dt))
(U_R - U_L)/2`, `dx` the face's distance: the most dissipative flux. Stable to a
CFL number of `sqrt(D)` in a gas at rest and `1/sqrt(D)` in a fast stream along
an axis. It is there for teaching.
"""
struct LaxFlux <: FluxScheme end

@inline function numericalFlux(::LaxFlux, physics::NavierStokes, uL, vL, uR, vR, dxdt)
  FL = physicalFlux(physics, uL, vL)
  FR = physicalFlux(physics, uR, vR)
  return (FL + FR + dxdt * (uL - uR)) / 2
end

# What a flux scheme needs from the face besides the two states. Lax-Friedrichs
# needs dx/(D dt), dx the distance between the two cells the face separates: on
# a uniform mesh each of a cell's 2D faces then pulls it 1/(2D) of the way to its
# neighbour, which is the classical scheme in D dimensions. With dx/dt a
# checkerboard grows threefold a step in 2D.
@inline fluxAux(::LaxFlux, grid::Mesh{D}, f, dt) where {D} =
  convert(typeof(dt), faceDistance(grid, f)) / (D * dt)

"""
    RoeFlux()

Roe's approximate Riemann solver [Roe1981](@cite), its acoustic waves with Harten
and Hyman's entropy fix [HartenHyman1983](@cite). Accurate on smooth and viscous
flow and exact at a stationary contact, but it forms a carbuncle at a strong bow
shock and can take a cell to a negative pressure through a strong expansion.
Its scalars ride its mass flux from the upwind side, so a composition stays
within its bounds where a pressure jump meets a composition jump.
"""
struct RoeFlux <: FluxScheme end

# F = (F_L + F_R - X |Lambda| X^-1 (U_R - U_L)) / 2, with X the right
# eigenvectors at the Roe average. The wave strengths X^-1 dU are ordered as
# the eigenvalues u-c, u, u+c, then the shear waves and the scalars, which
# travel at u.
@inline function numericalFlux(::RoeFlux, physics::NavierStokes{D,NS,NZ}, uL, vL, uR, vR,
                               aux) where {D,NS,NZ}
  L  = layout(physics)
  th = physics.thermo

  rho_L = uL[L.irho]
  rho_R = uR[L.irho]
  vel_L = vL[L.iu[1]]
  vel_R = vR[L.iu[1]]
  P_L   = vL[L.iP]
  P_R   = vR[L.iP]
  c_L   = soundSpeed(th; rho=rho_L, p=P_L, T=vL[L.iT],
                     Y=SmallVec(k -> vL[L.iY[k]], Val(nComposition(physics))))
  c_R   = soundSpeed(th; rho=rho_R, p=P_R, T=vR[L.iT],
                     Y=SmallVec(k -> vR[L.iY[k]], Val(nComposition(physics))))

  rho, vel, Ht, S, c, T = roeAverage(physics, uL, vL, uR, vR)
  e_rho, e_Y = energyAtFixedPressure(th, T, composition(physics, S))

  # Absolute eigenvalues, the acoustic pair with the Harten-Hyman entropy fix
  lam1 = hartenHyman(abs(vel[1] - c), vel[1] - c, vel_L - c_L, vel_R - c_R, c)
  lam2 = abs(vel[1])
  lam3 = hartenHyman(abs(vel[1] + c), vel[1] + c, vel_L + c_L, vel_R + c_R, c)

  # Wave strengths
  dP = P_R - P_L
  du = vel_R - vel_L
  a1 = (dP - c*rho*du) / (2*c^2)
  a2 = rho_R - rho_L - dP / c^2
  a3 = (dP + c*rho*du) / (2*c^2)
  w1 = lam1 * a1
  w2 = lam2 * a2
  w3 = lam3 * a3

  # The dissipation X |Lambda| X^-1 dU, in conserved order. The acoustic and
  # entropy waves carry the whole velocity and every scalar; a shear wave, of
  # strength rho times the jump in its component, carries that momentum and its
  # component times it as energy, and a scalar wave its scalar. Beside the
  # kinetic energy, the entropy wave and a composition wave carry what the gas's
  # internal energy does along them at fixed pressure, -Q Y and -Q in the
  # reacting gas, nothing in a single one.
  dmom = SmallVec(Val(D)) do i
    i == 1 && return (vel[1] - c)*w1 + vel[1]*w2 + (vel[1] + c)*w3
    return vel[i]*w1 + vel[i]*w3 + lam2 * (vel[i]*a2 + rho*(vR[L.iu[i]] - vL[L.iu[i]]))
  end
  dS   = SmallVec(k -> S[k]*(w1 + w3) + lam2 * (S[k]*a2 + rho*(vR[L.iS[k]] - vL[L.iS[k]])),
                  Val(NS))
  dEt  = zero(rho)
  for i = 2:D
    dEt += vel[i] * (vel[i]/2 * w2 + lam2 * rho * (vR[L.iu[i]] - vL[L.iu[i]]))
  end
  for k = 1:nComposition(physics)
    dEt += e_Y[k] * lam2 * rho * (vR[L.iY[k]] - vL[L.iY[k]])
  end
  dE   = (Ht - vel[1]*c)*w1 + (vel[1]^2/2 + e_rho)*w2 + (Ht + vel[1]*c)*w3 + dEt
  diss = vcat(SmallVec((w1 + w2 + w3, dmom.data..., dE)), dS)

  # The scalars then ride the mass flux from the upwind side, Larrouturou's
  # form: the acoustic waves carry the Roe-averaged composition, which where a
  # pressure jump meets a composition jump took a burnt cell past its bound.
  return scalarsOnMassFlux(physics, (physicalFlux(physics, uL, vL) + physicalFlux(physics, uR, vR) - diss) / 2,
                           vL, vR)
end

@inline function hartenHyman(lam, lamA, lamL, lamR, c)
  eps = min(c, max(zero(lam), lamA - lamL, lamR - lamA))
  return eps > 0 && lam < eps ? (lam^2 + eps^2) / eps / 2 : lam
end

# The Roe average: density, velocity, total enthalpy, scalars, sound speed and
# temperature.
@inline function roeAverage(physics::NavierStokes{D,NS,NZ}, uL, vL, uR, vR) where {D,NS,NZ}
  L = layout(physics)

  sqrho_L = sqrtOrNaN(uL[L.irho])
  sqrho_R = sqrtOrNaN(uR[L.irho])

  rho = sqrho_L*sqrho_R
  vel = SmallVec(i -> (vL[L.iu[i]] * sqrho_L + vR[L.iu[i]] * sqrho_R) / (sqrho_L + sqrho_R), Val(D))
  Ht  = (vL[L.iHt]*sqrho_L + vR[L.iHt]*sqrho_R) / (sqrho_L + sqrho_R)
  S   = SmallVec(k -> (vL[L.iS[k]] * sqrho_L + vR[L.iS[k]] * sqrho_R) / (sqrho_L + sqrho_R), Val(NS))
  Y   = composition(physics, S)

  # Static enthalpy and temperature at the Roe state
  h = Ht - dot(vel, vel) / 2
  T = temperatureFromH(physics.thermo; h=h, Y=Y)
  c = soundSpeedFromT(physics.thermo; rho=rho, T=T, Y=Y)

  return (rho, vel, Ht, S, c, T)
end

"""
    AUSMFlux()

Liou and Steffen's AUSM [LiouSteffen1993](@cite): the Mach number and the
pressure split between the two sides, everything else carried from the upwind
one. It forms no carbuncle.
"""
struct AUSMFlux <: FluxScheme end

# Liou-Steffen: the Mach number and the pressure are split between the two
# sides, and everything else is convected from the upwind one.
@inline function numericalFlux(::AUSMFlux, physics::NavierStokes{D,NS,NZ}, uL, vL, uR, vR,
                               aux) where {D,NS,NZ}
  L  = layout(physics)
  th = physics.thermo

  P_L = vL[L.iP]
  P_R = vR[L.iP]
  c_L = soundSpeed(th; rho=uL[L.irho], p=P_L, T=vL[L.iT],
                   Y=SmallVec(k -> vL[L.iY[k]], Val(nComposition(physics))))
  c_R = soundSpeed(th; rho=uR[L.irho], p=P_R, T=vR[L.iT],
                   Y=SmallVec(k -> vR[L.iY[k]], Val(nComposition(physics))))

  M_plus,  p_plus  = ausmPlus(vL[L.iu[1]] / c_L, P_L)
  M_minus, p_minus = ausmMinus(vR[L.iu[1]] / c_R, P_R)

  M_half = M_plus + M_minus
  mc, u, v = M_half > 0 ? (M_half * c_L, uL, vL) : (M_half * c_R, uR, vR)

  rho = u[L.irho]
  mom = SmallVec(Val(D)) do i
    i == 1 && return mc * rho * v[L.iu[1]] + (p_plus + p_minus)
    return mc * u[L.irhou[i]]
  end
  Ss  = SmallVec(k -> mc * u[L.irhoS[k]], Val(NS))

  return vcat(SmallVec((mc * rho, mom.data..., mc * rho * v[L.iHt])), Ss)
end

# The right-running split of the left state, and the left-running split of
# the right state: (Mach number, pressure). The polynomials meet the supersonic
# values at |M| = 1, where the supersonic branch is taken.
@inline function ausmPlus(M::T, P::T) where {T}
  abs(M) < 1 && return (T(0.25) * (M + 1)*(M + 1), T(0.5) * P * (M + 1))
  M >= 1     && return (M, P)
  return (zero(M), zero(P))
end

@inline function ausmMinus(M::T, P::T) where {T}
  abs(M) < 1 && return (- T(0.25) * (M - 1)*(M - 1), - T(0.5) * P * (M - 1))
  M >= 1     && return (zero(M), zero(P))
  return (M, P)
end

"""
    AUSMPlusFlux()

Liou's AUSM+ [Liou1996](@cite): both sides' Mach numbers taken on one interface
sound speed, so a contact and a standing shock are exact, with splits once
differentiable at a Mach number of one. It forms no carbuncle, sustains a
rotating detonation and holds a strong bow shock steady and symmetric.
"""
struct AUSMPlusFlux <: FluxScheme end

# Liou's AUSM+: both sides' Mach numbers are taken on one interface sound speed,
# so a contact moving at u gives the face exactly u, and the splits are once
# differentiable at |M| = 1. The mass flux c M carries the upwind side's state.
@inline function numericalFlux(::AUSMPlusFlux, physics::NavierStokes{D,NS,NZ}, uL, vL, uR,
                               vR, aux) where {D,NS,NZ}
  L  = layout(physics)
  th = physics.thermo

  P_L  = vL[L.iP]
  P_R  = vR[L.iP]
  un_L = vL[L.iu[1]]
  un_R = vR[L.iu[1]]
  Y_L  = SmallVec(k -> vL[L.iY[k]], Val(nComposition(physics)))
  Y_R  = SmallVec(k -> vR[L.iY[k]], Val(nComposition(physics)))
  c_half = min(ausmPlusSoundSpeed(th, uL[L.irho], P_L, vL[L.iT], un_L, Y_L),
               ausmPlusSoundSpeed(th, uR[L.irho], P_R, vR[L.iT], -un_R, Y_R))

  M_plus,  p_plus  = ausmPlusSplitPlus(un_L / c_half)
  M_minus, p_minus = ausmPlusSplitMinus(un_R / c_half)

  mc     = (M_plus + M_minus) * c_half
  P_half = p_plus * P_L + p_minus * P_R
  u, v   = mc > 0 ? (uL, vL) : (uR, vR)

  rho = u[L.irho]
  mom = SmallVec(Val(D)) do i
    i == 1 && return mc * rho * v[L.iu[1]] + P_half
    return mc * u[L.irhou[i]]
  end
  Ss  = SmallVec(k -> mc * u[L.irhoS[k]], Val(NS))

  return vcat(SmallVec((mc * rho, mom.data..., mc * rho * v[L.iHt])), Ss)
end

# One side's candidate for the interface sound speed, c*^2 / max(c*, uIn), uIn
# its velocity into the face: only a side whose flow enters the face
# supersonically, a shock's upstream side, lowers it, which puts the face of a
# stationary shock at the downstream state. The critical speed is written from
# the side's own sound speed, gamma and normal velocity,
# c*^2 = (2 c^2 + (gamma - 1) u_n^2) / (gamma + 1): Liou's
# 2 (gamma - 1) / (gamma + 1) H_t for a calorically perfect gas, and real for
# the reacting gas, whose total enthalpy carries the chemical offset -Q Y.
@inline function ausmPlusSoundSpeed(th, rho, P, T, uIn, Y)
  gamma  = gammaEff(th; T=T, Y=Y)
  c2     = gamma * P / rho
  cstar2 = (2 * c2 + (gamma - 1) * uIn * uIn) / (gamma + 1)
  return cstar2 / max(sqrt(cstar2), uIn)
end

# AUSM+'s right-running split of the left state and left-running split of the
# right state: (Mach number, fraction of that side's pressure), with
# beta = 1/8 and alpha = 3/16. |M| = 1 takes the supersonic values.
@inline function ausmPlusSplitPlus(M)
  if abs(M) < 1
    q = (M * M - 1) * (M * M - 1)
    return ((M + 1) * (M + 1) / 4 + q / 8,
            (M + 1) * (M + 1) * (2 - M) / 4 + 3 * M * q / 16)
  end
  M >= 1 && return (M, one(M))
  return (zero(M), zero(M))
end

@inline function ausmPlusSplitMinus(M)
  if abs(M) < 1
    q = (M * M - 1) * (M * M - 1)
    return (-(M - 1) * (M - 1) / 4 - q / 8,
            (M - 1) * (M - 1) * (2 + M) / 4 - 3 * M * q / 16)
  end
  M >= 1 && return (zero(M), zero(M))
  return (M, one(M))
end

"""
    SLAU2Flux()

Kitamura and Shima's SLAU2 [KitamuraShima2013](@cite), for every Mach number:
SLAU's mass flux, whose pressure term couples pressure and velocity at low Mach
number and stays out of a strong shock, and a pressure flux whose velocity
dissipation scales with the flow speed. Its pressure error scales with the
flow's own pressure variation, so it is the flux at low Mach number. It has no
parameter.
"""
struct SLAU2Flux <: FluxScheme end

# Kitamura & Shima's SLAU2. The mass flux is Shima & Kitamura's SLAU's: a
# density-weighted mean speed with a pressure difference that vanishes by Mach 1,
# which couples pressure and velocity at low Mach and stays out of a strong
# shock. The pressure flux's velocity dissipation scales with the flow speed, not
# the sound speed. Both sides' Mach numbers are taken on the mean sound speed, and
# the mass flux carries the upwind side's state; there is no parameter.
@inline function numericalFlux(::SLAU2Flux, physics::NavierStokes{D,NS,NZ}, uL, vL, uR, vR,
                               aux) where {D,NS,NZ}
  L  = layout(physics)
  th = physics.thermo

  rho_L = uL[L.irho]
  rho_R = uR[L.irho]
  P_L   = vL[L.iP]
  P_R   = vR[L.iP]
  un_L  = vL[L.iu[1]]
  un_R  = vR[L.iu[1]]
  c_bar = (soundSpeed(th; rho=rho_L, p=P_L, T=vL[L.iT],
                      Y=SmallVec(k -> vL[L.iY[k]], Val(nComposition(physics)))) +
           soundSpeed(th; rho=rho_R, p=P_R, T=vR[L.iT],
                      Y=SmallVec(k -> vR[L.iY[k]], Val(nComposition(physics))))) / 2
  M_L   = un_L / c_bar
  M_R   = un_R / c_bar

  # The flow speed, the tangential velocity included, and the low-Mach weight
  speed = sqrt((vL[L.iu2] + vR[L.iu2]) / 2)
  chi   = (1 - min(one(speed), speed / c_bar))^2

  # SLAU's mass flux; g is 1 only where the two sides leave the face supersonically
  g      = -max(min(M_L, zero(M_L)), -one(M_L)) * min(max(M_R, zero(M_R)), one(M_R))
  unMean = (rho_L * abs(un_L) + rho_R * abs(un_R)) / (rho_L + rho_R)
  unPlus = (1 - g) * unMean + g * abs(un_L)
  unMin  = (1 - g) * unMean + g * abs(un_R)
  mdot   = (rho_L * (un_L + unPlus) + rho_R * (un_R - unMin) - chi * (P_R - P_L) / c_bar) / 2

  # SLAU2's pressure flux, with the splits of AUSM+ at alpha = 0
  p_plus  = slauPressurePlus(M_L)
  p_minus = slauPressureMinus(M_R)
  P_half  = (P_L + P_R) / 2 + (p_plus - p_minus) * (P_L - P_R) / 2 +
            speed * (p_plus + p_minus - 1) * (rho_L + rho_R) / 2 * c_bar

  v   = mdot > 0 ? vL : vR
  mom = SmallVec(Val(D)) do i
    i == 1 && return mdot * v[L.iu[1]] + P_half
    return mdot * v[L.iu[i]]
  end
  Ss  = SmallVec(k -> mdot * v[L.iS[k]], Val(NS))

  return vcat(SmallVec((mdot, mom.data..., mdot * v[L.iHt])), Ss)
end

# The fraction of the left state's and of the right state's pressure that SLAU2
# carries: AUSM+'s pressure splits at alpha = 0. |M| = 1 takes the supersonic values.
@inline function slauPressurePlus(M)
  abs(M) < 1 && return (M + 1) * (M + 1) * (2 - M) / 4
  return M >= 1 ? one(M) : zero(M)
end

@inline function slauPressureMinus(M)
  abs(M) < 1 && return (M - 1) * (M - 1) * (2 + M) / 4
  return M >= 1 ? zero(M) : one(M)
end

"""
    HLLCFlux()

Toro, Spruce and Speares' HLLC [ToroSpruceSpeares1994](@cite), with Einfeldt's
signal speeds [Einfeldt1988](@cite): two outer waves and a contact. It resolves a
contact, stays positive through a strong rarefaction and a jump from rest, and
forms no carbuncle at a bow shock, but decouples in Quirk's test. The tangential
velocity and every scalar ride the mass flux from the upwind side.
"""
struct HLLCFlux <: FluxScheme end

# Toro, Spruce & Speares' HLLC: two signal speeds bound the fan, and a contact
# at S* parts two star states, each from the Rankine-Hugoniot conditions across
# its outer wave. The signal speeds are Einfeldt's and the contact speed Batten
# et al.'s. A star state is the side's own times the mass it holds, so the
# tangential velocity and every scalar ride the mass flux from the upwind side,
# and the gas is asked for its sound speed alone.
@inline function numericalFlux(::HLLCFlux, physics::NavierStokes, uL, vL, uR, vR, aux)
  S_L, Sstar, S_R, _, _ = hllcSpeeds(physics, uL, vL, uR, vR)
  S_L >= 0   && return physicalFlux(physics, uL, vL)
  Sstar >= 0 && return physicalFlux(physics, uL, vL) + S_L * hllcStarJump(physics, uL, vL, S_L, Sstar)
  S_R <= 0   && return physicalFlux(physics, uR, vR)
  return physicalFlux(physics, uR, vR) + S_R * hllcStarJump(physics, uR, vR, S_R, Sstar)
end

"""
    HLLCLMFlux(; machLimit = 0.1)

Fleischmann, Adami and Adams' HLLC-LM [FleischmannAdamiAdams2020](@cite): HLLC
written centrally on a subsonic face, its outer waves' share of the dissipation
scaled away below a normal Mach number of `machLimit`, which cures HLLC's
decoupling and its excess dissipation at low Mach number. Above the limit it is
HLLC, whose dissipation of a jump of the normal velocity goes as the sound
speed: a flow whose stream is above 0.1, as a boundary layer at Mach 0.3, takes
a limit above its own Mach number to keep its resolved turbulence. At low Mach
number it needs a CFL number of 0.27 or less under the two-stage schemes, or
`SSPRK3`, or the characteristic projection, to hold the pressure.
"""
struct HLLCLMFlux{M} <: FluxScheme end

function HLLCLMFlux(; machLimit::Real = 0.1)
  0 < machLimit <= 1 ||
    error("HLLCLMFlux: the Mach limit is ", machLimit, "; it lies in (0, 1], 0.1 by default.")
  return HLLCLMFlux{Float64(machLimit)}()
end

# The flux at the default limit is named as it was before the limit was a
# choice, so a restart's signature is unchanged.
stableTypeName(::Type{HLLCLMFlux{0.1}}) = "HLLCLMFlux"

# Fleischmann, Adami & Adams' HLLC-LM: HLLC written centrally on a subsonic face,
# F = (F_L + F_R)/2 + (S_L (U*_L - U_L) + |S*| (U*_L - U*_R) + S_R (U*_R - U_R))/2,
# with the two outer waves' share of the dissipation scaled by phi, which is 1
# from a normal Mach number of the limit up and falls to 0 at rest. The contact's share
# stays, so a face at rest takes the mean of its two fluxes. A supersonic face
# takes HLLC's upwind flux. Below the limit the central form would carry a
# scalar with both sides' shares of the mass flux, which can differ in sign, so
# every scalar rides the mass flux from the upwind side instead, as in HLLC.
@inline function numericalFlux(::HLLCLMFlux{M}, physics::NavierStokes{D,NS,NZ}, uL, vL, uR, vR,
                               aux) where {M,D,NS,NZ}
  L = layout(physics)
  S_L, Sstar, S_R, c_L, c_R = hllcSpeeds(physics, uL, vL, uR, vR)
  S_L >= 0 && return physicalFlux(physics, uL, vL)
  S_R <= 0 && return physicalFlux(physics, uR, vR)

  Ma   = max(abs(vL[L.iu[1]]) / c_L, abs(vR[L.iu[1]]) / c_R)
  phi  = hllcLMScale(Ma, oftype(Ma, 1 / M))
  dU_L = hllcStarJump(physics, uL, vL, S_L, Sstar)
  dU_R = hllcStarJump(physics, uR, vR, S_R, Sstar)
  diss = phi * S_L * dU_L + abs(Sstar) * (uL - uR + dU_L - dU_R) + phi * S_R * dU_R
  F    = (physicalFlux(physics, uL, vL) + physicalFlux(physics, uR, vR) + diss) / 2
  return scalarsOnMassFlux(physics, F, vL, vR)
end

# A face flux with every scalar carried as its mass flux times the upwind side's
# scalar, Larrouturou's form, and its energy flux moved by what each
# composition scalar carries as energy at fixed pressure and density: -Q in the
# reacting gas where burnt and fresh gas are one gas, nothing in a single gas.
@inline function scalarsOnMassFlux(physics::NavierStokes{D,NS,NZ}, F, vL, vR) where {D,NS,NZ}
  L    = layout(physics)
  mdot = F[L.irho]
  v    = mdot >= 0 ? vL : vR
  Ss   = SmallVec(k -> mdot * v[L.iS[k]], Val(NS))
  _, e_Y = energyAtFixedPressure(physics.thermo, v[L.iT], SmallVec(k -> v[L.iY[k]], Val(nComposition(physics))))
  dE = zero(mdot)
  for k = 1:nComposition(physics)
    dE += e_Y[k] * (Ss[k] - F[L.irhoY[k]])
  end
  return replaceRange(replaceRange(F, L.irhoS, Ss), L.irhoEt:L.irhoEt, SmallVec((F[L.irhoEt] + dE,)))
end

# phi = sin(min(1, Ma/Ma_limit) pi/2) from the larger of the two sides' normal
# Mach numbers, 'inverseLimit' 1/Ma_limit, which at the default 0.1 is 10
# exactly. The sine is its Taylor series to the 21st power, within two ulps of
# 'sinpi': IEEE-754 pins it, where a library sine may differ between a device
# and the host.
@inline function hllcLMScale(Ma, inverseLimit = 10)
  x = min(one(Ma), inverseLimit * Ma)
  x == 1 && return one(x)
  t  = x * oftype(x, pi) / 2
  t2 = t * t
  s  = one(t)
  for k = 10:-1:1
    s = 1 - t2 / ((2k) * (2k + 1)) * s
  end
  return t * s
end

# Einfeldt's signal speeds, each side's u -+ c against the Roe average's, and
# Batten et al.'s contact speed, written about the mean normal velocity: where
# the two sides' normal velocities and pressures are equal, it is that velocity
# exactly, and both star states are their sides' states bit for bit. The two
# sides' sound speeds come with them.
@inline function hllcSpeeds(physics::NavierStokes{D,NS,NZ}, uL, vL, uR, vR) where {D,NS,NZ}
  L  = layout(physics)
  th = physics.thermo

  rho_L = uL[L.irho]
  rho_R = uR[L.irho]
  un_L  = vL[L.iu[1]]
  un_R  = vR[L.iu[1]]
  P_L   = vL[L.iP]
  P_R   = vR[L.iP]
  c_L   = soundSpeed(th; rho=rho_L, p=P_L, T=vL[L.iT],
                     Y=SmallVec(k -> vL[L.iY[k]], Val(nComposition(physics))))
  c_R   = soundSpeed(th; rho=rho_R, p=P_R, T=vR[L.iT],
                     Y=SmallVec(k -> vR[L.iY[k]], Val(nComposition(physics))))
  _, vel, _, _, c, _ = roeAverage(physics, uL, vL, uR, vR)

  S_L = min(un_L - c_L, vel[1] - c)
  S_R = max(un_R + c_R, vel[1] + c)

  m_L   = rho_L * (S_L - un_L)
  m_R   = rho_R * (S_R - un_R)
  Sstar = (un_L + un_R) / 2 + (P_R - P_L - (m_L + m_R) * (un_R - un_L) / 2) / (m_L - m_R)
  return S_L, Sstar, S_R, c_L, c_R
end

# U*_K - U_K across side K's outer wave at speed S, the star state
# chi (U_K + (0, rho (S* - u), 0..., (S* - u)(rho S* + p/(S - u)), 0...)),
# chi = (S - u)/(S - S*), written as one factor (S* - u)/(S - S*) of the side's
# state with its normal momentum rho S and its energy E + rho S* (S - u) + p.
@inline function hllcStarJump(physics::NavierStokes{D,NS,NZ}, u, v, S, Sstar) where {D,NS,NZ}
  L   = layout(physics)
  rho = u[L.irho]
  un  = v[L.iu[1]]
  w   = (Sstar - un) / (S - Sstar)

  mom = SmallVec(i -> i == 1 ? w * rho * S : w * u[L.irhou[i]], Val(D))
  E   = w * (u[L.irhoEt] + rho * Sstar * (S - un) + v[L.iP])
  Ss  = SmallVec(k -> w * u[L.irhoS[k]], Val(NS))
  return vcat(SmallVec((w * rho, mom.data..., E)), Ss)
end

"""
    KEEPFlux()

Kuya, Totani and Kawai's kinetic-energy- and entropy-preserving split form
[KuyaTotaniKawai2018](@cite), a central flux with no dissipation: its convective
terms move no kinetic energy, and it keeps a pressure equilibrium wherever the
gas's heat capacities do not vary. For a flow the mesh resolves, under
`CellStates()` and `SSPRK3`, or at high order on the finite-difference space.
"""
struct KEEPFlux <: FluxScheme end
isSplitForm(::KEEPFlux) = true

# Kuya, Totani & Kawai's kinetic-energy- and entropy-preserving split of the
# convective terms: a central flux with no dissipation, for a flow the mesh
# resolves. The mass flux is {rho}{u_n}; the momentum is the mass flux times the
# mean velocity plus the mean pressure, so the convective terms move no kinetic
# energy; the energy carries the kinetic energy as the mass flux times u_L.u_R/2,
# the pressure's work as (p_L u_nR + p_R u_nL)/2 and the internal energy as
# {rho e}{u_n}, which with each scalar carried as {rho S}{u_n} keeps a pressure
# equilibrium wherever the gas's heat capacities do not vary (Shima et al.).
@inline function numericalFlux(::KEEPFlux, physics::NavierStokes{D,NS,NZ}, uL, vL, uR, vR,
                               aux) where {D,NS,NZ}
  L     = layout(physics)
  unL   = vL[L.iu[1]]
  unR   = vR[L.iu[1]]
  un    = (unL + unR) / 2
  pL    = vL[L.iP]
  pR    = vR[L.iP]
  mdot  = (uL[L.irho] + uR[L.irho]) / 2 * un
  rhoeL = uL[L.irhoEt] - uL[L.irho] * vL[L.iu2] / 2
  rhoeR = uR[L.irhoEt] - uR[L.irho] * vR[L.iu2] / 2
  E     = mdot * kineticProduct(vL, vR, L, Val(D)) / 2 + (pL * unR + pR * unL) / 2 +
          (rhoeL + rhoeR) / 2 * un
  mom   = splitMomentum(mdot, vL, vR, (pL + pR) / 2, L, Val(D))
  S     = SmallVec(k -> (uL[L.irhoS[k]] + uR[L.irhoS[k]]) / 2 * un, Val(NS))
  return vcat(SmallVec((mdot, mom.data..., E)), S)
end

"""
    RanochaFlux()

Ranocha's entropy-conservative, kinetic-energy-preserving flux for an ideal gas
[Ranocha2020](@cite), on logarithmic means: its convective terms produce no
entropy, move no kinetic energy and keep a pressure equilibrium. Any other gas
is refused.
"""
struct RanochaFlux <: FluxScheme end
isSplitForm(::RanochaFlux) = true

# Ranocha's entropy-conservative, kinetic-energy-preserving flux for an ideal
# gas: the mass flux the logarithmic mean density times the mean normal
# velocity, the momentum as KEEPFlux's, and the energy the mass flux times
# 1/((gamma - 1) {rho/p}_log) + u_L.u_R/2 plus the pressure's work. The
# convective terms then produce no entropy and move no kinetic energy, and a
# pressure equilibrium is kept. Each scalar rides the mass flux with its mean.
@inline function numericalFlux(::RanochaFlux, physics::NavierStokes{D,NS,NZ}, uL, vL, uR, vR,
                               aux) where {D,NS,NZ}
  L     = layout(physics)
  gamma = physics.thermo.gamma
  unL   = vL[L.iu[1]]
  unR   = vR[L.iu[1]]
  un    = (unL + unR) / 2
  rhoL  = uL[L.irho]
  rhoR  = uR[L.irho]
  pL    = vL[L.iP]
  pR    = vR[L.iP]
  mdot  = logMean(rhoL, rhoR) * un
  E     = mdot * (1 / ((gamma - 1) * logMean(rhoL / pL, rhoR / pR)) +
                  kineticProduct(vL, vR, L, Val(D)) / 2) + (pL * unR + pR * unL) / 2
  mom   = splitMomentum(mdot, vL, vR, (pL + pR) / 2, L, Val(D))
  S     = SmallVec(k -> mdot * (vL[L.iS[k]] + vR[L.iS[k]]) / 2, Val(NS))
  return vcat(SmallVec((mdot, mom.data..., E)), S)
end

# Entropy conservation is the ideal gas's, whose entropy the flux is written for.
fluxRefusal(::RanochaFlux, physics::NavierStokes) =
  physics.thermo isa IdealGas ? nothing :
  "RanochaFlux conserves an ideal gas's entropy and is written for one; " *
  stableName(physics.thermo) * " takes KEEPFlux."

# u_L.u_R, the kinetic energy's mean a split flux carries.
@inline function kineticProduct(vL, vR, L, ::Val{D}) where {D}
  k = vL[L.iu[1]] * vR[L.iu[1]]
  for i = 2:D
    k += vL[L.iu[i]] * vR[L.iu[i]]
  end
  return k
end

# The split momentum flux: the mass flux times the mean velocity, and the mean
# pressure along the face's normal, the face frame's first axis.
@inline splitMomentum(mdot, vL, vR, p, L, ::Val{D}) where {D} =
  SmallVec(i -> mdot * (vL[L.iu[i]] + vR[L.iu[i]]) / 2 + (i == 1 ? p : zero(p)), Val(D))

# The logarithmic mean (a - b)/(ln a - ln b), written (a - b)/(2 atanh f) with
# f = (a - b)/(a + b): swapping a and b negates both and atanh is odd, so it is
# symmetric exactly, and it is accurate however close a and b are.
@inline logMean(a, b) = a == b ? a : (a - b) / (2 * atanh((a - b) / (a + b)))

"""
    setConservedFromPrimitive!(physics, U, c, rho, vel, T, Y; Z = zeros(nPassive),
                               K = zeros(nModel))

Set cell `c`'s row of the conserved state `U` from its density, velocity,
temperature, composition `Y`, passive scalars `Z` and a subgrid model's scalars
`K`, such as `KEquation`'s subgrid energy, through the gas.
"""
function setConservedFromPrimitive!(physics::NavierStokes{D,NS,NZ}, U, c, rho, vel, T, Y;
                                    Z = zeros(NZ), K = zeros(nModelScalars(physics))) where {D,NS,NZ}
  L = layout(physics)
  
  e = internalEnergy(physics.thermo; rho=rho, T=T, Y=Y)
  vel2 = zero(rho)
  for i in 1:D
    vel2 += vel[i]^2
  end
  
  U[c, L.irho] = rho
  
  for i in 1:D
    U[c, L.irhou[i]] = rho * vel[i]
  end
  
  U[c, L.irhoEt] = rho * (e + 0.5 * vel2)
  
  for i in 1:nComposition(physics)
    U[c, L.irhoY[i]] = rho * Y[i]
  end
  for i in 1:NZ
    U[c, L.irhoZ[i]] = rho * Z[i]
  end
  for i in 1:nModelScalars(physics)
    U[c, L.irhoK[i]] = rho * K[i]
  end

  return
end
