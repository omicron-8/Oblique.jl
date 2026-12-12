# A body force the same in every cell: the mean pressure gradient a periodic
# channel cannot hold in its periodic pressure, on an incompressible flow as its
# 'force' and on a compressible one as its 'source'.

"""
    UniformForce(f)

A body force the same in every cell, `f` a vector in N/m³, a force per unit
volume: the mean pressure gradient a periodic channel cannot hold in its
periodic pressure. A constant force fixes a channel's wall shear, and its
friction Reynolds number, exactly.

On an incompressible flow it is the physics' `force`, entering where the cell
velocity's correction reads it, the momentum equation's explicit part under
`CellGradient()` and a face flux beside a buoyancy model's under
`FaceReconstruction()` or `SymmetryPreserving()`, so under each a fluid at rest
in a closed box holds it with the pressure `f . x` and does not move. On a
compressible flow it is the physics' `source`, `rho f` on the momentum and the
work it does, `rho f . u`, on the total energy.
"""
struct UniformForce{D,T} <: BodyForce
  force :: SmallVec{D,T}
end

function UniformForce(f)
  v = Float64.(collect(f))
  return UniformForce{length(v),Float64}(convert(SmallVec{length(v),Float64}, v))
end

withFloatType(::Type{T}, f::UniformForce{D}) where {T,D} = UniformForce{D,T}(convert(SmallVec{D,T}, f.force))

checkSource(f::UniformForce{FD}, physics::NavierStokes{D}) where {FD,D} =
  FD == D || error("UniformForce: the force has ", FD, " component(s) for a ", D, "D flow.")

function addSource!(source::UniformForce{FD}, physics::NavierStokes{D}, U, V, S, mask, exec,
                    stage) where {FD,D}
  L = layout(physics)
  f = source.force
  forEachCell(exec, axes(U, 1)) do c
    mask[c] || return
    rho  = U[c, L.irho]
    work = zero(rho)
    for d = 1 : D
      S[c, L.irhou[d]] += rho * f[d]
      work += f[d] * V[c, L.iu[d]]
    end
    S[c, L.irhoEt] += rho * work
  end
  return
end

"""
    Gravity(g)

Gravitational acceleration `g`, a vector in m/s², producing the variable-density
body force `rho g` on a low-Mach flow. The pressure column holds
`p_rgh = p - rho (g . x)` and `-(g . x) grad(rho)` enters as a face flux, so a
stratified gas at rest is balanced face by face on any mesh. Requires
`velocityCorrection = FaceReconstruction()` or `SymmetryPreserving()`.
"""
struct Gravity{D,T} <: BodyForce
  gravity :: SmallVec{D,T}
end

function Gravity(g)
  v = Float64.(collect(g))
  return Gravity{length(v),Float64}(convert(SmallVec{length(v),Float64}, v))
end

withFloatType(::Type{T}, f::Gravity{D}) where {T,D} =
  Gravity{D,T}(convert(SmallVec{D,T}, f.gravity))

checkForce(f::Gravity{FD}, D) where {FD} =
  FD == D || error("Gravity: gravity has ", FD, " component(s) for a ", D, "D flow.")
