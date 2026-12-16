
# Transient diffusion and heat conduction.
# The diffusion physics has its own Fourier-number time step and implicit scheme
# while sharing grids, boundaries, workspaces, execution backends and linear
# solvers.


"""
    ConstantDiffusion(; lambda, rhoCapacity)

A constant conductivity `lambda`, in W/(m K), and heat capacity per unit volume
`rhoCapacity`, in J/(m³ K). The conditions that read a conductivity read it here.
"""
@kwdef struct ConstantDiffusion{T} <: DiffusionModel
  lambda      :: T  # constant conductivity
  rhoCapacity :: T  # constant density * heat capacity
end

"""
    thermalDiffusivity(model)

The diffusivity `lambda / rhoCapacity`, in m²/s.
"""
@inline thermalDiffusivity(model::ConstantDiffusion) = model.lambda / model.rhoCapacity

withFloatType(::Type{T}, m::ConstantDiffusion) where {T} = ConstantDiffusion{T}(m.lambda, m.rhoCapacity)

# Diffusion equation.


"""
    Diffusion(model)

Transient heat conduction, `rho c dT/dt = div(lambda grad T)`, or any diffusion
of one variable, `model` giving its conductivity and capacity. `U` has one
column. Its space is `DiffusionFV`, and its step a Fourier number,
`StepControl(fo = ...)`.
"""
struct Diffusion{DM<:DiffusionModel}
  model :: DM
end

withFloatType(::Type{T}, d::Diffusion) where {T} = Diffusion(withFloatType(T, d.model))

# The physics has no dimension of its own, so the run's grid gives it.
equationSignature(problem::Problem{<:Diffusion,<:DiffusionFV}, scheme, ::Type{T},
                  dim) where {T} = join((
  "Diffusion", "dim $dim", "float $T", "model " * stableName(problem.physics.model),
  "DiffusionFV", "faceGradient " * stableName(problem.space.faceGradient),
  "march " * stableName(scheme)), "; ")

# One variable, and no primitive variables; generic boundaries and fields call these.
@inline nVars(::Diffusion)  = 1
@inline nPrims(::Diffusion) = 0
@inline primitives(::Diffusion, u::SmallVec{1,T}) where {T} = SmallVec{0,T}(())

@inline function updatePrimitive!(::Diffusion, U, V, c::Integer)
  nothing
end

function updatePrimitives!(::Diffusion, U, V, mask, exec)
  nothing
end

# These boundary conditions use U_ghost = a*U_interior + b, shared by explicit
# fills and implicit rows through ghostCoefficients.

# A fixed temperature is 'FixedValue' ('boundaries.jl').

"""
    HeatTranCoef(; h, T_ambient)

Convective heat transfer to surroundings at `T_ambient`, with the coefficient
`h` in W/(m² K): the ghost `T_c + Bi (T_ambient - T_c)`, `Bi = h dx / lambda`
from the boundary-normal width `dx`.
"""
struct HeatTranCoef <: BoundaryCondition
  h         :: Float64
  T_ambient :: Float64
end

HeatTranCoef(; h, T_ambient) = HeatTranCoef(h, T_ambient)

# T_ghost = (1-Bi)*T_c + Bi*T_ambient
function ghostCoefficients(bd::HeatTranCoef, physics::Diffusion, dx)
  Bi = bd.h * dx / physics.model.lambda
  return (1.0 - Bi, Bi * bd.T_ambient)
end

"""
    FixedFlux(; qdot)

A heat flux `qdot` into the domain, in W/m²: the ghost `T_c + qdot dx / lambda`.
"""
struct FixedFlux <: BoundaryCondition
  qdot   :: Float64
end

FixedFlux(; qdot) = FixedFlux(qdot)

# T_ghost = T_c + qdot*dx/lambda
ghostCoefficients(bd::FixedFlux, physics::Diffusion, dx) =
  (1.0, bd.qdot * dx / physics.model.lambda)

# The heat through a notional solid ('ConjugateWall'), the conductivity beside
# it the model's.
ghostCoefficients(bd::ConjugateWall, physics::Diffusion, dx) =
  conjugateCoefficients(bd, physics.model.lambda, dx)

boundaryRefusal(::ConjugateWall, ::Diffusion, grid, name) = nothing
