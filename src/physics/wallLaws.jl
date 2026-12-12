# The law of the wall: the mean velocity parallel to a wall in wall units, u+,
# against the distance from it in wall units, y+, and the friction velocity a
# wall model takes from the velocity at a distance. Pointwise, for a loop body:
# each solve is Newton's method from a guess on the root's convex side, so it
# converges monotonically, under a fixed cap on its iterations.

abstract type WallLaw end

"""
    Spalding(; kappa = 0.4, B = 5.5)

Spalding's single formula for the law of the wall [Spalding1961](@cite), one
expression through the viscous sublayer, the buffer layer and the log layer:
`y+ = u+ + e^(-kappa B) (e^(kappa u+) - 1 - kappa u+ - (kappa u+)^2/2 - (kappa u+)^3/6)`,
`y+` the distance from the wall and `u+` the mean velocity parallel to it, each
in wall units. Far from the wall it is the log law
`u+ = ln(y+)/kappa + B`, near it `u+ = y+`. The constants are Spalding's.
"""
struct Spalding <: WallLaw
  kappa :: Float64
  B     :: Float64
end

Spalding(; kappa::Real = 0.4, B::Real = 5.5) = Spalding(Float64(kappa), Float64(B))

"""
    Reichardt(; kappa = 0.4, c = 7.8, eta = 11.0, b = 0.33)

Reichardt's law of the wall [Reichardt1951](@cite), explicit in the distance:
`u+ = ln(1 + kappa y+)/kappa + c (1 - e^(-y+/eta) - (y+/eta) e^(-b y+))`, the
constants his, `c` making the log law's `B` 5.5 at `kappa = 0.4`.
"""
struct Reichardt <: WallLaw
  kappa :: Float64
  c     :: Float64
  eta   :: Float64
  b     :: Float64
end

Reichardt(; kappa::Real = 0.4, c::Real = 7.8, eta::Real = 11.0, b::Real = 0.33) =
  Reichardt(Float64(kappa), Float64(c), Float64(eta), Float64(b))

"""
    LogLaw(; kappa = 0.4, B = 5.5)

The law of the wall in two layers: `u+ = y+` in the viscous sublayer and
`u+ = ln(y+)/kappa + B` beyond, meeting where the two are equal, near
`y+ = 11`.
"""
struct LogLaw <: WallLaw
  kappa :: Float64
  B     :: Float64
end

LogLaw(; kappa::Real = 0.4, B::Real = 5.5) = LogLaw(Float64(kappa), Float64(B))

"""
    MixingLength(; kappa = 0.41, Aplus = 17.0, Prt = 0.9, points = 24)

The law of the wall of an equilibrium layer [CabotMoin2000](@cite): the total
stress constant across it, `(nu + nu_t) dU/dy = u_tau^2`, the eddy viscosity a
mixing length's damped as van Driest's, `nu_t = kappa y u_tau D`,
`D = (1 - e^(-y+/A+))^2`, Kawai and Larsson's constants
[KawaiLarsson2012](@cite). So `u+ = int_0^y+ dy'/(1 + kappa y' D)` and, for a
temperature carried with the turbulent Prandtl number `Prt`,
`T+ = int_0^y+ dy'/(1/Pr + kappa y' D / Prt)`. Each is integrated by the
midpoint rule on `points` intervals equal in `log(1 + y+/y0+)`, `y0+` half a
wall unit, so the viscous sublayer is resolved at any distance; at 24 points
the integral is within 3e-4 of its exact value from `y+ = 0.1` to `1e6`.
`EquilibriumWall` solves the same layer with the density and viscosity varying
across it.
"""
struct MixingLength{N} <: WallLaw
  kappa :: Float64
  Aplus :: Float64
  Prt   :: Float64
end

function MixingLength(; kappa::Real = 0.41, Aplus::Real = 17.0, Prt::Real = 0.9, points::Integer = 24)
  points >= 4 || error("MixingLength: points is ", points, "; give at least 4.")
  return MixingLength{Int(points)}(Float64(kappa), Float64(Aplus), Float64(Prt))
end

# Where the mixing-length law's grid starts its geometric growth, in wall units.
const MIXING_LENGTH_ORIGIN = 0.5

# The most Newton steps a solve takes. Each starts on its root's convex side
# and takes a few, more only near round-off, where it stops on its own test.
const WALL_LAW_ITERATIONS = 60

"""
    velocityPlus(law, yPlus)

The mean velocity parallel to a wall in wall units, `u+`, at the distance
`yPlus` in wall units under the law of the wall `law`.
"""
function velocityPlus(law::Spalding, yPlus::T) where {T<:AbstractFloat}
  yPlus > zero(T) || return zero(T)
  kappa, E = convert(T, law.kappa), convert(T, exp(-law.kappa * law.B))
  # Right of the root: y+ itself, or the log law's value three e-folds of the
  # exponential beyond, whichever is less.
  u = min(yPlus, log(max(yPlus, one(T))) / kappa + convert(T, law.B) + 3 / kappa)
  for _ = 1 : WALL_LAW_ITERATIONS
    s, ds = spaldingY(u, kappa, E)
    du = (s - yPlus) / ds
    u -= du
    abs(du) <= 4 * eps(T) * u && break
  end
  return u
end

velocityPlus(law::Reichardt, yPlus::T) where {T<:AbstractFloat} = reichardtU(law, yPlus)[1]

function velocityPlus(law::MixingLength, yPlus::T) where {T<:AbstractFloat}
  yPlus > zero(T) || return zero(T)
  return mixingIntegral(law, yPlus, one(T), convert(T, law.kappa))[1]
end

function velocityPlus(law::LogLaw, yPlus::T) where {T<:AbstractFloat}
  kappa, B = convert(T, law.kappa), convert(T, law.B)
  return yPlus <= logLawCrossing(kappa, B) ? yPlus : log(yPlus) / kappa + B
end

"""
    distancePlus(law::Spalding, uPlus)

Spalding's formula as he wrote it, the distance from the wall in wall units,
`y+`, at which the mean velocity is `uPlus` in wall units.
"""
distancePlus(law::Spalding, uPlus::T) where {T<:AbstractFloat} =
  spaldingY(uPlus, convert(T, law.kappa), convert(T, exp(-law.kappa * law.B)))[1]

# Spalding's y+ and its derivative at u+, the bracket's terms summed as the
# exponential's series from the fourth power on where kappa u+ is small, so the
# difference of nearly equal terms does not lose the viscous sublayer's digits.
@inline function spaldingY(u::T, kappa::T, E::T) where {T}
  k = kappa * u
  tail, dtail = if k < convert(T, 0.5)
    # e^k - 1 - k - k^2/2 - k^3/6, the terms from k^4/4!, and its derivative,
    # the terms from k^3/3!.
    term = k * k * k / 6
    t, dt = zero(T), term
    for n = 4 : 24
      term *= k / n
      t  += term
      dt += term
    end
    t, dt
  else
    e = exp(k)
    e - 1 - k - k * k / 2 - k * k * k / 6, e - 1 - k - k * k / 2
  end
  return u + E * tail, 1 + E * kappa * dtail
end

# Reichardt's u+ and its derivative at y+.
@inline function reichardtU(law::Reichardt, y::T) where {T}
  kappa, c, eta, b = convert(T, law.kappa), convert(T, law.c), convert(T, law.eta), convert(T, law.b)
  ea, eb = exp(-y / eta), exp(-b * y)
  u  = log(1 + kappa * y) / kappa + c * (1 - ea - (y / eta) * eb)
  du = 1 / (1 + kappa * y) + c * (ea / eta - eb / eta + b * (y / eta) * eb)
  return u, du
end

# The mixing-length law's integral of 1/(a + c y D(y)) from the wall to 'h' in
# wall units, and its derivative in 'h': the midpoint rule on intervals equal
# in xi = log(1 + y/y0) / log(1 + h/y0), the integrand times dy/dxi, which is
# nearly constant in the log layer.
@inline function mixingIntegral(law::MixingLength{N}, h::T, a::T, c::T) where {N,T}
  y0 = convert(T, MIXING_LENGTH_ORIGIN)
  A  = convert(T, law.Aplus)
  L  = log1p(h / y0)
  dL = 1 / (y0 + h)
  s, ds = zero(T), zero(T)
  for j = 1 : N
    xi  = (2j - 1) / convert(T, 2N)
    y   = y0 * expm1(L * xi)
    w   = y + y0
    E   = exp(-y / A)
    D   = (1 - E) * (1 - E)
    den = a + c * y * D
    g   = 1 / den
    dg  = -c * (D + y * 2 * (1 - E) * E / A) / (den * den)
    s  += w * g
    ds += dL * w * g + L * xi * w * dL * (g + w * dg)
  end
  return s * L / N, ds / N
end

# Where the two layers of the log law meet: y+ = ln(y+)/kappa + B, by Newton's
# method from 11, a few steps.
@inline function logLawCrossing(kappa::T, B::T) where {T}
  y = convert(T, 11)
  for _ = 1 : WALL_LAW_ITERATIONS
    dy = (y - log(y) / kappa - B) / (1 - 1 / (kappa * y))
    y -= dy
    abs(dy) <= 4 * eps(T) * y && break
  end
  return y
end

"""
    frictionVelocity(law, U, y, nu)

The friction velocity `u_tau` at which the law of the wall `law` gives the mean
velocity `U` parallel to the wall at the distance `y` from it, `nu` the
kinematic viscosity there: the root of `U/u_tau = u+(y u_tau/nu)`. The wall's
shear stress is then `rho u_tau^2`. Zero where `U` is.
"""
function frictionVelocity(law::Spalding, U::T, y::T, nu::T) where {T<:AbstractFloat}
  U > zero(T) || return zero(T)
  kappa, E = convert(T, law.kappa), convert(T, exp(-law.kappa * law.B))
  Re = U * y / nu
  # u+ y+(u+) = Re, convex and increasing in u+; from the right of its root,
  # sqrt(Re), where y+ >= u+ makes the product at least Re, or the log law's
  # value three e-folds beyond, whichever is less.
  u = min(sqrt(Re), log(max(Re, one(T))) / kappa + convert(T, law.B) + 3 / kappa)
  for _ = 1 : WALL_LAW_ITERATIONS
    s, ds = spaldingY(u, kappa, E)
    du = (u * s - Re) / (s + u * ds)
    u -= du
    abs(du) <= 4 * eps(T) * u && break
  end
  return U / u
end

function frictionVelocity(law::LogLaw, U::T, y::T, nu::T) where {T<:AbstractFloat}
  U > zero(T) || return zero(T)
  kappa, B = convert(T, law.kappa), convert(T, law.B)
  Re = U * y / nu
  yc = logLawCrossing(kappa, B)
  Re <= yc * yc && return sqrt(U * nu / y)
  # u = ln(Re/u)/kappa + B, increasing in u, from the right of its root.
  u = log(Re) / kappa + B
  for _ = 1 : WALL_LAW_ITERATIONS
    du = (u - log(Re / u) / kappa - B) / (1 + 1 / (kappa * u))
    u -= du
    abs(du) <= 4 * eps(T) * u && break
  end
  return U / u
end

function frictionVelocity(law::Union{Reichardt,MixingLength}, U::T, y::T, nu::T) where {T<:AbstractFloat}
  U > zero(T) || return zero(T)
  return U / lawAndSlope(law, bracketedDistance(law, U * y / nu))[1]
end

# The distance in wall units at which y+ u+(y+) is the distance's Reynolds
# number 'Re', for a law whose u+ is explicit in y+, u+ and its derivative
# ('lawAndSlope'), increasing in y+. Near the wall Reichardt's u+ is y+ to
# within a part in a thousand, a little above it, and beyond it below, and the
# mixing length's below it everywhere, so the root lies above half of sqrt(Re),
# and below Re where u+ >= 1 or twice sqrt(Re). Newton's step from sqrt(Re),
# kept inside the bracket by bisection.
function bracketedDistance(law, Re::T) where {T}
  lo, hi = sqrt(Re) / 2, max(Re, 2 * sqrt(Re))
  yp = sqrt(Re)
  for _ = 1 : WALL_LAW_ITERATIONS
    u, du = lawAndSlope(law, yp)
    f = yp * u - Re
    f > zero(T) ? (hi = yp) : (lo = yp)
    step = yp - f / (u + yp * du)
    next = lo < step < hi ? step : (lo + hi) / 2
    abs(next - yp) <= 4 * eps(T) * yp && (yp = next; break)
    yp = next
  end
  return yp
end

@inline lawAndSlope(law::Reichardt, y) = reichardtU(law, y)
@inline lawAndSlope(law::MixingLength, y::T) where {T} = mixingIntegral(law, y, one(T), convert(T, law.kappa))

# The law of the wall's shear on the flow beside a wall, as the momentum flux
# out of the flow through it per unit area, 'rho u_tau^2' along the velocity
# parallel to the wall, and the friction velocity: 'rel' the velocity less the
# wall's, 'n' a unit normal of the wall, 'y' the distance from it and 'nu' the
# kinematic viscosity. Its magnitude over 'rho' is the friction velocity
# squared, and 'U_t' the velocity's magnitude parallel to the wall.
@inline function wallShearFlux(law::WallLaw, rho::T, rel::SmallVec{D,T}, n::SmallVec{D,T}, y::T,
                               nu::T) where {D,T}
  ut   = rel - dot(rel, n) * n
  Ut   = sqrt(dot(ut, ut))
  utau = frictionVelocity(law, Ut, y, nu)
  Fm   = Ut > zero(T) ? (rho * utau * utau / Ut) * ut : SmallVec(_ -> zero(T), Val(D))
  return Fm, utau, Ut
end

"""
    Kader()

Kader's temperature law of the wall [Kader1981](@cite), near the wall:
`T+ = Pr y+ e^(-G) + (2.12 ln(1 + y+) + beta(Pr)) e^(-1/G)`, with
`G = 0.01 (Pr y+)^4 / (1 + 5 Pr^3 y+)` and
`beta(Pr) = (3.85 Pr^(1/3) - 1.3)^2 + 2.12 ln(Pr)`, `Pr` the molecular Prandtl
number and `T+ = (T_w - T) rho c_p u_tau / q_w`: the conduction law in the
viscous sublayer, the log law beyond. His outer factors in the distance over
the layer's thickness are one at the wall and left out.
"""
struct Kader end

"""
    temperaturePlus(law, yPlus, Pr)

The temperature difference from the wall in wall units,
`T+ = (T_w - T) rho c_p u_tau / q_w`, at the distance `yPlus` in wall units under
the thermal law of the wall `law`, `Pr` the molecular Prandtl number.
"""
function temperaturePlus(law::MixingLength, yPlus::T, Pr::T) where {T<:AbstractFloat}
  yPlus > zero(T) || return zero(T)
  return mixingIntegral(law, yPlus, 1 / Pr, convert(T, law.kappa) / convert(T, law.Prt))[1]
end

function temperaturePlus(::Kader, yPlus::T, Pr::T) where {T<:AbstractFloat}
  py   = Pr * yPlus
  G    = convert(T, 0.01) * py^4 / (1 + 5 * Pr^3 * yPlus)
  beta = (convert(T, 3.85) * cbrt(Pr) - convert(T, 1.3))^2 + convert(T, 2.12) * log(Pr)
  return py * exp(-G) + (convert(T, 2.12) * log(1 + yPlus) + beta) * exp(-1 / G)
end
