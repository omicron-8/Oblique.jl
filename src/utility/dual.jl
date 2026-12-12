# A number and its derivative in one variable: forward-mode differentiation
# through code written for any number type, as the rate code and the species'
# polynomials are. What the stiff integrator's Jacobian takes of the
# temperature, a falloff's third body and a pressure-dependent rate's pressure.
# Comparisons and min and max read the value alone.
struct Dual{T<:Real} <: Real
  v :: T
  d :: T
end

Dual(v::Real, d::Real) = Dual(promote(v, d)...)

@inline value(x::Dual) = x.v
@inline value(x::Real) = x
@inline partial(x::Dual) = x.d
@inline partial(x::Real) = zero(x)

Base.convert(::Type{Dual{T}}, x::Dual) where {T} = Dual{T}(convert(T, x.v), convert(T, x.d))
Base.convert(::Type{Dual{T}}, x::Real) where {T} = Dual{T}(convert(T, x), zero(T))
Base.promote_rule(::Type{Dual{T}}, ::Type{S}) where {T,S<:Real} = Dual{promote_type(T, S)}
Base.promote_rule(::Type{Dual{T}}, ::Type{Dual{S}}) where {T,S} = Dual{promote_type(T, S)}

Base.zero(::Type{Dual{T}}) where {T} = Dual{T}(zero(T), zero(T))
Base.one(::Type{Dual{T}}) where {T} = Dual{T}(one(T), zero(T))
Base.zero(x::Dual) = zero(typeof(x))
Base.one(x::Dual) = one(typeof(x))
Base.floatmin(::Type{Dual{T}}) where {T} = Dual{T}(floatmin(T), zero(T))
Base.floatmax(::Type{Dual{T}}) where {T} = Dual{T}(floatmax(T), zero(T))
Base.eps(::Type{Dual{T}}) where {T} = Dual{T}(eps(T), zero(T))

@inline Base.:+(a::Dual, b::Dual) = Dual(a.v + b.v, a.d + b.d)
@inline Base.:-(a::Dual, b::Dual) = Dual(a.v - b.v, a.d - b.d)
@inline Base.:*(a::Dual, b::Dual) = Dual(a.v * b.v, a.d * b.v + a.v * b.d)
@inline Base.:/(a::Dual, b::Dual) = Dual(a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v))
@inline Base.:-(a::Dual) = Dual(-a.v, -a.d)
@inline Base.:+(a::Dual) = a

@inline Base.:+(a::Dual, b::Real) = Dual(a.v + b, a.d)
@inline Base.:+(a::Real, b::Dual) = Dual(a + b.v, b.d)
@inline Base.:-(a::Dual, b::Real) = Dual(a.v - b, a.d)
@inline Base.:-(a::Real, b::Dual) = Dual(a - b.v, -b.d)
@inline Base.:*(a::Dual, b::Real) = Dual(a.v * b, a.d * b)
@inline Base.:*(a::Real, b::Dual) = Dual(a * b.v, a * b.d)
@inline Base.:/(a::Dual, b::Real) = Dual(a.v / b, a.d / b)
@inline Base.:/(a::Real, b::Dual) = (q = a / b.v; Dual(q, -q * b.d / b.v))

# An exponential that underflows to zero has no slope, whatever its argument's:
# a falloff's exp(-T/T3) with T3 zero is zero, not zero times infinity.
@inline Base.exp(a::Dual) = (e = exp(a.v); Dual(e, iszero(e) ? zero(e) : e * a.d))
@inline Base.exp10(a::Dual) = (e = exp10(a.v); Dual(e, e * log(oftype(a.v, 10)) * a.d))
@inline Base.log(a::Dual) = Dual(log(a.v), a.d / a.v)
@inline Base.log10(a::Dual) = Dual(log10(a.v), a.d / (a.v * log(oftype(a.v, 10))))
@inline Base.sqrt(a::Dual) = (r = sqrt(a.v); Dual(r, a.d / (2 * r)))
@inline Base.abs(a::Dual) = a.v < 0 ? -a : a
@inline Base.:^(a::Dual, n::Integer) = Dual(a.v^n, n * a.v^(n - 1) * a.d)
@inline Base.:^(a::Dual, p::AbstractFloat) = Dual(a.v^p, p * a.v^(p - 1) * a.d)

@inline Base.:<(a::Dual, b::Dual) = a.v < b.v
@inline Base.:<(a::Dual, b::Real) = a.v < b
@inline Base.:<(a::Real, b::Dual) = a < b.v
@inline Base.:<=(a::Dual, b::Dual) = a.v <= b.v
@inline Base.:<=(a::Dual, b::Real) = a.v <= b
@inline Base.:<=(a::Real, b::Dual) = a <= b.v
@inline Base.:(==)(a::Dual, b::Dual) = a.v == b.v
@inline Base.:(==)(a::Dual, b::AbstractFloat) = a.v == b
@inline Base.:(==)(a::AbstractFloat, b::Dual) = a == b.v
@inline Base.isless(a::Dual, b::Dual) = isless(a.v, b.v)
@inline Base.min(a::Dual, b::Dual) = b.v < a.v ? b : a
@inline Base.max(a::Dual, b::Dual) = b.v > a.v ? b : a
@inline Base.isfinite(a::Dual) = isfinite(a.v) && isfinite(a.d)
@inline Base.isnan(a::Dual) = isnan(a.v) || isnan(a.d)
