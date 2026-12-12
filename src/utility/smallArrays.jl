# Small static arrays: 'SmallVec', 'SmallMat', and the face frames built from them.
# Nothing here depends on a mesh or equation.

using LinearAlgebra

# Small static vector. Use replaceindex(a, i, x) to change one element.

"""
    SmallVec(x1, x2, ...)
    SmallVec(v::AbstractVector)

A vector whose length is part of its type, held in registers or on the stack.
A geometry accessor answers with one, `cellCentroid(grid, c)` for instance, and
a pointwise routine takes a cell's state as one. It indexes and does
arithmetic as any vector; it is immutable.
"""
struct SmallVec{N,T} <: AbstractVector{T}
  data::NTuple{N,T}
end

SmallVec(xs::Vararg{T,N}) where {T,N} = SmallVec{N,T}(xs)
SmallVec() = SmallVec{0,Union{}}(())
SmallVec(::Tuple{}) = SmallVec{0,Union{}}(())

function SmallVec(xs::Vararg{Any,N}) where {N}
  if N==0 return SmallVec() end
  ys = promote(xs...)
  T = eltype(ys)
  return SmallVec{N,T}(ys)
end

function SmallVec(v::AbstractVector{T}) where T  # slow, only here for convenience
  N = length(v)
  return SmallVec{N,T}(ntuple(i -> v[i], N))
end

# Convert an ordinary vector to a compile-time-sized SmallVec.
function Base.convert(::Type{SmallVec{N,T}}, v::AbstractVector) where {N,T}
  # A constant message: a device compiles this too, and cannot build a string.
  length(v) == N ||
    throw(DimensionMismatch("a SmallVec takes a vector of its own length"))
  return SmallVec{N,T}(ntuple(i -> convert(T, v[i]), Val(N)))
end

@inline function SmallVec(f::Function, ::Val{N}) where {N}
  if N==0 return SmallVec() end
  SmallVec(ntuple(f, Val(N)))
end

Base.size(::SmallVec{N,T}) where {N,T} = (N,)
Base.length(::SmallVec{N,T}) where {N,T} = N
Base.getindex(v::SmallVec, i::Int) = v.data[i]
Base.IndexStyle(::Type{<:SmallVec}) = IndexLinear()
Base.firstindex(::SmallVec) = 1
Base.lastindex(::SmallVec{N,T}) where {N,T} = N

# The i:th element, 1 <= i <= N, found by comparing i with every index. Each
# read is at a constant index: a tuple held in a kernel argument and indexed at a
# run-time index makes a device compiler copy the whole argument to local memory,
# once per thread.
@inline pick(v::SmallVec, i::Integer) = _pick(v.data, i, 1)
@inline _pick(t::Tuple{Any}, i, k) = t[1]
@inline _pick(t::Tuple, i, k) = ifelse(i == k, t[1], _pick(Base.tail(t), i, k + 1))

Base.Tuple(v::SmallVec) = v.data
Base.collect(v::SmallVec) = collect(v.data)
Base.convert(::Type{SmallVec{N,T}}, v::SmallVec{N,T}) where {N,T} = v
Base.convert(::Type{SmallVec{N,T}}, v::SmallVec{N}) where {N,T} =
  SmallVec{N,T}(ntuple(i -> convert(T, v[i]), Val(N)))
Base.convert(::Type{SmallVec{N,T}}, t::NTuple{N,T}) where {N,T} =
  SmallVec{N,T}(t)
Base.show(io::IO, v::SmallVec) = print(io, "SmallVec", v.data)

# Elementwise arithmetic.
Base.:+(a::SmallVec{N}, b::SmallVec{N}) where {N} =
  SmallVec(ntuple(j -> a[j] + b[j], Val(N)))
Base.:-(a::SmallVec{N}, b::SmallVec{N}) where {N} =
  SmallVec(ntuple(j -> a[j] - b[j], Val(N)))
Base.:-(a::SmallVec{N}) where {N} =
  SmallVec(ntuple(i -> -a[i], Val(N)))
Base.:*(a::Number, v::SmallVec{N}) where {N} =
  SmallVec(ntuple(i -> a * v[i], Val(N)))
Base.:*(v::SmallVec{N}, a::Number) where {N} =
  SmallVec(ntuple(i -> v[i] * a, Val(N)))
Base.:/(v::SmallVec{N}, a::Number) where {N} =
  SmallVec(ntuple(i -> v[i] / a, Val(N)))
Base.:\(a::Number, v::SmallVec{N}) where {N} =
  SmallVec(ntuple(i -> a \ v[i], Val(N)))
Base.sum(v::SmallVec{N}) where {N} =
  sum(v.data)

Base.:+(v::SmallVec{N}, a::Number) where {N} =
  SmallVec(ntuple(i -> v[i] + a, Val(N)))
Base.:+(a::Number, v::SmallVec{N}) where {N} =
  SmallVec(ntuple(i -> a + v[i], Val(N)))
Base.:-(v::SmallVec{N}, a::Number) where {N} =
  SmallVec(ntuple(i -> v[i] - a, Val(N)))
Base.:-(a::Number, v::SmallVec{N}) where {N} =
  SmallVec(ntuple(i -> a - v[i], Val(N)))

Base.iterate(v::SmallVec) = iterate(v.data)
Base.iterate(v::SmallVec, state) = iterate(v.data, state)
Base.eltype(::Type{SmallVec{N,T}}) where {N,T} = T
Base.axes(::SmallVec{N,T}) where {N,T} = (Base.OneTo(N),)

LinearAlgebra.dot(a::SmallVec{N}, b::SmallVec{N}) where {N} =
    sum(ntuple(i -> a[i] * b[i], Val(N)))

# v with the entries in the range r replaced by those of w.
@inline replaceRange(v::SmallVec{N}, r::UnitRange{Int}, w::SmallVec) where {N} =
  SmallVec(ntuple(k -> k in r ? w[k - first(r) + 1] : v[k], Val(N)))

# Joined end to end, element by element. A state is a short head and a block
# of scalars, and Julia's inference follows a splat of at most 32 elements
# ('max_tuple_splat'): '(a, b.data...)' with a longer block is built on the heap.
@inline Base.vcat(a::SmallVec{M}, b::SmallVec{N}) where {M,N} =
  SmallVec(ntuple(i -> i <= M ? a[i] : b[i - M], Val(M + N)))
@inline Base.vcat(a::SmallVec, b::SmallVec, c::SmallVec...) = vcat(vcat(a, b), c...)

function replaceindex(v::SmallVec{N,T}, i::Int, x::T) where {N,T}
  1 <= i <= N || throw(BoundsError(v, i))
  return SmallVec(ntuple(j -> j == i ? x : v.data[j], Val(N)))
end

# Small static square matrix, stored by ROWS because that is how a face frame
# is built: row one is the face normal.

struct SmallMat{N,T} <: AbstractMatrix{T}
  rows :: NTuple{N,SmallVec{N,T}}
end

SmallMat(rows::Vararg{SmallVec{N,T},N}) where {N,T} = SmallMat{N,T}(rows)

Base.size(::SmallMat{N,T}) where {N,T} = (N, N)
Base.IndexStyle(::Type{<:SmallMat}) = IndexCartesian()
@inline Base.getindex(A::SmallMat, i::Int, j::Int) = A.rows[i][j]
Base.show(io::IO, A::SmallMat) = print(io, "SmallMat", A.rows)

@inline Base.:*(A::SmallMat{N}, v::AbstractVector) where {N} =
  SmallVec(i -> sum(ntuple(j -> A.rows[i][j] * v[j], Val(N))), Val(N))

# The cross product on the stack. Same expression as LinearAlgebra's, so the
# face frames below are unchanged to the bit.
@inline LinearAlgebra.cross(a::SmallVec{3}, b::SmallVec{3}) =
  SmallVec(a[2]*b[3] - a[3]*b[2],
           a[3]*b[1] - a[1]*b[3],
           a[1]*b[2] - a[2]*b[1])


# Geometry utilities.

# The orthonormal basis whose first row is the normalised input vector. The
# three-dimensional basis is not unique.

@inline normalBasis(v, ::Val{1}) = SmallMat(SmallVec(v[1]))

@inline normalBasis(v, ::Val{2}) = SmallMat(SmallVec(v[1], v[2]),
                                            SmallVec(-v[2], v[1]))

@inline function normalBasis(v, ::Val{3})
  n = SmallVec(v[1], v[2], v[3])
  T = eltype(n)
  o, z = one(T), zero(T)
  # The axis least aligned with n, so that the cross product is well
  # conditioned. Ties go to the lowest index, as 'argmin' does. Chosen by
  # expression rather than by a loop over a mutated index: the index would be
  # captured by the closure that builds the unit vector, and a name assigned
  # twice and captured is a box.
  a1, a2, a3 = abs(n[1]), abs(n[2]), abs(n[3])
  e = a1 <= a2 && a1 <= a3 ? SmallVec(o, z, z) :
      a2 <= a3             ? SmallVec(z, o, z) :
                             SmallVec(z, z, o)
  w = cross(e, n)
  w = w / norm(w)
  return SmallMat(n, w, cross(n, w))
end

# The local frame of a face, whose first axis is the face normal. An
# axis-aligned face swaps the normal component into slot one; any other face
# rotates by an orthonormal basis whose first row is the normal.
struct AxisFrame
  axis :: Int
end

struct BasisFrame{D,T}
  basis :: SmallMat{D,T}
end

@inline swapAxis(v::SmallVec{D}, a::Int) where {D} =
  SmallVec(i -> i == 1 ? v[a] : (i == a ? v[1] : v[i]), Val(D))

# A vector's components in the frame, and back. The swap is its own inverse,
# and the basis is orthonormal, so its inverse is its transpose.
@inline toFrame(fr::AxisFrame, v::SmallVec)   = swapAxis(v, fr.axis)
@inline fromFrame(fr::AxisFrame, v::SmallVec) = swapAxis(v, fr.axis)
# A basis is the mesh's, so it is Float64, and a vector is rotated in its own
# float type.
@inline toFrame(fr::BasisFrame{D}, v::SmallVec{D,T}) where {D,T} =
  SmallVec(i -> sum(ntuple(j -> convert(T, fr.basis[i,j]) * v[j], Val(D))), Val(D))
@inline fromFrame(fr::BasisFrame{D}, v::SmallVec{D,T}) where {D,T} =
  SmallVec(j -> sum(ntuple(i -> convert(T, fr.basis[i,j]) * v[i], Val(D))), Val(D))


# A symmetric positive definite K x K matrix held by rows in a SmallVec{K*K}:
# its Cholesky factor, the lower triangle L with A = L L' held in the same
# places, and whether every pivot stood clear of its diagonal entry's scale, at
# 1e-10 of it or a hundred ulps where that is below rounding. The factor is
# built on the stack, an entry at a time.
@inline function choleskyFactor(A::SmallVec{KK,T}, ::Val{K}) where {KK,T,K}
  tol = max(convert(T, 1e-10), 100 * eps(T))
  L   = A
  ok  = true
  for j = 1 : K
    s = L[(j-1)*K + j]
    for k = 1 : j-1
      s -= L[(j-1)*K + k] * L[(j-1)*K + k]
    end
    ok = ok && s > tol * A[(j-1)*K + j]
    d = sqrt(max(s, floatmin(T)))
    L = withEntry(L, (j-1)*K + j, d)
    for i = j+1 : K
      t = L[(i-1)*K + j]
      for k = 1 : j-1
        t -= L[(i-1)*K + k] * L[(j-1)*K + k]
      end
      L = withEntry(L, (i-1)*K + j, t / d)
    end
  end
  return L, ok
end

# The solution of L L' x = b from the factor above.
@inline function choleskySolve(L::SmallVec{KK,T}, b::SmallVec{K,T}, ::Val{K}) where {KK,T,K}
  y = b
  for i = 1 : K
    t = y[i]
    for k = 1 : i-1
      t -= L[(i-1)*K + k] * y[k]
    end
    y = withEntry(y, i, t / L[(i-1)*K + i])
  end
  x = y
  for i = K : -1 : 1
    t = x[i]
    for k = i+1 : K
      t -= L[(k-1)*K + i] * x[k]
    end
    x = withEntry(x, i, t / L[(i-1)*K + i])
  end
  return x
end

# v with entry i replaced, for a loop body: no bounds check to raise.
@inline withEntry(v::SmallVec{N,T}, i::Int, x::T) where {N,T} =
  SmallVec(ntuple(j -> j == i ? x : v.data[j], Val(N)))
