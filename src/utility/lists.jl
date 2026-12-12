# Integer lists and codes: 'CSRList', Morton codes and box indexing. Nothing here
# depends on a mesh or equation.

# CSRList: a flattened ragged list of integer lists.

"""
    CSRList(lists::AbstractVector)

A list of integer lists of varying length, stored flat: entry `i` is
`value[offset[i]:offset[i+1]-1]`. A mesh holds its connectivity so, a cell's
faces or a face's points, and `UnstructGrid` takes a mesh's faces as one, built
from a vector of vectors.
"""
struct CSRList{V<:AbstractVector{Int64}}
  offset :: V   # (n+1)
  value  :: V
end

const CSRListH = CSRList{Vector{Int64}}

function CSRList(lists::AbstractVector)
  n      = length(lists)
  offset = Vector{Int64}(undef, n + 1)
  offset[1] = 1
  for i = 1 : n
    offset[i+1] = offset[i] + length(lists[i])
  end
  value = Vector{Int64}(undef, offset[n+1] - 1)
  for i = 1 : n
    k = offset[i]
    for x in lists[i]
      value[k] = x
      k += 1
    end
  end
  return CSRList(offset, value)
end

@inline nEntries(l::CSRList, i::Int)   = l.offset[i+1] - l.offset[i]
@inline entry(l::CSRList, i::Int, k::Int) = l.value[l.offset[i] + k - 1]
@inline entries(l::CSRList, i::Int)    = view(l.value, l.offset[i] : l.offset[i+1] - 1)
Base.length(l::CSRList) = length(l.offset) - 1


# Morton (Z-order) codes.

# Interleaving the bits of D integer coordinates gives one integer that orders
# space with good locality. Used as a global cell identifier.
# Decomposition-independent, so reductions and output ordered by it agree on any
# rank count; it survives regridding, naming a position and a level rather than
# a slot in a list; and cutting the sorted sequence into equal-weight segments
# is a simple load balance.

# Bits per axis needed to hold coordinates 0 .. n-1.
@inline mortonBits(n::Integer) = n <= 1 ? 1 : (64 - leading_zeros(Int64(n) - 1))

@inline function mortonEncode(ijk::SmallVec{D,Int64}, nBits::Int) where {D}
  code = zero(Int64)
  for b = 0 : nBits-1
    for d = 1 : D
      code |= ((ijk[d] >> b) & 1) << (b*D + (d-1))
    end
  end
  return code
end

# Use a separate inline function because a multi-statement closure allocates.
@inline function mortonAxis(code::Int64, d::Int, ::Val{D}, nBits::Int) where {D}
  x = zero(Int64)
  for b = 0 : nBits-1
    x |= ((code >> (b*D + (d-1))) & 1) << b
  end
  return x
end

@inline mortonDecode(code::Int64, ::Val{D}, nBits::Int) where {D} =
  SmallVec(d -> mortonAxis(code, d, Val(D), nBits), Val(D))

# Indexing utilities.

"""
    indexOfIJK(N, ijk)

The linear index of the cell `ijk` in a box of `N` cells along each axis, the
first axis fastest, or -1 when `ijk` is outside it.
"""
function indexOfIJK(N, I::AbstractVector{Int})
  # Convert an (i,j,k) index to a linear index, or -1 when out of bounds.

  dim = length(N)

  if     dim == 1
    idx = I[1]
  elseif dim == 2
    idx = (I[2].-1).*N[1] + I[1]
  elseif dim == 3
    idx = (I[3].-1).*N[2].*N[1] + (I[2].-1).*N[1] + I[1]
  else
    error("dim error")
  end
  
  for i = 1:dim
    if I[i] < 1 || I[i] > N[i]
      idx = -1
    end
  end
  return idx
end # indexOfIJK

@inline function ijkOfIndex(N, idx::Integer)
  # Convert a linear index to a SmallVec (i,j,k) index without bounds checks.
  
  D = length(N)
  ndx = idx
  if D == 3
    k     = N[1]*N[2]
    vi    = mod(ndx-1, k) + 1
    IJK_3 = div(ndx - vi , k) + 1
    ndx   = vi
    k     = N[1]
    vi    = mod(ndx-1, k) + 1
    IJK_2 = div(ndx - vi , k) + 1
    ndx   = vi
    IJK   = SmallVec(ndx, IJK_2, IJK_3)
  elseif D == 2
    k     = N[1]
    vi    = mod(ndx-1, k) + 1
    IJK_2 = div(ndx - vi , k) + 1
    ndx   = vi
    IJK   = SmallVec(ndx, IJK_2)
  elseif D == 1
    IJK   = SmallVec(ndx)
  else
    error("Dim has to be 1, 2 or 3.")
  end
  
  return IJK
end # ijkOfIndex
