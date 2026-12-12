# What a turbulent run needs around its model: a random velocity field free of
# divergence with a stated energy spectrum, to start from, the energy spectrum
# of a periodic box, to measure the run by, its rescale shell by shell, and the
# box's field as a sum of its modes, to start a run on another mesh.

"""
    TurbulentVelocity(spectrum; lengths, kmax, seed = 1)

A random velocity field free of divergence on a periodic box of sides
`lengths`, in 2D or 3D, whose energy spectrum is `spectrum(k)`, the kinetic
energy per unit mass and unit wavenumber, in m³/s² [Rogallo1981](@cite). It is
a sum of Fourier modes of the box up to the wavenumber `kmax`, each the cosine
of a random phase along a random direction normal to its wavevector, the
modes of each shell of width `dk`, the box's smallest wavenumber, sharing the
shell's energy `spectrum(k) dk` equally. The field is a function of position,
`field(x)`, evaluated at each cell's centroid; its random numbers come from a
fixed generator and `seed`, so every rank count and Julia version builds the
same field. Its cost is the cells times the modes, about `(kmax / dk)^3`.
"""
struct TurbulentVelocity{D}
  wavevectors :: Vector{SmallVec{D,Float64}}
  amplitudes  :: Vector{SmallVec{D,Float64}}   # each mode's amplitude along its direction
  phases      :: Vector{Float64}
end

function TurbulentVelocity(spectrum; lengths, kmax::Real, seed::Integer = 1)
  L = Float64.(collect(lengths))
  D = length(L)
  2 <= D <= 3 || error("TurbulentVelocity: a box of 2 or 3 dimensions, not ", D, ".")
  all(l -> l > 0, L) || error("TurbulentVelocity: the box's sides must be positive.")
  dk   = minimum(2pi ./ L)
  smax = round(Int, kmax / dk)
  smax >= 1 || error("TurbulentVelocity: kmax = ", kmax, " is below the box's smallest ",
                     "wavenumber, ", dk, ".")
  nmax = [floor(Int, (smax + 0.5) * dk * L[d] / (2pi)) for d = 1:D]

  # The modes of one half of wavenumber space, the first nonzero index positive,
  # the other half being their conjugates, in a fixed order; and how many fall in
  # each shell.
  modes = Tuple{SmallVec{D,Float64},Int}[]
  for n in Iterators.product((-m:m for m in nmax)...)
    i = findfirst(!iszero, n)
    (i === nothing || n[i] < 0) && continue
    k = SmallVec(d -> 2pi * n[d] / L[d], Val(D))
    s = round(Int, sqrt(dot(k, k)) / dk)
    1 <= s <= smax && push!(modes, (k, s))
  end
  count = zeros(Int, smax)
  for (_, s) in modes
    count[s] += 1
  end

  state = UInt64(seed)
  draw() = (state = _lcgNext(state); _lcgUnit(state))
  wavevectors = SmallVec{D,Float64}[]
  amplitudes  = SmallVec{D,Float64}[]
  phases      = Float64[]
  for (k, s) in modes
    E = Float64(spectrum(s * dk))
    E >= 0 || error("TurbulentVelocity: the spectrum is negative at k = ", s * dk, ".")
    a = sqrt(4 * E * dk / count[s])
    push!(phases, 2pi * draw())
    push!(amplitudes, a * modeDirection(k, 2pi * draw()))
    push!(wavevectors, k)
  end
  return TurbulentVelocity{D}(wavevectors, amplitudes, phases)
end

# A unit vector normal to the wavevector k: in 2D the one there is, in 3D at the
# angle 'alpha' from a vector normal to k and to the axis k leans on least.
modeDirection(k::SmallVec{2,Float64}, alpha) = SmallVec((-k[2], k[1])) / sqrt(dot(k, k))

function modeDirection(k::SmallVec{3,Float64}, alpha)
  khat = k / sqrt(dot(k, k))
  axis = argmin(abs.(khat.data))
  a    = SmallVec(d -> d == axis ? 1.0 : 0.0, Val(3))
  e1   = cross3(a, khat)
  e1   = e1 / sqrt(dot(e1, e1))
  e2   = cross3(khat, e1)
  return cos(alpha) * e1 + sin(alpha) * e2
end

cross3(a, b) = SmallVec((a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3],
                         a[1] * b[2] - a[2] * b[1]))

function (field::TurbulentVelocity{D})(x) where {D}
  X = convert(SmallVec{D,Float64}, SmallVec(d -> Float64(x[d]), Val(D)))
  u = SmallVec(ntuple(_ -> 0.0, Val(D)))
  for m in eachindex(field.phases)
    u = u + cos(dot(field.wavevectors[m], X) + field.phases[m]) * field.amplitudes[m]
  end
  return u
end

"""
    energySpectrum(grid, W)

The energy spectrum of the velocity whose components are `W`'s columns, a
matrix with a row for each of a periodic box's cells, such as
`view(integ.U, :, 1:3)` under PISO: the kinetic energy per unit mass in each
shell of width `dk`, the box's smallest wavenumber, divided by `dk`, at the
shells' wavenumbers `k = dk, 2 dk, ...`, the mean flow left out. Returned as
`(k = ..., E = ...)`, so that `sum(E) * dk` is the energy of the fluctuations.
The transform is the discrete Fourier transform of the cells' values taken
axis by axis, exact for a field of the box's modes. On a decomposed box each
rank transforms its own cells and the ranks' sums are added, a collective, the
serial spectrum to round-off. A graded axis is refused.
"""
function energySpectrum(grid::CartesianGrid{D}, W::AbstractMatrix) where {D}
  b  = boxModes(grid, W, "energySpectrum")
  nc = size(b.coef, 2)
  dk = minimum(2pi ./ b.L)
  smax = 0
  shells = Dict{Int,Float64}()
  for (j, n) in enumerate(Iterators.product(b.ns...))
    k = sqrt(sum((2pi * n[d] / b.L[d])^2 for d = 1:D))
    s = round(Int, k / dk)
    s == 0 && continue
    e = 0.0
    for comp = 1:nc
      e += abs2(b.coef[j, comp]) / 2
    end
    shells[s] = get(shells, s, 0.0) + e
    smax = max(smax, s)
  end
  return (k = [s * dk for s = 1:smax], E = [get(shells, s, 0.0) / dk for s = 1:smax])
end

"""
    rescaleSpectrum!(grid, W, spectrum; kmax)

Rescales the velocity whose components are `W`'s columns on a periodic box
shell by shell, so that each shell of width `dk`, the box's smallest
wavenumber, up to `kmax` holds the energy `spectrum(k) dk` and every shell
beyond it none, the mean flow kept: the transform `energySpectrum` takes, each
mode times its shell's factor, transformed back into `W`'s owned rows. The
modes keep their phases and each shell its shape, so a field a run develops
from `TurbulentVelocity`, rescaled after each interval, keeps the spectrum it
started from while its phases take the flow's own structure. A shell holding no
energy stays empty. On a decomposed box every rank calls it, a collective, and
a graded axis is refused. Returns `W`.
"""
function rescaleSpectrum!(grid::CartesianGrid{D}, W::AbstractMatrix, spectrum;
                          kmax::Real) where {D}
  b  = boxModes(grid, W, "rescaleSpectrum!")
  dk = minimum(2pi ./ b.L)
  shell = modeShells(b, dk, Val(D))
  e = zeros(maximum(shell) + 1)
  for (j, s) in enumerate(shell)
    for comp = 1:size(b.coef, 2)
      e[s + 1] += abs2(b.coef[j, comp]) / 2
    end
  end
  last = floor(Int, kmax / dk + 1.0e-9)
  factor = [s == 0 ? 1.0 :
            (s <= last && e[s + 1] > 0 ? sqrt(Float64(spectrum(s * dk)) * dk / e[s + 1]) : 0.0)
            for s = 0:length(e) - 1]
  coef = b.coef .* [factor[s + 1] for s in shell]

  # Back to this rank's block, axis by axis.
  Is = [ComplexF64[cis(2pi * n * (i - 0.5) / b.N[d]) for i = b.lo[d]:b.hi[d], n in b.ns[d]]
        for d = 1:D]
  Wh = W isa Array ? W : Array(W)
  for comp = 1:size(coef, 2)
    A = reshape(coef[:, comp], length.(b.ns)...)
    for d = 1:D
      A = transformAxis(A, Is[d], d)
    end
    for (j, c) in enumerate(b.own)
      Wh[c, comp] = real(A[CartesianIndex(ntuple(d -> b.idx[j][d] - b.lo[d] + 1, Val(D)))])
    end
  end
  W isa Array || copyto!(W, Wh)
  return W
end

"""
    FourierField(grid, W; kmax)

The field whose components are `W`'s columns on a periodic box as the sum of
the box's Fourier modes, a function of position: `field(x)` is the columns'
values at `x`. It keeps every mode whose shell, its wavenumber in units of the
box's smallest `dk` rounded, is at most `kmax / dk` and each of whose
wavevector's components is below `kmax`: with `kmax` half a coarser box's
cells times `dk`, the modes that box holds but its last along each axis, so a
field developed on one mesh starts a run on a coarser one, rescaled there by
`rescaleSpectrum!`. With `kmax` above every mode's it is the field again on
its own mesh, to round-off. On a decomposed box every rank calls it, a
collective, and holds every mode; a graded axis is refused. Its evaluation
costs the modes, about `(kmax / dk)^3`, a point.
"""
struct FourierField{D}
  wavevectors :: Vector{SmallVec{D,Float64}}
  coefficients :: Matrix{ComplexF64}           # a row a mode, a column a component
  origin      :: SmallVec{D,Float64}
end

function FourierField(grid::CartesianGrid{D}, W::AbstractMatrix; kmax::Real) where {D}
  b  = boxModes(grid, W, "FourierField")
  dk = minimum(2pi ./ b.L)
  shell = modeShells(b, dk, Val(D))
  last  = floor(Int, kmax / dk + 1.0e-9)
  keep  = Int[]
  wavevectors = SmallVec{D,Float64}[]
  for (j, n) in enumerate(Iterators.product(b.ns...))
    k = SmallVec(d -> 2pi * n[d] / b.L[d], Val(D))
    (shell[j] <= last && all(d -> abs(k[d]) < kmax * (1 - 1.0e-12), 1:D)) || continue
    push!(keep, j)
    push!(wavevectors, k)
  end
  return FourierField{D}(wavevectors, b.coef[keep, :], SmallVec(d -> Float64(b.x0[d]), Val(D)))
end

function (field::FourierField{D})(x) where {D}
  X = SmallVec(d -> Float64(x[d]), Val(D)) - field.origin
  value = zeros(ComplexF64, size(field.coefficients, 2))
  for m in eachindex(field.wavevectors)
    e = cis(dot(field.wavevectors[m], X))
    for comp in eachindex(value)
      value[comp] += field.coefficients[m, comp] * e
    end
  end
  return real.(value)
end

# The modes of W's columns on a periodic box, every rank's sums added: the
# coefficient of each mode's exp(i k.(x - x0)), a row a mode in the order of
# the axes' modes, first fastest, and a column a component, beside this rank's
# owned cells as a block of the box by global index. 'name' is the caller's.
function boxModes(grid::CartesianGrid{D}, W::AbstractMatrix, name) where {D}
  all(d -> isfinite(grid.C_dx[d]), 1:D) ||
    error(name, ": the box has a graded axis, whose cells a Fourier transform ",
          "of the box's modes does not fit.")
  N, x0, h = grid.S_globalN, grid.S_x0, grid.C_dx
  L  = [N[d] * h[d] for d = 1:D]
  Wh = W isa Array ? W : Array(W)
  nc = size(Wh, 2)

  own = ownedCells(grid)
  idx = [ntuple(d -> round(Int, (cellCentroid(grid, c)[d] - x0[d]) / h[d] + 0.5), Val(D))
         for c in own]
  lo  = ntuple(d -> minimum(i[d] for i in idx), Val(D))
  hi  = ntuple(d -> maximum(i[d] for i in idx), Val(D))
  m   = ntuple(d -> hi[d] - lo[d] + 1, Val(D))
  prod(m) == length(own) ||
    error(name, ": this rank's cells are not a block of the box.")

  # Each axis's modes and the transform's factors for this block's cells.
  ns = [(-((N[d] - 1) ÷ 2)):(N[d] ÷ 2) for d = 1:D]
  Es = [ComplexF64[cis(-2pi * n * (i - 0.5) / N[d]) for n in ns[d], i = lo[d]:hi[d]] for d = 1:D]

  parts = Vector{Float64}()
  for comp = 1:nc
    A = zeros(ComplexF64, m)
    for (j, c) in enumerate(own)
      A[CartesianIndex(ntuple(d -> idx[j][d] - lo[d] + 1, Val(D)))] = Wh[c, comp]
    end
    for d = 1:D
      A = transformAxis(A, Es[d], d)
    end
    append!(parts, reinterpret(Float64, vec(A)))
  end
  total = zeros(length(parts))
  for p in allGather(grid, parts)
    total .+= p
  end
  coef = reshape(collect(reinterpret(ComplexF64, total)) ./ prod(N), :, nc)
  return (; coef, ns, N, L, x0, own, idx, lo, hi)
end

# Each mode's shell, its wavenumber in units of 'dk' rounded, in the order of
# 'boxModes''s rows.
modeShells(b, dk, ::Val{D}) where {D} =
  vec([round(Int, sqrt(sum((2pi * n[d] / b.L[d])^2 for d = 1:D)) / dk)
       for n in Iterators.product(b.ns...)])

# 'A' transformed along its axis 'd' by the factors 'E' (modes by cells).
function transformAxis(A::Array{ComplexF64,D}, E::Matrix{ComplexF64}, d::Integer) where {D}
  perm = (d, (k for k = 1:D if k != d)...)
  B    = permutedims(A, perm)
  sz   = size(B)
  C    = reshape(E * reshape(B, sz[1], :), size(E, 1), sz[2:end]...)
  return permutedims(C, invperm(perm))
end
