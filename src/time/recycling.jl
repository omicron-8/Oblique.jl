# Turbulent inflow by recycling: a plane of the flow downstream of the inflow,
# rescaled to the inflow's thickness by the inner and outer laws of a boundary
# layer, stated each step as the inflow's condition. Host code between steps,
# on the box, which moves between the host and the run's storage only the
# plane's rows of the state and the inflow faces' values.

"""
    Recycling(; station, thickness, average, inflow = :left, wall = :bottom,
                freestream = nothing, dir = nothing, interval = 0)

A callback that recycles a boundary layer's turbulence into its own inflow
[LundWuSquires1998](@cite), on a box whose flow runs along x from the group
`inflow` over the wall `wall` at its low y, z spanwise. After each step it
takes the plane of cells at `x = station`, its mean the average across the
span and over time by a weight decaying over the time scale `average`, and its
fluctuations about that mean, and rescales them to the inflow's thickness
`thickness` (`delta_99`): near the wall by the law of the wall, at the same
`y+`, the velocity times `gamma = u_tau,in / u_tau,recycle`, and away from it
by the defect law, at the same `y / delta`, the mean `gamma U + (1 - gamma)
U_inf`, blended by Lund, Wu and Squires' weight between the two at a fifth of
the thickness. `gamma = (theta_recycle / theta_in)^(1/8)` from the two
momentum thicknesses, so the inflow's skin friction follows its thickness
by the boundary layer's power law. `U_inf` is `freestream`, or the plane's
mean at its top. With `freestream` the plane's velocities, its mean and its
fluctuations, are first scaled by `freestream` over the plane's mean at its
top, as Lund, Wu and Squires scale each station by its free stream, so the
inflow's free stream stays `freestream`: unscaled, a free stream sped up
between the inflow and the plane, as by the layer's displacement, comes back
in and grows pass by pass. The temperature and pressure of a compressible
flow are carried to the same positions unscaled, and its fluctuations are
taken about the plane's mean across the span at the instant rather than over
time, so nothing uniform across the span is fed back: that is where the box's
sound lives, and fed back to the inflow it grows.

At its first step it replaces the condition on `inflow`, an `Inlet` or a
`VelocityInlet`, by one whose state is each face's own, keeping its stated
scalars, so a run is started with the inflow it begins from. Decomposed, every
rank gathers the plane, one collective a step, and forms the inflow alike, so a
run is the serial one bit for bit. With `dir` it writes its mean to a file
there, `recycling<step>.txt`, after every `interval`-th step and after a
solve's last, and `readRecycling!` takes it back for a continuation.
"""
mutable struct Recycling
  const station    :: Float64
  const thickness  :: Float64
  const average    :: Float64
  const inflow     :: Symbol
  const wall       :: Symbol
  const freestream :: Union{Nothing,Float64}
  const dirName    :: Union{Nothing,String}
  const interval   :: Int64
  heights  :: Vector{Float64}          # each row's distance from the wall, ascending
  spans    :: Vector{Float64}          # each column's spanwise coordinate, ascending
  cells    :: Vector{Int64}            # this rank's owned cells in the plane
  keys     :: Vector{Vector{Int64}}    # every rank's cells' places in the plane, (row - 1) columns + column
  faces    :: Vector{Int64}            # this rank's faces of the inflow
  faceKeys :: Vector{Int64}            # ...the place in the plane of the cell beside each
  values   :: Any                      # every face's values the condition reads, in the run's storage
  stored   :: Any                      # in the run's storage: the plane's cells, their rows of the
                                       # state, the inflow's faces and their values
  staged   :: Any                      # ...and the rows and values on the host
  mean     :: Matrix{Float64}          # each row's mean of each quantity recycled
  started  :: Bool
  lastStep :: Int64
end

function Recycling(; station::Real, thickness::Real, average::Real, inflow::Symbol = :left,
                   wall::Symbol = :bottom, freestream = nothing, dir = nothing, interval::Integer = 0)
  thickness > 0 || error("Recycling: the inflow's thickness is ", thickness, "; give a positive one.")
  average > 0 || error("Recycling: the averaging time scale is ", average, "; give a positive one.")
  interval >= 0 || error("Recycling: the interval counts steps, at least none.")
  return Recycling(Float64(station), Float64(thickness), Float64(average), inflow, wall,
                   freestream === nothing ? nothing : Float64(freestream),
                   dir === nothing ? nothing : String(dir), Int64(interval),
                   Float64[], Float64[], Int64[], Vector{Int64}[], Int64[], Int64[], nothing,
                   nothing, nothing, zeros(0, 0), false, -1)
end

# Lund, Wu and Squires' weight between the inner and the outer profile, and the
# exponent of the momentum thicknesses' ratio in the friction velocities'.
const RECYCLING_ALPHA = 4.0
const RECYCLING_B     = 0.2
const RECYCLING_POWER = 1 / 8

# What is recycled of each physics: its velocity, and a compressible flow's
# temperature and pressure; and what each face of the inflow holds.
recycledCount(::IncompressibleNavierStokes{D}) where {D} = D
recycledCount(::NavierStokes{D}) where {D} = D + 2
faceValueCount(::IncompressibleNavierStokes{D}) where {D} = D
faceValueCount(::NavierStokes{D}) where {D} = D + 2

# What the recycled fluctuations are taken about: the plane's mean over time,
# or for a compressible flow its mean across the span now, which leaves out the
# box's sound, uniform across the span.
fluctuationReference(::IncompressibleNavierStokes, rec, plane) = rec.mean
fluctuationReference(::NavierStokes, rec, plane) = spanMean(rec, plane)

function sampleCell(physics::IncompressibleNavierStokes{D}, Uh, c) where {D}
  return ntuple(k -> Float64(Uh[c, k]), Val(D))
end
function sampleCell(physics::NavierStokes{D}, Uh, c) where {D}
  L = layout(physics)
  v = primitives(physics, loadState(Uh, c, physics))
  return (ntuple(k -> Float64(v[L.iu[k]]), Val(D))..., Float64(v[L.iT]), Float64(v[L.iP]))
end

# A face's values from its recycled quantities: the velocity, and for a
# compressible flow the density of its temperature and pressure at the stated
# composition, '(rho, u..., P)'.
faceRow(physics::IncompressibleNavierStokes, bd, q) = q
function faceRow(physics::NavierStokes{D}, bd, q) where {D}
  T, P = q[D + 1], q[D + 2]
  rho = P / (Float64(gasConstant(physics.thermo; Y = bd.Y)) * T)
  return (rho, ntuple(k -> q[k], Val(D))..., P)
end

# The inflow's condition, holding each face's values, its scalars the one's it
# replaces.
recycledCondition(bd::VelocityInlet, physics::IncompressibleNavierStokes{D}, values) where {D} =
  VelocityInlet(velocity = FaceValues{D}(values), Z = bd.Z, K = bd.K)
recycledCondition(bd::Union{Inlet{D,NY,NZ,NK,SI},RecycledInlet{D,NY,NZ,NK,SI}}, physics::NavierStokes,
                  values) where {D,NY,NZ,NK,SI} =
  RecycledInlet{D,NY,NZ,NK,SI,typeof(values)}(values, bd.Y, bd.Z, bd.K, bd.scalars)
recycledCondition(bd::VelocityInlet{<:FaceValues}, physics::IncompressibleNavierStokes{D},
                  values) where {D} = VelocityInlet(velocity = FaceValues{D}(values), Z = bd.Z, K = bd.K)
recycledCondition(bd, physics, values) =
  error("Recycling: the inflow's condition is a ", nameof(typeof(bd)), "; give it an Inlet, or under ",
        "PISO a VelocityInlet, which the recycled state replaces.")

# The plane, its rows and columns, this rank's cells in it and its faces of
# the inflow, each beside a cell of the plane's row and column. The plane is
# the column of cells whose centre is nearest the station; a cell's row is its
# distance from the wall, the least y of the wall's faces, and its column its z.
function setupPlane!(rec::Recycling, grid)
  grid isa CartesianGrid ||
    error("Recycling: the recycled plane is a column of the box's cells; this grid is a ",
          nameof(typeof(grid)), ".")
  for name in (rec.inflow, rec.wall)
    haskey(grid.boundaryGroup, name) || error("Recycling: the grid has no boundary :", name, ".")
  end
  own  = ownedCells(grid)
  near = isempty(own) ? (Inf, Inf) :
         minimum((abs(cellCentroid(grid, c)[1] - rec.station), cellCentroid(grid, c)[1]) for c in own)
  xs   = minimum(allGather(grid, near))[2]
  wallGroup = grid.boundaryGroup[rec.wall]
  y0 = minimum(allGather(grid, minimum((faceCentroid(grid, wallGroup.bface[i])[2] for i = 1:wallGroup.nf);
                                       init = Inf)))
  spanOf(x) = grid.dim == 3 ? Float64(x[3]) : 0.0
  rec.cells = [c for c in own if cellCentroid(grid, c)[1] == xs]
  points  = [(Float64(cellCentroid(grid, c)[2]) - y0, spanOf(cellCentroid(grid, c))) for c in rec.cells]
  every   = reduce(vcat, allGather(grid, points))
  rec.heights = sort!(unique(first.(every)))
  rec.spans   = sort!(unique(last.(every)))
  length(every) == length(rec.heights) * length(rec.spans) ||
    error("Recycling: the plane at x = ", xs, " is not a full set of rows and columns.")
  row = Dict(y => j for (j, y) in enumerate(rec.heights))
  col = Dict(z => k for (k, z) in enumerate(rec.spans))
  place(p) = (row[p[1]] - 1) * length(rec.spans) + col[p[2]]
  rec.keys = allGather(grid, [place(p) for p in points])
  group = grid.boundaryGroup[rec.inflow]
  rec.faces, rec.faceKeys = Int64[], Int64[]
  for ib = 1:group.nf
    c = group.bcell[ib]
    p = (Float64(cellCentroid(grid, c)[2]) - y0, spanOf(cellCentroid(grid, c)))
    haskey(row, p[1]) && haskey(col, p[2]) || continue
    push!(rec.faces, group.bface[ib])
    push!(rec.faceKeys, place(p))
  end
  return rec
end

# The plane's quantities, a row a place, gathered from every rank: one
# collective. This rank's rows of the state are packed where the state is and
# copied to the host, the plane and not the domain.
function gatherPlane(rec::Recycling, integ)
  grid, physics = integ.grid, integ.problem.physics
  nq = recycledCount(physics)
  packCells!(rec.stored.rows, integ.U, rec.stored.cells, size(integ.U, 2), integ.exec)
  copyto!(rec.staged.rows, rec.stored.rows)
  mine  = planeSamples(physics, rec.staged.rows, length(rec.cells), maximum(length, rec.keys) * nq)
  every :: Vector{Vector{Float64}} = allGather(grid, mine)
  plane = zeros(length(rec.heights) * length(rec.spans), nq)
  for (r, keys) in enumerate(rec.keys), (i, key) in enumerate(keys), q = 1:nq
    plane[key, q] = every[r][(i - 1) * nq + q]
  end
  return plane
end

# This rank's cells' recycled quantities, a cell's after another, padded to
# 'width' so that every rank gathers as many.
function planeSamples(physics, rows, n, width)
  nq = recycledCount(physics)
  samples = zeros(width)
  for i = 1:n
    s = sampleCell(physics, rows, i)
    for q = 1:nq
      samples[(i - 1) * nq + q] = s[q]
    end
  end
  return samples
end

# The plane's mean across the span, a row each height.
function spanMean(rec::Recycling, plane)
  nz = length(rec.spans)
  m  = zeros(length(rec.heights), size(plane, 2))
  for j in eachindex(rec.heights), q in axes(plane, 2)
    s = 0.0
    for k = 1:nz
      s += plane[(j - 1) * nz + k, q]
    end
    m[j, q] = s / nz
  end
  return m
end

# A column of values at the rows, at the distance y: linear between the rows,
# beyond the last its value, and below the first linear to zero at the wall for
# a velocity, the first's for any other quantity.
function profileAt(heights, f, y, toZero::Bool)
  y >= heights[end] && return f[end]
  if y <= heights[1]
    return toZero ? f[1] * y / heights[1] : f[1]
  end
  j = searchsortedlast(heights, y)
  t = (y - heights[j]) / (heights[j + 1] - heights[j])
  return f[j] + t * (f[j + 1] - f[j])
end

# Lund, Wu and Squires' weight of the outer profile at eta = y / delta, one past
# the thickness.
function recyclingWeight(eta)
  eta >= 1 && return 1.0
  a, b = RECYCLING_ALPHA, RECYCLING_B
  return (1 + tanh(a * (eta - b) / ((1 - 2b) * eta + b)) / tanh(a)) / 2
end

# The thickness where the mean streamwise velocity first reaches 99% of the
# free stream's, and the momentum thickness, by the trapezoidal rule from the
# wall.
function thickness99(heights, U, Uinf)
  for j in eachindex(heights)
    if U[j] >= 0.99 * Uinf
      j == 1 && return heights[1] * 0.99 * Uinf / U[1]
      return heights[j - 1] + (0.99 * Uinf - U[j - 1]) / (U[j] - U[j - 1]) * (heights[j] - heights[j - 1])
    end
  end
  return heights[end]
end

function momentumThickness(heights, U, Uinf)
  s, yl, fl = 0.0, 0.0, 0.0
  for j in eachindex(heights)
    r = U[j] / Uinf
    f = r * (1 - r)
    s += (heights[j] - yl) * (f + fl) / 2
    yl, fl = heights[j], f
  end
  return s
end

# The inflow's mean streamwise velocity at its rows for a gamma, and gamma from
# the momentum thicknesses, taken again until it no longer changes.
function inflowMeanU(rec, U, deltaR, Uinf, gamma)
  dIn = rec.thickness
  return [begin
            y, eta = rec.heights[j], rec.heights[j] / dIn
            inner = gamma * profileAt(rec.heights, U, gamma * y, true)
            outer = gamma * profileAt(rec.heights, U, eta * deltaR, true) + (1 - gamma) * Uinf
            (1 - recyclingWeight(eta)) * inner + recyclingWeight(eta) * outer
          end for j in eachindex(rec.heights)]
end

function scalingRatio(rec, U, deltaR, Uinf)
  thetaR = momentumThickness(rec.heights, U, Uinf)
  thetaR > 0 || error("Recycling: the momentum thickness of the plane's mean is ", thetaR,
                      "; the flow at the station is no longer a boundary layer.")
  gamma  = 1.0
  for _ = 1:50
    thetaIn = momentumThickness(rec.heights, inflowMeanU(rec, U, deltaR, Uinf, gamma), Uinf)
    thetaIn > 0 || error("Recycling: the inflow's momentum thickness is ", thetaIn,
                         "; the flow at the station is no longer a boundary layer.")
    next = (thetaR / thetaIn)^RECYCLING_POWER
    abs(next - gamma) <= 4 * eps() && return next
    gamma = next
  end
  return gamma
end

# Each inflow face's values from the plane and its mean, a row each in the
# order of 'rec.faces': the velocity's mean and fluctuations by the inner and
# outer laws, the other quantities carried to the same positions, blended by
# the weight. With a stated free stream the plane's velocities are first taken
# relative to its own, its mean at its top, so the inflow's free stream is the
# stated one whatever the plane's has become.
function rescaledValues!(host, rec::Recycling, physics, bd, plane)
  D, nq = gridDim(physics), recycledCount(physics)
  nz = length(rec.spans)
  Ue = rec.mean[end, 1]
  Ue > 0 || error("Recycling: the plane's mean velocity at its top is ", Ue,
                  "; the flow at the station is no longer a boundary layer.")
  Uinf  = something(rec.freestream, Ue)
  scale = Uinf / Ue
  mean  = copy(rec.mean)
  fluct = plane .- fluctuationReference(physics, rec, plane)[repeat(1:length(rec.heights), inner = nz), :]
  if scale != 1
    mean[:, 1:D] .*= scale
    fluct[:, 1:D] .*= scale
  end
  deltaR = thickness99(rec.heights, view(mean, :, 1), Uinf)
  gamma  = scalingRatio(rec, view(mean, :, 1), deltaR, Uinf)
  for i in eachindex(rec.faces)
    key = rec.faceKeys[i]
    j, k = (key - 1) ÷ nz + 1, (key - 1) % nz + 1
    y, eta = rec.heights[j], rec.heights[j] / rec.thickness
    yi, yo = gamma * y, eta * deltaR
    w = recyclingWeight(eta)
    q = ntuple(Val(nq)) do p
      velocity = p <= D
      column = view(fluct, k:nz:size(fluct, 1), p)
      factor = velocity ? gamma : 1.0
      mi = profileAt(rec.heights, view(mean, :, p), yi, velocity)
      mo = profileAt(rec.heights, view(mean, :, p), yo, velocity)
      fi = profileAt(rec.heights, column, yi, velocity)
      fo = profileAt(rec.heights, column, yo, velocity)
      inner = (p == 1 ? gamma * mi : mi) + factor * fi
      outer = (p == 1 ? gamma * mo + (1 - gamma) * Uinf : mo) + factor * fo
      (1 - w) * inner + w * outer
    end
    row = faceRow(physics, bd, q)
    for (p, x) in enumerate(row)
      host[i, p] = x
    end
  end
  return host
end

gridDim(::IncompressibleNavierStokes{D}) where {D} = D
gridDim(::NavierStokes{D}) where {D} = D

# Take the plane, fold it into the mean over the time 'dt', and state the
# inflow it gives: its faces' values formed on the host, copied to the run's
# storage and put in their faces' rows there.
function recycle!(rec::Recycling, integ, dt)
  plane = gatherPlane(rec, integ)
  sample = spanMean(rec, plane)
  if isempty(rec.mean)
    rec.mean = sample
  elseif dt > 0
    a = min(1.0, dt / rec.average)
    rec.mean .= a .* sample .+ (1 - a) .* rec.mean
  end
  bd = integ.grid.boundaryGroup[rec.inflow].boundaryCondition
  rescaledValues!(rec.staged.values, rec, integ.problem.physics, bd, plane)
  copyto!(rec.stored.values, rec.staged.values)
  unpackCells!(rec.values, rec.stored.values, rec.stored.faces, size(rec.values, 2), integ.exec)
  return
end

function initialize!(rec::Recycling, integ)
  rec.started && return
  grid, physics = integ.grid, integ.problem.physics
  setupPlane!(rec, grid)
  U, nv, nf = integ.U, faceValueCount(physics), length(rec.faces)
  rec.values = zerosLike(U, Float64, grid.nFaces, nv)
  rec.staged = (rows = zeros(eltype(U), length(rec.cells), size(U, 2)), values = zeros(nf, nv))
  rec.stored = (cells = storeLike(U, rec.cells), rows = zerosLike(U, length(rec.cells), size(U, 2)),
                faces = storeLike(U, rec.faces), values = zerosLike(U, Float64, nf, nv))
  old = grid.boundaryGroup[rec.inflow].boundaryCondition
  setBC!(grid, rec.inflow, recycledCondition(old, physics, rec.values))
  isempty(rec.mean) || size(rec.mean) == (length(rec.heights), recycledCount(physics)) ||
    error("Recycling: its mean holds ", size(rec.mean, 1), " rows and the plane has ",
          length(rec.heights), ".")
  recycle!(rec, integ, 0.0)
  rec.started = true
  return
end

function afterStep!(rec::Recycling, integ)
  recycle!(rec, integ, integ.dt)
  rec.dirName !== nothing && rec.interval > 0 && integ.step % rec.interval == 0 &&
    writeRecycling(rec, integ)
  return
end

function finalize!(rec::Recycling, integ)
  rec.dirName === nothing || integ.step == rec.lastStep || writeRecycling(rec, integ)
  return
end

# The mean, the same on every rank, written by rank 0 as text that reads back
# to the bit.
function writeRecycling(rec::Recycling, integ)
  grid = integ.grid
  path = joinpath(rec.dirName, "recycling" * string(integ.step) * ".txt")
  if myRank(grid) == 0
    mkpath(rec.dirName)
    open(path, "w") do io
      println(io, "# recycled inflow's mean: step, time, rows, quantities; then a row a height")
      println(io, integ.step, " ", repr(integ.t), " ", size(rec.mean, 1), " ", size(rec.mean, 2))
      for j in axes(rec.mean, 1)
        println(io, join((repr(x) for x in view(rec.mean, j, :)), " "))
      end
    end
  end
  rec.lastStep = integ.step
  return path
end

"""
    readRecycling!(rec, integ, dir, step)

Take back the `Recycling` callback `rec`'s mean from the file it wrote to `dir`
after `step`, after `readRestart!` has taken back the run at that step, so the
recycled inflow goes on as the uninterrupted run's.
"""
function readRecycling!(rec::Recycling, integ, dirName::AbstractString, step::Integer)
  path  = joinpath(dirName, "recycling" * string(step) * ".txt")
  lines = filter(l -> !startswith(l, "#"), readlines(path))
  head  = split(lines[1])
  parse(Int64, head[1]) == step || error("readRecycling!: \"", path, "\" holds step ", head[1], ".")
  parse(Float64, head[2]) == integ.t ||
    error("readRecycling!: the mean was written at t = ", head[2], " and the run is at t = ",
          integ.t, ". Read the restart of the same step first.")
  rows, nq = parse(Int64, head[3]), parse(Int64, head[4])
  rec.mean = [parse(Float64, split(lines[1 + j])[q]) for j = 1:rows, q = 1:nq]
  rec.lastStep = step
  return rec
end
