# One axis's division into cells, as OpenFOAM's 'blockMesh' grades a block's
# axis. A mesh of blocks grades each block's axes with it, and a graded box
# each of its own.

# One axis's division into cells: its sections, each the fraction of the axis's
# length and of its cells it takes and the ratio of its last cell to its first.
# The fractions are normalised to sum to one, as OpenFOAM normalises them.
struct Grading
  sections :: Vector{NTuple{3,Float64}}
  function Grading(sections::AbstractVector)
    isempty(sections) && error("Grading: a grading has one section at least.")
    s = NTuple{3,Float64}[]
    for (k, sec) in enumerate(sections)
      length(sec) == 3 ||
        error("Grading: section ", k, " is ", sec, "; a section is (length, cells, ratio), ",
              "the fractions of the axis's length and of its cells it takes and the ratio ",
              "of its last cell to its first.")
      len, cells, ratio = Float64(sec[1]), Float64(sec[2]), Float64(sec[3])
      len > 0 && cells > 0 && ratio > 0 && isfinite(len + cells + ratio) ||
        error("Grading: section ", k, " is ", sec, "; its fractions and its ratio are ",
              "positive.")
      push!(s, (len, cells, ratio))
    end
    sumLength = sum(x -> x[1], s)
    sumCells  = sum(x -> x[2], s)
    return new([(len / sumLength, cells / sumCells, ratio) for (len, cells, ratio) in s])
  end
end

Grading(ratio::Real) = Grading([(1.0, 1.0, ratio)])

# Whether a grading divides its axis evenly: one section of ratio one.
isUniform(g::Grading) = g.sections == [(1.0, 1.0, 1.0)]

# The points dividing [0, 1] into 'n' cells, as OpenFOAM's 'lineDivide' places
# them: each section's cells its fraction of 'n' rounded, the section with the
# largest fraction taking what rounding leaves, and each section a geometric
# progression whose last cell is 'ratio' times its first. With fewer cells than
# sections the division is uniform.
function gradedDivision(g::Grading, n::Integer)
  lambda = zeros(Float64, n + 1)
  lambda[n + 1] = 1.0
  sections = g.sections
  if n < length(sections)
    for i = 1 : n - 1
      lambda[i + 1] = i / n
    end
    return lambda
  end
  counts  = [floor(Int, s[2] * n + 0.5) for s in sections]
  largest = 1
  for k = 2 : length(sections)
    sections[k][2] > sections[largest][2] && (largest = k)
  end
  counts[largest] += n - sum(counts)
  for (k, m) in enumerate(counts)
    m >= 1 ||
      error("Grading: section ", k, " takes ", round(sections[k][2]; sigdigits = 3),
            " of the cells and gets none of ", n, "; give the axis more cells, or the ",
            "section a larger share.")
  end
  start, at = 0.0, 1
  for (k, (len, _, ratio)) in enumerate(sections)
    m = counts[k]
    if ratio == 1.0
      for i = 1 : m
        lambda[at + i] = start + len * i / m
      end
    else
      r = m > 1 ? ratio^(1.0 / (m - 1)) : 0.0
      for i = 1 : m
        lambda[at + i] = start + len * (1.0 - r^i) / (1.0 - r^m)
      end
    end
    start = lambda[at + m]
    at   += m
  end
  return lambda
end

# The same division read from the other end of its axis.
reversedDivision(lambda::AbstractVector) = [1.0 - lambda[end + 1 - i] for i in eachindex(lambda)]

# An axis's grading as stated to 'owner': a ratio, a list of sections or a
# 'Grading'.
axisGrading(g::Grading, owner) = g
axisGrading(ratio::Real, owner) = Grading(ratio)
axisGrading(sections::AbstractVector, owner) = Grading(sections)
axisGrading(g, owner) =
  error(owner, ": an axis's grading is a ratio or a list of sections (length, cells, ratio), ",
        "and ", g, " is neither.")
