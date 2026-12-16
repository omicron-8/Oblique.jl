# Named cell fields evaluated on the execution backend: the interface every
# field states, the generic fields that work for any physics, and the pointwise
# cell loop that evaluates a field into a matrix in the run's storage.

# What a field needs from the run before it can be evaluated. A pointwise field
# reads only each owned cell's conserved state U and derives its own primitives
# from it; a field that differentiates or filters across neighbours needs U, V,
# the halo and the ghosts synced first.
abstract type FieldNeed end
struct NeedsCellState   <: FieldNeed end
struct NeedsSyncedState <: FieldNeed end

# A field's name, its number of scalar components in a grid of dimension 'dim',
# what it needs before evaluation, and why a problem cannot evaluate it (or
# nothing). Every refusal is decided from types and setup metadata alone, so
# every rank decides alike without communication.
fieldName(f::Field) =
  error("fieldName is not defined for ", typeof(f), ".")

fieldWidth(f::Field, problem::Problem, dim::Integer) =
  physicsFieldWidth(f, problem.physics, Int(dim))

physicsFieldWidth(::Field, physics, dim::Int) = 1

# Whether a field is written as a VTK vector array (up to 3 components) rather
# than separate scalar components.
fieldIsVector(::Field, problem::Problem, dim::Int) = false

# Names for each scalar component of a multi-component field (e.g. tensors,
# covariances, or average-file headers).
function fieldComponentNames(f::Field, problem::Problem, dim::Integer)
  base = fieldName(f)
  w    = fieldWidth(f, problem, dim)
  w == 1 && return String[base]
  return String[string(base, "_", k) for k = 1 : w]
end

fieldNeeds(::Field) = NeedsCellState()

# The axes' letters in a component's name.
const AXIS_LABELS = ("x", "y", "z")

# Whether a field reads the instantaneous run state (U/V) rather than an
# already-accumulated statistic such as MeanField. Taking GradientField of a
# state-reading field requires a synced state; taking GradientField of a
# statistic field exchanges the statistic's own halo without syncing U/V.
fieldReadsState(::Field) = true

fieldRefusal(f::Field, problem::Problem) = physicsFieldRefusal(f, problem.physics)

physicsFieldRefusal(f::Field, physics) =
  string(nameof(typeof(f)), ": not defined for ", nameof(typeof(physics)), ".")

function checkField(f::Field, problem::Problem)
  why = fieldRefusal(f, problem)
  why === nothing || error(why)
  return
end

# Prepare a pointwise field for kernel capture: strip host-only metadata such
# as strings and resolve lookups once on the host so the bound value is isbits.
bindField(f::Field, problem::Problem) = f

# Compile-time component count of a bound pointwise field, and whether its
# evaluation needs primitives(physics, u).
@inline boundWidth(bf, physics) = Val(1)
@inline needsPrimitives(bf, physics) = true

# Value of a bound pointwise field in one cell, given its conserved state 'u'
# and primitive state 'v' (or nothing when needsPrimitives is false).
function cellValue end

@inline _maybePrimitives(::Val{true}, physics, u) = primitives(physics, u)
@inline _maybePrimitives(::Val{false}, physics, u) = nothing

@inline function _storeField!(out, c, col, ::Val{1}, val::Real)
  out[c, col] = convert(eltype(out), val)
  return
end

@inline function _storeField!(out, c, col, ::Val{W}, val::SmallVec{W}) where {W}
  T = eltype(out)
  for k = 1 : W
    out[c, col + k - 1] = convert(T, val[k])
  end
  return
end

@inline function _storeField!(out, c, col, ::Val{W}, val::NTuple{W,Real}) where {W}
  T = eltype(out)
  for k = 1 : W
    out[c, col + k - 1] = convert(T, val[k])
  end
  return
end

@inline function _zeroField!(out, c, col, ::Val{W}) where {W}
  z = zero(eltype(out))
  for k = 1 : W
    out[c, col + k - 1] = z
  end
  return
end

function _evaluatePointwise!(out, col::Integer, bf, physics, owned, U, exec)
  w     = boundWidth(bf, physics)
  needV = Val(needsPrimitives(bf, physics))
  c0    = Int(col)
  forEachCell(exec, 1 : size(out, 1)) do c
    if owned[c]
      u = loadState(U, c, physics)
      v = _maybePrimitives(needV, physics, u)
      _storeField!(out, c, c0, w, cellValue(bf, physics, u, v))
    else
      _zeroField!(out, c, c0, w)
    end
  end
  return out
end

# Evaluate one field into columns col:(col + width - 1) of 'out' on owned
# cells, zero elsewhere. Callers check the field and satisfy its need first.
function evaluateField!(out, col::Integer, f::Field, problem::Problem, hostGrid::Grid,
                        U, V, ws, exec)
  bf = bindField(f, problem)
  _evaluatePointwise!(out, col, bf, problem.physics, ownedMask(hostGrid, exec), U, exec)
  return out
end

# Evaluate every field in 'fields' sequentially into contiguous columns of
# 'out'. Callers check and satisfy field needs beforehand.
function evaluateFields!(out, fields, problem::Problem, hostGrid::Grid, U, V, ws, exec)
  col = 1
  for f in fields
    w = fieldWidth(f, problem, hostGrid.dim)
    evaluateField!(out, col, f, problem, hostGrid, U, V, ws, exec)
    col += w
  end
  return out
end

# ---------------------------------------------------------------- generic fields

"""
    ConservedField(k)

Column `k` of the conserved state `U`, evaluated pointwise in each owned cell.
Refused if `k` exceeds the physics's number of conserved variables.
"""
struct ConservedField <: Field
  column :: Int64

  function ConservedField(k::Integer)
    k >= 1 || error("ConservedField: column must be at least 1, not ", k, ".")
    return new(Int64(k))
  end
end

fieldName(f::ConservedField) = string("U_", f.column)

function physicsFieldRefusal(f::ConservedField, physics)
  nv = nVars(physics)
  f.column <= nv && return nothing
  return string("ConservedField(", f.column, "): ", nameof(typeof(physics)),
                " has only ", nv, " conserved variable(s).")
end

@inline needsPrimitives(::ConservedField, physics) = false
@inline cellValue(f::ConservedField, physics, u, v) = pick(u, f.column)

"""
    PrimitiveField(k)

Column `k` of the cell's primitive vector, derived from each owned cell's own
`U` without reading `V` or syncing the halo. Refused if the physics has no
primitive variables or `k` exceeds their count.
"""
struct PrimitiveField <: Field
  column :: Int64

  function PrimitiveField(k::Integer)
    k >= 1 || error("PrimitiveField: column must be at least 1, not ", k, ".")
    return new(Int64(k))
  end
end

fieldName(f::PrimitiveField) = string("V_", f.column)

function physicsFieldRefusal(f::PrimitiveField, physics)
  np = nPrims(physics)
  np == 0 && return string("PrimitiveField(", f.column, "): ", nameof(typeof(physics)),
                           " has no primitive variables.")
  f.column <= np && return nothing
  return string("PrimitiveField(", f.column, "): ", nameof(typeof(physics)),
                " has only ", np, " primitive variable(s).")
end

@inline needsPrimitives(::PrimitiveField, physics) = true
@inline cellValue(f::PrimitiveField, physics, u, v) = pick(v, f.column)

"""
    CellField(name, f; width = 1)

A user-defined pointwise field named `name`, evaluated in each owned cell by
`f(u, v)`, where `u` is the cell's conserved state (`SmallVec`) and `v` its
primitive vector derived from `u`. `f` returns a real scalar for `width = 1`,
or a `SmallVec` (or tuple) of `width` components for a vector or multi-component
field. Runs on a device whenever `f` is `isbits` and device-compilable.
"""
struct CellField{W,F} <: Field
  name :: String
  func :: F
end

function CellField(name::AbstractString, f::F; width::Integer = 1) where {F}
  isempty(name) && error("CellField: name must not be empty.")
  width >= 1 || error("CellField: width must be at least 1, not ", width, ".")
  return CellField{Int(width),F}(String(name), f)
end

struct BoundCellField{W,F}
  func :: F
end

fieldName(f::CellField) = f.name
physicsFieldWidth(::CellField{W}, physics, dim::Int) where {W} = W
fieldIsVector(::CellField{W}, problem::Problem, dim::Int) where {W} = 1 < W <= 3
physicsFieldRefusal(::CellField, physics) = nothing
bindField(f::CellField{W,F}, problem::Problem) where {W,F} = BoundCellField{W,F}(f.func)
@inline boundWidth(::BoundCellField{W}, physics) where {W} = Val(W)
@inline needsPrimitives(::BoundCellField, physics) = true
@inline cellValue(bf::BoundCellField, physics, u, v) = bf.func(u, v)

"""
    EddyViscosityField()

The dynamic eddy viscosity of the run's subgrid model in each owned cell, in
Pa s, evaluated on the run's execution backend from a synced state. Refused if
the physics carries no subgrid model.
"""
struct EddyViscosityField <: Field end

fieldName(::EddyViscosityField) = "EddyViscosity"
fieldNeeds(::EddyViscosityField) = NeedsSyncedState()

function fieldRefusal(::EddyViscosityField, problem::Problem)
  subgridModel(stressModel(problem)) isa NoSubgrid || return nothing
  return eddyViscosityRefusal(problem.physics, problem)
end

eddyViscosityRefusal(physics, problem) =
  string("EddyViscosityField: ", nameof(typeof(physics)), " carries no subgrid model; ",
         subgridHint(problem), ".")

function evaluateField!(out, col::Integer, ::EddyViscosityField, problem::Problem,
                        hostGrid::Grid, U, V, ws, exec)
  model = stressModel(problem)
  sgs   = subgridModel(model)
  m     = mark!(ws)
  owned = ownedMask(hostGrid, exec)
  G     = stressGradients!(problem, hostGrid, U, V, subgridGradientCells(sgs, hostGrid, exec),
                           ws, exec)
  E     = eddyViscosity!(sgs, model, problem.physics, hostGrid, U, V, G, owned, ws, exec)
  c0    = Int(col)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    out[c, c0] = owned[c] ? convert(eltype(out), E[c]) : zero(eltype(out))
  end
  release!(ws, m)
  return out
end

# ---------------------------------------------------------------- gradients

# The cell-gradient scheme a space uses when differentiating a field.
fieldGradientScheme(space::FiniteVolume)        = space.gradient
fieldGradientScheme(space::PressureVelocityFV)  = space.gradient
fieldGradientScheme(::PointValueFD{O}) where {O} = CentralDifference{O}()
function fieldGradientScheme(space::DiffusionFV)
  space.faceGradient isa Corrected   && return gradientScheme(space.faceGradient)
  space.faceGradient isa CentralFace && return transportGradient(space.faceGradient)
  return LeastSquares(WideNeighbours())
end

# A periodic ghost of a box copies each column of the cell across the domain,
# as copyPeriodicSlopes! copies its slopes, so a field built on owned cells
# (such as MeanField) has the values grad! reads there. A mesh that reaches
# across through its halo has these groups empty.
function copyPeriodicValues!(W::AbstractMatrix, hostGrid::Grid, exec::ExecutionBackend)
  grid  = gridView(hostGrid, exec)
  ncols = size(W, 2)
  for group in values(hostGrid.boundaryGroup)
    group.boundaryCondition isa Periodic || continue
    ga    = boundaryArrays(hostGrid, group, exec)
    gcell = ga.gcell
    reps  = ga.ghostRep
    forEachCell(exec, 1:length(reps)) do i
      g   = gcell[reps[i]]
      src = periodicImage(grid, g)
      for k = 1 : ncols
        W[g, k] = W[src, k]
      end
    end
  end
  return W
end

# Populate W on every cell of realStateMask(hostGrid, exec) before calling
# grad!. Pointwise fields evaluate directly on realStateMask from the synced U;
# non-pointwise fields evaluate on owned cells and exchange the halo and
# periodic images.
function evaluateForGradient!(W, f::Field, problem::Problem, hostGrid::Grid,
                              U, V, ws, exec)
  bf = bindField(f, problem)
  _evaluatePointwise!(W, 1, bf, problem.physics, realStateMask(hostGrid, exec), U, exec)
  return W
end

function evaluateForGradientOwned!(W, f::Field, problem::Problem, hostGrid::Grid,
                                   U, V, ws, exec)
  evaluateField!(W, 1, f, problem, hostGrid, U, V, ws, exec)
  exchangeHalo!(hostGrid, W, ws, exec)
  copyPeriodicValues!(W, hostGrid, exec)
  return W
end

evaluateForGradient!(W, f::EddyViscosityField, problem::Problem, hostGrid::Grid,
                     U, V, ws, exec) =
  evaluateForGradientOwned!(W, f, problem, hostGrid, U, V, ws, exec)

"""
    GradientField(field)

The spatial gradient of `field`, computed on the backend by the run's gradient
scheme. For a scalar field of width 1 in `D` dimensions, produces a `D`-vector
`(df/dx, ...)`; for a `W`-component field, produces `W * D` components ordered
as `(df_1/dx_1, ..., df_1/dx_D, df_2/dx_1, ...)`.

Composes with running averages in either order: `GradientField(MeanField(avg, f))`
differentiates the accumulated mean after exchanging its halo, while
`MeanField(avg, GradientField(f))` averages the instantaneous gradient sampled
on synced steps (use `every` on `RunningAverage` to amortise the sync cost).
"""
struct GradientField{F<:Field} <: Field
  field :: F
end

GradientField(k::Integer) = GradientField(ConservedField(k))

fieldName(g::GradientField) = string("grad_", fieldName(g.field))
fieldWidth(g::GradientField, problem::Problem, dim::Integer) =
  fieldWidth(g.field, problem, dim) * Int(dim)
fieldIsVector(g::GradientField, problem::Problem, dim::Int) =
  fieldWidth(g.field, problem, dim) == 1
fieldNeeds(g::GradientField)      = fieldReadsState(g.field) ? NeedsSyncedState() : NeedsCellState()
fieldReadsState(g::GradientField) = fieldReadsState(g.field)
fieldRefusal(g::GradientField, problem::Problem) = fieldRefusal(g.field, problem)

function fieldComponentNames(g::GradientField, problem::Problem, dim::Integer)
  ns  = fieldComponentNames(g.field, problem, dim)
  D   = Int(dim)
  out = String[]
  for name in ns, d = 1 : D
    push!(out, string("grad_", name, "_d", AXIS_LABELS[d]))
  end
  return out
end

evaluateForGradient!(W, g::GradientField, problem::Problem, hostGrid::Grid,
                     U, V, ws, exec) =
  evaluateForGradientOwned!(W, g, problem, hostGrid, U, V, ws, exec)

function evaluateField!(out, col::Integer, g::GradientField, problem::Problem,
                        hostGrid::Grid{D}, U, V, ws, exec) where {D}
  w     = fieldWidth(g.field, problem, D)
  m     = mark!(ws)
  W     = alloc!(ws, hostGrid.nCells, w)
  evaluateForGradient!(W, g.field, problem, hostGrid, U, V, ws, exec)
  G     = alloc!(ws, hostGrid.nCells, w, D)
  owned = ownedMask(hostGrid, exec)
  _, fail = grad!(G, fieldGradientScheme(problem.space), hostGrid, W, exec;
                  cells = owned, neighbours = realStateMask(hostGrid, exec), ws = ws)
  checkFailure(hostGrid, fail, "GradientField")
  dst0  = Int(col)
  nOut  = w * D
  forEachCell(exec, 1 : hostGrid.nCells) do c
    if owned[c]
      p = 0
      for k = 1 : w, d = 1 : D
        out[c, dst0 + p] = convert(eltype(out), G[c, k, d])
        p += 1
      end
    else
      for p = 0 : nOut - 1
        out[c, dst0 + p] = zero(eltype(out))
      end
    end
  end
  release!(ws, m)
  return out
end
