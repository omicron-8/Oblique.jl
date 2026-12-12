# The face-form discretisation of diffusion: 'DiffusionFV', its operator applied
# matrix-free and assembled, and the stable step it sets.

using SparseArrays

"""
    DiffusionFV(; faceGradient = Uncorrected())

The finite-volume space of the diffusion physics: the flux through each face
`-alpha A (dU/dn)` from the face gradient `faceGradient`, gathered per cell, on
any mesh, a cut one included. `Corrected()` keeps it second order where the
line between two cells is not normal to their face, and on a box
`CentralFace(4)` or `CentralFace(6)` makes it fourth or sixth order.
"""
struct DiffusionFV{FG<:FaceGradientScheme}
  faceGradient :: FG
end

DiffusionFV(; faceGradient::FaceGradientScheme = Uncorrected()) = DiffusionFV(faceGradient)

# A duct's wall is adiabatic to diffusion, whose operator reads the faces alone.
gridRefusal(problem::Problem{<:Any,<:DiffusionFV}, scheme, grid::UnstructGrid{1}) =
  spaceRefusal(problem.space, grid)

"""
    faceConductance(model, grid, f)

Face `f`'s two-point conductance, `alpha A / d`, the one weight the explicit
operator, the implicit matrix and the stable step share.
"""
@inline faceConductance(model::DiffusionModel, grid, f::Int) =
  thermalDiffusivity(model) * faceArea(grid, f) / faceDistance(grid, f)

# Matrix-free Laplacian on real cells. Boundary conditions fill ghosts. Explicit
# steps use every real cell; implicit applications use owned rows only.
#
# The no-scheme form uses the uncorrected two-point operator.
diffusionTerm!(model::DiffusionModel, grid::Grid, L, U,
               mask = notGhostMask(grid),
               exec::ExecutionBackend = SerialExec()) =
  diffusionTerm!(Uncorrected(), model, grid, L, U, mask, exec, nothing)

# The geometry is the mesh's and Float64, and is taken in the state's float type.
function diffusionTerm!(::Uncorrected, model::DiffusionModel, hostGrid::Grid,
                        L::AbstractVector{T}, U, mask, exec::ExecutionBackend, G) where {T}

  alpha = thermalDiffusivity(model)
  grid  = gridView(hostGrid, exec)

  forEachCell(exec, axes(U, 1)) do c
    if !mask[c]
      return
    end

    acc = zero(T)
    for i = 1 : nCellFaces(grid, c)
      # Both face sides contribute +w*(U[nbr] - U[c]).
      nbr, area, dist = cellFaceGeom(grid, c, i)
      acc += alpha * convert(T, area) / convert(T, dist) * (U[nbr] - U[c])
    end

    L[c] = acc / convert(T, cellVolume(grid, c))
  end
  return
end

# Add the non-orthogonal face-gradient correction. The two-point coefficient
# uses 1/(d.n), which preserves linear fields on cut and coarse-fine faces.
function diffusionTerm!(::Corrected, model::DiffusionModel, hostGrid::Grid,
                        L::AbstractVector{T}, U, mask, exec::ExecutionBackend, G) where {T}

  alpha = thermalDiffusivity(model)
  grid  = gridView(hostGrid, exec)

  forEachCell(exec, axes(U, 1)) do c
    if !mask[c]
      return
    end

    hasG = cellNeedsGradient(grid, c)
    acc  = zero(T)

    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      nbr    = LCell(grid, f) + RCell(grid, f) - c
      area   = convert(T, faceArea(grid, f))

      if hasG && cellNeedsGradient(grid, nbr)
        fg = faceGradient(grid, f, G)
        # The correction changes sign between L and R; the two-point term does not.
        acc += alpha * area * (fg.w * (U[nbr] - U[c]) - sgn * fg.corr)
      else
        acc += alpha * area / convert(T, faceDistance(grid, f)) * (U[nbr] - U[c])
      end
    end

    L[c] = acc / convert(T, cellVolume(grid, c))
  end
  return
end

# The central face gradient on the box: the two-point term as above and the
# stencil's wide part, which changes sign between L and R as a correction does.
function diffusionTerm!(fg::CentralFace, model::DiffusionModel, hostGrid::CartesianGrid,
                        L::AbstractVector{T}, U, mask, exec::ExecutionBackend, G) where {T}

  alpha = thermalDiffusivity(model)
  grid  = gridView(hostGrid, exec)

  forEachCell(exec, axes(U, 1)) do c
    if !mask[c]
      return
    end

    acc = zero(T)
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      nbr    = LCell(grid, f) + RCell(grid, f) - c
      area   = convert(T, faceArea(grid, f))
      acc += alpha * area * ((U[nbr] - U[c]) / convert(T, faceDistance(grid, f)) -
                             sgn * centralFaceCorrection(fg, grid, f, U, 1))
    end

    L[c] = acc / convert(T, cellVolume(grid, c))
  end
  return
end

# A central face gradient is the box's.
spaceRefusal(space::DiffusionFV, grid) = faceGradientRefusal(space.faceGradient, grid)

# Build the cell gradient used by the corrected operator.
@inline function faceGradientField!(G, fg::Corrected, grid, U, exec)
  grad!(G, gradientScheme(fg), grid, U, exec;
       cells = gridView(grid, exec).needsGradient)     # the VIEW's copy
  return G
end

# Explicit stability limit. For du/dt = Au, the FTCS bound
# dt <= 1/|a_ii| is dt <= vol_c / sum_f(alpha*area_f/d_f) here, over owned
# cells -- the face-form generalisation of 0.5/(alpha*sum_d 1/dx_d^2), correct
# even when cells differ in size.
#
# With 'uncut', use the underlying mesh scale rather than the cut fluid volume.
# Implicit schemes use this Fourier number as an accuracy target.
function diffusionTimeScale(model::DiffusionModel, hostGrid::Grid; uncut::Bool = false)
  alpha = thermalDiffusivity(model)
  tmin  = Inf
  nc    = hostGrid.nCells
  grid  = gridView(hostGrid)

  for c = 1 : nc
    isOwned(grid, c) || continue

    s = 0.0
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      # Embedded wall faces do not contribute to the underlying mesh scale.
      uncut && isWallFace(grid, f) && continue
      area = uncut ? faceAreaUncut(grid, f) : faceArea(grid, f)
      s   += alpha * area / faceDistance(grid, f)
    end
    s > 0 || continue

    vol = uncut ? cellVolumeUncut(grid, c) : cellVolume(grid, c)
    tmin = min(tmin, vol / s)
  end

  return tmin
end

"""
    diffusionStableStep(problem, scheme, control, grid)

A diffusion problem's stable step: the step control's Fourier number times the
mesh's explicit limit, the cut cells' uncut one for an implicit scheme. It
depends on the mesh alone, and is a collective.
"""
diffusionStableStep(problem, scheme, control, grid) =
  globalMin(grid, control.fraction * fourierFactor(problem.space.faceGradient) *
                  diffusionTimeScale(problem.physics.model, grid;
                                     uncut = scheme isa ImplicitMarchingScheme))

# The residual of a diffusion problem: the face-form operator applied to each
# variable. It has no source ('sourceArray' is nothing), no reconstruction and
# no limiter, so the reconstruction keywords and 'base' are not read.
function rhs!(F, S::Nothing, U, V, t, dt, problem::Problem{<:Any,<:DiffusionFV}, grid::Grid,
              ws, exec;
              fresh::Bool, order::Int = 2, slope = nothing, reuseSlope::Bool = false, base = U,
              cache = NoCache())
  fresh || updateState!(grid, U, V, t, problem.physics, ws, exec)

  fg = problem.space.faceGradient
  m  = mark!(ws)
  # Allocate corrected-gradient storage outside the loop.
  G = computesGradient(fg) ? alloc!(ws, grid.nCells, grid.dim) : nothing

  for var in axes(U, 2)
    G === nothing ||
      faceGradientField!(G, fg, grid, view(U, :, var), exec)
    diffusionTerm!(fg, problem.physics.model, grid,
                   view(F, :, var), view(U, :, var),
                   notGhostMask(grid, exec), exec, G)
  end

  release!(ws, m)
  return
end

# The implicit scheme is what stabilises a parabolic sliver, so the diffusion
# operator never redistributes.
stabilise!(::DiffusionFV, grid, U, ws, exec) = nothing

# The marching scheme itself has no gradient; Corrected may add one through the
# operator, 1 + gradientReach on top of the basic depth, and a central face
# gradient reads 1 + faceReach cells along a face's normal.
haloDepth(problem::Problem{<:Any,<:DiffusionFV}, scheme::MarchingScheme) =
  max(haloDepth(scheme, nothing, nothing), gradientHaloDepth(problem, scheme),
      1 + faceReach(problem.space.faceGradient))

gradientHaloDepth(problem::Problem{<:Any,<:DiffusionFV}, scheme::MarchingScheme) =
  computesGradient(problem.space.faceGradient) ? 1 + gradientReach(problem.space.faceGradient) : 0

# The assembled matrix always contains the uncorrected two-point operator.
# DeferredCorrection supplies non-orthogonal terms through the outer residual.
# A row is WIDE where the operator carries the non-orthogonal correction:
# the correction is a cell gradient interpolated to a face, a least-squares
# gradient is a linear functional of its own stencil, so it has weights and the
# weights belong in the sparsity. The row then names the union of the face's two
# cells' stencils rather than its face neighbours, and an implicit step is one
# linear solve again rather than a defect iteration.
#
# What it must reproduce is 'diffusionTerm!(::Corrected, ...)' exactly, including
# the two places that differ from the uncorrected form: the two-point weight is
# 'faceGradient''s '1/(d.n)' and not '1/faceDistance', and a face only carries a
# correction where BOTH cells have a gradient.
# The TWO-POINT system, which is what 'DeferredCorrection' needs as its 'N'. It
# stays two-point on purpose: the
# deferred form's fixed point is 'M x = b' for any nonsingular 'N', and with
# 'N = M' it has nothing left to correct -- so a wide assembly here would not
# improve that path, it would ERASE it, and with it the cross-check between the
# deferred and the wide routes.
assembleImplicitSystem(problem::Problem{<:Any,<:DiffusionFV}, grid::Grid, sigma, kappa) =
  _assembleSystem(problem, grid, sigma, kappa, false, false)

# The WIDE system, for a caller that wants the corrected operator as one
# linear solve rather than a defect iteration.
#
# 'hybrid' drops the correction entries of every face that has no correction,
# which is most of a boxed mesh: the row keeps its two-point pattern
# there and widens only at the cut and coarse-fine faces. It is on by default
# because it produces the same MATRIX, entry for entry, and 'hybrid = false' is
# kept as the reference that says so.
assembleWideSystem(problem::Problem{<:Any,<:DiffusionFV}, grid::Grid, sigma, kappa;
                   hybrid = true) =
  _assembleSystem(problem, grid, sigma, kappa, computesGradient(problem.space.faceGradient),
                  hybrid)

# A central face gradient's wide system: the two-point one, whose weight is the
# stencil's two-point part, and each face's wide part on the rows of its owned
# cells, the cells along its normal against their weights.
function assembleWideSystem(problem::Problem{<:Any,<:DiffusionFV{<:CentralFace}}, grid::Grid,
                            sigma, kappa; hybrid = true)
  A, rhsBC = _assembleSystem(problem, grid, sigma, kappa, false, false)
  fg    = problem.space.faceGradient
  alpha = thermalDiffusivity(problem.physics.model)
  mesh  = gridView(grid)
  rows, cols, vals = Int[], Int[], Float64[]
  for f = 1 : grid.nFaces
    cL, cR = LCell(mesh, f), RCell(mesh, f)
    for (c, sgn) in ((cL, -1.0), (cR, 1.0))
      isOwned(grid, c) || continue
      coef = sgn * kappa * alpha * faceArea(mesh, f) / cellVolume(mesh, c)
      for (cell, b) in centralFaceWeights(fg, mesh, f)
        push!(rows, c); push!(cols, cell); push!(vals, coef * b)
      end
    end
  end
  return A + sparse(rows, cols, vals, grid.nCells, grid.nCells), rhsBC
end

# The matrix of 'sigma*I - kappa*A' over the operator's rows, and the boundary
# conditions' constant terms.
function _assembleSystem(problem::Problem{<:Any,<:DiffusionFV}, grid::Grid, sigma, kappa,
                         wide::Bool, hybrid::Bool)
  # Assemble face by face. sparse() sums duplicate entries.
  model = problem.physics.model
  alpha = thermalDiffusivity(model)
  fgs   = problem.space.faceGradient
  D     = grid.dim
  nc    = grid.nCells

  # One set of weights per cell, read once here and never per step, and built on
  # first use: a cell whose faces all turn out to carry no correction is never
  # asked, which is what lets a wide assembly cost a two-point one's price on a
  # mesh that has no correction anywhere. Asking where a gradient does not exist
  # would reach off the end of a ghost cell's stencil, and the only caller below
  # has already established that both its cells have one.
  gs      = wide ? gradientScheme(fgs) : nothing
  gwT     = Vector{Tuple{Int,SmallVec{max(D,1),Float64}}}
  gw      = wide ? gwT[gwT() for c = 1:nc] : gwT[]
  haveGw  = falses(wide ? nc : 0)

  rows = Int[]
  cols = Int[]
  vals = Float64[]
  nPerCell = 8                          # a generous guess; only affects resizing
  sizehint!(rows, nc * nPerCell)
  sizehint!(cols, nc * nPerCell)
  sizehint!(vals, nc * nPerCell)
  rhsBC = zeros(nc)
  hasEquation = falses(nc)

  # Start each owned-cell equation with sigma on the diagonal.
  for c = 1:nc
    if isOwned(grid, c)
      push!(rows, c); push!(cols, c); push!(vals, Float64(sigma))
      hasEquation[c] = true
    end
  end

  # Add off-diagonal and remaining diagonal terms face by face. 'cellFace'
  # answers -1 for the cell a face sits on the high side of, which is L, and the
  # correction changes sign between the two where the two-point term does not.
  for f = 1 : grid.nFaces
    cL = LCell(grid, f)
    cR = RCell(grid, f)

    # The two-point WEIGHT follows the face's own kind and not whether the
    # correction survived: 'faceGradient''s '1/(d.n)' and 'faceConductance''s
    # '1/faceDistance' differ in the last bit even where the correction is
    # exactly zero.
    wideFace  = wide && cellNeedsGradient(grid, cL) && cellNeedsGradient(grid, cR)
    corrected = wideFace
    if wideFace
      fw, t = faceGradientGeometry(gridView(grid), f, Float64)
      w = kappa * alpha * faceArea(grid, f) * fw
      # 't' is exactly the zero vector where 'd' is parallel to 'n', so such a
      # face would contribute explicit zeros and nothing else. Dropping them
      # leaves the row its two-point pattern and the matrix its every entry.
      # The test is the geometry's own answer rather than a tolerance, which is
      # what makes the two assemblies the same matrix.
      corrected = !(hybrid && all(iszero, t))
    else
      w = kappa * faceConductance(model, grid, f)
    end

    for (c, sgn) in ((cL, -1.0), (cR, 1.0))
      isOwned(grid, c) || continue
      nbr = cL + cR - c
      a   = w / cellVolume(grid, c)
      push!(rows, c); push!(cols, c);   push!(vals,  a)
      push!(rows, c); push!(cols, nbr); push!(vals, -a)

      corrected || continue
      # 'L[c]' gains '-sgn*alpha*area*corr/V', so '(sigma*I - kappa*A)' gains
      # 'sgn*kappa*' that. 'corr' is the average of the two cells' gradients
      # projected on 't', and each gradient is its stencil's weights against
      # 'U[s] - U[cc]'.
      coef = sgn * kappa * alpha * faceArea(grid, f) / cellVolume(grid, c)
      for s in (cL, cR)
        if !haveGw[s]
          gw[s]     = gradientWeights(gs, grid, s, Float64)
          haveGw[s] = true
        end
        for (cc, g) in gw[s]
          v = 0.0
          for k = 1:D
            v += t[k] * g[k]
          end
          v *= 0.5 * coef
          push!(rows, c); push!(cols, s);  push!(vals,  v)
          push!(rows, c); push!(cols, cc); push!(vals, -v)
        end
      end
    end
  end

  # A diffusion condition states one relation for every variable, so the first
  # variable's rows serve them all.
  for group in values(grid.boundaryGroup)
    assembleBoundaryEquation!(group.boundaryCondition, group, problem.physics, grid, rows, cols,
                              vals, rhsBC, 1)
    for ighost in group.gcell
      hasEquation[ighost] = true
    end
  end
  
  # Pin unused rows to the identity so they cannot make the matrix singular.
  for c = 1:nc
    if !hasEquation[c]
      push!(rows, c)
      push!(cols, c)
      push!(vals, 1.0)
    end
  end

  A = sparse(rows, cols, vals, nc, nc)
  return A, rhsBC
end

# Matrix-free application of (sigma*I - kappa*A)x: backward Euler's is sigma = 1,
# kappa = dt, the trapezoidal rule's kappa = dt/2, and a Poisson operator's
# sigma = 0. Interior rows reuse diffusionTerm!;
# boundary rows come from a GhostRowBlock. Each rank owns a disjoint subset of
# the serial row set.
# The arrays the APPLY reads are in the backend's own storage; 'ghost.list' stays
# on the host for the assembled forms and the Gauss-Seidel sweep, which are host
# control flow by design. The containers are parameters so device storage
# substitutes, and the operator itself is never a kernel argument -- what the
# loops capture is the arrays, bound above them.
mutable struct DiffusionOperator{PR, EX, G, M, VI, VF} <: LinearOperator
  problem :: PR
  exec    :: EX
  grid    :: G
  sigma :: Float64
  kappa :: Float64
  rows  :: VI                 # every row this operator states an equation for
  diag  :: VF                 # its diagonal, per cell
  rhs   :: VF                 # the boundary conditions' constant term, per cell
  ghost :: GhostRowBlock{VI,VF}
  mesh           :: M          # the mesh it was built on
  bcRevision     :: Int64      # what the boundary conditions were when built
  # What the last iterative solve through this operator cost. It lives here
  # because a solver is a strategy and holds no state.
  iterations      :: Int64
  residual        :: Float64
  totalIterations :: Int64
end

function recordSolve!(op::DiffusionOperator, iterations, residual)
  op.iterations       = iterations
  op.residual         = residual
  op.totalIterations += iterations
  return
end

@inline solverIterations(op::DiffusionOperator) = op.iterations

function DiffusionOperator(problem::Problem{<:Any,<:DiffusionFV}, exec, grid::Grid,
                           sigma::Real, kappa::Real)
  nc    = grid.nCells
  alpha = thermalDiffusivity(problem.physics.model)
  T     = operatorFloatType(problem)
  # A diffusion condition states one relation for every variable.
  ghost = GhostRowBlock(problem.physics, grid, 1, exec, T)

  isRow = fill(false, nc)
  for c = 1:nc
    isOwned(grid, c) && (isRow[c] = true)
  end
  for g in ghost.list.cell
    isRow[g] = true
  end

  diag = zeros(nc)
  rhs  = zeros(nc)

  # Interior diagonal: sigma plus the face-form Laplacian contribution.
  for c = 1:nc
    isOwned(grid, c) || continue
    s = 0.0
    for i = 1:nCellFaces(grid, c)
      _, area, dist = cellFaceGeom(grid, c, i)
      s += alpha * area / dist
    end
    diag[c] = sigma + kappa * s / cellVolume(grid, c)
  end

  addGhostRows!(diag, rhs, ghost)

  st(A) = deviceStore(exec, A)
  return DiffusionOperator(
    problem, exec, grid, Float64(sigma), Float64(kappa), st(findall(isRow)), st(T.(diag)),
    st(T.(rhs)), ghost, grid.mesh, boundaryRevision(grid), 0, 0.0, 0)
end

# The float type the apply reads its coefficients in: the problem's, which
# 'init' made the state's. They are computed in Float64, like the geometry.
operatorFloatType(problem::Problem{<:Any,<:DiffusionFV}) = typeof(thermalDiffusivity(problem.physics.model))

@inline rowsOf(op::DiffusionOperator)           = op.rows
@inline operatorGrid(op::DiffusionOperator)     = op.grid
@inline operatorDiagonal(op::DiffusionOperator) = op.diag
@inline operatorExec(op::DiffusionOperator)     = op.exec

# The operator's type for a problem, backend and grid, known before the first
# step builds one.
diffusionOperatorType(problem, exec, grid) =
  DiffusionOperator{typeof(problem), typeof(exec), typeof(grid), typeof(grid.mesh),
                    typeof(deviceStore(exec, Int64[])),
                    typeof(deviceStore(exec, operatorFloatType(problem)[]))}

assembleOperator(op::DiffusionOperator) =
  assembleImplicitSystem(op.problem, op.grid, op.sigma, op.kappa)[1]

# ...and the whole of it, for a solver built with 'wide = true'. On an operator
# that carries no correction this is the matrix above bit for bit, since
# 'assembleWideSystem' widens nothing where 'computesGradient' is false.
assembleWideOperator(op::DiffusionOperator) =
  assembleWideSystem(op.problem, op.grid, op.sigma, op.kappa)[1]

# The operator's two-point terms, per owned cell: its time term, and each
# face's conductance over the cell's volume on the diagonal and against the
# neighbour. A corrected face gradient's correction is the apply's alone, so a
# multigrid built on the terms preconditions the corrected system. Per unit
# volume, the system is not symmetric where the cells' volumes differ.
function operatorTerms(op::DiffusionOperator)
  grid = gridView(op.grid)
  rows, cols = Int64[], Int64[]
  for c = 1 : op.grid.nCells
    isOwned(grid, c) || continue
    push!(rows, c); push!(cols, c)
    for i = 1 : nCellFaces(grid, c)
      nbr, _, _ = cellFaceGeom(grid, c, i)
      push!(rows, c, c); push!(cols, c, nbr)
    end
  end
  return rows, cols
end

function operatorTermValues!(v, op::DiffusionOperator, first)
  grid  = gridView(op.grid, op.exec)
  owned = ownedMask(op.grid, op.exec)
  T     = eltype(v)
  sigma = convert(T, op.sigma)
  kappa = convert(T, op.kappa * thermalDiffusivity(op.problem.physics.model))
  forEachCell(op.exec, 1 : op.grid.nCells) do c
    owned[c] || return
    k = first[c]
    V = convert(typeof(sigma), cellVolume(grid, c))
    v[k] = sigma
    for i = 1 : nCellFaces(grid, c)
      _, area, dist = cellFaceGeom(grid, c, i)
      a = kappa * convert(typeof(sigma), area / dist) / V
      v[k + 2i - 1] = a
      v[k + 2i]     = -a
    end
  end
  return v
end

# Aggregation reads the faces' geometry alone, integrated over the cell.
function aggregationTermValues(op::DiffusionOperator)
  grid = gridView(op.grid)
  v    = Float64[]
  for c = 1 : op.grid.nCells
    isOwned(grid, c) || continue
    push!(v, 0.0)
    for i = 1 : nCellFaces(grid, c)
      _, area, dist = cellFaceGeom(grid, c, i)
      push!(v, area / dist, -area / dist)
    end
  end
  return v
end

aggregationKeys(op::DiffusionOperator) = [domainCellId(op.grid, c) for c = 1 : op.grid.nCells]

function applyOperator!(y, x, op::DiffusionOperator, ws)
  grid = op.grid

  # Synchronise the halo once per operator application.
  exchangeHalo!(grid, x, ws, op.exec)

  m = mark!(ws)
  L = alloc!(ws, grid.nCells)
  # Rebuild the gradient on every apply because x changes.
  fg = op.problem.space.faceGradient
  if computesGradient(fg)
    G = alloc!(ws, grid.nCells, op.grid.dim)
    faceGradientField!(G, fg, grid, x, op.exec)
  else
    G = nothing
  end
  diffusionTerm!(fg, op.problem.physics.model, grid, L, x, ownedMask(grid, op.exec),
                 op.exec, G)
  # A mask, not the grid, and the two numbers rather than the operator: a body
  # may not capture a 'Dict', and an operator names its own equation, which
  # names the scheme, which names the operator again.
  owned = ownedMask(grid, op.exec)
  sigma = convert(eltype(y), op.sigma)
  kappa = convert(eltype(y), op.kappa)
  forEachCell(op.exec, 1:grid.nCells) do c
    owned[c] || return
    y[c] = sigma * x[c] - kappa * L[c]
  end
  release!(ws, m)

  applyGhostRows!(y, x, op.ghost, op.exec)
  return
end

# One Gauss-Seidel or SOR sweep, matrix-free, which is how 'GaussSeidel' sweeps
# this operator. Distributed runs hold the exchanged halo fixed, making this
# block Gauss-Seidel. The sweep contains only the two-point operator; its
# BOUNDARY rows carry whatever relation the condition states, a ghost row being
# solved outright rather than swept face by face. A backward sweep solves the
# ghost rows first and the interior rows in descending order.
gaussSeidelSweep!(x, op::DiffusionOperator, b, omega, backward::Bool,
                  cache::GaussSeidelCache, ws) =
  sweep!(x, op, b, omega, ws; backward = backward)

function sweep!(x, op::DiffusionOperator, b, omega, ws; backward::Bool = false)
  exchangeHalo!(op.grid, x, ws, op.exec)
  backward && solveGhostRows!(x, op, b, ws)
  interiorSweep!(x, op, b, omega, backward ? (op.grid.nCells:-1:1) : (1:1:op.grid.nCells))
  backward || solveGhostRows!(x, op, b, ws)
  return
end

# The interior rows in the order given, each using values already updated in
# this sweep.
function interiorSweep!(x, op::DiffusionOperator, b, omega, cells)
  grid  = op.grid
  alpha = thermalDiffusivity(op.problem.physics.model)
  for c in cells
    isOwned(grid, c) || continue
    acc = 0.0
    for i = 1:nCellFaces(grid, c)
      nbr, area, dist = cellFaceGeom(grid, c, i)
      acc += alpha * area / dist * (x[nbr] - x[c])
    end
    Mx    = op.sigma * x[c] - op.kappa * acc / cellVolume(grid, c)
    x[c] += omega * (b[c] - Mx) / op.diag[c]
  end
  return
end

# The boundary rows, solved exactly after summing duplicate ghost entries.
function solveGhostRows!(x, op::DiffusionOperator, b, ws)
  grid = op.grid
  m   = mark!(ws)
  acc = alloc!(ws, grid.nCells)
  fill!(acc, 0.0)
  g = op.ghost.list
  for i in eachindex(g.cell)
    c = g.cell[i]
    for j = g.first[i] : g.first[i+1] - 1
      acc[c] += g.a[j] * x[g.src[j]]
    end
  end
  for c in op.rows
    isOwned(grid, c) && continue
    x[c] = (b[c] + acc[c]) / op.diag[c]
  end
  release!(ws, m)
  return
end
