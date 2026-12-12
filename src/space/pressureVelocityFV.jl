# The pressure-velocity discretisation of incompressible flow: the velocity and
# the pressure at cell centres, coupled through the flux at each face. A face
# flux is volumetric, indexed by face and runs L to R along the face normal.

# How the momentum equation's convective term is discretised.
abstract type ConvectionScheme end

"""
    Upwind(; form = Advective())

First-order upwind convection for incompressible flow: the upwind cell's
value at the face, held in the matrix. It keeps a scalar within its bounds.
"""
struct Upwind{CF<:ConvectionForm} <: ConvectionScheme
  form :: CF
end

Upwind(; form::ConvectionForm = Advective()) = Upwind(form)

"""
    LinearUpwind(limiter; form = Advective())

Second-order linear upwind convection [KhoslaRubin1974](@cite): upwind in the
matrix and, explicitly from the step's start, the difference to a face value
taken from the cell `U` upwind of the face's flux and its gradient, limited by
`limiter`, on any mesh:

- `Unlimited()`: the gradient's increment to the face's centroid, the space's
  `gradient`, second order and not bounded.
- `BarthJespersen()` or `Venkatakrishnan(K)`: the increment of the space's
  `gradient` scaled so the cell's values at its vertices, or with
  `points = FaceCentroids()` at its faces' centroids, stay within the range of
  its neighbours' values and, beside a condition, of the value at each of its
  faces to the condition, the mean of the cell and the ghost, which the
  condition states; `MultiDirectional(BarthJespersen(...))` removes only the
  excess along each point's offset instead. With `BarthJespersen()` at the
  vertices a scalar stays within its bounds; at the faces' centroids or
  direction by direction a dye in the lid-driven cavity left them by up to 1e-3.
- A 1D limiter whose ratio is the upwind cell's gradient,
  `VanLeer(ratio = UpwindGradient())` and likewise `Minmod`, `Superbee`, `MC`,
  `Osher`, `VanAlbada`, `Ospre` and `GenMinmod(theta)`: the increment scaled by
  the face's own factor `2 psi(r) / (1 + r)`, `r = 2 d . grad(u)_U / (u_D - u_U) - 1`
  with `D` the cell across the face and `d` the vector to it, so a linear field
  is exact at every face of every mesh. Across a condition's face `D` is its
  ghost, and a cell beside a condition fits its gradient with the ghosts among
  its samples. The gradient is the ratio's, the face neighbours' unless
  `UpwindGradient(gradient = ...)` states another: with it `Minmod` and
  `VanAlbada` keep a scalar within its bounds, as `BarthJespersen()` does, and
  `VanLeer` within about 1e-4, where the wide stencil's smoothed gradient let a
  dye out by 2% to 6%. A 1D limiter along a line, its default, is refused, since
  this convection reads no line.
"""
struct LinearUpwind{SL<:SlopeLimiter,CF<:ConvectionForm} <: ConvectionScheme
  limiter :: SL
  form    :: CF
end

LinearUpwind(limiter::SlopeLimiter; form::ConvectionForm = Advective()) =
  LinearUpwind(linearUpwindLimiter(limiter), form)

linearUpwindLimiter(limiter::MultiDLimiter) = limiter
linearUpwindLimiter(limiter::Unlimited{AlongLine}) = limiter
linearUpwindLimiter(limiter::OneDLimiter{<:UpwindGradient}) = limiter
linearUpwindLimiter(limiter::Unlimited{<:UpwindGradient}) =
  error("LinearUpwind's Unlimited() is the upwind cell's gradient, unlimited, and takes no ",
        "ratio; use Unlimited().")
linearUpwindLimiter(limiter::OneDLimiter{AlongLine}) =
  error("LinearUpwind takes each face's value from the cell upwind of its flux and that ",
        "cell's gradient, on any mesh, so a 1D limiter takes its ratio from that gradient: ",
        "state ", limiterCall(limiter, "ratio = UpwindGradient()"), ". ",
        limiterCall(limiter, ""), " takes its ratio along a line, which PISO's convection ",
        "does not read. Or limit the gradient itself, BarthJespersen() or ",
        "Venkatakrishnan(K), or take Unlimited().")

"""
    Central(; form = Advective())

Central convection: each face's value the two cells' mean, in the matrix, with
no limiter and no dissipation of its own, for a flow the mesh resolves. With a
flux free of divergence its convective term moves no kinetic energy. Its rows
are not M-matrix rows where a face's cell Peclet number exceeds two, and the
time term keeps them diagonally dominant to a faces' Courant number of about
1.5 under BDF2 and 1 under backward Euler. It reads no gradient, so its halo is
one cell.
"""
struct Central{CF<:ConvectionForm} <: ConvectionScheme
  form :: CF
end

Central(; form::ConvectionForm = Advective()) = Central(form)

"""
    WENOUpwind(weno = WENOZ(); form = Advective())

A WENO's face value from the upwind cell, less the upwind value, by deferred
correction, for a scalar with sharp fronts: on the box `WENOJS`, `WENOZ` or
`TENO` along the upwind cell's line, reading three cells past a face; on any
mesh in 2D and 3D `CWENOZ()`'s blend, its mean over the face, third order on a
smooth scalar, the fallback's slope beside a condition or a cut cell. It is
essentially non-oscillatory, not bounded: `CWENOZ(power = 2)` keeps a dye
within about 1e-4 of its bounds.
"""
struct WENOUpwind{W<:Union{WENO,CWENOZ},CF<:ConvectionForm} <: ConvectionScheme
  weno :: W
  form :: CF
end

WENOUpwind(weno::Union{WENO,CWENOZ} = WENOZ(); form::ConvectionForm = Advective()) =
  WENOUpwind(weno, form)

# Whether a convection scheme has an explicit part from the step's start, and
# whether that part reads the upwind cell's gradient.
@inline deferredCorrection(::Upwind)       = false
@inline deferredCorrection(::LinearUpwind) = true
@inline deferredCorrection(::Central)      = false
@inline readsCellGradient(::Upwind)        = false
@inline readsCellGradient(::LinearUpwind)  = true
@inline readsCellGradient(::Central)       = false
@inline deferredCorrection(::WENOUpwind)   = true
@inline readsCellGradient(::WENOUpwind)    = false
@inline readsCellGradient(::WENOUpwind{<:CWENOZ}) = true

# The gradient a convection scheme's explicit part reads: the space's, or a 1D
# limiter's ratio's from the upwind cell.
@inline convectionGradient(::ConvectionScheme, gs) = gs
@inline convectionGradient(cs::LinearUpwind{<:OneDLimiter{<:UpwindGradient}}, gs) =
  ratioGradient(cs.limiter)

# The face value a convection scheme's matrix takes: the upwind cell's, the
# rest of the scheme its explicit part, or the two cells' mean, which leaves
# none.
@inline matrixFaceValue(::ConvectionScheme) = UpwindFaceValue()
@inline matrixFaceValue(::Central)          = MeanFaceValue()

# How many cells past a face a convection's explicit part reads: along its
# normal on the box, or a face and the upwind cell's stencil beyond.
@inline convectionReach(::ConvectionScheme) = 0
@inline convectionReach(::WENOUpwind)       = 3
@inline convectionReach(cs::WENOUpwind{<:CWENOZ}) = 1 + stencilReach(cs.weno.stencil)

# How a cell's velocity takes the pressure's correction. 'CellGradient(gradient)'
# is 'u = HbyA - rAU grad p' with the pressure's cell gradient by its own
# scheme, least squares weighted by inverse distance by default: unweighted, the
# velocity grew without bound in cells 20 to 35 times as long as wide.
# 'FaceReconstruction()' rebuilds the cell's correction from its faces': the
# vector whose normal components fit the faces' corrections best, weighted by
# area, and in the momentum predictor the pressure's (and a body force's) face
# gradients likewise. Where every face's correction is zero, as for a fluid at
# rest under a body force its pressure balances face by face, the cell's is
# zero too; a least-squares gradient beside a wall, one-sided, is not exact for
# the quadratic pressure a uniform force makes. 'SymmetryPreserving()' is the
# coupling of Trias et al. (2014): the cell's correction is the transpose of the
# face interpolation applied to the faces' corrections, and the predictor's
# pressure gradient the same of the faces' pressure differences, so the work the
# pressure does on the cells is what it does on the faces; and the predicted
# flux takes no transient correction, so the face flux stays the cells'
# velocity interpolated, less the pressure's. The kinetic energy the coupling
# then takes from a resolved flow is the step times what the compact pressure
# Laplacian holds beyond the wide one. With Choi's correction the face flux is a
# second velocity, carried from step to step, and the coupling takes as much at
# any step.
abstract type VelocityCorrection end

"""
    CellGradient(gradient = WeightedLeastSquares(WideNeighbours()))

The cell velocity's correction by the pressure's cell gradient,
`u = HbyA - rAU grad p`, the default. The weighted fit holds the velocity in
cells many times as long as wide, where the unweighted one let it grow. Its fit
takes the faces where a condition states the pressure, a `PressureOutlet`'s, at
their centroids.
"""
struct CellGradient{GS<:GradientScheme} <: VelocityCorrection
  gradient :: GS
end
CellGradient() = CellGradient(WeightedLeastSquares(WideNeighbours()))

"""
    FaceReconstruction()

The cell velocity's correction fitted to its faces' normal corrections, area
weighted, in the predictor and the corrector alike: where every face's
correction is zero, as for a fluid at rest whose pressure balances a body force
face by face, the cell's is zero too. Buoyancy needs it or `SymmetryPreserving`.
"""
struct FaceReconstruction <: VelocityCorrection end

"""
    SymmetryPreserving()

Trias et al.'s symmetry-preserving coupling [Trias2014](@cite): the cell's
correction is the transpose of the face interpolation applied to the faces'
corrections, and so is the predictor's pressure gradient, so the work the
pressure does on the cells is what it does on the faces; and the predicted flux
takes no transient correction. A flow the mesh resolves then loses kinetic
energy to the coupling only in proportion to the step. Its steady answer
depends a little on the step.
"""
struct SymmetryPreserving <: VelocityCorrection end

# How far the correction reads: its own gradient's reach, or nothing beyond a
# cell's faces.
correctionReach(vc::CellGradient)     = gradientReach(vc.gradient)
correctionReach(::FaceReconstruction) = 0
correctionReach(::SymmetryPreserving) = 0

# How PISO's step measures a cell's Courant number.
abstract type CourantMeasure end

"""
    IsotropicCourant()

PISO's step from each cell's narrowest width over the fastest speed the cell or
a face neighbour holds, ghosts included: the default. On a cell much longer
than it is thin, in a flow along its length, it takes the speed across the thin
width.
"""
struct IsotropicCourant <: CourantMeasure end

"""
    FaceCourant()

PISO's step from each cell's faces' sum of the normal speed, `2 V / sum_f A_f s_f`,
`s_f` the larger of the cell's and the face neighbour's speed along the face's
normal, ghosts included, as the compressible step sums its waves: a flow along
an axis of a box takes the step of the isotropic measure, and a flow along a
cell much longer than it is thin the step its length allows. A cut cell's is
its uncut box's, the wall face left out.
"""
struct FaceCourant <: CourantMeasure end

"""
    PressureVelocityFV(; convection = Upwind(), scalarConvection = convection, gradient,
                       faceGradient = Uncorrected(), velocityCorrection = CellGradient(),
                       courant = IsotropicCourant())

The finite-volume space of incompressible flow, which `PISO` marches:
`convection` discretises the momentum's convective term and `scalarConvection`
the passive scalars', `gradient` is the cell gradient the convection's limiters
read, `faceGradient` the gradient at a face of the viscous and diffusive terms
and the pressure equation, `Corrected()` on a mesh whose faces are not normal
to the lines between their cells, `velocityCorrection` how a cell velocity is
corrected by the pressure, and `courant` how the step measures a cell's
Courant number, `IsotropicCourant()` or `FaceCourant()`.
"""
struct PressureVelocityFV{CS<:ConvectionScheme,SC<:ConvectionScheme,GS<:GradientScheme,
                          FG<:FaceGradientScheme,VC<:VelocityCorrection,CM<:CourantMeasure}
  convection         :: CS
  scalarConvection   :: SC
  gradient           :: GS
  faceGradient       :: FG
  velocityCorrection :: VC
  courant            :: CM
end

PressureVelocityFV(; convection::ConvectionScheme = Upwind(),
                   scalarConvection::ConvectionScheme = convection, gradient::GradientScheme,
                   faceGradient::FaceGradientScheme = Uncorrected(),
                   velocityCorrection::VelocityCorrection = CellGradient(),
                   courant::CourantMeasure = IsotropicCourant()) =
  PressureVelocityFV(convection, scalarConvection, gradient, faceGradient, velocityCorrection,
                     courant)

# The cell pressure gradient is read on owned cells only. A deferred correction,
# a corrected face gradient and a subgrid model read the cell gradients on both
# sides of a face, the neighbour's computed from its own stencil.
function gradientHaloDepth(problem::Problem{<:Any,<:PressureVelocityFV}, scheme::MarchingScheme)
  space = problem.space
  depth = max(gradientReach(space.gradient), correctionReach(space.velocityCorrection))
  for cs in (space.convection, space.scalarConvection)
    readsCellGradient(cs) && (depth = max(depth, 1 + gradientReach(convectionGradient(cs, space.gradient))))
  end
  computesGradient(space.faceGradient) &&
    (depth = max(depth, 1 + gradientReach(space.faceGradient)))
  return max(depth, subgridReach(subgridModel(problem.physics), space))
end

# A subgrid model's velocity gradient is the viscous term's: the corrected face
# gradient's own where there is one, and the space's otherwise.
subgridGradient(space::PressureVelocityFV) = viscousGradient(space.faceGradient, space.gradient)
viscousGradient(fg::Corrected, gs) = fg.gradient
viscousGradient(::FaceGradientScheme, gs) = gs

subgridReach(::NoSubgrid, space) = 0
subgridReach(::SubgridModel, space) = 1 + gradientReach(subgridGradient(space))

# A face reads a cell's neighbours and a halo cell's exchanged values.
haloDepth(problem::Problem{<:Any,<:PressureVelocityFV}, scheme::MarchingScheme) =
  max(1, gradientHaloDepth(problem, scheme), convectionReach(problem.space.convection),
      convectionReach(problem.space.scalarConvection))

# PISO's operators are two-point and corrected; a central face gradient is the
# diffusion physics' and the transport term's.
spaceRefusal(space::PressureVelocityFV, grid) =
  something(pisoFaceGradientRefusal(space.faceGradient), gradientRefusal(space.gradient, grid),
            convectionRefusal(space.convection, grid),
            convectionRefusal(space.scalarConvection, grid), Some(nothing))
convectionRefusal(::ConvectionScheme, grid) = nothing
convectionRefusal(cs::WENOUpwind, grid) = reconstructionRefusal(cs.weno, grid)
convectionRefusal(cs::LinearUpwind{<:OneDLimiter{<:UpwindGradient}}, grid) =
  ratioRefusal(cs.limiter, grid)
pisoFaceGradientRefusal(::FaceGradientScheme) = nothing
pisoFaceGradientRefusal(fg::CentralFace) =
  "PISO's operators carry the two-point face gradient and its non-orthogonal " *
  "correction, not $(stableName(fg)): use faceGradient = Oblique.Uncorrected() or " *
  "Oblique.Corrected()."

"""
    NoBuoyancy()

No buoyancy: an incompressible flow whose density nothing varies. The default.
"""
struct NoBuoyancy <: BuoyancyModel end

@inline hasBuoyancy(::NoBuoyancy) = false
function buoyancyFaceFlux! end

"""
    NoForce()

No body force on an incompressible flow but its buoyancy: the default.
"""
struct NoForce <: BodyForce end

# Whether the momentum equation has an explicit part: a deferred correction or
# a corrected face gradient's correction of the viscous term, and with a subgrid
# model always, its stress's transposed part. A scalar's has the first two, from
# its own convection scheme.
hasMomentumSource(space::PressureVelocityFV) =
  deferredCorrection(space.convection) || computesGradient(space.faceGradient)
hasMomentumSource(space::PressureVelocityFV, ::NoSubgrid) = hasMomentumSource(space)
hasMomentumSource(space::PressureVelocityFV, ::SubgridModel) = true
hasScalarSource(space::PressureVelocityFV, sgs) = hasScalarSource(space) || nModelScalars(sgs) > 0
hasScalarSource(space::PressureVelocityFV) =
  deferredCorrection(space.scalarConvection) || computesGradient(space.faceGradient)


# The weight of L's value at face f in the symmetry-preserving coupling's
# interpolation: L's own share of the distance between the two values, the
# interpolation whose transpose reproduces a uniform field on a mesh whose
# faces are orthogonal to the lines joining their cells ('faceTranspose!').
@inline function shareWeight(grid, f, cL, cR)
  n  = faceNormal(grid, f)
  xf = faceCentroid(grid, f)
  dL = dot(xf - valueLocation(grid, cL), n)
  dR = dot(valueLocation(grid, cR) - xf, n)
  return dL / (dL + dR)
end

# Column 'col' of a cell field at face f: interpolated between the two cells,
# and the interior cell's at a condition's face.
@inline function faceValueOf(grid, f, W, col)
  cL, cR = LCell(grid, f), RCell(grid, f)
  conditionGhost(grid, cR) && return W[cL, col]
  conditionGhost(grid, cL) && return W[cR, col]
  g  = convert(eltype(W), interpolationWeight(grid, f, cL, cR))
  wR = W[stateCell(grid, cR), col]
  return wR + g * (W[stateCell(grid, cL), col] - wR)
end

# The flux through face f of the cell vector in W's columns 'col' to 'col + D - 1',
# interpolated as 'faceValueOf' interpolates each component, or by another
# 'weight' of L's value.
@inline faceFluxOf(grid, f, W, col) = faceFluxOf(grid, f, W, col, interpolationWeight)

@inline function faceFluxOf(grid::GridOrView{D}, f, W::AbstractMatrix{T}, col,
                            weight::F) where {D,T,F}
  cL, cR = LCell(grid, f), RCell(grid, f)
  vL = conditionGhost(grid, cL) ? cR : stateCell(grid, cL)
  vR = conditionGhost(grid, cR) ? cL : stateCell(grid, cR)
  g  = vL == vR ? zero(T) : convert(T, weight(grid, f, cL, cR))
  uL = SmallVec(k -> W[vL, col + k - 1], Val(D))
  uR = SmallVec(k -> W[vR, col + k - 1], Val(D))
  return dot(uR + g * (uL - uR), convert(SmallVec{D,T}, faceNormal(grid, f))) *
         convert(T, faceArea(grid, f))
end

# The flux each condition imposes through its faces, written over the flux
# there: a wall's and an inflow's. A condition that imposes none, as an
# outflow or a periodic pair, leaves the flux the solution gave.
function imposeFaceFluxes!(flux, hostGrid, physics, exec)
  for group in values(hostGrid.boundaryGroup)
    imposeFaceFlux!(flux, imposedVelocity(group.boundaryCondition, physics), group,
                    hostGrid, exec)
  end
  return
end

imposeFaceFlux!(flux, ::Nothing, group, hostGrid, exec) = nothing

function imposeFaceFlux!(flux, ub::Union{SmallVec,BoundaryProfile,FaceValues}, group, hostGrid, exec)
  faces = boundaryArrays(hostGrid, group, exec).bface
  grid  = gridView(hostGrid, exec)
  nf    = nComputedFaces(hostGrid)
  forEachCell(exec, eachindex(faces)) do i
    f = faces[i]
    f <= nf || return
    flux[f] = convert(eltype(flux),
                      dot(atFace(ub, grid, f), faceNormal(grid, f)) * faceArea(grid, f))
  end
  return
end

# The flux of the velocity in U's first D columns through every computed face,
# interpolated; and with the conditions' imposed flux.
function interpolatedFlux!(flux, hostGrid, U, exec)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    flux[f] = faceFluxOf(grid, f, U, 1)
  end
  return flux
end

function velocityFlux!(flux, hostGrid, U, physics, exec)
  interpolatedFlux!(flux, hostGrid, U, exec)
  imposeFaceFluxes!(flux, hostGrid, physics, exec)
  return
end

# The old time levels a step reads: the step's start, and under BDF2 the level
# before it. Each is a velocity, its face flux, that velocity's flux
# interpolated to the faces, and the time derivative's weight on the level per
# unit volume. A scalar's levels are its values alone, with no flux.
struct OldLevel{T,M,P,F}
  s   :: T
  U   :: M
  phi :: P
  vf  :: F
end

struct OldLevels{T,M,P,F,MP,PP,FP}
  s       :: T
  U       :: M
  phi     :: P
  vf      :: F
  sPrev   :: T
  UPrev   :: MP
  phiPrev :: PP
  vfPrev  :: FP
end
struct VariableOldLevel{T,R,M,P,F}
  s   :: T
  rho :: R
  U   :: M
  phi :: P
  vf  :: F
end

struct VariableOldLevels{T,R,M,P,F,RP,MP,PP,FP}
  s       :: T
  rho     :: R
  U       :: M
  phi     :: P
  vf      :: F
  sPrev   :: T
  rhoPrev :: RP
  UPrev   :: MP
  phiPrev :: PP
  vfPrev  :: FP
end
launchConverted!(OldLevel)
launchConverted!(OldLevels)
launchConverted!(VariableOldLevel)
launchConverted!(VariableOldLevels)

# The time derivative's explicit part on cell c's k:th component.
@inline oldTerm(o::OldLevel, c, k) = o.s * o.U[c, k]
@inline oldTerm(o::OldLevels, c, k) = o.s * o.U[c, k] - o.sPrev * o.UPrev[c, k]
@inline oldTerm(o::VariableOldLevel, c, k) = o.s * o.rho[c] * o.U[c, k]
@inline oldTerm(o::VariableOldLevels, c, k) =
  o.s * o.rho[c] * o.U[c, k] - o.sPrev * o.rhoPrev[c] * o.UPrev[c, k]

# The time derivative's share of the predicted flux at face f, with face
# coefficient 'g', taken towards each level's flux rather than its interpolated
# velocity (Choi 1999).
@inline oldFluxCorrection(o::Union{OldLevel,VariableOldLevel}, g, f) =
  g * o.s * (o.phi[f] - o.vf[f])
@inline oldFluxCorrection(o::Union{OldLevels,VariableOldLevels}, g, f) =
  g * (o.s * (o.phi[f] - o.vf[f]) - o.sPrev * (o.phiPrev[f] - o.vfPrev[f]))

# The old levels' share a correction's predicted flux takes, and the weight it
# interpolates 'HbyA' by: Choi's share and the linear weight for the cell
# gradient and the faces' reconstruction, no share and the weight its transpose
# is written for in the symmetry-preserving coupling.
struct NoTransientCorrection end
@inline oldFluxCorrection(::NoTransientCorrection, g, f) = zero(g)
transientLevels(::VelocityCorrection, old) = old
transientLevels(::SymmetryPreserving, old) = NoTransientCorrection()
fluxWeight(::VelocityCorrection) = interpolationWeight
fluxWeight(::SymmetryPreserving) = shareWeight

# The flux PISO predicts from 'HbyA' (HA's first D columns) and the old levels:
#   phiH = HbyA_f . S + g_f sigma (phi0 - U0_f . S)
# for one level, and the weighted difference of two under BDF2, 'HbyA_f' by the
# interpolation 'weight'.
function predictedFlux!(phiH, hostGrid, HA, old, coef, physics, exec,
                        weight::F = interpolationWeight) where {F}
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    phiH[f] = faceFluxOf(grid, f, HA, 1, weight) + oldFluxCorrection(old, coef[f], f)
  end
  imposeFaceFluxes!(phiH, hostGrid, physics, exec)
  return
end

# The pressure equation's coefficient at each face, column 'col' of a cell field
# ('rAU') interpolated there by the cells' box centroids rather than where their
# values live. 'rAU' belongs to a cell's momentum row, not to a point of it, and
# a cut cell's value can sit almost on a face: a film of fluid between a face
# and a wall nearly parallel to it, beside a body's stagnation point, then gave
# that face the film's own 'rAU', small as its volume, and the pressure jumped
# by thirty times its range across it to balance the flux. Elsewhere the two
# weights are one.
function faceCoefficient!(coef, hostGrid, W, col, exec)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    if conditionGhost(grid, cR)
      coef[f] = W[cL, col]
    elseif conditionGhost(grid, cL)
      coef[f] = W[cR, col]
    else
      n  = faceNormal(grid, f)
      xf = faceCentroid(grid, f)
      dL = dot(xf - cellCentroid(grid, cL), n)
      dR = dot(cellCentroid(grid, cR) - xf, n)
      g  = convert(eltype(W), dR / (dL + dR))
      wR = W[stateCell(grid, cR), col]
      coef[f] = wR + g * (W[stateCell(grid, cL), col] - wR)
    end
  end
  return
end

# The pressure equation's right-hand side. On an owned cell it is the net flux
# 'phiH' into it, so that the corrected flux leaves none; on a boundary row the
# relation's constant and on the reference row its pressure, or zero for the
# homogeneous system a projection solves.
function pressureRhs!(b, op::PressureOperator, hostGrid, phiH, homogeneous::Bool, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  rhs   = op.rhs
  ref   = op.reference
  forEachCell(exec, 1 : hostGrid.nCells) do c
    if owned[c] && c != ref
      acc = zero(eltype(b))
      for i = 1 : nCellFaces(grid, c)
        f, sgn = cellFace(grid, c, i)
        acc += sgn * phiH[f]
      end
      b[c] = acc
    else
      b[c] = homogeneous ? zero(eltype(b)) : rhs[c]
    end
  end
  return
end

# The corrected flux, 'phi = phiH - w_f (p_R - p_L)' with the pressure equation's
# own weight, so that it satisfies the continuity the solve enforced, and the
# conditions' imposed flux again. The pressure is U's column 'col'.
function correctFlux!(flux, phiH, hostGrid, op::PressureOperator, U, col, physics, exec)
  grid = gridView(hostGrid, exec)
  wts  = op.weights
  coef = op.coef
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR  = LCell(grid, f), RCell(grid, f)
    flux[f] = phiH[f] - pressureWeight(wts, f, coef) * (U[cR, col] - U[cL, col])
  end
  imposeFaceFluxes!(flux, hostGrid, physics, exec)
  return
end

# The predicted flux less the pressure's non-orthogonal correction,
# 'phiH - g_f A_f corr_f', with 'corr' the part of the face's normal derivative
# the two-point weight does not carry, from the pressure's cell gradient 'Gp'.
# Solving with this flux and correcting it with the two-point weight leaves the
# corrected face gradient's whole flux, and the continuity the solve enforced.
function nonOrthogonalFlux!(phiC, phiH, fg::Corrected, hostGrid, coef, Gp, exec)
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    if correctedFace(grid, f)
      area    = convert(eltype(phiC), faceArea(grid, f))
      phiC[f] = phiH[f] - coef[f] * area * faceGradient(grid, f, Gp).corr
    else
      phiC[f] = phiH[f]
    end
  end
  return
end

# A value with the explicit momentum source added, where the space has one.
@inline withSource(::Nothing, x, c, k) = x
@inline withSource(S, x, c, k) = x + S[c, k]

# One scalar's right-hand side: the time derivative's explicit part and the
# explicit source (column j) on an owned cell, and the relations' constants
# 'rhs' on its boundary rows.
function scalarRhs!(b, rhs, old, S, j, hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    b[c] = owned[c] ? withSource(S, oldTerm(old, c, j), c, j) : rhs[c]
  end
  return
end

# One component's right-hand side: the time derivative's explicit part,
# '- grad p' and the explicit source on an owned cell, and the relations'
# constants 'rhs' on its boundary rows.
function momentumRhs!(b, rhs, old, G, S, k, hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    b[c] = owned[c] ? withSource(S, oldTerm(old, c, k) - G[c, k], c, k) : rhs[c]
  end
  return
end

# What a subgrid model gives a step, from its start: the velocity, in a block
# of its own, its cell gradient wherever a face reads one, the subgrid model's
# ('subgridGradient'), and each cell's and each computed face's dynamic eddy
# viscosity 'rho nu_t', a face's the mean of its two cells' and zero on a wall
# the flow sticks to ('faceEddyViscosity!'), and a dynamic model's coefficients
# where its scalars' sink reads them, or nothing. Arena arrays, held by host
# code and read by no loop as a whole.
struct SubgridFields{W,G,C,E,K}
  velocity     :: W
  gradient     :: G
  cells        :: C
  face         :: E
  coefficients :: K
end

subgridFields!(::NoSubgrid, problem, hostGrid::Grid, U, ws, exec) = nothing

# The physics is its own stress model, and its gradients are the velocity's, by
# the subgrid model's gradient scheme.
stressModel(problem::Problem{<:Any,<:PressureVelocityFV}) = problem.physics

function stressGradients!(problem::Problem{<:Any,<:PressureVelocityFV}, hostGrid::Grid{D}, U, V,
                          cells, ws, exec) where {D}
  nc = hostGrid.nCells
  W  = alloc!(ws, nc, D)
  forEachCell(exec, 1 : nc) do c
    for k = 1 : D
      W[c, k] = U[c, k]
    end
  end
  G = alloc!(ws, nc, D, D)
  _, fail = grad!(G, subgridGradient(problem.space), hostGrid, W, exec; cells = cells, ws = ws,
                  neighbours = realStateMask(hostGrid, exec))
  checkFailure(hostGrid, fail, "the velocity gradient")
  return G
end

subgridHint(problem::Problem{<:Any,<:PressureVelocityFV}) =
  "give it one, as in IncompressibleNavierStokes(...; subgrid = WALE())"

function subgridFields!(sgs::SubgridModel, problem, hostGrid::Grid{D}, U, ws, exec) where {D}
  physics = problem.physics
  nc = hostGrid.nCells
  W  = alloc!(ws, nc, D)
  forEachCell(exec, 1 : nc) do c
    for k = 1 : D
      W[c, k] = U[c, k]
    end
  end
  G   = velocityGradient!(alloc!(ws, nc, D, D), subgridGradient(problem.space), hostGrid, W, ws,
                          exec)
  C   = stageCoefficients(sgs, physics, physics, hostGrid, U, G, ws, exec, NoCache())
  E   = eddyViscosity!(sgs, physics, physics, hostGrid, U, U, G,
                       gridView(hostGrid, exec).needsGradient, ws, exec, coefficientCache(C, NoCache()))
  E_f = faceEddyViscosity!(E, hostGrid, ws, exec)
  return SubgridFields(W, G, E, E_f, C)
end

# A subgrid model's share of a diffusive face coefficient: each computed face's
# dynamic eddy viscosity over 'number', one for the momentum or each column's
# turbulent Prandtl or Schmidt number; and the cell gradient of the columns
# diffused where it is taken already, or nothing.
struct EddyShare{E,N,G}
  face     :: E
  number   :: N
  gradient :: G
end

momentumShare(::Nothing, ::Type{T}) where {T} = nothing
momentumShare(fields::SubgridFields, ::Type{T}) where {T} =
  EddyShare(fields.face, one(T), fields.gradient)

# The explicit part of the momentum equation on owned cells, per unit volume and
# from the step's start: a convection scheme's deferred correction, the viscous
# term's non-orthogonal correction and, with a subgrid model, its stress's
# transposed part. 'U' holds the velocity in its first D columns, ghosts filled,
# 'flux' is the step's convecting flux and 'fields' the subgrid model's, or
# nothing.
function momentumSource!(S, space::PressureVelocityFV, hostGrid::Grid{D}, U, flux, physics,
                         fields, ws, exec) where {D}
  T = eltype(S)
  explicitPart!(S, space.convection, space, hostGrid, U, 1, D, flux, convert(T, physics.density),
                convert(T, physics.viscosity), momentumShare(fields, T), ws, exec)
  transposedStress!(S, subgridModel(physics), fields, hostGrid, exec)
  return S
end

# The passive scalars' explicit part, the same two terms from their own
# convection scheme and each scalar's 'rho kappa', with a subgrid model's
# 'share' of it, or nothing. 'U' holds them in the columns after the pressure.
function scalarSource!(S, space::PressureVelocityFV, hostGrid::Grid{D}, U, flux, physics, share,
                       ws, exec) where {D}
  rho = convert(eltype(S), physics.density)
  return explicitPart!(S, space.scalarConvection, space, hostGrid, U, D + 2, size(S, 2), flux,
                       rho, rho * inFloatType(eltype(S), physics.diffusivity), share, ws, exec)
end

@inline inFloatType(::Type{T}, v::SmallVec{N}) where {T,N} = convert(SmallVec{N,T}, v)

# The deferred correction and the diffusive correction of U's 'n' columns from
# 'first', diffusivity 'gamma' (one for every column, or one each) with a
# subgrid model's 'share' of it, or nothing.
function explicitPart!(S, convection, space, hostGrid, U, first, n, flux, rho, gamma, share, ws,
                       exec)
  nc = hostGrid.nCells
  m  = mark!(ws)
  W  = alloc!(ws, nc, n)
  forEachCell(exec, 1 : nc) do c
    for k = 1 : n
      W[c, k] = U[c, first + k - 1]
    end
  end
  fill!(S, zero(eltype(S)))
  convectionSource!(S, convection, space.gradient, hostGrid, W, flux, rho, ws, exec)
  viscousSource!(S, space.faceGradient, hostGrid, W, gamma, share, ws, exec)
  release!(ws, m)
  return S
end

# A diffusivity for column k: one for every column, or each column's own.
@inline columnCoefficient(gamma::Number, k) = gamma
@inline columnCoefficient(gamma::SmallVec, k) = pick(gamma, k)

# Column k's diffusivity at face f, with the eddy viscosity there over the
# column's number where a subgrid model gives one.
@inline faceCoefficient(gamma, ::Nothing, number, f, k) = columnCoefficient(gamma, k)
@inline faceCoefficient(gamma, E_f, number, f, k) =
  columnCoefficient(gamma, k) + E_f[f] / columnCoefficient(number, k)

eddyFace(::Nothing) = nothing
eddyFace(fields::SubgridFields) = fields.face
eddyFace(share::EddyShare) = share.face
eddyNumber(::Nothing) = nothing
eddyNumber(share::EddyShare) = share.number

convectionSource!(S, ::Upwind, gs, hostGrid, W, flux, rho, ws, exec) = nothing

# Each face's linear value less its upwind one, '-rho phi_out (x_lin - x_up) / V'
# summed over the cell's faces, for each of W's columns. The upwind cell's
# gradient carries its value from where it lives to the face; an inflow through
# a condition's face, whose upwind value is the face's own, has none.
function convectionSource!(S, cs::LinearUpwind, gs, hostGrid::Grid{D}, W, flux, rho, ws,
                           exec) where {D}
  nc = hostGrid.nCells
  nv = size(W, 2)
  m  = mark!(ws)
  G  = velocityGradient!(alloc!(ws, nc, nv, D), gs, hostGrid, W, ws, exec)
  limitGradient!(G, cs.limiter, hostGrid, W, exec)

  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : nc) do c
    owned[c] || return
    vol = convert(eltype(S), cellVolume(grid, c))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      phiOut = -sgn * flux[f]
      up     = phiOut >= zero(phiOut) ? c : LCell(grid, f) + RCell(grid, f) - c
      g      = gradientCell(grid, up)
      g > 0 || continue
      dx = convert(SmallVec{D,eltype(S)}, faceCentroid(grid, f) - valueLocation(grid, up))
      for k = 1 : nv
        delta   = dot(SmallVec(d -> G[g, k, d], Val(D)), dx)
        S[c, k] -= rho * phiOut * delta / vol
      end
    end
  end
  release!(ws, m)
  return
end

# Under a 1D limiter whose ratio is the upwind cell's gradient: each face's
# value from the cell upwind of its flux less that cell's value, its gradient's
# increment to the face's centroid scaled by the face's own factor from the
# difference to the cell across the face ('faceIncrement'), summed as linear
# upwind's is. The cell across may be a condition's ghost, holding the value its
# relation states. The gradient is the ratio's, not the space's 'gs'. A cell
# beside a condition takes its gradient fitted with the ghosts across its faces
# among its samples ('boundaryFitGradients!').
function convectionSource!(S, cs::LinearUpwind{<:OneDLimiter{<:UpwindGradient}}, gs,
                           hostGrid::Grid{D}, W, flux, rho, ws, exec) where {D}
  nc = hostGrid.nCells
  nv = size(W, 2)
  limiter = cs.limiter
  rg = ratioGradient(limiter)
  m  = mark!(ws)
  G  = ratioGradients!(alloc!(ws, nc, nv, D), rg, hostGrid, W, ws, exec)
  boundaryFitGradients!(G, rg, hostGrid, W, exec)

  grid    = gridView(hostGrid, exec)
  owned   = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : nc) do c
    owned[c] || return
    T   = eltype(S)
    vol = convert(T, cellVolume(grid, c))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      phiOut = -sgn * flux[f]
      nbr    = LCell(grid, f) + RCell(grid, f) - c
      up, dn = phiOut >= zero(phiOut) ? (c, nbr) : (nbr, c)
      g      = gradientCell(grid, up)
      g > 0 || continue
      x_up = valueLocation(grid, up)
      d    = convert(SmallVec{D,T}, valueLocation(grid, dn) - x_up)
      dx   = convert(SmallVec{D,T}, faceCentroid(grid, f) - x_up)
      for k = 1 : nv
        delta   = faceIncrement(limiter, SmallVec(j -> G[g, k, j], Val(D)), d, dx,
                                W[dn, k] - W[up, k])
        S[c, k] -= rho * phiOut * delta / vol
      end
    end
  end
  release!(ws, m)
  return
end

# The ratio's gradient at every cell a face reads one at. A cut cell whose
# neighbours do not span every direction, as one where a body meets the
# domain's edge may not, takes none and is first order, as every cut cell is in
# the compressible space; any other cell's singular fit is a failure.
function ratioGradients!(G, gs, hostGrid, W, ws, exec)
  grid = gridView(hostGrid, exec)
  real = realStateMask(hostGrid, exec)
  _, fail = grad!(G, gs, hostGrid, W, exec; cells = UpwindGradientCells(grid), ws = ws,
                  neighbours = real)
  checkFailure(hostGrid, fail, "the velocity gradient")
  hostGrid.recipe isa EmbeddedBody &&
    grad!(G, gs, hostGrid, W, exec; cells = CutGradientCells(grid), ws = ws, neighbours = real)
  return G
end

# The gradients of the cells beside a condition, but a cut cell, fitted again
# with the ghosts across their faces among their samples, each holding the
# value its condition's relation states at the cell's mirror image
# ('boundaryFitGradient'): fitted to the cells holding a state of their own
# alone, a cell beside a wall takes toward the cell across from the wall the
# difference to that very cell, a ratio of one whatever the flow. A cut cell
# keeps its fit, as linear upwind's does.
function boundaryFitGradients!(G, gs, hostGrid::Grid{D}, W, exec) where {D}
  grid = gridView(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    (cellNeedsGradient(grid, c) && cellHasBoundary(grid, c) && !isCutCell(grid, c)) || return
    for k = 1 : size(W, 2)
      g = boundaryFitGradient(gs, grid, W, G, c, k, Val(D))
      for j = 1 : D
        G[c, k, j] = g[j]
      end
    end
  end
  return
end

# Central convection has no explicit part: its matrix holds it whole.
convectionSource!(S, ::Central, gs, hostGrid::Grid, W, flux, rho, ws, exec) = nothing

# Each face's WENO value from the upwind cell's line less the upwind value,
# '-rho phi_out (x_weno - x_up) / V' summed over the cell's faces, for each of W's
# columns. Inflow through a condition's face takes the face's own value, so it
# has none.
function convectionSource!(S, cs::WENOUpwind{<:WENO}, gs, hostGrid::CartesianGrid{D}, W, flux, rho, ws,
                           exec) where {D}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  weno  = cs.weno
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    vol = convert(eltype(S), cellVolume(grid, c))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      phiOut = -sgn * flux[f]
      nbr    = LCell(grid, f) + RCell(grid, f) - c
      inflow = phiOut < zero(phiOut)
      (inflow && conditionGhost(grid, nbr)) && continue
      up  = inflow ? nbr : c
      dir = (up == LCell(grid, f)) ? 1 : -1
      step, m2, m1, p1, p2 = wenoLine(grid, up, faceDirection(grid, f), dir)
      for k = 1 : size(W, 2)
        xf = wenoFace(weno, W, k, up, step, m2, m1, p1, p2)
        S[c, k] -= rho * phiOut * (xf - W[up, k]) / vol
      end
    end
  end
  return
end

# Each face's value from the upwind cell's CWENOZ reconstruction less the upwind
# value, '-rho phi_out (x_cwenoz - x_up) / V' summed over the cell's faces, for
# each of W's columns. The fallback's limited gradient is computed first
# wherever a face reads one, and the blend replaces it where the cell fits; an
# inflow through a condition's face, whose upwind value is the face's own, has
# none.
function convectionSource!(S, cs::WENOUpwind{<:CWENOZ}, gs, hostGrid::Grid{D}, W, flux, rho, ws,
                           exec) where {D}
  nc, nv = hostGrid.nCells, size(W, 2)
  NM = momentEntries(Val(D))
  VM = Val(NM)
  m  = mark!(ws)
  G  = velocityGradient!(alloc!(ws, nc, nv, D), gs, hostGrid, W, ws, exec)
  limitGradient!(G, cs.weno.fallback, hostGrid, W, exec)
  moment = alloc!(ws, nc, NM)
  hess   = alloc!(ws, nc, nv, NM)
  cellMoments!(moment, hostGrid, ws, exec)
  fill!(hess, zero(eltype(hess)))
  quadraticFit!(G, hess, cs.weno, hostGrid, W, moment, AnyFaceState(), nothing, Val(nv), exec)

  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : nc) do c
    owned[c] || return
    vol = convert(eltype(S), cellVolume(grid, c))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      phiOut = -sgn * flux[f]
      up     = phiOut >= zero(phiOut) ? c : LCell(grid, f) + RCell(grid, f) - c
      g      = gradientCell(grid, up)
      g > 0 || continue
      dx = convert(SmallVec{D,eltype(S)}, faceCentroid(grid, f) - valueLocation(grid, up))
      Mf = faceSecondMoment(grid, f)
      M  = SmallVec(k -> moment[g, k] - convert(eltype(S), Mf[k]), VM)
      for k = 1 : nv
        delta   = dot(SmallVec(d -> G[g, k, d], Val(D)), dx) +
                  quadraticTerm(SmallVec(j -> hess[g, k, j], VM), M, dx, Val(D), VM)
        S[c, k] -= rho * phiOut * delta / vol
      end
    end
  end
  release!(ws, m)
  return
end

viscousSource!(S, ::Uncorrected, hostGrid, W, mu, share, ws, exec) = nothing

# The part of each face's viscous flux 'mu A du/dn' the two-point weight does not
# carry, '-mu A sgn corr / V' summed over the cell's faces where it applies, for
# each of W's columns with its own 'mu' at the face ('faceCoefficient').
function viscousSource!(S, fg::Corrected, hostGrid::Grid{D}, W, mu, share, ws, exec) where {D}
  nc  = hostGrid.nCells
  nv  = size(W, 2)
  m   = mark!(ws)
  G   = diffusedGradient(share, fg, hostGrid, W, ws, exec)
  E_f = eddyFace(share)
  num = eddyNumber(share)

  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : nc) do c
    owned[c] || return
    vol = convert(eltype(S), cellVolume(grid, c))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      correctedFace(grid, f) || continue
      _, t   = faceGradientGeometry(grid, f, eltype(S))
      cL, cR = LCell(grid, f), RCell(grid, f)
      area   = convert(eltype(S), faceArea(grid, f))
      for k = 1 : nv
        corr = zero(eltype(S))
        for d = 1 : D
          corr += (G[cL, k, d] + G[cR, k, d]) / 2 * t[d]
        end
        S[c, k] -= faceCoefficient(mu, E_f, num, f, k) * area * sgn * corr / vol
      end
    end
  end
  release!(ws, m)
  return
end

# The cell gradient of the columns a corrected face gradient diffuses: the one a
# subgrid model's share took already, or taken here.
diffusedGradient(share::EddyShare{<:Any,<:Any,<:AbstractArray}, fg, hostGrid::Grid, W, ws, exec) =
  share.gradient
diffusedGradient(share, fg, hostGrid::Grid{D}, W, ws, exec) where {D} =
  velocityGradient!(alloc!(ws, hostGrid.nCells, size(W, 2), D), fg.gradient, hostGrid, W, ws, exec)

# The part of a subgrid stress a varying viscosity leaves beside the operator's
# 'div(mu_t grad u)': 'div(mu_t (grad u)^T)', per unit volume on owned cells, each
# face's 'mu_t A (grad u)^T . n' from its velocity gradient ('faceGradientVector')
# summed with the face's sign out of the cell. With a uniform viscosity it is
# 'mu_t grad(div u)', nothing for a velocity free of divergence, which is why
# the molecular viscosity's share is left out.
transposedStress!(S, sgs, ::Nothing, hostGrid, exec) = nothing

function transposedStress!(S, ::SubgridModel, fields::SubgridFields, hostGrid::Grid{D},
                           exec) where {D}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  W, G, E_f = fields.velocity, fields.gradient, fields.face
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    T   = typeof(zero(S[c, 1]))
    vol = convert(T, cellVolume(grid, c))
    for i = 1 : nCellFaces(grid, c)
      f, sgn = cellFace(grid, c, i)
      cL, cR = LCell(grid, f), RCell(grid, f)
      gL, gR = gradientCell(grid, cL), gradientCell(grid, cR)
      n      = convert(SmallVec{D,T}, faceNormal(grid, f))
      tn     = SmallVec(ntuple(_ -> zero(T), Val(D)))
      for j = 1 : D
        tn = tn + n[j] * faceGradientVector(grid, f, G, j, W[cL, j], W[cR, j], gL, gR)
      end
      area = convert(T, faceArea(grid, f))
      for k = 1 : D
        S[c, k] -= E_f[f] * area * sgn * tn[k] / vol
      end
    end
  end
  return
end

# The cell gradient of W's columns, the velocity's or the scalars',
# '(cell, column, direction)', wherever a face reads one: owned cells and their
# face neighbours, each from the cells holding a state of their own.
function velocityGradient!(G, gs, hostGrid, W, ws, exec)
  _, fail = grad!(G, gs, hostGrid, W, exec; cells = gridView(hostGrid, exec).needsGradient,
                  ws = ws, neighbours = realStateMask(hostGrid, exec))
  checkFailure(hostGrid, fail, "the velocity gradient")
  return G
end

limitGradient!(G, ::Unlimited, hostGrid, W, exec) = nothing

# Each component's gradient limited so that the linear field stays within the
# values of the cell, its neighbours holding a state of their own and its faces
# to a condition ('conditionFaceRange'), sampled at the limiter's points: the
# cell's vertices, or its neighbours' value locations in 1D, or its faces'
# centroids, a condition's face's included.
function limitGradient!(G, limiter::MultiDLimiter, hostGrid::Grid{D}, W, exec) where {D}
  grid   = gridView(hostGrid, exec)
  real   = realStateMask(hostGrid, exec)
  points = limiterPoints(limiter)
  for k = 1 : size(W, 2)
    forEachCell(exec, 1 : hostGrid.nCells) do c
      cellNeedsGradient(grid, c) || return
      umin, umax = W[c, k], W[c, k]
      nbrs = stencil(grid, c, WideNeighbours())
      for i = 1 : length(nbrs)
        cc = nbrs[i]
        real[cc] || continue
        umin = min(umin, W[cc, k])
        umax = max(umax, W[cc, k])
      end
      umin, umax = conditionFaceRange(grid, real, W, c, k, umin, umax)
      G_c  = SmallVec(d -> G[c, k, d], Val(D))
      cent = valueLocation(grid, c)
      G_l  = limitedGradient(limiter, G_c, W[c, k], umin, umax, limitPointCount(points, grid, c, Val(D)),
                             i -> limitPoint(points, grid, c, i, Val(D)), cent)
      for d = 1 : D
        G[c, k, d] = G_l[d]
      end
    end
  end
  return
end

# The range [umin, umax] of W's column k widened by the value at each of cell
# c's faces to a condition, the mean of the cell and the condition's ghost: the
# value the condition's relation states there, an inflow's or a wall's, or
# under a zero gradient the cell's own. The ghost's own value, past the face, can
# lie outside a scalar's bounds. A cut cell keeps the range of the cells.
@inline function conditionFaceRange(grid, real, W, c, k, umin, umax)
  (cellHasBoundary(grid, c) && !isCutCell(grid, c)) || return umin, umax
  for i = 1 : nCellFaces(grid, c)
    f, _ = cellFace(grid, c, i)
    g    = LCell(grid, f) + RCell(grid, f) - c
    real[g] && continue
    v    = (W[c, k] + W[g, k]) / 2
    umin = min(umin, v)
    umax = max(umax, v)
  end
  return umin, umax
end

# Each condition face's relation weight on its own interior cell, averaged over
# the velocity's components, which is what eliminating the ghost from the
# interior row takes off its diagonal: 1 for a zero gradient, -1 for a mirror.
# Zero on every other face. Built where the conditions are.
function conditionFaceWeights(physics, hostGrid::Grid{D}) where {D}
  weight = zeros(nComputedFaces(hostGrid))
  grid   = gridView(hostGrid)
  for group in values(hostGrid.boundaryGroup), ib = 1 : group.nf
    f = group.bface[ib]
    f <= length(weight) || continue
    c, g = group.bcell[ib], group.gcell[ib]
    conditionGhost(grid, g) || continue
    acc = 0.0
    for k = 1 : D
      rel = ghostRelation(relationForm(group.boundaryCondition), physics, grid, f, c, g, group.dx[ib], k)
      for j = 1 : length(rel)
        rel.src[j] == c && (acc += rel.a[j])
      end
    end
    weight[f] = acc / D
  end
  return weight
end

# PISO's 'rAU = 1/A' on owned cells, in column D + 1 of HA, with 'A' the momentum
# diagonal of the upwind row the ghosts are eliminated from: a condition face's
# coefficient 'a' and its ghost's weight 'alpha' on the cell make 'a (1 - alpha)'.
# The upwind row is the matrix's own unless the matrix takes the two cells'
# mean, whose diagonal holds none of the convection: a corrector is a Jacobi
# step on the momentum, which wants a dominant diagonal, and 'HbyA' is
# consistent with any 'rAU'. The pressure equation's coupling is then this row's.
# A convective outlet's share of the row, its face's time derivative, comes off
# with its ghost, so the coupling there is the zero gradient's its ghost row
# states: a steady flow has no such share, and its answer is then a
# 'PressureOutlet''s, whatever the step.
function momentumCoupling!(HA, op::ConvectionDiffusionOperator, faceWeight,
                           hostGrid::Grid{D}, exec) where {D}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  flux, diag = op.flux, op.diag
  wts, fv    = op.weights, op.faceValue
  form, sink = op.form, op.sink
  out        = op.outlet
  T = eltype(HA)
  rho, gamma, sigma = convert(T, op.rho), loopDiffusivity(T, op.gamma), loopTimeWeight(T, op.sigma)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    acc = zero(rho)
    for i = 1 : nCellFaces(grid, c)
      f, nbr, a = convectionDiffusionFace(grid, c, i, flux, rho, gamma, wts, UpwindFaceValue())
      conditionGhost(grid, nbr) && (acc += a * faceWeight[f])
      acc = withOutlet(acc, out, grid, f, nbr, a, one(rho))
    end
    A = upwindDiagonal(fv, diag, grid, c, flux, rho, gamma, wts, form, sigma, sink, out)
    HA[c, D + 1] = one(rho) / (A - acc / convert(typeof(rho), cellVolume(grid, c)))
  end
  return
end

# Row c's diagonal with upwind convection: the operator's own where it is
# upwind, and otherwise formed as 'interiorDiagonal!' forms it, a convective
# outlet's share with it.
@inline upwindDiagonal(::UpwindFaceValue, diag, grid, c, flux, rho, gamma, wts, form, sigma,
                       sink, out) = diag[c]
@inline function upwindDiagonal(::MeanFaceValue, diag, grid, c, flux, rho, gamma, wts, form,
                                sigma, sink, out)
  acc = zero(rho)
  for i = 1 : nCellFaces(grid, c)
    f, nbr, a = convectionDiffusionFace(grid, c, i, flux, rho, gamma, wts, UpwindFaceValue())
    acc += a
    acc = withOutlet(acc, out, grid, f, nbr, a, one(rho))
  end
  acc = continuityTerm(form, acc, grid, c, flux, rho, one(rho))
  return timeTerm(sigma, sink, c) + acc / convert(typeof(rho), cellVolume(grid, c))
end

# 'HbyA' for one component on owned cells, 'u + rAU (sigma u0 + S - M u)', from
# 'y = M u' with the ghosts holding their relations, the old levels' explicit
# part, the explicit source 'S' and HA's 'rAU'.
function momentumHbyA!(HA, k, y, U, old, S, op::ConvectionDiffusionOperator,
                       hostGrid::Grid{D}, exec) where {D}
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    HA[c, k] = U[c, k] + (withSource(S, oldTerm(old, c, k), c, k) - y[c]) * HA[c, D + 1]
  end
  return
end

# Each computed face's normal derivative of U's column 'col' times its area,
# 'A dx/dn': the pressure operator's two-point weight, and under a corrected
# face gradient the correction from the cell gradient 'Gc', read on both sides.
function faceNormalFlux!(q, op::PressureOperator, fg, hostGrid, U, col, Gc, exec)
  grid = gridView(hostGrid, exec)
  wts  = op.weights
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    cL, cR = LCell(grid, f), RCell(grid, f)
    q[f] = convert(eltype(q), wts[f]) * (U[cR, col] - U[cL, col]) +
           nonOrthogonalPart(fg, grid, f, Gc, eltype(q))
  end
  return q
end

@inline nonOrthogonalPart(::Uncorrected, grid, f, Gc, ::Type{T}) where {T} = zero(T)
@inline function nonOrthogonalPart(::Corrected, grid, f, Gc, ::Type{T}) where {T}
  correctedFace(grid, f) || return zero(T)
  return convert(T, faceArea(grid, f)) * faceGradient(grid, f, Gc).corr
end

# Zero on every face whose flux a condition imposes: a wall carries the normal
# force and pressure gradient across it.
function zeroImposedFaces!(q, hostGrid, physics, exec)
  for group in values(hostGrid.boundaryGroup)
    imposedVelocity(group.boundaryCondition, physics) === nothing && continue
    faces = boundaryArrays(hostGrid, group, exec).bface
    nf    = nComputedFaces(hostGrid)
    forEachCell(exec, eachindex(faces)) do i
      f = faces[i]
      f <= nf && (q[f] = zero(eltype(q)))
    end
  end
  return q
end

# Each owned cell's vector reconstructed from a face field 'q', a flux along each
# face's normal, divided by 'coef' where it is given: the 'v' minimising
# 'sum_f A_f (v.n_f - q_f/(coef_f A_f))^2', so '(sum_f A_f n n^T) v = sum_f n_f q_f/coef_f'.
# Into R's first D columns.
function faceReconstruction!(R, q, coef, hostGrid::Grid{D}, exec) where {D}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    z = zero(R[c, 1])
    M = SmallVec(ntuple(_ -> z, Val(D * D)))
    r = SmallVec(ntuple(_ -> z, Val(D)))
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      n = convert(SmallVec{D,typeof(z)}, faceNormal(grid, f))
      a = convert(typeof(z), faceArea(grid, f))
      M = M + a * SmallVec(ntuple(k -> n[(k - 1) ÷ D + 1] * n[(k - 1) % D + 1], Val(D * D)))
      r = r + n * faceShare(q, coef, f)
    end
    v, _ = solveNormalEquations(M, r, Val(D))
    for k = 1 : D
      R[c, k] = v[k]
    end
  end
  return R
end

@inline faceShare(q, ::Nothing, f) = q[f]
@inline faceShare(q, coef, f) = q[f] / coef[f]

# The transpose of the symmetry-preserving coupling's face interpolation
# ('shareWeight') applied to a face field 'q' of fluxes, each divided by 'coef'
# where it is given: each owned cell's 'sum_f s_cf q_f n_f', 's_cf' the distance
# along the face's normal from where the cell's value lives to the face, solved
# with the cell's 'sum_f A_f s_cf n_f n_f^T'. Where every face is orthogonal to the
# line from the cell to it, that matrix is the cell's volume times the
# identity, and 'sum_c V_c u_c . v_c = sum_f d_f q_f n_f . u_f', 'u_f' the velocity
# interpolated to the face and 'd_f' its two values' distance: a face field does
# the same work on the cells as on the faces. Elsewhere the matrix keeps a
# uniform field exact. Into R's first D columns.
function faceTranspose!(R, q, coef, hostGrid::Grid{D}, exec) where {D}
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    T  = typeof(zero(R[c, 1]))
    xc = valueLocation(grid, c)
    M  = SmallVec(ntuple(_ -> zero(T), Val(D * D)))
    r  = SmallVec(ntuple(_ -> zero(T), Val(D)))
    for i = 1 : nCellFaces(grid, c)
      f, _ = cellFace(grid, c, i)
      nf = faceNormal(grid, f)
      s  = convert(T, abs(dot(faceCentroid(grid, f) - xc, nf)))
      n  = convert(SmallVec{D,T}, nf)
      a  = convert(T, faceArea(grid, f))
      M  = M + (a * s) * SmallVec(ntuple(k -> n[(k - 1) ÷ D + 1] * n[(k - 1) % D + 1],
                                          Val(D * D)))
      r  = r + (s * faceShare(q, coef, f)) * n
    end
    v, _ = solveNormalEquations(M, r, Val(D))
    for k = 1 : D
      R[c, k] = v[k]
    end
  end
  return R
end

# A cell vector from a face field, each face's value divided by 'coef' where it
# is given, as a correction that works from the faces builds it.
cellFromFaces!(R, ::FaceReconstruction, q, coef, hostGrid, exec) =
  faceReconstruction!(R, q, coef, hostGrid, exec)
cellFromFaces!(R, ::SymmetryPreserving, q, coef, hostGrid, exec) =
  faceTranspose!(R, q, coef, hostGrid, exec)

# The predictor's pressure gradient, less the body force where there is one.
# With the cell gradient it is the pressure's gradient by the correction's own
# scheme, the faces where a condition states the pressure among its neighbours
# (the operator's 'stated'); from the faces, the reconstruction or the transpose
# of each face's 'A dp/dn' less the force's face flux 'qF', zero where a
# condition imposes the flux.
function predictorGradient!(G, vc::CellGradient, space, hostGrid, U, ip, qF, op, physics, ws,
                            exec)
  return cellGradient!(G, vc.gradient, hostGrid, U, ip, exec; faces = op.stated)
end

function predictorGradient!(G, vc::Union{FaceReconstruction,SymmetryPreserving}, space,
                            hostGrid::Grid{D}, U, ip, qF, op, physics, ws, exec) where {D}
  m  = mark!(ws)
  q  = alloc!(ws, nComputedFaces(hostGrid))
  Gc = alloc!(ws, hostGrid.nCells, D)
  computesGradient(space.faceGradient) &&
    cellGradient!(Gc, space.gradient, hostGrid, U, ip, exec;
                  cells = gridView(hostGrid, exec).needsGradient)
  faceNormalFlux!(q, op, space.faceGradient, hostGrid, U, ip, Gc, exec)
  qF === nothing || (q .-= qF)
  zeroImposedFaces!(q, hostGrid, physics, exec)
  cellFromFaces!(G, vc, q, nothing, hostGrid, exec)
  release!(ws, m)
  return G
end

# The velocity's correction once the flux is: with the cell gradient,
# 'u = HbyA - rAU grad p'; with the faces' reconstruction, 'u = HbyA + rAU v',
# 'v' reconstructed from each face's correction '(phi - phiH)/rAU_f', where
# 'phiH' is the flux 'HbyA' predicts, without the force's; symmetry-preserving,
# the same with 'v' the transpose of those corrections. The cell's own 'rAU'
# multiplies, which is the momentum row's: the faces' corrections carry theirs.
function correctCellVelocity!(vc::CellGradient, U, HA, G, phi, phiH, coef, op, space,
                              hostGrid, ip, ws, exec)
  cellGradient!(G, vc.gradient, hostGrid, U, ip, exec; faces = op.stated)
  correctVelocity!(U, HA, G, hostGrid, exec)
  return
end

function correctCellVelocity!(vc::Union{FaceReconstruction,SymmetryPreserving}, U, HA, G, phi,
                              phiH, coef, op, space, hostGrid::Grid{D}, ip, ws,
                              exec) where {D}
  m = mark!(ws)
  q = alloc!(ws, nComputedFaces(hostGrid))
  q .= phi .- phiH
  cellFromFaces!(G, vc, q, coef, hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    r = HA[c, D + 1]
    for k = 1 : D
      U[c, k] = HA[c, k] + r * G[c, k]
    end
  end
  release!(ws, m)
  return
end

# The predicted flux with the force's face flux, 'phiH + rAU_f qF', and the
# conditions' imposed flux again; 'phiH' itself where there is no force.
withForceFlux(phiB, phiH, ::Nothing, coef, hostGrid, physics, exec) = phiH

function withForceFlux(phiB, phiH, qF, coef, hostGrid, physics, exec)
  forEachCell(exec, 1 : nComputedFaces(hostGrid)) do f
    phiB[f] = phiH[f] + coef[f] * qF[f]
  end
  imposeFaceFluxes!(phiB, hostGrid, physics, exec)
  return phiB
end

# 'u = HbyA - rAU grad p' on every owned cell.
function correctVelocity!(U, HA, G, hostGrid::Grid{D}, exec) where {D}
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    r = HA[c, D + 1]
    for k = 1 : D
      U[c, k] = HA[c, k] - r * G[c, k]
    end
  end
  return
end

# The cell gradient of U's column 'col' on 'cells', owned ones by default, from
# cells holding a state of their own, a box's corner ghosts being filled by no
# condition, and the 'faces' where a condition states the value.
function cellGradient!(G, gs, hostGrid, U, col, exec; cells = ownedMask(hostGrid, exec),
                       faces = nothing)
  _, fail = grad!(G, gs, hostGrid, view(U, :, col), exec;
                  cells = cells, neighbours = realStateMask(hostGrid, exec), faces = faces)
  checkFailure(hostGrid, fail, "the pressure gradient")
  return G
end
