# The subgrid models of a large-eddy simulation: the eddy viscosity each gives
# the scales the mesh does not hold.

"""
    Smagorinsky(; Cs = 0.17, filter = CubeRootVolume())

Smagorinsky's subgrid model [Smagorinsky1963](@cite): the kinematic eddy
viscosity `(Cs Delta)^2 sqrt(2 S:S)`, `S` the strain rate and `Delta` the
`filter` width, with Lilly's constant [Lilly1967](@cite) by default. It
vanishes in a rotation and acts in any strain, a laminar shear included, and
does not fall to zero toward a wall; the face of a `NoSlipWall` carries none.
"""
struct Smagorinsky{T, FW<:FilterWidth} <: SubgridModel
  Cs     :: T
  filter :: FW
end

function Smagorinsky(; Cs::Real = 0.17, filter::FilterWidth = CubeRootVolume())
  Cs >= 0 || error("Smagorinsky: the constant Cs may not be negative.")
  return Smagorinsky(float(Cs), filter)
end

withFloatType(::Type{T}, m::Smagorinsky) where {T} =
  Smagorinsky{T, typeof(m.filter)}(m.Cs, m.filter)

@inline filterStrategy(m::Smagorinsky) = m.filter

@inline function eddyViscosity(m::Smagorinsky, g::SmallMat{3}, delta)
  l = m.Cs * delta
  return l * l * sqrt(strainRateSquared(g))
end

"""
    WALE(; Cw = 0.325, filter = CubeRootVolume())

The wall-adapting local eddy-viscosity model [NicoudDucros1999](@cite): the
kinematic eddy viscosity
`(Cw Delta)^2 (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))`, `S` the strain
rate and `Sd` the traceless symmetric part of the velocity gradient squared.
It vanishes in a pure shear and falls as the cube of the distance to a wall,
with no damping; it acts in a solid-body rotation.
"""
struct WALE{T, FW<:FilterWidth} <: SubgridModel
  Cw     :: T
  filter :: FW
end

function WALE(; Cw::Real = 0.325, filter::FilterWidth = CubeRootVolume())
  Cw >= 0 || error("WALE: the constant Cw may not be negative.")
  return WALE(float(Cw), filter)
end

withFloatType(::Type{T}, m::WALE) where {T} = WALE{T, typeof(m.filter)}(m.Cw, m.filter)

@inline filterStrategy(m::WALE) = m.filter

@inline function eddyViscosity(m::WALE, g::SmallMat{3,T}, delta) where {T}
  g2 = matrixSquare(g)
  tr = (g2[1,1] + g2[2,2] + g2[3,3]) / 3
  dd = zero(T)
  for i = 1 : 3, j = 1 : 3
    d   = (g2[i,j] + g2[j,i]) / 2 - (i == j ? tr : zero(T))
    dd += d * d
  end
  ss = strainRateSquared(g) / 2
  # The powers by square roots: x^(3/2), x^(5/2) and x^(5/4).
  below = ss * ss * sqrt(ss) + dd * sqrt(sqrt(dd))
  l     = m.Cw * delta
  return below > 0 ? l * l * dd * sqrt(dd) / below : zero(T)
end

"""
    Vreman(; c = 0.07, filter = CubeRootVolume())

Vreman's model [Vreman2004](@cite): the kinematic eddy viscosity
`c sqrt(B / (g:g))`, `g` the velocity gradient and `B` the second invariant of
`Delta^2 g g^T`. It is algebraic in the first derivatives, vanishes in a pure
shear and falls with the distance to a wall; it acts in a solid-body rotation.
`c` is about `2.5 Cs^2` of Smagorinsky's constant.
"""
struct Vreman{T, FW<:FilterWidth} <: SubgridModel
  c      :: T
  filter :: FW
end

function Vreman(; c::Real = 0.07, filter::FilterWidth = CubeRootVolume())
  c >= 0 || error("Vreman: the constant c may not be negative.")
  return Vreman(float(c), filter)
end

withFloatType(::Type{T}, m::Vreman) where {T} = Vreman{T, typeof(m.filter)}(m.c, m.filter)

@inline filterStrategy(m::Vreman) = m.filter

@inline function eddyViscosity(m::Vreman, g::SmallMat{3,T}, delta) where {T}
  b  = gramRows(g)
  gg = b[1,1] + b[2,2] + b[3,3]
  B  = b[1,1] * b[2,2] - b[1,2] * b[1,2] + b[1,1] * b[3,3] - b[1,3] * b[1,3] +
       b[2,2] * b[3,3] - b[2,3] * b[2,3]
  return gg > 0 ? m.c * delta * delta * sqrt(max(B, zero(T)) / gg) : zero(T)
end

"""
    Sigma(; Csigma = 1.35, filter = CubeRootVolume())

The Sigma model [Nicoud2011](@cite): the kinematic eddy viscosity
`(Csigma Delta)^2 s3 (s1 - s2) (s2 - s3) / s1^2` from the singular values
`s1 >= s2 >= s3` of the velocity gradient. It vanishes in a pure shear, in a
solid-body rotation, in any flow of two dimensions and two components and in
an axisymmetric or isotropic expansion, and falls as the cube of the distance
to a wall.
"""
struct Sigma{T, FW<:FilterWidth} <: SubgridModel
  Csigma :: T
  filter :: FW
end

function Sigma(; Csigma::Real = 1.35, filter::FilterWidth = CubeRootVolume())
  Csigma >= 0 || error("Sigma: the constant Csigma may not be negative.")
  return Sigma(float(Csigma), filter)
end

withFloatType(::Type{T}, m::Sigma) where {T} = Sigma{T, typeof(m.filter)}(m.Csigma, m.filter)

@inline filterStrategy(m::Sigma) = m.filter

@inline function eddyViscosity(m::Sigma, g::SmallMat{3,T}, delta) where {T}
  s1, s2, s3 = singularValues(g)
  l = m.Csigma * delta
  return s1 > 0 ? max(l * l * s3 * (s1 - s2) * (s2 - s3) / (s1 * s1), zero(T)) : zero(T)
end

# g g and g g^T for a 3 x 3 matrix.
@inline matrixSquare(g::SmallMat{3,T}) where {T} =
  SmallMat{3,T}(ntuple(i -> SmallVec(j -> g[i,1] * g[1,j] + g[i,2] * g[2,j] + g[i,3] * g[3,j],
                                     Val(3)), Val(3)))
@inline gramRows(g::SmallMat{3,T}) where {T} =
  SmallMat{3,T}(ntuple(i -> SmallVec(j -> g[i,1] * g[j,1] + g[i,2] * g[j,2] + g[i,3] * g[j,3],
                                     Val(3)), Val(3)))

# The singular values of a 3 x 3 matrix, largest first. The two largest are the
# roots of the eigenvalues of g g^T in closed form, from its invariants; the
# smallest is the determinant over their product, which a closed form would
# give as a difference of the others: it is exactly zero for a flow that does
# not vary along an axis, and keeps its digits beside a wall.
@inline function singularValues(g::SmallMat{3,T}) where {T}
  b  = gramRows(g)
  i1 = b[1,1] + b[2,2] + b[3,3]
  i2 = b[1,1] * b[2,2] - b[1,2] * b[1,2] + b[1,1] * b[3,3] - b[1,3] * b[1,3] +
       b[2,2] * b[3,3] - b[2,3] * b[2,3]
  det = g[1,1] * (g[2,2] * g[3,3] - g[2,3] * g[3,2]) - g[1,2] * (g[2,1] * g[3,3] - g[2,3] * g[3,1]) +
        g[1,3] * (g[2,1] * g[3,2] - g[2,2] * g[3,1])
  a1 = max(i1 * i1 / 9 - i2 / 3, zero(T))
  a2 = i1 * i1 * i1 / 27 - i1 * i2 / 6 + det * det / 2
  ra = sqrt(a1)
  a3 = a1 > 0 ? acos(clamp(a2 / (a1 * ra), -one(T), one(T))) / 3 : zero(T)
  s1 = sqrt(max(i1 / 3 + 2 * ra * cos(a3), zero(T)))
  s2 = sqrt(max(i1 / 3 - 2 * ra * cos(convert(T, pi) / 3 + a3), zero(T)))
  s3 = s1 * s2 > 0 ? abs(det) / (s1 * s2) : zero(T)
  return s1, s2, s3
end

"""
    DynamicSmagorinsky(; CsMax = 0.5, filter = CubeRootVolume(), testFilter = FaceFilter(),
                       average = FilterAverage())

Smagorinsky's model with its coefficient `C = Cs^2` from the flow, by Germano's
identity between the mesh's filter of width `Delta` and the coarser
`testFilter` [Germano1991](@cite), with Lilly's least squares
[Lilly1992](@cite), Favre-filtered in a compressible flow [Moin1991](@cite):
`C = (L:M) / (M:M)`, `L` the stress the test filter resolves,
`filter(rho u u) - filter(rho u) filter(rho u) / filter(rho)`, and
`M = 2 Delta^2 (filter(rho |S| S^d) - alpha^2 filter(rho) |S_t| S_t^d)`, `S_t`
the test-filtered strain rate and `alpha` the test filter's width over
`Delta`. The numerator and the denominator are averaged by `average`, and the
coefficient is clipped to `[0, CsMax^2]`: at zero, so the eddy viscosity
`C Delta^2 |S|` never hands energy back to the resolved scales, and at
`CsMax^2`, since where the strain vanishes and the resolved stress does not, in
a rotation, the ratio is unbounded. It vanishes in a laminar parallel flow, a
shear layer or a channel's. The coefficient is the step's start's, which an
explicit scheme keeps for its stages; `dynamicCoefficient(integ)` returns it
before it is clipped. Under `LagrangianAverage()` the averages are two scalars
of the state (`layout(physics).iK`), relaxed toward the step's contractions,
so the coefficient is the stage's state's; they may start at zero, from which
they relax, and an inflow states them, as `K`.
"""
struct DynamicSmagorinsky{T, FW<:FilterWidth, TF<:TestFilter, CA<:CoefficientAverage} <: SubgridModel
  CsMax      :: T
  filter     :: FW
  testFilter :: TF
  average    :: CA
end

function DynamicSmagorinsky(; CsMax::Real = 0.5, filter::FilterWidth = CubeRootVolume(),
                            testFilter::TestFilter = FaceFilter(),
                            average::CoefficientAverage = FilterAverage())
  CsMax > 0 || error("DynamicSmagorinsky: the bound CsMax must be positive.")
  return DynamicSmagorinsky(float(CsMax), filter, testFilter, average)
end

withFloatType(::Type{T}, m::DynamicSmagorinsky) where {T} =
  DynamicSmagorinsky(convert(T, m.CsMax), m.filter, withFloatType(T, m.testFilter), m.average)

@inline filterStrategy(m::DynamicSmagorinsky) = m.filter

# The coefficient reads the strain rate of each owned cell's face neighbours.
subgridGradientCells(::DynamicSmagorinsky, hostGrid, exec) = gridView(hostGrid, exec).needsGradient

# A symmetric 3 x 3 tensor as its six components, xx, yy, zz, xy, xz, yz: its
# double contraction with another, its deviatoric part, the symmetric part of a
# matrix and the outer product of a vector in D dimensions with itself.
@inline doubleDot(a::SmallVec{6}, b::SmallVec{6}) =
  a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + 2 * (a[4] * b[4] + a[5] * b[5] + a[6] * b[6])

@inline function deviatoric(s::SmallVec{6,T}) where {T}
  t = (s[1] + s[2] + s[3]) / 3
  return SmallVec(s[1] - t, s[2] - t, s[3] - t, s[4], s[5], s[6])
end

@inline symmetricPart(g::SmallMat{3}) =
  SmallVec(g[1,1], g[2,2], g[3,3], (g[1,2] + g[2,1]) / 2, (g[1,3] + g[3,1]) / 2, (g[2,3] + g[3,2]) / 2)

@inline function selfOuter(d::SmallVec{D,T}) where {D,T}
  e = SmallVec(i -> i <= D ? d[min(i, D)] : zero(T), Val(3))
  return SmallVec(e[1] * e[1], e[2] * e[2], e[3] * e[3], e[1] * e[2], e[1] * e[3], e[2] * e[3])
end

# What the procedure filters of a cell's strain rate, from its velocity
# gradient: 'rho |S| S^d' and 'rho S'.
@inline function strainSamples(rho, g::SmallMat{3})
  S = symmetricPart(g)
  return (rho * sqrt(2 * doubleDot(S, S))) * deviatoric(S), rho * S
end

# The velocity gradient of cell c among the stress model's gradients G.
@inline cellVelocityGradient(model, physics, G, c, ::Val{NG}, ::Val{D}) where {NG,D} =
  subgridVelocityGradient(model, physics, ntuple(k -> SmallVec(d -> G[c,k,d], Val(D)), Val(NG)))

# Germano's two contractions in owned cell c, 'L:M' and 'M:M', from the state U
# and the stress model's cell gradients G. The resolved stress is formed from
# each sample's velocity less the cell's, 'd', as
#     L = filter(rho d d) - filter(rho d) filter(rho d) / filter(rho),
# which is the same tensor and keeps the digits a mean velocity would take.
@inline function germanoContractions(sgs::DynamicSmagorinsky, model, physics, grid::GridOrView{D},
                                     Wf, U, G, c, NG) where {D}
  T  = eltype(U)
  uc = loadState(U, c, physics)
  rc = subgridDensity(physics, uc)
  vc = subgridVelocity(physics, uc)
  Qc, Rc = strainSamples(rc, cellVelocityGradient(model, physics, G, c, NG, Val(D)))

  area   = zero(T)
  offset = SmallVec(ntuple(_ -> zero(T), Val(D)))
  spread = zero(T)
  drho   = zero(T)
  rd     = offset
  rdd    = SmallVec(ntuple(_ -> zero(T), Val(6)))
  dQ     = rdd
  dR     = rdd
  for i = 1 : nCellFaces(grid, c)
    _, g, w, a, r = faceFilterSample(grid, Wf, c, i)
    area += a
    w > 0 || continue
    un = loadState(U, g, physics)
    rn = subgridDensity(physics, un)
    d  = subgridVelocity(physics, un) - vc
    Qn, Rn = strainSamples(rn, cellVelocityGradient(model, physics, G, g, NG, Val(D)))
    drho   += w * (rn - rc)
    rd      = rd + (w * rn) * d
    rdd     = rdd + (w * rn) * selfOuter(d)
    dQ      = dQ + w * (Qn - Qc)
    dR      = dR + w * (Rn - Rc)
    offset  = offset + w * r
    spread += w * dot(r, r)
  end

  rhat  = rc + drho / area
  m     = rd / area
  L     = rdd / area - selfOuter(m) / rhat
  St    = (Rc + dR / area) / rhat
  delta = convert(T, filterWidth(sgs.filter, grid, c))
  a2    = testRatioSquared(sgs.testFilter, area, offset, spread, delta, D)
  M     = (2 * delta * delta) * ((Qc + dQ / area) - (a2 * rhat * sqrt(2 * doubleDot(St, St))) * deviatoric(St))
  return doubleDot(L, M), doubleDot(M, M)
end

@inline coefficientRatio(lm, mm) = mm > 0 ? lm / mm : zero(lm)

# The two contractions, '(cell, 2)', in every owned cell, zero elsewhere.
function contractionField!(sgs::DynamicSmagorinsky, model, physics, hostGrid::Grid, Wf, U, G, ws,
                           exec)
  nc    = hostGrid.nCells
  NG    = Val(nTransportGradients(model, physics))
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  P     = alloc!(ws, nc, 2)
  forEachCell(exec, 1 : nc) do c
    P[c, 1] = zero(eltype(P))
    P[c, 2] = zero(eltype(P))
    owned[c] || return
    lm, mm  = germanoContractions(sgs, model, physics, grid, Wf, U, G, c, NG)
    P[c, 1] = lm
    P[c, 2] = mm
  end
  return P
end

# The dynamic coefficient C in every owned cell, before it is clipped, zero
# elsewhere: the contractions in each owned cell, and their ratio as 'average'
# takes it.
function germanoCoefficient!(sgs::DynamicSmagorinsky, model, physics, hostGrid::Grid, U, G, ws,
                             exec)
  Wf = filterFaces!(sgs.testFilter, hostGrid, ws, exec)
  P  = contractionField!(sgs, model, physics, hostGrid, Wf, U, G, ws, exec)
  return averagedCoefficient!(sgs.average, sgs.testFilter, hostGrid, Wf, P, ws, exec)
end

function averagedCoefficient!(::NoAverage, tf, hostGrid::Grid, Wf, P, ws, exec)
  owned = ownedMask(hostGrid, exec)
  C     = alloc!(ws, hostGrid.nCells)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    C[c] = owned[c] ? coefficientRatio(P[c, 1], P[c, 2]) : zero(eltype(C))
  end
  return C
end

# The average reads the contractions of each owned cell's face neighbours, a
# halo cell's from its owner.
function averagedCoefficient!(::FilterAverage, tf, hostGrid::Grid, Wf, P, ws, exec)
  exchangeHalo!(hostGrid, P, ws, exec)
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  C     = alloc!(ws, hostGrid.nCells)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    C[c] = zero(eltype(C))
    owned[c] || return
    lm, mm = filteredPair(tf, grid, Wf, P, c)
    C[c]   = coefficientRatio(lm, mm)
  end
  return C
end

stepCoefficientCache(sgs::DynamicSmagorinsky, grid, exec) =
  StepCoefficient(deviceStore(exec, zeros(typeof(sgs.CsMax), grid.nCells)))

function refreshStepState!(cache::StepCoefficient, sgs::DynamicSmagorinsky, model, physics,
                           hostGrid::Grid, U, G, ws, exec)
  nc = hostGrid.nCells
  length(cache.coefficient) == nc ||
    (cache.coefficient = deviceStore(exec, zeros(eltype(cache.coefficient), nc)))
  m   = mark!(ws)
  C   = germanoCoefficient!(sgs, model, physics, hostGrid, U, G, ws, exec)
  out = cache.coefficient
  forEachCell(exec, 1 : nc) do c
    out[c] = C[c]
  end
  release!(ws, m)
  return
end

"""
    KEquation(; Ck = 0.094, Ce = 1.048, sigmak = 1.0, filter = CubeRootVolume())

The one-equation model of the subgrid kinetic energy `k` [Yoshizawa1986](@cite)
[Deardorff1980](@cite): the kinematic eddy viscosity `Ck Delta sqrt(k)`, `k` a
scalar of the state of its own, the last (`layout(physics).iK`), carried by the
flow, diffused by `nu + nu_t / sigmak`, produced by the resolved strain at
`2 nu_t S^d:S^d` and dissipated at `Ce k^(3/2) / Delta`, with OpenFOAM's
constants. It is kept non-negative after every stage; an inflow states it, as
`K`, and a `NoSlipWall` holds it at zero. In a compressible flow its isotropic
stress `2 rho k / 3` acts beside the pressure, and what it takes from the
resolved flow leaves the total energy, which its dissipation heats, so
`rho E + rho k` is conserved. Under PISO the pressure column holds
`p + 2 rho k / 3`, the production is explicit and the dissipation implicit.
"""
struct KEquation{T, FW<:FilterWidth} <: SubgridModel
  Ck     :: T
  Ce     :: T
  sigmak :: T
  filter :: FW
end

function KEquation(; Ck::Real = 0.094, Ce::Real = 1.048, sigmak::Real = 1.0,
                   filter::FilterWidth = CubeRootVolume())
  Ck >= 0 || error("KEquation: the constant Ck may not be negative.")
  Ce >= 0 || error("KEquation: the constant Ce may not be negative.")
  sigmak > 0 || error("KEquation: the subgrid energy's Schmidt number sigmak must be positive.")
  return KEquation(promote(float(Ck), float(Ce), float(sigmak))..., filter)
end

withFloatType(::Type{T}, m::KEquation) where {T} =
  KEquation{T, typeof(m.filter)}(m.Ck, m.Ce, m.sigmak, m.filter)

@inline filterStrategy(m::KEquation) = m.filter

# Its one scalar, the subgrid energy, its source and its Schmidt number.
nModelScalars(::KEquation) = 1
modelSource(m::KEquation) = SubgridEnergySource(m)
modelSchmidtNumbers(::SubgridModel) = ()
modelSchmidtNumbers(m::KEquation) = (m.sigmak,)

# The dynamic eddy viscosity of a cell, 'rho Ck Delta sqrt(k)', pointwise in
# the state: none where the energy is not positive, as in a no-slip wall's
# ghost, which mirrors it.
@inline subgridEnergyViscosity(m::KEquation, rho, k, delta) =
  rho * m.Ck * delta * sqrt(max(k, zero(k)))

function eddyViscosity!(sgs::KEquation, model, physics, hostGrid::Grid{D}, U, V, G, cells, ws,
                        exec, cache = NoCache()) where {D}
  nc   = hostGrid.nCells
  grid = gridView(hostGrid, exec)
  E    = alloc!(ws, nc)
  forEachCell(exec, 1:nc) do c
    E[c] = zero(eltype(E))
    cells[c] || return
    delta = convert(eltype(E), filterWidth(sgs.filter, grid, c))
    E[c]  = subgridEnergyViscosity(sgs, subgridDensity(physics, loadState(U, c, physics)),
                                   subgridEnergy(physics, loadPrimitives(V, c, physics)), delta)
  end
  return E
end

# The energy the subgrid stress takes from the resolved flow per unit volume,
# 'rho P = 2 mu_t S^d:S^d', from the velocity gradient 'g' and the dynamic eddy
# viscosity 'mut', and what the model dissipates into heat, 'rho eps =
# rho Ce k^(3/2) / Delta'.
@inline function subgridProduction(g::SmallMat{3}, mut)
  Sd = deviatoric(symmetricPart(g))
  return 2 * mut * doubleDot(Sd, Sd)
end

@inline subgridDissipation(Ce, rho, k, delta) = rho * Ce * k * sqrt(k) / delta

# What the k-equation adds to a stage of compressible flow: the energy the
# subgrid stress takes from the resolved flow less what it dissipates, in each
# cell where the stage took the velocity gradient. The production is the
# stress's work on the resolved strain, its isotropic part's included,
# 'rho P = 2 mu_t S^d:S^d - (2/3) rho k div u'. The total energy loses what the
# subgrid energy gains, so 'rho E + rho k' changes through the faces alone.
struct SubgridEnergySource{M} <: SourceModel
  model :: M
end

function addSource!(src::SubgridEnergySource, physics::NavierStokes{D}, U, V, S, mask, exec,
                    stage::StressFields) where {D}
  sgs   = src.model
  model = transportModel(physics)
  L     = layout(physics)
  NG    = Val(nTransportGradients(model, physics))
  grid  = gridView(stage.grid, exec)
  cells, G, E, C = stage.cells, stage.gradients, stage.eddy, stage.coefficients
  iK, iE, irho, kv = L.irhoK[1], L.irhoEt, L.irho, L.iK[1]
  forEachCell(exec, axes(U, 1)) do c
    (mask[c] && cells[c]) || return
    g     = cellVelocityGradient(model, physics, G, c, NG, Val(D))
    rho   = U[c, irho]
    k     = max(V[c, kv], zero(rho))
    delta = convert(typeof(rho), filterWidth(sgs.filter, grid, c))
    divu  = g[1,1] + g[2,2] + g[3,3]
    q     = (subgridProduction(g, E[c]) - 2 * rho * k * divu / 3) -
            subgridDissipation(dissipationCoefficient(sgs, C, c), rho, k, delta)
    S[c, iK] += q
    S[c, iE] -= q
  end
  return
end

"""
    DynamicKEquation(; CkMax = 0.5, CeMax = 5.0, sigmak = 1.0, filter = CubeRootVolume(),
                     testFilter = FaceFilter())

`KEquation` with both its coefficients from the flow in each cell, by the
`testFilter` of width `alpha Delta` [KimMenon1995](@cite): `Ck` the least-squares
fit of the stress the test filter resolves, `L^d = -2 Ck rho Delta_t sqrt(K) S_t^d`,
`K` the energy between the two filters, half the trace of `L` over the density,
and `S_t` the test-filtered strain; and `Ce` from the dissipation at the test
filter's scale, `2 (nu + nu_t) (filter(S:S) - S_t:S_t) = Ce K^(3/2) / Delta_t`,
`Delta_t = alpha Delta`. The test-scale energy keeps the denominator away
from zero, so no average is taken. `Ck` is clipped to `[0, CkMax]`, as the
dynamic Smagorinsky coefficient is, so the subgrid energy hands no energy back
to the resolved flow, and `Ce` to `[0, CeMax]`. `dynamicCoefficient(integ)`
returns both before they are clipped, a column each.
"""
struct DynamicKEquation{T, FW<:FilterWidth, TF<:TestFilter} <: SubgridModel
  CkMax      :: T
  CeMax      :: T
  sigmak     :: T
  filter     :: FW
  testFilter :: TF
end

function DynamicKEquation(; CkMax::Real = 0.5, CeMax::Real = 5.0, sigmak::Real = 1.0,
                          filter::FilterWidth = CubeRootVolume(), testFilter::TestFilter = FaceFilter())
  CkMax > 0 || error("DynamicKEquation: the bound CkMax must be positive.")
  CeMax > 0 || error("DynamicKEquation: the bound CeMax must be positive.")
  sigmak > 0 || error("DynamicKEquation: the subgrid energy's Schmidt number sigmak must be positive.")
  return DynamicKEquation(promote(float(CkMax), float(CeMax), float(sigmak))..., filter, testFilter)
end

withFloatType(::Type{T}, m::DynamicKEquation) where {T} =
  DynamicKEquation(convert(T, m.CkMax), convert(T, m.CeMax), convert(T, m.sigmak), m.filter,
                   withFloatType(T, m.testFilter))

@inline filterStrategy(m::DynamicKEquation) = m.filter

# The two models of the subgrid energy share its scalar, its transport, its
# isotropic stress, its source and its floor.
const SubgridEnergyModel = Union{KEquation, DynamicKEquation}

nModelScalars(::DynamicKEquation) = 1
modelSource(m::DynamicKEquation) = SubgridEnergySource(m)
modelSchmidtNumbers(m::DynamicKEquation) = (m.sigmak,)

# The coefficients read the strain rate of each owned cell's face neighbours.
subgridGradientCells(::DynamicKEquation, hostGrid, exec) = gridView(hostGrid, exec).needsGradient

# The coefficients of owned cell c, 'Ck' and 'Ce', before they are bounded,
# from the state U and the stress model's cell gradients G. The resolved stress
# is formed from each sample's velocity less the cell's, and the strain's
# variance from each sample's strain less the cell's, Favre-weighted, so a mean
# velocity or strain costs no digits. 'Ce' reads the cell's own effective
# viscosity, its eddy viscosity from the clipped 'Ck'.
@inline function kineticCoefficients(sgs::DynamicKEquation, model, physics, grid::GridOrView{D}, Wf,
                                     U, G, c, NG) where {D}
  T  = eltype(U)
  uc = loadState(U, c, physics)
  rc = subgridDensity(physics, uc)
  vc = subgridVelocity(physics, uc)
  gc = cellVelocityGradient(model, physics, G, c, NG, Val(D))
  Sc = symmetricPart(gc)

  area   = zero(T)
  offset = SmallVec(ntuple(_ -> zero(T), Val(D)))
  spread = zero(T)
  drho   = zero(T)
  rd     = offset
  rdd    = SmallVec(ntuple(_ -> zero(T), Val(6)))
  dRS    = rdd
  dQ     = zero(T)
  for i = 1 : nCellFaces(grid, c)
    _, g, w, a, r = faceFilterSample(grid, Wf, c, i)
    area += a
    w > 0 || continue
    un = loadState(U, g, physics)
    rn = subgridDensity(physics, un)
    d  = subgridVelocity(physics, un) - vc
    dS = symmetricPart(cellVelocityGradient(model, physics, G, g, NG, Val(D))) - Sc
    drho   += w * (rn - rc)
    rd      = rd + (w * rn) * d
    rdd     = rdd + (w * rn) * selfOuter(d)
    dRS     = dRS + (w * rn) * dS
    dQ     += (w * rn) * doubleDot(dS, dS)
    offset  = offset + w * r
    spread += w * dot(r, r)
  end

  rhat  = rc + drho / area
  m     = rd / area
  L     = rdd / area - selfOuter(m) / rhat
  K     = max((L[1] + L[2] + L[3]) / (2 * rhat), zero(T))
  dSt   = dRS / (area * rhat)
  Q     = max(dQ / (area * rhat) - doubleDot(dSt, dSt), zero(T))
  delta = convert(T, filterWidth(sgs.filter, grid, c))
  dhat  = sqrt(testRatioSquared(sgs.testFilter, area, offset, spread, delta, D)) * delta
  M     = (-2 * rhat * dhat * sqrt(K)) * deviatoric(Sc + dSt)
  Ck    = coefficientRatio(doubleDot(L, M), doubleDot(M, M))

  vp  = primitives(physics, uc)
  k   = max(subgridEnergy(physics, vp), zero(T))
  nu  = subgridMolecularViscosity(model, physics, vp) / rc + clippedCk(sgs, Ck) * delta * sqrt(k)
  Ce  = K > 0 ? 2 * nu * Q * dhat / (K * sqrt(K)) : zero(T)
  return Ck, Ce
end

# 'Ck' as the eddy viscosity takes it, in '[0, CkMax]'.
@inline clippedCk(sgs::DynamicKEquation, Ck) = min(max(Ck, zero(Ck)), sgs.CkMax)

# Both coefficients of every owned cell, before they are clipped, '(cell, 2)',
# and of every halo cell from its owner; zero in a ghost.
function kineticCoefficients!(sgs::DynamicKEquation, model, physics, hostGrid::Grid, U, G, ws, exec)
  nc    = hostGrid.nCells
  NG    = Val(nTransportGradients(model, physics))
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  Wf    = filterFaces!(sgs.testFilter, hostGrid, ws, exec)
  C     = alloc!(ws, nc, 2)
  forEachCell(exec, 1 : nc) do c
    C[c, 1] = zero(eltype(C))
    C[c, 2] = zero(eltype(C))
    owned[c] || return
    Ck, Ce  = kineticCoefficients(sgs, model, physics, grid, Wf, U, G, c, NG)
    C[c, 1] = Ck
    C[c, 2] = Ce
  end
  exchangeHalo!(hostGrid, C, ws, exec)
  return C
end

# What an explicit scheme keeps under it: both coefficients of the latest
# step's start, which the viscous limit computes and the stages read.
stepCoefficientCache(sgs::DynamicKEquation, grid, exec) =
  StepCoefficient(deviceStore(exec, zeros(typeof(sgs.CkMax), grid.nCells, 2)))

function refreshStepState!(cache::StepCoefficient, sgs::DynamicKEquation, model, physics,
                           hostGrid::Grid, U, G, ws, exec)
  nc = hostGrid.nCells
  size(cache.coefficient, 1) == nc ||
    (cache.coefficient = deviceStore(exec, zeros(eltype(cache.coefficient), nc, 2)))
  m = mark!(ws)
  copyto!(cache.coefficient, kineticCoefficients!(sgs, model, physics, hostGrid, U, G, ws, exec))
  release!(ws, m)
  return
end

stageCoefficient(cache::StepCoefficient, sgs::DynamicKEquation, model, physics, hostGrid, U, G, ws,
                 exec) = cache.coefficient
stageCoefficient(cache, sgs::DynamicKEquation, model, physics, hostGrid, U, G, ws, exec) =
  kineticCoefficients!(sgs, model, physics, hostGrid, U, G, ws, exec)

# A stage's coefficients, which its eddy viscosity and its source both read.
stageCoefficients(sgs::DynamicKEquation, model, physics, hostGrid, U, G, ws, exec, cache) =
  stageCoefficient(cache, sgs, model, physics, hostGrid, U, G, ws, exec)

# The dynamic eddy viscosity of the cells of 'cells', 'rho Ck Delta sqrt(k)' with
# 'Ck' clipped, from the coefficients the scheme's cache holds or the stage's.
function eddyViscosity!(sgs::DynamicKEquation, model, physics, hostGrid::Grid, U, V, G, cells,
                        ws, exec, cache = NoCache())
  C    = stageCoefficient(cache, sgs, model, physics, hostGrid, U, G, ws, exec)
  nc   = hostGrid.nCells
  grid = gridView(hostGrid, exec)
  E    = alloc!(ws, nc)
  forEachCell(exec, 1:nc) do c
    E[c] = zero(eltype(E))
    cells[c] || return
    delta = convert(eltype(E), filterWidth(sgs.filter, grid, c))
    k     = max(subgridEnergy(physics, loadPrimitives(V, c, physics)), zero(eltype(E)))
    E[c]  = subgridDensity(physics, loadState(U, c, physics)) * clippedCk(sgs, C[c, 1]) * delta * sqrt(k)
  end
  return E
end

# A cell's dissipation coefficient: the model's constant, or its own, clipped.
@inline dissipationCoefficient(m::KEquation, C, c) = m.Ce
@inline dissipationCoefficient(m::DynamicKEquation, C, c) = min(max(C[c, 2], zero(m.CeMax)), m.CeMax)

# The subgrid energy may not be negative: each owned cell's is held at zero or
# more after every stage, which keeps its square root real.
function modelConstraint!(::SubgridEnergyModel, physics, U, mask, exec)
  col = subgridEnergyColumn(physics)
  forEachCell(exec, axes(U, 1)) do c
    mask[c] || return
    U[c, col] = max(U[c, col], zero(eltype(U)))
  end
  return SolverFailure()
end

# The coefficient a stage reads: the step's start's where the scheme keeps it,
# and otherwise computed from the stage's state.
stageCoefficient(cache::StepCoefficient, sgs, model, physics, hostGrid, U, G, ws, exec) =
  cache.coefficient
stageCoefficient(cache, sgs, model, physics, hostGrid, U, G, ws, exec) =
  germanoCoefficient!(sgs, model, physics, hostGrid, U, G, ws, exec)

# The dynamic eddy viscosity of every owned cell, 'rho C Delta^2 |S|' with the
# coefficient clipped to [0, CsMax^2], and of every halo cell from its owner;
# zero in a ghost. 'cells' is not read: a face reads the halo cell's value.
function eddyViscosity!(sgs::DynamicSmagorinsky, model, physics, hostGrid::Grid{D}, U, V, G, cells,
                        ws, exec, cache = NoCache()) where {D}
  C     = stageCoefficient(cache, sgs, model, physics, hostGrid, U, G, ws, exec)
  nc    = hostGrid.nCells
  NG    = Val(nTransportGradients(model, physics))
  grid  = gridView(hostGrid, exec)
  owned = ownedMask(hostGrid, exec)
  E     = alloc!(ws, nc)
  cmax  = sgs.CsMax * sgs.CsMax
  forEachCell(exec, 1 : nc) do c
    E[c] = zero(eltype(E))
    owned[c] || return
    g     = cellVelocityGradient(model, physics, G, c, NG, Val(D))
    delta = convert(eltype(E), filterWidth(sgs.filter, grid, c))
    rho   = subgridDensity(physics, loadState(U, c, physics))
    E[c]  = rho * min(max(C[c], zero(eltype(E))), cmax) * delta * delta * sqrt(strainRateSquared(g))
  end
  exchangeHalo!(hostGrid, E, ws, exec)
  return E
end

# --- The Lagrangian average. ---------------------------------------------------
# Under 'LagrangianAverage' the coefficient's numerator and denominator are two
# scalars of the state of the model's own, after the passive scalars: 'I_LM' and
# 'I_MM', times the density in a compressible state. They are carried by the
# flow and relaxed toward the step's contractions, and neither diffused nor held
# at a wall.
const LagrangianSmagorinsky = DynamicSmagorinsky{<:Any,<:FilterWidth,<:TestFilter,<:LagrangianAverage}

nModelScalars(::LagrangianSmagorinsky) = 2
modelSource(m::LagrangianSmagorinsky) = LagrangianSource(m)
modelSchmidtNumbers(::LagrangianSmagorinsky) = (Inf, Inf)
diffusesModelScalars(::LagrangianSmagorinsky) = false
wallHoldsModelScalars(::LagrangianSmagorinsky) = false

# The contractions the averages relax toward, kinematic: each owned cell's over
# its density squared, so the averages and their time scale are those of the
# velocity whatever the density.
function lagrangianContractions!(sgs::LagrangianSmagorinsky, model, physics, hostGrid::Grid, U, G,
                                 ws, exec)
  Wf    = filterFaces!(sgs.testFilter, hostGrid, ws, exec)
  P     = contractionField!(sgs, model, physics, hostGrid, Wf, U, G, ws, exec)
  owned = ownedMask(hostGrid, exec)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    owned[c] || return
    rho     = subgridDensity(physics, loadState(U, c, physics))
    P[c, 1] = P[c, 1] / (rho * rho)
    P[c, 2] = P[c, 2] / (rho * rho)
  end
  return P
end

# What an explicit scheme keeps under it: the contractions of the latest step's
# start, which the viscous limit computes and each stage's source reads.
stepCoefficientCache(sgs::LagrangianSmagorinsky, grid, exec) =
  StepCoefficient(deviceStore(exec, zeros(typeof(sgs.CsMax), grid.nCells, 2)))

function refreshStepState!(cache::StepCoefficient, sgs::LagrangianSmagorinsky, model, physics,
                           hostGrid::Grid, U, G, ws, exec)
  nc = hostGrid.nCells
  size(cache.coefficient, 1) == nc ||
    (cache.coefficient = deviceStore(exec, zeros(eltype(cache.coefficient), nc, 2)))
  m = mark!(ws)
  copyto!(cache.coefficient, lagrangianContractions!(sgs, model, physics, hostGrid, U, G, ws, exec))
  release!(ws, m)
  return
end

stageCoefficient(cache::StepCoefficient, sgs::LagrangianSmagorinsky, model, physics, hostGrid, U, G,
                 ws, exec) = cache.coefficient
stageCoefficient(cache, sgs::LagrangianSmagorinsky, model, physics, hostGrid, U, G, ws, exec) =
  lagrangianContractions!(sgs, model, physics, hostGrid, U, G, ws, exec)

# A stage's contractions, which its source reads.
stageCoefficients(sgs::LagrangianSmagorinsky, model, physics, hostGrid, U, G, ws, exec, cache) =
  stageCoefficient(cache, sgs, model, physics, hostGrid, U, G, ws, exec)

# The averages' floors are a fraction of the contractions' own scale.
const LAGRANGIAN_FLOOR = 1.0e-8

# The coefficient of averages 'a' and 'b', I_LM and I_MM, in a cell whose strain
# sets its contractions' scale, 'q = (Delta^2 |S|^2)^2': 'I_LM' no less than
# zero over 'I_MM' no less than 'LAGRANGIAN_FLOOR q'. A cell whose averages are
# far below its contractions, as where a strain has just reached averages of
# zero, so takes almost no coefficient, where the plain ratio would be one of
# two round-offs, up to the cap.
@inline function lagrangianCoefficient(a, b, q)
  d = max(b, convert(typeof(b), LAGRANGIAN_FLOOR) * q)
  return d > 0 ? max(a, zero(a)) / d : zero(a)
end

@inline contractionScale(g::SmallMat{3}, delta) = (s = delta * delta * strainRateSquared(g); s * s)

# The averages' relaxation rate, '1/T = (I_LM I_MM)^(1/8) / (theta Delta)', its
# power written with square roots. The product is taken no smaller than a
# fraction 'LAGRANGIAN_FLOOR' of the square of the cell's 'M:M', so a cell that
# holds no average yet, or whose 'I_LM' is held at zero, relaxes: at zero the
# rate would vanish and the averages never leave it.

@inline function lagrangianRate(avg::LagrangianAverage, ILM, IMM, PMM, delta)
  T    = typeof(ILM)
  prod = max(max(ILM, zero(T)) * max(IMM, zero(T)), convert(T, LAGRANGIAN_FLOOR) * PMM * PMM)
  return sqrt(sqrt(sqrt(prod))) / (convert(T, avg.theta) * delta)
end

# The dynamic eddy viscosity of the cells of 'cells', 'rho C Delta^2 |S|' with
# 'C = I_LM / I_MM' clipped to [0, CsMax^2], the averages per unit mass the
# primitives': pointwise in the state, so a halo cell computes its own.
function eddyViscosity!(sgs::LagrangianSmagorinsky, model, physics, hostGrid::Grid{D}, U, V, G,
                        cells, ws, exec, cache = NoCache()) where {D}
  nc     = hostGrid.nCells
  NG     = Val(nTransportGradients(model, physics))
  grid   = gridView(hostGrid, exec)
  v1, v2 = layout(physics).iK[1], layout(physics).iK[2]
  E      = alloc!(ws, nc)
  cmax   = sgs.CsMax * sgs.CsMax
  forEachCell(exec, 1 : nc) do c
    E[c] = zero(eltype(E))
    cells[c] || return
    g     = cellVelocityGradient(model, physics, G, c, NG, Val(D))
    delta = convert(eltype(E), filterWidth(sgs.filter, grid, c))
    rho   = subgridDensity(physics, loadState(U, c, physics))
    C     = min(lagrangianCoefficient(V[c, v1], V[c, v2], contractionScale(g, delta)), cmax)
    E[c]  = rho * C * delta * delta * sqrt(strainRateSquared(g))
  end
  return E
end

# What the averages gain in a stage of compressible flow, in each owned cell,
# 'rho (P - I) / T' toward the step's contractions 'P'.
struct LagrangianSource{M} <: SourceModel
  model :: M
end

function addSource!(src::LagrangianSource, physics::NavierStokes{D}, U, V, S, mask, exec,
                    stage::StressFields) where {D}
  sgs    = src.model
  L      = layout(physics)
  grid   = gridView(stage.grid, exec)
  P      = stage.coefficients
  i1, i2 = L.irhoK[1], L.irhoK[2]
  v1, v2 = L.iK[1], L.iK[2]
  irho   = L.irho
  forEachCell(exec, axes(U, 1)) do c
    mask[c] || return
    rho   = U[c, irho]
    ILM   = max(V[c, v1], zero(rho))
    IMM   = max(V[c, v2], zero(rho))
    delta = convert(typeof(rho), filterWidth(sgs.filter, grid, c))
    r     = rho * lagrangianRate(sgs.average, ILM, IMM, P[c, 2], delta)
    S[c, i1] += r * (P[c, 1] - ILM)
    S[c, i2] += r * (P[c, 2] - IMM)
  end
  return
end

# Both averages are held at zero or more after every stage.
function modelConstraint!(::LagrangianSmagorinsky, physics, U, mask, exec)
  i1, i2 = modelScalarColumn(physics, 1), modelScalarColumn(physics, 2)
  forEachCell(exec, axes(U, 1)) do c
    mask[c] || return
    U[c, i1] = max(U[c, i1], zero(eltype(U)))
    U[c, i2] = max(U[c, i2], zero(eltype(U)))
  end
  return SolverFailure()
end

# The coefficient the averages give every owned cell, a vector of the arena.
function lagrangianCoefficients!(sgs::LagrangianSmagorinsky, model, physics, hostGrid::Grid{D}, V, G,
                                 ws, exec) where {D}
  owned  = ownedMask(hostGrid, exec)
  NG     = Val(nTransportGradients(model, physics))
  grid   = gridView(hostGrid, exec)
  v1, v2 = layout(physics).iK[1], layout(physics).iK[2]
  C      = alloc!(ws, hostGrid.nCells)
  forEachCell(exec, 1 : hostGrid.nCells) do c
    C[c] = zero(eltype(C))
    owned[c] || return
    g     = cellVelocityGradient(model, physics, G, c, NG, Val(D))
    delta = convert(eltype(C), filterWidth(sgs.filter, grid, c))
    C[c]  = lagrangianCoefficient(V[c, v1], V[c, v2], contractionScale(g, delta))
  end
  return C
end

# The dynamic coefficient of every owned cell from the state as it stands,
# before it is clipped, a host vector, zero elsewhere.
function dynamicCoefficientField(problem, hostGrid::Grid, U, V, ws, exec)
  model = stressModel(problem)
  sgs   = subgridModel(model)
  sgs isa Union{DynamicSmagorinsky,DynamicKEquation} ||
    error("dynamicCoefficient: the run's subgrid model is ", stableName(sgs),
          ", which has no dynamic coefficient; use DynamicSmagorinsky() or DynamicKEquation().")
  m = mark!(ws)
  G = stressGradients!(problem, hostGrid, U, V, subgridGradientCells(sgs, hostGrid, exec), ws, exec)
  C = Array(dynamicCoefficients!(sgs, model, problem.physics, hostGrid, U, V, G, ws, exec))
  release!(ws, m)
  return onlyOwned!(C, hostGrid)
end

dynamicCoefficients!(sgs::DynamicSmagorinsky, model, physics, hostGrid, U, V, G, ws, exec) =
  germanoCoefficient!(sgs, model, physics, hostGrid, U, G, ws, exec)
dynamicCoefficients!(sgs::LagrangianSmagorinsky, model, physics, hostGrid, U, V, G, ws, exec) =
  lagrangianCoefficients!(sgs, model, physics, hostGrid, V, G, ws, exec)
dynamicCoefficients!(sgs::DynamicKEquation, model, physics, hostGrid, U, V, G, ws, exec) =
  kineticCoefficients!(sgs, model, physics, hostGrid, U, G, ws, exec)
