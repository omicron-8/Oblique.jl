# The incompressible physics: the physics and its space, and its boundary
# conditions, each stating one relation per variable from which the ghost fill,
# the assembled ghost row and the matrix-free one are derived.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const INC_SPACE = Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))

incompressible(D; passiveScalars = 1) =
  Oblique.IncompressibleNavierStokes(dim = D, density = 1.2, viscosity = 1.8e-5,
                                 passiveScalars = passiveScalars)

# A smooth state in every row, ghosts included, which the fill then overwrites.
function incompressibleState(grid, physics)
  nv = Oblique.nVars(physics)
  U  = zeros(grid.nCells, nv)
  for c = 1:grid.nCells, k = 1:nv
    x = Oblique.cellCentroid(grid, c)
    U[c, k] = sin(1.3 * k + 2.1 * x[1] + 0.7 * sum(x)) + 0.1 * k
  end
  return U
end

# Every ghost of every group, by each of the three forms, against the state the
# fill wrote. All three apply 'b + sum_j a_j U[src_j]' in the same order, so
# they agree exactly.
function threeFormsAgree(grid, physics, U)
  nv, nc = Oblique.nVars(physics), grid.nCells
  ok = true
  for (name, g) in grid.boundaryGroup
    bc = g.boundaryCondition
    for k = 1:nv
      rows, cols, vals, rhs = Int[], Int[], Float64[], zeros(nc)
      Oblique.assembleBoundaryEquation!(bc, g, physics, grid, rows, cols, vals, rhs, k)
      assembled = copy(rhs)
      for (r, c, v) in zip(rows, cols, vals)
        r == c || (assembled[r] += -v * U[c, k])
      end
      list = Oblique.GhostRowList()
      Oblique.collectGhostRows!(bc, g, physics, grid, list, k)
      for i = 1:length(list)
        acc = list.b[i]
        for j = list.first[i] : list.first[i+1] - 1
          acc += list.a[j] * U[list.src[j], k]
        end
        ok &= acc == U[list.cell[i], k]
      end
      for ib = 1:g.nf
        ok &= assembled[g.gcell[ib]] == U[g.gcell[ib], k]
      end
    end
  end
  return ok
end

function filled(grid, physics)
  U  = incompressibleState(grid, physics)
  V  = similar(U)
  ws = Oblique.Workspace(10 * grid.nCells, T = Float64)
  Oblique.updateState!(grid, U, V, 0.0, physics, ws, Oblique.SerialExec())
  return U, V
end

# ---------------------------------------------------------------------------
# The physics holds a density and a viscosity in the run's float type, and its
# state is the velocity, the pressure and the passive scalars, which V repeats.
@asfunction @testset "The incompressible physics and its space" begin
  physics = incompressible(2)
  L = Oblique.layout(physics)
  @test L.iu == 1:2 && L.iP == 3 && L.iZ == 4:4
  @test Oblique.nVars(physics) == 4 && Oblique.nPrims(physics) == 4
  @test physics isa Oblique.IncompressibleNavierStokes{2,1,Float64}
  u = Oblique.SmallVec((0.3, -0.2, 1.0e5, 0.5))
  @test Oblique.primitives(physics, u) === u

  problem = Oblique.Problem(physics, INC_SPACE)
  @test isbits(problem)
  @test problem.space.convection === Oblique.Upwind(form = Oblique.Advective())
  @test Oblique.Upwind(form = Oblique.Conservative()) isa Oblique.Upwind{Oblique.Conservative}
  @test problem.space.faceGradient === Oblique.Uncorrected()
  p32 = Oblique.withFloatType(Float32, problem)
  @test p32.physics isa Oblique.IncompressibleNavierStokes{2,1,Float32}
  @test p32.physics.density === 1.2f0 && p32.physics.viscosity === 1.8f-5

  @test problem.space.scalarConvection === problem.space.convection
  @test p32.physics.diffusivity === Oblique.SmallVec(0.0f0)

  # The scalars' convection is named where there are scalars, and only there;
  # the velocity's correction always, with its gradient, which decides results.
  @test problem.space.velocityCorrection ===
        Oblique.CellGradient(Oblique.WeightedLeastSquares(Oblique.WideNeighbours()))
  correction = "velocityCorrection CellGradient{WeightedLeastSquares{WideNeighbours}}; "
  sig = Oblique.equationSignature(problem, nothing, Float64, 2)
  @test startswith(sig, "IncompressibleNavierStokes; dim 2; scalars 1; float Float64; ")
  @test occursin("; convection Upwind{Advective}; " * correction *
                 "scalarConvection Upwind{Advective}; gradient LeastSquares{WideNeighbours}; ",
                 sig)
  sig0 = Oblique.equationSignature(Oblique.Problem(incompressible(2; passiveScalars = 0), INC_SPACE),
                               nothing, Float64, 2)
  @test occursin("; convection Upwind{Advective}; " * correction *
                 "gradient LeastSquares{WideNeighbours}; ", sig0)

  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 0.0,
                                                             viscosity = 1.0)
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0,
                                                             viscosity = -1.0)
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 4, density = 1.0,
                                                             viscosity = 1.0)
  @test_throws ErrorException incompressible(2; passiveScalars = -1)
  @test_throws UndefKeywordError Oblique.PressureVelocityFV()
end

# ---------------------------------------------------------------------------
# Each condition fixes some variables and leaves the others free, one relation
# per variable, and the fill, the assembled row and the matrix-free row are three
# forms of it on every mesh. The values are the ones the conditions mean: an
# inflow's velocity and scalars mirrored about its own, an outflow's pressure,
# the wall's velocity, and a slip wall's normal velocity reversed.
@asfunction @testset "Incompressible conditions: one relation per variable, three forms" begin
  for (label, grid) in (("box", Oblique.CartesianGrid([6, 5], [0.0, 0.0], [1.0, 0.8])),
                        ("octree", Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)),
                        ("refined octree",
                         Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 2, maxLevel = 4,
                                        refine = (x, l) -> x[1] < 0.3 && x[2] < 0.4)),
                        ("unstructured", smallUnstruct()))
    physics = incompressible(2)
    Oblique.setBC!(grid, :left,   Oblique.VelocityInlet(velocity = [1.2, -0.3], Z = [0.25]))
    Oblique.setBC!(grid, :right,  Oblique.PressureOutlet(pressure = 1.5))
    Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(velocity = [0.7, 0.0]))
    Oblique.setBC!(grid, :top, label == "unstructured" ? Oblique.NoSlipWall() : Oblique.SlipWall())
    U, V = filled(grid, physics)
    @testset "$label" begin
      @test threeFormsAgree(grid, physics, U)
      # V repeats U wherever a row is filled: the real cells and the conditions'
      # ghosts, not a box's corner ghosts, which no condition fills.
      rows = union(Oblique.notGhostCells(grid), (g.gcell for g in values(grid.boundaryGroup))...)
      @test V[rows, :] == U[rows, :]

      g = grid.boundaryGroup[:left]
      @test all(U[g.gcell, 1] .== 2 * 1.2 .- U[g.bcell, 1])
      @test all(U[g.gcell, 2] .== 2 * -0.3 .- U[g.bcell, 2])
      @test all(U[g.gcell, 3] .== U[g.bcell, 3])
      @test all(U[g.gcell, 4] .== 2 * 0.25 .- U[g.bcell, 4])

      g = grid.boundaryGroup[:right]
      @test all(U[g.gcell, 1:2] .== U[g.bcell, 1:2])
      @test all(U[g.gcell, 3] .== 2 * 1.5 .- U[g.bcell, 3])
      @test all(U[g.gcell, 4] .== U[g.bcell, 4])

      g = grid.boundaryGroup[:bottom]
      @test all(U[g.gcell, 1] .== 2 * 0.7 .- U[g.bcell, 1])
      @test all(U[g.gcell, 2] .== -U[g.bcell, 2])
      @test all(U[g.gcell, 3:4] .== U[g.bcell, 3:4])

      g = grid.boundaryGroup[:top]
      @test all(U[g.gcell, 1] .== (label == "unstructured" ? -1 : 1) .* U[g.bcell, 1])
      @test all(U[g.gcell, 2] .== -U[g.bcell, 2])
      @test all(U[g.gcell, 3:4] .== U[g.bcell, 3:4])
    end
  end

  # In 3D, the slip wall on the front and back sides reverses the third component.
  grid    = Oblique.CartesianGrid([4, 3, 5], [0.0, 0.0, 0.0], [1.0, 0.75, 1.25])
  physics = incompressible(3; passiveScalars = 0)
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall(velocity = [0.0, 0.0, 0.4]))
  end
  Oblique.setBC!(grid, :front, Oblique.SlipWall())
  Oblique.setBC!(grid, :back,  Oblique.SlipWall())
  U, _ = filled(grid, physics)
  @test threeFormsAgree(grid, physics, U)
  g = grid.boundaryGroup[:front]
  @test all(U[g.gcell, 1:2] .== U[g.bcell, 1:2])
  @test all(U[g.gcell, 3] .== -U[g.bcell, 3])
  g = grid.boundaryGroup[:left]
  @test all(U[g.gcell, 3] .== 2 * 0.4 .- U[g.bcell, 3])

  # A periodic pair copies its image's every variable.
  grid = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.0, 1.0]; periodic = (true, false))
  Oblique.setBC!(grid, :top,    Oblique.SlipWall())
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
  physics = incompressible(2)
  U, _ = filled(grid, physics)
  @test threeFormsAgree(grid, physics, U)
  g = grid.boundaryGroup[:left]
  @test all(U[c, :] == U[Oblique.periodicImage(grid, c), :] for c in g.gcell)

  # In the state's float type, the relations' Float64 numbers converted to it.
  grid = Oblique.CartesianGrid([5, 4], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.VelocityInlet(velocity = [1.2, 0.0], Z = [0.25]))
  end
  physics = Oblique.withFloatType(Float32, incompressible(2))
  U = Float32.(incompressibleState(grid, physics))
  V = similar(U)
  Oblique.updateState!(grid, U, V, 0.0, physics, Oblique.Workspace(400, T = Float32),
                   Oblique.SerialExec())
  g = grid.boundaryGroup[:left]
  @test eltype(U) == Float32
  @test all(U[g.gcell, 1] .== 2.4f0 .- U[g.bcell, 1])
end

# ---------------------------------------------------------------------------
# A condition that cannot serve a physics is refused by name when a run is
# built, and a condition's sizes when it is first applied: a compressible
# condition on the incompressible physics and the reverse, a slip wall where a
# face may be oblique, and a vector of the wrong length.
@asfunction @testset "Incompressible conditions refused by name" begin
  refusal(grid, physics) =
    try Oblique.checkBoundaries(grid, physics); "" catch e; sprint(showerror, e) end

  physics = incompressible(2)
  euler   = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  grid    = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  @test refusal(grid, physics) == ""
  @test refusal(grid, euler) == ""

  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [1.0, 0.0]))
  msg = refusal(grid, physics)
  @test occursin("'Inlet' on :left", msg) && occursin("VelocityInlet", msg)

  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [0.0]))
  @test refusal(grid, physics) == ""
  @test occursin("'VelocityInlet' on :left", refusal(grid, euler))

  Oblique.setBC!(grid, :left, Oblique.FixedValue(1.0))
  @test occursin("'FixedValue' on :left", refusal(grid, physics))

  # A slip wall serves an oblique face too, on an unstructured grid and on a body.
  grid = smallUnstruct()
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall())
  end
  @test refusal(grid, physics) == ""
  Oblique.setBC!(grid, :top, Oblique.SlipWall())
  @test refusal(grid, physics) == ""
  @test refusal(grid, euler) == ""

  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
  Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5], 0.21); names = :body,
                     redistribute = false)
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  Oblique.setBC!(grid, :body, Oblique.NoSlipWall())
  @test refusal(grid, physics) == ""
  Oblique.setBC!(grid, :body, Oblique.SlipWall())
  @test refusal(grid, physics) == ""
  @test Oblique.bodySurfaceNames(grid) == [:body]

  # The sizes are the physics', checked when a condition is first applied.
  grid = Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall())
  end
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  @test_throws ErrorException filled(grid, physics)
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0, 0.0], Z = [0.0]))
  @test_throws ErrorException filled(grid, physics)
  Oblique.setBC!(grid, :left, Oblique.NoSlipWall(temperature = 300.0))
  @test_throws ErrorException filled(grid, physics)
end

# ---------------------------------------------------------------------------
# The fill is a loop form like every other ghost loop: what it captures is
# admissible on a device, it allocates nothing, and in 'Float32' it widens no
# float, the relations' Float64 numbers being converted to the state's type.
@asfunction @testset "The incompressible fill is admissible on a device" begin
  for T in (Float64, Float32)
    exec    = Oblique.CheckedExec()
    physics = Oblique.withFloatType(T, incompressible(2))
    for grid in (Oblique.CartesianGrid([6, 5], [0.0, 0.0], [1.0, 0.8]),
                 Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3), smallUnstruct())
      Oblique.setBC!(grid, :left,   Oblique.VelocityInlet(velocity = [1.2, -0.3], Z = [0.25]))
      Oblique.setBC!(grid, :right,  Oblique.PressureOutlet(pressure = 1.5))
      Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(velocity = [0.7, 0.0]))
      Oblique.setBC!(grid, :top, grid isa Oblique.UnstructGrid ? Oblique.NoSlipWall() : Oblique.SlipWall())
      U = T.(incompressibleState(grid, physics))
      V = similar(U)
      Oblique.updateState!(grid, U, V, 0.0, physics, Oblique.Workspace(10 * grid.nCells, T = T),
                       exec)
    end
    rep = exec.report
    @test Oblique.nKernels(rep) >= 6
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# ---------------------------------------------------------------------------
# The operators.

# The meshes the operator tests run on, each with its conditions attached: an
# inflow, an outflow, a moving and a slip wall, and on the unstructured grid a
# second no-slip wall in place of the slip one.
function operatorGrids()
  grids = (("box", Oblique.CartesianGrid([6, 5], [0.0, 0.0], [1.0, 0.8])),
           ("refined octree",
            Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 2, maxLevel = 4,
                           refine = (x, l) -> x[1] < 0.3 && x[2] < 0.4)),
           ("unstructured", smallUnstruct()))
  for (label, grid) in grids
    Oblique.setBC!(grid, :left,   Oblique.VelocityInlet(velocity = [1.2, -0.3]))
    Oblique.setBC!(grid, :right,  Oblique.PressureOutlet(pressure = 1.5))
    Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall(velocity = [0.7, 0.0]))
    Oblique.setBC!(grid, :top, label == "unstructured" ? Oblique.NoSlipWall() : Oblique.SlipWall())
  end
  return grids
end

# A solid-body rotation and a uniform stream, through each face that an owned
# cell reads, L to R. The midpoint rule is exact for a linear field, so the flux
# is divergence-free to round-off on any mesh.
function rotationFlux(grid)
  flux = zeros(Oblique.nComputedFaces(grid))
  for f in eachindex(flux)
    x = Oblique.faceCentroid(grid, f)
    n = Oblique.faceNormal(grid, f)
    u = (0.2 - (x[2] - 0.3), -0.1 + (x[1] - 0.4))
    flux[f] = (u[1] * n[1] + u[2] * n[2]) * Oblique.faceArea(grid, f)
  end
  return flux
end

# A flux that is not divergence-free: a stream spreading in both directions,
# with zero through every boundary face, so that only the interior faces carry it.
function spreadingFlux(grid)
  flux = zeros(Oblique.nComputedFaces(grid))
  for f in eachindex(flux)
    (Oblique.isGhost(grid, Oblique.LCell(grid, f)) || Oblique.isGhost(grid, Oblique.RCell(grid, f))) && continue
    x = Oblique.faceCentroid(grid, f)
    n = Oblique.faceNormal(grid, f)
    flux[f] = (0.5 * x[1] * n[1] + 0.3 * x[2] * n[2]) * Oblique.faceArea(grid, f)
  end
  return flux
end

# The net flux out of each owned cell.
netOutflow(grid, flux) = [Oblique.isOwned(grid, c) ? Oblique.netOutflow(grid, c, flux) : 0.0
                          for c = 1:grid.nCells]

# A positive coefficient varying from face to face, and a field in every row.
faceCoefficient(grid) = [1.0 + 0.5 * sin(3.0 * Oblique.faceCentroid(grid, f)[1] +
                                         2.0 * Oblique.faceCentroid(grid, f)[2])
                         for f = 1:Oblique.nComputedFaces(grid)]
cellField(grid) = [sin(1.7 * Oblique.cellCentroid(grid, c)[1] + 0.9 * Oblique.cellCentroid(grid, c)[2]) +
                   2.0 for c = 1:grid.nCells]

relErr(y, ref, rows) = maximum(abs, y[rows] .- ref[rows]) / maximum(abs, ref[rows])

# The convection-diffusion operator's apply is its assembled matrix applied,
# and its diagonal and constant terms are the matrix's and the relations'. Each
# interior row has non-positive off-diagonals and a diagonal exceeding their
# sum by the time term: whatever the flux in advective form, and by 'rho/V'
# times the cell's net outflow more in conservative form.
@asfunction @testset "The convection-diffusion operator: its matrix, an M-matrix" begin
  sigma = 1.2 / 0.01
  for (label, grid) in operatorGrids()
    physics = incompressible(2; passiveScalars = 0)
    ws      = Oblique.Workspace(20 * grid.nCells, T = Float64)
    x       = cellField(grid)
    y       = zeros(grid.nCells)
    @testset "$label" begin
      for form in (Oblique.Advective(), Oblique.Conservative()),
          fg in (Oblique.Uncorrected(), Oblique.Corrected()),
          flux in (rotationFlux(grid), spreadingFlux(grid)), k = 1:2
        op   = Oblique.ConvectionDiffusionOperator(physics, Oblique.SerialExec(), grid, k;
                                               rho = 1.2, gamma = 0.05, sigma = sigma,
                                               flux = flux, form = form, faceGradient = fg)
        A    = Oblique.assembleOperator(op)
        rows = Oblique.rowsOf(op)
        Oblique.applyOperator!(y, x, op, ws)
        @test relErr(y, A * x, rows) <= 1e-13
        @test relErr(Oblique.operatorDiagonal(op), diag(A), rows) <= 1e-13

        rhsBC = zeros(grid.nCells)
        for g in values(grid.boundaryGroup)
          Oblique.assembleBoundaryEquation!(g.boundaryCondition, g, physics, grid, Int[], Int[],
                                        Float64[], rhsBC, k)
        end
        ghosts = setdiff(rows, Oblique.ownedCells(grid))
        @test op.rhs[ghosts] == rhsBC[ghosts]

        D = netOutflow(grid, flux)
        mMatrix, dominance = true, 0.0
        for c in Oblique.ownedCells(grid)
          off    = [A[c, j] for j in findall(!iszero, A[c, :]) if j != c]
          excess = sigma + (form isa Oblique.Conservative ? 1.2 * D[c] / Oblique.cellVolume(grid, c) : 0.0)
          mMatrix &= all(off .<= 0) && A[c, c] > 0
          dominance = max(dominance, abs(A[c, c] - sum(abs, off) - excess) / A[c, c])
        end
        @test mMatrix
        @test dominance <= 1e-12
        @test allocOf(() -> Oblique.applyOperator!(y, x, op, ws)) == 0
      end

      # A new step's weights, in place, as a new operator would have them.
      flux = spreadingFlux(grid)
      for form in (Oblique.Advective(), Oblique.Conservative())
        op = Oblique.ConvectionDiffusionOperator(physics, Oblique.SerialExec(), grid, 1; rho = 1.2,
                                             gamma = 0.05, sigma = sigma, flux = flux,
                                             form = form)
        Oblique.reweight!(op, 2 * sigma, 0.5 .* flux)
        fresh = Oblique.ConvectionDiffusionOperator(physics, Oblique.SerialExec(), grid, 1; rho = 1.2,
                                                gamma = 0.05, sigma = 2 * sigma,
                                                flux = 0.5 .* flux, form = form)
        @test op.diag == fresh.diag
      end
    end
  end
end

# An operator reads the flux it holds whenever it is applied. A view would be
# converted on assignment: a copy on the host, and on a device the same memory,
# where a flux the caller then corrected reached an operator whose diagonal was
# built from the flux before. So it holds the array it is given, and refuses
# one of another type.
@asfunction @testset "An operator holds the flux it is reweighted with, never a converted copy" begin
  for (label, grid) in operatorGrids()
    physics = incompressible(2; passiveScalars = 0)
    flux    = spreadingFlux(grid)
    op      = Oblique.ConvectionDiffusionOperator(physics, Oblique.SerialExec(), grid, 1; rho = 1.2,
                                              gamma = 0.05, sigma = 120.0, flux = flux)
    held    = copy(flux)
    @testset "$label" begin
      Oblique.reweight!(op, 120.0, held)
      @test op.flux === held
      @test_throws ErrorException Oblique.reweight!(op, 120.0, view(held, :))
      @test op.flux === held
    end
  end
end

# Summed over the cells, the conservative form's convection telescopes to what
# crosses the boundary, here nothing, whatever the flux's divergence. The
# advective form's leaves 'rho' times each cell's value and net outflow.
@asfunction @testset "The conservative form conserves a total, the advective does not" begin
  for (label, grid) in operatorGrids()
    physics = incompressible(2; passiveScalars = 0)
    ws   = Oblique.Workspace(20 * grid.nCells, T = Float64)
    flux = spreadingFlux(grid)
    D    = netOutflow(grid, flux)
    x    = cellField(grid)
    own  = Oblique.ownedCells(grid)
    function convected(form)
      op = Oblique.ConvectionDiffusionOperator(physics, Oblique.SerialExec(), grid, 1; rho = 1.2,
                                           gamma = 0.0, sigma = 120.0, flux = flux,
                                           form = form)
      y = zeros(grid.nCells)
      Oblique.applyOperator!(y, x, op, ws)
      return sum(Oblique.cellVolume(grid, c) * (y[c] - 120.0 * x[c]) for c in own)
    end
    leftOver = 1.2 * sum(x[c] * D[c] for c in own)
    scale    = 1.2 * sum(abs(x[c] * D[c]) for c in own)
    @testset "$label" begin
      @test abs(convected(Oblique.Conservative())) <= 1e-13 * scale
      @test abs(convected(Oblique.Advective()) + leftOver) <= 1e-13 * scale
      @test abs(leftOver) >= 1e-3 * scale
    end
  end
end

# The pressure operator's apply is its assembled matrix applied, symmetric
# between interior cells. With a constant coefficient a row is the diffusion
# operator's at 'sigma = 0' over the cell's volume. With no condition fixing
# the level, one cell is pinned; an outlet fixes it, and nothing is.
@asfunction @testset "The pressure operator: its matrix and its reference cell" begin
  for (label, grid) in operatorGrids()
    physics = incompressible(2; passiveScalars = 0)
    ws = Oblique.Workspace(20 * grid.nCells, T = Float64)
    x  = cellField(grid)
    y  = zeros(grid.nCells)
    @testset "$label" begin
      op   = Oblique.PressureOperator(physics, Oblique.SerialExec(), grid, 3;
                                  coef = faceCoefficient(grid))
      A    = Oblique.assembleOperator(op)
      rows = Oblique.rowsOf(op)
      @test op.reference == 0
      Oblique.applyOperator!(y, x, op, ws)
      @test relErr(y, A * x, rows) <= 1e-13
      @test relErr(Oblique.operatorDiagonal(op), diag(A), rows) <= 1e-13
      own = Oblique.ownedCells(grid)
      @test A[own, own] == transpose(A[own, own])
      @test allocOf(() -> Oblique.applyOperator!(y, x, op, ws)) == 0

      # The corrected face gradient's two-point weights, the same properties.
      op = Oblique.PressureOperator(physics, Oblique.SerialExec(), grid, 3;
                                coef = faceCoefficient(grid), faceGradient = Oblique.Corrected())
      A  = Oblique.assembleOperator(op)
      Oblique.applyOperator!(y, x, op, ws)
      @test relErr(y, A * x, rows) <= 1e-13
      @test A[own, own] == transpose(A[own, own])

      # Walls everywhere: the level is free, and the lowest identity is pinned.
      Oblique.setBC!(grid, :right, Oblique.NoSlipWall())
      op  = Oblique.PressureOperator(physics, Oblique.SerialExec(), grid, 3;
                                 coef = faceCoefficient(grid), pressureReference = 2.5)
      ref = op.reference
      @test ref > 0 && Oblique.domainCellId(grid, ref) ==
                       minimum(Oblique.domainCellId(grid, c) for c in own)
      Oblique.applyOperator!(y, x, op, ws)
      @test y[ref] == x[ref] && op.rhs[ref] == 2.5 && op.diag[ref] == 1.0
      @test relErr(y, Oblique.assembleOperator(op) * x, rows) <= 1e-13

      # A constant coefficient against the diffusion operator.
      for s in keys(grid.boundaryGroup)
        Oblique.setBC!(grid, s, Oblique.Zerograd())
      end
      alpha  = 0.75
      diffOp = Oblique.DiffusionOperator(
                 Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.5,
                                                                 rhoCapacity = 2.0)),
                             Oblique.DiffusionFV()),
                 Oblique.SerialExec(), grid, 0.0, 1.0)
      op  = Oblique.PressureOperator(physics, Oblique.SerialExec(), grid, 3;
                                 coef = fill(alpha, Oblique.nComputedFaces(grid)))
      yd  = zeros(grid.nCells)
      Oblique.applyOperator!(y, x, op, ws)
      Oblique.applyOperator!(yd, x, diffOp, ws)
      inner = [c for c in own if c != op.reference]
      @test maximum(abs(y[c] - Oblique.cellVolume(grid, c) * yd[c]) / abs(y[c]) for c in inner) <=
            1e-13
    end
  end
end

# The pressure operator's wide matrix is the corrected face gradient's flux
# whole: each owned row is the net corrected flux 'sum_f s g (w dp + A corr)'
# the passes balance, with 'corr' from the pressure's own cell gradient, to
# round-off on every mesh. Where every correction is exactly zero, on a box,
# and under the uncorrected face gradient, it is the two-point matrix itself.
@asfunction @testset "The pressure operator's wide matrix carries the correction" begin
  for (label, grid) in operatorGrids()
    physics = incompressible(2; passiveScalars = 0)
    @testset "$label" begin
      fg = Oblique.Corrected()
      op = Oblique.PressureOperator(physics, Oblique.SerialExec(), grid, 3;
                                coef = faceCoefficient(grid), faceGradient = fg)
      W  = Oblique.assembleWideOperator(op)
      A  = Oblique.assembleOperator(op)
      p  = reshape(cellField(grid), :, 1)
      Gp = zeros(grid.nCells, 2)
      Oblique.cellGradient!(Gp, fg.gradient, grid, p, 1, Oblique.SerialExec();
                        cells = Oblique.gridView(grid).needsGradient)
      q  = zeros(Oblique.nComputedFaces(grid))
      Oblique.faceNormalFlux!(q, op, fg, grid, p, 1, Gp, Oblique.SerialExec())
      Wp   = W * p[:, 1]
      rows = [c for c in Oblique.ownedCells(grid) if c != op.reference]
      net  = [sum(sgn * op.coef[f] * q[f]
                  for (f, sgn) in (Oblique.cellFace(grid, c, i) for i = 1:Oblique.nCellFaces(grid, c)))
              for c in rows]
      @test maximum(abs, Wp[rows] .- net) <= 1e-13 * maximum(abs, net)
      ghosts = setdiff(Oblique.rowsOf(op), rows)
      @test W[ghosts, :] == A[ghosts, :]
      if label == "box"
        @test W == A
      else
        @test nnz(W) > nnz(A)
      end

      plain = Oblique.PressureOperator(physics, Oblique.SerialExec(), grid, 3;
                                   coef = faceCoefficient(grid))
      @test Oblique.assembleWideOperator(plain) == Oblique.assembleOperator(plain)
    end
  end
end

# Every solver serves both operators: the solve of 'M x = M x0' returns x0.
@asfunction @testset "The solvers serve both operators" begin
  grid = Oblique.CartesianGrid([10, 8], [0.0, 0.0], [1.0, 0.8])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall(velocity = s == :top ? [1.0, 0.0] : nothing))
  end
  physics = incompressible(2; passiveScalars = 0)
  ws  = Oblique.Workspace(40 * grid.nCells, T = Float64)
  x0  = cellField(grid)
  ops = (Oblique.ConvectionDiffusionOperator(physics, Oblique.SerialExec(), grid, 1; rho = 1.2,
                                         gamma = 0.05, sigma = 1.2 / 0.01,
                                         flux = rotationFlux(grid)),
         Oblique.PressureOperator(physics, Oblique.SerialExec(), grid, 3; coef = faceCoefficient(grid)))
  for op in ops
    rows = Oblique.rowsOf(op)
    b    = zeros(grid.nCells)
    Oblique.applyOperator!(b, x0, op, ws)
    for solver in (Oblique.DirectLU(), Oblique.BiCGStab(preconditioner = Oblique.Jacobi()),
                   Oblique.BiCGStab(preconditioner = Oblique.BlockLU()),
                   Oblique.BiCGStab(preconditioner = Oblique.GaussSeidel(symmetric = true)),
                   Oblique.DeferredCorrection(Oblique.DirectLU()))
      x = zeros(grid.nCells)
      Oblique.solve!(x, solver, Oblique.init(solver), op, b, ws)
      @test relErr(x, x0, rows) <= 1e-8
    end
  end
  # The momentum rows are diagonally dominant, so Jacobi and Gauss-Seidel
  # converge on their own; Gauss-Seidel sweeps the assembled matrix, which its
  # cache keeps until the operator changes.
  op = ops[1]
  b  = zeros(grid.nCells)
  Oblique.applyOperator!(b, x0, op, ws)
  for (solver, cache) in ((Oblique.Jacobi(nSweeps = 200), Oblique.NoCache()),
                          (Oblique.GaussSeidel(nSweeps = 60), Oblique.init(Oblique.GaussSeidel())),
                          (Oblique.GaussSeidel(nSweeps = 40, symmetric = true),
                           Oblique.init(Oblique.GaussSeidel())))
    x = zeros(grid.nCells)
    Oblique.solve!(x, solver, cache, op, b, ws)
    @test relErr(x, x0, Oblique.rowsOf(op)) <= 1e-10
  end
  gs, cache = Oblique.GaussSeidel(nSweeps = 60), Oblique.init(Oblique.GaussSeidel())
  Oblique.solve!(zeros(grid.nCells), gs, cache, op, b, ws)
  @test cache.byRows !== nothing
  Oblique.reweight!(op, 2 * 120.0, 0.5 .* rotationFlux(grid))
  Oblique.invalidate!(cache)
  @test cache.byRows === nothing
  Oblique.applyOperator!(b, x0, op, ws)
  x = zeros(grid.nCells)
  Oblique.solve!(x, gs, cache, op, b, ws)
  @test relErr(x, x0, Oblique.rowsOf(op)) <= 1e-10
end

# Decomposed, each operator applies to every owned cell what it applies
# serially, bit for bit, and the pinned cell is the same cell on any rank count.
@asfunction @testset "The operators decomposed: serial bit for bit, one reference" begin
  N, x0, x1 = [9, 6], [0.0, 0.0], [1.0, 0.8]
  function attach!(g)
    for s in (:left, :right, :top, :bottom)
      Oblique.setBC!(g, s, Oblique.NoSlipWall(velocity = s == :top ? [1.0, 0.0] : nothing))
    end
  end
  physics = incompressible(2; passiveScalars = 0)
  build(g) = (Oblique.ConvectionDiffusionOperator(physics, Oblique.SerialExec(), g, 1; rho = 1.2,
                                              gamma = 0.05, sigma = 120.0,
                                              flux = rotationFlux(g)),
              Oblique.PressureOperator(physics, Oblique.SerialExec(), g, 3; coef = faceCoefficient(g)))

  g = Oblique.CartesianGrid(N, x0, x1); attach!(g)
  ops = build(g)
  ws  = Oblique.Workspace(20 * g.nCells, T = Float64)
  serial = [Dict{Int64,Float64}() for _ in ops]
  for (i, op) in enumerate(ops)
    y = zeros(g.nCells)
    Oblique.applyOperator!(y, cellField(g), op, ws)
    for c in Oblique.ownedCells(g)
      serial[i][Oblique.globalCellId(g, c)] = y[c]
    end
  end
  refId = Oblique.domainCellId(g, ops[2].reference)

  for (nR, procs) in ((2, (2, 1)), (3, (3, 1)), (4, (2, 2)))
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, haloDepth = 1)
    grids, world = Oblique.loopbackGrids(dec)
    foreach(attach!, grids)
    rankOps = Vector{Any}(undef, nR)
    ys      = [[zeros(gr.nCells) for _ in 1:2] for gr in grids]
    xs      = [zeros(gr.nCells) for gr in grids]
    Oblique.lockstep(world) do r
      rankOps[r] = build(grids[r])
      wsr = Oblique.Workspace(40 * grids[r].nCells, T = Float64)
      for i = 1:2
        Oblique.applyOperator!(ys[r][i], cellField(grids[r]), rankOps[r][i], wsr)
      end
      # The pressure solved back, block Gauss-Seidel preconditioning BiCGStab.
      solver = Oblique.BiCGStab(preconditioner = Oblique.GaussSeidel(symmetric = true))
      Oblique.solve!(xs[r], solver, Oblique.init(solver), rankOps[r][2], ys[r][2], wsr)
    end
    same = true
    for (r, gr) in enumerate(grids), i = 1:2, c in Oblique.ownedCells(gr)
      same &= ys[r][i][c] == serial[i][Oblique.globalCellId(gr, c)]
    end
    @test same
    worst = maximum(abs(xs[r][c] - cellField(gr)[c]) for (r, gr) in enumerate(grids)
                    for c in Oblique.ownedCells(gr))
    @test worst <= 1e-8
    pinned = [(r, rankOps[r][2].reference) for r = 1:nR if rankOps[r][2].reference > 0]
    @test length(pinned) == 1
    @test Oblique.domainCellId(grids[pinned[1][1]], pinned[1][2]) == refId
  end
end

# The apply and the diagonal are loop forms: admissible on a device, allocating
# nothing, and widening no float in Float32.
@asfunction @testset "The operators are admissible on a device" begin
  for T in (Float64, Float32)
    exec = Oblique.CheckedExec()
    for (label, grid) in operatorGrids()
      physics = Oblique.withFloatType(T, incompressible(2; passiveScalars = 0))
      ws  = Oblique.Workspace(20 * grid.nCells, T = T)
      x   = T.(cellField(grid))
      y   = zeros(T, grid.nCells)
      for form in (Oblique.Advective(), Oblique.Conservative())
        cd = Oblique.ConvectionDiffusionOperator(physics, exec, grid, 2; rho = 1.2, gamma = 0.05,
                                             sigma = 120.0, flux = T.(rotationFlux(grid)),
                                             form = form)
        Oblique.reweight!(cd, 60.0, T.(rotationFlux(grid)))
        Oblique.applyOperator!(y, x, cd, ws)
      end
      p   = Oblique.PressureOperator(physics, exec, grid, 3; coef = T.(faceCoefficient(grid)))
      Oblique.applyOperator!(y, x, p, ws)
    end
    rep = exec.report
    @test Oblique.nKernels(rep) >= 12
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# ---------------------------------------------------------------------------
# The PISO step.

const PISO_SPACE = Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))

# The largest net flux out of an owned cell, against the largest face flux.
relativeDivergence(grid, flux) =
  maximum(abs(Oblique.netOutflow(grid, c, flux)) for c in Oblique.ownedCells(grid)) /
  maximum(abs, flux)

# Taylor and Green's decaying vortex in a slip-walled box [0, pi]^2, an exact
# solution of the incompressible equations there, at unit density: the pressure
# balances the convection, 'grad p = -(u.grad)u'.
function taylorGreen!(integ, grid)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    integ.U[c, 1] =  sin(x[1]) * cos(x[2])
    integ.U[c, 2] = -cos(x[1]) * sin(x[2])
    integ.U[c, 3] = 0.25 * (cos(2 * x[1]) + cos(2 * x[2]))
  end
  Oblique.sync!(integ)
end

function taylorGreenRun(grid; nu = 0.05, T = 0.5, form = Oblique.Advective(),
                        convection = Oblique.Upwind(form = form), faceGradient = Oblique.Uncorrected(),
                        velocityCorrection = Oblique.CellGradient(), cfl = 0.5, maxStep = Inf)
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  integ = pisoRun(grid, pisoProblem(mu = nu, convection = convection, faceGradient = faceGradient,
                                    velocityCorrection = velocityCorrection);
                  cfl = cfl, maxStep = maxStep)
  taylorGreen!(integ, grid)
  Oblique.solve!(integ, T)
  return integ
end

# The error in 'u' at the end of a Taylor-Green run, its largest and its
# volume-weighted mean, taken at a step small enough that the time error is far
# below the spatial one.
function taylorGreenNorms(grid; nu = 0.05, kw...)
  integ = taylorGreenRun(grid; nu = nu, cfl = 100.0, maxStep = 0.005, kw...)
  decay = exp(-2 * nu * integ.t)
  own   = Oblique.ownedCells(grid)
  e = [abs(integ.U[c, 1] - sin(Oblique.cellCentroid(grid, c)[1]) * cos(Oblique.cellCentroid(grid, c)[2]) *
                           decay) for c in own]
  v = [Oblique.cellVolume(grid, c) for c in own]
  return maximum(e), sum(e .* v) / sum(v)
end

function taylorGreenError(grid; nu = 0.05, T = 0.5)
  integ = taylorGreenRun(grid; nu = nu, T = T)
  decay = exp(-2 * nu * integ.t)
  err = maximum(abs(integ.U[c, 1] - sin(Oblique.cellCentroid(grid, c)[1]) *
                                    cos(Oblique.cellCentroid(grid, c)[2]) * decay)
                for c in Oblique.ownedCells(grid))
  return err, relativeDivergence(grid, integ.data.cache.flux)
end

# Plane Poiseuille flow in a channel of height 1 and length 2 between no-slip
# walls, driven by the pressures its two ends hold: u = dp/(2 mu L) y (1 - y).
function poiseuilleError(grid; steps = 300)
  dp, mu, L = 0.8, 0.1, 2.0
  Oblique.setBC!(grid, :left,   Oblique.PressureOutlet(pressure = dp))
  Oblique.setBC!(grid, :right,  Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(grid, :top,    Oblique.NoSlipWall())
  integ = pisoRun(grid, pisoProblem(mu = mu); cfl = 1.0, maxStep = 0.1)
  fill!(integ.U, 0.0)
  for c = 1:grid.nCells
    integ.U[c, 3] = dp * (1 - Oblique.cellCentroid(grid, c)[1] / L)
  end
  Oblique.sync!(integ)
  for _ = 1:steps
    Oblique.step!(integ)
  end
  umax = dp / (8 * mu * L)
  exact(y) = dp / (2 * mu * L) * y * (1 - y)
  own = Oblique.ownedCells(grid)
  return maximum(abs(integ.U[c, 1] - exact(Oblique.cellCentroid(grid, c)[2])) for c in own) / umax,
         maximum(abs(integ.U[c, 2]) for c in own) / umax
end

channelBox(ny) = Oblique.CartesianGrid([2ny, ny], [0.0, 0.0], [2.0, 1.0])
channelOctree(level) = Oblique.OctreeGrid([0.0, 0.0], [2.0, 1.0]; level = level)
function channelUnstruct(ny)
  vc = zeros(2ny + 1, ny + 1, 2)
  for i in 1:2ny+1, j in 1:ny+1
    vc[i, j, 1] = (i - 1) / ny
    vc[i, j, 2] = (j - 1) / ny
  end
  return Oblique.UnstructGrid(vc)
end

# Kovasznay's flow at Re 40 (Kovasznay 1948), steady and exact, on
# [-0.5, 1] x [-0.5, 1.5] with its own velocity held on every side.
const KOVASZNAY_RE     = 40.0
const KOVASZNAY_LAMBDA = KOVASZNAY_RE / 2 - sqrt(KOVASZNAY_RE^2 / 4 + 4 * pi^2)
kovasznayVelocity(x) =
  (1 - exp(KOVASZNAY_LAMBDA * x[1]) * cos(2pi * x[2]),
   KOVASZNAY_LAMBDA / (2pi) * exp(KOVASZNAY_LAMBDA * x[1]) * sin(2pi * x[2]))
kovasznayPressure(x) = (1 - exp(2 * KOVASZNAY_LAMBDA * x[1])) / 2

kovasznayProblem(convection, faceGradient; velocityCorrection = Oblique.CellGradient(),
                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1 / KOVASZNAY_RE),
              Oblique.PressureVelocityFV(convection = convection, faceGradient = faceGradient,
                                     velocityCorrection = velocityCorrection, gradient = gradient))

function kovasznay!(integ, grid)
  fill!(integ.U, 0.0)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    integ.U[c, 1], integ.U[c, 2] = kovasznayVelocity(x)
    integ.U[c, 3] = kovasznayPressure(x)
  end
  Oblique.sync!(integ)
end

# The velocity's error after marching from the exact answer to the scheme's
# steady one, its largest and its volume-weighted mean, and the last step's
# largest change, which says how steady it got.
function kovasznayNorms(grid, convection, faceGradient; steps = 300,
                        velocityCorrection = Oblique.CellGradient(),
                        gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.VelocityInlet(velocity = kovasznayVelocity))
  end
  integ = pisoRun(grid, kovasznayProblem(convection, faceGradient;
                                         velocityCorrection = velocityCorrection,
                                         gradient = gradient); cfl = 1.0)
  kovasznay!(integ, grid)
  own  = Oblique.ownedCells(grid)
  last = zeros(length(own), 2)
  for n = 1:steps
    n == steps && (last .= integ.U[own, 1:2])
    Oblique.step!(integ)
  end
  e = [hypot(integ.U[c, 1] - kovasznayVelocity(Oblique.cellCentroid(grid, c))[1],
             integ.U[c, 2] - kovasznayVelocity(Oblique.cellCentroid(grid, c))[2]) for c in own]
  v = [Oblique.cellVolume(grid, c) for c in own]
  return maximum(e), sum(e .* v) / sum(v), maximum(abs, integ.U[own, 1:2] .- last)
end

# A quadrilateral grid of [-0.5, 1] x [-0.5, 1.5] whose interior is smoothly
# skewed, so no face is orthogonal to the line between its cells and every
# boundary stays straight.
function skewedKovasznayGrid(nx, ny; a = 0.05)
  vc = zeros(nx + 1, ny + 1, 2)
  for i = 1:nx+1, j = 1:ny+1
    xi, eta = (i - 1) / nx, (j - 1) / ny
    vc[i, j, 1] = -0.5 + 1.5 * (xi + a * sin(pi * xi) * sin(2pi * eta))
    vc[i, j, 2] = -0.5 + 2.0 * (eta + a * sin(pi * eta) * sin(2pi * xi))
  end
  return Oblique.UnstructGrid(vc)
end

# A uniform stream on a doubly periodic box is a steady solution, and PISO
# keeps it exactly: the operators work in differences, the projection and the
# corrections then have nothing to correct, and a Krylov solve started at the
# answer has no residual.
@asfunction @testset "PISO keeps a uniform stream exactly" begin
  for problem in (pisoProblem(rho = 1.2, mu = 0.01),
                  pisoProblem(rho = 1.2, mu = 0.01, convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                              faceGradient = Oblique.Corrected()))
    grid  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.2, 1.0]; periodic = (true, true))
    integ = pisoRun(grid, problem; cfl = 0.8)
    fill!(integ.U, 0.0)
    integ.U[:, 1] .= 1.3
    integ.U[:, 2] .= -0.4
    Oblique.sync!(integ)
    U0 = copy(integ.U)
    Oblique.solve!(integ, 0.5)
    own = Oblique.ownedCells(grid)
    @test integ.step > 5
    @test integ.U[own, :] == U0[own, :]
  end
end

# The corrected flux leaves no owned cell anything but the pressure solve's
# residual, on every mesh; Taylor and Green's vortex converges at first order
# in space under upwind convection, on the box and on a uniform and a refined
# tree alike.
@asfunction @testset "PISO: continuity, and Taylor-Green at first order" begin
  e16, d16 = taylorGreenError(Oblique.CartesianGrid([16, 16], [0.0, 0.0], [pi, pi]))
  e32, d32 = taylorGreenError(Oblique.CartesianGrid([32, 32], [0.0, 0.0], [pi, pi]))
  @test 0.9 <= log2(e16 / e32) <= 1.2
  @test e32 < 0.02
  @test max(d16, d32) <= 1e-13

  t4, dt4 = taylorGreenError(Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = 4))
  t5, dt5 = taylorGreenError(Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = 5))
  @test 0.9 <= log2(t4 / t5) <= 1.2
  @test max(dt4, dt5) <= 1e-13

  refined(level) = Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = level, maxLevel = level + 1,
                                  refine = (x, l) -> abs(x[1] - pi / 2) < pi / 4)
  r3, dr3 = taylorGreenError(refined(3))
  r4, dr4 = taylorGreenError(refined(4))
  @test log2(r3 / r4) >= 0.8
  @test max(dr3, dr4) <= 1e-13
end

# The two convection forms differ by each cell's value times its net outflow,
# which an exact pressure solve leaves at round-off, so their answers agree to
# round-off: the form matters where a solver's tolerance leaves a divergence.
@asfunction @testset "PISO in either convection form: the same answer" begin
  for build in (() -> Oblique.CartesianGrid([16, 16], [0.0, 0.0], [pi, pi]),
                () -> Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = 3, maxLevel = 4,
                                     refine = (x, l) -> abs(x[1] - pi / 2) < pi / 4))
    advective    = taylorGreenRun(build())
    conservative = taylorGreenRun(build(); form = Oblique.Conservative())
    own = Oblique.ownedCells(advective.grid)
    @test conservative.step == advective.step
    @test maximum(abs, conservative.U[own, :] .- advective.U[own, :]) <= 1e-12
    @test relativeDivergence(conservative.grid, conservative.data.cache.flux) <= 1e-13
  end
end

# Plane Poiseuille flow is steady and has no convection, so it measures the
# viscous term, the pressure coupling and the open ends: second order on the
# box, a tree and an unstructured grid, with no transverse velocity. The ends
# hold pressures and leave the velocity free; the PISO coefficient eliminates
# their zero-gradient ghosts from the momentum row, without which the inflow
# end's first cells grew a transverse velocity at large steps.
@asfunction @testset "PISO: plane Poiseuille at second order" begin
  for (label, coarse, fine) in (("box", channelBox(8), channelBox(16)),
                                ("octree", channelOctree(3), channelOctree(4)),
                                ("unstructured", channelUnstruct(8), channelUnstruct(16)))
    @testset "$label" begin
      e1, v1 = poiseuilleError(coarse)
      e2, v2 = poiseuilleError(fine)
      @test 1.8 <= log2(e1 / e2) <= 2.2
      @test e2 < 5e-3
      @test max(v1, v2) <= 1e-10
    end
  end
end

# Momentum interpolation: a checkerboard pressure has no cell gradient but a
# face difference, so the pressure equation sees it and one step removes it.
# A flow at rest has no Courant limit and steps by the step control's maxStep.
@asfunction @testset "PISO: a checkerboard pressure is removed in one step" begin
  grid = Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  integ = pisoRun(grid, pisoProblem(rho = 1.2, mu = 0.01); maxStep = 0.01)
  fill!(integ.U, 0.0)
  for c in Oblique.ownedCells(grid)
    x = Oblique.cellCentroid(grid, c)
    integ.U[c, 3] = iseven(floor(Int, 10 * x[1]) + floor(Int, 10 * x[2])) ? 1.0 : -1.0
  end
  Oblique.sync!(integ)
  @test Oblique.stableTimeStep(integ) == 0.01
  Oblique.step!(integ)
  own = Oblique.ownedCells(grid)
  @test maximum(integ.U[own, 3]) - minimum(integ.U[own, 3]) < 1e-3
  @test maximum(abs, integ.U[own, 1:2]) < 1e-3

  # Without a maxStep a flow at rest everywhere cannot choose a step.
  integ = pisoRun(grid, pisoProblem())
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  @test_throws ErrorException Oblique.step!(integ)
  @test_throws ErrorException Oblique.StepControl(cfl = 0.5, maxStep = 0.0)
end

# The step's Courant measure. On a box a flow along an axis takes the same step
# by either measure; along a diagonal the narrowest width over the speed is
# 'h / |u|' and the faces' sum of the normal speed 'h / (|u| + |v|)'. On a box
# graded across a flow along it the isotropic measure takes the speed across
# the thinnest cell, and the faces' sum the width along the flow. A lid's
# motion is tangential, so from rest the faces' sum finds no limit and takes
# 'maxStep', where the isotropic measure takes the lid's speed.
@asfunction @testset "PISO: the step's Courant measure" begin
  function stepOf(grid, courant, u)
    integ = pisoRun(grid, pisoProblem(courant = courant); cfl = 1.0)
    for c = 1:grid.nCells
      integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = u[1], u[2], 0.0
    end
    Oblique.sync!(integ)
    return Oblique.stableTimeStep(integ)
  end
  iso, face = Oblique.IsotropicCourant(), Oblique.FaceCourant()
  box = Oblique.CartesianGrid([16, 8], [0.0, 0.0], [2.0, 1.0]; periodic = (true, true))
  @test stepOf(box, iso, (2.0, 0.0)) == 0.125 / 2
  @test stepOf(box, face, (2.0, 0.0)) ≈ 0.125 / 2 rtol = 1e-14
  @test stepOf(box, iso, (2.0, 1.0)) ≈ 0.125 / sqrt(5) rtol = 1e-14
  @test stepOf(box, face, (2.0, 1.0)) ≈ 0.125 / 3 rtol = 1e-14

  graded = Oblique.CartesianGrid([16, 32], [0.0, 0.0], [2.0, 1.0]; periodic = (true, false), grading = (1, 20.0))
  for s in (:bottom, :top)
    Oblique.setBC!(graded, s, Oblique.SlipWall())
  end
  dx = zeros(graded.nCells)
  Oblique.deltaX!(graded, dx)
  thinnest = minimum(dx[c] for c in Oblique.ownedCells(graded))
  @test thinnest < 0.125 / 5
  @test stepOf(graded, iso, (2.0, 0.0)) ≈ thinnest / 2 rtol = 1e-14
  @test stepOf(graded, face, (2.0, 0.0)) ≈ 0.125 / 2 rtol = 1e-12

  cavity = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :bottom)
    Oblique.setBC!(cavity, s, Oblique.NoSlipWall())
  end
  Oblique.setBC!(cavity, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
  for (courant, expected) in ((iso, 0.5 * 0.125 / 2), (face, 1.0))
    integ = pisoRun(cavity, pisoProblem(courant = courant); maxStep = 1.0)
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    @test Oblique.stableTimeStep(integ) ≈ expected rtol = 1e-14
    Oblique.step!(integ)
    @test Oblique.stableTimeStep(integ) < 1.0
  end
end

# Components whose boundary rows agree solve with one operator and one solver
# cache; a slip wall's rows differ per component.
@asfunction @testset "PISO shares an operator where the boundary rows agree" begin
  grid = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall(velocity = s == :top ? [1.0, 0.0] : nothing))
  end
  integ = pisoRun(grid, pisoProblem())
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  Oblique.step!(integ)
  @test integ.data.cache.shares == [1, 1]
  Oblique.setBC!(grid, :left, Oblique.SlipWall())
  Oblique.step!(integ)
  @test integ.data.cache.shares == [1, 2]
  @test Oblique.solverIterations(integ) == 0      # DirectLU
end

# What PISO cannot run is refused by name: another physics or space, passive
# scalars it would not move, a limiter that works along one axis of a box, and
# a regrid, which would carry U without the face flux.
@asfunction @testset "PISO refuses what it cannot run" begin
  grid = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall())
  end
  @test_throws ErrorException pisoRun(grid, eulerProblem(2))
  @test_throws ErrorException Oblique.init(pisoProblem(), Oblique.MUSCLHancock(), grid;
                                       ws = Oblique.Workspace(1000), control = Oblique.StepControl(cfl = 0.5))
  @test_throws ErrorException Oblique.PISO(correctors = 0)
  @test_throws ErrorException Oblique.PISO(nonOrthogonalCorrectors = -1)
  @test_throws ErrorException Oblique.LinearUpwind(Oblique.Minmod())

  # A solver that is host code is refused on a device when the run is built: a
  # direct pressure solve factorises on the host, and a Gauss-Seidel sweep or
  # an LU preconditioner is host code wherever it sits. PISO's default solvers,
  # both preconditioned by the multigrid, run there.
  @test Oblique.deviceRefusal(Oblique.PISO()) === nothing
  @test Oblique.deviceRefusal(directPISO()) !== nothing
  @test Oblique.deviceRefusal(Oblique.PISO(momentumSolver = Oblique.GaussSeidel(),
                                   pressureSolver = Oblique.BiCGStab())) !== nothing
  @test Oblique.deviceRefusal(Oblique.PISO(pressureSolver =
                                     Oblique.BiCGStab(preconditioner = Oblique.BlockLU()))) !== nothing
  @test Oblique.deviceRefusal(Oblique.PISO(pressureSolver =
                                     Oblique.BiCGStab(preconditioner = Oblique.Jacobi()))) === nothing
  @test Oblique.deviceRefusal(Oblique.ImplicitEuler()) !== nothing
  @test Oblique.deviceRefusal(Oblique.ImplicitEuler(Oblique.DeferredCorrection(Oblique.Jacobi(nSweeps = 120)))) ===
        nothing
  @test Oblique.deviceRefusal(Oblique.MUSCLHancock()) === nothing
end

# Every loop body of a PISO step is admissible on a device, allocates nothing
# and widens no float in Float32, and a Float32 run follows the Float64 one:
# upwind on the box, a limited deferred correction, the non-orthogonal
# correctors and BDF2 on a refined tree and through a regrid, and an inflow with
# a velocity profile.
@asfunction @testset "PISO: admissible on a device, and in Float32" begin
  results = Dict{DataType,Vector{Float64}}()
  for T in (Float64, Float32)
    exec = Oblique.CheckedExec()
    grid = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [pi, pi])
    for s in (:left, :right, :top, :bottom)
      Oblique.setBC!(grid, s, Oblique.SlipWall())
    end
    scheme = directPISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-6))
    integ  = pisoRun(grid, pisoProblem(); scheme = scheme, T = T, exec = exec)
    taylorGreen!(integ, grid)
    Oblique.solve!(integ, 0.2)
    results[T] = Float64.(integ.U[Oblique.ownedCells(grid), 1])

    tree = Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = 3, maxLevel = 4,
                          refine = (x, l) -> abs(x[1] - pi / 2) < pi / 4)
    for s in (:left, :right, :top, :bottom)
      Oblique.setBC!(tree, s, Oblique.SlipWall())
    end
    problem = pisoProblem(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                          faceGradient = Oblique.Corrected())
    bdf2  = directPISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-6),
                     timeDerivative = Oblique.BDF2())
    integ = pisoRun(tree, problem; scheme = bdf2, T = T, exec = exec)
    taylorGreen!(integ, tree)
    Oblique.solve!(integ, 0.1)
    Oblique.regrid!(integ, Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x, l) -> x[1] < pi / 2 ?
                                                                                  1.0 : 0.0),
                                      minLevel = 3, maxLevel = 4, refineAbove = 0.5,
                                      coarsenBelow = 0.1))
    Oblique.solve!(integ, 0.15)

    box = Oblique.CartesianGrid([8, 6], [-0.5, -0.5], [1.0, 1.5])
    for s in (:left, :right, :top, :bottom)
      Oblique.setBC!(box, s, Oblique.VelocityInlet(velocity = kovasznayVelocity))
    end
    integ = pisoRun(box, kovasznayProblem(Oblique.LinearUpwind(Oblique.Venkatakrishnan(5.0)),
                                          Oblique.Corrected()); scheme = scheme, T = T, exec = exec)
    kovasznay!(integ, box)
    Oblique.solve!(integ, 0.1)
    integ = pisoRun(box, kovasznayProblem(Oblique.Central(), Oblique.Corrected()); scheme = scheme, T = T,
                    exec = exec)
    kovasznay!(integ, box)
    Oblique.solve!(integ, 0.1)
    integ = pisoRun(box, kovasznayProblem(Oblique.Central(), Oblique.Corrected();
                                          velocityCorrection = Oblique.SymmetryPreserving());
                    scheme = bdf2, T = T, exec = exec)
    kovasznay!(integ, box)
    Oblique.solve!(integ, 0.1)
    integ = pisoRun(tree, pisoProblem(courant = Oblique.FaceCourant()); scheme = scheme, T = T, exec = exec)
    taylorGreen!(integ, tree)
    Oblique.solve!(integ, 0.1)
    rep = exec.report
    @test Oblique.nKernels(rep) >= 20
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  @test maximum(abs, results[Float32] .- results[Float64]) < 1e-4
end

# ---------------------------------------------------------------------------
# Linear upwind and the non-orthogonal correctors.

# The halo covers what a face reads: a cell gradient on both sides of a face
# under a deferred correction or a corrected face gradient, the pressure
# gradient on owned cells otherwise.
@asfunction @testset "What a face reads decides the halo" begin
  ls = Oblique.LeastSquares(Oblique.WideNeighbours())
  depth(convection, fg) = Oblique.haloDepth(Oblique.Problem(incompressible(2; passiveScalars = 0),
                            Oblique.PressureVelocityFV(convection = convection, gradient = ls,
                                                   faceGradient = fg)), directPISO())
  @test depth(Oblique.Upwind(), Oblique.Uncorrected()) == 1
  @test depth(Oblique.LinearUpwind(Oblique.Unlimited()), Oblique.Uncorrected()) == 2
  @test depth(Oblique.Upwind(), Oblique.Corrected()) == 2
  sig = Oblique.equationSignature(Oblique.Problem(incompressible(2; passiveScalars = 0),
                                          Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(
                                            Oblique.BarthJespersen()), gradient = ls)),
                              nothing, Float64, 2)
  @test occursin("convection LinearUpwind{BarthJespersen,Advective}", sig)
end

# An inflow may take its velocity as a function of position: its ghost mirrors
# the velocity at each face's centroid, the three forms of its relation agree,
# and the flux it imposes is that velocity through the face.
@asfunction @testset "A velocity inlet with a velocity profile" begin
  grid = Oblique.CartesianGrid([6, 4], [0.0, 0.0], [1.5, 1.0])
  profile(x) = (1.0 + x[2], 0.5 * x[2]^2)
  Oblique.setBC!(grid, :left,   Oblique.VelocityInlet(velocity = profile))
  Oblique.setBC!(grid, :right,  Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(grid, :top,    Oblique.NoSlipWall())
  physics = incompressible(2; passiveScalars = 0)
  U, _ = filled(grid, physics)
  @test threeFormsAgree(grid, physics, U)

  g = grid.boundaryGroup[:left]
  same = true
  for ib = 1:g.nf
    u = profile(Oblique.faceCentroid(grid, g.bface[ib]))
    same &= U[g.gcell[ib], 1] == 2 * u[1] - U[g.bcell[ib], 1]
    same &= U[g.gcell[ib], 2] == 2 * u[2] - U[g.bcell[ib], 2]
  end
  @test same

  flux = zeros(Oblique.nComputedFaces(grid))
  Oblique.imposeFaceFluxes!(flux, grid, physics, Oblique.SerialExec())
  @test all(flux[f] == dot(collect(profile(Oblique.faceCentroid(grid, f))), Oblique.faceNormal(grid, f)) *
                       Oblique.faceArea(grid, f) for f in g.bface)

  # A profile returning the wrong number of components is refused by name when
  # the ghosts are first filled, as every condition's sizes are.
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = x -> (1.0, 0.0, 0.0)))
  integ = pisoRun(grid, pisoProblem())
  msg = try Oblique.sync!(integ); "" catch e; sprint(showerror, e) end
  @test occursin("3 component(s) for a 2D flow", msg)
end

# Linear upwind turns Taylor-Green from first order to second on the box, at a
# step small enough that backward Euler's error is far below the spatial one,
# limited or not.
@asfunction @testset "LinearUpwind: Taylor-Green at second order on the box" begin
  box(n) = Oblique.CartesianGrid([n, n], [0.0, 0.0], [pi, pi])
  for convection in (Oblique.LinearUpwind(Oblique.Unlimited()), Oblique.LinearUpwind(Oblique.BarthJespersen()))
    inf16, l16 = taylorGreenNorms(box(16); convection = convection)
    inf32, l32 = taylorGreenNorms(box(32); convection = convection)
    @test log2(inf16 / inf32) >= 1.9
    @test log2(l16 / l32) >= 1.9
  end
  upwind16, _ = taylorGreenNorms(box(16))
  linear16, _ = taylorGreenNorms(box(16); convection = Oblique.LinearUpwind(Oblique.Unlimited()))
  @test linear16 < upwind16
end

# On a refined tree the line between a coarse and a fine cell is not normal to
# their face. The corrected face gradient keeps Taylor-Green at second order
# there; uncorrected, the order falls as the mesh is refined, and at level 6 its
# largest error is twice the corrected one.
@asfunction @testset "The non-orthogonal correction on a refined tree" begin
  tree(level) = Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = level, maxLevel = level + 1,
                               refine = (x, l) -> abs(x[1] - pi / 2) < pi / 4)
  lu = Oblique.LinearUpwind(Oblique.Unlimited())
  c5, _ = taylorGreenNorms(tree(5); convection = lu, faceGradient = Oblique.Corrected())
  c6, _ = taylorGreenNorms(tree(6); convection = lu, faceGradient = Oblique.Corrected())
  u6, _ = taylorGreenNorms(tree(6); convection = lu)
  @test log2(c5 / c6) >= 2.5
  @test u6 >= 1.8 * c6
end

# Kovasznay's flow converges at second order on the box, a refined tree and a
# skewed unstructured grid, its velocity held on every side by a profiled
# inflow. On the skewed grid the uncorrected face gradient is inconsistent, so
# it is the correction that converges there.
@asfunction @testset "Kovasznay flow at second order on every mesh" begin
  lu = Oblique.LinearUpwind(Oblique.Unlimited())
  meshes = (("box", n -> Oblique.CartesianGrid([n, 4n ÷ 3], [-0.5, -0.5], [1.0, 1.5]), (12, 24)),
            ("refined octree", l -> Oblique.OctreeGrid([-0.5, -0.5], [1.0, 1.5]; level = l,
                                                   maxLevel = l + 1, refine = (x, lv) -> x[1] < 0.0),
             (3, 4)),
            ("skewed unstructured", n -> skewedKovasznayGrid(n, 4n ÷ 3), (12, 24)))
  for (label, build, sizes) in meshes
    @testset "$label" begin
      coarse = kovasznayNorms(build(sizes[1]), lu, Oblique.Corrected())
      fine   = kovasznayNorms(build(sizes[2]), lu, Oblique.Corrected())
      @test log2(coarse[2] / fine[2]) >= 1.9
      @test max(coarse[3], fine[3]) <= 1e-5
    end
  end
  corrected   = kovasznayNorms(skewedKovasznayGrid(24, 32), lu, Oblique.Corrected())
  uncorrected = kovasznayNorms(skewedKovasznayGrid(24, 32), lu, Oblique.Uncorrected())
  @test corrected[2] <= uncorrected[2] / 2
end

# A backward-facing step on two blocks graded to its walls and along the
# channel, as backward_step_2D.jl's at 16 cells across the step, its cells at
# the outflow 22 times as long as tall, from rest at Re 101.6.
function thinCellStep(correction; steps = 300)
  v  = [0.0 -0.5; 30.0 -0.5; 30.0 0.0; 0.0 0.0; 30.0 0.5; 0.0 0.5]
  gy = [(0.5, 0.5, 3.0), (0.5, 0.5, 1 / 3)]
  mesh = Oblique.BlockMesh(v, [Oblique.MeshBlock((1, 2, 3, 4), (192, 16); grading = (8.0, gy)),
                           Oblique.MeshBlock((4, 3, 5, 6), (192, 16); grading = (8.0, gy))];
                       patches = [:inlet  => [(4, 6)], :step => [(1, 4)],
                                  :outlet => [(2, 3), (3, 5)], :bottom => [(1, 2)],
                                  :top    => [(5, 6)]])
  grid = Oblique.UnstructGrid(mesh)
  Oblique.setBC!(grid, :inlet, Oblique.VelocityInlet(velocity = x -> (24 * x[2] * (0.5 - x[2]), 0.0)))
  Oblique.setBC!(grid, :outlet, Oblique.PressureOutlet(pressure = 0.0))
  for wall in (:step, :bottom, :top)
    Oblique.setBC!(grid, wall, Oblique.NoSlipWall())
  end
  problem = pisoProblem(mu = 1 / 101.6, convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                        velocityCorrection = correction)
  integ = pisoRun(grid, problem; cfl = 12.0,
                  scheme = Oblique.PISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true)))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  own  = Oblique.ownedCells(grid)
  prev = zeros(length(own), 2)
  for _ = 1:steps
    prev .= integ.U[own, 1:2]
    Oblique.step!(integ)
    maximum(abs, integ.U[own, 2]) < 10 || return :grew
    maximum(abs, integ.U[own, 1:2] .- prev) / integ.dt < 1e-5 && return :steady
  end
  return :unsteady
end

# The default cell correction holds on long thin cells: the pressure's gradient
# weighted by inverse distance keeps the step steady, where the unweighted one
# grew without bound by its eightieth step as the flow reached those cells, its
# far neighbours carrying the pressure's curvature along the long side into
# the derivative across the short one.
@asfunction @testset "PISO's cell correction holds on long thin cells" begin
  @test thinCellStep(Oblique.CellGradient()) == :steady
  @test thinCellStep(Oblique.CellGradient(Oblique.LeastSquares(Oblique.WideNeighbours()))) == :grew
end

# The step shortened to ten heights, its cells the example's at 32 across the
# step: at the outflow 22 times as long as tall about the centreline.
function outletStepGrid()
  v  = [0.0 -0.5; 10.0 -0.5; 10.0 0.0; 0.0 0.0; 10.0 0.5; 0.0 0.5]
  gy = [(0.5, 0.5, 3.0), (0.5, 0.5, 1 / 3)]
  mesh = Oblique.BlockMesh(v, [Oblique.MeshBlock((1, 2, 3, 4), (128, 32); grading = (8.0, gy)),
                           Oblique.MeshBlock((4, 3, 5, 6), (128, 32); grading = (8.0, gy))];
                       patches = [:inlet  => [(4, 6)], :step => [(1, 4)],
                                  :outlet => [(2, 3), (3, 5)], :bottom => [(1, 2)],
                                  :top    => [(5, 6)]])
  grid = Oblique.UnstructGrid(mesh)
  Oblique.setBC!(grid, :inlet, Oblique.VelocityInlet(velocity = x -> (24 * x[2] * (0.5 - x[2]), 0.0)))
  Oblique.setBC!(grid, :outlet, Oblique.PressureOutlet(pressure = 0.0))
  for wall in (:step, :bottom, :top)
    Oblique.setBC!(grid, wall, Oblique.NoSlipWall())
  end
  return grid
end

# From rest at Re 101.6 and a Courant number of 12 to t = 30: the largest change
# of the velocity a unit time over the last four, and the least u at the outflow.
function outletStep(correction)
  grid    = outletStepGrid()
  problem = pisoProblem(mu = 1 / 101.6, convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                        velocityCorrection = correction)
  integ = pisoRun(grid, problem; cfl = 12.0,
                  scheme = Oblique.PISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true)))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  own  = Oblique.ownedCells(grid)
  prev = zeros(length(own), 2)
  rate = 0.0
  while integ.t < 30.0
    prev .= integ.U[own, 1:2]
    Oblique.step!(integ)
    integ.t > 26.0 && (rate = max(rate, maximum(abs, integ.U[own, 1:2] .- prev) / integ.dt))
  end
  return (rate = rate, minU = minimum(integ.U[c, 1] for c in grid.boundaryGroup[:outlet].bcell))
end

# The correction's gradient without the stated faces, as it was before they
# joined it.
struct WithoutStatedFaces{G<:Oblique.GradientScheme} <: Oblique.GradientScheme
  inner :: G
end
Oblique.gradientReach(gs::WithoutStatedFaces) = Oblique.gradientReach(gs.inner)
Oblique.cellGradient!(G, gs::WithoutStatedFaces, hostGrid, U, col, exec;
                  cells = Oblique.ownedMask(hostGrid, exec), faces = nothing) =
  Oblique.cellGradient!(G, gs.inner, hostGrid, U, col, exec; cells = cells)

# The correction's gradient takes the faces where a condition states the
# pressure, a 'PressureOutlet''s and no other's. Without them a cell beside the
# outflow fits the pressure one-sided along its long side and never sees the
# outlet's: the last column kept oscillating, the flow reversed about the
# centreline, where with them it settles.
@asfunction @testset "PISO's cell correction sees the pressure an outflow states" begin
  grid   = outletStepGrid()
  stated = Oblique.statedFaceMask(incompressible(2; passiveScalars = 0), grid, 3)
  @test findall(stated) == sort(collect(grid.boundaryGroup[:outlet].bface))

  calm = outletStep(Oblique.CellGradient())
  @test calm.rate < 1e-3 && calm.minU > 0
  wild = outletStep(Oblique.CellGradient(WithoutStatedFaces(Oblique.WeightedLeastSquares(Oblique.WideNeighbours()))))
  @test wild.rate > 1 && wild.minU < 0
end

# ---------------------------------------------------------------------------
# The lid-driven cavity.

# Ghia, Ghia & Shin (1982) at Re 100, their interior points: u along x = 0.5
# and v along y = 0.5, the lid at y = 1 moving at u = 1.
const GHIA100_Y = [0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531,
                   0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547]
const GHIA100_U = [0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
                   -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717]
const GHIA100_X = [0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 0.2344,
                   0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625]
const GHIA100_V = [-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533,
                   0.05454, 0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233]

# The cavity at Re 100 from rest, stepped until the velocity changes by less
# than 'steady' a unit time.
function cavitySteady(grid; cfl = 3.0, steady = 1.0e-6,
                      velocityCorrection = Oblique.CellGradient())
  Oblique.setBC!(grid, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
  for s in (:left, :right, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall())
  end
  problem = pisoProblem(mu = 0.01, convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                        velocityCorrection = velocityCorrection)
  integ = pisoRun(grid, problem; cfl = cfl,
                  scheme = directPISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true)))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  own  = Oblique.ownedCells(grid)
  prev = zeros(length(own), 2)
  while integ.step < 20_000
    prev .= integ.U[own, 1:2]
    Oblique.step!(integ)
    maximum(abs, integ.U[own, 1:2] .- prev) / integ.dt < steady && break
  end
  Oblique.sync!(integ)
  return integ
end

# Column 'col' at point x on a box of cells 'h' wide: the cell holding x, its
# value carried there with its least-squares gradient.
function boxSample(grid, U, col, x, h)
  G = zeros(grid.nCells, 2)
  Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), grid, view(U, :, col), Oblique.SerialExec();
            cells = Oblique.ownedMask(grid), neighbours = Oblique.realStateMask(grid))
  for c in Oblique.ownedCells(grid)
    xc = Oblique.cellCentroid(grid, c)
    all(abs(x[d] - xc[d]) <= h / 2 + 1e-12 for d = 1:2) || continue
    return U[c, col] + G[c, 1] * (x[1] - xc[1]) + G[c, 2] * (x[2] - xc[2])
  end
  error("no cell holds ", x)
end

# Steady at Re 100 on a 32^2 box, both centreline profiles lie within 0.006 of
# Ghia's (measured 0.0027 and 0.0039), whose own tables are good to a few
# thousandths there, and the flux leaves no cell anything.
@asfunction @testset "The lid-driven cavity at Re 100 against Ghia et al." begin
  grid  = Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0])
  integ = cavitySteady(grid)
  u = [boxSample(grid, integ.U, 1, (0.5, y), 1 / 32) for y in GHIA100_Y]
  v = [boxSample(grid, integ.U, 2, (x, 0.5), 1 / 32) for x in GHIA100_X]
  @test maximum(abs, u .- GHIA100_U) <= 0.006
  @test maximum(abs, v .- GHIA100_V) <= 0.006
  @test relativeDivergence(grid, integ.data.cache.flux) <= 1e-12
end

# Choi's correction makes the steady answer nearly independent of the step:
# between Courant numbers 0.5 and 4 the mean velocity differs by 1.7e-5 of the
# lid speed and, beyond 0.1 of the lid's corners, by 6.2e-4 at most. In the
# cell beside a corner, where the lid's velocity jumps and the pressure is
# singular, it differs by 8.3e-4 and does not converge with the mesh.
@asfunction @testset "The cavity's steady answer hardly depends on the step" begin
  a = cavitySteady(Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0]); cfl = 0.5)
  b = cavitySteady(Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0]); cfl = 4.0)
  own = Oblique.ownedCells(a.grid)
  d   = [hypot(a.U[c, 1] - b.U[c, 1], a.U[c, 2] - b.U[c, 2]) for c in own]
  x   = [Oblique.cellCentroid(a.grid, c) for c in own]
  far = [i for i in eachindex(d) if min(hypot(x[i][1], x[i][2] - 1), hypot(x[i][1] - 1, x[i][2] - 1)) > 0.1]
  @test b.step < a.step / 4
  @test sum(d) / length(d) <= 5e-5
  @test maximum(d[far]) <= 2e-3
  @test maximum(d) <= 2e-3
end

# ---------------------------------------------------------------------------
# Decomposed.

cavityProblem(convection, faceGradient; velocityCorrection = Oblique.CellGradient()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
              Oblique.PressureVelocityFV(convection = convection, faceGradient = faceGradient,
                                     velocityCorrection = velocityCorrection,
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# The cavity from rest on a grid or one rank's piece of it: the lid and the
# walls each rank's piece has.
function cavityRun(g, problem, scheme; checkHalo = true, callbacks = ())
  haskey(g.boundaryGroup, :top) && Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
  for s in (:left, :right, :bottom)
    haskey(g.boundaryGroup, s) && Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * g.nCells),
                   control = Oblique.StepControl(cfl = 1.0), checkHalo = checkHalo,
                   callbacks = callbacks)
  fill!(integ.U, 0.0)
  return integ
end

# Eight steps, synced at both ends; a decomposed run calls this in lockstep.
stepCavity!(integ) = (Oblique.sync!(integ); for _ = 1:8; Oblique.step!(integ); end; Oblique.sync!(integ); integ)

function cavitySerial(g, problem, scheme)
  integ = stepCavity!(cavityRun(g, problem, scheme))
  ref = Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c = 1:g.nCells if Oblique.isOwned(g, c))
  return ref, integ.t
end

function cavityDecomposed(grids, world, problem, scheme; checkHalo = true)
  integs = [cavityRun(g, problem, scheme; checkHalo = checkHalo) for g in grids]
  Oblique.lockstep(world) do r
    stepCavity!(integs[r])
  end
  return integs
end

cavityWorst(ref, grids, integs) =
  maximum(maximum(abs, integs[r].U[c, :] .- ref[Oblique.globalCellId(g, c)])
          for (r, g) in enumerate(grids) for c = 1:g.nCells if Oblique.isOwned(g, c))

# Decomposed, PISO reproduces serial bit for bit on every owned cell when both
# solves are Jacobi at a fixed sweep count, which has no reduction to regroup:
# on the box, a refined tree and a skewed unstructured grid, with upwind and
# with limited linear upwind, the corrected face gradient and its passes, and
# the reference cell one rank pins. BiCGStab agrees to its tolerance.
@asfunction @testset "Decomposed PISO reproduces serial" begin
  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  bicg   = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-12),
                    pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-12,
                                                  maxIter = 2000))
  N, x0, x1 = [12, 12], [0.0, 0.0], [1.0, 1.0]
  @testset "box, linear upwind, BDF2" begin
    problem = cavityProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.Uncorrected())
    bdf2 = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
    ref, tS = cavitySerial(Oblique.CartesianGrid(N, x0, x1), problem, bdf2)
    for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                       haloDepth = Oblique.haloDepth(problem, bdf2))
      grids, world = Oblique.loopbackGrids(dec)
      integs = cavityDecomposed(grids, world, problem, bdf2)
      @test cavityWorst(ref, grids, integs) == 0.0
      @test all(integ.t == tS for integ in integs)
    end
  end
  for (label, problem) in (("box, upwind", cavityProblem(Oblique.Upwind(), Oblique.Uncorrected())),
                           ("box, linear upwind", cavityProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                                                Oblique.Uncorrected())))
    @testset "$label" begin
      ref, tS = cavitySerial(Oblique.CartesianGrid(N, x0, x1), problem, jacobi)
      refB, _ = cavitySerial(Oblique.CartesianGrid(N, x0, x1), problem, bicg)
      for (nR, procs) in ((2, (2, 1)), (3, (1, 3)), (4, (2, 2)))
        dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                         haloDepth = Oblique.haloDepth(problem, jacobi))
        grids, world = Oblique.loopbackGrids(dec)
        integs = cavityDecomposed(grids, world, problem, jacobi)
        @test cavityWorst(ref, grids, integs) == 0.0
        @test all(integ.t == tS for integ in integs)
        grids, world = Oblique.loopbackGrids(dec)
        @test cavityWorst(refB, grids, cavityDecomposed(grids, world, problem, bicg)) <= 1e-10
      end
    end
  end

  problem = cavityProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.Corrected())
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                          refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  @testset "refined tree, corrected" begin
    ref, tS = cavitySerial(tree(), problem, jacobi)
    for nR in (2, 4)
      gg = tree()
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR);
                                             haloDepth = Oblique.haloDepth(problem, jacobi))
      integs = cavityDecomposed(grids, world, problem, jacobi)
      @test cavityWorst(ref, grids, integs) == 0.0
      @test all(integ.t == tS for integ in integs)
    end
  end
  symmetric = cavityProblem(Oblique.Central(), Oblique.Corrected();
                            velocityCorrection = Oblique.SymmetryPreserving())
  @testset "refined tree, symmetry-preserving" begin
    ref, tS = cavitySerial(tree(), symmetric, jacobi)
    for nR in (2, 4)
      gg = tree()
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR);
                                             haloDepth = Oblique.haloDepth(symmetric, jacobi))
      integs = cavityDecomposed(grids, world, symmetric, jacobi)
      @test cavityWorst(ref, grids, integs) == 0.0
      @test all(integ.t == tS for integ in integs)
    end
  end
  @testset "skewed unstructured, corrected" begin
    skewed() = (vc = zeros(11, 11, 2);
                for i = 1:11, j = 1:11
                  xi, eta = (i - 1) / 10, (j - 1) / 10
                  vc[i, j, 1] = xi + 0.05 * sin(pi * xi) * sin(2pi * eta)
                  vc[i, j, 2] = eta + 0.05 * sin(pi * eta) * sin(2pi * xi)
                end; Oblique.UnstructGrid(vc))
    ref, tS = cavitySerial(skewed(), problem, jacobi)
    for nR in (2, 3)
      gg = skewed()
      grids, world = Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, nR);
                                               haloDepth = Oblique.haloDepth(problem, jacobi))
      integs = cavityDecomposed(grids, world, problem, jacobi)
      @test cavityWorst(ref, grids, integs) == 0.0
      @test all(integ.t == tS for integ in integs)
    end
  end

  # A face reads the cell gradients on both sides under linear upwind and the
  # corrected face gradient, so the halo is two layers. One layer is refused
  # when the run is built, and with the refusal stepped around the answer
  # differs from serial.
  @testset "a halo one layer short" begin
    @test Oblique.haloDepth(problem, jacobi) == 2
    ref, _ = cavitySerial(Oblique.CartesianGrid(N, x0, x1), problem, jacobi)
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 4, procs = (2, 2), haloDepth = 1)
    grids, world = Oblique.loopbackGrids(dec)
    @test_throws ErrorException cavityRun(grids[1], problem, jacobi)
    grids, world = Oblique.loopbackGrids(dec)
    integs = cavityDecomposed(grids, world, problem, jacobi; checkHalo = false)
    @test cavityWorst(ref, grids, integs) > 0.0
  end
end

# A channel from an inflow to a stated pressure on a grid or one rank's piece:
# the conditions each piece has.
function channelRun(g, problem, scheme)
  haskey(g.boundaryGroup, :left)  && Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  haskey(g.boundaryGroup, :right) && Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom)
    haskey(g.boundaryGroup, s) && Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * g.nCells),
                   control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  return integ
end

# The faces where a condition states the pressure join an owned cell's fit
# alike on any rank count: decomposed across the outlet and along it, the
# channel reproduces serial bit for bit.
@asfunction @testset "Decomposed PISO reproduces serial beside a stated pressure" begin
  jacobi  = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  problem = cavityProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.Uncorrected())
  N, x0, x1 = [12, 12], [0.0, 0.0], [1.0, 1.0]
  serial = stepCavity!(channelRun(Oblique.CartesianGrid(N, x0, x1), problem, jacobi))
  g0  = serial.grid
  ref = Dict(Oblique.globalCellId(g0, c) => serial.U[c, :] for c = 1:g0.nCells if Oblique.isOwned(g0, c))
  for (nR, procs) in ((2, (2, 1)), (2, (1, 2)), (4, (2, 2)))
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                     haloDepth = Oblique.haloDepth(problem, jacobi))
    grids, world = Oblique.loopbackGrids(dec)
    integs = [channelRun(g, problem, jacobi) for g in grids]
    Oblique.lockstep(world) do r
      stepCavity!(integs[r])
    end
    @test cavityWorst(ref, grids, integs) == 0.0
  end
end

# ---------------------------------------------------------------------------
# Restart.

stepRun!(integ, n) = (Oblique.sync!(integ); for _ = 1:n; Oblique.step!(integ); end; Oblique.sync!(integ); integ)
restartBytes(dir, step) = read(joinpath(dir, "restart$(step).obq"))

# The flux on every face beside an owned cell, which is what a continuation
# reads; a face between two halo cells or two ghosts is read by nothing.
fluxBesideOwned(integ) =
  [integ.data.cache.flux[f] for f = 1:Oblique.nComputedFaces(integ.grid)
   if Oblique.isOwned(integ.grid, Oblique.LCell(integ.grid, f)) ||
      Oblique.isOwned(integ.grid, Oblique.RCell(integ.grid, f))]

function skewedCavityGrid()
  vc = zeros(11, 11, 2)
  for i = 1:11, j = 1:11
    xi, eta = (i - 1) / 10, (j - 1) / 10
    vc[i, j, 1] = xi + 0.05 * sin(pi * xi) * sin(2pi * eta)
    vc[i, j, 2] = eta + 0.05 * sin(pi * eta) * sin(2pi * xi)
  end
  return Oblique.UnstructGrid(vc)
end

refinedCavityTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                     refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)

# PISO writes its face flux into a restart file, each face named by its cells,
# and under BDF2 the previous level, so a run stopped, written, rebuilt, read
# and continued is the uninterrupted run bit for bit, and the file the
# continuation writes at the end is the uninterrupted run's byte for byte.
# Serially with the default solvers; across rank counts in both directions with
# Jacobi, whose decomposed run is serial's, where the shared file the ranks
# write is the serial file.
@asfunction @testset "A PISO run continues from a restart" begin
  dir     = mktempdir()
  problem = cavityProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.Corrected())
  jacobiOf(td) = Oblique.PISO(timeDerivative = td, momentumSolver = Oblique.Jacobi(nSweeps = 30),
                          pressureSolver = Oblique.Jacobi(nSweeps = 200))
  jacobi  = jacobiOf(Oblique.BackwardEuler())
  box()   = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  timeDerivatives = (Oblique.BackwardEuler(), Oblique.BDF2())

  for td in timeDerivatives, (name, gridOf) in (("box", box), ("refined tree", refinedCavityTree))
    tdName = string(nameof(typeof(td)))
    @testset "serially, $name, $tdName" begin
      d    = joinpath(dir, "serial-$tdName-" * name)
      full = stepRun!(cavityRun(gridOf(), problem, directPISO(timeDerivative = td)), 8)
      Oblique.writeRestart(full, joinpath(d, "full"))
      half = stepRun!(cavityRun(gridOf(), problem, directPISO(timeDerivative = td)), 4)
      path = Oblique.writeRestart(half, joinpath(d, "half"))
      @test Oblique.openRestartFile(f -> Oblique.hasSection(f, "cell.previousVelocity"), path) ==
            (td isa Oblique.BDF2)
      cont = cavityRun(gridOf(), problem, directPISO(timeDerivative = td))
      @test Oblique.readRestart!(cont, joinpath(d, "half"), 4) == (time = half.t, step = 4)
      @test fluxBesideOwned(cont) == fluxBesideOwned(half)
      stepRun!(cont, 4)
      Oblique.writeRestart(cont, joinpath(d, "cont"))
      @test cont.t == full.t
      @test cont.U == full.U
      @test fluxBesideOwned(cont) == fluxBesideOwned(full)
      @test restartBytes(joinpath(d, "cont"), 8) == restartBytes(joinpath(d, "full"), 8)
    end
  end

  depth = Oblique.haloDepth(problem, jacobi)
  decompositions =
    (("box", box, nR -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0],
                                                                      [1.0, 1.0]; nRanks = nR,
                                                                      haloDepth = depth))),
     ("refined tree", refinedCavityTree,
      nR -> (gg = refinedCavityTree();
             Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = depth))),
     ("skewed unstructured", skewedCavityGrid,
      nR -> (gg = skewedCavityGrid();
             Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, nR); haloDepth = depth))))
  for td in timeDerivatives, (name, gridOf, piecesOf) in decompositions
    tdName = string(nameof(typeof(td)))
    local jacobi = jacobiOf(td)
    @testset "across rank counts, $name, $tdName" begin
      d    = joinpath(dir, "ranks-$tdName-" * name)
      full = stepRun!(cavityRun(gridOf(), problem, jacobi), 8)
      Oblique.writeRestart(full, joinpath(d, "full"))
      half = stepRun!(cavityRun(gridOf(), problem, jacobi), 4)
      Oblique.writeRestart(half, joinpath(d, "serial"))

      # one file read on three ranks, which write one shared file at the end
      grids, world = piecesOf(3)
      integs = [cavityRun(g, problem, jacobi) for g in grids]
      Oblique.lockstep(world) do r
        Oblique.readRestart!(integs[r], joinpath(d, "serial"), 4)
        stepRun!(integs[r], 4)
        Oblique.writeRestart(integs[r], joinpath(d, "three"); shared = true)
      end
      @test restartBytes(joinpath(d, "three"), 8) == restartBytes(joinpath(d, "full"), 8)

      # two ranks' pieces read serially
      grids, world = piecesOf(2)
      integs = [cavityRun(g, problem, jacobi) for g in grids]
      Oblique.lockstep(world) do r
        stepRun!(integs[r], 4)
        Oblique.writeRestart(integs[r], joinpath(d, "two"))
      end
      @test length(Oblique.restartPieces(joinpath(d, "two"), 4)) == 2
      cont = cavityRun(gridOf(), problem, jacobi)
      Oblique.readRestart!(cont, joinpath(d, "two"), 4)
      stepRun!(cont, 4)
      Oblique.writeRestart(cont, joinpath(d, "cont"))
      @test cont.U == full.U
      @test restartBytes(joinpath(d, "cont"), 8) == restartBytes(joinpath(d, "full"), 8)
    end
  end

  # A face across a periodic seam is named by the cell inside it, whether the
  # cell across is a ghost (serially) or a halo cell (decomposed), so the two
  # files name the same faces. A decomposed periodic box reaches across the seam
  # through its halo even on one rank, and a fixed-sweep solve relaxes a ghost a
  # sweep behind a halo cell, so the decomposed runs are compared with each other.
  @testset "a periodic channel" begin
    N, x0, x1 = [12, 10], [0.0, 0.0], [2.0, 1.0]
    function channelRun(g)
      for (k, gr) in g.boundaryGroup
        gr.boundaryCondition isa Union{Oblique.Periodic, Oblique.Zerograd} ||
          Oblique.setBC!(g, k, Oblique.NoSlipWall())
      end
      integ = Oblique.init(problem, jacobi, g; ws = Oblique.Workspace(200 * g.nCells),
                       control = Oblique.StepControl(cfl = 0.8))
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 1] = sin(pi * x[2]) * (1 + 0.3 * cos(pi * x[1]))
        integ.U[c, 2] = 0.1 * sin(pi * x[1])
        integ.U[c, 3] = 0.0
      end
      return integ
    end
    serialGrid() = Oblique.CartesianGrid(N, x0, x1; periodic = (true, false))
    pieces(nR, procs) =
      Oblique.loopbackGrids(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                                   periodic = (true, false), haloDepth = depth))
    d = joinpath(dir, "periodic")

    full = stepRun!(channelRun(serialGrid()), 8)
    Oblique.writeRestart(full, joinpath(d, "full"))
    half = stepRun!(channelRun(serialGrid()), 4)
    Oblique.writeRestart(half, joinpath(d, "half"))
    cont = channelRun(serialGrid())
    Oblique.readRestart!(cont, joinpath(d, "half"), 4)
    stepRun!(cont, 4)
    Oblique.writeRestart(cont, joinpath(d, "cont"))
    @test cont.U == full.U
    @test restartBytes(joinpath(d, "cont"), 8) == restartBytes(joinpath(d, "full"), 8)

    grids, world = pieces(2, (2, 1))
    integs = [channelRun(g) for g in grids]
    Oblique.lockstep(world) do r
      stepRun!(integs[r], 4)
      Oblique.writeRestart(integs[r], joinpath(d, "two"))
      stepRun!(integs[r], 4)
      Oblique.writeRestart(integs[r], joinpath(d, "twoFull"); shared = true)
    end
    grids, world = pieces(3, (3, 1))
    integs = [channelRun(g) for g in grids]
    Oblique.lockstep(world) do r
      Oblique.readRestart!(integs[r], joinpath(d, "two"), 4)
      stepRun!(integs[r], 4)
      Oblique.writeRestart(integs[r], joinpath(d, "three"); shared = true)
    end
    @test restartBytes(joinpath(d, "three"), 8) == restartBytes(joinpath(d, "twoFull"), 8)

    keysOf(dirName) = Oblique.openRestartFile(Oblique.restartFaceKeys,
                                          joinpath(d, dirName, "restart8.obq"))
    @test keysOf("full") == keysOf("twoFull")
    @test count(k -> k[2] < 0, keysOf("full")) == 2 * N[1] + 2 * N[2]   # the edges, seams included
  end

  # Before the first step the flux is still a function of U: the file says so
  # and holds none, and its continuation builds it as the uninterrupted run did.
  # A file holding the solution alone is refused, naming the flux.
  @testset "a file from before the first step, and one without the flux" begin
    full = stepRun!(cavityRun(box(), problem, jacobi), 3)
    zero = cavityRun(box(), problem, jacobi)
    Oblique.sync!(zero)
    path = Oblique.writeRestart(zero, joinpath(dir, "zero"))
    Oblique.openRestartFile(path) do f
      @test Oblique.restartInfo(f, "state.faces") == ""
      @test !Oblique.hasSection(f, "face.key")
    end
    cont = cavityRun(box(), problem, jacobi)
    Oblique.readRestart!(cont, path)
    stepRun!(cont, 3)
    @test cont.U == full.U

    g    = box()
    bare = cavityRun(g, problem, jacobi)
    Oblique.sync!(bare)
    path = Oblique.writeRestartFile(joinpath(dir, "bare", "restart0.obq"), g, bare.U, 0.0, 0;
                                equation = bare)
    msg = try
      Oblique.readRestart!(cavityRun(box(), problem, jacobi), path)
      ""
    catch e
      sprint(showerror, e)
    end
    @test occursin("holds the solution alone", msg)
  end
end

# ---------------------------------------------------------------------------
# BDF2.

# The Taylor-Green vortex carried by a uniform stream on a periodic box: an
# exact solution whose field moves past the mesh, so its time derivative is the
# size of its convection. A standing vortex at this viscosity changes too slowly
# for a time error to show above the drift of the spatial error with the step.
const TRANSLATING = (u = 1.0, v = 0.5, nu = 0.01)

function translatingTaylorGreen(x, t)
  X, Y = x[1] - TRANSLATING.u * t, x[2] - TRANSLATING.v * t
  f = exp(-2 * TRANSLATING.nu * t)
  return (TRANSLATING.u + sin(X) * cos(Y) * f, TRANSLATING.v - cos(X) * sin(Y) * f,
          0.25 * (cos(2X) + cos(2Y)) * f^2)
end

# A run of it on an N^2 box, each step landing on the next of 'targets'.
function translatingRun(td, N, targets)
  grid = Oblique.CartesianGrid([N, N], [0.0, 0.0], [2pi, 2pi]; periodic = (true, true))
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0,
                                                       viscosity = TRANSLATING.nu),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  scheme = directPISO(timeDerivative = td,
                    momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-13))
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(200 * grid.nCells),
                   control = Oblique.StepControl(cfl = 1e6, endPolicy = Oblique.LandOnEnd()))
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] =
      translatingTaylorGreen(Oblique.cellCentroid(grid, c), 0.0)
  end
  Oblique.sync!(integ)
  for t in targets
    Oblique.step!(integ, t)
  end
  Oblique.sync!(integ)
  return integ
end

# BDF2 is second order in time and backward Euler first: on a fixed mesh the
# difference between runs at halved steps falls four times and twice, at a
# constant step and at steps alternating between 0.75 and 1.25 of it.
@asfunction @testset "BDF2 is second order in time" begin
  function order(td, pattern)
    runs = map((0.08, 0.04, 0.02)) do dt
      translatingRun(td, 32, cumsum([pattern[mod1(i, length(pattern))] * dt
                                     for i = 1:round(Int, 0.96 / dt)]))
    end
    owned = Oblique.ownedCells(runs[1].grid)
    d = [maximum(abs, runs[k].U[owned, 1:2] .- runs[k+1].U[owned, 1:2]) for k = 1:2]
    return log2(d[1] / d[2])
  end
  for pattern in ((1.0,), (0.75, 1.25))
    @test order(Oblique.BDF2(), pattern) > 1.9
    @test 0.85 < order(Oblique.BackwardEuler(), pattern) < 1.1
  end
end

# A BDF2 run's first step is backward Euler's, bit for bit, and its second is
# not. A step more than 1 + sqrt(2) times the one before has no level behind it
# either, and a warning says so; its first step does not. A uniform stream stays uniform to round-off: the weights on the three
# levels sum to zero only in exact arithmetic.
@asfunction @testset "BDF2 starts from backward Euler" begin
  @test translatingRun(Oblique.BDF2(), 16, [0.1]).U == translatingRun(Oblique.BackwardEuler(), 16, [0.1]).U
  integ = translatingRun(Oblique.BDF2(), 16, [0.1, 0.2])
  @test integ.U != translatingRun(Oblique.BackwardEuler(), 16, [0.1, 0.2]).U
  cache = integ.data.cache
  @test cache.previousStep == 0.1
  @test Oblique.extrapolationRatio(Oblique.BDF2(), cache, integ.grid, 0.1) == 1.0
  @test Oblique.extrapolationRatio(Oblique.BDF2(), cache, integ.grid, 0.24) ≈ 2.4
  @test (@test_logs (:warn, r"BDF2: this step is 2.5 times") Oblique.extrapolationRatio(
           Oblique.BDF2(), cache, integ.grid, 0.25)) === nothing
  @test (@test_logs Oblique.extrapolationRatio(Oblique.BackwardEuler(), cache, integ.grid, 0.1)) ===
        nothing

  # ...and a run says so when a step falls back.
  @test_logs (:warn, r"backward Euler") translatingRun(Oblique.BDF2(), 16, [0.05, 0.1, 0.25])
  @test_logs translatingRun(Oblique.BDF2(), 16, [0.05, 0.1, 0.2])

  grid = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  integ = pisoRun(grid, pisoProblem(); scheme = directPISO(timeDerivative = Oblique.BDF2()))
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.0, 0.5, 0.0
  end
  Oblique.sync!(integ)
  for _ = 1:10
    Oblique.step!(integ)
  end
  owned = Oblique.ownedCells(grid)
  @test maximum(abs, integ.U[owned, 1] .- 1.0) < 1e-14
  @test maximum(abs, integ.U[owned, 2] .- 0.5) < 1e-14
end

# ---------------------------------------------------------------------------
# Cut cells and the oblique slip wall.

const CUT_CYLINDER = Oblique.Sphere([0.7, 1.0], 0.2)

# A tree in a 2 x 2 box refined beside the body, without the body yet.
cutCylinderTree(level) =
  Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = level - 1, maxLevel = level,
                 refine = (x, l) -> abs(Oblique.signedDistance(CUT_CYLINDER, x, 0.0)) < 0.25)

# The cylinder in a channel: a uniform stream from the left, an outflow at the
# right, slip walls above and below and 'body' on the cylinder. Each condition
# goes on the groups a decomposed piece has.
function attachCylinderConditions!(grid, body)
  conditions = Dict(:left => Oblique.VelocityInlet(velocity = [1.0, 0.0]),
                    :right => Oblique.PressureOutlet(pressure = 0.0),
                    :top => Oblique.SlipWall(), :bottom => Oblique.SlipWall(), :body => body)
  for (name, bc) in conditions
    haskey(grid.boundaryGroup, name) && Oblique.setBC!(grid, name, bc)
  end
  return grid
end

function cutCylinderGrid(; level = 6, body = Oblique.NoSlipWall())
  grid = cutCylinderTree(level)
  Oblique.embedBoundary!(grid, CUT_CYLINDER; names = :body, redistribute = false)
  return attachCylinderConditions!(grid, body)
end

const CYLINDER_PROBLEM =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.02),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     faceGradient = Oblique.Corrected(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# The momentum preconditioned pointwise, which keeps a symmetric flow symmetric
# to round-off; the multigrid's aggregates follow the cells' identities, not the
# mirror, and keep it only to the solve's tolerance.
function cylinderRun(grid, scheme = directPISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(),
                                                                          norm = Oblique.ScaledMaxNorm()));
                     exec = Oblique.SerialExec(), checkHalo = true)
  integ = Oblique.init(CYLINDER_PROBLEM, scheme, grid; ws = Oblique.Workspace(200 * grid.nCells),
                   control = Oblique.StepControl(cfl = 1.0), exec = exec, checkHalo = checkHalo)
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.0, 0.0, 0.0
  end
  return integ
end

# PISO on a cut cylinder: the flux through the body is exactly zero, every
# cell's net outflow, the slivers' included, is at round-off of the largest
# face flux, the flow is symmetric about the cylinder's axis to round-off, and a
# slip body has less drag than a no-slip one. The wall face ties its cell to the
# no-slip ghost across 'gradientDistance', not across a sliver's vanishing
# distance, which left the momentum system beyond BiCGStab within a few steps.
@asfunction @testset "PISO on a cut cylinder" begin
  drag = Dict{String,Float64}()
  for (name, body) in (("no-slip", Oblique.NoSlipWall()), ("slip", Oblique.SlipWall()))
    @testset "$name" begin
      grid  = cutCylinderGrid(body = body)
      integ = cylinderRun(grid)
      Oblique.sync!(integ)
      Oblique.solve!(integ, 2.0)
      owned = Oblique.ownedCells(grid)
      phi   = integ.data.cache.flux
      nf    = Oblique.nComputedFaces(grid)
      @test all(isfinite, integ.U[owned, :])
      @test Oblique.cutReport(grid.cut).minFraction < 0.01
      @test all(phi[f] == 0.0 for f in grid.boundaryGroup[:body].bface if f <= nf)
      @test maximum(abs(Oblique.netOutflow(grid, c, phi)) for c in owned) <
            1e-13 * maximum(abs, phi)
      F = Oblique.surfaceLoads(integ, :body).force
      @test abs(F[2]) < 1e-10 * abs(F[1])
      drag[name] = F[1]

      op = integ.data.cache.momentum[1]
      walls = [f for f in grid.boundaryGroup[:body].bface if f <= nf && Oblique.isWallFace(grid, f)]
      @test all(op.weights[f] == Oblique.faceArea(grid, f) / Oblique.gradientDistance(grid, f)
                for f in walls)
    end
  end
  @test 0 < drag["slip"] < drag["no-slip"]
end

# A slip wall on an oblique face: its fill is the whole mirror 'u - 2 (u.n) n',
# and a ghost row with the coupling 'slipWallConstants!' adds holds for the
# filled ghost, to round-off. A uniform stream along a channel at 30 degrees, on
# an unstructured grid between slip walls, stays uniform; the components'
# relations alone would shear it at the walls.
@asfunction @testset "The slip wall on an oblique face" begin
  theta = pi / 6
  turn(x, y) = (cos(theta) * x - sin(theta) * y, sin(theta) * x + cos(theta) * y)
  vc = zeros(25, 9, 2)
  for i = 1:25, j = 1:9
    vc[i, j, 1], vc[i, j, 2] = turn(4.0 * (i - 1) / 24, (j - 1) / 8)
  end
  grid   = Oblique.UnstructGrid(vc)
  stream = turn(1.0, 0.0)
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [stream[1], stream[2]]))
  Oblique.setBC!(grid, :right, Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(grid, :top, Oblique.SlipWall())
  Oblique.setBC!(grid, :bottom, Oblique.SlipWall())
  integ = Oblique.init(CYLINDER_PROBLEM, directPISO(), grid; ws = Oblique.Workspace(200 * grid.nCells),
                   control = Oblique.StepControl(cfl = 1.0))
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = stream[1], stream[2], 0.0
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 2.0)
  owned = Oblique.ownedCells(grid)
  @test maximum(abs, integ.U[owned, 1] .- stream[1]) < 1e-13
  @test maximum(abs, integ.U[owned, 2] .- stream[2]) < 1e-13

  # The fill and the rows on a body, after a step has built the operators.
  grid  = cutCylinderGrid(level = 5, body = Oblique.SlipWall())
  integ = cylinderRun(grid)
  Oblique.sync!(integ)
  Oblique.step!(integ)
  Oblique.sync!(integ)
  U = integ.U
  group = grid.boundaryGroup[:body]
  nf = Oblique.nComputedFaces(grid)
  mirror = true
  for ib in group.ghostRep
    f, c, g = group.bface[ib], group.bcell[ib], group.gcell[ib]
    f <= nf || continue
    n  = Oblique.faceNormal(grid, f)
    un = U[c, 1] * n[1] + U[c, 2] * n[2]
    mirror &= all(U[g, k] == U[c, k] - 2 * n[k] * un for k = 1:2) && U[g, 3] == U[c, 3]
  end
  @test mirror

  cache = integ.data.cache
  rows  = cache.slipRows
  @test rows !== nothing
  single = [i for i in eachindex(rows.ghost) if rows.first[i+1] - rows.first[i] == 1]
  @test length(single) > 10
  for k = 1:2
    op  = cache.momentum[k]
    rhs = Oblique.slipWallConstants!(zeros(grid.nCells), op.rhs, rows, U, k, grid, Oblique.SerialExec())
    y   = zeros(grid.nCells)
    Oblique.applyOperator!(y, U[:, k], op, integ.data.ws)
    @test maximum(abs(y[rows.ghost[i]] - rhs[rows.ghost[i]]) for i in single) < 1e-14
  end
end

# 'surfaceLoads' gives the wall shear of plane Couette flow exactly, the
# profile being linear, and no force from a uniform pressure on a closed body.
@asfunction @testset "surfaceLoads of incompressible flow" begin
  mu   = 0.1
  grid = Oblique.CartesianGrid([4, 8], [0.0, 0.0], [2.0, 1.0]; periodic = (true, false))
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(grid, :top, Oblique.NoSlipWall(velocity = [1.5, 0.0]))
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = mu),
                        PISO_SPACE)
  integ = Oblique.init(problem, directPISO(), grid; ws = Oblique.Workspace(200 * grid.nCells),
                   control = Oblique.StepControl(cfl = 0.5))
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.5 * Oblique.cellCentroid(grid, c)[2], 0.0, 0.0
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.5)
  Fb = Oblique.surfaceLoads(integ, :bottom).force
  Ft = Oblique.surfaceLoads(integ, :top).force
  @test Fb[1] ≈ mu * 1.5 * 2.0 rtol = 1e-12
  @test Ft[1] ≈ -mu * 1.5 * 2.0 rtol = 1e-12
  @test abs(Fb[2]) < 1e-12 && abs(Ft[2]) < 1e-12

  grid  = cutCylinderGrid(level = 5)
  integ = cylinderRun(grid)
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 0.0, 0.0, 3.0
  end
  Oblique.sync!(integ)
  @test maximum(abs, Oblique.surfaceLoads(integ, :body).force) < 1e-13
end

# Decomposed, a cut cylinder is serial bit for bit with Jacobi at fixed sweeps,
# a no-slip and a slip body alike: the slip wall's coupling is a ghost row's
# constant on the rank owning its cell.
@asfunction @testset "A decomposed cut cylinder reproduces serial" begin
  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  depth  = Oblique.haloDepth(CYLINDER_PROBLEM, jacobi)
  for (name, body) in (("no-slip", Oblique.NoSlipWall()), ("slip", Oblique.SlipWall()))
    @testset "$name" begin
      serial = cylinderRun(cutCylinderGrid(level = 5, body = body), jacobi)
      stepRun!(serial, 6)
      ref = Dict(Oblique.domainCellId(serial.grid, c) => serial.U[c, :]
                 for c in Oblique.ownedCells(serial.grid))
      for nR in (2, 3)
        gg = cutCylinderTree(5)
        grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = depth)
        Oblique.lockstep(world) do r
          Oblique.embedBoundary!(grids[r], CUT_CYLINDER; names = :body, redistribute = false)
        end
        integs = [cylinderRun(attachCylinderConditions!(g, body), jacobi) for g in grids]
        Oblique.lockstep(world) do r
          stepRun!(integs[r], 6)
        end
        same = all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
                   for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
        @test same
        @test all(i.t == serial.t for i in integs)
      end
    end
  end
end

# On a cut mesh, with a slip body, every loop body of a step is admissible on a
# device, allocates nothing and widens no float in Float32, and the Float32 run
# follows the Float64 one.
@asfunction @testset "PISO on a cut mesh: admissible on a device, and in Float32" begin
  results = Dict{DataType,Vector{Float64}}()
  for T in (Float64, Float32)
    exec  = Oblique.CheckedExec()
    grid  = cutCylinderGrid(level = 5, body = Oblique.SlipWall())
    integ = Oblique.init(CYLINDER_PROBLEM,
                     directPISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(),
                                                            tol = 1e-6)),
                     grid; ws = Oblique.Workspace(200 * grid.nCells; T = T),
                     control = Oblique.StepControl(cfl = 1.0), exec = exec)
    for c = 1:grid.nCells
      integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.0, 0.0, 0.0
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.3)
    results[T] = Float64.(integ.U[Oblique.ownedCells(grid), 1])
    rep = exec.report
    @test Oblique.nKernels(rep) >= 20
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  @test maximum(abs, results[Float32] .- results[Float64]) < 1e-4
end

# A film of fluid between a face and the wall, beside a stagnation point where
# the body is tangent to a grid line: a cylinder of diameter 1 at (10, 16) on a
# 32-diameter tree at D/32, whose film cells hold 1.2% of their box. The
# pressure equation's coefficient is interpolated by the box centroids, so the
# film's tiny 'rAU' does not stand for its face: interpolated by where its
# value lives, the film's pressure reached -585 against -17 beside it within
# five steps, and the cell next to it a speed of 16.
@asfunction @testset "A film against the wall keeps its pressure" begin
  body  = Oblique.Sphere([10.0, 16.0], 0.5)
  refine(x, l) = abs(Oblique.signedDistance(body, x, 0.0)) < 4 * 32.0 / 2.0^l
  grid  = Oblique.OctreeGrid([0.0, 0.0], [32.0, 32.0]; level = 6, maxLevel = 10, refine = refine)
  Oblique.embedBoundary!(grid, body; names = :cylinder, redistribute = false)
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(grid, :right, Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(grid, :top, Oblique.SlipWall())
  Oblique.setBC!(grid, :bottom, Oblique.SlipWall())
  Oblique.setBC!(grid, :cylinder, Oblique.NoSlipWall())
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.05),
                        CYLINDER_PROBLEM.space)
  integ = Oblique.init(problem, directPISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true)),
                   grid; ws = Oblique.Workspace(200 * grid.nCells), control = Oblique.StepControl(cfl = 1.0))
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.0, 0.0, 0.0
  end
  Oblique.sync!(integ)
  for _ = 1:20
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  owned = Oblique.ownedCells(grid)
  films = [c for c in owned if 0 < Oblique.cellVolume(grid, c) < 0.02 * Oblique.cellVolumeUncut(grid, c)]
  @test !isempty(films)
  @test maximum(abs, integ.U[owned, 1:2]) < 2.0
  prange = maximum(integ.U[owned, 3]) - minimum(integ.U[owned, 3])
  @test prange < 5.0
end

# Cells on the volume floor, 1e-9 of their box: a half-space passing 1e-6 from
# a row of vertices of a level-4 tree leaves eleven such corners, under a lid.
# A direct pressure solve and BiCGStab measured in the scaled norm agree to
# 1.2e-5 of the lid's speed, which is what the floor rows' conditioning allows
# (their coefficients are 1e-5 of the rest; at 1e-13 the Krylov solve breaks
# down at 2.6e-12). The plain norm leaves the floor cells' pressure unconverged
# and, under a Gauss-Seidel preconditioner, the next momentum solve fails.
@asfunction @testset "Cells on the volume floor" begin
  body = Oblique.Halfspace([0.375 - 5e-7, 0.375 - 5e-7], [1.0, 1.0])
  function lid(pressureSolver)
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(grid, body; names = :wall, redistribute = false)
    Oblique.setBC!(grid, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
    for s in (:left, :right, :bottom, :wall)
      haskey(grid.boundaryGroup, s) && Oblique.setBC!(grid, s, Oblique.NoSlipWall())
    end
    problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                          CYLINDER_PROBLEM.space)
    integ = Oblique.init(problem, Oblique.PISO(pressureSolver = pressureSolver), grid;
                     ws = Oblique.Workspace(200 * grid.nCells), control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    Oblique.solve!(integ, 1.0)
    return integ
  end
  direct = lid(Oblique.DirectLU())
  scaled = lid(Oblique.BiCGStab(preconditioner = Oblique.GaussSeidel(nSweeps = 2, symmetric = true),
                            tol = 1e-10, maxIter = 4000, norm = Oblique.ScaledMaxNorm()))
  grid  = direct.grid
  owned = Oblique.ownedCells(grid)
  floor = [c for c in owned if 0 < Oblique.cellVolume(grid, c) <= 2e-9 * Oblique.cellVolumeUncut(grid, c)]
  @test length(floor) == 11
  @test direct.step == scaled.step
  @test maximum(abs, direct.U[owned, 1:2] .- scaled.U[owned, 1:2]) < 1e-4
  phi = scaled.data.cache.flux
  @test maximum(abs(Oblique.netOutflow(grid, c, phi)) for c in owned) < 1e-9 * maximum(abs, phi)
end

# A wide pressure solver carries the non-orthogonal correction in its matrix and
# solves a correction once, so it is the fixed point the passes approach: forty
# passes agree with it to round-off where one leaves the correction's lag, on a
# refined tree, a skewed unstructured grid and a cut cylinder, each step's flux
# divergence-free to round-off. The cylinder's two runs continue from one
# state: a first step's projection is the solver's own, and the two project
# alike only on a mesh whose corrections are zero. On a box, where every
# correction is exactly zero, the two routes are one bit for bit, and so they
# are under the uncorrected face gradient. A wide solver takes no extra pass.
@asfunction @testset "A wide pressure matrix: the passes' fixed point in one solve" begin
  wide(; kw...) = Oblique.PISO(pressureSolver = Oblique.DirectLU(wide = true); kw...)
  passes(k; kw...) = Oblique.PISO(pressureSolver = Oblique.DirectLU(), nonOrthogonalCorrectors = k; kw...)
  @test wide().nonOrthogonalCorrectors == 0
  @test_throws ErrorException wide(nonOrthogonalCorrectors = 1)

  worst(a, b) = (own = Oblique.ownedCells(a.grid);
                 maximum(abs, a.U[own, :] .- b.U[own, :]))
  divergence(integ) = (phi = integ.data.cache.flux;
                       maximum(abs(Oblique.netOutflow(integ.grid, c, phi))
                               for c in Oblique.ownedCells(integ.grid)) / maximum(abs, phi))
  corrected = cavityProblem(Oblique.LinearUpwind(Oblique.Unlimited()), Oblique.Corrected())
  function cavity(grid, problem, scheme)
    integ = cavityRun(grid, problem, scheme)
    Oblique.sync!(integ)
    for _ = 1:6; Oblique.step!(integ); end
    return integ
  end
  for (label, grid) in (("refined tree", refinedCavityTree), ("skewed unstructured", skewedCavityGrid))
    @testset "$label" begin
      w = cavity(grid(), corrected, wide())
      @test worst(w, cavity(grid(), corrected, passes(40))) <= 1e-9
      @test worst(w, cavity(grid(), corrected, passes(1))) >= 1e-6
      @test divergence(w) <= 1e-13
    end
  end

  @testset "cut cylinder" begin
    start = cylinderRun(cutCylinderGrid(), wide())
    Oblique.sync!(start)
    for _ = 1:2; Oblique.step!(start); end
    @test divergence(start) <= 1e-13
    dir = mktempdir()
    Oblique.writeRestart(start, dir)
    function continued(scheme)
      integ = cylinderRun(cutCylinderGrid(), scheme)
      redirect_stdout(devnull) do
        Oblique.readRestart!(integ, dir, start.step; checkEquation = false)
      end
      for _ = 1:2; Oblique.step!(integ); end
      return integ
    end
    w = continued(wide())
    @test worst(w, continued(passes(40))) <= 1e-9
    @test worst(w, continued(passes(1))) >= 1e-6
    @test divergence(w) <= 1e-13
    rm(dir; recursive = true)
  end

  @testset "a box, where the routes are one" begin
    box() = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
    @test cavity(box(), corrected, wide()).U == cavity(box(), corrected, passes(1)).U
    plain = cavityProblem(Oblique.LinearUpwind(Oblique.Unlimited()), Oblique.Uncorrected())
    @test cavity(box(), plain, wide()).U == cavity(box(), plain, passes(0)).U
  end
end

# ---------------------------------------------------------------------------
# Regrid.

# A band of half-width 'width' about 'x = speed t', folded into [0, pi], refined
# a level: as it crosses the box, each regrid prolongs some cells and restricts
# others.
struct IncMovingBand <: Oblique.RefinementCriterion
  speed :: Float64
  width :: Float64
end

function Oblique.refinementIndicator!(crit::IncMovingBand, ind, data, grid, run)
  xc = mod(crit.speed * run.t, pi)
  for c = 1:grid.nInteriorCells
    ind[c] = abs(Oblique.cellCentroid(grid, c)[1] - xc) < crit.width ? 1.0 : 0.0
  end
end

# The cavity on a tree that follows its flow, on Löhner's indicator of the
# horizontal velocity: every regrid refines some cells and coarsens others.
cavityAdaptation(interval) =
  Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, 1); epsilon = 0.01),
                 minLevel = 3, maxLevel = 5, refineAbove = 0.2, coarsenBelow = 0.05,
                 interval = interval)
adaptiveCavityTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)

# A regrid remaps the velocity, and the cache builds the flux on the new mesh
# from it as the first step does, interpolated and then projected. A uniform
# stream interpolates to a flux that leaves no cell anything, so it survives
# regrids exactly; Taylor and Green's vortex does not, and the projection takes
# its divergence to round-off before the next step.
@asfunction @testset "PISO through a regrid: a uniform stream exactly, the flux projected" begin
  band = Oblique.FunctionCriterion((x, l) -> abs(x[1] - 0.5) < 0.2 ? 1.0 : 0.0)
  ad   = Oblique.Adaptation(criterion = band, minLevel = 3, maxLevel = 5, refineAbove = 0.5,
                        coarsenBelow = 0.1, interval = 2)
  for fg in (Oblique.Uncorrected(), Oblique.Corrected()), td in (Oblique.BackwardEuler(), Oblique.BDF2())
    grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
    for s in (:left, :right, :top, :bottom)
      Oblique.setBC!(grid, s, Oblique.VelocityInlet(velocity = [1.0, 0.5]))
    end
    problem = pisoProblem(mu = 0.01, convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                          faceGradient = fg)
    integ = Oblique.init(problem, directPISO(timeDerivative = td), grid;
                     ws = Oblique.Workspace(400 * grid.nCells), control = Oblique.StepControl(cfl = 0.8),
                     callbacks = (Oblique.Regrid(ad),))
    fill!(integ.U, 0.0)
    integ.U[:, 1] .= 1.0
    integ.U[:, 2] .= 0.5
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.3)
    own = Oblique.ownedCells(grid)
    @test Oblique.levelHistogram(grid)[4] > 0 && Oblique.levelHistogram(grid)[6] > 0
    @test all(integ.U[c, 1] == 1.0 && integ.U[c, 2] == 0.5 && integ.U[c, 3] == 0.0 for c in own)
  end

  grid  = Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = 4, maxLevel = 5)
  integ = taylorGreenRun(grid; T = 0.1, convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                         faceGradient = Oblique.Corrected())
  ad = Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x, l) -> x[1] < pi / 2 ? 1.0 : 0.0),
                      minLevel = 3, maxLevel = 5, refineAbove = 0.5, coarsenBelow = 0.1)
  r = Oblique.regrid!(integ, ad)
  @test r.changed && r.nRefined > 0 && r.nCoarsened > 0
  phi = integ.data.cache.flux
  vf  = zeros(Oblique.nComputedFaces(grid))
  Oblique.velocityFlux!(vf, grid, integ.U, integ.problem.physics, Oblique.SerialExec())
  @test length(phi) == Oblique.nComputedFaces(grid)
  @test relativeDivergence(grid, vf) > 1e-3                   # 1.6e-2 measured
  @test relativeDivergence(grid, phi) < 1e-13                 # 2.7e-15
  Oblique.solve!(integ, 0.2)
  @test relativeDivergence(grid, integ.data.cache.flux) < 1e-13
end

# Taylor and Green's vortex on a tree whose refined band crosses the box: the
# answer is as close as a static tree's with the band in one place, and the
# flux stays divergence-free through every regrid. A step after a regrid is
# backward Euler's under BDF2 too, which costs nothing visible here, where the
# space error is far above the time error.
@asfunction @testset "Taylor-Green on an adaptive tree" begin
  nu = 0.05
  problem = pisoProblem(mu = nu, convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                        faceGradient = Oblique.Corrected())
  function vortexOn(grid; criterion = nothing, interval = 3)
    for s in (:left, :right, :top, :bottom)
      Oblique.setBC!(grid, s, Oblique.SlipWall())
    end
    adaptation(n) = Oblique.Adaptation(criterion = criterion, minLevel = 4, maxLevel = 5,
                                   refineAbove = 0.5, coarsenBelow = 0.1, interval = n)
    meshes = Set{UInt}()
    seen   = Oblique.Callback(Oblique.EveryStep(1), (integ, n) -> push!(meshes, objectid(integ.grid.mesh)))
    callbacks = criterion === nothing ? () : (Oblique.Regrid(adaptation(interval)), seen)
    integ = Oblique.init(problem, directPISO(timeDerivative = Oblique.BDF2()), grid;
                     ws = Oblique.Workspace(400 * 4^5), callbacks = callbacks,
                     control = Oblique.StepControl(cfl = 100.0, maxStep = 0.01,
                                               endPolicy = Oblique.LandOnEnd()))
    taylorGreen!(integ, grid)
    if criterion !== nothing
      Oblique.regrid!(integ, adaptation(1))
      taylorGreen!(integ, grid)
    end
    Oblique.solve!(integ, 1.0)
    own   = Oblique.ownedCells(grid)
    decay = exp(-2 * nu * integ.t)
    e = [abs(integ.U[c, 1] - sin(Oblique.cellCentroid(grid, c)[1]) *
                             cos(Oblique.cellCentroid(grid, c)[2]) * decay) for c in own]
    v = [Oblique.cellVolume(grid, c) for c in own]
    return (mean = sum(e .* v) / sum(v), meshes = length(meshes),
            divergence = relativeDivergence(grid, integ.data.cache.flux))
  end
  static = vortexOn(Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = 4, maxLevel = 5,
                                   refine = (x, l) -> 1.0 < x[1] < 2.0))
  for interval in (3, 10)
    moving = vortexOn(Oblique.OctreeGrid([0.0, 0.0], [pi, pi]; level = 4, maxLevel = 5);
                      criterion = IncMovingBand(2.0, 0.5), interval = interval)
    @test moving.meshes > 5
    @test moving.mean < static.mean       # 3.66e-3 and 4.29e-3 against 4.59e-3
    @test moving.divergence < 1e-13
  end
end

# A regridding run decomposed is the serial run bit for bit with Jacobi at a
# fixed sweep count: the regrid's decision and the flux built after it.
@asfunction @testset "A regridding PISO run decomposed reproduces serial" begin
  problem = cavityProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.Corrected())
  for td in (Oblique.BackwardEuler(), Oblique.BDF2())
    scheme = Oblique.PISO(timeDerivative = td, momentumSolver = Oblique.Jacobi(nSweeps = 30),
                      pressureSolver = Oblique.Jacobi(nSweeps = 200))
    callbacks() = (Oblique.Regrid(cavityAdaptation(2)),)
    serial = stepRun!(cavityRun(adaptiveCavityTree(), problem, scheme; callbacks = callbacks()), 12)
    ref = Dict(Oblique.globalCellId(serial.grid, c) => serial.U[c, :] for c in Oblique.ownedCells(serial.grid))
    @test length(ref) != 4^4
    for nR in (2, 3)
      gg = adaptiveCavityTree()
      grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR);
                                             haloDepth = Oblique.haloDepth(problem, scheme))
      integs = [cavityRun(g, problem, scheme; callbacks = callbacks()) for g in grids]
      Oblique.lockstep(world) do r
        stepRun!(integs[r], 12)
      end
      @test sum(length(Oblique.ownedCells(g)) for g in grids) == length(ref)
      @test cavityWorst(ref, grids, integs) == 0.0
      @test all(integ.t == serial.t for integ in integs)
    end
  end
end

# A regridding run stopped and continued from a restart is the uninterrupted
# run bit for bit: from a file written just after a regrid, which holds the
# flux built on the new mesh and no previous level, and from one written
# between regrids, which holds both.
@asfunction @testset "A regridding PISO run continues from a restart" begin
  dir     = mktempdir()
  problem = cavityProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.Corrected())
  scheme  = directPISO(timeDerivative = Oblique.BDF2())
  callbacks(d) = (Oblique.Regrid(cavityAdaptation(4)), Oblique.Restart(d; interval = 2))
  full = cavityRun(adaptiveCavityTree(), problem, scheme; callbacks = callbacks(joinpath(dir, "full")))
  stepRun!(full, 12)
  hasPrevious(n) = Oblique.openRestartFile(f -> Oblique.hasSection(f, "cell.previousVelocity"),
                                       joinpath(dir, "full", "restart$n.obq"))
  @test !hasPrevious(4) && hasPrevious(6)
  for n in (4, 6)
    d    = joinpath(dir, "cont$n")
    cont = cavityRun(Oblique.restartGrid(joinpath(dir, "full"), n), problem, scheme;
                     callbacks = callbacks(d))
    @test Oblique.readRestart!(cont, joinpath(dir, "full"), n).step == n
    stepRun!(cont, 12 - n)
    @test cont.t == full.t
    @test cont.U == full.U
    @test restartBytes(d, 12) == restartBytes(joinpath(dir, "full"), 12)
  end
end

# ---------------------------------------------------------------------------
# Passive scalars.

# The cavity carrying a dye, a disk of ones in zeros below the lid.
dyeProblem(scalarConvection; kappa = 0.0, faceGradient = Oblique.Uncorrected()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                             passiveScalars = 1, diffusivity = kappa),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     scalarConvection = scalarConvection,
                                     faceGradient = faceGradient,
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

function dyeCavityRun(g, problem, scheme; callbacks = (), checkHalo = true)
  integ = cavityRun(g, problem, scheme; callbacks = callbacks, checkHalo = checkHalo)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
  end
  return integ
end

dyeTotal(integ) =
  sum(integ.U[c, 4] * Oblique.cellVolume(integ.grid, c) for c in Oblique.ownedCells(integ.grid))
dyeRange(integ) = extrema(integ.U[c, 4] for c in Oblique.ownedCells(integ.grid))

# Implicit upwind convection is an M-matrix with the time term on its diagonal,
# so a scalar it carries stays within its bounds, to the solver's tolerance; so,
# here, does linear upwind with Barth and Jespersen's limiter. Unlimited, the
# linear face value overshoots.
@asfunction @testset "A passive scalar stays within its bounds" begin
  box() = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
  for (convection, td) in ((Oblique.Upwind(), Oblique.BackwardEuler()), (Oblique.Upwind(), Oblique.BDF2()),
                           (Oblique.Upwind(form = Oblique.Conservative()), Oblique.BackwardEuler()),
                           (Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.BDF2()))
    integ = stepRun!(dyeCavityRun(box(), dyeProblem(convection),
                                  directPISO(timeDerivative = td)), 40)
    lo, hi = dyeRange(integ)
    @test lo >= -1e-10 && hi <= 1 + 1e-10
    @test hi > 0.5
  end
  integ = stepRun!(dyeCavityRun(box(), dyeProblem(Oblique.LinearUpwind(Oblique.Unlimited())),
                                directPISO()), 40)
  lo, hi = dyeRange(integ)
  @test hi > 1.01 && lo < -0.01                 # 8.6% and 5.6% at 32^2, 60 steps
end

# The conservative form's convective fluxes telescope, so the total changes only
# through the boundary, to round-off: in a closed cavity not at all, and in a
# channel by what its faces carry each step. The advective form keeps it to the
# pressure solve's divergence, here a BiCGStab at 1e-8. The momentum solve,
# which the scalars share, is exact.
@asfunction @testset "A passive scalar's total changes only through the boundary" begin
  exact = Oblique.PISO(momentumSolver = Oblique.DirectLU(),
                   pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-8,
                                                 maxIter = 5000))
  drift = Dict{String,Float64}()
  for form in (Oblique.Advective(), Oblique.Conservative()), kappa in (0.0, 0.01)
    problem = dyeProblem(Oblique.LinearUpwind(Oblique.BarthJespersen(), form = form); kappa = kappa)
    integ = dyeCavityRun(Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]), problem, exact)
    Oblique.sync!(integ)
    m0 = dyeTotal(integ)
    stepRun!(integ, 40)
    drift[string(nameof(typeof(form)), kappa)] = abs(dyeTotal(integ) - m0) / m0
  end
  @test drift["Conservative0.0"] < 1e-13 && drift["Conservative0.01"] < 1e-13   # 3e-15, 6e-15
  @test drift["Advective0.0"] < 1e-8 && drift["Advective0.01"] < 1e-8           # 7e-10

  parabola(x) = (4.0 * x[2] * (1.0 - x[2]), 0.0)
  g = Oblique.CartesianGrid([24, 12], [0.0, 0.0], [2.0, 1.0])
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = parabola, Z = [1.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom)
    Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  integ = Oblique.init(dyeProblem(Oblique.Upwind(form = Oblique.Conservative())), exact, g;
                   ws = Oblique.Workspace(300 * g.nCells), control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    integ.U[c, 1] = parabola(Oblique.cellCentroid(g, c))[1]
  end
  Oblique.sync!(integ)
  worst = 0.0
  for _ = 1:30
    m0 = dyeTotal(integ)
    stepRun!(integ, 1)
    flux, out = integ.data.cache.flux, 0.0
    for name in (:left, :right), ib = 1:g.boundaryGroup[name].nf
      gr = g.boundaryGroup[name]
      f, c, gh = gr.bface[ib], gr.bcell[ib], gr.gcell[ib]
      phi = Oblique.LCell(g, f) == c ? flux[f] : -flux[f]
      out += phi * (phi >= 0 ? integ.U[c, 4] : (integ.U[c, 4] + integ.U[gh, 4]) / 2)
    end
    worst = max(worst, abs(dyeTotal(integ) - m0 + integ.dt * out))
  end
  @test dyeTotal(integ) > 0.5
  @test worst < 1e-13                                                         # 1.9e-15
end

# A sine mode carried by a uniform stream across a periodic box and diffusing,
# against the exact solution: upwind first order, linear upwind under BDF2
# second, limited or not; and on a fixed mesh BDF2 second order in time.
const DYE_STREAM = (1.0, 0.5)
const DYE_KAPPA  = 0.01
dyeExact(x, t) = sin(2pi * (x[1] - DYE_STREAM[1] * t)) * sin(2pi * (x[2] - DYE_STREAM[2] * t)) *
                 exp(-8pi^2 * DYE_KAPPA * t)

function dyeStreamRun(N, convection, td; cfl = 0.5, maxStep = Inf, T = 0.5)
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                       passiveScalars = 1,
                                                       diffusivity = DYE_KAPPA),
                        Oblique.PressureVelocityFV(scalarConvection = convection,
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = Oblique.CartesianGrid([N, N], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  scheme = directPISO(timeDerivative = td,
                    momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-13))
  integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(300 * g.nCells),
                   control = Oblique.StepControl(cfl = cfl, maxStep = maxStep,
                                             endPolicy = Oblique.LandOnEnd()))
  for c = 1:g.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = DYE_STREAM[1], DYE_STREAM[2], 0.0
    integ.U[c, 4] = dyeExact(Oblique.cellCentroid(g, c), 0.0)
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, T)
  own = Oblique.ownedCells(g)
  return integ, sum(abs(integ.U[c, 4] - dyeExact(Oblique.cellCentroid(g, c), integ.t)) for c in own) /
                length(own)
end

@asfunction @testset "A scalar profile against the exact one" begin
  order(convection, td) = (e = [dyeStreamRun(N, convection, td)[2] for N in (16, 32, 64)];
                           log2.(e[1:2] ./ e[2:3]))
  @test order(Oblique.Upwind(), Oblique.BackwardEuler())[2] > 0.7                    # 0.59, 0.76
  @test all(order(Oblique.LinearUpwind(Oblique.Unlimited()), Oblique.BDF2()) .> 2.0)     # 2.42, 2.22
  @test all(order(Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.BDF2()) .> 2.0) # 2.56, 2.26

  # The time error on a fixed mesh, the differences of runs at halved steps.
  z = [dyeStreamRun(32, Oblique.LinearUpwind(Oblique.Unlimited()), Oblique.BDF2(); cfl = 1e6,
                    maxStep = 0.02 / 2^k, T = 0.2)[1].U[:, 4] for k = 0:2]
  d = [maximum(abs, z[k + 1] .- z[k]) for k = 1:2]
  @test d[1] / d[2] > 3.6                                                     # 3.90 at T = 0.5
end

# Decomposed, a run with a dye is the serial one bit for bit with Jacobi, the
# scalar's deferred correction and diffusive correction read on both sides of a
# face like the momentum's; threaded likewise ('execution.jl').
@asfunction @testset "A dye decomposed reproduces serial" begin
  jacobi = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  problem = dyeProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()); kappa = 0.01,
                       faceGradient = Oblique.Corrected())
  dyeSerial(g) = (integ = stepRun!(dyeCavityRun(g, problem, jacobi), 8);
                  (Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c in Oblique.ownedCells(g)), integ.t))
  N = [12, 12]
  ref, tS = dyeSerial(Oblique.CartesianGrid(N, [0.0, 0.0], [1.0, 1.0]))
  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    dec = Oblique.CartesianDecomposition(N, [0.0, 0.0], [1.0, 1.0]; nRanks = nR, procs = procs,
                                     haloDepth = Oblique.haloDepth(problem, jacobi))
    grids, world = Oblique.loopbackGrids(dec)
    integs = [dyeCavityRun(g, problem, jacobi) for g in grids]
    Oblique.lockstep(world) do r
      stepRun!(integs[r], 8)
    end
    @test cavityWorst(ref, grids, integs) == 0.0
    @test all(integ.t == tS for integ in integs)
  end
  ref, tS = dyeSerial(refinedCavityTree())
  gg = refinedCavityTree()
  grids, world = Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, 3);
                                         haloDepth = Oblique.haloDepth(problem, jacobi))
  integs = [dyeCavityRun(g, problem, jacobi) for g in grids]
  Oblique.lockstep(world) do r
    stepRun!(integs[r], 8)
  end
  @test cavityWorst(ref, grids, integs) == 0.0
end

# BDF2's previous level holds the scalars and their explicit part, so a run with
# a dye stopped, written, read and continued is the uninterrupted run bit for
# bit, serially and across rank counts, and its last file is that run's.
@asfunction @testset "A run with a dye continues from a restart" begin
  dir     = mktempdir()
  problem = dyeProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()); kappa = 0.01,
                       faceGradient = Oblique.Corrected())
  box()   = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  for (name, scheme) in (("default", directPISO(timeDerivative = Oblique.BDF2())),
                         ("Jacobi", Oblique.PISO(timeDerivative = Oblique.BDF2(),
                                             momentumSolver = Oblique.Jacobi(nSweeps = 30),
                                             pressureSolver = Oblique.Jacobi(nSweeps = 200))))
    d    = joinpath(dir, name)
    full = stepRun!(dyeCavityRun(box(), problem, scheme), 8)
    Oblique.writeRestart(full, joinpath(d, "full"))
    half = stepRun!(dyeCavityRun(box(), problem, scheme), 4)
    path = Oblique.writeRestart(half, joinpath(d, "half"))
    @test Oblique.openRestartFile(f -> Oblique.hasSection(f, "cell.previousScalars") &&
                                   Oblique.hasSection(f, "cell.previousScalarSource"), path)
    cont = dyeCavityRun(box(), problem, scheme)
    Oblique.readRestart!(cont, joinpath(d, "half"), 4)
    stepRun!(cont, 4)
    Oblique.writeRestart(cont, joinpath(d, "cont"))
    @test cont.U == full.U
    @test restartBytes(joinpath(d, "cont"), 8) == restartBytes(joinpath(d, "full"), 8)
    name == "Jacobi" || continue

    # the serial file read on three ranks, which write one shared file
    dec = Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0]; nRanks = 3,
                                     haloDepth = Oblique.haloDepth(problem, scheme))
    grids, world = Oblique.loopbackGrids(dec)
    integs = [dyeCavityRun(g, problem, scheme) for g in grids]
    Oblique.lockstep(world) do r
      Oblique.readRestart!(integs[r], joinpath(d, "half"), 4)
      stepRun!(integs[r], 4)
      Oblique.writeRestart(integs[r], joinpath(d, "three"); shared = true)
    end
    @test restartBytes(joinpath(d, "three"), 8) == restartBytes(joinpath(d, "full"), 8)
  end
end

# Through a regrid the scalar is remapped with the velocity: the restriction and
# the prolongation conserve it and Barth and Jespersen's limiter keeps it within
# its bounds, so with the conservative form and exact solves the total holds to
# round-off and the dye to [0, 1].
@asfunction @testset "A dye through a regrid" begin
  exact   = directPISO(momentumSolver = Oblique.DirectLU())
  problem = dyeProblem(Oblique.Upwind(form = Oblique.Conservative()))
  integ   = dyeCavityRun(adaptiveCavityTree(), problem, exact;
                         callbacks = (Oblique.Regrid(cavityAdaptation(2)),))
  Oblique.sync!(integ)
  m0 = dyeTotal(integ)
  stepRun!(integ, 12)
  @test integ.grid.nInteriorCells != 4^4
  @test abs(dyeTotal(integ) - m0) < 1e-13 * m0
  lo, hi = dyeRange(integ)
  @test lo >= -1e-12 && hi <= 1 + 1e-12
end

# A dye carried in from the inlet past a cut cylinder, on cut cells whose small
# volumes an implicit upwind solve takes without redistribution.
@asfunction @testset "A dye past a cut cylinder" begin
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.02,
                                                       passiveScalars = 1, diffusivity = 0.002),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               scalarConvection = Oblique.Upwind(),
                                               faceGradient = Oblique.Corrected(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  grid = cutCylinderTree(6)
  Oblique.embedBoundary!(grid, CUT_CYLINDER; names = :body, redistribute = false)
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [1.0]))
  Oblique.setBC!(grid, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom, :body)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  integ = Oblique.init(problem, directPISO(), grid; ws = Oblique.Workspace(300 * grid.nCells),
                   control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  integ.U[:, 1] .= 1.0
  Oblique.sync!(integ)
  Oblique.solve!(integ, 1.0)
  lo, hi = dyeRange(integ)
  @test lo >= -1e-10 && hi <= 1 + 1e-10
  @test hi > 0.99                                       # the dye has arrived
  @test relativeDivergence(grid, integ.data.cache.flux) < 1e-13
end

# What a scalar's definition refuses: a negative diffusivity, one per scalar
# that does not match their count, and an inflow that does not state them all,
# which the first fill of its ghosts finds.
@asfunction @testset "Passive scalars refused by name" begin
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0,
                                                             viscosity = 0.1, passiveScalars = 1,
                                                             diffusivity = -1.0)
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0,
                                                             viscosity = 0.1, passiveScalars = 2,
                                                             diffusivity = [0.1])
  physics = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.1,
                                           passiveScalars = 2, diffusivity = [0.1, 0.2])
  @test physics.diffusivity == [0.1, 0.2]
  grid = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  Oblique.setBC!(grid, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [1.0]))
  Oblique.setBC!(grid, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall())
  end
  integ = pisoRun(grid, Oblique.Problem(physics, PISO_SPACE))
  @test_throws ErrorException Oblique.sync!(integ)          # the inlet states one of two
end

# A run with a dye under CheckedExec: every body admissible, allocating nothing
# and widening nothing in Float32, and a Float32 run following the Float64 one.
@asfunction @testset "A dye under PISO: admissible on a device, and in Float32" begin
  results = Dict{DataType,Vector{Float64}}()
  for T in (Float64, Float32)
    exec  = Oblique.CheckedExec()
    problem = dyeProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()); kappa = 0.01,
                         faceGradient = Oblique.Corrected())
    scheme = directPISO(timeDerivative = Oblique.BDF2(),
                      momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-6))
    g = refinedCavityTree()
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
    for s in (:left, :right, :bottom)
      Oblique.setBC!(g, s, Oblique.NoSlipWall())
    end
    integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(300 * g.nCells; T = T), exec = exec,
                     control = Oblique.StepControl(cfl = 1.0))
    U = zeros(size(integ.U)...)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
    end
    copyto!(integ.U, U)
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.2)
    results[T] = Float64.(integ.U[Oblique.ownedCells(g), 4])
    rep = exec.report
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  @test maximum(abs, results[Float32] .- results[Float64]) < 1e-4
end

# ---------------------------------------------------------------------------
# Temperature and Boussinesq buoyancy.

# A square cavity in the thermal diffusivity's units, 'alpha = L = dT = 1',
# 'nu = Pr' and 'g beta = Ra Pr', whose one scalar is the temperature.
const HEATED_PR = 0.71
heatedProblem(Ra; faceGradient = Oblique.Uncorrected(),
              convection = Oblique.LinearUpwind(Oblique.Unlimited()),
              velocityCorrection = Oblique.FaceReconstruction()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = HEATED_PR,
                                             passiveScalars = 1, diffusivity = 1.0,
                                             buoyancy = Oblique.Boussinesq(beta = 1.0, Tref = 0.5,
                                                                       gravity = [0.0, -Ra * HEATED_PR])),
              Oblique.PressureVelocityFV(convection = convection, faceGradient = faceGradient,
                                     velocityCorrection = velocityCorrection,
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

speedOf(integ) = maximum(hypot(integ.U[c, 1], integ.U[c, 2]) for c in Oblique.ownedCells(integ.grid))

# Heated from above and cooled from below, the temperature linear between them:
# at rest, with 'p_rgh' the discrete hydrostatic '-g beta y^2/2' where asked.
function stratifiedRun(g, scheme; faceGradient = Oblique.Uncorrected(), hydrostatic = true,
                       velocityCorrection = Oblique.FaceReconstruction())
  gb = 1e5 * HEATED_PR
  Oblique.setBC!(g, :top, Oblique.NoSlipWall(temperature = 1.0))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 0.0))
  for s in (:left, :right)
    Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  integ = Oblique.init(heatedProblem(1e5; faceGradient = faceGradient,
                                 velocityCorrection = velocityCorrection), scheme, g;
                   ws = Oblique.Workspace(300 * g.nCells),
                   control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-3))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    y = Oblique.valueLocation(g, c)[2]
    integ.U[c, 4] = y
    hydrostatic && (integ.U[c, 3] = -gb * y^2 / 2)
  end
  return integ
end

# The buoyancy is a face flux of '-rho (g.x) grad b' formed as the pressure's
# face gradient is, against which 'p_rgh' balances face by face, and the cell
# velocity takes its correction from the faces: so a stratified fluid at rest
# stays there to round-off on the box, under either time derivative, and a
# start from zero pressure settles to it. On a refined tree the pressure's
# non-orthogonal correction reads a least-squares gradient of a quadratic,
# which is not exact at a coarse-fine face; the motion falls with refinement.
@asfunction @testset "A stably stratified fluid at rest stays at rest" begin
  box() = Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0])
  for td in (Oblique.BackwardEuler(), Oblique.BDF2())
    integ = stepRun!(stratifiedRun(box(), directPISO(timeDerivative = td)), 50)
    @test speedOf(integ) < 1e-9                    # 1.1e-12, the free-fall speed 266
  end
  integ = stepRun!(stratifiedRun(box(), directPISO(); hydrostatic = false), 200)
  @test speedOf(integ) < 1e-5                      # 9.6e-7 at t = 0.2
  tree(L) = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = L, maxLevel = L + 1,
                           refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  s = [speedOf(stepRun!(stratifiedRun(tree(L), directPISO(); faceGradient = Oblique.Corrected()), 20))
       for L = 4:5]
  @test s[2] < s[1] / 4                            # 0.036, 0.0065, then 0.0012
end

# The faces' reconstruction also corrects a flow with no body force: a uniform
# stream exactly, and the cavity at Re 100 near Ghia's profiles. At 32^2 it is
# 0.0042 and 0.0062 from them against the cell gradient's 0.0027 and 0.0039;
# at 64^2 the two are alike, 0.0042 and 0.0091 against 0.0049 and 0.0086, where
# Ghia's table is itself good to a few thousandths.
@asfunction @testset "The velocity reconstructed from the faces" begin
  problem = pisoProblem(rho = 1.2, mu = 0.01, convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                        faceGradient = Oblique.Corrected(), velocityCorrection = Oblique.FaceReconstruction())
  grid  = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.2, 1.0]; periodic = (true, true))
  integ = pisoRun(grid, problem; cfl = 0.8)
  fill!(integ.U, 0.0)
  integ.U[:, 1] .= 1.3
  integ.U[:, 2] .= -0.4
  Oblique.sync!(integ)
  U0 = copy(integ.U)
  Oblique.solve!(integ, 0.5)
  own = Oblique.ownedCells(grid)
  @test integ.U[own, :] == U0[own, :]

  grid  = Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0])
  integ = cavitySteady(grid; velocityCorrection = Oblique.FaceReconstruction())
  u = [boxSample(grid, integ.U, 1, (0.5, y), 1 / 32) for y in GHIA100_Y]
  v = [boxSample(grid, integ.U, 2, (x, 0.5), 1 / 32) for x in GHIA100_X]
  @test maximum(abs, u .- GHIA100_U) <= 0.006
  @test maximum(abs, v .- GHIA100_V) <= 0.007
  @test relativeDivergence(grid, integ.data.cache.flux) <= 1e-12
end

# de Vahl Davis's square cavity, the left wall hot and the right cold, the others
# adiabatic, marched until the temperature changes by less than 1e-4 per unit
# time: the mean Nusselt number at the hot wall within 1% of his 1.118 and 2.243.
function heatedCavity(N, Ra)
  g = Oblique.CartesianGrid([N, N], [0.0, 0.0], [1.0, 1.0])
  Oblique.setBC!(g, :left, Oblique.NoSlipWall(temperature = 1.0))
  Oblique.setBC!(g, :right, Oblique.NoSlipWall(temperature = 0.0))
  for s in (:top, :bottom)
    Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  integ = Oblique.init(heatedProblem(Ra),
                   directPISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true)), g;
                   ws = Oblique.Workspace(300 * g.nCells),
                   control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-2))
  fill!(integ.U, 0.0)
  for c = 1:g.nCells
    integ.U[c, 4] = 1.0 - Oblique.cellCentroid(g, c)[1]
  end
  Oblique.sync!(integ)
  own = Oblique.ownedCells(g)
  while integ.t < 3.0
    T0, t0 = integ.U[own, 4], integ.t
    Oblique.solve!(integ, integ.t + 0.02)
    maximum(abs, integ.U[own, 4] .- T0) / (integ.t - t0) < 1e-4 && break
  end
  return integ
end

hotWallNusselt(integ) = (g = integ.grid; gr = g.boundaryGroup[:left];
                         sum(Oblique.faceArea(g, gr.bface[i]) *
                             (integ.U[gr.gcell[i], 4] - integ.U[gr.bcell[i], 4]) /
                             Oblique.faceDistance(g, gr.bface[i]) for i = 1:gr.nf))

@asfunction @testset "The heated cavity against de Vahl Davis" begin
  nu3 = hotWallNusselt(heatedCavity(32, 1e3))
  nu4 = hotWallNusselt(heatedCavity(64, 1e4))
  @test abs(nu3 / 1.118 - 1) < 0.01                 # 1.1193
  @test abs(nu4 / 2.243 - 1) < 0.01                 # 2.2496
end

# What the buoyancy model states and refuses: the temperature's column, the
# signature naming the model and the faces' reconstruction, the pressure a
# 'p_rgh' stands for; the pressure's cell gradient with a body force, a gravity
# of the wrong length, a temperature the flow does not carry, and a wall
# temperature in a flow with none, which the first fill of its ghosts finds.
@asfunction @testset "The Boussinesq model, and what it refuses" begin
  problem = heatedProblem(1e4)
  @test Oblique.layout(problem.physics).iT == 4
  @test Oblique.layout(problem.physics).iP == 3
  @test isbits(problem)
  sig = Oblique.equationSignature(problem, nothing, Float64, 2)
  @test occursin("; buoyancy Boussinesq, temperature 1; ", sig)
  @test occursin("; velocityCorrection FaceReconstruction; ", sig)
  b = problem.physics.buoyancy
  @test Oblique.pressureOf(b, 2.0, 1.0, 0.7, Oblique.SmallVec(0.3, 0.5)) ==
        2.0 - 1.0 * (0.7 - 0.5) * (-1e4 * HEATED_PR * 0.5)
  @test Oblique.withFloatType(Float32, problem).physics.buoyancy.gravity isa Oblique.SmallVec{2,Float32}

  grid = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.NoSlipWall())
  end
  cellGradient = Oblique.Problem(problem.physics,
                             Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  @test_throws ErrorException pisoRun(grid, cellGradient)
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0,
                                  viscosity = 0.1, passiveScalars = 1,
                                  buoyancy = Oblique.Boussinesq(beta = 1.0, Tref = 0.0,
                                                            gravity = [0.0, 0.0, -9.81]))
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0,
                                  viscosity = 0.1, passiveScalars = 1,
                                  buoyancy = Oblique.Boussinesq(beta = 1.0, Tref = 0.0,
                                                            gravity = [0.0, -9.81], temperature = 2))
  Oblique.setBC!(grid, :left, Oblique.NoSlipWall(temperature = 1.0))
  integ = pisoRun(grid, pisoProblem())
  @test_throws ErrorException Oblique.sync!(integ)
end

# Decomposed, a buoyant run is the serial one bit for bit with Jacobi, the force's
# face flux read on both sides of each face; under BDF2 the previous level holds
# that flux, and a run stopped, written, read and continued is the uninterrupted
# one bit for bit, serially and on three ranks reading the serial file.
@asfunction @testset "A buoyant run decomposed and continued" begin
  dir     = mktempdir()
  problem = heatedProblem(1e4)
  jacobi  = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                     pressureSolver = Oblique.Jacobi(nSweeps = 200))
  function heated(g)
    for (name, bc) in (:left => Oblique.NoSlipWall(temperature = 1.0),
                       :right => Oblique.NoSlipWall(temperature = 0.0),
                       :top => Oblique.NoSlipWall(), :bottom => Oblique.NoSlipWall())
      haskey(g.boundaryGroup, name) && Oblique.setBC!(g, name, bc)
    end
    integ = Oblique.init(problem, jacobi, g; ws = Oblique.Workspace(300 * g.nCells),
                     control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-3))
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      integ.U[c, 4] = 1.0 - Oblique.cellCentroid(g, c)[1]
    end
    return integ
  end
  N   = [16, 16]
  box() = Oblique.CartesianGrid(N, [0.0, 0.0], [1.0, 1.0])
  full = stepRun!(heated(box()), 8)
  Oblique.writeRestart(full, joinpath(dir, "full"))
  ref = Dict(Oblique.globalCellId(full.grid, c) => full.U[c, :] for c in Oblique.ownedCells(full.grid))
  @test speedOf(full) > 1.0

  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    dec = Oblique.CartesianDecomposition(N, [0.0, 0.0], [1.0, 1.0]; nRanks = nR, procs = procs,
                                     haloDepth = Oblique.haloDepth(problem, jacobi))
    grids, world = Oblique.loopbackGrids(dec)
    integs = [heated(g) for g in grids]
    Oblique.lockstep(world) do r
      stepRun!(integs[r], 8)
    end
    @test cavityWorst(ref, grids, integs) == 0.0
  end

  half = stepRun!(heated(box()), 4)
  path = Oblique.writeRestart(half, joinpath(dir, "half"))
  @test Oblique.openRestartFile(f -> Oblique.hasSection(f, "face.previousBuoyancy"), path)
  cont = heated(box())
  Oblique.readRestart!(cont, joinpath(dir, "half"), 4)
  stepRun!(cont, 4)
  @test cont.U == full.U
  dec = Oblique.CartesianDecomposition(N, [0.0, 0.0], [1.0, 1.0]; nRanks = 3,
                                   haloDepth = Oblique.haloDepth(problem, jacobi))
  grids, world = Oblique.loopbackGrids(dec)
  integs = [heated(g) for g in grids]
  Oblique.lockstep(world) do r
    Oblique.readRestart!(integs[r], joinpath(dir, "half"), 4)
    stepRun!(integs[r], 4)
    Oblique.writeRestart(integs[r], joinpath(dir, "three"); shared = true)
  end
  @test restartBytes(joinpath(dir, "three"), 8) == restartBytes(joinpath(dir, "full"), 8)
end

# A buoyant run under CheckedExec, on a refined tree with the corrected face
# gradient and BDF2: every body admissible, allocating nothing and widening
# nothing in Float32, and a Float32 run following the Float64 one.
@asfunction @testset "A buoyant run: admissible on a device, and in Float32" begin
  results = Dict{DataType,Vector{Float64}}()
  for T in (Float64, Float32)
    exec = Oblique.CheckedExec()
    g = refinedCavityTree()
    Oblique.setBC!(g, :left, Oblique.NoSlipWall(temperature = 1.0))
    Oblique.setBC!(g, :right, Oblique.NoSlipWall(temperature = 0.0))
    for s in (:top, :bottom)
      Oblique.setBC!(g, s, Oblique.NoSlipWall())
    end
    scheme = Oblique.PISO(timeDerivative = Oblique.BDF2(),
                      momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-6),
                      pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-6,
                                                    maxIter = 2000))
    integ = Oblique.init(heatedProblem(1e4; faceGradient = Oblique.Corrected()), scheme, g;
                     ws = Oblique.Workspace(300 * g.nCells; T = T), exec = exec,
                     control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-3))
    U = zeros(size(integ.U)...)
    for c = 1:g.nCells
      U[c, 4] = 1.0 - Oblique.cellCentroid(g, c)[1]
    end
    copyto!(integ.U, U)
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.01)
    results[T] = Float64.(integ.U[Oblique.ownedCells(g), 2])
    rep = exec.report
    @test isempty(rep.captures)
    @test isempty(rep.dispatch)
    @test isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  @test maximum(abs, results[Float32] .- results[Float64]) < 1e-3 * maximum(abs, results[Float64])
end

# ---------------------------------------------------------------------------
# Meshes OpenFOAM made.

# PISO with both solves direct: what two meshes of the same cells compare with,
# as an iterative solve's sums would run in each mesh's own order.
directBoth() = Oblique.PISO(pressureSolver = Oblique.DirectLU(), momentumSolver = Oblique.DirectLU())

# The largest difference between two runs of the same cells on two meshes,
# cells matched by 'key', against each column's largest value.
function sameCellsDifference(a, b, key)
  bCell = Dict(key(b.grid, c) => c for c in Oblique.ownedCells(b.grid))
  return maximum(abs(a.U[c, k] - b.U[bCell[key(a.grid, c)], k]) / maximum(abs.(b.U[:, k]))
                 for c in Oblique.ownedCells(a.grid), k = 1:size(b.U, 2))
end

# A uniform stream through cyclic patches, 2D and 3D, is kept to round-off: the
# faces of a cell OpenFOAM made close to round-off, not exactly as the box's do.
# On the unit square made periodic both ways, a translating Taylor-Green vortex
# is to round-off the doubly periodic box's as one rank of its decomposition,
# each step landing on the same time: both reach across their periodic sides
# through a halo, the corners included. The serial box's ghosts leave out the
# cell across a corner, which moves its corner cells' gradients.
@asfunction @testset "PISO across cyclic patches" begin
  for problem in (pisoProblem(rho = 1.2, mu = 0.01),
                  pisoProblem(rho = 1.2, mu = 0.01, convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                              faceGradient = Oblique.Corrected()))
    for (name, velocity) in (("cyclic2D", (1.3, -0.4)), ("cyclicCube4", (1.3, -0.4, 0.7)))
      grid = Oblique.readPolyMesh(foamFixture(name))
      D    = grid.dim
      p3   = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = D, density = 1.2, viscosity = 0.01),
                         problem.space)
      integ = pisoRun(grid, p3; scheme = Oblique.PISO(), cfl = 0.8)
      fill!(integ.U, 0.0)
      for d = 1:D
        integ.U[:, d] .= velocity[d]
      end
      Oblique.sync!(integ)
      U0 = copy(integ.U)
      Oblique.solve!(integ, 0.3)
      own = Oblique.ownedCells(grid)
      @test integ.step > 5
      @test maximum(abs, integ.U[own, :] .- U0[own, :]) <= 1.0e-13
    end
  end

  tg(x) = (1.0 + sin(2pi * x[1]) * cos(2pi * x[2]), 0.5 - cos(2pi * x[1]) * sin(2pi * x[2]),
           0.25 * (cos(4pi * x[1]) + cos(4pi * x[2])))
  function vortex(grid, problem; scheme = directBoth())
    integ = pisoRun(grid, problem; scheme = scheme, cfl = 100.0, maxStep = 0.01)
    for c = 1:grid.nCells
      integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = tg(Oblique.cellCentroid(grid, c))
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.2)
    return integ
  end
  key(g, c) = Tuple(round.(Int, 48 .* Oblique.cellCentroid(g, c)))     # (6i - 3, 8j - 4)
  jacobi = Oblique.PISO(pressureSolver = Oblique.Jacobi(nSweeps = 300), momentumSolver = Oblique.Jacobi(nSweeps = 40))
  for problem in (pisoProblem(mu = 0.01),
                  pisoProblem(mu = 0.01, convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                              faceGradient = Oblique.Corrected()))
    foam = vortex(Oblique.readPolyMesh(foamFixture("cyclic2D")), problem)
    box  = vortex(Oblique.partitionedGrid(Oblique.CartesianDecomposition([8, 6], [0.0, 0.0], [1.0, 1.0];
                                        nRanks = 1, periodic = (true, true), haloDepth = 2), 0),
                  problem)
    @test foam.t == box.t == 0.2
    @test sameCellsDifference(foam, box, key) <= 1.0e-13

    # decomposed, the serial run bit for bit, with Jacobi at a fixed sweep count
    one = vortex(Oblique.readPolyMesh(foamFixture("cyclic2D")), problem; scheme = jacobi)
    ref = Dict(Oblique.domainCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
    for nR in (2, 4)
      gg = Oblique.readPolyMesh(foamFixture("cyclic2D"))
      grids, world = Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, nR); haloDepth = 2)
      integs = Vector{Any}(undef, nR)
      Oblique.lockstep(world) do r
        integs[r] = vortex(grids[r], problem; scheme = jacobi)
      end
      @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
                for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
    end
  end
end

# The lid-driven cavity of OpenFOAM's tutorial, its blockMesh read, is the box
# of the same cells to round-off: the walls' ghosts, their distances and the
# stencils beside them are the box's.
@asfunction @testset "The cavity on OpenFOAM's blockMesh is the box's" begin
  function cavity(grid, lid, walls, problem)
    Oblique.setBC!(grid, lid, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
    foreach(w -> Oblique.setBC!(grid, w, Oblique.NoSlipWall()), walls)
    integ = pisoRun(grid, problem; scheme = directBoth(), cfl = 100.0, maxStep = 0.002)
    fill!(integ.U, 0.0)
    Oblique.sync!(integ)
    for _ = 1:40
      Oblique.step!(integ)
    end
    return integ
  end
  key(g, c) = Tuple(round.(Int, 400 .* Oblique.cellCentroid(g, c)))    # (2i - 1, 2j - 1)
  for problem in (pisoProblem(mu = 1.0e-3),
                  pisoProblem(mu = 1.0e-3, convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                              faceGradient = Oblique.Corrected()))
    foam = cavity(Oblique.readPolyMesh(foamFixture("cavity2D")), :movingWall, (:fixedWalls,), problem)
    box  = cavity(Oblique.CartesianGrid([20, 20], [0.0, 0.0], [0.1, 0.1]), :top, (:left, :right, :bottom),
                  problem)
    @test foam.t == box.t
    @test sameCellsDifference(foam, box, key) <= 1.0e-12
  end
end

# On polyhedra skewed throughout, the unit cube's dual in two refinements, the
# corrected face gradient converges at second order: Taylor-Green between slip
# walls, and Kovasznay's flow held by its own velocity on every side. The
# finest of the three, 'dualCube16', is too slow for the suite; there the
# uncorrected gradient falls behind.
@asfunction @testset "Taylor-Green and Kovasznay at second order on polyhedra" begin
  lu = Oblique.LinearUpwind(Oblique.Unlimited())
  problem3(mu) = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = mu),
                             Oblique.PressureVelocityFV(convection = lu, faceGradient = Oblique.Corrected(),
                                                    gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  nu = 0.01
  vortex(x, t) = (sin(pi * x[1]) * cos(pi * x[2]) * exp(-2nu * pi^2 * t),
                  -cos(pi * x[1]) * sin(pi * x[2]) * exp(-2nu * pi^2 * t), 0.0,
                  0.25 * (cos(2pi * x[1]) + cos(2pi * x[2])) * exp(-4nu * pi^2 * t))
  kovasznay3(x) = (kovasznayVelocity(x)..., 0.0)
  # the velocity's volume-weighted mean error, and the cell size
  function meanError(grid, integ, exact)
    own = Oblique.ownedCells(grid)
    e = [maximum(abs(integ.U[c, k] - exact(Oblique.cellCentroid(grid, c))[k]) for k = 1:3) for c in own]
    v = [Oblique.cellVolume(grid, c) for c in own]
    return sum(e .* v) / sum(v), grid.nInteriorCells^(-1 / 3)
  end
  function taylorGreen3(name)
    grid = Oblique.readPolyMesh(foamFixture(name))
    Oblique.setBC!(grid, :walls, Oblique.SlipWall())
    integ = pisoRun(grid, problem3(nu); cfl = 100.0, maxStep = 0.0025)
    for c = 1:grid.nCells
      integ.U[c, :] .= vortex(Oblique.cellCentroid(grid, c), 0.0)
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.25)
    return meanError(grid, integ, x -> vortex(x, integ.t))
  end
  function kovasznay3D(name)
    grid = Oblique.readPolyMesh(foamFixture(name))
    Oblique.setBC!(grid, :walls, Oblique.VelocityInlet(velocity = kovasznay3))
    integ = pisoRun(grid, problem3(1 / KOVASZNAY_RE); cfl = 1.0)
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      integ.U[c, 1:3] .= kovasznay3(x)
      integ.U[c, 4] = kovasznayPressure(x)
    end
    Oblique.sync!(integ)
    for _ = 1:300
      Oblique.step!(integ)
    end
    return meanError(grid, integ, kovasznay3)
  end
  order(coarse, fine) = log(coarse[1] / fine[1]) / log(coarse[2] / fine[2])
  @test order(taylorGreen3("dualCube4"), taylorGreen3("dualCube8")) >= 1.9
  @test order(kovasznay3D("dualCube4"), kovasznay3D("dualCube8")) >= 2.0
end

# Central convection's matrix takes the two cells' mean at every face, a
# condition's included, with no explicit part, so the convective term's
# kinetic-energy rate is exactly what crosses the boundary less what the flux's
# divergence leaves, as the central scheme's is: sum_c V x_c C_c =
# sum_b phi_out x_c x_g / 2 - sum_c x_c^2 D_c / 2, 'D' each cell's net outflow.
# Upwind's falls short of it by its dissipation.
@asfunction @testset "Central convection moves no kinetic energy" begin
  for (label, grid) in operatorGrids()
    physics = incompressible(2; passiveScalars = 0)
    ws      = Oblique.Workspace(20 * grid.nCells, T = Float64)
    flux    = rotationFlux(grid)
    D       = netOutflow(grid, flux)
    x       = cellField(grid)
    own     = Oblique.ownedCells(grid)
    gs      = Oblique.LeastSquares(Oblique.WideNeighbours())
    function keRate(convection)
      op = Oblique.ConvectionDiffusionOperator(physics, Oblique.SerialExec(), grid, 1; rho = 1.2,
                                           gamma = 0.0, sigma = 1.0, flux = flux,
                                           faceValue = Oblique.matrixFaceValue(convection))
      y = zeros(grid.nCells)
      Oblique.applyOperator!(y, x, op, ws)
      S = zeros(grid.nCells, 1)
      Oblique.convectionSource!(S, convection, gs, grid, reshape(copy(x), :, 1), flux, 1.2, ws,
                            Oblique.SerialExec())
      return sum(Oblique.cellVolume(grid, c) * x[c] * (y[c] - x[c] - S[c, 1]) for c in own)
    end
    boundary = 0.0
    for f = 1:Oblique.nComputedFaces(grid)
      cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
      if Oblique.conditionGhost(grid, cR) && Oblique.isOwned(grid, cL)
        boundary += 1.2 * flux[f] * x[cL] * x[cR] / 2
      elseif Oblique.conditionGhost(grid, cL) && Oblique.isOwned(grid, cR)
        boundary -= 1.2 * flux[f] * x[cR] * x[cL] / 2
      end
    end
    central = boundary - 1.2 * sum(x[c]^2 * D[c] for c in own) / 2
    scale   = 1.2 * sum(abs(flux[f]) * x[Oblique.LCell(grid, f)]^2 for f = 1:Oblique.nComputedFaces(grid))
    @testset "$label" begin
      @test abs(keRate(Oblique.Central()) - central) <= 1e-13 * scale
      @test keRate(Oblique.Upwind()) - central >= 1e-3 * scale
    end
  end
end

# Central convection is second order on the box, as linear upwind is, and its
# Taylor-Green error at 32^2 is below linear upwind's; Kovasznay's flow
# converges at second order on the box, a refined tree and a skewed grid.
@asfunction @testset "Central: Taylor-Green and Kovasznay at second order" begin
  box(n) = Oblique.CartesianGrid([n, n], [0.0, 0.0], [pi, pi])
  for form in (Oblique.Advective(), Oblique.Conservative())
    inf16, l16 = taylorGreenNorms(box(16); convection = Oblique.Central(form = form))
    inf32, l32 = taylorGreenNorms(box(32); convection = Oblique.Central(form = form))
    @test log2(inf16 / inf32) >= 1.9
    @test log2(l16 / l32) >= 1.9
  end
  meshes = (("box", n -> Oblique.CartesianGrid([n, 4n ÷ 3], [-0.5, -0.5], [1.0, 1.5]), (12, 24)),
            ("refined octree", l -> Oblique.OctreeGrid([-0.5, -0.5], [1.0, 1.5]; level = l,
                                                   maxLevel = l + 1, refine = (x, lv) -> x[1] < 0.0),
             (3, 4)),
            ("skewed unstructured", n -> skewedKovasznayGrid(n, 4n ÷ 3), (12, 24)))
  for (label, build, sizes) in meshes
    @testset "Kovasznay, $label" begin
      coarse = kovasznayNorms(build(sizes[1]), Oblique.Central(), Oblique.Corrected())
      fine   = kovasznayNorms(build(sizes[2]), Oblique.Central(), Oblique.Corrected())
      @test log2(coarse[2] / fine[2]) >= 1.9
    end
  end
end

# ---------------------------------------------------------------------------
# The symmetry-preserving coupling (Trias et al. 2014). Its transpose does on the
# cells the work a face field does on the faces wherever each face is orthogonal
# to the lines from its cells, refined or graded, and reproduces a uniform field
# on any mesh.
@asfunction @testset "The symmetry-preserving coupling's transpose" begin
  graded = Oblique.UnstructGrid(Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0],
                                          [Oblique.MeshBlock((1, 2, 3, 4), (10, 8);
                                                         grading = (3.0, 0.5))]))
  orthogonal = (("box", Oblique.CartesianGrid([7, 5], [0.0, 0.0], [1.0, 0.8])),
                ("refined octree", Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 2, maxLevel = 4,
                                                  refine = (x, l) -> x[1] < 0.3 && x[2] < 0.4)),
                ("graded block mesh", graded))
  wave(x) = (sin(3x[1] + 1) + x[2], cos(2x[2]) - x[1]^2)
  for (label, grid) in orthogonal
    nc, nf = grid.nCells, Oblique.nComputedFaces(grid)
    U = zeros(nc, 2)
    for c = 1:nc
      U[c, 1], U[c, 2] = wave(Oblique.cellCentroid(grid, c))
    end
    q = [sin(7f) * Oblique.faceArea(grid, f) for f = 1:nf]
    V = zeros(nc, 2)
    Oblique.faceTranspose!(V, q, nothing, grid, Oblique.SerialExec())
    own   = Oblique.ownedCells(grid)
    cells = sum(Oblique.cellVolume(grid, c) * (U[c, 1] * V[c, 1] + U[c, 2] * V[c, 2]) for c in own)
    faces = 0.0
    for f = 1:nf
      cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
      n, xf  = Oblique.faceNormal(grid, f), Oblique.faceCentroid(grid, f)
      s(c)   = abs(sum((xf[k] - Oblique.valueLocation(grid, c)[k]) * n[k] for k = 1:2))
      d = Oblique.conditionGhost(grid, cL) ? s(cR) :
          Oblique.conditionGhost(grid, cR) ? s(cL) : s(cL) + s(cR)
      faces += d * q[f] * Oblique.faceFluxOf(grid, f, U, 1, Oblique.shareWeight) / Oblique.faceArea(grid, f)
    end
    @testset "$label" begin
      @test abs(cells - faces) <= 1e-13 * sum(abs, q)
    end
  end
  for (label, grid) in (("box", Oblique.CartesianGrid([7, 5], [0.0, 0.0], [1.0, 0.8])),
                        ("skewed unstructured", skewedKovasznayGrid(8, 10)))
    w = (0.7, -1.3)
    q = [(w[1] * Oblique.faceNormal(grid, f)[1] + w[2] * Oblique.faceNormal(grid, f)[2]) *
         Oblique.faceArea(grid, f) for f = 1:Oblique.nComputedFaces(grid)]
    V = zeros(grid.nCells, 2)
    Oblique.faceTranspose!(V, q, nothing, grid, Oblique.SerialExec())
    own = Oblique.ownedCells(grid)
    @testset "a uniform field, $label" begin
      @test maximum(abs(V[c, 1] - w[1]) + abs(V[c, 2] - w[2]) for c in own) <= 1e-12
    end
  end
end

# Taylor and Green's vortex, inviscid, a steady solution of Euler's equations on
# a doubly periodic box of side 2 pi, under 'Central' and BDF2: the share of its
# kinetic energy lost by t = 10. Under the symmetry-preserving coupling it is the
# step times what the compact pressure Laplacian holds beyond the wide one,
# 1.99e-2 and 1.12e-2 at Courant numbers 0.5 and 0.25 on 32^2 (2.53e-3 and
# 3.16e-4 at 64^2 and 128^2 at 0.5); under Choi's correction 8.52e-2 at both, the
# face flux carried from step to step beside the cell velocity.
function inviscidTaylorGreenLoss(N, courant, velocityCorrection)
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.0),
                        Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                               velocityCorrection = velocityCorrection,
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  scheme = directPISO(timeDerivative = Oblique.BDF2())
  dec  = Oblique.CartesianDecomposition([N, N], [0.0, 0.0], [2pi, 2pi]; nRanks = 1,
                                    haloDepth = Oblique.haloDepth(problem, scheme),
                                    periodic = (true, true))
  grid = Oblique.partitionedGrid(dec, 0)
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(150 * grid.nFaces),
                   control = Oblique.StepControl(cfl = courant, endPolicy = Oblique.LandOnEnd()))
  for c = 1:grid.nCells
    x, y = Oblique.cellCentroid(grid, c)
    integ.U[c, 1], integ.U[c, 2] = sin(x) * cos(y), -cos(x) * sin(y)
    integ.U[c, 3] = (cos(2x) + cos(2y)) / 4
  end
  Oblique.sync!(integ)
  own = Oblique.ownedCells(grid)
  kinetic() = sum(integ.U[c, 1]^2 + integ.U[c, 2]^2 for c in own)
  k0 = kinetic()
  Oblique.solve!(integ, 10.0)
  return 1 - kinetic() / k0
end

@asfunction @testset "The symmetry-preserving coupling: the kinetic energy falls with the step" begin
  coarse = inviscidTaylorGreenLoss(32, 0.5, Oblique.SymmetryPreserving())
  fine   = inviscidTaylorGreenLoss(32, 0.25, Oblique.SymmetryPreserving())
  choi   = inviscidTaylorGreenLoss(32, 0.5, Oblique.CellGradient())
  @test 0 < fine < 0.6 * coarse
  @test coarse < 0.3 * choi
end

# What PISO holds under its other corrections it holds under this one: a
# checkerboard pressure gone in one step, a uniform stream exactly, Taylor-Green
# and Kovasznay at second order, the cavity at Re 100 near Ghia's profiles, and
# a stratified fluid at rest. Its Taylor-Green error is far below the cell
# gradient's: 2.8e-4 and 7.2e-5 at 8^2 and 16^2 against 1.9e-2 and 2.8e-3, and
# by 32^2 at backward Euler's time error, about 1e-5 at this step. Its cavity is
# the faces' reconstruction's, 0.0061 from Ghia in v at 32^2.
@asfunction @testset "The symmetry-preserving coupling keeps PISO's properties" begin
  sym  = Oblique.SymmetryPreserving()
  grid = Oblique.CartesianGrid([10, 10], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  integ = pisoRun(grid, pisoProblem(rho = 1.2, mu = 0.01, velocityCorrection = sym); maxStep = 0.01)
  fill!(integ.U, 0.0)
  for c in Oblique.ownedCells(grid)
    x = Oblique.cellCentroid(grid, c)
    integ.U[c, 3] = iseven(floor(Int, 10 * x[1]) + floor(Int, 10 * x[2])) ? 1.0 : -1.0
  end
  Oblique.sync!(integ)
  Oblique.step!(integ)
  own = Oblique.ownedCells(grid)
  @test maximum(integ.U[own, 3]) - minimum(integ.U[own, 3]) < 1e-3
  @test maximum(abs, integ.U[own, 1:2]) < 1e-3

  periodic = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  integ = pisoRun(periodic, pisoProblem(convection = Oblique.Central(), velocityCorrection = sym))
  for c = 1:periodic.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.3, -0.4, 2.0
  end
  Oblique.sync!(integ)
  for _ = 1:5
    Oblique.step!(integ)
  end
  @test all(integ.U[c, 1] == 1.3 && integ.U[c, 2] == -0.4 for c in Oblique.ownedCells(periodic))

  box(n) = Oblique.CartesianGrid([n, n], [0.0, 0.0], [pi, pi])
  _, l8   = taylorGreenNorms(box(8); convection = Oblique.Central(), velocityCorrection = sym)
  _, l16  = taylorGreenNorms(box(16); convection = Oblique.Central(), velocityCorrection = sym)
  _, cell = taylorGreenNorms(box(16); convection = Oblique.Central())
  @test log2(l8 / l16) >= 1.9
  @test l16 < cell / 10
  meshes = (("box", n -> Oblique.CartesianGrid([n, 4n ÷ 3], [-0.5, -0.5], [1.0, 1.5]), (12, 24)),
            ("refined octree", l -> Oblique.OctreeGrid([-0.5, -0.5], [1.0, 1.5]; level = l,
                                                   maxLevel = l + 1, refine = (x, lv) -> x[1] < 0.0),
             (3, 4)),
            ("skewed unstructured", n -> skewedKovasznayGrid(n, 4n ÷ 3), (12, 24)))
  for (label, build, sizes) in meshes
    @testset "Kovasznay, $label" begin
      coarse = kovasznayNorms(build(sizes[1]), Oblique.Central(), Oblique.Corrected();
                              velocityCorrection = sym)
      fine   = kovasznayNorms(build(sizes[2]), Oblique.Central(), Oblique.Corrected();
                              velocityCorrection = sym)
      @test log2(coarse[2] / fine[2]) >= 1.9
    end
  end

  cavity = Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0])
  integ  = cavitySteady(cavity; velocityCorrection = sym)
  u = [boxSample(cavity, integ.U, 1, (0.5, y), 1 / 32) for y in GHIA100_Y]
  v = [boxSample(cavity, integ.U, 2, (x, 0.5), 1 / 32) for x in GHIA100_X]
  @test maximum(abs, u .- GHIA100_U) <= 0.006
  @test maximum(abs, v .- GHIA100_V) <= 0.007
  @test relativeDivergence(cavity, integ.data.cache.flux) <= 1e-12

  rest = stepRun!(stratifiedRun(Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0]),
                                directPISO(); velocityCorrection = sym), 50)
  @test speedOf(rest) < 1e-9
end

# ---------------------------------------------------------------------------
# A scalar convected by a WENO under PISO on the box ('WENOUpwind'): the WENO's
# face value from the upwind cell's line by deferred correction. Essentially
# non-oscillatory, not bounded: the dye in the cavity ranges over
# [-0.0039, 1.0018] under WENO-Z after 40 steps, where unlimited linear upwind
# reaches [-0.072, 1.095] and Barth and Jespersen's holds [0, 1]. Its halo is
# three cells, a decomposed run is serial bit for bit, its loop body is
# admissible, and off the box it is refused by name.
@asfunction @testset "A scalar convected by a WENO under PISO" begin
  box() = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
  weno = dyeProblem(Oblique.WENOUpwind(Oblique.WENOZ()))
  integ = stepRun!(dyeCavityRun(box(), weno, directPISO(timeDerivative = Oblique.BDF2())), 40)
  lo, hi = dyeRange(integ)
  @test -0.005 < lo < 0 && 1 < hi < 1.005
  @test Oblique.haloDepth(weno, Oblique.PISO()) == 3

  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  N, x0, x1 = [12, 12], [0.0, 0.0], [1.0, 1.0]
  serial = stepRun!(dyeCavityRun(Oblique.CartesianGrid(N, x0, x1), weno, jacobi), 8)
  ref = Dict(Oblique.globalCellId(serial.grid, c) => serial.U[c, :] for c in Oblique.ownedCells(serial.grid))
  dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = 4, procs = (2, 2),
                                   haloDepth = Oblique.haloDepth(weno, jacobi))
  grids, world = Oblique.loopbackGrids(dec)
  integs = [dyeCavityRun(g, weno, jacobi) for g in grids]
  Oblique.lockstep(world) do r
    stepRun!(integs[r], 8)
  end
  @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)]
            for r = 1:4 for c in Oblique.ownedCells(grids[r]))

  checked = Oblique.CheckedExec()
  g = box()
  dyeCavityRun(g, weno, directPISO())             # attaches the cavity's walls
  run = Oblique.init(weno, directPISO(), g; ws = Oblique.Workspace(200 * g.nCells), exec = checked,
                 control = Oblique.StepControl(cfl = 1.0))
  fill!(run.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    run.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
  end
  stepRun!(run, 3)
  @test isempty(checked.report.captures) && Oblique.admissible(checked.report)

  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
  err = try
    dyeCavityRun(tree, weno, directPISO())
    ""
  catch e
    sprint(showerror, e)
  end
  @test occursin("WENOZ", err)
end

# A scalar convected by CWENOZ under PISO on any mesh ('WENOUpwind(CWENOZ())'):
# the mean over the face of the upwind cell's blend of the quadratic and the
# sectors' linear fits by deferred correction, its fallback's limited gradient
# beside a wall. Essentially non-oscillatory: under the weights' square the
# dye in the cavity overshoots by 1.0e-5, 1.5e-4 and 1.5e-3 on the box, a
# refined tree and coarser skewed quadrilaterals after 40 steps and
# undershoots by 6e-6, where unlimited linear upwind is 7% to 12% out and the
# box's WENO-Z 4e-3; under the first power, the default, by 0.6% to 1.4%. Its halo is two cells, a
# decomposed run is serial bit for bit and its loop bodies are admissible.
@asfunction @testset "A scalar convected by CWENOZ under PISO" begin
  cweno = dyeProblem(Oblique.WENOUpwind(Oblique.CWENOZ()))
  sharp = dyeProblem(Oblique.WENOUpwind(Oblique.CWENOZ(power = 2)))
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5,
                          refine = (x, l) -> sum(abs2, x .- [0.5, 0.7]) < 0.3^2)
  for gridOf in (() -> Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]), tree,
                 () -> skewedKovasznayGrid(24, 24))
    lo, hi = dyeRange(stepRun!(dyeCavityRun(gridOf(), sharp, directPISO(timeDerivative = Oblique.BDF2())), 40))
    @test -1e-3 < lo && hi < 1 + 3e-3
    @test hi > 0.99
    lo1, hi1 = dyeRange(stepRun!(dyeCavityRun(gridOf(), cweno, directPISO(timeDerivative = Oblique.BDF2())), 40))
    @test -3e-2 < lo1 && hi1 < 1 + 3e-2
    @test hi1 - 1 > hi - 1
  end
  @test Oblique.haloDepth(cweno, Oblique.PISO()) == 2

  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  serial = stepRun!(dyeCavityRun(tree(), cweno, jacobi), 8)
  ref = Dict(Oblique.globalCellId(serial.grid, c) => serial.U[c, :] for c in Oblique.ownedCells(serial.grid))
  grids, world = Oblique.loopbackOctreeGrids(tree(), Oblique.mortonPartition(tree(), 4);
                                         haloDepth = Oblique.haloDepth(cweno, jacobi))
  integs = [dyeCavityRun(g, cweno, jacobi) for g in grids]
  Oblique.lockstep(world) do r
    stepRun!(integs[r], 8)
  end
  @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)]
            for r = 1:4 for c in Oblique.ownedCells(grids[r]))

  checked = Oblique.CheckedExec()
  g = tree()
  dyeCavityRun(g, cweno, directPISO())             # attaches the cavity's walls
  run = Oblique.init(cweno, directPISO(), g; ws = Oblique.Workspace(200 * g.nCells), exec = checked,
                 control = Oblique.StepControl(cfl = 1.0))
  fill!(run.U, 0.0)
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    run.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
  end
  stepRun!(run, 3)
  @test isempty(checked.report.captures) && Oblique.admissible(checked.report)

  # In Float32 the explicit part alone, which widens nothing.
  checked32 = Oblique.CheckedExec()
  W  = Float32[(x = Oblique.cellCentroid(g, c); sin(3x[1]) * cos(2x[2])) for c = 1:g.nCells, k = 1:1]
  S  = zeros(Float32, g.nCells, 1)
  fl = Float32[Oblique.faceNormal(g, f)[1] * Oblique.faceArea(g, f) for f = 1:g.nFaces]
  Oblique.convectionSource!(S, Oblique.WENOUpwind(Oblique.CWENOZ()), Oblique.LeastSquares(Oblique.WideNeighbours()), g, W, fl,
                        1.0f0, Oblique.Workspace(200 * g.nCells; T = Float32), checked32)
  rep = checked32.report
  @test any(!iszero, S)
  @test isempty(rep.captures) && isempty(rep.widened) && Oblique.admissible(rep)
end

# ---------------------------------------------------------------------------
# Subgrid models under PISO: the eddy viscosity of the step's start in
# the operators' face coefficients and, as the stress's transposed part, in the
# explicit source.

# The cavity with a subgrid model, at a density other than one so that the
# dynamic eddy viscosity is not the kinematic one.
lesCavityProblem(subgrid; convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                 faceGradient = Oblique.Corrected(), velocityCorrection = Oblique.CellGradient(),
                 rho = 1.2, mu = 0.01, passiveScalars = 0, diffusivity = 0.0,
                 buoyancy = Oblique.NoBuoyancy(), Sct = 0.7) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = rho, viscosity = mu, subgrid = subgrid,
                                             passiveScalars = passiveScalars,
                                             diffusivity = diffusivity, buoyancy = buoyancy,
                                             Sct = Sct),
              Oblique.PressureVelocityFV(convection = convection, faceGradient = faceGradient,
                                     velocityCorrection = velocityCorrection,
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

lesTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                           refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)

# A swirl in the cavity, whose eddy viscosity is far from uniform.
function lesSwirl!(integ)
  g = integ.grid
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    integ.U[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
    integ.U[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
  end
  return integ
end

# The physics carries the model, its turbulent Schmidt and Prandtl numbers, in
# the run's float type; a restart's signature names the model, and an equation
# without one as before; the model's gradient is read on both sides of a face,
# which the halo counts; and the field it gives is its closed form on a linear
# velocity field, the density times the kinematic eddy viscosity.
@asfunction @testset "A subgrid model under PISO: the slot and the field" begin
  plain = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.2, viscosity = 0.01)
  les   = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.2, viscosity = 0.01, passiveScalars = 2,
                                         subgrid = Oblique.WALE(), Sct = [0.5, 0.6], Prt = 0.8)
  @test plain.subgrid === Oblique.NoSubgrid() && plain.Prt == 0.9
  @test Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                       passiveScalars = 3).Sct == [0.7, 0.7, 0.7]
  @test Oblique.subgridModel(les) === les.subgrid && isbits(les)
  les32 = Oblique.withFloatType(Float32, les)
  @test les32.subgrid isa Oblique.WALE{Float32} && les32.Sct == SV{2,Float32}((0.5f0, 0.6f0)) &&
        les32.Prt === 0.8f0
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                             passiveScalars = 1, Sct = 0.0)
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                             passiveScalars = 2, Sct = [0.7])
  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01, Prt = -1.0)

  box() = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  name(sgs) = Oblique.equationSignature(cavityRun(box(), lesCavityProblem(sgs), directPISO()))
  @test !occursin("subgrid", name(Oblique.NoSubgrid()))
  @test occursin("float Float64; subgrid WALE{Float64,CubeRootVolume}; PressureVelocityFV", name(Oblique.WALE()))
  @test occursin("subgrid Sigma{Float64,MaxSpacing};", name(Oblique.Sigma(filter = Oblique.MaxSpacing())))

  upwind(sgs) = lesCavityProblem(sgs; convection = Oblique.Upwind(), faceGradient = Oblique.Uncorrected())
  @test Oblique.haloDepth(upwind(Oblique.NoSubgrid()), Oblique.PISO()) == 1
  @test Oblique.haloDepth(upwind(Oblique.WALE()), Oblique.PISO()) == 2

  A = [30.0 -80.0; 55.0 -12.0]
  smagorinsky(delta) = (0.17 * delta)^2 *
                       sqrt(2 * (A[1,1]^2 + A[2,2]^2 + 2 * ((A[1,2] + A[2,1]) / 2)^2))
  for grid in (box(), lesTree())
    integ = cavityRun(grid, lesCavityProblem(Oblique.Smagorinsky()), directPISO())
    for c = 1:grid.nCells
      x = Oblique.valueLocation(grid, c)
      integ.U[c, 1:2] .= A * x
    end
    E    = Oblique.eddyViscosity(integ)
    mesh = Oblique.gridView(grid)
    own  = Oblique.ownedCells(grid)
    want = [1.2 * smagorinsky(Oblique.filterWidth(Oblique.CubeRootVolume(), mesh, c)) for c in own]
    @test maximum(abs.(E[own] .- want) ./ want) < 1e-9
    @test all(iszero, E[[c for c = 1:grid.nCells if !Oblique.isOwned(grid, c)]])
  end
  @test occursin("no subgrid model",
                 refusalOf(() -> Oblique.eddyViscosity(cavityRun(box(), lesCavityProblem(Oblique.NoSubgrid()),
                                                             directPISO()))))
end

# A step's face coefficients: the momentum's viscosity is 'mu' plus each face's
# eddy viscosity from the step's start, the mean of its two cells', and 'mu'
# exactly on the lid and the walls, where the flow sticks; a scalar's
# diffusivity is 'rho kappa' plus it over its own turbulent Schmidt number, and
# the buoyancy model's temperature's over the turbulent Prandtl number. A model
# with a zero constant is the run without one bit for bit, its eddy viscosity
# and transposed stress zero, under either time derivative and with scalars.
@asfunction @testset "A subgrid model under PISO: the face coefficients" begin
  rho, mu, kappa = 1.2, 0.01, [1e-3, 2e-3, 3e-3]
  problem = lesCavityProblem(Oblique.Smagorinsky(Cs = 0.3); passiveScalars = 3, diffusivity = kappa,
                             buoyancy = Oblique.Boussinesq(beta = 1e-3, Tref = 0.0, gravity = [0.0, -9.81],
                                                       temperature = 2),
                             velocityCorrection = Oblique.FaceReconstruction(), Sct = [0.5, 0.6, 0.8])
  grid  = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  integ = lesSwirl!(cavityRun(grid, problem, directPISO()))
  Oblique.sync!(integ)
  E = Oblique.eddyViscosity(integ)
  @test maximum(E) > 0.3 * mu
  Oblique.step!(integ)
  cache = integ.data.cache
  interior = walls = 0
  for f = 1:Oblique.nComputedFaces(grid)
    cL, cR = Oblique.LCell(grid, f), Oblique.RCell(grid, f)
    if Oblique.isOwned(grid, cL) && Oblique.isOwned(grid, cR)
      Ef = (E[cL] + E[cR]) / 2
      @test cache.viscosity[f] == mu + Ef
      @test cache.diffusivities[1][f] ≈ rho * kappa[1] + Ef / 0.5 rtol = 1e-14
      @test cache.diffusivities[2][f] ≈ rho * kappa[2] + Ef / 0.9 rtol = 1e-14
      @test cache.diffusivities[3][f] ≈ rho * kappa[3] + Ef / 0.8 rtol = 1e-14
      interior += 1
    elseif Oblique.isOwned(grid, cL) || Oblique.isOwned(grid, cR)
      @test cache.viscosity[f] == mu && cache.diffusivities[1][f] == rho * kappa[1]
      walls += 1
    end
  end
  @test interior == 2 * 11 * 12 && walls == 4 * 12
  @test all(op -> op.gamma === cache.viscosity, cache.momentum)

  function run(sgs, td, passiveScalars)
    p = lesCavityProblem(sgs; passiveScalars = passiveScalars, diffusivity = 1e-3)
    i = cavityRun(Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]), p,
                  directPISO(timeDerivative = td))
    passiveScalars > 0 && (i.U[:, 4] .= [Oblique.cellCentroid(i.grid, c)[1] < 0.5 for c = 1:i.grid.nCells])
    return stepRun!(i, 6)
  end
  for td in (Oblique.BackwardEuler(), Oblique.BDF2()), ns in (0, 1)
    none, zero = run(Oblique.NoSubgrid(), td, ns), run(Oblique.Smagorinsky(Cs = 0.0), td, ns)
    @test zero.U == none.U && zero.t == none.t
    @test run(Oblique.WALE(), td, ns).U != none.U
  end
end

# A subgrid model that states its eddy viscosity rather than computing it,
# 'a cos(2 pi x) cos(2 pi y)', and the same with the stress's transposed part
# left out.
struct StatedEddyViscosity{T} <: Oblique.SubgridModel
  a :: T
end
struct StatedWithoutTranspose{T} <: Oblique.SubgridModel
  a :: T
end
const StatedViscosities = Union{StatedEddyViscosity, StatedWithoutTranspose}
Oblique.withFloatType(::Type{T}, m::StatedEddyViscosity) where {T} = StatedEddyViscosity{T}(m.a)
Oblique.withFloatType(::Type{T}, m::StatedWithoutTranspose) where {T} = StatedWithoutTranspose{T}(m.a)
function Oblique.eddyViscosity!(sgs::StatedViscosities, model, physics, hostGrid::Oblique.Grid, U, V, G, cells,
                            ws, exec, cache = Oblique.NoCache())
  E = Oblique.alloc!(ws, hostGrid.nCells)
  for c = 1:hostGrid.nCells
    x = Oblique.valueLocation(hostGrid, c)
    E[c] = cells[c] ? sgs.a * cos(2pi * x[1]) * cos(2pi * x[2]) : 0.0
  end
  return E
end
Oblique.transposedStress!(S, ::StatedWithoutTranspose, fields::Oblique.SubgridFields, hostGrid::Oblique.Grid, exec) =
  nothing

# Couette flow, 'u = y', through a viscosity 'mu + a cos(kx) cos(ky)', k = 2 pi,
# varying along the flow and across it, is steady and exact with the pressure
# '-a sin(kx) sin(ky)': the stress's transposed part, 'a k cos(kx) sin(ky)'
# along y, is what the pressure's gradient across the flow balances. The
# velocity is held on every side, as Kovasznay's flow is. The errors in the
# velocity, largest and volume-weighted, after marching from the exact answer.
function statedCouette(grid, sgs; faceGradient, mu, dt, steps)
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.VelocityInlet(velocity = x -> (x[2], 0.0)))
  end
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = mu, subgrid = sgs),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                               faceGradient = faceGradient,
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  integ = Oblique.init(problem, directPISO(), grid; ws = Oblique.Workspace(200 * grid.nCells),
                   control = Oblique.StepControl(cfl = 1e6, maxStep = dt))
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = x[2], 0.0, -sgs.a * sin(2pi * x[1]) * sin(2pi * x[2])
  end
  stepRun!(integ, steps)
  own = Oblique.ownedCells(grid)
  e = [hypot(integ.U[c, 1] - Oblique.cellCentroid(grid, c)[2], integ.U[c, 2]) for c in own]
  v = [Oblique.cellVolume(grid, c) for c in own]
  return maximum(e), sum(e .* v) / sum(v)
end

# A unit square whose interior is skewed and whose sides are straight.
function skewedUnitSquare(n; a = 0.05)
  vc = zeros(n + 1, n + 1, 2)
  for i = 1:n+1, j = 1:n+1
    xi, eta = (i - 1) / n, (j - 1) / n
    vc[i, j, 1] = xi + a * sin(pi * xi) * sin(2pi * eta)
    vc[i, j, 2] = eta + a * sin(pi * eta) * sin(2pi * xi)
  end
  return Oblique.UnstructGrid(vc)
end

# With a stated viscosity the flow converges at second order on the box, a tree
# refined over a band along the flow and a skewed quadrilateral grid; with no
# variation it is exact on the first two; without the transposed part it does
# not converge at all. The tree is refined along the flow because across it a
# coarse cell beside two fine ones takes 'u^2' at one point and they at two,
# which no viscosity cures. The skewed grid runs at a viscosity whose step
# keeps the explicit non-orthogonal correction stable.
@asfunction @testset "A stated eddy viscosity at second order on every mesh" begin
  band(n) = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = round(Int, log2(n)),
                           maxLevel = round(Int, log2(n)) + 1, refine = (x, l) -> 0.25 < x[2] < 0.75)
  box(n) = Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0])
  for (label, gridOf, fg, mu, a, f) in (("box", box, Oblique.Uncorrected(), 0.1, 0.05, 1.0),
                                        ("band tree", band, Oblique.Corrected(), 0.1, 0.05, 0.5),
                                        ("skewed", skewedUnitSquare, Oblique.Corrected(), 0.02, 0.01, 0.5))
    @testset "$label" begin
      run(sgs, n) = statedCouette(gridOf(n), sgs; faceGradient = fg, mu = mu, dt = f / n,
                                  steps = round(Int, 6n / f))
      coarse, fine = run(StatedEddyViscosity(a), 16), run(StatedEddyViscosity(a), 32)
      @test log2(coarse[2] / fine[2]) >= 1.75
      without = run(StatedWithoutTranspose(a), 32)
      @test without[2] > 10 * fine[2]
      @test run(StatedWithoutTranspose(a), 16)[2] < 1.2 * without[2]
      label == "skewed" || @test run(StatedEddyViscosity(0.0), 16)[1] < 1e-11
    end
  end
end

# The eddy viscosity keeps every face's coefficient positive, so each interior
# row is an M-matrix row whose diagonal exceeds its off-diagonals' sum by the
# time term, and the apply is the assembled matrix's. The multigrid, re-weighted
# with the coefficients each step, solves the momentum in as many iterations as
# without the model, three a solve, on a tree of some two thousand cells, more
# than its coarsest level holds, where the eddy viscosity reaches nearly twice
# the molecular one.
@asfunction @testset "An eddy viscosity keeps the momentum's rows M-matrix rows" begin
  iterations = Dict{String,Vector{Int}}()
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5, maxLevel = 6,
                          refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.1)
  for (label, sgs) in (("none", Oblique.NoSubgrid()), ("Smagorinsky", Oblique.Smagorinsky(Cs = 0.5)))
    integ = lesSwirl!(cavityRun(tree(), lesCavityProblem(sgs; mu = 1e-3), Oblique.PISO()))
    Oblique.sync!(integ)
    sgs isa Oblique.NoSubgrid || @test maximum(Oblique.eddyViscosity(integ)) > 1.5e-3
    counts = Int[]
    for _ = 1:8
      Oblique.step!(integ)
      push!(counts, integ.data.cache.momentum[1].iterations)
      @test integ.data.cache.momentum[1].residual <= 1e-10
    end
    iterations[label] = counts
    sgs isa Oblique.NoSubgrid && continue

    grid = integ.grid
    op   = integ.data.cache.momentum[1]
    A    = Oblique.assembleOperator(op)
    x    = cellField(grid)
    y    = zeros(grid.nCells)
    Oblique.applyOperator!(y, x, op, integ.data.ws)
    @test relErr(y, A * x, Oblique.rowsOf(op)) <= 1e-13
    @test minimum(op.gamma) >= 1e-3
    mMatrix, dominance = true, 0.0
    for c in Oblique.ownedCells(grid)
      off = [A[c, j] for j in findall(!iszero, A[c, :]) if j != c]
      mMatrix &= all(off .<= 0) && A[c, c] > 0
      dominance = max(dominance, abs(A[c, c] - sum(abs, off) - op.sigma) / A[c, c])
    end
    @test mMatrix
    @test dominance <= 1e-12
  end
  @test maximum(iterations["Smagorinsky"]) <= 3 && maximum(iterations["none"]) <= 3
end

# The translating Taylor-Green vortex with Smagorinsky's model, whose eddy
# viscosity, twice the molecular one, moves with the flow: under BDF2 the eddy
# viscosity extrapolated to the new level with the rest, and the step second
# order in time, at a constant step and at steps alternating about it; backward
# Euler first. The extrapolation is no lower than zero.
function lesTranslatingRun(td, N, targets)
  grid = Oblique.CartesianGrid([N, N], [0.0, 0.0], [2pi, 2pi]; periodic = (true, true))
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = TRANSLATING.nu,
                                                       subgrid = Oblique.Smagorinsky(Cs = 0.5)),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  scheme = directPISO(timeDerivative = td,
                      momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-13))
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(200 * grid.nCells),
                   control = Oblique.StepControl(cfl = 1e6, endPolicy = Oblique.LandOnEnd()))
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = translatingTaylorGreen(Oblique.cellCentroid(grid, c), 0.0)
  end
  Oblique.sync!(integ)
  for t in targets
    Oblique.step!(integ, t)
  end
  Oblique.sync!(integ)
  return integ
end

@asfunction @testset "BDF2 with an eddy viscosity is second order in time" begin
  @test maximum(Oblique.eddyViscosity(lesTranslatingRun(Oblique.BackwardEuler(), 32, [0.01]))) > 1.5 * TRANSLATING.nu
  function order(td, pattern)
    runs = map((0.08, 0.04, 0.02)) do dt
      lesTranslatingRun(td, 32, cumsum([pattern[mod1(i, length(pattern))] * dt
                                        for i = 1:round(Int, 0.96 / dt)]))
    end
    owned = Oblique.ownedCells(runs[1].grid)
    d = [maximum(abs, runs[k].U[owned, 1:2] .- runs[k+1].U[owned, 1:2]) for k = 1:2]
    return log2(d[1] / d[2])
  end
  for pattern in ((1.0,), (0.75, 1.25))
    @test order(Oblique.BDF2(), pattern) > 1.9
    @test 0.85 < order(Oblique.BackwardEuler(), pattern) < 1.1
  end
  out = zeros(3)
  Oblique.extrapolateEddyViscosity!(out, [1.0, 0.0, 2.0], [0.5, 0.3, 4.0], 1.0, Oblique.SerialExec())
  @test out == [1.5, 0.0, 0.0]
end

# Through a regrid the operators and the faces' coefficients are built again on
# the new mesh, and the step after it is backward Euler's, the previous level's
# eddy viscosity belonging to the old mesh.
@asfunction @testset "A subgrid model under PISO through a regrid" begin
  ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(st -> view(st.V, :, 1); epsilon = 0.01),
                      minLevel = 3, maxLevel = 5, refineAbove = 0.2, coarsenBelow = 0.05, interval = 2)
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
  integ = lesSwirl!(cavityRun(g, lesCavityProblem(Oblique.WALE()), directPISO(timeDerivative = Oblique.BDF2());
                              callbacks = (Oblique.Regrid(ad),)))
  Oblique.sync!(integ)
  meshes = Set{UInt}()
  for _ = 1:8
    Oblique.step!(integ)
    push!(meshes, objectid(integ.grid.mesh))
    @test length(integ.data.cache.viscosity) == Oblique.nComputedFaces(integ.grid)
  end
  @test length(meshes) > 1 && all(isfinite, integ.U)
  @test maximum(Oblique.eddyViscosity(integ)) > 0
end

# The eddy viscosity is computed wherever a face reads it, from gradients a
# piece computes itself, so N ranks reproduce the serial run bit for bit with
# Jacobi at a fixed sweep count: on the box under BDF2, a refined tree, a
# skewed unstructured grid and under the symmetry-preserving coupling; with the
# default solvers, to their tolerance.
@asfunction @testset "Decomposed PISO with a subgrid model reproduces serial" begin
  jacobiOf(td) = Oblique.PISO(timeDerivative = td, momentumSolver = Oblique.Jacobi(nSweeps = 30),
                          pressureSolver = Oblique.Jacobi(nSweeps = 200))
  serialOf(g, problem, scheme) = (i = stepCavity!(lesSwirl!(cavityRun(g, problem, scheme)));
                                  (Dict(Oblique.globalCellId(g, c) => i.U[c, :] for c in Oblique.ownedCells(g)), i.t))
  decomposedOf(grids, world, problem, scheme) =
    (integs = [lesSwirl!(cavityRun(g, problem, scheme)) for g in grids];
     Oblique.lockstep(world) do r
       stepCavity!(integs[r])
     end;
     integs)

  # The default solvers' row on a box larger than the multigrid's coarsest level.
  problem = lesCavityProblem(Oblique.WALE())
  for (label, scheme, N) in (("box, BDF2", jacobiOf(Oblique.BDF2()), [12, 12]),
                             ("box, the default solvers", Oblique.PISO(), [32, 32]))
    x0, x1  = [0.0, 0.0], [1.0, 1.0]
    ref, tS = serialOf(Oblique.CartesianGrid(N, x0, x1), problem, scheme)
    for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
      grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                                                  haloDepth = Oblique.haloDepth(problem, scheme)))
      integs = decomposedOf(grids, world, problem, scheme)
      if scheme.pressureSolver isa Oblique.Jacobi
        @test cavityWorst(ref, grids, integs) == 0.0
        @test all(i.t == tS for i in integs)
      else
        @test cavityWorst(ref, grids, integs) <= 1e-8
      end
    end
  end
  for (label, problem, gridOf, piecesOf) in
      (("refined tree", lesCavityProblem(Oblique.Vreman(filter = Oblique.MaxSpacing())), lesTree,
        (problem, scheme) -> (g = lesTree();
                              Oblique.loopbackOctreeGrids(g, Oblique.mortonPartition(g, 3);
                                                      haloDepth = Oblique.haloDepth(problem, scheme)))),
       ("skewed unstructured", lesCavityProblem(Oblique.Smagorinsky()), () -> skewedUnitSquare(10),
        (problem, scheme) -> (g = skewedUnitSquare(10);
                              Oblique.loopbackUnstructGrids(g, Oblique.bisectionPartition(g, 3);
                                                        haloDepth = Oblique.haloDepth(problem, scheme)))),
       ("refined tree, symmetry-preserving",
        lesCavityProblem(Oblique.Sigma(); convection = Oblique.Central(), velocityCorrection = Oblique.SymmetryPreserving()),
        lesTree,
        (problem, scheme) -> (g = lesTree();
                              Oblique.loopbackOctreeGrids(g, Oblique.mortonPartition(g, 4);
                                                      haloDepth = Oblique.haloDepth(problem, scheme)))))
    @testset "$label" begin
      scheme  = jacobiOf(Oblique.BackwardEuler())
      ref, tS = serialOf(gridOf(), problem, scheme)
      grids, world = piecesOf(problem, scheme)
      integs = decomposedOf(grids, world, problem, scheme)
      @test cavityWorst(ref, grids, integs) == 0.0
      @test all(i.t == tS for i in integs)
    end
  end
end

# Under BDF2 the previous level holds the faces' eddy viscosity, which a
# restart file carries: a run stopped, written, read and continued writes at
# its end the uninterrupted run's file byte for byte, serially and across rank
# counts. The model's field itself is a function of the state and is written
# nowhere.
@asfunction @testset "A PISO run with a subgrid model continues from a restart" begin
  dir     = mktempdir()
  problem = lesCavityProblem(Oblique.WALE())
  box()   = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  start(g, scheme) = lesSwirl!(cavityRun(g, problem, scheme))

  scheme = directPISO(timeDerivative = Oblique.BDF2())
  full = stepRun!(start(box(), scheme), 8)
  Oblique.writeRestart(full, joinpath(dir, "full"))
  half = stepRun!(start(box(), scheme), 4)
  path = Oblique.writeRestart(half, joinpath(dir, "half"))
  @test Oblique.openRestartFile(f -> Oblique.hasSection(f, "face.previousEddyViscosity"), path)
  cont = start(box(), scheme)
  Oblique.readRestart!(cont, joinpath(dir, "half"), 4)
  stepRun!(cont, 4)
  Oblique.writeRestart(cont, joinpath(dir, "cont"))
  @test cont.U == full.U
  @test restartBytes(joinpath(dir, "cont"), 8) == restartBytes(joinpath(dir, "full"), 8)

  path = Oblique.writeRestart(stepRun!(start(box(), directPISO()), 2), joinpath(dir, "euler"))
  @test !Oblique.openRestartFile(f -> Oblique.hasSection(f, "face.previousEddyViscosity"), path)

  jacobi = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  full = stepRun!(start(lesTree(), jacobi), 8)
  Oblique.writeRestart(full, joinpath(dir, "treeFull"))
  half = stepRun!(start(lesTree(), jacobi), 4)
  Oblique.writeRestart(half, joinpath(dir, "treeHalf"))
  g = lesTree()
  grids, world = Oblique.loopbackOctreeGrids(g, Oblique.mortonPartition(g, 3); haloDepth = Oblique.haloDepth(problem, jacobi))
  integs = [start(gr, jacobi) for gr in grids]
  Oblique.lockstep(world) do r
    Oblique.readRestart!(integs[r], joinpath(dir, "treeHalf"), 4)
    stepRun!(integs[r], 4)
    Oblique.writeRestart(integs[r], joinpath(dir, "treeThree"); shared = true)
  end
  @test restartBytes(joinpath(dir, "treeThree"), 8) == restartBytes(joinpath(dir, "treeFull"), 8)
end

# The dynamic Smagorinsky model under PISO, the physics' own: a restart's
# signature names it; on a linear velocity field in 3D an axisymmetric
# contraction, whose resolved stress is a Smagorinsky stress exactly, returns
# the coefficient a test filter of the matching ratio states, and the eddy
# viscosity carries the density; plane Poiseuille flow between periodic ends has
# no coefficient to round-off and runs as it does without a model; N ranks
# reproduce serial bit for bit with Jacobi on the box, a refined tree and a
# skewed grid, under both averages; and its loop bodies could run on a device.
@asfunction @testset "The dynamic Smagorinsky model under PISO" begin
  dynamic = Oblique.DynamicSmagorinsky()
  box()   = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
  @test occursin("subgrid DynamicSmagorinsky{Float64,CubeRootVolume,FaceFilter{Nothing},FilterAverage};",
                 Oblique.equationSignature(cavityRun(box(), lesCavityProblem(dynamic), directPISO())))
  @test Oblique.haloDepth(lesCavityProblem(dynamic), Oblique.PISO()) == Oblique.haloDepth(lesCavityProblem(Oblique.WALE()), Oblique.PISO())

  C0 = 0.17^2
  sgs = Oblique.DynamicSmagorinsky(testFilter = Oblique.FaceFilter(ratio = sqrt(1 + 1 / (12 * sqrt(12) * C0))))
  physics = Oblique.IncompressibleNavierStokes(dim = 3, density = 1.2, viscosity = 0.01, subgrid = sgs)
  problem = Oblique.Problem(physics, Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = Oblique.CartesianGrid([8, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
  foreach(k -> Oblique.setBC!(g, k, Oblique.SlipWall()), keys(g.boundaryGroup))
  integ = pisoRun(g, problem)
  G = 4.0 * [-2.0 0 0; 0 1.0 0; 0 0 1.0]
  for c = 1:g.nCells
    integ.U[c, 1:3] .= G * Oblique.valueLocation(g, c)
    integ.U[c, 4] = 0.0
  end
  inner = [c for c in Oblique.ownedCells(g) if all(0.25 < x < 0.75 for x in Oblique.cellCentroid(g, c))]
  @test length(inner) == 64
  @test maximum(abs.(Oblique.dynamicCoefficient(integ)[inner] .- C0)) < 1e-12
  @test maximum(abs.(Oblique.eddyViscosity(integ)[inner] .- 1.2 * C0 / 64 * sqrt(12) * 4.0)) < 1e-12

  # The channel, from its parabola, with and without the model.
  function channel(subgrid)
    grid = Oblique.CartesianGrid([16, 8], [0.0, 0.0], [2.0, 1.0]; periodic = (true, false))
    Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
    Oblique.setBC!(grid, :top, Oblique.NoSlipWall())
    p = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.1, subgrid = subgrid,
                                                   force = Oblique.UniformForce([0.8, 0.0])),
                    Oblique.PressureVelocityFV(faceGradient = Oblique.Corrected(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    run = pisoRun(grid, p; cfl = 1.0, maxStep = 0.1)
    fill!(run.U, 0.0)
    for c = 1:grid.nCells
      y = Oblique.cellCentroid(grid, c)[2]
      run.U[c, 1] = 4 * y * (1 - y)
    end
    return run
  end
  withModel = channel(dynamic)
  @test maximum(abs, Oblique.dynamicCoefficient(withModel)) == 0.0
  stepRun!(withModel, 20)
  @test maximum(abs, Oblique.dynamicCoefficient(withModel)) < 1e-12
  plain = stepRun!(channel(Oblique.NoSubgrid()), 20)
  @test maximum(abs.(withModel.U .- plain.U)) < 1e-12

  # Decomposed, each average.
  scheme = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  for average in (Oblique.FilterAverage(), Oblique.NoAverage()),
      (label, gridOf, piecesOf) in
      (("box", () -> Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]),
        depth -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0];
                                                              nRanks = 4, procs = (2, 2), haloDepth = depth))),
       ("refined tree", lesTree,
        depth -> (t = lesTree(); Oblique.loopbackOctreeGrids(t, Oblique.mortonPartition(t, 3); haloDepth = depth))),
       ("skewed unstructured", () -> skewedUnitSquare(10),
        depth -> (s = skewedUnitSquare(10); Oblique.loopbackUnstructGrids(s, Oblique.bisectionPartition(s, 3);
                                                                     haloDepth = depth))))
    problem = lesCavityProblem(Oblique.DynamicSmagorinsky(average = average))
    one = stepCavity!(lesSwirl!(cavityRun(gridOf(), problem, scheme)))
    @test maximum(Oblique.eddyViscosity(one)) > 0
    ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
    grids, world = piecesOf(Oblique.haloDepth(problem, scheme))
    integs = [lesSwirl!(cavityRun(p, problem, scheme)) for p in grids]
    Oblique.lockstep(world) do r
      stepCavity!(integs[r])
    end
    @test cavityWorst(ref, grids, integs) == 0.0
    @test all(i.t == one.t for i in integs)
  end

  # On a device.
  jacobi = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  t = lesTree()
  for k in keys(t.boundaryGroup)
    Oblique.setBC!(t, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
  end
  checked = Oblique.CheckedExec()
  run = Oblique.init(lesCavityProblem(dynamic; passiveScalars = 1, diffusivity = 1e-3), jacobi, t;
                 ws = Oblique.Workspace(200 * t.nCells; T = Float32), exec = checked,
                 control = Oblique.StepControl(cfl = 1.0))
  U0 = zeros(Float32, size(run.U)...)
  for c = 1:t.nCells
    x = Oblique.cellCentroid(t, c)
    U0[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
    U0[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
    U0[c, 4] = x[1] < 0.5
  end
  copyto!(run.U, U0)
  stepRun!(run, 3)
  rep = checked.report
  @test eltype(run.U) === Float32 && all(isfinite, run.U)
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

# A step with a subgrid model could run on a device: every loop body is
# admissible, allocates nothing and widens nothing in 'Float32', with a scalar
# and BDF2 on a refined tree and under the symmetry-preserving coupling on a
# skewed grid; under 'MirrorExec' nothing a body reads is the host's and the run
# is the serial one.
@asfunction @testset "A subgrid model under PISO: admissible on a device, and in Float32" begin
  function run(gridOf, problem, scheme, exec; T = Float64, arena = n -> Oblique.Workspace(n; T = T))
    g = gridOf()
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
    end
    integ = Oblique.init(problem, scheme, g; ws = arena(200 * g.nCells), exec = exec,
                     control = Oblique.StepControl(cfl = 1.0))
    U0 = zeros(T, size(integ.U)...)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      U0[c, 1] = sin(pi * x[1])^2 * sin(2pi * x[2])
      U0[c, 2] = -sin(2pi * x[1]) * sin(pi * x[2])^2
      size(U0, 2) > 3 && (U0[c, 4] = x[1] < 0.5)
    end
    copyto!(integ.U, U0)
    return stepRun!(integ, 3)
  end
  scheme = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  for (gridOf, problem) in
      ((lesTree, lesCavityProblem(Oblique.WALE(); passiveScalars = 1, diffusivity = 1e-3)),
       (() -> skewedUnitSquare(10), lesCavityProblem(Oblique.Sigma(filter = Oblique.MaxSpacing()); convection = Oblique.Central(),
                                                     velocityCorrection = Oblique.SymmetryPreserving())))
    checked = Oblique.CheckedExec()
    integ   = run(gridOf, problem, scheme, checked; T = Float32)
    rep     = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end

  problem = lesCavityProblem(Oblique.Vreman())
  serial  = run(lesTree, problem, scheme, Oblique.SerialExec())
  ex      = Oblique.MirrorExec()
  mirror  = run(lesTree, problem, scheme, ex; arena = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end

# ---------------------------------------------------------------------------
# A uniform force: a constant in the momentum equation's explicit part,
# which drives a flow where no pressure difference can.

forcedProblem(f; mu = 0.1, faceGradient = Oblique.Uncorrected(), velocityCorrection = Oblique.CellGradient()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = mu,
                                             force = Oblique.UniformForce(f)),
              Oblique.PressureVelocityFV(faceGradient = faceGradient, velocityCorrection = velocityCorrection,
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

# Plane Poiseuille flow driven by the force between periodic ends: steady from
# rest, its velocity the parabola 'f/(2 mu) y (1 - y)', the largest error over
# the centreline's, and each wall's friction.
function forcedChannel(grid; f = 0.8, mu = 0.1, steps = 300, faceGradient = Oblique.Uncorrected(),
                       velocityCorrection = Oblique.CellGradient())
  Oblique.setBC!(grid, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(grid, :top, Oblique.NoSlipWall())
  integ = pisoRun(grid, forcedProblem([f, 0.0]; mu = mu, faceGradient = faceGradient,
                                      velocityCorrection = velocityCorrection); cfl = 1.0, maxStep = 0.1)
  fill!(integ.U, 0.0)
  stepRun!(integ, steps)
  own = Oblique.ownedCells(grid)
  err = maximum(abs(integ.U[c, 1] - f / (2mu) * Oblique.cellCentroid(grid, c)[2] * (1 - Oblique.cellCentroid(grid, c)[2]))
                for c in own) / (f / (8mu))
  return err, integ
end

# The channel at second order on the box and on a periodic tree refined by its
# walls, with no velocity across it, each wall holding half the force over the
# channel's length, and under the symmetry-preserving coupling, where the force
# is a face flux; a fluid at rest in a closed box under the force, its pressure
# 'f . x', stays at rest under the cell gradient's correction and the faces';
# a restart names the force; and a force of the wrong dimension is refused.
@asfunction @testset "A uniform force drives a periodic channel" begin
  box(n) = Oblique.CartesianGrid([2n, n], [0.0, 0.0], [2.0, 1.0]; periodic = (true, false))
  tree(l) = Oblique.OctreeGrid([0.0, 0.0], [2.0, 1.0]; level = l, maxLevel = l + 1, periodic = (true, false),
                           refine = (x, lv) -> min(x[2], 1 - x[2]) < 0.2)
  e8, _ = forcedChannel(box(8))
  e16, integ = forcedChannel(box(16))
  @test log2(e8 / e16) > 1.9
  @test maximum(abs, integ.U[Oblique.ownedCells(integ.grid), 2]) < 1e-12
  f, L = 0.8, 2.0
  @test Oblique.surfaceLoads(integ, :bottom).force[1] ≈ f * L / 2 rtol = 1e-3
  @test Oblique.surfaceLoads(integ, :top).force[1] ≈ f * L / 2 rtol = 1e-3
  t3, _ = forcedChannel(tree(3); faceGradient = Oblique.Corrected())
  t4, _ = forcedChannel(tree(4); faceGradient = Oblique.Corrected())
  @test log2(t3 / t4) > 1.8
  @test occursin("force UniformForce", Oblique.equationSignature(integ))
  plain = box(4)
  for s in (:top, :bottom); Oblique.setBC!(plain, s, Oblique.NoSlipWall()); end
  @test !occursin("force", Oblique.equationSignature(pisoRun(plain, pisoProblem())))
  s16, _ = forcedChannel(box(16); velocityCorrection = Oblique.SymmetryPreserving())
  @test s16 < 2 * e16

  fv = [0.8, -0.5]
  for vc in (Oblique.CellGradient(), Oblique.FaceReconstruction())
    g = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.2, 1.0])
    for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.NoSlipWall()); end
    integ = pisoRun(g, forcedProblem(fv; velocityCorrection = vc); maxStep = 0.1)
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      integ.U[c, 3] = dot(fv, Oblique.cellCentroid(g, c))
    end
    stepRun!(integ, 20)
    own = Oblique.ownedCells(g)
    @test maximum(abs, integ.U[own, 1:2]) < 1e-12
    G = zeros(g.nCells, 2)
    Oblique.cellGradient!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), g, integ.U, 3, Oblique.SerialExec())
    @test maximum(abs, G[own, 1] .- fv[1]) < 1e-10 && maximum(abs, G[own, 2] .- fv[2]) < 1e-10
  end

  @test_throws ErrorException Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 0.1,
                                                             force = Oblique.UniformForce([1.0, 0.0]))
  @test Oblique.withFloatType(Float32, Oblique.UniformForce([1.0, 2.0])).force isa Oblique.SmallVec{2,Float32}
end

# The force is the same in every cell, so N ranks reproduce the serial run bit
# for bit with Jacobi, and its loop body is admissible on a device, widening
# nothing in Float32.
@asfunction @testset "A uniform force decomposed, and on a device" begin
  problem = forcedProblem([0.8, -0.5]; mu = 0.01)
  jacobi  = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30), pressureSolver = Oblique.Jacobi(nSweeps = 200))
  ref, tS = cavitySerial(Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]), problem, jacobi)
  grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0]; nRanks = 4,
                                                              procs = (2, 2),
                                                              haloDepth = Oblique.haloDepth(problem, jacobi)))
  integs = cavityDecomposed(grids, world, problem, jacobi)
  @test cavityWorst(ref, grids, integs) == 0.0
  @test all(i.t == tS for i in integs)

  # Under each correction: the cell gradient's, where the force is in the
  # explicit source, and the faces', where it is a face flux of its own.
  for vc in (Oblique.CellGradient(), Oblique.FaceReconstruction(), Oblique.SymmetryPreserving())
    checked = Oblique.CheckedExec()
    g = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
    p = forcedProblem([0.8, -0.5]; mu = 0.01, velocityCorrection = vc)
    cavityRun(g, p, jacobi)                          # attaches the cavity's walls
    integ = Oblique.init(p, jacobi, g; ws = Oblique.Workspace(200 * g.nCells; T = Float32), exec = checked,
                     control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0f0)
    stepRun!(integ, 3)
    rep = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test isempty(rep.captures) && isempty(rep.widened) && isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# ---------------------------------------------------------------------------
# A 1D limiter's face value from the upwind cell's gradient: each face's
# value from the cell upwind of its flux, its gradient's increment to the face's
# centroid scaled by the face's own factor, the rest of linear upwind as it was.

const UPWIND_VANLEER = Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient()))
const FACE_LS        = Oblique.LeastSquares(Oblique.FaceNeighbours())

# The cavity carrying a dye, the momentum and the dye both convected by
# 'convection', the cells' gradients by 'gradient'.
limitedDyeProblem(convection; gradient = FACE_LS, kappa = 0.0, faceGradient = Oblique.Uncorrected()) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                             passiveScalars = 1, diffusivity = kappa),
              Oblique.PressureVelocityFV(convection = convection, scalarConvection = convection,
                                     faceGradient = faceGradient, gradient = gradient))

# LinearUpwind takes a 1D limiter whose ratio is the upwind cell's gradient, and
# refuses one along a line by a message naming that ratio: PISO's convection
# reads no line. Unlimited takes no ratio. The signature names the limiter with
# its ratio, and the halo is one beyond the gradient's reach, as for a limited
# gradient.
@asfunction @testset "LinearUpwind takes a 1D limiter whose ratio is the upwind gradient" begin
  ug = Oblique.UpwindGradient()
  for limiter in (Oblique.Minmod(ratio = ug), Oblique.Superbee(ratio = ug), Oblique.MC(ratio = ug),
                  Oblique.Osher(ratio = ug), Oblique.VanAlbada(ratio = ug), Oblique.VanLeer(ratio = ug),
                  Oblique.Ospre(ratio = ug), Oblique.GenMinmod(1.5; ratio = ug))
    @test Oblique.LinearUpwind(limiter).limiter === limiter
  end
  msg = refusalOf(() -> Oblique.LinearUpwind(Oblique.VanLeer()))
  @test occursin("state VanLeer(ratio = UpwindGradient())", msg)
  @test occursin("takes its ratio along a line, which PISO's convection does not read", msg)
  @test occursin("GenMinmod(1.5; ratio = UpwindGradient())", refusalOf(() -> Oblique.LinearUpwind(Oblique.GenMinmod(1.5))))
  @test occursin("takes no ratio", refusalOf(() -> Oblique.LinearUpwind(Oblique.Unlimited(ratio = ug))))

  space = Oblique.PressureVelocityFV(convection = UPWIND_VANLEER,
                                 scalarConvection = Oblique.LinearUpwind(Oblique.GenMinmod(1.5; ratio = ug)),
                                 gradient = FACE_LS)
  problem = Oblique.Problem(incompressible(2; passiveScalars = 1), space)
  sig = Oblique.equationSignature(problem, nothing, Float64, 2)
  @test occursin("convection LinearUpwind{VanLeer{UpwindGradient{LeastSquares{FaceNeighbours}}},Advective}", sig)
  @test occursin("scalarConvection LinearUpwind{GenMinmod{Float64,UpwindGradient{LeastSquares{FaceNeighbours}}},Advective}", sig)
  @test Oblique.haloDepth(problem, directPISO()) == 2

  # The convection reads the ratio's gradient, not the space's, and its halo
  # and the mesh's refusals follow it.
  central = Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = Oblique.CentralDifference(4))))
  centralProblem = Oblique.Problem(incompressible(2; passiveScalars = 1),
                               Oblique.PressureVelocityFV(convection = central, gradient = FACE_LS))
  @test Oblique.haloDepth(centralProblem, directPISO()) == 3
  @test Oblique.spaceRefusal(centralProblem.space, Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)) isa String
  @test Oblique.spaceRefusal(centralProblem.space, Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])) === nothing
  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 2, maxLevel = 4,
                        refine = (x, l) -> x[1] < 0.3 && x[2] < 0.4)
  nc   = grid.nCells
  W    = [sin(3.0 * x[1]) * cos(2.0 * x[2]) + k for x in (Oblique.valueLocation(grid, c) for c = 1:nc), k = 1:2]
  flux = [dot([0.6, -0.4], Oblique.faceNormal(grid, f)) * Oblique.faceArea(grid, f) for f = 1:Oblique.nComputedFaces(grid)]
  ws   = Oblique.Workspace(200 * nc)
  source(cs, gs) = (S = zeros(nc, 2);
                    Oblique.convectionSource!(S, cs, gs, grid, W, flux, 1.0, ws, Oblique.SerialExec()); S)
  @test source(UPWIND_VANLEER, Oblique.LeastSquares(Oblique.WideNeighbours())) == source(UPWIND_VANLEER, FACE_LS)
  wideRatio = Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))))
  @test source(wideRatio, FACE_LS) != source(UPWIND_VANLEER, FACE_LS)

  # Where an oblique wall meets the box's edge one cut cell has a single face
  # neighbour, and its face neighbours' fit is singular: it takes no gradient,
  # first order, and the rest of the mesh its own.
  oblique = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(oblique, Oblique.Halfspace([0.5, 0.42], [sin(0.4), -cos(0.4)]); names = :wall)
  no = oblique.nCells
  Wo = [2.0 * k + dot([0.7, -1.3], Oblique.valueLocation(oblique, c)) for c = 1:no, k = 1:2]
  fo = [Oblique.isWallFace(oblique, f) ? 0.0 : dot([0.6, -0.4], Oblique.faceNormal(oblique, f)) * Oblique.faceArea(oblique, f)
        for f = 1:Oblique.nComputedFaces(oblique)]
  _, fail = Oblique.grad!(zeros(no, 2), FACE_LS, oblique, Wo[:, 1]; cells = Oblique.gridView(oblique).needsGradient,
                      neighbours = Oblique.realStateMask(oblique))
  @test fail.count == 1 && Oblique.isCutCell(oblique, fail.cell)
  So = zeros(no, 2)
  Oblique.convectionSource!(So, UPWIND_VANLEER, FACE_LS, oblique, Wo, fo, 1.0, Oblique.Workspace(200 * no),
                        Oblique.SerialExec())
  @test all(isfinite, So) && any(!iszero, So)
end

# For a linear field the ratio is one at every face, where every limiter's factor
# is one, so the convection's explicit part is the gradient's increment from the
# upwind cell to each face's centroid exactly: on every mesh PISO runs on, under
# the face neighbours' gradient and the wide one, every ghost holding the field
# at its own place, so the cells beside a condition, whose gradients are fitted
# again with them, are exact too. A uniform field gives none, exactly. The flux
# through a body's wall is zero, as every wall makes it.
@asfunction @testset "A 1D limiter's face value: a linear field exact, a uniform one none, on every mesh" begin
  ug = Oblique.UpwindGradient()
  function cutTree()
    g = cutCylinderTree(5)
    Oblique.embedBoundary!(g, CUT_CYLINDER; names = :body, redistribute = false)
    return g
  end
  meshes = (("box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.8])),
            ("graded box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.8]; grading = (3.0, 0.5))),
            ("uniform tree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)),
            ("refined tree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 2, maxLevel = 4,
                                                  refine = (x, l) -> x[1] < 0.3 && x[2] < 0.4)),
            ("cut tree", cutTree),
            ("skewed quadrilaterals", () -> skewedSquare(8)),
            ("graded block mesh", () -> Oblique.UnstructGrid(Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0],
                                          [Oblique.MeshBlock((1, 2, 3, 4), (8, 6); grading = (3.0, 0.5))]))),
            ("refined 3D tree", () -> Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2,
                                                     maxLevel = 3, refine = (x, l) -> x[1] < 0.5)),
            ("OpenFOAM's polyhedra", () -> Oblique.readPolyMesh(foamFixture("dualCube4"))),
            ("OpenFOAM's skewed hexahedra", () -> Oblique.readPolyMesh(foamFixture("skewed3D"))),
            ("OpenFOAM's prisms", () -> Oblique.readPolyMesh(foamFixture("prisms3D"))))
  for (name, build) in meshes
    @testset "$name" begin
      grid = build()
      D, nc = grid.dim, grid.nCells
      own  = Oblique.ownedCells(grid)
      a    = ([0.7, -1.3, 0.4][1:D], [0.37, 0.61, -0.83][1:D])
      flow = [-0.4, 0.9, 0.6][1:D]
      W    = [2.0 * k + dot(a[k], Oblique.valueLocation(grid, c)) for c = 1:nc, k = 1:2]
      flux = [Oblique.isWallFace(grid, f) ? 0.0 : dot(flow, Oblique.faceNormal(grid, f)) * Oblique.faceArea(grid, f)
              for f = 1:Oblique.nComputedFaces(grid)]
      exact = zeros(nc, 2)
      for c in own, i = 1:Oblique.nCellFaces(grid, c)
        f, sgn = Oblique.cellFace(grid, c, i)
        phiOut = -sgn * flux[f]
        up     = phiOut >= 0 ? c : Oblique.LCell(grid, f) + Oblique.RCell(grid, f) - c
        Oblique.gradientCell(grid, up) > 0 || continue
        for k = 1:2
          exact[c, k] -= 1.3 * phiOut * dot(a[k], Oblique.faceCentroid(grid, f) - Oblique.valueLocation(grid, up)) /
                         Oblique.cellVolume(grid, c)
        end
      end
      ws = Oblique.Workspace(200 * nc)
      wideUg = Oblique.UpwindGradient(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
      for (limiter, gs) in ((Oblique.VanLeer(ratio = ug), FACE_LS), (Oblique.Osher(ratio = ug), FACE_LS),
                            (Oblique.GenMinmod(1.5; ratio = ug), FACE_LS),
                            (Oblique.VanLeer(ratio = wideUg), FACE_LS))
        S = zeros(nc, 2)
        Oblique.convectionSource!(S, Oblique.LinearUpwind(limiter), gs, grid, W, flux, 1.3, ws, Oblique.SerialExec())
        @test maximum(abs, S[own, :] .- exact[own, :]) <= 1e-13 * maximum(abs, exact[own, :])
        S = zeros(nc, 2)
        Oblique.convectionSource!(S, Oblique.LinearUpwind(limiter), gs, grid, fill(3.0, nc, 2), flux, 1.3, ws,
                              Oblique.SerialExec())
        @test all(iszero, S)
      end
    end
  end
end

# The dye in the cavity under a 1D limiter from the face neighbours' gradient,
# the dye's front reaching the walls from about the 45th step, at a Courant
# number of one. Minmod's and van Albada's limiters keep it within its bounds to
# the solves' tolerance under backward Euler and BDF2, as Barth and Jespersen's
# limited gradient does, and van Leer's within 1e-4 (6.8e-7 and 3.1e-5); the
# cells beside the walls take their gradients fitted with the ghosts, without
# which a wall cell's ratio toward the cell across from the wall is one whatever
# the flow and the dye left its bounds by 1% by the 60th step and a fifth by the
# 400th. The wide stencil's smoothed gradient does not stand for the cell
# behind, and the dye leaves its bounds by percents (3.3% and 3.5%).
@asfunction @testset "A dye through the cavity within its bounds under a 1D limiter" begin
  box() = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
  ug = Oblique.UpwindGradient()
  dyeLimits(convection, td; gradient = FACE_LS) =
    dyeRange(stepRun!(dyeCavityRun(box(), limitedDyeProblem(convection; gradient = gradient),
                                   directPISO(timeDerivative = td)), 100))
  for td in (Oblique.BackwardEuler(), Oblique.BDF2())
    for limiter in (Oblique.Minmod(ratio = ug), Oblique.VanAlbada(ratio = ug))
      lo, hi = dyeLimits(Oblique.LinearUpwind(limiter), td)
      @test lo >= -1e-9 && hi <= 1 + 1e-9
    end
    lo, hi = dyeLimits(UPWIND_VANLEER, td)
    @test lo >= -1e-4 && hi <= 1 + 1e-4
  end
  wideRatio = Oblique.UpwindGradient(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  lo, hi = dyeLimits(Oblique.LinearUpwind(Oblique.VanLeer(ratio = wideRatio)), Oblique.BackwardEuler())
  @test lo < -0.01 && hi > 1.01
end

# Kovasznay's flow converges at second order under van Leer's limiter from the
# face neighbours' gradient on the box, a refined tree and a skewed grid, its
# error on the finer mesh at most Barth and Jespersen's limited gradient's on the
# wide stencil, as the drivers run it, and near the unlimited one's.
@asfunction @testset "Kovasznay flow at second order under a 1D limiter" begin
  meshes = (("box", n -> Oblique.CartesianGrid([n, 4n ÷ 3], [-0.5, -0.5], [1.0, 1.5]), (12, 24)),
            ("refined octree", l -> Oblique.OctreeGrid([-0.5, -0.5], [1.0, 1.5]; level = l,
                                                   maxLevel = l + 1, refine = (x, lv) -> x[1] < 0.0),
             (3, 4)),
            ("skewed unstructured", n -> skewedKovasznayGrid(n, 4n ÷ 3), (12, 24)))
  for (label, build, sizes) in meshes
    @testset "$label" begin
      coarse = kovasznayNorms(build(sizes[1]), UPWIND_VANLEER, Oblique.Corrected(); gradient = FACE_LS)
      fine   = kovasznayNorms(build(sizes[2]), UPWIND_VANLEER, Oblique.Corrected(); gradient = FACE_LS)
      bj     = kovasznayNorms(build(sizes[2]), Oblique.LinearUpwind(Oblique.BarthJespersen()), Oblique.Corrected())
      @test log2(coarse[2] / fine[2]) >= 1.75
      @test fine[2] <= 1.1 * bj[2]
    end
  end
end

# Every cell decides its face values from its own and its face neighbours'
# gradients, a cell beside a condition's fitted with the ghosts its piece holds,
# so with Jacobi at a fixed sweep count two and four ranks of the box, three of a
# refined tree and two of skewed quadrilaterals are the serial run bit for bit,
# the momentum and a dye under the limiter, BDF2 and the corrected face gradient.
@asfunction @testset "A 1D limiter's convection decomposed reproduces serial" begin
  jacobi  = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                     pressureSolver = Oblique.Jacobi(nSweeps = 200))
  problem = limitedDyeProblem(UPWIND_VANLEER; kappa = 0.01, faceGradient = Oblique.Corrected())
  depth   = Oblique.haloDepth(problem, jacobi)
  serialOf(g) = (integ = stepRun!(dyeCavityRun(g, problem, jacobi), 8);
                 (Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c in Oblique.ownedCells(g)), integ.t))
  box() = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  pieces = (("box", box, nR -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0];
                                                    nRanks = nR, procs = nR == 2 ? (2, 1) : (2, 2),
                                                    haloDepth = depth)), (2, 4)),
            ("refined tree", refinedCavityTree,
             nR -> (gg = refinedCavityTree();
                    Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = depth)), (3,)),
            ("skewed unstructured", skewedCavityGrid,
             nR -> (gg = skewedCavityGrid();
                    Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, nR); haloDepth = depth)), (2,)))
  for (name, gridOf, piecesOf, ranks) in pieces
    @testset "$name" begin
      ref, tS = serialOf(gridOf())
      for nR in ranks
        grids, world = piecesOf(nR)
        integs = [dyeCavityRun(g, problem, jacobi) for g in grids]
        Oblique.lockstep(world) do r
          stepRun!(integs[r], 8)
        end
        @test cavityWorst(ref, grids, integs) == 0.0
        @test all(integ.t == tS for integ in integs)
      end
    end
  end
end

# BDF2's previous level holds the source the limiter's face values make, so a
# run stopped, written, read and continued is the uninterrupted run bit for bit,
# on the box and a refined tree, and the serial file read on three ranks of the
# box writes the serial run's last file. The signature names the limiter and its
# ratio, so a file of Barth and Jespersen's limited gradient is refused.
@asfunction @testset "A 1D limiter's convection continues from a restart" begin
  dir     = mktempdir()
  problem = limitedDyeProblem(UPWIND_VANLEER; kappa = 0.01, faceGradient = Oblique.Corrected())
  box()   = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  jacobi  = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                     pressureSolver = Oblique.Jacobi(nSweeps = 200))
  for (name, gridOf, scheme) in (("box", box, directPISO(timeDerivative = Oblique.BDF2())),
                                 ("refined tree", refinedCavityTree, directPISO(timeDerivative = Oblique.BDF2())),
                                 ("box, Jacobi", box, jacobi))
    @testset "$name" begin
      d    = joinpath(dir, name)
      full = stepRun!(dyeCavityRun(gridOf(), problem, scheme), 8)
      Oblique.writeRestart(full, joinpath(d, "full"))
      half = stepRun!(dyeCavityRun(gridOf(), problem, scheme), 4)
      Oblique.writeRestart(half, joinpath(d, "half"))
      cont = dyeCavityRun(gridOf(), problem, scheme)
      Oblique.readRestart!(cont, joinpath(d, "half"), 4)
      stepRun!(cont, 4)
      Oblique.writeRestart(cont, joinpath(d, "cont"))
      @test cont.U == full.U
      @test restartBytes(joinpath(d, "cont"), 8) == restartBytes(joinpath(d, "full"), 8)
    end
  end

  d   = joinpath(dir, "box, Jacobi")
  dec = Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0]; nRanks = 3,
                                   haloDepth = Oblique.haloDepth(problem, jacobi))
  grids, world = Oblique.loopbackGrids(dec)
  integs = [dyeCavityRun(g, problem, jacobi) for g in grids]
  Oblique.lockstep(world) do r
    Oblique.readRestart!(integs[r], joinpath(d, "half"), 4)
    stepRun!(integs[r], 4)
    Oblique.writeRestart(integs[r], joinpath(d, "three"); shared = true)
  end
  @test restartBytes(joinpath(d, "three"), 8) == restartBytes(joinpath(d, "full"), 8)

  limited = limitedDyeProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()); kappa = 0.01,
                              faceGradient = Oblique.Corrected())
  other   = dyeCavityRun(box(), limited, jacobi)
  @test occursin("A strategy that selects the equation's behaviour differs",
                 refusalOf(() -> Oblique.readRestart!(other, joinpath(d, "half"), 4)))
end

# Every loop body of the convection is admissible on a device, allocates nothing
# and widens no float in Float32, beside walls on a refined tree and skewed
# quadrilaterals under BDF2 and the corrected face gradient, and a Float32 run
# follows the Float64 one.
@asfunction @testset "A 1D limiter's convection is admissible on a device, and in Float32" begin
  problem = limitedDyeProblem(UPWIND_VANLEER; kappa = 0.01, faceGradient = Oblique.Corrected())
  scheme  = directPISO(timeDerivative = Oblique.BDF2(),
                       momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-6))
  for gridOf in (refinedCavityTree, skewedCavityGrid)
    results = Dict{DataType,Vector{Float64}}()
    for T in (Float64, Float32)
      exec = Oblique.CheckedExec()
      g = gridOf()
      dyeCavityRun(g, problem, scheme)                        # attaches the cavity's walls
      integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * g.nCells; T = T), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, zero(T))
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? one(T) : zero(T)
      end
      stepRun!(integ, 4)
      results[T] = Float64.(vec(integ.U[Oblique.ownedCells(g), [1, 2, 4]]))
      rep = exec.report
      @test eltype(integ.U) === T && all(isfinite, integ.U)
      @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
      @test isempty(rep.widened) && isempty(Oblique.allocatingKernels(rep))
      @test Oblique.admissible(rep)
    end
    @test maximum(abs, results[Float32] .- results[Float64]) < 1e-4
  end
end

# ---------------------------------------------------------------------------
# LinearUpwind's gradient bounded at the faces' centroids, or direction by
# direction, or within a widened range.

const FACE_BOUNDS = (Oblique.BarthJespersen(points = Oblique.FaceCentroids()),
                     Oblique.MultiDirectional(Oblique.BarthJespersen()),
                     Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())),
                     Oblique.BarthJespersen(points = Oblique.FaceCentroids(), coefficient = 0.5))

# A linear field's limited gradient is the field's own at every owned cell
# beside no condition, on every mesh PISO runs on, under each of the bounds: its
# values at the vertices and at the faces' centroids lie within its neighbours'
# range wherever the least-squares gradient is exact. The signature names the
# points and the direction, and the default's is the string written before.
@asfunction @testset "LinearUpwind's gradient bounded at the faces or by direction: a linear field exact" begin
  for rec in FACE_BOUNDS
    @test Oblique.LinearUpwind(rec).limiter === rec
  end
  problem(rec) = Oblique.Problem(incompressible(2; passiveScalars = 1),
                             Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(rec),
                                                    gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  sig(rec) = Oblique.equationSignature(problem(rec), nothing, Float64, 2)
  @test occursin("convection LinearUpwind{BarthJespersen,Advective}", sig(Oblique.BarthJespersen()))
  @test occursin("convection LinearUpwind{MultiDirectional{BarthJespersen{FaceCentroids,1.0}},Advective}",
                 sig(FACE_BOUNDS[3]))
  @test Oblique.haloDepth(problem(FACE_BOUNDS[3]), directPISO()) == Oblique.haloDepth(problem(Oblique.BarthJespersen()), directPISO())

  function cutTree()
    g = cutCylinderTree(5)
    Oblique.embedBoundary!(g, CUT_CYLINDER; names = :body, redistribute = false)
    return g
  end
  meshes = (("box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.8])),
            ("graded box", () -> Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.8]; grading = (3.0, 0.5))),
            ("uniform tree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)),
            ("refined tree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 2, maxLevel = 4,
                                                  refine = (x, l) -> x[1] < 0.3 && x[2] < 0.4)),
            ("cut tree", cutTree),
            ("skewed quadrilaterals", () -> skewedSquare(8)),
            ("graded block mesh", () -> Oblique.UnstructGrid(Oblique.BlockMesh([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0],
                                          [Oblique.MeshBlock((1, 2, 3, 4), (8, 6); grading = (3.0, 0.5))]))),
            ("refined 3D tree", () -> Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2,
                                                     maxLevel = 3, refine = (x, l) -> x[1] < 0.5)),
            ("OpenFOAM's polyhedra", () -> Oblique.readPolyMesh(foamFixture("dualCube4"))),
            ("OpenFOAM's skewed hexahedra", () -> Oblique.readPolyMesh(foamFixture("skewed3D"))),
            ("OpenFOAM's prisms", () -> Oblique.readPolyMesh(foamFixture("prisms3D"))))
  for (name, build) in meshes
    @testset "$name" begin
      grid = build()
      D, nc = grid.dim, grid.nCells
      a    = ([0.7, -1.3, 0.4][1:D], [0.37, 0.61, -0.83][1:D])
      W    = [2.0 * k + dot(a[k], Oblique.valueLocation(grid, c)) for c = 1:nc, k = 1:2]
      inner = [c for c in Oblique.ownedCells(grid) if !Oblique.cellHasBoundary(grid, c)]
      @test length(inner) > 10
      ws = Oblique.Workspace(200 * nc)
      for rec in FACE_BOUNDS
        G = Oblique.velocityGradient!(zeros(nc, 2, D), Oblique.LeastSquares(Oblique.WideNeighbours()), grid, W, ws,
                                  Oblique.SerialExec())
        Oblique.limitGradient!(G, rec, grid, W, Oblique.SerialExec())
        @test maximum(abs(G[c, k, d] - a[k][d]) for c in inner, k = 1:2, d = 1:D) < 1e-12
      end
    end
  end
end

# Beside a condition the range holds the value at each of the cell's faces to
# it, the mean of the cell and its ghost: an inflow carrying a scalar
# of one into cells of zero puts one in the range of the cells beside it, not
# its ghost's two, and a slip wall, whose scalar has a zero gradient, the
# cell's own value; a cut cell's range is its cells'. A field linear along the
# walls' normals, every ghost holding it at its place, keeps its gradient in
# every owned cell under each of Barth and Jespersen's bounds, where the cells'
# range alone flattened it in the cells beside the walls.
@asfunction @testset "LinearUpwind's range beside a condition holds each condition face's value" begin
  g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [1.0]))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
  for s in (:top, :bottom); Oblique.setBC!(g, s, Oblique.SlipWall()); end
  problem = limitedDyeProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()); gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  integ = Oblique.init(problem, directPISO(), g; ws = Oblique.Workspace(200 * g.nCells),
                   control = Oblique.StepControl(cfl = 1.0))
  fill!(integ.U, 0.0)
  Oblique.sync!(integ)
  W    = integ.U[:, 4:4]
  mesh = Oblique.gridView(g)
  real = Oblique.realStateMask(g)
  own  = Oblique.ownedCells(g)
  inflow = [c for c in own if Oblique.cellCentroid(g, c)[1] < 1 / 8]
  walled = [c for c in own if Oblique.cellCentroid(g, c)[1] > 1 / 8 && Oblique.cellCentroid(g, c)[1] < 7 / 8 &&
                              Oblique.cellHasBoundary(g, c)]
  @test length(inflow) == 6 && length(walled) == 12
  @test maximum(W) == 2.0                                  # an inflow's ghost, 2 Z_in - Z
  @test all(Oblique.conditionFaceRange(mesh, real, W, c, 1, W[c, 1], W[c, 1]) == (0.0, 1.0) for c in inflow)
  @test all(Oblique.conditionFaceRange(mesh, real, W, c, 1, W[c, 1], W[c, 1]) == (0.0, 0.0) for c in walled)

  cut = cutCylinderTree(5)
  Oblique.embedBoundary!(cut, CUT_CYLINDER; names = :body, redistribute = false)
  cutMesh, cutReal = Oblique.gridView(cut), Oblique.realStateMask(cut)
  Wc = fill(3.0, cut.nCells, 1)
  cells = [c for c = 1:cut.nCells if Oblique.isCutCell(cut, c)]
  @test !isempty(cells)
  @test all(Oblique.conditionFaceRange(cutMesh, cutReal, Wc, c, 1, 0.5, 0.5) == (0.5, 0.5) for c in cells)

  for (name, grid) in (("box", Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])),
                       ("uniform tree", Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)))
    @testset "$name" begin
      nc = grid.nCells
      Wl = [Oblique.cellCentroid(grid, c)[2] for c = 1:nc, k = 1:1]
      ws = Oblique.Workspace(200 * nc)
      for rec in (Oblique.BarthJespersen(), FACE_BOUNDS[1:3]...)
        G = Oblique.velocityGradient!(zeros(nc, 1, 2), Oblique.LeastSquares(Oblique.WideNeighbours()), grid, Wl, ws,
                                  Oblique.SerialExec())
        Oblique.limitGradient!(G, rec, grid, Wl, Oblique.SerialExec())
        @test maximum(abs(G[c, 1, 1]) + abs(G[c, 1, 2] - 1) for c in Oblique.ownedCells(grid)) < 1e-12
      end
    end
  end
end

# The dye in the cavity, the momentum and the dye under the same convection
# from the wide stencil's gradient, at a Courant number of one. Barth and
# Jespersen's bound at the vertices keeps it within its bounds to the solves'
# tolerance (above); at the faces' centroids, which limit less, and direction by
# direction the deferred correction lets it out by up to 1e-3 at this step, as
# van Leer's and MC's limiters from the upwind gradient do.
@asfunction @testset "A dye through the cavity under a gradient bounded at the faces or by direction" begin
  box() = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
  for td in (Oblique.BackwardEuler(), Oblique.BDF2()), rec in FACE_BOUNDS[1:3]
    integ = stepRun!(dyeCavityRun(box(), limitedDyeProblem(Oblique.LinearUpwind(rec);
                                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours())),
                                  directPISO(timeDerivative = td)), 100)
    lo, hi = dyeRange(integ)
    @test lo >= -2e-3 && hi <= 1 + 2e-3
  end
end

# Every cell limits its gradient from its wide neighbours at its own points, a
# cell's faces in its own order, so with Jacobi at a fixed sweep count two and
# four ranks of the box, three of a refined tree and two of skewed
# quadrilaterals are the serial run bit for bit under the multidirectional
# bound at the faces' centroids, the momentum and a dye under it, BDF2 and the
# corrected face gradient.
@asfunction @testset "LinearUpwind's gradient bounded by direction decomposed reproduces serial" begin
  jacobi  = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                     pressureSolver = Oblique.Jacobi(nSweeps = 200))
  problem = limitedDyeProblem(Oblique.LinearUpwind(FACE_BOUNDS[3]); kappa = 0.01, faceGradient = Oblique.Corrected(),
                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  depth   = Oblique.haloDepth(problem, jacobi)
  serialOf(g) = (integ = stepRun!(dyeCavityRun(g, problem, jacobi), 8);
                 (Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c in Oblique.ownedCells(g)), integ.t))
  box() = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  pieces = (("box", box, nR -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([12, 12], [0.0, 0.0], [1.0, 1.0];
                                                    nRanks = nR, procs = nR == 2 ? (2, 1) : (2, 2),
                                                    haloDepth = depth)), (2, 4)),
            ("refined tree", refinedCavityTree,
             nR -> (gg = refinedCavityTree();
                    Oblique.loopbackOctreeGrids(gg, Oblique.mortonPartition(gg, nR); haloDepth = depth)), (3,)),
            ("skewed unstructured", skewedCavityGrid,
             nR -> (gg = skewedCavityGrid();
                    Oblique.loopbackUnstructGrids(gg, Oblique.bisectionPartition(gg, nR); haloDepth = depth)), (2,)))
  for (name, gridOf, piecesOf, ranks) in pieces
    @testset "$name" begin
      ref, tS = serialOf(gridOf())
      for nR in ranks
        grids, world = piecesOf(nR)
        integs = [dyeCavityRun(g, problem, jacobi) for g in grids]
        Oblique.lockstep(world) do r
          stepRun!(integs[r], 8)
        end
        @test cavityWorst(ref, grids, integs) == 0.0
        @test all(integ.t == tS for integ in integs)
      end
    end
  end
end

# Under BDF2 and the gradient bounded direction by direction at the faces'
# centroids within a widened range, a run stopped, written, read and continued
# is the uninterrupted run bit for bit on the box and a refined tree, its last
# file byte for byte. The signature names the bound, so a file of Barth and
# Jespersen's at the vertices is refused.
@asfunction @testset "LinearUpwind's gradient bounded by direction continues from a restart" begin
  dir     = mktempdir()
  bounded = Oblique.LinearUpwind(Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids(),
                                                                     coefficient = 0.5)))
  problem = limitedDyeProblem(bounded; kappa = 0.01, faceGradient = Oblique.Corrected(),
                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  @test occursin("convection LinearUpwind{MultiDirectional{BarthJespersen{FaceCentroids,0.5}},Advective}",
                 Oblique.equationSignature(problem, nothing, Float64, 2))
  box()   = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0])
  scheme  = directPISO(timeDerivative = Oblique.BDF2())
  for (name, gridOf) in (("box", box), ("refined tree", refinedCavityTree))
    @testset "$name" begin
      d    = joinpath(dir, name)
      full = stepRun!(dyeCavityRun(gridOf(), problem, scheme), 8)
      Oblique.writeRestart(full, joinpath(d, "full"))
      half = stepRun!(dyeCavityRun(gridOf(), problem, scheme), 4)
      Oblique.writeRestart(half, joinpath(d, "half"))
      cont = dyeCavityRun(gridOf(), problem, scheme)
      Oblique.readRestart!(cont, joinpath(d, "half"), 4)
      stepRun!(cont, 4)
      Oblique.writeRestart(cont, joinpath(d, "cont"))
      @test cont.U == full.U
      @test restartBytes(joinpath(d, "cont"), 8) == restartBytes(joinpath(d, "full"), 8)
    end
  end
  vertices = limitedDyeProblem(Oblique.LinearUpwind(Oblique.BarthJespersen()); kappa = 0.01,
                               faceGradient = Oblique.Corrected(), gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  other    = dyeCavityRun(box(), vertices, scheme)
  @test occursin("A strategy that selects the equation's behaviour differs",
                 refusalOf(() -> Oblique.readRestart!(other, joinpath(dir, "box", "half"), 4)))
end

# Every loop body of the bounded gradient is admissible on a device, allocates
# nothing and widens no float in Float32, the coefficient's widening included,
# beside walls on a refined tree and skewed quadrilaterals, and a Float32 run
# follows the Float64 one.
@asfunction @testset "LinearUpwind's gradient bounded at the faces is admissible on a device, and in Float32" begin
  scheme = directPISO(timeDerivative = Oblique.BDF2(),
                      momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-6))
  for rec in (FACE_BOUNDS[3], FACE_BOUNDS[4]), gridOf in (refinedCavityTree, skewedCavityGrid)
    problem = limitedDyeProblem(Oblique.LinearUpwind(rec); kappa = 0.01, faceGradient = Oblique.Corrected(),
                                gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
    results = Dict{DataType,Vector{Float64}}()
    for T in (Float64, Float32)
      exec = Oblique.CheckedExec()
      g = gridOf()
      dyeCavityRun(g, problem, scheme)                        # attaches the cavity's walls
      integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * g.nCells; T = T), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, zero(T))
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? one(T) : zero(T)
      end
      stepRun!(integ, 4)
      results[T] = Float64.(vec(integ.U[Oblique.ownedCells(g), [1, 2, 4]]))
      rep = exec.report
      @test eltype(integ.U) === T && all(isfinite, integ.U)
      @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
      @test isempty(rep.widened) && isempty(Oblique.allocatingKernels(rep))
      @test Oblique.admissible(rep)
    end
    @test maximum(abs, results[Float32] .- results[Float64]) < 1e-4
  end
end
