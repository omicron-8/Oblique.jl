# A cell's chemistry as a constant-volume adiabatic reactor for the stiff
# integrator: its Jacobian against a dual number through the whole rate code
# and against differences, Cantera's reactors through their ignition, what it
# conserves, and every cell of a run integrated, admissible on a device.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

function reactorOf(mech; T = Float64)
  source = Oblique.Kinetics(mech)
  gas    = Oblique.IdealGasMixture(mech)
  N      = length(mech.species)
  return Oblique.Reactor(source.table, gas, zeros(T, N), zeros(T, N)), source.molarMass, gas
end

# The state (c, T) of a mixture at (T, P, Y), and its density.
function reactorState(gas, W, T, P, Y)
  rho = P / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T)
  return [rho .* Y ./ W; T], rho
end

# The Jacobian column by column from a dual number seeded in each unknown and
# carried through the whole right-hand side.
function dualJacobian(rc, y)
  M = length(y)
  N = M - 1
  rd = Oblique.Reactor(rc.kin, rc.gas, zeros(Oblique.Dual{Float64}, N), zeros(Oblique.Dual{Float64}, N))
  J = zeros(M, M)
  for j = 1:M
    yd = [Oblique.Dual(y[i], i == j ? 1.0 : 0.0) for i = 1:M]
    J[:, j] = Oblique.partial.(Oblique.stiffRHS!(zeros(Oblique.Dual{Float64}, M), rd, yd))
  end
  return J
end

# The worst of a Jacobian's columns' sums weighted by the species' masses and
# by each element's atoms, each over the largest of its terms.
function invariantColumnSum(J, W, atoms)
  N = length(W)
  worst = 0.0
  for j in axes(J, 2), weights in (W, eachcol(atoms)...)
    terms = weights .* J[1:N, j]
    worst = max(worst, abs(sum(terms)) / max(maximum(abs, terms), floatmin()))
  end
  return worst
end

# The worst difference of two Jacobians over each row's largest entry.
rowDifference(A, B) = maximum(abs(A[i, j] - B[i, j]) / max(maximum(abs, B[i, :]), floatmin())
                              for i in axes(A, 1), j in axes(A, 2))

# ---------------------------------------------------------------------------
# The analytic Jacobian, its species' columns reaction by reaction and its
# temperature column a dual number's, equals a dual number carried through
# the whole rate code to round-off (measured 9e-16 at most) at Cantera's rate
# fixtures' states, every kind of reaction among them: elementary, three-body,
# falloff by Lindemann, Troe and SRI, chemically activated, PLOG and Chebyshev.
# Central differences agree to their own error. The right-hand side it
# returns is the plain one bit for bit. Every column's mass-weighted and
# element-weighted sums vanish to round-off (measured 1e-14 of the column's
# scale at most): each term is a reaction's derivative spread over its
# stoichiometry, which is what lets a Rosenbrock stage keep the density and
# each element exactly, and what an approximated term would break.
@asfunction @testset "The reactor's Jacobian" begin
  for (name, path) in RATE_MECHANISMS
    mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, path...))
    rc, W, gas = reactorOf(mech)
    _, states = readRateFixture(joinpath(CHEMISTRY_DATA, "cantera", "rates", name * ".txt"))
    M = length(W) + 1
    worst, sums = 0.0, 0.0
    for st in states
      y = [1000 .* st["C"] .+ 1e-12; st["T"]]
      J, du = zeros(M, M), zeros(M)
      Oblique.stiffJacobian!(J, du, rc, y)
      @test du == Oblique.stiffRHS!(zeros(M), rc, y)
      worst = max(worst, rowDifference(J, dualJacobian(rc, y)))
      sums = max(sums, invariantColumnSum(J, W, mech.atoms))
    end
    @test (name, worst <= 1e-13) == (name, true)
    @test (name, sums <= 1e-13) == (name, true)
  end
  mech = Oblique.readCantera(LI_MECHANISM)
  rc, W, gas = reactorOf(mech)
  fx = readReactorFixture(joinpath(CHEMISTRY_DATA, "cantera", "reactors", "hydrogen.txt"))
  st = fx["states"][2]
  y, _ = reactorState(gas, W, st.T, st.P, st.Y)
  y[1:end-1] .+= 1e-12
  M = length(y)
  J, du = zeros(M, M), zeros(M)
  Oblique.stiffJacobian!(J, du, rc, y)
  Jf = zeros(M, M)
  for j = 1:M
    h = 1e-7 * max(abs(y[j]), j == M ? 1.0 : 1e-6)
    yp, ym = copy(y), copy(y)
    yp[j] += h
    ym[j] -= h
    Jf[:, j] = (Oblique.stiffRHS!(zeros(M), rc, yp) .- Oblique.stiffRHS!(zeros(M), rc, ym)) ./ (2h)
  end
  @test rowDifference(J, Jf) <= 1e-4
end

# ---------------------------------------------------------------------------
# Cantera's constant-volume reactors integrated in pieces of a thousandth of
# their delay, restarted each from the last substep as a split step restarts
# them, by Rodas5P at rtol 1e-9: hydrogen and air at 1200 K on Li et al.'s
# mechanism and methane and air at 1600 K and 10 atm on GRI-Mech 3.0, the
# ignition delay within 1.5e-8 of Cantera's (the floor its interpolation
# between pieces sets), the states at the fixtures' fractions within 1e-11, the
# species' masses summing to the density and each element kept to round-off.
@asfunction @testset "Cantera's reactors through their ignition" begin
  for (name, path) in (("hydrogen", LI_MECHANISM), ("methane", GRI_MECHANISM))
    mech = Oblique.readCantera(path)
    rc, W, gas = reactorOf(mech)
    fx = readReactorFixture(joinpath(CHEMISTRY_DATA, "cantera", "reactors", name * ".txt"))
    N = length(W)
    M = N + 1
    y, rho = reactorState(gas, W, fx["T0"], fx["P0"], fx["Y0"])
    elements0 = mech.atoms' * y[1:N]
    method = Oblique.Rodas5P(rtol = 1e-9, atol = 1e-12)
    w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, M)), M)
    dt = fx["delay"] / 1000
    h, t, Tprev, delay, worst = dt, 0.0, y[M], NaN, 0.0
    for i = 1:1200
      out = Oblique.stiffIntegrate!(y, method, rc, dt, h, w)
      @test out.status == 0
      h = out.step
      t += dt
      if isnan(delay) && y[M] > fx["T0"] + 400
        delay = t - dt + (fx["T0"] + 400 - Tprev) / (y[M] - Tprev) * dt
      end
      Tprev = y[M]
      for s in fx["states"]
        if abs(t - s.f * fx["delay"]) < dt / 2
          worst = max(worst, abs(y[M] / s.T - 1), maximum(abs.(y[1:N] .* W ./ rho .- s.Y)))
        end
      end
    end
    @test (name, abs(delay / fx["delay"] - 1) <= 3e-8) == (name, true)
    @test (name, worst <= 1e-10) == (name, true)
    @test abs(sum(y[1:N] .* W) / rho - 1) <= 1e-13
    @test maximum(abs.(mech.atoms' * y[1:N] .- elements0) ./ max.(elements0, 1.0)) <= 1e-13
  end
end

# ---------------------------------------------------------------------------
# Mott, Oran and van Leer's alpha-QSS through the same ignitions, in pieces of
# a thousandth of the delay: at its default rtol 1e-3 within 1e-3 of Cantera's
# delay (measured 4.1e-4 for hydrogen and 5.0e-4 for methane), nearer at 1e-4
# (5.8e-5); the density and the energy kept to round-off by its closure, the
# concentrations scaled to the one and the temperature taken from the other,
# and each element only to the method's tolerance (1.3e-4 and 8.1e-4 at 1e-3,
# 8.0e-6 at 1e-4), the method conserving no linear invariant of its own.
@asfunction @testset "Alpha-QSS through Cantera's ignitions" begin
  for (name, path, tol, delayTol, elementTol) in (("hydrogen", LI_MECHANISM, 1e-3, 1e-3, 5e-4),
                                                  ("hydrogen", LI_MECHANISM, 1e-4, 1.5e-4, 2e-5),
                                                  ("methane", GRI_MECHANISM, 1e-3, 1e-3, 2e-3))
    mech = Oblique.readCantera(path)
    rc, W, gas = reactorOf(mech)
    fx = readReactorFixture(joinpath(CHEMISTRY_DATA, "cantera", "reactors", name * ".txt"))
    N, M = length(W), length(W) + 1
    y, rho = reactorState(gas, W, fx["T0"], fx["P0"], fx["Y0"])
    tab = gas.table
    energy(y) = sum(y[k] * Oblique.speciesEnergy(Oblique.TableColumn(tab.coefficients, k, Oblique.tableInterval(tab, y[M])),
                                             y[M], tab.nine, Oblique.MOLAR_GAS_CONSTANT) for k = 1:N)
    elements0, e0 = mech.atoms' * y[1:N], energy(y)
    method = Oblique.AlphaQSS(rtol = tol)
    w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, M)), M)
    dt = fx["delay"] / 1000
    h, t, Tprev, delay, ok = dt, 0.0, y[M], NaN, true
    for i = 1:1200
      out = Oblique.stiffIntegrate!(y, method, rc, dt, h, w)
      ok &= out.status == 0 && all(>=(0), y)
      h = out.step
      t += dt
      if isnan(delay) && y[M] > fx["T0"] + 400
        delay = t - dt + (fx["T0"] + 400 - Tprev) / (y[M] - Tprev) * dt
      end
      Tprev = y[M]
    end
    label = (name, tol)
    @test (label, ok, abs(delay / fx["delay"] - 1) <= delayTol) == (label, true, true)
    @test (label, abs(sum(y[1:N] .* W) / rho - 1) <= 1e-13, abs(energy(y) / e0 - 1) <= 1e-12) == (label, true, true)
    @test (label, maximum(abs.(mech.atoms' * y[1:N] .- elements0) ./ max.(elements0, 1.0)) <= elementTol) ==
          (label, true)
  end
end

# ---------------------------------------------------------------------------
# A 'Float32' state: hydrogen's reactor integrated cell by cell at Rodas5P's
# default tolerance in pieces of a thousandth of its delay, as a split step
# restarts it, ignites within 1e-5 of Cantera's delay (measured 3.7e-6, and
# methane's on GRI-Mech 3.0 8.7e-6), where 'Float64' is within 1.5e-8. A
# relative tolerance below an ulp of the state's type is refused by name, by
# 'reactCells!' and by 'Strang''s 'init': in 'Float32' at 1e-8 a methane
# reactor wandered until its 'maxSteps'.
@asfunction @testset "A Float32 reactor's ignition, and a tolerance it cannot reach" begin
  mech = Oblique.readCantera(LI_MECHANISM)
  fx = readReactorFixture(joinpath(CHEMISTRY_DATA, "cantera", "reactors", "hydrogen.txt"))
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech), source = Oblique.Kinetics(mech))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CellStates(),
                                                  gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  g = Oblique.CartesianGrid([2, 2], [0.0, 0.0], [1.0, 1.0])
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.SlipWall())
  end
  control = Oblique.StepControl(cfl = 0.4)
  integ = Oblique.init(problem, Oblique.SSPRK3(), g; ws = Oblique.Workspace(100_000; T = Float32), control = control)
  rho = fx["P0"] / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(fx["Y0"]))) * fx["T0"])
  for c = 1 : g.nCells
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], fx["T0"], fx["Y0"])
  end
  Oblique.sync!(integ)
  iT = Oblique.layout(physics).iT
  c = first(Oblique.ownedCells(g))
  substep = zeros(Float32, g.nCells)
  dt = fx["delay"] / 1000
  t, Tprev, delay, ok = 0.0, fx["T0"], NaN, true
  while isnan(delay) && t < 1.5 * fx["delay"]
    f = Oblique.reactCells!(Oblique.Rodas5P(), integ.problem.physics, integ.U, integ.V, dt, substep, g,
                        integ.data.ws, integ.exec)
    ok &= Oblique.succeeded(f)
    Oblique.sync!(integ)
    t += dt
    T = Float64(integ.V[c, iT])
    T > fx["T0"] + 400 && (delay = t - dt + (fx["T0"] + 400 - Tprev) / (T - Tprev) * dt)
    Tprev = T
  end
  @test ok && eltype(integ.U) === Float32
  @test abs(delay / fx["delay"] - 1) <= 1.0e-5
  @test_throws ErrorException Oblique.reactCells!(Oblique.Rodas5P(rtol = 1.0e-8), integ.problem.physics, integ.U, integ.V,
                                              dt, substep, g, integ.data.ws, integ.exec)
  strict = Oblique.Strang(Oblique.SSPRK3(); integrator = Oblique.Rodas5P(rtol = 1.0e-8))
  @test_throws ErrorException Oblique.init(problem, strict, g; ws = Oblique.Workspace(100_000; T = Float32), control = control)
  @test Oblique.init(problem, strict, g; ws = Oblique.Workspace(100_000), control = control) isa Oblique.Integrator
end

# ---------------------------------------------------------------------------
# Every owned cell of a run integrated as its own reactor ('reactCells!'): each
# cell the single reactor's integration bit for bit, the energy left as it
# was bit for bit, each cell's last substep kept; a method out of substeps
# reported as the run's failure; and the loop body admissible on a device under
# every method, allocating and widening nothing in Float32.
function reactingBox(mech, exec = Oblique.SerialExec(); T = Float64, arena = k -> Oblique.Workspace(k; T = T))
  gas = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 2, thermo = gas, source = Oblique.Kinetics(mech))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CellStates(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  grid = Oblique.CartesianGrid([6, 5], [0.0, 0.0], [0.01, 0.01])
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; exec = exec, ws = arena(2000 * grid.nFaces),
                   control = Oblique.StepControl(cfl = 0.4))
  Y = Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  U0 = zeros(T, size(integ.U)...)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    Tc = 1100.0 + 400.0 * exp(-sum(abs2, x .- 0.005) / 0.003^2)
    rho = 101325.0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * Tc)
    Oblique.setConservedFromPrimitive!(physics, U0, c, rho, [0.0, 0.0], Tc, Y)
  end
  copyto!(integ.U, U0)
  Oblique.sync!(integ)
  return integ
end

@asfunction @testset "Each cell a reactor" begin
  mech = Oblique.readCantera(LI_MECHANISM)
  integ = reactingBox(mech)
  physics, grid = integ.problem.physics, integ.grid
  L = Oblique.layout(physics)
  U0, V0 = copy(integ.U), copy(integ.V)
  rc, W, _ = reactorOf(mech)
  N, M = length(W), length(W) + 1
  cells = Oblique.ownedCells(grid)
  for method in (Oblique.AlphaQSS(), Oblique.Rodas5P(rtol = 1e-6, atol = 1e-12))
    copyto!(integ.U, U0)
    substep = zeros(grid.nCells)
    fail = Oblique.reactCells!(method, physics, integ.U, integ.V, 2e-5, substep, grid, integ.data.ws, integ.exec)
    @test Oblique.succeeded(fail)
    w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, M)), M)
    same = true
    for c in cells
      y = [U0[c, L.irhoY] ./ W; V0[c, L.iT]]
      out = Oblique.stiffIntegrate!(y, method, rc, 2e-5, 2e-5, w)
      same &= integ.U[c, L.irhoY] == y[1:N] .* W && substep[c] == out.step
    end
    @test (nameof(typeof(method)), same) == (nameof(typeof(method)), true)
    @test integ.U[cells, L.irhoEt] == U0[cells, L.irhoEt] && integ.U[cells, L.irho] == U0[cells, L.irho]
    @test all(substep[cells] .> 0)
  end
  method = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-12)
  Oblique.sync!(integ)
  @test maximum(integ.V[cells, L.iT]) > 2000.0

  tight = Oblique.Rodas4(maxSteps = 2)
  failed = zeros(grid.nCells)
  fail = Oblique.reactCells!(tight, physics, copy(U0), V0, 2e-5, failed, grid, integ.data.ws, integ.exec)
  @test !Oblique.succeeded(fail) && occursin("maxSteps", Oblique.describeFailure(fail))
  @test fail.cell == findfirst(c -> Oblique.isOwned(grid, c) && failed[c] < 0, 1:grid.nCells)
  @test fail.count == count(c -> Oblique.isOwned(grid, c) && failed[c] == -Oblique.STIFF_TOO_MANY, 1:grid.nCells)

  for (m, T) in ((Oblique.Rodas5P(rtol = 1e-4, atol = 1e-8), Float32), (Oblique.Rodas4(), Float64), (Oblique.ROS34PW2(), Float64),
                 (Oblique.SEULEX(), Float64), (Oblique.LinearlyImplicitEuler(), Float64),
                 (Oblique.AlphaQSS(), Float64), (Oblique.AlphaQSS(), Float32))
    checked = Oblique.CheckedExec()
    run = reactingBox(mech, checked; T = T)
    f = Oblique.reactCells!(m, run.problem.physics, run.U, run.V, 2e-6, zeros(T, run.grid.nCells), run.grid,
                        run.data.ws, run.exec)
    rep = checked.report
    label = (nameof(typeof(m)), T)
    @test (label, Oblique.succeeded(f), all(isfinite, run.U)) == (label, true, true)
    @test (label, isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)) == (label, true)
    @test (label, isempty(rep.widened), isempty(Oblique.allocatingKernels(rep))) == (label, true, true)
    @test Oblique.admissible(rep)
  end
  serial = reactingBox(mech)
  sub = zeros(serial.grid.nCells)
  Oblique.reactCells!(method, serial.problem.physics, serial.U, serial.V, 2e-5, sub, serial.grid, serial.data.ws, serial.exec)
  ex = Oblique.MirrorExec()
  mirror = reactingBox(mech, ex; arena = k -> Oblique.Workspace(Oblique.mirrorArena(k)))
  msub = Oblique.deviceStore(mirror.exec, zeros(mirror.grid.nCells))
  Oblique.reactCells!(method, mirror.problem.physics, mirror.U, mirror.V, 2e-5, msub, mirror.grid, mirror.data.ws, mirror.exec)
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end

# A backend that orders its cells by cost, as a device does, on the host.
struct CostOrderedExec <: Oblique.ExecutionBackend end
Oblique.ordersByCost(::CostOrderedExec, n::Integer, width::Integer) = true
Oblique.deviceStore(::CostOrderedExec, A) = A

# ---------------------------------------------------------------------------
# What a device's chemistry does differently, on the host: its cells in order
# of their last substep, the shortest first and those with none before them, a
# stable permutation of the owned cells; and its work arrays the rows of a
# block, each work item's numbers a stride apart, which integrate a cell to
# the bit of a contiguous buffer.
@asfunction @testset "A device's cell order and scratch layout" begin
  grid = Oblique.CartesianGrid([4, 3], [0.0, 0.0], [1.0, 1.0])
  owned = [c for c = 1:grid.nCells if Oblique.isOwned(grid, c)]
  h = zeros(grid.nCells)
  for (i, c) in enumerate(owned)
    h[c] = i % 4 == 0 ? 0.0 : 2.0^(-(i % 3) - 10)
  end
  order = Oblique.costOrder(grid, h, CostOrderedExec(), 13)
  @test sort(order) == owned
  key(c) = h[c] > 0 ? exponent(h[c]) : typemin(Int)
  @test issorted(order; by = c -> (key(c), c))
  @test Oblique.costOrder(grid, h, Oblique.SerialExec(), 13) == 1:grid.nCells

  mech = Oblique.readCantera(LI_MECHANISM)
  rc, W, gas = reactorOf(mech)
  N, M = length(W), length(W) + 1
  y0, _ = reactorState(gas, W, 1200.0, 101325.0, Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76]))
  for method in (Oblique.Rodas5P(), Oblique.AlphaQSS())
    ns = Oblique.stiffScratch(method, M)
    ws = Oblique.Workspace(10 * (ns + M))
    results = map((Oblique.ChunkColumns(), Oblique.ChunkRows())) do lay
      Oblique.releaseAll!(ws)
      scratch = Oblique.chunkScratch!(ws, lay, ns + M, 5)
      buf = Oblique.chunkSlice(scratch, lay, 3)
      w = Oblique.stiffWork(method, view(buf, 1:ns), M)
      y = view(buf, ns + 1 : ns + M)
      y .= y0
      out = Oblique.stiffIntegrate!(y, method, rc, 2e-5, 2e-5, w)
      (copy(y), out)
    end
    @test (nameof(typeof(method)), results[1] == results[2]) == (nameof(typeof(method)), true)

    # A work item integrates its cells one after another in the same arrays,
    # so nothing a cell leaves there may reach the next: which is what lets a
    # device give a work item any number of cells.
    y1, _ = reactorState(gas, W, 1500.0, 2.0e5, Oblique.composition(mech; X = ["H2" => 1.0, "O2" => 1.0, "AR" => 2.0]))
    Oblique.releaseAll!(ws)
    lay = Oblique.ChunkRows()
    buf = Oblique.chunkSlice(Oblique.chunkScratch!(ws, lay, ns + M, 5), lay, 3)
    w = Oblique.stiffWork(method, view(buf, 1:ns), M)
    y = view(buf, ns + 1 : ns + M)
    y .= y1
    Oblique.stiffIntegrate!(y, method, rc, 2e-5, 2e-5, w)
    y .= y0
    out = Oblique.stiffIntegrate!(y, method, rc, 2e-5, 2e-5, w)
    @test (nameof(typeof(method)), (copy(y), out) == results[1]) == (nameof(typeof(method)), true)
  end
end
