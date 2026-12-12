# The frozen mixture of thermally perfect gases in the compressible flow: every
# species transported with the density, the composition normalised at a face
# and clamped in the state, Roe's waves and the characteristic basis of the
# mixture, its restart, decomposed and on a device.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

using LinearAlgebra

# The message an error raises, or "" if none.
mixtureMessage(f) = try (f(); "") catch e; sprint(showerror, e) end

const H2O2_PATH = joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "h2o2.yaml")

function mixtureState(physics, rho, vel, T, Y; Z = Float64[])
  U = zeros(1, Oblique.nVars(physics))
  Oblique.setConservedFromPrimitive!(physics, U, 1, rho, vel, T, Y; Z = Z)
  return Oblique.SmallVec(Tuple(U[1, :]))
end

const MIXTURE_FLUXES = (Oblique.RoeFlux(), Oblique.HLLCFlux(), Oblique.HLLCLMFlux(), Oblique.AUSMFlux(), Oblique.AUSMPlusFlux(),
                        Oblique.SLAU2Flux(), Oblique.RusanovFlux(), Oblique.CentralUpwindFlux(), Oblique.KEEPFlux())

# Hydrogen and nitrogen against air, by mass.
mixtureFuel(mech) = Oblique.composition(mech; X = ["H2" => 1.0, "N2" => 1.0])
mixtureAir(mech)  = Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])

# ---------------------------------------------------------------------------
# The positivity limiter keeps every partial density non-negative beside the
# density and the pressure: hydrogen and argon driving oxygen and argon, each
# species absent on one side, under WENO-Z on the characteristics. A stage's
# update, read before the mixture's clamp, took a partial density to -2.2e-4
# within sixty steps without the limiter, and with it to -3.5e-19, the
# rounding of the partial densities of order 1e-2 beside it.
@asfunction @testset "The positivity limiter keeps every partial density non-negative" begin
  mech = Oblique.readCantera(H2O2_PATH)
  physics = Oblique.Euler(dim = 1, thermo = Oblique.IdealGasMixture(mech))
  L = Oblique.layout(physics)
  fuel = Oblique.composition(mech; X = ["H2" => 1.0, "AR" => 9.0])
  oxid = Oblique.composition(mech; X = ["O2" => 3.0, "AR" => 7.0])
  worst = map((Oblique.NoPositivityLimit(), Oblique.PositivityLimiter())) do positivity
    space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.WENOZ(projection = Oblique.Characteristic()),
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), positivity = positivity)
    grid = Oblique.CartesianGrid([100], [0.0], [1.0])
    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
    integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid)
    for c = 1:grid.nCells
      left = Oblique.cellCentroid(grid, c)[1] < 0.5
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, left ? 1.0 : 0.125, [0.0], left ? 1200.0 : 300.0,
                                     left ? fuel : oxid)
    end
    Oblique.sync!(integ)
    cells = Oblique.ownedCells(grid)
    F = zeros(size(integ.U))
    w = Inf
    for _ = 1:60
      Oblique.sync!(integ)
      dt = Oblique.stableTimeStep(integ)
      Oblique.rhs!(F, nothing, integ.U, integ.V, integ.t, dt, integ.problem, grid, integ.data.ws, integ.exec;
               fresh = true)
      w = min(w, minimum(integ.U[c, k] + dt * F[c, k] for c in cells, k in L.irhoY))
      Oblique.step!(integ, Inf)
    end
    w
  end
  @test worst[1] < -1.0e-4
  @test worst[2] >= -1.0e-17
end

# ---------------------------------------------------------------------------
# The gas fixes the composition's count: 'nScalars' is its species' by default,
# and another is refused. Every flux is consistent, a uniform state's flux the
# physical flux to round-off, and between two states the species' fluxes sum to
# the mass flux, each carried on it: within two ulps of it, measured.
@asfunction @testset "The mixture in the flow: its scalars and every flux" begin
  mech = Oblique.readCantera(H2O2_PATH)
  gas  = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 2, thermo = gas, passiveScalars = 1)
  @test Oblique.nComposition(physics) == 10 && Oblique.nVars(physics) == 15
  @test Oblique.Euler(dim = 2, thermo = gas, nScalars = 10) isa Oblique.NavierStokes{2,10,0}
  @test occursin("10 species", mixtureMessage(() -> Oblique.Euler(dim = 2, thermo = gas, nScalars = 1)))
  L = Oblique.layout(physics)
  fuel, air = mixtureFuel(mech), mixtureAir(mech)
  u = mixtureState(physics, 0.8, [120.0, -30.0], 900.0, 0.5 .* fuel .+ 0.5 .* air; Z = [0.3])
  v = Oblique.primitives(physics, u)
  F = Oblique.physicalFlux(physics, u, v)
  uL = mixtureState(physics, 0.3, [50.0, 10.0], 1500.0, fuel; Z = [1.0])
  uR = mixtureState(physics, 1.2, [-20.0, 5.0], 600.0, air; Z = [0.0])
  vL, vR = Oblique.primitives(physics, uL), Oblique.primitives(physics, uR)
  for flux in MIXTURE_FLUXES
    @testset "$(nameof(typeof(flux)))" begin
      G = Oblique.numericalFlux(flux, physics, u, v, u, v, 1.0)
      @test maximum(abs, G - F) <= 4 * eps() * maximum(abs, F)
      G = Oblique.numericalFlux(flux, physics, uL, vL, uR, vR, 1.0)
      @test abs(sum(G[L.irhoY]) - G[L.irho]) <= 4 * eps() * abs(G[L.irho])
    end
  end
end

# A 1D tube between two states of the h2o2 mixture, closed at both ends.
function mixtureTube(physics, flux, n, steps; WL, WR, recon = Oblique.VanLeer(), scheme = Oblique.MUSCLHancock())
  grid = Oblique.CartesianGrid([n], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.SlipWall())
  Oblique.setBC!(grid, :right, Oblique.SlipWall())
  space = Oblique.FiniteVolume(flux = flux, reconstruction = recon, gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  integ = testRun(Oblique.Problem(physics, space), scheme, grid)
  for c = 1:grid.nCells
    W = Oblique.cellCentroid(grid, c)[1] < 0.5 ? WL : WR
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, W[1], [W[2]], W[3], W[4])
  end
  Oblique.sync!(integ)
  for _ = 1:steps
    Oblique.step!(integ, Inf)
  end
  Oblique.sync!(integ)
  return integ, Oblique.ownedCells(grid)
end

speciesSum(integ, cells, L) =
  maximum(abs(sum(integ.U[c, L.irhoY]) - integ.U[c, L.irho]) / integ.U[c, L.irho] for c in cells)

# ---------------------------------------------------------------------------
# A contact at rest between hot fuel and cold air at one pressure stays at rest
# under the fluxes that hold one, to the temperature's rounding from the energy
# (its velocity 1.1e-12 m/s and its pressure 8.4e-15 of itself after 50 steps,
# measured); and on a shock tube of fuel at ten times the pressure, every
# flux keeps the species summing to the density to round-off (4.2e-15) and
# none negative.
@asfunction @testset "A contact at rest, and a shock tube's species" begin
  mech = Oblique.readCantera(H2O2_PATH)
  gas  = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 1, thermo = gas)
  L = Oblique.layout(physics)
  fuel, air = mixtureFuel(mech), mixtureAir(mech)
  p0, TL, TR = 1.0e5, 1500.0, 300.0
  rhoL = p0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(fuel))) * TL)
  rhoR = p0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(air))) * TR)
  for flux in (Oblique.RoeFlux(), Oblique.HLLCFlux(), Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux())
    integ, cells = mixtureTube(physics, flux, 100, 50; WL = (rhoL, 0.0, TL, fuel), WR = (rhoR, 0.0, TR, air))
    P = integ.V[cells, L.iP]
    @test (nameof(typeof(flux)), maximum(abs, integ.V[cells, L.iu[1]]) <= 1.0e-10) == (nameof(typeof(flux)), true)
    @test (maximum(P) - minimum(P)) <= 1.0e-13 * p0
    @test speciesSum(integ, cells, L) <= 1.0e-14
  end
  for flux in (Oblique.RoeFlux(), Oblique.HLLCFlux(), Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.RusanovFlux())
    integ, cells = mixtureTube(physics, flux, 200, 150; WL = (10 * rhoL, 0.0, TL, fuel), WR = (rhoR, 0.0, TR, air))
    @test (nameof(typeof(flux)), speciesSum(integ, cells, L) <= 1.0e-14) == (nameof(typeof(flux)), true)
    @test all(integ.U[c, k] >= 0 for c in cells, k in L.irhoY)
    @test maximum(integ.V[cells, L.iP]) > 3.0e5
  end
end

# A shear layer of the h2o2 mixture, fuel over air at one pressure, periodic
# along the flow, its interface bent by a sine, on a box reaching across its
# periodic sides through its halo, as a WENO's reach needs.
layerDecomposition(n, problem, scheme, nRanks) =
  Oblique.CartesianDecomposition([n, n], [0.0, 0.0], [1.0, 1.0]; nRanks = nRanks, procs = (1, nRanks),
                             periodic = (true, false), haloDepth = Oblique.haloDepth(problem, scheme))

function mixingLayer(mech, space, scheme, exec = Oblique.SerialExec(); n = 24, T = Float64,
                     arena = k -> Oblique.Workspace(k; T = T), grid = nothing, steps = 40)
  gas = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 2, thermo = gas)
  problem = Oblique.Problem(physics, space)
  g = grid === nothing ? Oblique.partitionedGrid(layerDecomposition(n, problem, scheme, 1), 0) : grid
  for k in keys(g.boundaryGroup)
    k in (:top, :bottom) && Oblique.setBC!(g, k, Oblique.SlipWall())
  end
  integ = Oblique.init(problem, scheme, g; exec = exec, ws = arena(300 * max(g.nCells, g.nFaces)),
                   control = Oblique.StepControl(cfl = 0.4))
  fuel, air = mixtureFuel(mech), mixtureAir(mech)
  U0 = zeros(T, size(integ.U)...)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    s = (1 + tanh((x[2] - 0.5 - 0.05 * sin(2pi * x[1])) / 0.04)) / 2
    Y = s .* fuel .+ (1 - s) .* air
    Tc = 300.0 + 900.0 * s
    rho = 1.0e5 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * Tc)
    Oblique.setConservedFromPrimitive!(physics, U0, c, rho, [400.0 * (2s - 1), 0.0], Tc, Y)
  end
  copyto!(integ.U, U0)
  Oblique.sync!(integ)
  for _ = 1 : steps
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  return integ
end

const LAYER_SPACES = (("HLLC, Barth and Jespersen's limiter",
                       Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                        gradient = Oblique.LeastSquares(Oblique.WideNeighbours())), Oblique.MUSCLHancock()),
                      ("Roe, WENO-Z on the characteristics",
                       Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.WENOZ(projection = Oblique.Characteristic()),
                                        gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())), Oblique.SSPRK3()))

# ---------------------------------------------------------------------------
# Through a mixing layer the species sum to the density to round-off and none is
# negative, under a limited reconstruction and under WENO-Z, which keeps
# neither the sum nor the sign at a face: the face's composition is normalised
# before the flux and the state's clamped.
@asfunction @testset "The species summing to the density through a mixing layer" begin
  mech = Oblique.readCantera(H2O2_PATH)
  for (name, space, scheme) in LAYER_SPACES
    @testset "$name" begin
      integ = mixingLayer(mech, space, scheme)
      L = Oblique.layout(integ.problem.physics)
      cells = Oblique.ownedCells(integ.grid)
      @test all(isfinite, integ.U)
      @test speciesSum(integ, cells, L) <= 1.0e-14
      @test all(integ.U[c, k] >= 0 for c in cells, k in L.irhoY)
    end
  end
end

# ---------------------------------------------------------------------------
# A mixture through a regrid: refined and coarsened twice about a mixing layer,
# the species still sum to the density to round-off and none is negative, and
# the density's and each species' total over the domain are kept to the sums'
# rounding (measured 4.8e-15 and 2.3e-14 of the density's);
# a uniform mixture refined over half the domain is unchanged exactly. The
# linear prolongation limits the density and the partial densities by one
# factor, the smallest of theirs: each by its own, two regrids left the sum
# 5.6% off the density.
@asfunction @testset "A mixture through a regrid" begin
  mech = Oblique.readCantera(H2O2_PATH)
  gas = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 2, thermo = gas)
  L = Oblique.layout(physics)
  space = LAYER_SPACES[1][2]
  fuel, air = mixtureFuel(mech), mixtureAir(mech)
  columns = (L.irho, L.irhoY...)
  totals(integ) = (cells = Oblique.ownedCells(integ.grid);
                   [sum(Oblique.cellVolume(integ.grid, c) * integ.U[c, k] for c in cells) for k in columns])
  for (label, uniform) in (("a mixing layer", false), ("a uniform mixture", true))
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 6)
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, Oblique.SlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), g; ws = Oblique.Workspace(2_000_000),
                     control = Oblique.StepControl(cfl = 0.4))
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      s = uniform ? 0.3 : (1 + tanh((x[1] - 0.5 - 0.1 * sin(2pi * x[2])) / 0.03)) / 2
      Y = s .* fuel .+ (1 - s) .* air
      Tc = 300.0 + 900.0 * s
      rho = 1.0e5 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * Tc)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], Tc, Y)
    end
    Oblique.sync!(integ)
    u0 = integ.U[first(Oblique.ownedCells(g)), :]
    before = totals(integ)
    criterion = uniform ? Oblique.FunctionCriterion((x, level) -> x[1] < 0.5 ? 1.0 : 0.0) :
                          Oblique.JumpCriterion(s -> view(s.V, :, L.iY[1]))
    ad = Oblique.Adaptation(criterion = criterion, refineAbove = 0.05, coarsenBelow = 0.01, minLevel = 3,
                        maxLevel = 6)
    for _ = 1 : 2
      Oblique.regrid!(integ, ad)
    end
    cells = Oblique.ownedCells(integ.grid)
    @test length(cells) != 256
    @test (label, speciesSum(integ, cells, L) <= 1.0e-14) == (label, true)
    @test all(integ.U[c, k] >= 0 for c in cells, k in L.irhoY)
    after = totals(integ)
    drift = maximum(abs(a - b) for (a, b) in zip(after, before)) / before[1]
    @test (label, drift <= 1.0e-13) == (label, true)
    uniform && @test all(integ.U[c, :] == u0 for c in cells)
  end
end

# ---------------------------------------------------------------------------
# The one-step gas frozen, and the same gas as a mixture of its two species,
# run alike: a hot burnt kernel in fresh gas under first-order Roe, Roe and HLLC
# with Barth and Jespersen's limiter on the primitive variables, Rusanov's flux
# with MC's and KEEP's on the cells' states, to round-off (at most 6e-13 of
# each field's scale, measured). Their burnt fraction's and fresh fraction's
# slopes are mirror images there. A limited reconstruction of the conserved
# variables limits the two partial densities apart, which the face's
# normalisation then joins: a different scheme, 1e-2 apart at the front on 200
# cells under Roe and van Leer's limiter.
function oneStepKernel(physics, Yof, space, scheme, dim)
  n = dim == 1 ? 200 : 32
  grid = Oblique.CartesianGrid(fill(n, dim), zeros(dim), ones(dim))
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end
  integ = testRun(Oblique.Problem(physics, space), scheme, grid; endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    r = sqrt(sum(abs2, Oblique.cellCentroid(grid, c) .- 0.4))
    rho, T, Yb = r < 0.25 ? (2.0, 2400.0, 1.0) : (1.0, 300.0, 0.1)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, zeros(dim), T, Yof(Yb))
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 2.0e-4)
  return integ, Oblique.ownedCells(grid)
end

@asfunction @testset "The one-step gas as two species: its runs" begin
  mix = Oblique.IdealGasMixture(oneStepMechanism(ONE_STEP_GAS))
  ls  = Oblique.LeastSquares(Oblique.WideNeighbours())
  cases = ((Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.CellStates(), gradient = ls),
            Oblique.EulerExplicit(), 2),
           (Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(), gradient = ls,
                             reconstructVars = Oblique.PrimitiveVars()), Oblique.SSPRK2(), 2),
           (Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(), gradient = ls,
                             reconstructVars = Oblique.PrimitiveVars()), Oblique.SSPRK2(), 2),
           (Oblique.FiniteVolume(flux = Oblique.RusanovFlux(), reconstruction = Oblique.MC(), gradient = ls,
                             reconstructVars = Oblique.PrimitiveVars()), Oblique.SSPRK2(), 1),
           (Oblique.FiniteVolume(flux = Oblique.KEEPFlux(), reconstruction = Oblique.CellStates(), gradient = ls),
            Oblique.SSPRK3(), 1))
  for (space, scheme, dim) in cases
    @testset "$(nameof(typeof(space.flux))), $(nameof(typeof(space.reconstruction))), $(dim)D" begin
      p1 = Oblique.Euler(dim = dim, thermo = ONE_STEP_GAS, nScalars = 1)
      p2 = Oblique.Euler(dim = dim, thermo = mix)
      i1, cells = oneStepKernel(p1, Yb -> [Yb], space, scheme, dim)
      i2, _     = oneStepKernel(p2, Yb -> [1 - Yb, Yb], space, scheme, dim)
      L1, L2 = Oblique.layout(p1), Oblique.layout(p2)
      @test i1.step == i2.step && i1.t == i2.t
      apart(a, b) = maximum(abs, a - b) / maximum(abs, a)
      @test apart(i1.U[cells, 1], i2.U[cells, 1]) <= 1.0e-11
      @test apart(i1.V[cells, L1.iP], i2.V[cells, L2.iP]) <= 1.0e-11
      @test apart(i1.V[cells, L1.iu[1]], i2.V[cells, L2.iu[1]]) <= 1.0e-11
      @test maximum(abs, i1.V[cells, L1.iY[1]] - i2.V[cells, L2.iY[2]]) <= 1.0e-11
    end
  end
end

# ---------------------------------------------------------------------------
# The characteristic basis of a thermally perfect mixture: Roe's waves with the
# energy at fixed pressure the mixture's, its frozen sound speed 'kappa (h -
# e_rho)' the gas's 'gamma R T'. The left eigenvectors invert the right ones to
# round-off of the terms each product sums, and each right one is an
# eigenvector of the flux Jacobian, a fourth-order difference of the physical
# flux, with two, ten and 53 species and a passive scalar, in 1D and 3D.
@asfunction @testset "The characteristic basis of a mixture" begin
  gri = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "gri30", "gri30.yaml"))
  h2o2 = Oblique.readCantera(H2O2_PATH)
  cases = ((Oblique.IdealGasMixture(oneStepMechanism(ONE_STEP_GAS)), [0.3, 0.7]),
           (Oblique.IdealGasMixture(h2o2), [0.02, 0.001, 0.002, 0.2, 0.01, 0.05, 0.003, 0.001, 0.013, 0.7]),
           (Oblique.IdealGasMixture(gri), Oblique.composition(gri; X = ["CH4" => 1.0, "O2" => 2.0, "N2" => 7.52,
                                                               "OH" => 0.01, "CO2" => 0.1])))
  for (gas, Y) in cases, dim in (1, 3)
    @testset "$(length(Y)) species, $(dim)D" begin
      physics = Oblique.Euler(dim = dim, thermo = gas, passiveScalars = 1)
      u = mixtureState(physics, 1.3, [120.0, -40.0, 15.0][1:dim], 1700.0, Y; Z = [0.4])
      v = Oblique.primitives(physics, u)
      N = Oblique.nVars(physics)
      L = Oblique.layout(physics)
      b = Oblique.characteristicBasis(physics, u, v)
      e(j) = Oblique.SmallVec(ntuple(k -> k == j ? 1.0 : 0.0, N))
      R  = hcat([collect(Oblique.fromCharacteristic(b, e(j))) for j = 1:N]...)
      Lm = hcat([collect(Oblique.toCharacteristic(b, e(j))) for j = 1:N]...)
      @test all(abs.(Lm * R - I) .<= 1e-13 .* (abs.(Lm) * abs.(R)))
      @test all(abs.(R * Lm - I) .<= 1e-13 .* (abs.(R) * abs.(Lm)))
      flux(q) = (s = Oblique.SmallVec(Tuple(q)); collect(Oblique.physicalFlux(physics, s, Oblique.primitives(physics, s))))
      A = zeros(N, N)
      for j = 1:N
        h = 1e-4 * max(abs(u[j]), 1.0)
        q(m) = (x = collect(u); x[j] += m * h; x)
        A[:, j] = (8 * (flux(q(1)) - flux(q(-1))) - (flux(q(2)) - flux(q(-2)))) / (12h)
      end
      lam = fill(v[L.iu[1]], N)
      lam[L.irhou[1]], lam[L.irhoEt] = v[L.iu[1]] - b.c, v[L.iu[1]] + b.c
      @test all(maximum(abs, A * R[:, j] - lam[j] * R[:, j]) <= 1e-6 * maximum(abs, A * R[:, j]) for j = 1:N)
      Yv = Oblique.SmallVec(ntuple(k -> v[L.iY[k]], length(L.iY)))
      @test b.c ≈ Oblique.soundSpeed(gas; rho = u[L.irho], p = v[L.iP], T = v[L.iT], Y = Yv) rtol = 1e-14
    end
  end
end

# ---------------------------------------------------------------------------
# A restart names the gas by its species' count and its tables' CRC32: a run
# stopped and continued from its file is the uninterrupted run bit for bit, and
# a mechanism whose one coefficient differs is refused, naming both signatures.
@asfunction @testset "A restart names the mechanism" begin
  mech = Oblique.readCantera(H2O2_PATH)
  space, scheme = LAYER_SPACES[1][2], LAYER_SPACES[1][3]
  whole = mixingLayer(mech, space, scheme; n = 16, steps = 8)
  half  = mixingLayer(mech, space, scheme; n = 16, steps = 4)
  dir = mktempdir()
  Oblique.writeRestart(half, dir)
  sig = Oblique.equationSignature(half.problem, half.scheme, Float64, 2)
  @test occursin(r"thermo IdealGasMixture\{10,crc [0-9a-f]{8}\}", sig)
  cont = mixingLayer(mech, space, scheme; n = 16, steps = 0)
  Oblique.readRestart!(cont, dir, 4)
  for _ = 1:4
    Oblique.step!(cont)
  end
  Oblique.sync!(cont)
  @test cont.U == whole.U && cont.t == whole.t

  t = mech.thermo[1]
  c = copy(t.coefficients)
  c[3, 1] *= 1 + 1e-12
  thermo = copy(mech.thermo)
  thermo[1] = Oblique.NASAPolynomials(t.ranges, c, t.nine, t.referencePressure)
  other = Oblique.Mechanism(mech.name, mech.elements, mech.atomicMass, mech.species, mech.atoms, mech.molarMass,
                        thermo)
  @test Oblique.stableName(Oblique.IdealGasMixture(other)) != Oblique.stableName(Oblique.IdealGasMixture(mech))
  wrong = mixingLayer(other, space, scheme; n = 16, steps = 0)
  @test occursin("IdealGasMixture", mixtureMessage(() -> Oblique.readRestart!(wrong, dir, 4)))
end

# ---------------------------------------------------------------------------
# Decomposed on two ranks a mixing layer is the one-rank run bit for bit, under
# WENO-Z on the characteristics, whose faces the normalisation acts on.
@asfunction @testset "A decomposed mixture run reproduces serial" begin
  mech = Oblique.readCantera(H2O2_PATH)
  _, space, scheme = LAYER_SPACES[2]
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech)), space)
  one = mixingLayer(mech, space, scheme; n = 16, steps = 6)
  ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
  grids, world = Oblique.loopbackGrids(layerDecomposition(16, problem, scheme, 2))
  integs = Vector{Any}(undef, length(grids))
  Oblique.lockstep(world) do r
    integs[r] = mixingLayer(mech, space, scheme; grid = grids[r], steps = 6)
  end
  @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(gr, c)] for (r, gr) in enumerate(grids)
            for c in Oblique.ownedCells(gr))
end

# ---------------------------------------------------------------------------
# A mixture's run could run on a device: under 'CheckedExec' every loop body is
# admissible, allocates nothing and widens nothing in 'Float32', on the box under
# both spaces and the positivity limiter and on a cut tree; under 'MirrorExec'
# nothing a body reads is the
# host's, the gas's tables in the workspace's storage, and the run is serial's.
@asfunction @testset "A mixture's loop bodies could run on a device" begin
  mech = Oblique.readCantera(H2O2_PATH)
  cutTree() = (g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, periodic = (true, false));
               Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.3], 0.1; tag = 1); names = Dict(Int8(1) => :body));
               Oblique.setBC!(g, :body, Oblique.SlipWall()); g)
  rows = ((LAYER_SPACES[1][2], LAYER_SPACES[1][3], nothing),
          (LAYER_SPACES[2][2], LAYER_SPACES[2][3], nothing),
          (LAYER_SPACES[1][2], LAYER_SPACES[1][3], cutTree),
          (Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.WENOZ(projection = Oblique.Characteristic()),
                            gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), positivity = Oblique.PositivityLimiter()),
           Oblique.SSPRK3(), nothing))
  for (space, scheme, gridOf) in rows
    checked = Oblique.CheckedExec()
    integ = mixingLayer(mech, space, scheme, checked; n = 12, T = Float32, steps = 3,
                        grid = gridOf === nothing ? nothing : gridOf())
    rep = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
  space, scheme = LAYER_SPACES[1][2], LAYER_SPACES[1][3]
  serial = mixingLayer(mech, space, scheme; n = 12, steps = 3)
  ex     = Oblique.MirrorExec()
  mirror = mixingLayer(mech, space, scheme, ex; n = 12, steps = 3, arena = k -> Oblique.Workspace(Oblique.mirrorArena(k)))
  @test mirror.problem.physics.thermo.table.coefficients isa Oblique.MirrorArray
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end

