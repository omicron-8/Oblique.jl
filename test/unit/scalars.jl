# The scalar block: the composition the gas sees and the passive scalars it
# does not.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const REACTING_GAS    = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
const REACTION        = Oblique.OneStepReaction(A = 1.0e5, Ta = 1.0e4)

# ---------------------------------------------------------------------------
# The first 'nScalars' scalars are the composition, and the 'passiveScalars'
# after them are seen by nothing but the flux that carries them. The layout
# names both blocks and the whole, the signature names the passive count where
# there is one, and an inflow condition states the passive scalars it imposes.
@asfunction @testset "The scalar layout" begin
  tracer = Oblique.Euler(dim = 2, thermo = TEST_GAS, passiveScalars = 2)
  L = Oblique.layout(tracer)
  @test Oblique.nVars(tracer) == 6 && Oblique.nPrims(tracer) == 8
  @test L.irhoS == 5:6 && isempty(L.irhoY) && L.irhoZ == 5:6
  @test L.iS == 7:8 && isempty(L.iY) && L.iZ == 7:8
  @test Oblique.nComposition(tracer) == 0

  both = Oblique.Euler(dim = 1, thermo = REACTING_GAS, nScalars = 1, passiveScalars = 1,
                   source = REACTION)
  L = Oblique.layout(both)
  @test L.irhoS == 4:5 && L.irhoY == 4:4 && L.irhoZ == 5:5
  @test L.iS == 6:7 && L.iY == 6:6 && L.iZ == 7:7
  @test Oblique.nComposition(both) == 1
  @test Oblique.Euler(dim = 2, thermo = TEST_GAS) isa Oblique.NavierStokes{2,0,0}
  @test_throws ErrorException Oblique.Euler(dim = 2, thermo = TEST_GAS, passiveScalars = -1)

  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanAlbada(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  sig(p) = Oblique.equationSignature(Oblique.Problem(p, space), Oblique.EulerExplicit(), Float64, 2)
  @test occursin("; scalars 0;", sig(Oblique.Euler(dim = 2, thermo = TEST_GAS)))
  @test occursin("; scalars 2, passive 2;", sig(tracer))

  # An inflow imposes the passive scalars, so it must state them.
  @test_throws ErrorException Oblique.checkBoundarySizes(
    Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [10.0, 0.0]), tracer)
  @test Oblique.checkBoundarySizes(
    Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [10.0, 0.0], Z = [0.0, 1.0]),
    tracer) === nothing
  @test_throws ErrorException Oblique.checkBoundarySizes(
    Oblique.TotalPressure(totalPressure = 1.1e5, totalTemperature = 300.0, velocity = [1.0, 0.0],
                      Z = [1.0]), tracer)

  # The reaction advances the composition's one scalar, and a passive scalar is
  # not one.
  wrong = Oblique.Euler(dim = 1, thermo = REACTING_GAS, passiveScalars = 1, source = REACTION)
  @test_throws ErrorException Oblique.sourceTerm!(REACTION, wrong, zeros(3, 4), zeros(3, 6),
                                              zeros(3, 4), trues(3), Oblique.SerialExec())
end

# ---------------------------------------------------------------------------
# A passive scalar changes nothing else. A reacting shock tube with two tracers
# beside its progress variable reproduces, bit for bit, the flow and the
# composition of the same tube without them, and its step sizes; the tracers
# are conserved in the closed tube; and the gas's clamp, which holds the
# progress variable in [0, 1], leaves a tracer outside that range alone.
@asfunction @testset "A passive scalar rides along" begin
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanAlbada(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  function tube(nZ; steps = 30)
    physics = Oblique.Euler(dim = 2, nScalars = 1, passiveScalars = nZ, thermo = REACTING_GAS,
                        source = REACTION)
    grid = Oblique.CartesianGrid([20, 8], [0.0, 0.0], [1.0, 0.5])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.SlipWall())
    end
    integ = testRun(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid; cfl = 0.4)
    for c = 1 : grid.nCells
      x = Oblique.cellCentroid(grid, c)
      rho, T = x[1] < 0.5 ? (1.0, 1500.0) : (1.2, 300.0)
      Z = [1.5 + sin(6 * x[1]) * cos(3 * x[2]), -0.25 + x[2]][1:nZ]
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], T, [0.0]; Z = Z)
    end
    Oblique.sync!(integ)
    dts = Float64[]
    for _ = 1 : steps
      Oblique.step!(integ)
      push!(dts, integ.dt)
    end
    own = [Oblique.isOwned(grid, c) for c = 1 : grid.nCells]
    return integ, own, dts
  end

  plain, own, dts0  = tube(0)
  traced, _, dts1   = tube(2)
  L0, L1 = Oblique.layout(plain.physics), Oblique.layout(traced.physics)
  @test dts1 == dts0
  @test traced.U[own, 1:L1.irhoY[end]] == plain.U[own, 1:L0.irhoY[end]]

  # Conserved in the closed tube, and not clamped to the progress variable's range.
  vol = [Oblique.cellVolume(traced.grid, c) for c = 1 : traced.grid.nCells]
  ZoverV(integ, k) = sum(integ.U[own, k] .* vol[own])
  fresh, _, _ = tube(2; steps = 0)
  scale(k) = sum(abs.(fresh.U[own, k]) .* vol[own])      # the second tracer's total is zero
  for k in L1.irhoZ
    @test abs(ZoverV(traced, k) - ZoverV(fresh, k)) <= 1.0e-13 * scale(k)
  end
  Z = traced.V[own, L1.iZ]
  @test maximum(Z[:, 1]) > 1.0 && minimum(Z[:, 2]) < 0.0
end

# ---------------------------------------------------------------------------
# A uniform passive scalar stays uniform through a shock tube, shock, contact
# and expansion included: every wave of the flux carries it with the mass. With
# Roe's acoustic waves leaving the scalar behind, it did not.
@asfunction @testset "A uniform passive scalar stays uniform" begin
  for flux in (Oblique.RoeFlux(), Oblique.AUSMFlux())
    physics = Oblique.Euler(dim = 2, thermo = TEST_GAS, passiveScalars = 1)
    space   = Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.VanAlbada(),
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
    grid = Oblique.CartesianGrid([30, 6], [0.0, 0.0], [1.0, 0.2])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.SlipWall())
    end
    integ = testRun(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid; cfl = 0.4)
    for c = 1 : grid.nCells
      x = Oblique.cellCentroid(grid, c)
      rho, T = x[1] < 0.5 ? (4.0, 400.0) : (1.0, 300.0)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], T, Float64[];
                                     Z = [0.25])
    end
    Oblique.sync!(integ)
    for _ = 1 : 40
      Oblique.step!(integ)
    end
    own = [Oblique.isOwned(grid, c) for c = 1 : grid.nCells]
    L = Oblique.layout(physics)
    @test maximum(abs, integ.V[own, L.iZ[1]] .- 0.25) < 1.0e-14
  end
end

# ---------------------------------------------------------------------------
# Fick's law: a passive scalar at rest in a uniform gas diffuses as the heat
# equation's Gaussian, at second order in space, and moves nothing else: the
# velocity and the temperature stay exactly what they were.
function fickRun(n; D = 1.0, tEnd = 6.25e-4, thermo = TEST_GAS, nScalars = 0, passive = 1,
                 field = x -> [exp(-((x - 0.5) / 0.05)^2)])
  physics = Oblique.NavierStokes(dim = 1, thermo = thermo, nScalars = nScalars,
                             passiveScalars = passive,
                             transport = Oblique.FickianDiffusion(diffusivity = D))
  space   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanAlbada(),
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                             faceGradient = Oblique.Corrected())
  grid = Oblique.CartesianGrid([n], [0.0], [1.0])
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end
  integ = testRun(Oblique.Problem(physics, space), Oblique.EulerExplicit(), grid; cfl = 0.4)
  for c = 1 : grid.nCells
    S = field(Oblique.cellCentroid(grid, c)[1])
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [0.0], 300.0, S[1:nScalars];
                                   Z = S[nScalars+1:end])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  return integ
end

@asfunction @testset "Species diffusion" begin
  D, sigma = 1.0, 0.05
  exact(x, t) = sigma / sqrt(sigma^2 + 4 * D * t) * exp(-(x - 0.5)^2 / (sigma^2 + 4 * D * t))
  errs = Float64[]
  for n in (100, 200)
    integ = fickRun(n)
    g, L  = integ.grid, Oblique.layout(integ.physics)
    own   = [c for c = 1 : g.nCells if Oblique.isOwned(g, c)]
    push!(errs, maximum(abs(integ.V[c, L.iZ[1]] - exact(Oblique.cellCentroid(g, c)[1], integ.t))
                        for c in own))
    @test all(iszero, integ.V[own, L.iu[1]])
    @test all(==(300.0), integ.V[own, L.iT])
  end
  @test errs[2] < 2.0e-3
  @test errs[1] / errs[2] > 3.0

  # Nothing to diffuse is refused.
  noScalars = Oblique.Problem(Oblique.NavierStokes(dim = 1, thermo = TEST_GAS,
                                           transport = Oblique.FickianDiffusion(diffusivity = D)),
                          Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanAlbada(),
                                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                                           faceGradient = Oblique.Corrected()))
  @test_throws ErrorException Oblique.checkProblem(noScalars, Oblique.EulerExplicit())
end

# ---------------------------------------------------------------------------
# A species carries its enthalpy. On the reacting gas with the same heat
# capacity burnt as unburnt, a progress variable diffusing at uniform
# temperature and pressure must leave the temperature uniform: the energy its
# flux carries, -Q J, is exactly what the composition's change of chemical
# energy asks for. Without it the temperature would move by Q dY / cv, some
# 140 K here.
@asfunction @testset "A diffusing species carries its enthalpy" begin
  gas   = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
  integ = fickRun(100; thermo = gas, nScalars = 1, passive = 0,
                  field = x -> [0.5 * exp(-((x - 0.5) / 0.05)^2)])
  g, L = integ.grid, Oblique.layout(integ.physics)
  own  = [c for c = 1 : g.nCells if Oblique.isOwned(g, c)]
  @test maximum(abs, integ.V[own, L.iT] .- 300.0) < 1.0e-8
  @test maximum(abs, integ.V[own, L.iu[1]]) < 1.0e-8
  @test maximum(integ.V[own, L.iY[1]]) < 0.45            # it did diffuse
end

# ---------------------------------------------------------------------------
# Transport models compose by adding their face fluxes: viscosity and heat
# conduction beside species diffusion. The composite's flux is its members'
# sum bit for bit, each reading its own block of the gradients; the step takes
# the largest diffusivity; the problem stays a kernel argument; and a closed
# box with a no-slip wall conserves mass, the scalars and the energy.
@asfunction @testset "Transport models compose" begin
  fluid = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7)
  fick  = Oblique.FickianDiffusion(diffusivity = 5.0e-2)
  both  = Oblique.CompositeTransport(fluid, fick)
  @test_throws ErrorException Oblique.CompositeTransport(fluid)
  @test_throws ErrorException Oblique.CompositeTransport(both, fick)
  @test isbits(both)
  @test Oblique.withFloatType(Float32, both).members[2] isa Oblique.FickianDiffusion{Float32}

  problemOf(tr) = Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = REACTING_GAS, nScalars = 1,
                                               passiveScalars = 1, transport = tr),
                              Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanAlbada(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                               faceGradient = Oblique.Corrected()))
  @test isbits(problemOf(both))
  @test occursin("transport CompositeTransport{Tuple{NewtonianFluid",
                 Oblique.equationSignature(problemOf(both), Oblique.MUSCLHancock(), Float64, 2))

  function boxRun(tr; steps = 0, exec = Oblique.SerialExec(), T = Float64)
    grid = Oblique.CartesianGrid([10, 8], [0.0, 0.0], [1.0, 0.8])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.NoSlipWall())
    end
    integ = Oblique.init(problemOf(tr), Oblique.MUSCLHancock(), grid;
                     ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces); T = T),
                     control = Oblique.StepControl(cfl = 0.4), exec = exec)
    U = zeros(size(integ.U)...)
    for c = 1 : grid.nCells
      x = Oblique.cellCentroid(grid, c)
      Oblique.setConservedFromPrimitive!(integ.physics, U, c, 1.2 + 0.1 * sin(3 * x[1]),
                                     [20.0 * sin(2pi * x[2]), -10.0 * cos(2pi * x[1])],
                                     300.0 + 30.0 * x[1] * x[2], [0.2 + 0.1 * x[2]];
                                     Z = [exp(-10 * sum((x .- 0.4).^2))])
    end
    copyto!(integ.U, U)
    Oblique.sync!(integ)
    for _ = 1 : steps
      Oblique.step!(integ)
    end
    return integ
  end

  # The face flux is the sum of the members' fluxes.
  integ = boxRun(both)
  g, nv = integ.grid, size(integ.U, 2)
  rate(tr) = (F = zeros(Oblique.nComputedFaces(g), nv);
              Oblique.transportFlux!(tr, F, g, integ.U, integ.V, 0.0, problemOf(tr), integ.data.ws,
                                 Oblique.SerialExec()); F)
  @test rate(both) == rate(fluid) .+ rate(fick)
  @test any(!iszero, rate(fick))

  # The step takes the larger diffusivity: here the species', 0.05 against the
  # conduction's gamma mu / (rho Pr) of about 0.033.
  @test Oblique.stableTimeStep(boxRun(both)) == Oblique.stableTimeStep(boxRun(fick))
  @test Oblique.stableTimeStep(boxRun(both)) < Oblique.stableTimeStep(boxRun(fluid))

  # Closed by no-slip, adiabatic walls through which no species passes.
  start, run = boxRun(both), boxRun(both; steps = 40)
  L   = Oblique.layout(start.physics)
  own = [Oblique.isOwned(g, c) for c = 1 : g.nCells]
  vol = [Oblique.cellVolume(g, c) for c = 1 : g.nCells]
  total(integ, k) = sum(integ.U[own, k] .* vol[own])
  for k in (L.irho, L.irhoEt, L.irhoY[1], L.irhoZ[1])
    @test abs(total(run, k) - total(start, k)) <= 1.0e-13 * abs(total(start, k))
  end

  checked = Oblique.CheckedExec()
  @test boxRun(both; steps = 5, exec = checked).U == boxRun(both; steps = 5).U
  @test Oblique.admissible(checked.report)
  checked32 = Oblique.CheckedExec()
  boxRun(both; steps = 5, exec = checked32, T = Float32)
  @test isempty(checked32.report.widened)
end


# ---------------------------------------------------------------------------
# A state of many scalars is built on the stack. 53, a large mechanism's
# species, is past the 32 elements Julia's inference follows through a splat,
# so a state joined as a tuple of its head and its scalars splatted would be
# built on the heap in every face and cell. Each pointwise routine that builds
# a whole state allocates nothing: the primitives and back, the reconstruction
# variables, the characteristic projection, every flux, a ghost and the
# transport flux, with the composition and without.
#
# The routines run behind these function barriers, so that what the closures
# capture is concrete; a name the testset assigned twice would be boxed.
function wideStates(physics)
  NY = Oblique.nComposition(physics)
  NZ = Oblique.nVars(physics) - 5 - NY
  Us = zeros(2, Oblique.nVars(physics))
  Oblique.setConservedFromPrimitive!(physics, Us, 1, 1.2, [80.0, 10.0, -5.0], 300.0, fill(0.3, NY);
                                 Z = [0.5 + 0.4 * sin(k) for k = 1:NZ])
  Oblique.setConservedFromPrimitive!(physics, Us, 2, 0.9, [60.0, 15.0, 0.0], 350.0, fill(0.6, NY);
                                 Z = [0.5 + 0.4 * cos(k) for k = 1:NZ])
  uL, uR = Oblique.loadState(Us, 1, physics), Oblique.loadState(Us, 2, physics)
  return uL, uR, Oblique.primitives(physics, uL), Oblique.primitives(physics, uR)
end

function wideStateAllocations(physics, fluxes)
  uL, uR, vL, vR = wideStates(physics)
  NY = Oblique.nComposition(physics)
  pv = Oblique.PrimitiveVars()
  w  = Oblique.reconstructionState(pv, physics, uL, vL)
  b  = Oblique.characteristicBasis(physics, uL, vL)
  inlet = Oblique.Inlet(pressure = 1.0e5, density = 1.1, velocity = [50.0, 0.0, 0.0],
                    Y = fill(0.0, NY), Z = fill(0.25, Oblique.nVars(physics) - 5 - NY))
  bytes = ["primitives"     => allocOf(() -> Oblique.primitives(physics, uL)),
           "reconstruction" => allocOf(() -> Oblique.reconstructionState(pv, physics, uL, vL)),
           "conserved"      => allocOf(() -> Oblique.conservedState(pv, physics, w)),
           "characteristic" => allocOf(() -> Oblique.fromCharacteristic(b, Oblique.toCharacteristic(b, uR))),
           "physical flux"  => allocOf(() -> Oblique.physicalFlux(physics, uL, vL)),
           "ghost"          => allocOf(() -> Oblique.ghostState(inlet, physics, Oblique.AxisFrame(1), uL, vL, 0.0))]
  for flux in fluxes
    push!(bytes, string(nameof(typeof(flux))) =>
                 allocOf(() -> Oblique.numericalFlux(flux, physics, uL, vL, uR, vR, 0.0)))
  end
  inverses = (isapprox(Oblique.conservedState(pv, physics, w), uL; rtol = 1.0e-14),
              isapprox(Oblique.fromCharacteristic(b, Oblique.toCharacteristic(b, uR)), uR; rtol = 1.0e-12))
  return bytes, inverses
end

function wideTransportAllocation(fluid)
  _, _, vL, vR = wideStates(fluid)
  grads = ntuple(k -> Oblique.SmallVec(0.1k, -0.2, 0.3), Val(Oblique.nTransportGradients(fluid.transport, fluid)))
  n     = Oblique.SmallVec(1.0, 0.0, 0.0)
  return allocOf(() -> Oblique.transportFaceFlux(fluid.transport, fluid, vL, vR, grads, n, nothing, nothing))
end

@asfunction @testset "A state of 53 scalars is built on the stack" begin
  fluxes = (Oblique.RoeFlux(), Oblique.AUSMFlux(), Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.HLLCFlux(),
            Oblique.HLLCLMFlux(), Oblique.RusanovFlux(), Oblique.CentralUpwindFlux(), Oblique.KEEPFlux())
  ideal    = Oblique.Euler(dim = 3, thermo = TEST_GAS, passiveScalars = 53)
  reacting = Oblique.Euler(dim = 3, thermo = REACTING_GAS, nScalars = 1, passiveScalars = 52,
                       source = REACTION)
  @test Oblique.nVars(ideal) == Oblique.nVars(reacting) == 58
  for (physics, fs) in ((ideal, (fluxes..., Oblique.RanochaFlux())), (reacting, fluxes))
    bytes, inverses = wideStateAllocations(physics, fs)
    for (routine, b) in bytes
      @test (routine => b) == (routine => 0)
    end
    @test all(inverses)
  end

  fluid = Oblique.NavierStokes(dim = 3, thermo = TEST_GAS, passiveScalars = 53,
                           transport = Oblique.CompositeTransport(
                             Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72),
                             Oblique.FickianDiffusion(diffusivity = 2.0e-5)))
  @test wideTransportAllocation(fluid) == 0
end
