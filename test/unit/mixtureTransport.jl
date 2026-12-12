# A mixture's transport in the flow: the fluid's viscosity and conduction laws
# of the mixture, its species' diffusion at the mixture-averaged diffusivities
# and at Lewis numbers, and the coefficients each stage takes from the cells.

const MIX_TRANSPORT_MECH = joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "h2o2.yaml")

# The fluid of a mixture's own viscosity and conductivity.
mixtureFluid(fits) = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                                        conduction = Oblique.MixtureConductivity(fits))

# The species' diffusion by each model, beside the mixture's fluid.
function mixtureTransports(mech)
  fits  = Oblique.TransportFits(mech)
  fluid = mixtureFluid(fits)
  N = length(mech.species)
  return (("mixture-averaged", Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits))),
          ("Soret", Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits; soret = Oblique.ThermalDiffusionRatios(mech)))),
          ("unity Lewis", Oblique.CompositeTransport(fluid, Oblique.UnityLewis(fluid))),
          ("Lewis numbers", Oblique.CompositeTransport(fluid, Oblique.ConstantLewis(fluid, [0.3 + 0.1k for k = 1:N]))),
          ("Lewis numbers, Soret",
           Oblique.CompositeTransport(fluid, Oblique.ConstantLewis(fluid, [0.3 + 0.1k for k = 1:N];
                                                           soret = Oblique.ThermalDiffusionRatios(mech)))))
end

const MIX_TRANSPORT_SPACE = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                             faceGradient = Oblique.Corrected(), reconstructVars = Oblique.PrimitiveVars())

mixtureBoxDecomposition(n, problem, scheme, nRanks) =
  Oblique.CartesianDecomposition([n, n], [0.0, 0.0], [1.0e-3, 1.0e-3]; nRanks = nRanks, procs = (1, nRanks),
                             haloDepth = Oblique.haloDepth(problem, scheme))

# A closed box of no-slip walls, 1 mm across, at rest at one atmosphere: hydrogen
# and nitrogen against air in a smooth pattern, hot where the hydrogen is.
function mixtureBox(mech, transport, exec = Oblique.SerialExec(); n = 12, T = Float64, grid = nothing,
                    steps = 0, scheme = Oblique.SSPRK3(), arena = k -> Oblique.Workspace(k; T = T),
                    space = MIX_TRANSPORT_SPACE)
  gas = Oblique.IdealGasMixture(mech)
  physics = Oblique.NavierStokes(dim = 2, thermo = gas, transport = transport)
  problem = Oblique.Problem(physics, space)
  g = grid === nothing ? Oblique.partitionedGrid(mixtureBoxDecomposition(n, problem, scheme, 1), 0) : grid
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, Oblique.NoSlipWall())
  end
  integ = Oblique.init(problem, scheme, g; exec = exec, ws = arena(300 * max(g.nCells, g.nFaces)),
                   control = Oblique.StepControl(cfl = 0.3))
  fuel = Oblique.composition(mech; X = ["H2" => 1.0, "N2" => 1.0])
  air  = Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])
  U0 = zeros(T, size(integ.U)...)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c) ./ 1.0e-3
    s = (1 + sin(2pi * x[1]) * sin(pi * x[2])) / 2
    Y = s .* fuel .+ (1 - s) .* air
    Tc = 400.0 + 800.0 * s
    rho = 101325.0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * Tc)
    Oblique.setConservedFromPrimitive!(physics, U0, c, rho, [0.0, 0.0], Tc, Y)
  end
  copyto!(integ.U, U0)
  Oblique.sync!(integ)
  for _ = 1 : steps
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  return integ
end

# What a device's launch does to each struct it converts: rebuilds it from its
# fields by its type, here with the fields unchanged.
launchRebuild(x) = Oblique.isLaunchConverted(typeof(x)) ? Oblique.rebuildAdapted(launchRebuild, x) :
                   x isa Tuple ? map(launchRebuild, x) : x

# The stage's transport fluxes at every computed face.
function stageTransportFluxes(integ)
  F_f = zeros(Oblique.nComputedFaces(integ.grid), Oblique.nVars(integ.problem.physics))
  Oblique.transportFlux!(Oblique.transportModel(integ.problem.physics), F_f, integ.grid, integ.U, integ.V,
                     integ.t, integ.problem, integ.data.ws, integ.exec)
  return F_f
end

# ---------------------------------------------------------------------------
# A fluid of a Prandtl number is what it was: stated by the number or by
# 'PrandtlConduction' it is the same value, named in a restart as before its
# conduction was a law, and a fluid that states both or neither is refused.
@asfunction @testset "A fluid of a Prandtl number is what it was" begin
  law = Oblique.ConstantViscosity(1.8e-5)
  a = Oblique.NewtonianFluid(law = law, Pr = 0.72)
  b = Oblique.NewtonianFluid(law = law, conduction = Oblique.PrandtlConduction(0.72))
  @test a === b
  @test Oblique.stableName(a) == "NewtonianFluid{Float64,ConstantViscosity{Float64}}"
  c = Oblique.NewtonianFluid(law = law, Pr = 0.72, subgrid = Oblique.Smagorinsky())
  @test Oblique.stableName(c) == "NewtonianFluid{Float64,ConstantViscosity{Float64},Smagorinsky{Float64,CubeRootVolume}}"
  @test Oblique.nCoefficients(a, Oblique.NavierStokes(dim = 2, thermo = TEST_GAS, transport = a)) == 0
  @test_throws ErrorException Oblique.NewtonianFluid(law = law)
  @test_throws ErrorException Oblique.NewtonianFluid(law = law, Pr = 0.72, conduction = Oblique.PrandtlConduction(0.7))
end

# ---------------------------------------------------------------------------
# Each cell's coefficients are the mixture rules' at its state bit for bit, a
# face's their mean; the species' fluxes sum to zero at every face to round-off
# (measured 3e-17 of the largest), and the energy each carries is its enthalpy's.
# A restart names the fits by their CRC32.
@asfunction @testset "The mixture's coefficients and its species' fluxes" begin
  mech = Oblique.readCantera(MIX_TRANSPORT_MECH)
  N = length(mech.species)
  for (label, transport) in mixtureTransports(mech)
    integ = mixtureBox(mech, transport)
    physics = integ.problem.physics
    L = Oblique.layout(physics)
    P = Oblique.coefficientField!(transport, physics, integ.grid, integ.U, integ.V, integ.data.ws, integ.exec)
    fits = transport.members[1].law.fits
    for c in Oblique.ownedCells(integ.grid)
      v = Oblique.loadPrimitives(integ.V, c, physics)
      X, Wm = Oblique.moleFractions(fits, Oblique.SmallVec(ntuple(k -> v[L.iY[k]], Val(N))))
      @test P[c, 1] == Oblique.mixtureViscosity(fits, v[L.iT], X)
      @test P[c, 2] == Oblique.mixtureConductivity(fits, v[L.iT], X)
      if label == "mixture-averaged"
        @test P[c, 3:end] == collect(Oblique.mixtureDiffusivities(fits, v[L.iT], v[L.iP], X, Wm))
      elseif label == "Soret"
        @test P[c, 3:2 + N] == collect(Oblique.mixtureDiffusivities(fits, v[L.iT], v[L.iP], X, Wm))
        @test P[c, 3 + N:end] == collect(Oblique.thermalDiffusionFactors(transport.members[2].soret, v[L.iT], X))
      end
    end
    Oblique.releaseAll!(integ.data.ws)
    F = stageTransportFluxes(integ)
    J = F[:, L.irhoY]
    worst = maximum(abs(sum(J[f, :])) for f in axes(J, 1)) / maximum(abs, J)
    @test (label, worst <= 1e-14) == (label, true)
    @test maximum(abs, J) > 0
  end
  fits = Oblique.TransportFits(mech)
  @test occursin("TransportFits{10,CanteraFits,crc ", Oblique.stableName(Oblique.MixtureAveraged(fits)))
  @test Oblique.stableName(Oblique.MixtureAveraged(fits)) !=
        Oblique.stableName(Oblique.MixtureAveraged(Oblique.TransportFits(mech; form = Oblique.ChemkinFits())))
end

# ---------------------------------------------------------------------------
# The Soret effect: at a face of one composition and a temperature gradient
# the species diffuse only by it, the light ones up the gradient, Chemkin's
# '-rho Y_k D_k (Theta_k / X_k) grad T / T' before the correction velocity,
# which brings the fluxes' sum to zero; without it nothing diffuses. A restart
# names the ratios only where there are some, and ratios of another mechanism
# or of one with no light species are refused.
@asfunction @testset "The Soret effect of the light species" begin
  mech = Oblique.readCantera(MIX_TRANSPORT_MECH)
  N = length(mech.species)
  fits = Oblique.TransportFits(mech)
  ratios = Oblique.ThermalDiffusionRatios(mech)
  @test [mech.species[k] for k in ratios.light] == ["H2", "H"]
  plain = Oblique.MixtureAveraged(fits)
  soret = Oblique.MixtureAveraged(fits; soret = ratios)
  physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(mech),
                             transport = Oblique.CompositeTransport(mixtureFluid(fits), soret))
  L = Oblique.layout(physics)
  Y = Oblique.composition(mech; X = ["H2" => 0.1, "H" => 0.02, "O2" => 0.18, "N2" => 0.7])
  U = zeros(1, Oblique.nVars(physics))
  Oblique.setConservedFromPrimitive!(physics, U, 1, 0.5, [0.0, 0.0], 900.0, Y)
  u = Oblique.loadState(U, 1, physics)
  v = Oblique.primitives(physics, u)
  n = Oblique.SmallVec(1.0, 0.0)
  dT = 4.0e5                                     # K/m along the normal
  grads = ntuple(k -> k <= N ? Oblique.SmallVec(0.0, 0.0) : Oblique.SmallVec(dT, 0.0), Val(N + 1))
  @test Oblique.nTransportGradients(soret, physics) == N + 1 && Oblique.nTransportGradients(plain, physics) == N
  @test Oblique.transportColumn(soret, physics, N + 1) == L.iT
  coef = Oblique.cellCoefficients(soret, physics, u, v)
  @test length(coef) == N + 2
  J = Oblique.transportFaceFlux(soret, physics, v, v, grads, n, nothing, coef)[L.irhoY]
  J0 = Oblique.transportFaceFlux(plain, physics, v, v, grads[1:N], n, nothing, coef[1:N])[L.irhoY]
  @test all(iszero, J0)
  @test abs(sum(J)) <= 1e-14 * maximum(abs, J)
  rho = Oblique.gasDensity(physics, v)
  thermal = [(l = findfirst(==(k), ratios.light)) === nothing ? 0.0 :
             -rho * Y[k] * coef[k] * coef[N + l] * dT / v[L.iT] for k = 1:N]
  @test maximum(abs.(J .- (thermal .- Y .* sum(thermal)))) <= 1e-12 * maximum(abs, thermal)
  @test all(J[k] > 0 for k in ratios.light)                    # up the temperature's gradient
  @test Oblique.stableName(plain) == replace(Oblique.stableName(soret), "," * Oblique.stableName(ratios) => "")
  @test occursin("ThermalDiffusionRatios{2,CanteraFits,crc ", Oblique.stableName(soret))

  # At constant Lewis numbers the same flux at each species' diffusivity
  # there, the thermal diffusivity over its Lewis number.
  fluid = mixtureFluid(fits)
  Le = [0.3 + 0.1k for k = 1:N]
  lewis = Oblique.ConstantLewis(fluid, Le; soret = ratios)
  lp = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(mech), transport = Oblique.CompositeTransport(fluid, lewis))
  lc = Oblique.cellCoefficients(lewis, lp, u, v)
  @test length(lc) == 1 + 2 && Oblique.nCoefficients(lewis, lp) == 3
  @test lc[2:3] == collect(Oblique.thermalDiffusionFactors(ratios, v[L.iT], Oblique.moleFractions(fits, Y)[1]))
  JL = Oblique.transportFaceFlux(lewis, lp, v, v, grads, n, nothing, lc)[L.irhoY]
  thermalL = [(l = findfirst(==(k), ratios.light)) === nothing ? 0.0 :
              -rho * Y[k] * lc[1] / Le[k] * lc[1 + l] * dT / v[L.iT] for k = 1:N]
  @test maximum(abs.(JL .- (thermalL .- Y .* sum(thermalL)))) <= 1e-12 * maximum(abs, thermalL)
  @test Oblique.UnityLewis(fluid; soret = ratios).soret === ratios
  other = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "li2003", "li2003.yaml"))
  @test_throws ErrorException Oblique.MixtureAveraged(fits; soret = Oblique.ThermalDiffusionRatios(other))
end

# ---------------------------------------------------------------------------
# A binary mixture of two species alike but in name diffuses as the heat
# equation, its density, temperature and pressure uniform and its velocity
# zero, against the exact decay of a sine mode of its composition: second order
# in the mesh, its density and velocity moved only by the round-off of the two
# fluxes' sum, which the energy carries at the species' one enthalpy.
@asfunction @testset "A binary mixture diffuses as its exact solution" begin
  dir = mktempdir()
  species(name) = """
    - name: $name
      composition: {N: 2}
      thermo: {model: constant-cp, T0: 298.15 K, cp0: 29.1 J/mol/K, T-min: 200.0, T-max: 3500.0}
      transport: {model: gas, geometry: linear, well-depth: 97.53, diameter: 3.621, polarizability: 1.76,
                  rotational-relaxation: 4.0}
    """
  path = joinpath(dir, "twins.yaml")
  write(path, "phases:\n- {name: twins, thermo: ideal-gas, elements: [N], species: [A, B]}\nspecies:\n" *
              species("A") * species("B"))
  mech = Oblique.readCantera(path)
  fits = Oblique.TransportFits(mech)
  gas  = Oblique.IdealGasMixture(mech)
  T0, p0, Lx = 300.0, 101325.0, 1.0e-4
  D = Oblique.binaryDiffusion(fits, 1, 2, T0, Oblique.logPowers(T0)) / p0
  k = 2pi / Lx
  tEnd = 0.2 / (D * k^2)
  errors = Float64[]
  for n in (16, 32, 64)
    transport = Oblique.CompositeTransport(mixtureFluid(fits), Oblique.MixtureAveraged(fits))
    physics = Oblique.NavierStokes(dim = 1, thermo = gas, transport = transport)
    grid = Oblique.CartesianGrid([n], [0.0], [Lx]; periodic = (true,))
    integ = Oblique.init(Oblique.Problem(physics, MIX_TRANSPORT_SPACE), Oblique.SSPRK3(), grid;
                     ws = Oblique.Workspace(300 * grid.nFaces), control = Oblique.StepControl(cfl = 0.8))
    L = Oblique.layout(physics)
    rho = p0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec((0.5, 0.5))) * T0)
    for c = 1 : grid.nCells
      x = Oblique.cellCentroid(grid, c)[1]
      Ya = 0.5 + 0.25 * sin(k * x)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], T0, [Ya, 1 - Ya])
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, tEnd)
    cells = Oblique.ownedCells(grid)
    exact = [0.5 + 0.25 * exp(-D * k^2 * integ.t) * sin(k * Oblique.cellCentroid(grid, c)[1]) for c in cells]
    push!(errors, maximum(abs.(integ.U[cells, L.irhoY[1]] ./ rho .- exact)))
    @test maximum(abs.(integ.U[cells, L.irhou[1]])) / rho < 1e-12
    @test maximum(abs.(integ.U[cells, L.irho] ./ rho .- 1)) < 1e-12
  end
  rates = log2.(errors[1:end-1] ./ errors[2:end])
  @test all(rates .> 1.9)
end

# ---------------------------------------------------------------------------
# A closed box of no-slip walls conserves its mass, its energy and each
# element to round-off under every model, the walls carrying nothing; the step
# is bounded by the largest diffusivity any member has, and a subgrid model's
# eddy viscosity joins each species' diffusivity over 'rho Sct' and the
# conductivity over 'Prt'.
@asfunction @testset "A closed box conserves, and the step and the eddy viscosity" begin
  mech = Oblique.readCantera(MIX_TRANSPORT_MECH)
  N = length(mech.species)
  for (label, transport) in mixtureTransports(mech)
    integ0 = mixtureBox(mech, transport)
    integ  = mixtureBox(mech, transport; steps = 20)
    L = Oblique.layout(integ.problem.physics)
    cells = Oblique.ownedCells(integ.grid)
    V = [Oblique.cellVolume(integ.grid, c) for c in cells]
    total(U, col) = sum(V .* U[cells, col])
    moles(U) = [sum(V .* sum(mech.atoms[k, e] * U[cells, L.irhoY[k]] / mech.molarMass[k] for k = 1:N))
                for e in eachindex(mech.elements)]
    m0 = moles(integ0.U)
    @test (label, abs(total(integ.U, L.irho) / total(integ0.U, L.irho) - 1) < 1e-14) == (label, true)
    @test (label, abs(total(integ.U, L.irhoEt) / total(integ0.U, L.irhoEt) - 1) < 1e-14) == (label, true)
    @test (label, maximum(abs.(moles(integ.U) .- m0)) / maximum(m0) < 1e-14) == (label, true)
    @test maximum(abs.(integ.U[cells, L.irhoY[1]] .- integ0.U[cells, L.irhoY[1]])) > 0
  end

  # The step's diffusivity, the largest of the members'.
  transport = mixtureTransports(mech)[1][2]
  integ = mixtureBox(mech, transport)
  physics = integ.problem.physics
  L = Oblique.layout(physics)
  c = first(Oblique.ownedCells(integ.grid))
  u, v = Oblique.loadState(integ.U, c, physics), Oblique.loadPrimitives(integ.V, c, physics)
  fluid, species = transport.members
  Dk = Oblique.cellCoefficients(species, physics, u, v)
  @test Oblique.transportDiffusivity(transport, physics, u, v, nothing) ==
        max(Oblique.transportDiffusivity(fluid, physics, u, v, nothing), maximum(Dk))
  @test Oblique.transportDiffusivity(species, physics, u, v, 0.02) == maximum(Dk) + 0.02 / (u[L.irho] * 0.7)

  # The eddy viscosity at a face: the species' fluxes those of diffusivities
  # 'D_k + mut / (rho Sct)', the conduction 'k + mut cp / Prt'.
  grads = ntuple(k -> Oblique.SmallVec(1.0e3 * k, -2.0e2 * k), Val(N))
  n = Oblique.SmallVec(0.6, 0.8)
  rho = Oblique.gasDensity(physics, v)
  mut = 3.0e-5
  withMut = Oblique.transportFaceFlux(species, physics, v, v, grads, n, mut, Dk)
  without = Oblique.transportFaceFlux(species, physics, v, v, grads, n, nothing, Dk .+ mut / (rho * species.Sct))
  @test maximum(abs.(withMut .- without)) <= 1e-12 * maximum(abs, without)
  Y = Oblique.SmallVec(ntuple(k -> v[L.iY[k]], Val(N)))
  coef = Oblique.cellCoefficients(fluid, physics, u, v)
  @test Oblique.faceConductivity(fluid, physics.thermo, v[L.iT], Y, mut, coef) ≈
        coef[2] + mut / fluid.Prt * Oblique.cpEff(physics.thermo; T = v[L.iT], Y = Y) rtol = 1e-15
end

# ---------------------------------------------------------------------------
# Decomposed on two ranks a box under the mixture's transport is the one-rank
# run bit for bit, the coefficients of a halo cell its own, on the finite
# volumes and on the finite-difference space at order 6, which reads its
# cells' own fluxes three cells into the halo: filled only where the finite
# volumes read them, the halo's deeper cells took no viscosity, conduction or
# diffusion, and a flame uniform across a periodic strip grew a transverse
# velocity at the seam.
@asfunction @testset "A decomposed mixture transport reproduces serial" begin
  mech = Oblique.readCantera(MIX_TRANSPORT_MECH)
  for (label, transport) in mixtureTransports(mech)[1:2],
      (spaceLabel, space, n) in (("finite volumes", MIX_TRANSPORT_SPACE, 12),
                                 ("order 6", Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()), 16))
    physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(mech), transport = transport)
    problem = Oblique.Problem(physics, space)
    one = mixtureBox(mech, transport; steps = 5, space = space, n = n)
    ref = Dict(Oblique.globalCellId(one.grid, c) => one.U[c, :] for c in Oblique.ownedCells(one.grid))
    grids, world = Oblique.loopbackGrids(mixtureBoxDecomposition(n, problem, Oblique.SSPRK3(), 2))
    integs = Vector{Any}(undef, length(grids))
    Oblique.lockstep(world) do r
      integs[r] = mixtureBox(mech, transport; grid = grids[r], steps = 5, space = space, n = n)
    end
    same = all(integs[r].U[c, :] == ref[Oblique.globalCellId(gr, c)] for (r, gr) in enumerate(grids)
               for c in Oblique.ownedCells(gr))
    @test (label, spaceLabel, same) == (label, spaceLabel, true)
  end
end

# ---------------------------------------------------------------------------
# A mixture's transport could run on a device: under 'CheckedExec' every loop
# body is admissible and widens nothing in 'Float32', and under 'MirrorExec'
# nothing a body reads is the host's, the fits in the workspace's storage, and
# the run is serial's bit for bit. A gas whose species are not the fits' is
# refused by name.
@asfunction @testset "A mixture's transport could run on a device" begin
  mech = Oblique.readCantera(MIX_TRANSPORT_MECH)
  for (label, transport) in mixtureTransports(mech)
    checked = Oblique.CheckedExec()
    integ = mixtureBox(mech, transport, checked; n = 8, T = Float32, steps = 2)
    rep = checked.report
    @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
    @test (label, Oblique.admissible(rep)) == (label, true)
    @test (label, isempty(rep.widened)) == (label, true)
  end
  transport = mixtureTransports(mech)[1][2]
  serial = mixtureBox(mech, transport; n = 8, steps = 2)
  ex     = Oblique.MirrorExec()
  mirror = mixtureBox(mech, transport, ex; n = 8, steps = 2, arena = k -> Oblique.Workspace(Oblique.mirrorArena(k)))
  @test mirror.problem.physics.transport.members[2].diffusivities.fits.diffusion isa Oblique.MirrorArray
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U

  # A launch rebuilds every model it converts, a composite's included, which
  # the host's backends never do.
  plain = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.8e-5), Pr = 0.72)
  fick  = Oblique.CompositeTransport(plain, Oblique.FickianDiffusion(diffusivity = 1.0e-5))
  for (label, transport) in (mixtureTransports(mech)..., ("Fickian", fick))
    problem = Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(mech), transport = transport),
                          MIX_TRANSPORT_SPACE)
    @test (label, launchRebuild(problem) === problem) == (label, true)
  end

  other = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "li2003", "li2003.yaml"))
  wrong = Oblique.CompositeTransport(mixtureFluid(Oblique.TransportFits(other)), Oblique.MixtureAveraged(Oblique.TransportFits(other)))
  physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(mech), transport = wrong)
  @test_throws ErrorException Oblique.init(Oblique.Problem(physics, MIX_TRANSPORT_SPACE), Oblique.SSPRK3(),
                                       Oblique.CartesianGrid([4, 4], [0.0, 0.0], [1.0, 1.0]);
                                       ws = Oblique.Workspace(10_000), control = Oblique.StepControl(cfl = 0.3))
end
