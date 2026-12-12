# The kinetics as the compressible flow's source: a uniform box as Cantera's
# constant-volume reactor, a closed box conserving mass, energy and every
# element, the one-step gas's reaction as a mechanism of one reaction, and the
# runs threaded, decomposed, restarted and on a device.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

reactingSpace() = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CellStates(),
                                   gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))

# A uniform periodic box of two cells at (T0, P0, Y), each cell a
# constant-volume adiabatic reactor, marched by SSPRK3 at half its limits and
# at most 'maxStep'.
function reactorBox(mech, T0, P0, Y; maxStep = 1e-8)
  gas = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 1, thermo = gas, source = Oblique.Kinetics(mech))
  grid = Oblique.CartesianGrid([2], [0.0], [1.0]; periodic = (true,))
  integ = Oblique.init(Oblique.Problem(physics, reactingSpace()), Oblique.SSPRK3(), grid; ws = Oblique.Workspace(400 * 8),
                   control = Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd(), maxStep = maxStep))
  rho = P0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T0)
  for c = 1:grid.nCells
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], T0, Y)
  end
  Oblique.sync!(integ)
  return integ
end

# The box marched to each fraction of the fixture's delay: its own delay, where
# its temperature passes T0 + 400 K, linear between steps, and its state at each.
function reactorHistory(integ, fx, fractions)
  L = Oblique.layout(integ.problem.physics)
  c = Oblique.ownedCells(integ.grid)[1]
  tPrev, TPrev, delay = 0.0, fx["T0"], NaN
  states = []
  for f in fractions
    target = f * fx["delay"]
    while integ.t < target
      Oblique.step!(integ, target)
      Oblique.sync!(integ)
      T = integ.V[c, L.iT]
      if isnan(delay) && T > fx["T0"] + 400
        delay = tPrev + (fx["T0"] + 400 - TPrev) / (T - TPrev) * (integ.t - tPrev)
      end
      tPrev, TPrev = integ.t, T
    end
    push!(states, (T = integ.V[c, L.iT], P = integ.V[c, L.iP], Y = integ.V[c, L.iY]))
  end
  return delay, states
end

# ---------------------------------------------------------------------------
# A uniform periodic box is Cantera's constant-volume adiabatic reactor
# ('test/data/cantera/reactors', 'make.py', integrated at rtol 1e-13), marched
# explicitly, its step held to 1e-8 s through the induction, before the
# radicals are there to limit it, and to the destruction limit after: hydrogen
# and air at 1200 K and 1 atm on Li et al.'s mechanism, its ignition delay
# Cantera's to 2e-9 and its temperature, pressure and mass fractions at half,
# 0.9 and 1.2 delays within 4e-13, 1.7e-9 and 2.6e-9, and methane and air at
# 1600 K and 10 atm on GRI-Mech 3.0 to half its delay, within 2.1e-11, whose
# radicals limit the step to 3e-10 s before ignition.
@asfunction @testset "A uniform box is Cantera's reactor" begin
  for (name, path, fractions) in (("hydrogen", LI_MECHANISM, (0.5, 0.9, 1.2)), ("methane", GRI_MECHANISM, (0.5,)))
    @testset "$name" begin
      mech = Oblique.readCantera(path)
      fx = readReactorFixture(joinpath(CHEMISTRY_DATA, "cantera", "reactors", name * ".txt"))
      @test fx["species"] == mech.species
      integ = reactorBox(mech, fx["T0"], fx["P0"], fx["Y0"])
      delay, states = reactorHistory(integ, fx, fractions)
      name == "hydrogen" && @test abs(delay / fx["delay"] - 1) <= 1e-7
      for (s, c) in zip(states, fx["states"])
        @test abs(s.T / c.T - 1) <= 1e-8
        @test abs(s.P / c.P - 1) <= 1e-8
        @test maximum(abs.(s.Y .- c.Y)) <= 1e-8
      end
    end
  end
end

# ---------------------------------------------------------------------------
# At Cantera's equilibrium of the hydrogen reactor, at its density and energy,
# the box holds the energy and density it started from and stays where it is:
# 200 steps at the destruction limit, 3.6e-10 s, move its temperature and
# composition by an ulp.
@asfunction @testset "At its equilibrium the box stays" begin
  mech = Oblique.readCantera(LI_MECHANISM)
  fx = readReactorFixture(joinpath(CHEMISTRY_DATA, "cantera", "reactors", "hydrogen.txt"))
  gas = Oblique.IdealGasMixture(mech)
  eq = fx["equilibrium"]
  Y0, Ye = Oblique.SmallVec(Tuple(fx["Y0"])), Oblique.SmallVec(Tuple(eq.Y))
  @test Oblique.internalEnergy(gas; T = eq.T, Y = Ye) ≈ Oblique.internalEnergy(gas; T = fx["T0"], Y = Y0) rtol = 1e-10
  @test eq.P / (Oblique.gasConstant(gas; Y = Ye) * eq.T) ≈ fx["P0"] / (Oblique.gasConstant(gas; Y = Y0) * fx["T0"]) rtol = 1e-10
  integ = reactorBox(mech, eq.T, eq.P, eq.Y)
  L = Oblique.layout(integ.problem.physics)
  c = Oblique.ownedCells(integ.grid)[1]
  for _ = 1:200
    Oblique.step!(integ, Inf)
  end
  Oblique.sync!(integ)
  @test abs(integ.V[c, L.iT] / eq.T - 1) <= 1e-12
  @test maximum(abs.(integ.V[c, L.iY] .- eq.Y)) <= 1e-12
end

# A closed 2D box of hydrogen and air at 1 atm and 1000 K behind slip walls,
# a kernel at 2000 K at its middle, marched by SSPRK3.
function hotSpotBox(mech, grid = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [0.01, 0.01]); exec = Oblique.SerialExec(),
                    T = Float64, arena = n -> Oblique.Workspace(n; T = T), steps = 40)
  gas = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 2, thermo = gas, source = Oblique.Kinetics(mech))
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; exec = exec,
                   ws = arena(400 * max(grid.nCells, grid.nFaces)), control = Oblique.StepControl(cfl = 0.4, maxStep = 2e-7))
  Y = Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  U0 = zeros(T, size(integ.U)...)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    Tc = 1000.0 + 1000.0 * exp(-sum(abs2, x .- 0.005) / 0.002^2)
    rho = 101325.0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * Tc)
    Oblique.setConservedFromPrimitive!(physics, U0, c, rho, [0.0, 0.0], Tc, Y)
  end
  copyto!(integ.U, U0)
  Oblique.sync!(integ)
  for _ = 1:steps
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  return integ
end

# Mass, total energy and every element's moles summed over a run's owned cells.
function closedTotals(integ, mech)
  L, grid = Oblique.layout(integ.problem.physics), integ.grid
  cells = Oblique.ownedCells(grid)
  vol = [Oblique.cellVolume(grid, c) for c in cells]
  U = integ.U
  mass = sum(U[cells, L.irho] .* vol)
  energy = sum(U[cells, L.irhoEt] .* vol)
  elements = [sum(sum(mech.atoms[k, e] * U[c, L.irhoY[k]] / mech.molarMass[k] for k in eachindex(mech.species)) * v
                  for (c, v) in zip(cells, vol)) for e in eachindex(mech.elements)]
  return mass, energy, elements
end

# ---------------------------------------------------------------------------
# A closed box of reacting hydrogen and air conserves its mass, its total
# energy, the chemical energy within it, and every element's moles to
# round-off while its kernel reacts; decomposed on two ranks it is the serial
# run bit for bit.
@asfunction @testset "A closed box conserves mass, energy and every element" begin
  mech = Oblique.readCantera(LI_MECHANISM)
  start = hotSpotBox(mech; steps = 0)
  integ = hotSpotBox(mech)
  m0, E0, e0 = closedTotals(start, mech)
  m1, E1, e1 = closedTotals(integ, mech)
  @test abs(m1 / m0 - 1) <= 1e-14
  @test abs(E1 / E0 - 1) <= 1e-14
  @test all(abs(a / b - 1) <= 1e-14 for (a, b) in zip(e1, e0) if b != 0)
  L = Oblique.layout(integ.problem.physics)
  oh = findfirst(==("OH"), mech.species)
  @test maximum(integ.V[Oblique.ownedCells(integ.grid), L.iY[oh]]) > 1e-8
  ref = Dict(Oblique.globalCellId(integ.grid, c) => integ.U[c, :] for c in Oblique.ownedCells(integ.grid))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech), source = Oblique.Kinetics(mech)), space)
  grids, world = Oblique.loopbackGrids(Oblique.CartesianDecomposition([8, 8], [0.0, 0.0], [0.01, 0.01]; nRanks = 2,
                                                              procs = (2, 1), haloDepth = Oblique.haloDepth(problem, Oblique.SSPRK3())))
  integs = Vector{Any}(undef, length(grids))
  Oblique.lockstep(world) do r
    integs[r] = hotSpotBox(mech, grids[r])
  end
  @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(gr, c)] for (r, gr) in enumerate(grids) for c in Oblique.ownedCells(gr))
end

# The one-step gas of 'detonation_1D.jl', its two gases of one molar mass, as a
# mechanism of two species of one element and its reaction U => B, A in 1/s and
# Ta in kelvins.
function oneStepReactingMechanism(one, A, Ta)
  W = Oblique.MOLAR_GAS_CONSTANT / one.R_u
  Cpu, Cpb = one.Cv_u + one.R_u, one.Cv_b + one.R_b
  path = joinpath(mktempdir(), "reacting.yaml")
  write(path, """
    units: {quantity: mol, activation-energy: K}
    elements:
    - {symbol: Xx, atomic-weight: $(1000 * W)}
    phases:
    - {name: onestep, thermo: ideal-gas, elements: [Xx], species: [U, B], kinetics: gas}
    species:
    - name: U
      composition: {Xx: 1}
      thermo: {model: constant-cp, T0: 300.0, h0: $(Cpu * W * 300), cp0: $(Cpu * W)}
    - name: B
      composition: {Xx: 1}
      thermo: {model: constant-cp, T0: 300.0, h0: $((Cpb * 300 - one.Q) * W), cp0: $(Cpb * W)}
    reactions:
    - {equation: U => B, rate-constant: {A: $A, b: 0.0, Ea: $Ta}}
    """)
  return Oblique.readCantera(path)
end

# The detonation's tube: hot burnt gas at 3 kg/m^3 and 3500 K in the left
# quarter driving into fresh gas at 1 bar and 1 kg/m^3, under HLLC with
# Minmod's limiter on the primitive variables, every step 5e-7 s.
function detonationTube(physics, Yof, n, steps)
  grid = Oblique.CartesianGrid([n], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.SlipWall())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.Minmod(), reconstructVars = Oblique.PrimitiveVars(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK2(), grid; ws = Oblique.Workspace(300 * (n + 4)),
                   control = Oblique.StepControl(cfl = 0.5, maxStep = 5e-7))
  R = physics.thermo isa Oblique.OneStepReacIdealGas ? physics.thermo.R_u :
      Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Yof(0.0))))
  for c = 1:grid.nCells
    left = Oblique.cellCentroid(grid, c)[1] < 0.25
    rho, T, Yb = left ? (3.0, 3500.0, 1.0) : (1.0, 1.0e5 / R, 0.0)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0], T, Yof(Yb))
  end
  Oblique.sync!(integ)
  for _ = 1:steps
    Oblique.step!(integ)
  end
  Oblique.sync!(integ)
  return integ
end

# ---------------------------------------------------------------------------
# The one-step gas's reaction, 'rho A exp(-Ta/T) (1 - Y)', is a mechanism of two
# species and one irreversible reaction U => B on the one-step gas as their
# mixture: the detonation's tube runs alike under both to round-off, 8e-15 at
# most, each step 5e-7 s, its front having burnt the fresh gas.
@asfunction @testset "The one-step gas's reaction as a mechanism" begin
  A, Ta = 1.5e6, 1.0e4
  one = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.5e6)
  mech = oneStepReactingMechanism(one, A, Ta)
  @test length(mech.reactions) == 1 && !mech.reactions[1].reversible
  p1 = Oblique.Euler(dim = 1, thermo = one, nScalars = 1, source = Oblique.OneStepReaction(A = A, Ta = Ta))
  p2 = Oblique.Euler(dim = 1, thermo = Oblique.IdealGasMixture(mech), source = Oblique.Kinetics(mech))
  i1 = detonationTube(p1, Yb -> [Yb], 200, 300)
  i2 = detonationTube(p2, Yb -> [1 - Yb, Yb], 200, 300)
  L1, L2 = Oblique.layout(p1), Oblique.layout(p2)
  cells = Oblique.ownedCells(i1.grid)
  @test i1.t == i2.t
  apart(a, b) = maximum(abs, a - b) / maximum(abs, a)
  @test apart(i1.U[cells, 1], i2.U[cells, 1]) <= 1e-12
  @test apart(i1.V[cells, L1.iP], i2.V[cells, L2.iP]) <= 1e-12
  @test maximum(abs, i1.V[cells, L1.iY[1]] - i2.V[cells, L2.iY[2]]) <= 1e-12
  @test count(c -> i1.V[c, L1.iY[1]] > 0.5, cells) > 70
end

# ---------------------------------------------------------------------------
# The reacting box's loop bodies, its source's and its chemical limit's among
# them, are admissible on a device, allocate nothing and widen nothing in
# 'Float32'; under 'MirrorExec' nothing a body reads is the host's, the
# kinetics' tables in the workspace's storage, and the run is serial's.
@asfunction @testset "A reacting run's loop bodies could run on a device" begin
  mech = Oblique.readCantera(LI_MECHANISM)
  checked = Oblique.CheckedExec()
  integ = hotSpotBox(mech; exec = checked, T = Float32, steps = 3)
  rep = checked.report
  @test eltype(integ.U) === Float32 && all(isfinite, integ.U)
  @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.values)
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
  serial = hotSpotBox(mech; steps = 3)
  ex = Oblique.MirrorExec()
  mirror = hotSpotBox(mech; exec = ex, steps = 3, arena = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  @test mirror.problem.physics.source.table.logA isa Oblique.MirrorArray
  @test isempty(Oblique.onHost(ex.report))
  @test Array(mirror.U) == serial.U
end

# ---------------------------------------------------------------------------
# A restart names the kinetics by its reactions' count and their tables'
# CRC32: stopped and continued, the reacting box is the uninterrupted run bit
# for bit, and a mechanism with one rate constant changed is refused.
@asfunction @testset "A restart names the kinetics" begin
  mech = Oblique.readCantera(LI_MECHANISM)
  whole = hotSpotBox(mech; steps = 8)
  half = hotSpotBox(mech; steps = 4)
  dir = mktempdir()
  Oblique.writeRestart(half, dir)
  sig = Oblique.equationSignature(half.problem, half.scheme, Float64, 2)
  @test occursin(r"source Kinetics\{13 species,25 reactions,crc [0-9a-f]{8}\}", sig)
  cont = hotSpotBox(mech; steps = 0)
  Oblique.readRestart!(cont, dir, 4)
  for _ = 1:4
    Oblique.step!(cont)
  end
  Oblique.sync!(cont)
  @test cont.U == whole.U && cont.t == whole.t
  r = mech.reactions[1]
  k = r.rate.k
  changed = Oblique.Reaction(r.equation, r.reactants, r.products, r.reversible, r.duplicate,
                         Oblique.ArrheniusRate(Oblique.Arrhenius(1.000001 * k.A, k.b, k.Ea)), r.collider, r.efficiencies,
                         r.defaultEfficiency)
  other = Oblique.Mechanism(mech.name, mech.elements, mech.atomicMass, mech.species, mech.atoms, mech.molarMass,
                        mech.thermo, vcat([changed], mech.reactions[2:end]))
  wrong = hotSpotBox(other; steps = 0)
  @test try
    Oblique.readRestart!(wrong, dir, 4)
    false
  catch e
    occursin("Kinetics", sprint(showerror, e))
  end
end
