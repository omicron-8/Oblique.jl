# Named cell fields evaluated on the execution backend: every predefined field
# and CellField checked against its definition across all physics, refusals by
# name, pointwise evaluation without sync, CheckedExec admissibility, MirrorExec
# residence, Float32 non-widening, and serial/decomposed bit-identity.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

function mixtureNSRun(grid; exec = Oblique.SerialExec(), wsFn = n -> Oblique.Workspace(n),
                      subgrid = Oblique.Smagorinsky())
  mech = Oblique.readCantera(LI_MECHANISM)
  gas  = Oblique.IdealGasMixture(mech)
  tr   = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72, subgrid = subgrid)
  phys = Oblique.NavierStokes(dim = 2, thermo = gas, transport = tr)
  sp   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(),
                              reconstruction = Oblique.BarthJespersen(),
                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                              faceGradient = Oblique.Corrected())
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(grid, s, Oblique.SlipWall())
  end
  integ = Oblique.init(Oblique.Problem(phys, sp), Oblique.EulerExplicit(), grid;
                       ws = wsFn(300 * max(grid.nCells, grid.nFaces)), exec = exec,
                       control = Oblique.StepControl(cfl = 0.2))
  T = eltype(integ.U)
  Uh = zeros(T, grid.nCells, Oblique.nVars(phys))
  Ybase = Oblique.composition(mech; Y = ["H2" => 0.02, "O2" => 0.20, "OH" => 0.01, "H2O" => 0.05,
                                         "N2" => 0.72])
  kOH = Oblique.speciesIndex(mech, "OH")
  kN2 = Oblique.speciesIndex(mech, "N2")
  for c = 1 : grid.nCells
    x = Oblique.cellCentroid(grid, c)
    rho = 1.1 + 0.15 * sin(2pi * x[1]) * cos(pi * x[2])
    ux  = 120.0 + 30.0 * x[1] - 20.0 * x[2]
    uy  = -40.0 + 25.0 * x[2] + 15.0 * x[1]
    Tc  = 900.0 + 150.0 * cos(pi * x[1]) + 80.0 * x[2]
    Y   = copy(Ybase)
    dY  = 0.005 * (x[1] + 0.5 * x[2])
    Y[kOH] += dY
    Y[kN2] -= dY
    Oblique.setConservedFromPrimitive!(phys, Uh, c, rho, [ux, uy], Tc, Y)
  end
  copyto!(integ.U, Uh)
  Oblique.sync!(integ)
  return integ, mech
end

@asfunction @testset "Predefined fields on compressible flow" begin
  grid = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  integ, mech = mixtureNSRun(grid)
  phys = integ.physics
  L    = Oblique.layout(phys)
  kOH  = Oblique.speciesIndex(mech, "OH")
  kH2  = Oblique.speciesIndex(mech, "H2")
  own  = Oblique.ownedFlags(grid)
  notOwn = .!own

  rhoF  = Oblique.evaluateField(integ, Oblique.DensityField())
  velF  = Oblique.evaluateField(integ, Oblique.VelocityField())
  pF    = Oblique.evaluateField(integ, Oblique.PressureField())
  TF    = Oblique.evaluateField(integ, Oblique.TemperatureField())
  yOHF  = Oblique.evaluateField(integ, Oblique.MassFractionField(mech, "OH"))
  yH2F  = Oblique.evaluateField(integ, Oblique.MassFractionField(mech, "H2"))
  yOHiF = Oblique.evaluateField(integ, Oblique.MassFractionField(kOH))
  machF = Oblique.evaluateField(integ, Oblique.MachField())
  u2F   = Oblique.evaluateField(integ, Oblique.ConservedField(2))
  vPF   = Oblique.evaluateField(integ, Oblique.PrimitiveField(L.iP))
  mutF  = Oblique.evaluateField(integ, Oblique.EddyViscosityField())
  keF   = Oblique.evaluateField(integ, Oblique.CellField("KE", (u, v) -> v[L.iu2] / 2))
  momF  = Oblique.evaluateField(integ, Oblique.CellField("Momentum",
                                        (u, v) -> SV(u[2], u[3]); width = 2))

  @test Oblique.fieldName(Oblique.DensityField()) == "Density"
  @test Oblique.fieldName(Oblique.VelocityField()) == "Velocity"
  @test Oblique.fieldName(Oblique.PressureField()) == "Pressure"
  @test Oblique.fieldName(Oblique.TemperatureField()) == "Temperature"
  @test Oblique.fieldName(Oblique.MassFractionField(mech, "OH")) == "Y_OH"
  @test Oblique.fieldName(Oblique.MassFractionField(kOH)) == "Y_$(kOH)"
  @test Oblique.fieldName(Oblique.MachField()) == "Mach"
  @test Oblique.fieldName(Oblique.ConservedField(2)) == "U_2"
  @test Oblique.fieldName(Oblique.PrimitiveField(L.iP)) == "V_$(L.iP)"
  @test Oblique.fieldName(Oblique.EddyViscosityField()) == "EddyViscosity"
  @test Oblique.fieldName(Oblique.CellField("KE", (u, v) -> v[L.iu2] / 2)) == "KE"

  # Zero on every ghost cell.
  for arr in (rhoF, pF, TF, yOHF, yH2F, yOHiF, machF, u2F, vPF, mutF, keF)
    @test all(iszero, arr[notOwn])
  end
  @test all(iszero, velF[notOwn, :])
  @test all(iszero, momF[notOwn, :])

  # Exact definition on every owned cell.
  @test rhoF[own] == integ.U[own, L.irho]
  @test velF[own, :] == integ.V[own, L.iu]
  @test pF[own] == integ.V[own, L.iP]
  @test TF[own] == integ.V[own, L.iT]
  @test yOHF[own] == integ.V[own, L.iY[kOH]]
  @test yH2F[own] == integ.V[own, L.iY[kH2]]
  @test yOHiF == yOHF
  @test u2F[own] == integ.U[own, 2]
  @test vPF[own] == integ.V[own, L.iP]
  @test mutF == Oblique.eddyViscosity(integ)
  @test all(x -> x > 0, mutF[own])
  @test keF[own] == integ.V[own, L.iu2] ./ 2
  @test momF[own, :] == integ.U[own, L.irhou]

  for c in Oblique.ownedCells(grid)
    Y = SV(k -> integ.V[c, L.iY[k]], Val(length(mech.species)))
    a = Oblique.soundSpeed(phys.thermo; rho = integ.U[c, L.irho], p = integ.V[c, L.iP],
                           T = integ.V[c, L.iT], Y = Y)
    @test machF[c] === sqrt(integ.V[c, L.iu2]) / a
  end

  # Pointwise fields compute from U via primitives(physics, u) without reading V.
  fill!(integ.V, NaN)
  @test Oblique.evaluateField(integ, Oblique.DensityField()) == rhoF
  @test Oblique.evaluateField(integ, Oblique.VelocityField()) == velF
  @test Oblique.evaluateField(integ, Oblique.PressureField()) == pF
  @test Oblique.evaluateField(integ, Oblique.TemperatureField()) == TF
  @test Oblique.evaluateField(integ, Oblique.MassFractionField(mech, "OH")) == yOHF
  @test Oblique.evaluateField(integ, Oblique.MachField()) == machF
  @test Oblique.evaluateField(integ, Oblique.ConservedField(2)) == u2F
  @test Oblique.evaluateField(integ, Oblique.PrimitiveField(L.iP)) == vPF
  @test Oblique.evaluateField(integ, Oblique.CellField("KE", (u, v) -> v[L.iu2] / 2)) == keF

  # EddyViscosityField syncs automatically if needed.
  @test Oblique.evaluateField(integ, Oblique.EddyViscosityField()) == mutF

  # A name the mechanism does not hold is refused when the field is built, a
  # field of another mechanism's species by the run, and out-of-range indices.
  @test occursin("NO_SUCH", refusalOf(() -> Oblique.MassFractionField(mech, "NO_SUCH")))
  gri = Oblique.readCantera(GRI_MECHANISM)
  @test occursin("mechanism", refusalOf(() -> Oblique.evaluateField(integ, Oblique.MassFractionField(gri, "OH"))))
  @test occursin("MassFractionField", refusalOf(() -> Oblique.evaluateField(integ, Oblique.MassFractionField(99))))
  @test occursin("ConservedField", refusalOf(() -> Oblique.evaluateField(integ, Oblique.ConservedField(99))))
  @test occursin("PrimitiveField", refusalOf(() -> Oblique.evaluateField(integ, Oblique.PrimitiveField(99))))

  # One-step reacting gas supports indexed MassFractionField(1) and refuses named species.
  g1 = Oblique.CartesianGrid([6], [0.0], [1.0])
  Oblique.setBC!(g1, :left, Oblique.Zerograd()); Oblique.setBC!(g1, :right, Oblique.Zerograd())
  phys1 = Oblique.Euler(dim = 1, nScalars = 1,
                        thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1e5))
  sp1   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                               gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  integ1 = testRun(Oblique.Problem(phys1, sp1), Oblique.EulerExplicit(), g1)
  for c = 1 : g1.nCells
    y = 0.2 + 0.5 * Oblique.cellCentroid(g1, c)[1]
    Oblique.setConservedFromPrimitive!(phys1, integ1.U, c, 1.0, [10.0], 300.0, [y])
  end
  Oblique.sync!(integ1)
  y1 = Oblique.evaluateField(integ1, Oblique.MassFractionField(1))
  L1 = Oblique.layout(phys1)
  own1 = Oblique.ownedFlags(g1)
  @test y1[own1] == integ1.V[own1, L1.iY[1]]
  @test occursin("OneStepReacIdealGas", refusalOf(() -> Oblique.evaluateField(integ1, Oblique.MassFractionField(mech, "OH"))))
  @test occursin("EddyViscosityField", refusalOf(() -> Oblique.evaluateField(integ1, Oblique.EddyViscosityField())))
end

@asfunction @testset "Predefined fields on incompressible, low-Mach, diffusion and Burgers" begin
  mech = Oblique.readCantera(LI_MECHANISM)
  # Incompressible with Boussinesq buoyancy and WALE subgrid.
  g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = 1.0))
  end
  incPhys = Oblique.IncompressibleNavierStokes(
              dim = 2, density = 1.25, viscosity = 0.02, passiveScalars = 1, diffusivity = 0.01,
              buoyancy = Oblique.Boussinesq(beta = 0.01, Tref = 0.5, gravity = [0.0, -9.81]),
              subgrid = Oblique.WALE())
  incSp = Oblique.PressureVelocityFV(velocityCorrection = Oblique.FaceReconstruction(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  inc = pisoRun(g, Oblique.Problem(incPhys, incSp))
  Li = Oblique.layout(incPhys)
  for c = 1 : g.nCells
    x = Oblique.cellCentroid(g, c)
    inc.U[c, 1] = sin(pi * x[1]) * cos(pi * x[2])
    inc.U[c, 2] = -cos(pi * x[1]) * sin(pi * x[2])
    inc.U[c, Li.iP] = 2.0 + x[1] - 0.5 * x[2]
    inc.U[c, Li.iT] = 0.2 + 0.6 * x[1]
  end
  Oblique.sync!(inc)
  own = Oblique.ownedFlags(g)
  mutInc = Oblique.eddyViscosity(inc)
  fill!(inc.V, NaN)
  @test all(==(1.25), Oblique.evaluateField(inc, Oblique.DensityField())[own])
  @test Oblique.evaluateField(inc, Oblique.VelocityField())[own, :] == inc.U[own, Li.iu]
  @test Oblique.evaluateField(inc, Oblique.PressureField())[own] == inc.U[own, Li.iP]
  @test Oblique.evaluateField(inc, Oblique.TemperatureField())[own] == inc.U[own, Li.iT]
  @test Oblique.evaluateField(inc, Oblique.ConservedField(Li.iP))[own] == inc.U[own, Li.iP]
  @test Oblique.evaluateField(inc, Oblique.PrimitiveField(1))[own] == inc.U[own, 1]
  @test Oblique.evaluateField(inc, Oblique.CellField("u2", (u, v) -> u[1]^2 + u[2]^2))[own] ==
        inc.U[own, 1].^2 .+ inc.U[own, 2].^2
  @test Oblique.evaluateField(inc, Oblique.EddyViscosityField()) == mutInc
  @test occursin("MachField", refusalOf(() -> Oblique.evaluateField(inc, Oblique.MachField())))
  @test occursin("MassFractionField", refusalOf(() -> Oblique.evaluateField(inc, Oblique.MassFractionField(mech, "OH"))))
  @test occursin("MassFractionField", refusalOf(() -> Oblique.evaluateField(inc, Oblique.MassFractionField(1))))

  # Plain incompressible without buoyancy or subgrid refuses TemperatureField and EddyViscosityField.
  gPlain = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(gPlain, s, Oblique.NoSlipWall())
  end
  plain = pisoRun(gPlain, pisoProblem())
  @test occursin("TemperatureField", refusalOf(() -> Oblique.evaluateField(plain, Oblique.TemperatureField())))
  @test occursin("EddyViscosityField", refusalOf(() -> Oblique.evaluateField(plain, Oblique.EddyViscosityField())))

  # Low-Mach Navier-Stokes with IdealGasMixture and Smagorinsky subgrid.
  gas  = Oblique.IdealGasMixture(mech)
  lmPhys = Oblique.LowMachNavierStokes(
             dim = 2, thermo = gas, referencePressure = 101325.0,
             transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72,
                                                subgrid = Oblique.Smagorinsky()))
  lmSp = Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                    faceGradient = Oblique.Corrected())
  gLM = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  Ybase = Oblique.composition(mech; Y = ["H2" => 0.02, "O2" => 0.20, "OH" => 0.01, "H2O" => 0.05,
                                         "N2" => 0.72])
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(gLM, s, Oblique.NoSlipWall(temperature = 500.0))
  end
  lm = Oblique.init(Oblique.Problem(lmPhys, lmSp),
                    Oblique.PIMPLE(pressureSolver = Oblique.DirectLU()), gLM;
                    ws = Oblique.Workspace(300 * gLM.nCells),
                    control = Oblique.StepControl(cfl = 0.5, maxStep = 0.01))
  Llm = Oblique.layout(lmPhys)
  kOH = Oblique.speciesIndex(mech, "OH")
  kN2 = Oblique.speciesIndex(mech, "N2")
  for c = 1 : gLM.nCells
    x = Oblique.cellCentroid(gLM, c)
    Y = copy(Ybase)
    dY = 0.004 * x[1]
    Y[kOH] += dY; Y[kN2] -= dY
    Tc = 400.0 + 200.0 * x[1] + 50.0 * x[2]
    lm.U[c, 1] = 2.0 + 1.5 * x[2]
    lm.U[c, 2] = -0.5 + 0.8 * x[1]
    lm.U[c, Llm.iP] = 10.0 * x[1]
    lm.U[c, Llm.ih] = Oblique.enthalpy(gas; T = Tc, Y = SV(k -> Y[k], Val(length(Y))))
    for k = 1 : length(Y)
      lm.U[c, Llm.iY[k]] = Y[k]
    end
  end
  Oblique.sync!(lm)
  ownLM = Oblique.ownedFlags(gLM)
  Vlm = copy(lm.V)
  mutLM = Oblique.eddyViscosity(lm)
  fill!(lm.V, NaN)
  @test Oblique.evaluateField(lm, Oblique.DensityField())[ownLM] == Vlm[ownLM, Llm.irho]
  @test Oblique.evaluateField(lm, Oblique.VelocityField())[ownLM, :] == lm.U[ownLM, Llm.iu]
  @test Oblique.evaluateField(lm, Oblique.PressureField())[ownLM] == lm.U[ownLM, Llm.iP]
  @test Oblique.evaluateField(lm, Oblique.TemperatureField())[ownLM] == Vlm[ownLM, Llm.iT]
  @test Oblique.evaluateField(lm, Oblique.MassFractionField(mech, "OH"))[ownLM] == lm.U[ownLM, Llm.iY[kOH]]
  @test Oblique.evaluateField(lm, Oblique.MassFractionField(kOH))[ownLM] == lm.U[ownLM, Llm.iY[kOH]]
  @test Oblique.evaluateField(lm, Oblique.EddyViscosityField()) == mutLM
  machLM = Oblique.evaluateField(lm, Oblique.MachField())
  for c in Oblique.ownedCells(gLM)
    Y = SV(k -> lm.U[c, Llm.iY[k]], Val(length(mech.species)))
    a = Oblique.soundSpeed(gas; rho = Vlm[c, Llm.irho], p = lmPhys.referencePressure,
                           T = Vlm[c, Llm.iT], Y = Y)
    @test machLM[c] === sqrt(lm.U[c, 1]^2 + lm.U[c, 2]^2) / a
  end

  # Diffusion: TemperatureField, ConservedField(1), CellField; all others refused.
  gD = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(gD, s, Oblique.FixedValue(300.0))
  end
  diffProb = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                             Oblique.DiffusionFV())
  diff = testRun(diffProb, Oblique.EulerExplicit(), gD; fo = 0.2)
  for c = 1 : gD.nCells
    diff.U[c, 1] = 300.0 + 50.0 * Oblique.cellCentroid(gD, c)[1]
  end
  ownD = Oblique.ownedFlags(gD)
  @test Oblique.evaluateField(diff, Oblique.TemperatureField())[ownD] == diff.U[ownD, 1]
  @test Oblique.evaluateField(diff, Oblique.ConservedField(1))[ownD] == diff.U[ownD, 1]
  @test Oblique.evaluateField(diff, Oblique.CellField("T2", (u, v) -> u[1]^2))[ownD] == diff.U[ownD, 1].^2
  for f in (Oblique.DensityField(), Oblique.VelocityField(), Oblique.PressureField(),
            Oblique.MassFractionField(mech, "OH"), Oblique.MassFractionField(1), Oblique.MachField(),
            Oblique.PrimitiveField(1), Oblique.EddyViscosityField(), Oblique.ConservedField(2))
    @test occursin(string(nameof(typeof(f))), refusalOf(() -> Oblique.evaluateField(diff, f)))
  end

  # Burgers: ConservedField(1), PrimitiveField(1), CellField; flow fields refused.
  gB = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :bottom, :top)
    Oblique.setBC!(gB, s, Oblique.Zerograd())
  end
  bProb = Oblique.Problem(Oblique.Burgers(direction = [1.0, 0.5]),
                          Oblique.FiniteVolume(flux = Oblique.GodunovFlux(),
                                               reconstruction = Oblique.BarthJespersen(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  burg = testRun(bProb, Oblique.EulerExplicit(), gB)
  for c = 1 : gB.nCells
    burg.U[c, 1] = 0.3 + Oblique.cellCentroid(gB, c)[1]
  end
  ownB = Oblique.ownedFlags(gB)
  @test Oblique.evaluateField(burg, Oblique.ConservedField(1))[ownB] == burg.U[ownB, 1]
  @test Oblique.evaluateField(burg, Oblique.PrimitiveField(1))[ownB] == burg.U[ownB, 1]
  @test Oblique.evaluateField(burg, Oblique.CellField("sq", (u, v) -> u[1]^2 / 2))[ownB] ==
        burg.U[ownB, 1].^2 ./ 2
  for f in (Oblique.DensityField(), Oblique.VelocityField(), Oblique.PressureField(),
            Oblique.TemperatureField(), Oblique.MassFractionField(mech, "OH"), Oblique.MachField(),
            Oblique.EddyViscosityField(), Oblique.ConservedField(2), Oblique.PrimitiveField(2))
    @test occursin(string(nameof(typeof(f))), refusalOf(() -> Oblique.evaluateField(burg, f)))
  end

  # VectorBurgers: VelocityField, ConservedField, PrimitiveField, CellField; others refused.
  vbProb = Oblique.Problem(Oblique.VectorBurgers(dim = 2),
                           Oblique.FiniteVolume(flux = Oblique.RusanovFlux(),
                                                reconstruction = Oblique.BarthJespersen(),
                                                gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  vburg = testRun(vbProb, Oblique.EulerExplicit(), gB)
  for c = 1 : gB.nCells
    x = Oblique.cellCentroid(gB, c)
    vburg.U[c, 1] = x[1]; vburg.U[c, 2] = -2.0 * x[2]
  end
  @test Oblique.evaluateField(vburg, Oblique.VelocityField())[ownB, :] == vburg.U[ownB, 1:2]
  @test Oblique.evaluateField(vburg, Oblique.ConservedField(2))[ownB] == vburg.U[ownB, 2]
  @test Oblique.evaluateField(vburg, Oblique.PrimitiveField(1))[ownB] == vburg.U[ownB, 1]
  for f in (Oblique.DensityField(), Oblique.PressureField(), Oblique.TemperatureField(),
            Oblique.MassFractionField(mech, "OH"), Oblique.MachField(), Oblique.EddyViscosityField())
    @test occursin(string(nameof(typeof(f))), refusalOf(() -> Oblique.evaluateField(vburg, f)))
  end

  # Constructor refusals.
  @test occursin("ConservedField", refusalOf(() -> Oblique.ConservedField(0)))
  @test occursin("PrimitiveField", refusalOf(() -> Oblique.PrimitiveField(0)))
  @test occursin("MassFractionField", refusalOf(() -> Oblique.MassFractionField(0)))
  @test occursin("CellField", refusalOf(() -> Oblique.CellField("", (u, v) -> u[1])))
  @test occursin("CellField", refusalOf(() -> Oblique.CellField("x", (u, v) -> u[1]; width = 0)))
end

@asfunction @testset "Field evaluation on CheckedExec, MirrorExec and Float32" begin
  fieldsFor(L, mech) = Oblique.Field[
    Oblique.DensityField(),
    Oblique.VelocityField(),
    Oblique.PressureField(),
    Oblique.TemperatureField(),
    Oblique.MassFractionField(mech, "OH"),
    Oblique.MachField(),
    Oblique.ConservedField(2),
    Oblique.PrimitiveField(L.iP),
    Oblique.EddyViscosityField(),
    Oblique.CellField("KE", (u, v) -> v[L.iu2] / 2),
    Oblique.CellField("Momentum", (u, v) -> SV(u[2], u[3]); width = 2),
  ]

  # Serial reference.
  gSer = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  ser, mech = mixtureNSRun(gSer; subgrid = Oblique.WALE())
  fs = fieldsFor(Oblique.layout(ser.physics), mech)
  serVals = [Oblique.evaluateField(ser, f) for f in fs]

  # CheckedExec in Float64: every loop body admissible.
  gChk64 = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  chk64 = Oblique.CheckedExec()
  r64, _ = mixtureNSRun(gChk64; exec = chk64, subgrid = Oblique.WALE())
  for _ = 1 : 2
    for f in fs
      Oblique.evaluateField(r64, f)
    end
  end
  @test Oblique.admissible(chk64.report)

  # CheckedExec in Float32: admissible and zero float widening.
  gChk32 = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  chk32 = Oblique.CheckedExec()
  r32, _ = mixtureNSRun(gChk32; exec = chk32, wsFn = n -> Oblique.Workspace(n; T = Float32),
                        subgrid = Oblique.WALE())
  for _ = 1 : 2
    for f in fs
      val = Oblique.evaluateField(r32, f)
      @test eltype(val) === Float32
    end
  end
  @test Oblique.admissible(chk32.report)
  @test isempty(chk32.report.widened)

  # MirrorExec: every array read in every kernel is device-resident, bit-identical to serial.
  gMir = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  mir = Oblique.MirrorExec()
  rMir, _ = mixtureNSRun(gMir; exec = mir, wsFn = n -> Oblique.Workspace(Oblique.mirrorArena(n)),
                         subgrid = Oblique.WALE())
  mirVals = [Oblique.evaluateField(rMir, f) for f in fs]
  @test isempty(Oblique.onHost(mir.report))
  for (sv, mv) in zip(serVals, mirVals)
    @test mv == sv
  end
end

@asfunction @testset "Field evaluation on decomposed grids reproduces serial" begin
  # Compressible mixture + Smagorinsky on a 2x2 decomposed box.
  gSer = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 0.8])
  ser, mech = mixtureNSRun(gSer; subgrid = Oblique.Smagorinsky())
  L = Oblique.layout(ser.physics)
  fs = Oblique.Field[
    Oblique.DensityField(),
    Oblique.VelocityField(),
    Oblique.PressureField(),
    Oblique.TemperatureField(),
    Oblique.MassFractionField(mech, "OH"),
    Oblique.MachField(),
    Oblique.ConservedField(2),
    Oblique.PrimitiveField(L.iP),
    Oblique.EddyViscosityField(),
    Oblique.CellField("KE", (u, v) -> v[L.iu2] / 2),
  ]
  serVals = [Oblique.evaluateField(ser, f) for f in fs]
  serById = Dict(Oblique.domainCellId(gSer, c) => c for c in Oblique.ownedCells(gSer))

  grids, world = Oblique.loopbackGrids(
    Oblique.CartesianDecomposition([12, 10], [0.0, 0.0], [1.0, 0.8];
                                   nRanks = 4, procs = (2, 2), haloDepth = 2))
  rankVals = Vector{Any}(undef, 4)
  Oblique.lockstep(world) do r
    integ, _ = mixtureNSRun(grids[r]; subgrid = Oblique.Smagorinsky())
    rankVals[r] = [Oblique.evaluateField(integ, f) for f in fs]
  end
  for r = 1 : 4
    g = grids[r]
    for c in Oblique.ownedCells(g)
      cs = serById[Oblique.domainCellId(g, c)]
      for (k, sv) in enumerate(serVals)
        rv = rankVals[r][k]
        if sv isa AbstractVector
          @test rv[c] === sv[cs]
        else
          @test rv[c, :] == sv[cs, :]
        end
      end
    end
  end

  # Incompressible Boussinesq + WALE on a 3-rank partitioned octree.
  incPhys = Oblique.IncompressibleNavierStokes(
              dim = 2, density = 1.2, viscosity = 0.02, passiveScalars = 1, diffusivity = 0.01,
              buoyancy = Oblique.Boussinesq(beta = 0.01, Tref = 0.5, gravity = [0.0, -9.81]),
              subgrid = Oblique.WALE())
  incSp = Oblique.PressureVelocityFV(velocityCorrection = Oblique.FaceReconstruction(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  incProb = Oblique.Problem(incPhys, incSp)
  incFields = Oblique.Field[
    Oblique.DensityField(),
    Oblique.VelocityField(),
    Oblique.PressureField(),
    Oblique.TemperatureField(),
    Oblique.ConservedField(1),
    Oblique.PrimitiveField(3),
    Oblique.EddyViscosityField(),
    Oblique.CellField("speed2", (u, v) -> u[1]^2 + u[2]^2),
  ]
  function initTreeInc(g)
    for s in (:left, :right, :bottom, :top)
      Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = 1.0))
    end
    integ = Oblique.init(incProb, Oblique.PISO(pressureSolver = Oblique.Jacobi(nSweeps = 10)), g;
                         ws = Oblique.Workspace(300 * max(g.nCells, g.nFaces)),
                         control = Oblique.StepControl(cfl = 0.5))
    Li = Oblique.layout(incPhys)
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = sin(pi * x[1]) * cos(pi * x[2])
      integ.U[c, 2] = -cos(pi * x[1]) * sin(pi * x[2])
      integ.U[c, Li.iP] = 1.5 + x[1] - x[2]
      integ.U[c, Li.iT] = 0.3 + 0.5 * x[2]
    end
    Oblique.sync!(integ)
    return integ
  end

  refineFn = (x, l) -> l < 4 && (x[1] - 0.5)^2 + (x[2] - 0.5)^2 < 0.08
  tSer = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, refine = refineFn)
  iSer = initTreeInc(tSer)
  tSerVals = [Oblique.evaluateField(iSer, f) for f in incFields]
  tSerById = Dict(Oblique.domainCellId(tSer, c) => c for c in Oblique.ownedCells(tSer))

  tGrids, world3 = Oblique.loopbackOctreeGrids(tSer, Oblique.mortonPartition(tSer, 3); haloDepth = 2)
  tRankVals = Vector{Any}(undef, 3)
  Oblique.lockstep(world3) do r
    integ = initTreeInc(tGrids[r])
    tRankVals[r] = [Oblique.evaluateField(integ, f) for f in incFields]
  end
  for r = 1 : 3
    g = tGrids[r]
    for c in Oblique.ownedCells(g)
      cs = tSerById[Oblique.domainCellId(g, c)]
      for (k, sv) in enumerate(tSerVals)
        rv = tRankVals[r][k]
        if sv isa AbstractVector
          @test rv[c] === sv[cs]
        else
          @test rv[c, :] == sv[cs, :]
        end
      end
    end
  end
end

@asfunction @testset "outputVTK from fields matches hand-built files byte for byte" begin
  dir = mktempdir()

  # CartesianGrid: .vtr matches hand-built byte for byte, and MirrorExec matches SerialExec.
  g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  ser, mech = mixtureNSRun(g; subgrid = Oblique.Smagorinsky())
  L = Oblique.layout(ser.physics)
  fs = Oblique.Field[Oblique.DensityField(), Oblique.PressureField(),
                     Oblique.TemperatureField(), Oblique.MassFractionField(mech, "OH"),
                     Oblique.VelocityField()]
  dField = joinpath(dir, "box_field")
  dHand  = joinpath(dir, "box_hand")
  Oblique.outputVTK(ser, 0, dField, fs)
  kOH = Oblique.speciesIndex(mech, "OH")
  nc  = g.nCells
  Oblique.outputVTK(g, 0, dHand,
                    [(var = view(ser.U, 1:nc, L.irho),    name = "Density"),
                     (var = view(ser.V, 1:nc, L.iP),      name = "Pressure"),
                     (var = view(ser.V, 1:nc, L.iT),      name = "Temperature"),
                     (var = view(ser.V, 1:nc, L.iY[kOH]), name = "Y_OH")],
                    [(var = view(ser.V, 1:nc, L.iu),      name = "Velocity")])
  @test read(joinpath(dField, "out0.vtr")) == read(joinpath(dHand, "out0.vtr"))

  # Arrays named at output: a scalar, a vector and a field written as components.
  dNamed = joinpath(dir, "box_named")
  dNamedHand = joinpath(dir, "box_named_hand")
  grads = Oblique.GradientField(Oblique.VelocityField())
  Oblique.outputVTK(ser, 0, dNamed, ["Pressure[Pa]" => Oblique.PressureField(),
                                     "Velocity[m/s]" => Oblique.VelocityField(),
                                     "gradU" => grads])
  G = Oblique.evaluateField(ser, grads)
  Oblique.outputVTK(g, 0, dNamedHand,
                    [(var = view(ser.V, 1:nc, L.iP), name = "Pressure[Pa]");
                     [(var = view(G, 1:nc, k), name = "gradU_$k") for k = 1 : 4]],
                    [(var = view(ser.V, 1:nc, L.iu), name = "Velocity[m/s]")])
  @test read(joinpath(dNamed, "out0.vtr")) == read(joinpath(dNamedHand, "out0.vtr"))

  # MirrorExec: resident evaluation, one copy to host, identical bytes.
  gMir = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.75])
  mir = Oblique.MirrorExec()
  rMir, _ = mixtureNSRun(gMir; exec = mir, wsFn = n -> Oblique.Workspace(Oblique.mirrorArena(n)),
                         subgrid = Oblique.Smagorinsky())
  dMir = joinpath(dir, "box_mirror")
  Oblique.outputVTK(rMir, 0, dMir, fs)
  @test isempty(Oblique.onHost(mir.report))
  @test read(joinpath(dMir, "out0.vtr")) == read(joinpath(dField, "out0.vtr"))

  # OctreeGrid: .vtu matches hand-built byte for byte.
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                            refine = (x, l) -> l < 4 && (x[1] - 0.5)^2 + (x[2] - 0.5)^2 < 0.08)
  tRun, _ = mixtureNSRun(tree; subgrid = Oblique.Smagorinsky())
  dTreeF = joinpath(dir, "tree_field")
  dTreeH = joinpath(dir, "tree_hand")
  Oblique.outputVTK(tRun, 1, dTreeF, [Oblique.DensityField(), Oblique.PressureField(), Oblique.VelocityField()])
  nct = tree.nCells
  Oblique.outputVTK(tree, 1, dTreeH,
                    [(var = view(tRun.U, 1:nct, L.irho), name = "Density"),
                     (var = view(tRun.V, 1:nct, L.iP),   name = "Pressure")],
                    [(var = view(tRun.V, 1:nct, L.iu),   name = "Velocity")])
  @test read(joinpath(dTreeF, "out1.vtu")) == read(joinpath(dTreeH, "out1.vtu"))

  # Decomposed CartesianGrid: .pvtr and all piece .vtr match hand-built byte for byte.
  grids, world = Oblique.loopbackGrids(
    Oblique.CartesianDecomposition([10, 8], [0.0, 0.0], [1.0, 0.8];
                                   nRanks = 4, procs = (2, 2), haloDepth = 2))
  dParF = joinpath(dir, "par_field")
  dParH = joinpath(dir, "par_hand")
  Oblique.lockstep(world) do r
    integ, _ = mixtureNSRun(grids[r]; subgrid = Oblique.Smagorinsky())
    Oblique.outputVTK(integ, 0, dParF, [Oblique.DensityField(), Oblique.VelocityField()])
    ncr = grids[r].nCells
    Oblique.outputVTK(grids[r], 0, dParH,
                      [(var = view(integ.U, 1:ncr, L.irho), name = "Density")],
                      [(var = view(integ.V, 1:ncr, L.iu),   name = "Velocity")])
  end
  @test read(joinpath(dParF, "out0.pvtr")) == read(joinpath(dParH, "out0.pvtr"))
  for r = 0 : 3
    @test read(joinpath(dParF, "out0_$(r).vtr")) == read(joinpath(dParH, "out0_$(r).vtr"))
  end
end

@asfunction @testset "RunningAverage over fields and statistic fields" begin
  dir = mktempdir()

  # Uniformly accelerating periodic 2D incompressible stream: u(t) = u0 + f * t.
  function accelRun(; u0 = [0.5, -0.2], f = [2.0, -1.0], callbacks = (),
                    exec = Oblique.SerialExec(), wsFn = n -> Oblique.Workspace(n),
                    scheme = Oblique.PISO(pressureSolver = Oblique.DirectLU()))
    g = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
    phys = Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                              force = Oblique.UniformForce(f))
    prob = Oblique.Problem(phys, Oblique.PressureVelocityFV(
                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    integ = Oblique.init(prob, scheme, g;
                         ws = wsFn(200 * g.nCells), exec = exec,
                         control = Oblique.StepControl(cfl = 1e6, maxStep = 0.1),
                         callbacks = callbacks)
    fill!(integ.U, 0.0)
    Uh = zeros(g.nCells, Oblique.nVars(phys))
    Uh[:, 1] .= u0[1]; Uh[:, 2] .= u0[2]; Uh[:, 3] .= 3.0
    copyto!(integ.U, Uh)
    Oblique.sync!(integ)
    return integ
  end

  # Integer column form matches ConservedField form bit for bit.
  avgInt = Oblique.RunningAverage([1, 2]; products = [(1, 1), (1, 2)])
  avgCon = Oblique.RunningAverage([Oblique.ConservedField(1), Oblique.ConservedField(2)];
                                  products = [(Oblique.ConservedField(1), Oblique.ConservedField(1)),
                                              (Oblique.ConservedField(1), Oblique.ConservedField(2))])
  integ1 = accelRun(callbacks = (avgInt, avgCon))
  for _ = 1 : 6; Oblique.step!(integ1); end
  @test Oblique.average(avgInt) == Oblique.average(avgCon)

  # Fields, vector products (triangle for self-product), MeanField, RMSField, CovarianceField, FavreMeanField.
  avgF = Oblique.RunningAverage(
           [Oblique.DensityField(), Oblique.VelocityField(), Oblique.PressureField()];
           products = [(Oblique.VelocityField(), Oblique.VelocityField()),
                       (Oblique.DensityField(), Oblique.VelocityField()),
                       (Oblique.VelocityField(), Oblique.PressureField())],
           every = 2)
  integ2 = accelRun(callbacks = (avgF,))
  for _ = 1 : 6; Oblique.step!(integ2); end
  own = Oblique.ownedFlags(integ2.grid)

  # Exact trapezoidal mean of linear u(t) = u0 + f*t on [0, 0.6] with every = 2 (steps 0, 2, 4, 6).
  meanU = Oblique.evaluateField(integ2, Oblique.MeanField(avgF, Oblique.VelocityField()))
  @test size(meanU) == (integ2.grid.nCells, 2)
  @test maximum(abs, meanU[own, 1] .- (0.5 + 2.0 * 0.3)) < 1e-13
  @test maximum(abs, meanU[own, 2] .- (-0.2 - 1.0 * 0.3)) < 1e-13

  # Trapezoidal integral of (u0 + f*t)^2 at t = 0, 0.2, 0.4, 0.6 (3 intervals of 0.2):
  ts = [0.0, 0.2, 0.4, 0.6]
  uxs = [0.5 + 2.0 * t for t in ts]
  uys = [-0.2 - 1.0 * t for t in ts]
  trap(v) = sum((v[i] + v[i+1]) / 2 * (ts[i+1] - ts[i]) for i = 1 : length(ts) - 1) / (ts[end] - ts[1])
  covXX_exact = trap(uxs .^ 2) - trap(uxs)^2
  covXY_exact = trap(uxs .* uys) - trap(uxs) * trap(uys)
  covYY_exact = trap(uys .^ 2) - trap(uys)^2

  rmsU = Oblique.evaluateField(integ2, Oblique.RMSField(avgF, Oblique.VelocityField()))
  @test maximum(abs, rmsU[own, 1] .- sqrt(covXX_exact)) < 1e-12
  @test maximum(abs, rmsU[own, 2] .- sqrt(covYY_exact)) < 1e-12

  covUU = Oblique.evaluateField(integ2, Oblique.CovarianceField(avgF, Oblique.VelocityField(), Oblique.VelocityField()))
  @test size(covUU) == (integ2.grid.nCells, 3)   # upper triangle: xx, xy, yy
  @test maximum(abs, covUU[own, 1] .- covXX_exact) < 1e-12
  @test maximum(abs, covUU[own, 2] .- covXY_exact) < 1e-12
  @test maximum(abs, covUU[own, 3] .- covYY_exact) < 1e-12

  # The mean of a product, in the covariance's order, and the covariance from it.
  mUU = Oblique.evaluateField(integ2, Oblique.ProductMeanField(avgF, Oblique.VelocityField(), Oblique.VelocityField()))
  @test size(mUU) == (integ2.grid.nCells, 3)
  @test maximum(abs, mUU[own, 1] .- trap(uxs .^ 2)) < 1e-12
  @test maximum(abs, mUU[own, 2] .- trap(uxs .* uys)) < 1e-12
  @test maximum(abs, mUU[own, 3] .- trap(uys .^ 2)) < 1e-12
  A = Oblique.average(avgF)
  @test maximum(abs, mUU[own, :] .- A[own, 5:7]) < 1e-14   # columns 5:7 hold (u, u)
  @test Oblique.fieldComponentNames(Oblique.ProductMeanField(avgF, Oblique.VelocityField(), Oblique.VelocityField()),
                                    integ2.problem, 2) ==
        ["mean_Velocity_x_Velocity_x", "mean_Velocity_x_Velocity_y", "mean_Velocity_y_Velocity_y"]
  mPU = Oblique.evaluateField(integ2, Oblique.ProductMeanField(avgF, Oblique.PressureField(), Oblique.VelocityField()))
  mUP = Oblique.evaluateField(integ2, Oblique.ProductMeanField(avgF, Oblique.VelocityField(), Oblique.PressureField()))
  @test mPU == mUP

  # Transposed product lookup works for CovarianceField(avg, P, u) when (u, P) was averaged.
  covUP = Oblique.evaluateField(integ2, Oblique.CovarianceField(avgF, Oblique.VelocityField(), Oblique.PressureField()))
  covPU = Oblique.evaluateField(integ2, Oblique.CovarianceField(avgF, Oblique.PressureField(), Oblique.VelocityField()))
  @test covUP == covPU

  # Constant-density Favre mean equals Reynolds mean.
  favreU = Oblique.evaluateField(integ2, Oblique.FavreMeanField(avgF, Oblique.VelocityField()))
  @test maximum(abs, favreU[own, :] .- meanU[own, :]) < 1e-14

  # Variable-density Favre mean on compressible flow: <rho u> / <rho> != <u>.
  gC = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  pC = Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS),
                       Oblique.FiniteVolume(flux = Oblique.RoeFlux(),
                                            reconstruction = Oblique.BarthJespersen(),
                                            gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  avgC = Oblique.RunningAverage([Oblique.DensityField(), Oblique.VelocityField()];
                                products = [(Oblique.DensityField(), Oblique.VelocityField())])
  iC = Oblique.init(pC, Oblique.EulerExplicit(), gC; ws = Oblique.Workspace(200 * gC.nCells),
                    control = Oblique.StepControl(cfl = 0.2), callbacks = (avgC,))
  for c = 1 : gC.nCells
    x = Oblique.cellCentroid(gC, c)
    rho = 1.0 + 0.3 * sin(2pi * x[1])
    Oblique.setConservedFromPrimitive!(pC.physics, iC.U, c, rho, [50.0 + 20.0 * cos(2pi * x[1]), 10.0],
                                       300.0 + 40.0 * sin(2pi * x[2]), Float64[])
  end
  Oblique.sync!(iC)
  for _ = 1 : 5; Oblique.step!(iC); end
  A = Oblique.average(avgC)
  favC = Oblique.evaluateField(iC, Oblique.FavreMeanField(avgC, Oblique.VelocityField()))
  ownC = Oblique.ownedFlags(gC)
  @test maximum(abs, favC[ownC, 1] .- (A[ownC, 4] ./ A[ownC, 1])) < 1e-12
  @test maximum(abs, favC[ownC, 2] .- (A[ownC, 5] ./ A[ownC, 1])) < 1e-12

  # Plotting statistic fields with outputVTK works in one call.
  dStat = joinpath(dir, "stats_vtk")
  Oblique.outputVTK(integ2, 0, dStat,
                    [Oblique.MeanField(avgF, Oblique.VelocityField()),
                     Oblique.RMSField(avgF, Oblique.VelocityField()),
                     Oblique.CovarianceField(avgF, Oblique.VelocityField(), Oblique.VelocityField()),
                     Oblique.FavreMeanField(avgF, Oblique.VelocityField())])
  @test isfile(joinpath(dStat, "out0.vtr"))

  # A continued run the uninterrupted one's bit for bit, with every = 3 and the
  # restart at step 4, between two samples.
  dCont = joinpath(dir, "cont")
  avgFull = Oblique.RunningAverage([Oblique.VelocityField(), Oblique.PressureField()];
                                   products = [(Oblique.VelocityField(), Oblique.VelocityField())],
                                   every = 3)
  iFull = accelRun(callbacks = (avgFull,))
  for _ = 1 : 9; Oblique.step!(iFull); end

  avgPart1 = Oblique.RunningAverage([Oblique.VelocityField(), Oblique.PressureField()];
                                    products = [(Oblique.VelocityField(), Oblique.VelocityField())],
                                    every = 3, dir = dCont, interval = 4)
  iPart1 = accelRun(callbacks = (Oblique.Restart(dCont; interval = 4), avgPart1))
  for _ = 1 : 4; Oblique.step!(iPart1); end

  avgPart2 = Oblique.RunningAverage([Oblique.VelocityField(), Oblique.PressureField()];
                                    products = [(Oblique.VelocityField(), Oblique.VelocityField())],
                                    every = 3)
  iPart2 = accelRun(callbacks = (avgPart2,))
  Oblique.readRestart!(iPart2, dCont, 4)
  Oblique.readAverage!(avgPart2, iPart2, dCont, 4)
  for _ = 1 : 5; Oblique.step!(iPart2); end
  @test Oblique.average(avgPart2) == Oblique.average(avgFull)

  # Reading an average file into a different set of fields is refused by name.
  avgWrong = Oblique.RunningAverage([Oblique.DensityField(), Oblique.VelocityField()];
                                    products = [(Oblique.VelocityField(), Oblique.VelocityField())],
                                    every = 3)
  iWrong = accelRun(callbacks = (avgWrong,))
  Oblique.readRestart!(iWrong, dCont, 4)
  errMsg = refusalOf(() -> Oblique.readAverage!(avgWrong, iWrong, dCont, 4))
  @test occursin("Pressure", errMsg) && occursin("Density", errMsg)

  # Setup refusal at init for an unsupported field in RunningAverage.
  gB = Oblique.CartesianGrid([6, 6], [0.0, 0.0], [1.0, 1.0])
  for s in (:left, :right, :bottom, :top); Oblique.setBC!(gB, s, Oblique.Zerograd()); end
  bProb = Oblique.Problem(Oblique.Burgers(direction = [1.0, 0.0]),
                          Oblique.FiniteVolume(flux = Oblique.GodunovFlux(),
                                               reconstruction = Oblique.BarthJespersen(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  @test occursin("TemperatureField",
                 refusalOf(() -> testRun(bProb, Oblique.EulerExplicit(), gB;
                                         callbacks = (Oblique.RunningAverage([Oblique.TemperatureField()]),))))

  # Statistic field refusals when field or product was not averaged.
  avgOnlyU = Oblique.RunningAverage([Oblique.VelocityField()])
  @test occursin("Pressure", refusalOf(() -> Oblique.evaluateField(integ2, Oblique.MeanField(avgOnlyU, Oblique.PressureField()))))
  @test occursin("product", refusalOf(() -> Oblique.evaluateField(integ2, Oblique.RMSField(avgOnlyU, Oblique.VelocityField()))))
  @test occursin("product", refusalOf(() -> Oblique.evaluateField(integ2, Oblique.CovarianceField(avgOnlyU, Oblique.VelocityField(), Oblique.VelocityField()))))
  @test occursin("product", refusalOf(() -> Oblique.evaluateField(integ2, Oblique.ProductMeanField(avgOnlyU, Oblique.VelocityField(), Oblique.VelocityField()))))
  @test occursin("DensityField", refusalOf(() -> Oblique.evaluateField(integ2, Oblique.FavreMeanField(avgOnlyU, Oblique.VelocityField()))))
  @test occursin("every", refusalOf(() -> Oblique.RunningAverage([Oblique.VelocityField()]; every = 0)))

  # CheckedExec and MirrorExec on RunningAverage of fields and statistic fields.
  jacobiPISO = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 20),
                            pressureSolver = Oblique.Jacobi(nSweeps = 40))
  chk = Oblique.CheckedExec()
  avgChk = Oblique.RunningAverage([Oblique.DensityField(), Oblique.VelocityField()];
                                  products = [(Oblique.VelocityField(), Oblique.VelocityField()),
                                              (Oblique.DensityField(), Oblique.VelocityField())])
  iChk = accelRun(callbacks = (avgChk,), exec = chk, scheme = jacobiPISO)
  for _ = 1 : 4; Oblique.step!(iChk); end
  for _ = 1 : 2
    Oblique.evaluateField(iChk, Oblique.MeanField(avgChk, Oblique.VelocityField()))
    Oblique.evaluateField(iChk, Oblique.RMSField(avgChk, Oblique.VelocityField()))
    Oblique.evaluateField(iChk, Oblique.CovarianceField(avgChk, Oblique.VelocityField(), Oblique.VelocityField()))
    Oblique.evaluateField(iChk, Oblique.ProductMeanField(avgChk, Oblique.VelocityField(), Oblique.VelocityField()))
    Oblique.evaluateField(iChk, Oblique.FavreMeanField(avgChk, Oblique.VelocityField()))
  end
  @test Oblique.admissible(chk.report)

  mir = Oblique.MirrorExec()
  avgMir = Oblique.RunningAverage([Oblique.DensityField(), Oblique.VelocityField()];
                                  products = [(Oblique.VelocityField(), Oblique.VelocityField()),
                                              (Oblique.DensityField(), Oblique.VelocityField())])
  iMir = accelRun(callbacks = (avgMir,), exec = mir, scheme = jacobiPISO,
                  wsFn = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  for _ = 1 : 4; Oblique.step!(iMir); end
  mMean = Oblique.evaluateField(iMir, Oblique.MeanField(avgMir, Oblique.VelocityField()))
  mRms  = Oblique.evaluateField(iMir, Oblique.RMSField(avgMir, Oblique.VelocityField()))
  mCov  = Oblique.evaluateField(iMir, Oblique.CovarianceField(avgMir, Oblique.VelocityField(), Oblique.VelocityField()))
  mFav  = Oblique.evaluateField(iMir, Oblique.FavreMeanField(avgMir, Oblique.VelocityField()))
  mProd = Oblique.evaluateField(iMir, Oblique.ProductMeanField(avgMir, Oblique.VelocityField(), Oblique.VelocityField()))
  @test isempty(Oblique.onHost(mir.report))
  @test mMean == Oblique.evaluateField(iChk, Oblique.MeanField(avgChk, Oblique.VelocityField()))
  @test mRms  == Oblique.evaluateField(iChk, Oblique.RMSField(avgChk, Oblique.VelocityField()))
  @test mCov  == Oblique.evaluateField(iChk, Oblique.CovarianceField(avgChk, Oblique.VelocityField(), Oblique.VelocityField()))
  @test mFav  == Oblique.evaluateField(iChk, Oblique.FavreMeanField(avgChk, Oblique.VelocityField()))
  @test mProd == Oblique.evaluateField(iChk, Oblique.ProductMeanField(avgChk, Oblique.VelocityField(), Oblique.VelocityField()))
end

@asfunction @testset "GradientField, VorticityField, QCriterionField, DilatationField and composition" begin
  # Linear fields on every mesh kind: CartesianGrid (2D & 3D), UnstructGrid, OctreeGrid, cut cells.
  # u(x, y) = (1.0 + 2x - 3y, -0.5 + 4x + 5y), T(x, y) = 300 + 10x - 7y.
  # grad(u) = [2 -3; 4 5], omega_z = 4 - (-3) = 7, div(u) = 2 + 5 = 7,
  # Q = 1/2 (||Omega||^2 - ||S||^2) = -1/2 (4 + (-12) + (-12) + 25) = -2.5.
  A2 = [2.0 -3.0; 4.0 5.0]
  gT2 = [10.0, -7.0]
  omega2 = A2[2, 1] - A2[1, 2]
  div2   = A2[1, 1] + A2[2, 2]
  q2     = -0.5 * sum(A2[i, j] * A2[j, i] for i = 1:2, j = 1:2)

  function checkLinear2D(grid; tol = 1e-11)
    for s in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, s, Oblique.SlipWall())
    end
    phys = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    sp   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(),
                                reconstruction = Oblique.BarthJespersen(),
                                gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
    integ = Oblique.init(Oblique.Problem(phys, sp), Oblique.EulerExplicit(), grid;
                         ws = Oblique.Workspace(300 * max(grid.nCells, grid.nFaces)),
                         control = Oblique.StepControl(cfl = 0.2))
    for c = 1 : grid.nCells
      x = Oblique.valueLocation(grid, c)
      u = [1.0 + A2[1, 1] * x[1] + A2[1, 2] * x[2],
           -0.5 + A2[2, 1] * x[1] + A2[2, 2] * x[2]]
      Tc = 300.0 + gT2[1] * x[1] + gT2[2] * x[2]
      Oblique.setConservedFromPrimitive!(phys, integ.U, c, 1.2, u, Tc, Float64[])
    end
    Oblique.sync!(integ)
    own = Oblique.ownedFlags(grid)
    gT  = Oblique.evaluateField(integ, Oblique.GradientField(Oblique.TemperatureField()))
    gU  = Oblique.evaluateField(integ, Oblique.GradientField(Oblique.VelocityField()))
    vor = Oblique.evaluateField(integ, Oblique.VorticityField())
    qc  = Oblique.evaluateField(integ, Oblique.QCriterionField())
    div = Oblique.evaluateField(integ, Oblique.DilatationField())

    @test maximum(abs, gT[own, 1] .- gT2[1]) < tol
    @test maximum(abs, gT[own, 2] .- gT2[2]) < tol
    @test maximum(abs, gU[own, 1] .- A2[1, 1]) < tol
    @test maximum(abs, gU[own, 2] .- A2[1, 2]) < tol
    @test maximum(abs, gU[own, 3] .- A2[2, 1]) < tol
    @test maximum(abs, gU[own, 4] .- A2[2, 2]) < tol
    @test maximum(abs, vor[own] .- omega2) < tol
    @test maximum(abs, qc[own]  .- q2) < tol
    @test maximum(abs, div[own] .- div2) < tol
  end

  # 1. CartesianGrid 2D
  checkLinear2D(Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 0.8]))
  # 2. UnstructGrid 2D (skewed block)
  uGrid = Oblique.UnstructGrid(Oblique.BlockMesh([0.0 0.0; 1.0 0.1; 1.1 0.9; -0.05 0.8],
                                                 [Oblique.MeshBlock([1, 2, 3, 4], [7, 6])]))
  checkLinear2D(uGrid)
  # 3. OctreeGrid 2D with hanging nodes
  oGrid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                             refine = (x, l) -> l < 4 && (x[1] - 0.5)^2 + (x[2] - 0.5)^2 < 0.08)
  checkLinear2D(oGrid)
  # 4. Cut-cell grid (octree with embedded cylinder)
  cGrid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
  Oblique.embedBoundary!(cGrid, Oblique.Sphere([0.5, 0.5], 0.2))
  checkLinear2D(cGrid; tol = 1e-10)

  # 5. 3D linear velocity field: check 3-vector VorticityField, QCriterionField, DilatationField.
  A3 = [1.0 -2.0 3.0; 4.0 -1.5 2.5; -1.0 0.5 2.0]
  omega3 = [A3[3, 2] - A3[2, 3], A3[1, 3] - A3[3, 1], A3[2, 1] - A3[1, 2]]
  div3   = A3[1, 1] + A3[2, 2] + A3[3, 3]
  q3     = -0.5 * sum(A3[i, j] * A3[j, i] for i = 1:3, j = 1:3)
  g3 = Oblique.CartesianGrid([5, 5, 5], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
  for s in keys(g3.boundaryGroup); Oblique.setBC!(g3, s, Oblique.NoSlipWall()); end
  p3 = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 0.01),
                       Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  i3 = Oblique.init(p3, Oblique.PISO(pressureSolver = Oblique.Jacobi(nSweeps = 10)), g3;
                    ws = Oblique.Workspace(200 * g3.nCells),
                    control = Oblique.StepControl(cfl = 0.5))
  for c = 1 : g3.nCells
    x = Oblique.cellCentroid(g3, c)
    for d = 1 : 3
      i3.U[c, d] = A3[d, 1] * x[1] + A3[d, 2] * x[2] + A3[d, 3] * x[3]
    end
  end
  Oblique.sync!(i3)
  own3 = Oblique.ownedFlags(g3)
  vor3 = Oblique.evaluateField(i3, Oblique.VorticityField())
  qc3  = Oblique.evaluateField(i3, Oblique.QCriterionField())
  dv3  = Oblique.evaluateField(i3, Oblique.DilatationField())
  @test size(vor3) == (g3.nCells, 3)
  for d = 1 : 3
    @test maximum(abs, vor3[own3, d] .- omega3[d]) < 1e-11
  end
  @test maximum(abs, qc3[own3] .- q3) < 1e-11
  @test maximum(abs, dv3[own3] .- div3) < 1e-11

  # 1D refusals for VorticityField and QCriterionField; DilatationField works in 1D.
  g1 = Oblique.CartesianGrid([8], [0.0], [1.0])
  Oblique.setBC!(g1, :left, Oblique.Zerograd()); Oblique.setBC!(g1, :right, Oblique.Zerograd())
  p1 = eulerProblem(1)
  i1 = testRun(p1, Oblique.EulerExplicit(), g1)
  for c = 1 : g1.nCells
    x = Oblique.cellCentroid(g1, c)[1]
    Oblique.setConservedFromPrimitive!(p1.physics, i1.U, c, 1.0, [2.0 + 3.0 * x], 300.0, Float64[])
  end
  Oblique.sync!(i1)
  @test maximum(abs, Oblique.evaluateField(i1, Oblique.DilatationField())[Oblique.ownedFlags(g1)] .- 3.0) < 1e-11
  @test occursin("1D", refusalOf(() -> Oblique.evaluateField(i1, Oblique.VorticityField())))
  @test occursin("1D", refusalOf(() -> Oblique.evaluateField(i1, Oblique.QCriterionField())))

  # Composition BOTH ways + decomposed bit-identity:
  #   GradientField(MeanField(avg, f)) and MeanField(avg, GradientField(f))
  function composedRun(grid; exec = Oblique.SerialExec(), wsFn = n -> Oblique.Workspace(n))
    for s in keys(grid.boundaryGroup)
      grid.boundaryGroup[s].boundaryCondition isa Oblique.Periodic && continue
      Oblique.setBC!(grid, s, Oblique.SlipWall())
    end
    phys = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    sp   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(),
                                reconstruction = Oblique.BarthJespersen(),
                                gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
    avg  = Oblique.RunningAverage(
             [Oblique.VelocityField(), Oblique.TemperatureField(),
              Oblique.GradientField(Oblique.VelocityField()),
              Oblique.VorticityField()];
             products = [(Oblique.GradientField(Oblique.VelocityField()),
                          Oblique.GradientField(Oblique.VelocityField()))],
             every = 2)
    integ = Oblique.init(Oblique.Problem(phys, sp), Oblique.EulerExplicit(), grid;
                         ws = wsFn(400 * max(grid.nCells, grid.nFaces)), exec = exec,
                         control = Oblique.StepControl(cfl = 0.2), callbacks = (avg,))
    T = eltype(integ.U)
    Uh = zeros(T, grid.nCells, Oblique.nVars(phys))
    for c = 1 : grid.nCells
      x = Oblique.cellCentroid(grid, c)
      rho = 1.0 + 0.1 * sin(2pi * x[1]) * cos(2pi * x[2])
      ux  = 20.0 + 5.0 * sin(2pi * x[2])
      uy  = -10.0 + 4.0 * cos(2pi * x[1])
      Tc  = 300.0 + 25.0 * sin(2pi * x[1])
      Oblique.setConservedFromPrimitive!(phys, Uh, c, rho, [ux, uy], Tc, Float64[])
    end
    copyto!(integ.U, Uh)
    Oblique.sync!(integ)
    for _ = 1 : 4; Oblique.step!(integ); end
    # Poison V to prove GradientField(MeanField(avg, ...)) needs no sync of U/V.
    fill!(integ.V, convert(T, NaN))
    gradOfMean = Oblique.evaluateField(integ, Oblique.GradientField(Oblique.MeanField(avg, Oblique.VelocityField())))
    meanOfGrad = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.GradientField(Oblique.VelocityField())))
    meanVort   = Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.VorticityField()))
    covGrad    = Oblique.evaluateField(integ, Oblique.CovarianceField(avg, Oblique.GradientField(Oblique.VelocityField()),
                                                                      Oblique.GradientField(Oblique.VelocityField())))
    return gradOfMean, meanOfGrad, meanVort, covGrad
  end

  # 1-rank CartesianGrid with periodic = (true, true) exercises fillPeriodic! on MeanField.
  gBoxPer = Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  bGM, bMG, _, _ = composedRun(gBoxPer)
  @test maximum(abs, bGM[Oblique.ownedFlags(gBoxPer), :] .- bMG[Oblique.ownedFlags(gBoxPer), :]) < 1e-12

  # 1-rank periodic CartesianDecomposition (diagonal periodic corners in halo) vs 4-rank decomposed.
  gSer = Oblique.partitionedGrid(
    Oblique.CartesianDecomposition([12, 10], [0.0, 0.0], [1.0, 1.0];
                                   nRanks = 1, haloDepth = 2, periodic = (true, true)), 0)
  sGM, sMG, sMV, sCG = composedRun(gSer)
  serById = Dict(Oblique.domainCellId(gSer, c) => c for c in Oblique.ownedCells(gSer))
  # The gradient and the time average are both linear: grad <u> is <grad u> to round-off.
  ownS = Oblique.ownedFlags(gSer)
  @test maximum(abs, sGM[ownS, :] .- sMG[ownS, :]) < 1e-12

  # A decomposed 2x2 periodic box reproduces serial bit for bit.
  grids, world = Oblique.loopbackGrids(
    Oblique.CartesianDecomposition([12, 10], [0.0, 0.0], [1.0, 1.0];
                                   nRanks = 4, procs = (2, 2), haloDepth = 2,
                                   periodic = (true, true)))
  rankOut = Vector{Any}(undef, 4)
  Oblique.lockstep(world) do r
    rankOut[r] = composedRun(grids[r])
  end
  for r = 1 : 4
    g = grids[r]
    rGM, rMG, rMV, rCG = rankOut[r]
    for c in Oblique.ownedCells(g)
      cs = serById[Oblique.domainCellId(g, c)]
      @test rGM[c, :] == sGM[cs, :]
      @test rMG[c, :] == sMG[cs, :]
      @test rMV[c]    === sMV[cs]
      @test rCG[c, :] == sCG[cs, :]
    end
  end

  # CheckedExec in Float64 and MirrorExec for GradientField, the velocity-gradient fields and both compositions.
  gChk = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  chk = Oblique.CheckedExec()
  composedRun(gChk; exec = chk)
  @test Oblique.admissible(chk.report)

  gMir = Oblique.partitionedGrid(
    Oblique.CartesianDecomposition([12, 10], [0.0, 0.0], [1.0, 1.0];
                                   nRanks = 1, haloDepth = 2, periodic = (true, true)), 0)
  mir = Oblique.MirrorExec()
  mGM, mMG, mMV, mCG = composedRun(gMir; exec = mir,
                                   wsFn = n -> Oblique.Workspace(Oblique.mirrorArena(n)))
  @test isempty(Oblique.onHost(mir.report))
  @test mGM == sGM && mMG == sMG && mMV == sMV && mCG == sCG
end
