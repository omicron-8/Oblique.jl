# 1D laminar premixed flames of detailed chemistry under LowMachNavierStokes
# and PIMPLE, compared against Cantera's freely propagating flames:
#
#   1. Lean H2-air (Burke 2012, phi = 0.5, 298 K, 1 bar, 9 species) under
#      MassFluxContinuity and DilatationContinuity (Cantera S_L = 0.5272 m/s).
#   2. Stoichiometric CH4-air (Smooke skeletal, phi = 1.0, 300 K, 1 atm,
#      16 species; Cantera S_L = 0.4143 m/s).
#
# Removing the acoustic CFL limit allows convective time steps (~6-20 us),
# running a full flame time in seconds on a single CPU thread.

using Oblique
using Printf

const DATA = joinpath(@__DIR__, "..", "test", "data")

function readCanteraFlame(name)
  speeds, speed, lewis = Float64[], nothing, Float64[]
  x, T, Y = Float64[], Float64[], Vector{Float64}[]
  for line in eachline(joinpath(DATA, "cantera", "flames", name * ".txt"))
    startswith(line, "#") && continue
    t = split(line); isempty(t) && continue
    if t[1] == "speeds"
      speeds = parse.(Float64, t[3:2:end])
    elseif t[1] == "speed"
      speed = parse(Float64, t[2])
    elseif t[1] == "lewis"
      lewis = parse.(Float64, t[2:end])
    elseif t[1] == "point"
      v = parse.(Float64, t[2:end])
      push!(x, v[1]); push!(T, v[3]); push!(Y, v[4:end])
    end
  end
  return (speed = something(speed, speeds[end]), lewis = lewis, x = x, T = T, Y = Y)
end

function interp(xs, vs, x)
  x <= xs[1] && return vs[1]
  x >= xs[end] && return vs[end]
  i = searchsortedlast(xs, x)
  i == length(xs) && return vs[end]
  w = (x - xs[i]) / (xs[i + 1] - xs[i])
  return (1 - w) * vs[i] + w * vs[i + 1]
end

##
function runLowMachFlame(label, mechPath, flameName, fuelName, p0;
                         len = 4.5e-3, nc = 100, tEnd = 5.0e-4,
                         continuity = Oblique.MassFluxContinuity(),
                         skipTol = 0.0)
  mech  = Oblique.readCantera(joinpath(DATA, "mechanisms", mechPath))
  gas   = Oblique.IdealGasMixture(mech)
  kin   = Oblique.Kinetics(mech)
  fits  = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits),
                                 conduction = Oblique.MixtureConductivity(fits))
  fl    = readCanteraFlame(flameName)
  Tu    = fl.T[1]
  NS    = length(mech.species)
  Yu    = fl.Y[1]
  rhoU  = Oblique.density(gas; p = p0, T = Tu, Y = Oblique.SmallVec(ntuple(k -> Yu[k], Val(NS))))
  iFuel = findfirst(==(fuelName), mech.species)
  xMid  = fl.x[findfirst(>=(0.5 * (fl.T[1] + fl.T[end])), fl.T)]

  g = Oblique.CartesianGrid([nc], [0.0], [len])
  Oblique.setBC!(g, :left,  Oblique.VelocityInlet(velocity = [fl.speed], temperature = Tu,
                                                  Y = Yu, scalars = Oblique.StatedFlux()))
  Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))

  physics = Oblique.LowMachNavierStokes(
              dim = 1, thermo = gas, referencePressure = p0,
              source = kin,
              transport = Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits)))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.LinearUpwind(Oblique.Unlimited()),
              scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
              gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.DirectLU(),
              timeDerivative = Oblique.BDF2(),
              continuity = continuity, chemistrySkipTolerance = skipTol,
              outerCorrectors = 2, outerTolerance = 1e-7, correctors = 2,
              stiffIntegrator = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-11))
  exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, g; exec = exec,
                       ws = Oblique.Workspace(800_000),
                       control = Oblique.StepControl(cfl = 0.4, maxStep = 2.0e-5))
  L = Oblique.layout(physics)
  for c = 1 : g.nCells
    xc = Oblique.cellCentroid(g, c)[1] - 1.5e-3 + xMid
    Tc = interp(fl.x, fl.T, xc)
    Yc = interp(fl.x, fl.Y, xc)
    Ys = Oblique.SmallVec(ntuple(k -> Yc[k], Val(NS)))
    rhoc = Oblique.density(gas; p = p0, T = Tc, Y = Ys)
    integ.U[c, 1]    = rhoU * fl.speed / rhoc
    integ.U[c, L.iP] = 0.0
    integ.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc, Y = Ys)
    for k = 1 : NS
      integ.U[c, L.iY[k]] = Yc[k]
    end
  end
  Oblique.sync!(integ)

  t0 = time()
  Oblique.solve!(integ, tEnd)
  wall = time() - t0

  C, gB, wB = zeros(NS), zeros(NS), zeros(NS)
  omegaFuel, Tmax = 0.0, 0.0
  for c = 1 : g.nCells
    Oblique.isOwned(g, c) || continue
    Tc   = integ.V[c, L.iT]
    rhoc = integ.V[c, L.irho]
    for k = 1 : NS
      C[k] = rhoc * integ.U[c, L.iY[k]] * gas.inverseW[k]
    end
    Oblique.speciesGibbs!(gB, gas, Tc)
    Oblique.productionRates!(wB, kin.table, Tc, C, gB)
    omegaFuel += (-wB[iFuel] / gas.inverseW[iFuel]) * Oblique.cellVolume(g, c)
    Tmax = max(Tmax, Tc)
  end
  SL = omegaFuel / (rhoU * Yu[iFuel])
  errPct = 100.0 * (SL - fl.speed) / fl.speed
  @printf("%-34s  S_L = %.4f m/s (Cantera %.4f, %+.2f%%)  Tmax = %.1f K  wall = %.2f s\n",
          label, SL, fl.speed, errPct, Tmax, wall)
  return integ, g, L
end

runLowMachFlame("H2 phi=0.5 (MassFlux)",   "burke2012/burke2012.yaml", "burke2012_phi0.5_298K_1bar", "H2",  1.0e5)
runLowMachFlame("H2 phi=0.5 (Dilatation)", "burke2012/burke2012.yaml", "burke2012_phi0.5_298K_1bar", "H2",  1.0e5;
                continuity = Oblique.DilatationContinuity())
runLowMachFlame("CH4 phi=1.0 (Smooke)",    "smooke/smooke.yaml",       "smooke_phi1",                "CH4", 101325.0;
                len = 4.0e-3, tEnd = 3.0e-4)
