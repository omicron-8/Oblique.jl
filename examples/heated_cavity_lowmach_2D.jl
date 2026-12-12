# Natural convection in a differentially heated square cavity at large
# temperature difference (epsilon = (TH - TC) / (TH + TC) = 0.6, TH / TC = 4),
# the low-Mach benchmark of Le Quere et al. (2005):
#
#   Air (IdealGas, gamma = 1.4, Cp = 1004.5 J/(kg K), Pr = 0.71, Sutherland
#   viscosity) in a closed square cavity of side L with isothermal left (TH = 960 K)
#   and right (TC = 240 K) walls, adiabatic top and bottom walls, and full
#   variable-density buoyancy via Gravity([0, -g]) balanced face by face against
#   p_rgh. Global mass conservation determines the thermodynamic pressure p0(t).
#
# Default run: Ra = 1e4 on 32x32 (~15 s), checking mass conservation to machine
# precision, left/right Nusselt balance, and p0/p0_0 < 1.
# Set OBLIQUE_STUDIES=1 to also run Ra = 1e6 on 64x64 (Le Quere et al. 2005
# benchmark: p0 / p0_0 = 0.92449, Nu = 8.687).

using Oblique
using Printf

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

##
function runHeatedCavity(; Ra = 1.0e4, n = 32, tFactor = 1.8)
  p0  = 101325.0
  T0  = 600.0
  eps = 0.6
  TH  = T0 * (1.0 + eps)
  TC  = T0 * (1.0 - eps)
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  Pr  = 0.71
  law = Oblique.Sutherland()
  mu0 = Oblique.viscosity(law, T0)
  rho0 = Oblique.density(gas; p = p0, T = T0)
  gAcc = 9.81
  # Ra = Pr * rho0^2 * g * 2*eps * L^3 / mu0^2
  Lside = cbrt(Ra * mu0^2 / (Pr * rho0^2 * gAcc * 2.0 * eps))
  tDiff = rho0 * Lside^2 * Pr / mu0

  g = Oblique.CartesianGrid([n, n], [0.0, 0.0], [Lside, Lside])
  Oblique.setBC!(g, :left,   Oblique.NoSlipWall(temperature = TH))
  Oblique.setBC!(g, :right,  Oblique.NoSlipWall(temperature = TC))
  Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
  Oblique.setBC!(g, :top,    Oblique.NoSlipWall())

  physics = Oblique.LowMachNavierStokes(
              dim = 2, thermo = gas, referencePressure = p0,
              transport = Oblique.NewtonianFluid(law = law, Pr = Pr),
              force = Oblique.Gravity([0.0, -gAcc]))
  space   = Oblique.PressureVelocityFV(
              convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
              scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
              velocityCorrection = Oblique.FaceReconstruction())
  scheme  = Oblique.PIMPLE(
              momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(nSweeps = 2),
                                                tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
              pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                         tol = 1e-10, norm = Oblique.ScaledMaxNorm()),
              timeDerivative = Oblique.BDF2(),
              outerCorrectors = 4, outerTolerance = 1e-8, correctors = 2)
  exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()
  integ = Oblique.init(Oblique.Problem(physics, space), scheme, g; exec = exec,
                       ws = Oblique.Workspace(400 * g.nCells),
                       control = Oblique.StepControl(cfl = 0.5, maxStep = tDiff / 40))
  L = Oblique.layout(physics)
  for c = 1 : g.nCells
    integ.U[c, 1]    = 0.0
    integ.U[c, 2]    = 0.0
    integ.U[c, L.iP] = 0.0
    integ.U[c, L.ih] = Oblique.enthalpy(gas; T = T0)
  end
  Oblique.sync!(integ)
  mass0 = sum(integ.V[c, L.irho] * Oblique.cellVolume(g, c)
              for c = 1 : g.nCells if Oblique.isOwned(g, c))

  tWall0 = time()
  Oblique.solve!(integ, tFactor * tDiff)
  wall = time() - tWall0

  mass1  = sum(integ.V[c, L.irho] * Oblique.cellVolume(g, c)
               for c = 1 : g.nCells if Oblique.isOwned(g, c))
  pRatio = Oblique.thermodynamicPressure(integ) / p0
  qLeft  = Oblique.surfaceLoads(integ, :left).heat
  qRight = Oblique.surfaceLoads(integ, :right).heat
  k0     = mu0 * gas.Cp / Pr
  NuH    = -qLeft / (k0 * (TH - TC))
  NuC    =  qRight / (k0 * (TH - TC))

  @printf("Ra = %.0e  %dx%d  p0/p0_0 = %.5f  NuH = %.3f  NuC = %.3f  dm/m0 = %.2e  wall = %.1f s\n",
          Ra, n, n, pRatio, NuH, NuC, abs(mass1 - mass0) / mass0, wall)
  return integ, g, L
end

integ, grid, L = runHeatedCavity(; Ra = 1.0e4, n = 32, tFactor = 1.5)
Oblique.outputVTK(grid, integ.t, "outHeatedCavityLowMach",
                  [(var = view(integ.V, :, L.iT),   name = "T"),
                   (var = view(integ.V, :, L.irho), name = "rho")],
                  [(var = view(integ.U, :, 1:2),    name = "u")])

if STUDIES
  runHeatedCavity(; Ra = 1.0e6, n = 64, tFactor = 0.15)
end
