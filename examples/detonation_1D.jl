# 1D shock-triggered detonation using the reacting Euler equations.
#
# Setup:
#   Left quarter  -- high-pressure burnt gas (driver, Y=1)
#   Right 3/4     -- fresh explosive mixture at rest (Y=0)
#
# The pressure difference launches a strong shock into the unburnt gas.
# Arrhenius kinetics ignite the shock-compressed mixture and a
# Chapman-Jouguet detonation wave develops, propagating rightward.
#
# Progress variable convention (Y):
#   Y = 0  -->  unburnt (fresh gas)
#   Y = 1  -->  fully burnt (products)
#
# Thermodynamic model (OneStepReacIdealGas):
#   e(T, Y) = Cv(Y)*T - Q*Y
#   T(e, Y) = (e + Q*Y) / Cv(Y)
#   As Y increases 0->1, temperature rises by Q/Cv at constant e.  (Q > 0 exothermic)
#
# Source term:
#   omega = rho * A * exp(-Ta/T) * (1-Y)
#   Rate is maximum at Y=0 (fresh) and zero at Y=1 (fully burnt).
#   A > 0.
#
# The flux is SLAU2, which carries the progress variable with the mass flux
# from the upwind side, so at first order Y stays within [0, 1] and the
# reacting gas's clamp never acts. Measured over this run: under Roe's flux
# the detonation is the same, its front within seven cells of SLAU2's at every
# output and at x = 3.998 m at 2.5 ms under both, but Y leaves [0, 1] by up to
# 0.098 and the clamp, which does not conserve the burnt mass, acts on 1154 of
# the 2507 steps. AUSM+ fails on its first step at the hot driver: its interface
# sound speed is the cold side's while the hot side's split pushes its whole
# pressure through. HLLC and HLLC-LM run the detonation SLAU2 does, the front at
# x = 3.998 m at 2.5 ms; under HLLC-LM the clamp never acts, and under HLLC it
# trims Y by one ulp of round-off on 775 steps.

using Oblique
using LinearAlgebra, Printf

function main()

  # ---- Gas properties ----
  Cp    = 1000.0     # J/(kg·K) - same for unburnt and burnt gas
  gamma = 1.4
  Q     = 1.5e6      # J/kg     - heat of reaction (positive: exothermic)

  thermo = Oblique.OneStepReacIdealGas(Cp_u=Cp, gamma_u=gamma, Q=Q)
  # Derived: Cv = Cp/gamma = 714.3 J/(kg·K),  R = Cp - Cv = 285.7 J/(kg·K)

  # ---- Arrhenius kinetics ----
  # omega = rho * A * exp(-Ta / T) * (1 - Y),  A > 0
  Ta = 10_000.0      # K      - activation temperature
  A  =  1.5e6        # 1/s    - pre-exponential factor (positive: Y increases)

  source = Oblique.OneStepReaction(A=A, Ta=Ta)

  # ---- The problem: reacting Euler, one transported scalar ----
  physics = Oblique.Euler(dim = 1, nScalars = 1, thermo = thermo, source = source)
  space   = Oblique.FiniteVolume(
    flux           = Oblique.SLAU2Flux(),
    reconstruction = Oblique.Minmod(),
    gradient       = Oblique.LeastSquares(Oblique.FaceNeighbours()),
  )
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.EulerExplicit()
  control = Oblique.StepControl(cfl = 0.5)
  L       = Oblique.layout(physics)

  # ---- Grid ----
  len = 4.0    # m
  nx  = 1000   # cells; dx = 4 mm
  grid = Oblique.CartesianGrid([nx], [0.0], [len])
  nc   = grid.nCells   # includes 1 ghost cell at each end

  # ---- Boundary conditions ----
  Oblique.setBC!(grid, :left,  Oblique.SlipWall())       # reflecting wall on left
  Oblique.setBC!(grid, :right, Oblique.Zerograd())   # outflow / zero gradient on right

  # ---- Run time ----
  # Estimated CJ velocity: D_CJ ~ sqrt(2*(gamma^2-1)*Q) ≈ 1960 m/s.
  # Fresh gas spans x = 1..4 m (3 m). Transit time ≈ 3/1960 ≈ 1.5 ms.
  finalTime = 2.5e-3   # s

  # ---- Output and diagnostics ----
  gamma_out = zeros(nc)
  output = function(integ, n)
    nc = integ.grid.nCells
    outListScalar = [
      (var=view(integ.U, 1:nc, L.irho)      , name="Density[kg/m3]")
      (var=view(integ.V, 1:nc, L.iT)        , name="Temperature[K]")
      (var=view(integ.V, 1:nc, L.iP)        , name="Pressure[Pa]")
      (var=gamma_out                        , name="gamma")
      (var=view(integ.V, 1:nc, L.iHt)       , name="TotalEnthalpy[J/kg]")
      (var=view(integ.V, 1:nc, L.iY[1])     , name="Progress")
    ]
    outListVector = [
      (var=view(integ.V, 1:nc, L.iu)        , name="Velocity[m/s]")
    ]

    for c in 1:nc
      gamma_out[c] = Oblique.gammaEff(thermo; T=integ.V[c, L.iT], Y=view(integ.V, c, L.iY))
    end
    Oblique.outputVTK(integ.grid, n, "outDetonation1D", outListScalar, outListVector)
  end

  # The front: the furthest cell past half burnt.
  front(integ) = maximum((Oblique.cellCentroid(grid, c)[1] for c = 1:grid.nCells
                          if Oblique.isOwned(grid, c) && integ.V[c, L.iY[1]] > 0.5); init = 0.0)

  diagnostics = function(integ, n)
    println(
      "t=",      @sprintf("%.4f", integ.t * 1e3), " ms",
      "  step=", integ.step,
      "  max_T=", @sprintf("%.0f", Oblique.reduceMax(grid, integ.V, L.iT)), " K",
      "  max_Y=", @sprintf("%.4f", Oblique.reduceMax(grid, integ.V, L.iY[1])),
      "  total_burnt=", @sprintf("%.4f", Oblique.reduceSum(grid, integ.U, L.irhoY[1])),
      "  front=", @sprintf("%.3f", front(integ)), " m"
    )
  end

  every = Oblique.EveryTime(finalTime / 50)
  integ = Oblique.init(problem, scheme, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control   = control,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # ---- Initial conditions ----

  # Right side: fresh explosive at atmospheric conditions (Y=0, unburnt)
  P_R   = 100_000.0    # Pa
  rho_R = 1.0          # kg/m³
  T_R   = P_R / (rho_R * thermo.R_u)   # ≈ 350 K
  Y_R   = 0.0          # unburnt
  u_R   = 0.0
  # e = Cv(Y)*T - Q*Y;  for Y=0: e = Cv_u*T
  e_R   = thermo.Cv_u * T_R
  Et_R  = e_R + 0.5 * u_R^2

  # Left side: hot burnt gas at elevated pressure acting as driver (Y=1, burnt)
  # Must satisfy e_L = Cv_b*T_L - Q > 0, i.e., T_L > Q/Cv_b ≈ 2100 K.
  rho_L = 3.0          # kg/m³
  T_L   = 3500.0       # K    (well above Q/Cv ≈ 2100 K)
  P_L   = rho_L * thermo.R_b * T_L   # ≈ 3 MPa  (P_L/P_R ≈ 30)
  Y_L   = 1.0          # fully burnt
  u_L   = 0.0
  # e = Cv(Y)*T - Q*Y;  for Y=1: e = Cv_b*T - Q
  e_L   = thermo.Cv_b * T_L - Q
  Et_L  = e_L + 0.5 * u_L^2

  # Driver in the left quarter; fresh explosive in the right three quarters.
  mid = nc ÷ 4
  U   = integ.U
  U[    1:mid , L.irho      ] .= rho_L
  U[    1:mid , L.irhou     ] .= rho_L * u_L
  U[    1:mid , L.irhoEt    ] .= rho_L * Et_L
  U[    1:mid , L.irhoY[1]  ] .= rho_L * Y_L
  U[mid+1:end , L.irho      ] .= rho_R
  U[mid+1:end , L.irhou     ] .= rho_R * u_R
  U[mid+1:end , L.irhoEt    ] .= rho_R * Et_R
  U[mid+1:end , L.irhoY[1]  ] .= rho_R * Y_R

  # ---- Primitive variables and ghost cells from U ----
  Oblique.sync!(integ)

  time = Oblique.solve!(integ, finalTime)
  println("Final time reached: t = ", time, " s")

  return integ
end

##
@time integ = main();
1

##
using Plots

L     = Oblique.layout(integ.physics)
U, V  = integ.U, integ.V
nc    = integ.grid.nCells
dx    = 4.0 / 1000
x     = [(i - 1.5) * dx for i in 2:nc-1]   # interior cell centres
idx   = 2:nc-1

p1 = plot(x, V[idx, L.iP] ./ 1e5,  ylabel="Pressure [bar]",   legend=false)
p2 = plot(x, V[idx, L.iT],         ylabel="Temperature [K]",  legend=false)
p3 = plot(x, U[idx, L.irho],       ylabel="Density [kg/m³]",  legend=false)
p4 = plot(x, V[idx, L.iY[1]],      ylabel="Progress Y",       xlabel="x [m]", legend=false)

plot(p1, p2, p3, p4, layout=(4,1), size=(700, 900),
     title=["1D Detonation wave" "" "" ""])
