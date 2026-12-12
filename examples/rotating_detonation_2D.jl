# A rotating detonation on a periodic strip: the reacting Euler equations in 2D.
#
# Domain: a straight rectangular channel, periodic in x (representing the
# azimuthal direction of an annular combustor unrolled onto a flat strip),
# with a supersonic inflow of fresh reactants through the bottom (y=0) and
# a zero-gradient outflow at the top (y=Ly).
#
# Progress variable convention (Y):
#   Y = 0  -->  unburnt (fresh reactants)
#   Y = 1  -->  fully burnt (products)
#
# Initial condition (matches the Matlab reference):
#   1. Fill the whole chamber with hot burnt products.
#   2. Carve out a fresh-reactant refill pocket ahead of the intended wave,
#      tapering in height as it extends downstream (in the periodic x
#      direction) from the inlet.
#   3. Place a single partially-reacted "hot front" at the upstream edge of
#      the refill pocket to seed one right-propagating detonation wave.
#
# Source term: same one-step Arrhenius kinetics as detonation_1D.jl,
#   omega = rho * A * exp(-Ta/T) * (1-Y).
#
# The flux is SLAU2. Measured over this run, at 200 x 50 and 400 x 100 cells:
#
#   flux    cells     peak T at the end   fronts at the end   burnt mass, scaled to 200 x 50
#   Roe     200x50    2185 K              none                2872, from a peak of 6913
#   AUSM+   200x50    2758 K              one, 50 bar         9989
#   AUSM+   400x100   2826 K              one, 58 bar         10048
#   SLAU2   200x50    2865 K              one, 35 bar         7064
#   SLAU2   400x100   2882 K              one, 42 bar         7351
#   HLLC    200x50    2244 K              none                1702
#   HLLC    400x100   2246 K              none                1372
#   HLLC-LM 200x50    2266 K              none                1713
#   HLLC-LM 400x100   2163 K              none                564
#   central-upwind, 200x50   1946 K       none                7601
#   Rusanov, 200x50          2046 K       none                7529
#
# A front is a run of columns whose largest pressure in the lower third of the
# channel exceeds 10 bar, and its pressure is that largest.
#
# Roe's flux lets the seeded wave die: its peak temperature falls below 2000 K
# a quarter of the way through and no front is left, though in the energy that
# counts the chemical part ('E + Q Y') it is the ideal gas's Roe flux to
# round-off. AUSM+ and SLAU2 sustain one rotating front at both resolutions,
# and the reacting gas's clamp moves nothing beyond round-off under either (it
# acts on 74% of Roe's steps). The two carry the same wave, 6 to 13 mm apart at
# the end, AUSM+ burning a third more of the channel; SLAU2 runs here because
# 'detonation_1D.jl''s hot driver fails AUSM+ at first order. HLLC and HLLC-LM,
# which carry the progress variable on the mass flux as SLAU2 does and leave the
# clamp idle, let the wave die as Roe's flux does; the central-upwind flux and
# Rusanov's, which diffuse a contact, keep no front either, the channel burning
# without one. So neither the composition's bounds nor the contact's
# resolution decides it, and only the AUSM fluxes sustain the wave.
#
# The default run writes 51 .vtr files to outRotatingDetonation2D/ and takes
# about half a minute.

using Oblique
using Printf


function main()

  # ---- Gas properties (single Cp/gamma for both unburnt and burnt gas) ----
  Cp    = 1000.0     # J/(kg·K)
  gamma = 1.4
  Q     = 1.4e6      # J/kg  - heat of reaction (positive: exothermic)

  thermo = Oblique.OneStepReacIdealGas(Cp_u=Cp, gamma_u=gamma, Q=Q)
  Cv = thermo.Cv_u   # = Cp/gamma, same for unburnt and burnt gas here
  R  = thermo.R_u    # = Cp - Cv

  # ---- Arrhenius kinetics ----
  # omega = rho * A * exp(-Ta / T) * (1 - Y),  A > 0
  Ta = 9_000.0       # K
  A  = 1.0e8         # 1/s

  source = Oblique.OneStepReaction(A=A, Ta=Ta)

  # ---- The problem: reacting Euler, one transported scalar ----
  physics = Oblique.Euler(dim = 2, nScalars = 1, thermo = thermo, source = source)
  space   = Oblique.FiniteVolume(
    flux           = Oblique.SLAU2Flux(),
    reconstruction = Oblique.Minmod(),   # unused with EulerExplicit (1st order), kept for consistency
    gradient       = Oblique.LeastSquares(Oblique.FaceNeighbours()),
  )
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.EulerExplicit()    # EulerExplicit MUSCLHancock MUSCLMidpoint
  control = Oblique.StepControl(cfl = 0.37)
  L       = Oblique.layout(physics)

  # ---- Grid ----
  Lx  = 0.15    # m   - periodic (azimuthal) direction
  Ly  = 0.075   # m   - wall-normal direction (inlet at y=0, outflow at y=Ly)
  nx  = 200
  ny  = 50
  grid = Oblique.CartesianGrid([nx, ny], [0.0, 0.0], [Lx, Ly]; periodic = (true, false))  # x wraps
  nc   = grid.nCells

  # ---- Background gas states ----

  # Fresh reactants supplied through the bottom inlet.
  P_fresh   = 1.0e5           # Pa
  rho_fresh = 1.1             # kg/m^3
  T_fresh   = P_fresh / (rho_fresh * R)   # ~ 318 K
  Y_fresh   = 0.0
  v_in      = 600.0           # m/s, inlet normal (y) velocity

  # Hot burnt products filling most of the chamber initially.
  P_burn   = 3.0 * P_fresh
  T_burn   = 1800.0
  Y_burn   = 1.0
  u_burn   = 0.0
  v_burn   = 300.0
  rho_burn = P_burn / (R * T_burn)

  # Partially-reacted hot front that seeds the detonation wave.
  P_front   = 12.0 * P_fresh
  T_front   = 2800.0
  Y_front   = 0.90
  u_front   = 1200.0
  v_front   = 200.0
  rho_front = P_front / (R * T_front)

  # Fresh refill pocket ahead of the front (same gas as the inlet, but
  # carrying some tangential/inlet-like velocity from the previous cycle).
  u_fresh = 0.0
  v_fresh = 0.3 * v_in

  # ---- Boundary conditions ----
  Oblique.setBC!(grid, :bottom, Oblique.Inlet(pressure=P_fresh, density=rho_fresh, velocity=[0.0, v_in], Y=[Y_fresh]))
  Oblique.setBC!(grid, :top, Oblique.Zerograd())

  # ---- Run time ----
  # Characteristic sound speed estimate (fresh vs. front gas)
  a_fresh = sqrt(gamma * R * T_fresh)
  a_front = sqrt(gamma * R * T_front)
  charSoundSpeed = 2.0 * max(a_fresh, a_front)
  finalTime = Lx / charSoundSpeed * 10.0

  # ---- Output and diagnostics ----
  output = function(integ, n)
    nc = integ.grid.nCells
    outListScalar = [
      (var=view(integ.U, 1:nc, L.irho)      , name="Density[kg/m3]")
      (var=view(integ.V, 1:nc, L.iT)        , name="Temperature[K]")
      (var=view(integ.V, 1:nc, L.iP)        , name="Pressure[Pa]")
      (var=view(integ.V, 1:nc, L.iHt)       , name="TotalEnthalpy[J/kg]")
      (var=view(integ.V, 1:nc, L.iY[1])     , name="Progress")
    ]
    outListVector = [
      (var=view(integ.V, 1:nc, L.iu)        , name="Velocity[m/s]")
    ]

    Oblique.outputVTK(integ.grid, n, "outRotatingDetonation2D", outListScalar, outListVector)
  end

  diagnostics = function(integ, n)
    println(
      "t=",      @sprintf("%.4f", integ.t * 1e3), " ms",
      "  step=", integ.step,
      "  max_T=", @sprintf("%.0f", Oblique.reduceMax(grid, integ.V, L.iT)), " K",
      "  max_Y=", @sprintf("%.4f", Oblique.reduceMax(grid, integ.V, L.iY[1])),
      "  total_burnt=", @sprintf("%.4f", Oblique.reduceSum(grid, integ.U, L.irhoY[1]))
    )
  end

  integ = Oblique.init(problem, scheme, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control   = control,
                   callbacks = (Oblique.Callback(Oblique.EveryTime(finalTime / 500), diagnostics),
                                Oblique.Callback(Oblique.EveryTime(finalTime / 50), output)))

  # ---- Initial condition geometry (periodic-x fraction xi, wall-normal fraction eta) ----
  x_front     = 0.22    # front location in periodic x-coordinate, fraction of Lx
  front_width = 0.022   # thickness of the initialized hot front, fraction of Lx
  front_tilt  = 0.01    # positive value makes an oblique/slanted front

  refill_length = 0.70  # fresh pocket length ahead of the front, fraction of Lx
  refill_height = 0.30  # fresh pocket height above the inlet, fraction of Ly
  refill_taper  = 0.45  # taper pocket height downstream; 0 = rectangular pocket

  centroids = Oblique.cellCentroids(grid)

  U = integ.U
  for c = 1 : nc
    xi  = mod(centroids[c,1] / Lx, 1.0)
    eta = centroids[c,2] / Ly

    # 1. Burnt products everywhere.
    P, rho, u, v, Y = P_burn, rho_burn, u_burn, v_burn, Y_burn

    # 2. Fresh refill pocket ahead of the wave.
    dx_ahead = mod(xi - x_front, 1.0)
    local_s      = clamp((dx_ahead - front_width) / refill_length, 0.0, 1.0)
    local_height = refill_height * (1 - refill_taper * local_s)
    if (dx_ahead > front_width) && (dx_ahead < front_width + refill_length) && (eta < local_height)
      P, rho, u, v, Y = P_fresh, rho_fresh, u_fresh, v_fresh, Y_fresh
    end

    # 3. Single hot front at the upstream edge of the refill pocket.
    x_front_eta = x_front + front_tilt * (eta - 0.5)
    dist_front  = mod(xi - x_front_eta + 0.5, 1.0) - 0.5
    if (abs(dist_front) < front_width) && (eta < refill_height)
      P, rho, u, v, Y = P_front, rho_front, u_front, v_front, Y_front
    end

    T  = P / (rho * R)
    e  = Cv * T - Q * Y
    Et = e + 0.5 * (u^2 + v^2)

    U[c, L.irho]     = rho
    U[c, L.irhou]   .= rho .* [u, v]
    U[c, L.irhoEt]   = rho * Et
    U[c, L.irhoY[1]] = rho * Y
  end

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

grid      = integ.grid
L         = Oblique.layout(integ.physics)
centroids = Oblique.cellCentroids(grid)
active    = Oblique.notGhostCells(grid)
x = [centroids[c,1] for c in active]
y = [centroids[c,2] for c in active]

p1 = scatter(x, y, marker_z=integ.V[active, L.iP] ./ 1e5,  markerstrokewidth=0, markersize=2, c=:turbo, title="Pressure [bar]",  aspect_ratio=:equal)
p2 = scatter(x, y, marker_z=integ.V[active, L.iT],         markerstrokewidth=0, markersize=2, c=:turbo, title="Temperature [K]", aspect_ratio=:equal)
p3 = scatter(x, y, marker_z=integ.V[active, L.iY[1]],      markerstrokewidth=0, markersize=2, c=:turbo, title="Progress Y",      aspect_ratio=:equal)

plot(p1, p2, p3, layout=(3,1), size=(800, 900))
