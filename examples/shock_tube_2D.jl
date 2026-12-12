# A 2D shock tube on a 'CartesianGrid' with an oblique diaphragm.
#
# The 2D driver in its simplest form. A 2 x 1 m box, periodic in y, holds gas at
# 10 bar behind a diaphragm tilted across the box and gas at 1 bar ahead of it.
# The left end holds the driver state ('Inlet'), so the shock is fed rather
# than overtaken by a rarefaction, and the right end is a wall that reflects it.
# The run lasts one crossing of the box at the driver's sound speed.
#
# The scheme is first order ('EulerExplicit'), so the limiter is not used until
# a second-order scheme is chosen; the comments list the alternatives.
#
# The default run takes a few seconds.

using Oblique

function main()

  # --- The problem ---
  # 1D (cartesian) limiters:    Minmod, Superbee, MC, Osher, VanAlbada, VanLeer, Ospre, GenMinmod(theta), Unlimited
  # Multidimensional limiters:  BarthJespersen, Venkatakrishnan(K)
  reconstruction = Oblique.VanAlbada()

  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4))
  space   = Oblique.FiniteVolume(
      flux           = Oblique.RoeFlux()  ,   # LaxFlux RoeFlux AUSMFlux AUSMPlusFlux SLAU2Flux
      reconstruction = reconstruction        ,
      gradient       = Oblique.LeastSquares(Oblique.WideNeighbours()),
      )
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.EulerExplicit()          # EulerExplicit MUSCLHancock MUSCLMidpoint Richtmyer
  control = Oblique.StepControl(cfl = 0.24)
  L       = Oblique.layout(physics)
  gas     = physics.thermo

  # --- The grid ---
  lenx = 2.0    # m
  leny = 1.0    # m
  nx   = 100
  ny   = 20
  mid  = Int64(nx/2)
  grid = Oblique.CartesianGrid([nx, ny], [0.0, 0.0], [lenx, leny]; periodic = (false, true))   # y wraps
  nc   = grid.nCells

  # --- The two states ---
  rho_L = 1.225 *10.0/2.0        # kg/m^3
  P_L   = 100_000.0* 10.0        # Pa
  u_L   = [0.0, 0.0]             # m/s

  rho_R = 1.225 /2.0             # kg/m^3
  P_R   = 100_000.0* 1.0         # Pa
  u_R   = [0.0, 0.0]             # m/s

  T_L  = P_L/( (gas.R)* rho_L)
  T_R  = P_R/( (gas.R)* rho_R)
  Ht_L = gas.Cp*T_L + 0.5 * u_L' * u_L
  Ht_R = gas.Cp*T_R + 0.5 * u_R' * u_R
  Et_L = Ht_L - P_L/rho_L
  Et_R = Ht_R - P_R/rho_R

  # --- Boundary conditions: 'Outlet', 'Zerograd' and 'SlipWall' also serve ---
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure=P_L, density=rho_L, velocity=u_L))
  Oblique.setBC!(grid, :right, Oblique.SlipWall())

  # One crossing of the box at the driver's sound speed.
  charSoundSpeed = sqrt( gas.gamma * gas.R * T_L)
  finalTime      = lenx / charSoundSpeed

  # --- Output and diagnostics ---

  output = function(integ, n)
    nc = integ.grid.nCells
    outListScalar = [
      (var=view(integ.U, 1:nc, L.irho)   , name="Density[kg/m3]")
      (var=view(integ.V, 1:nc, L.iT)     , name="Temperature[K]")
      (var=view(integ.V, 1:nc, L.iP)     , name="Pressure[Pa]")
      (var=view(integ.V, 1:nc, L.iHt)    , name="TotalH[J/kg]")
    ]
    outListVector = [
      (var=view(integ.V, 1:nc, L.iu)    , name="Velocity[m/s]")
    ]

    Oblique.outputVTK(integ.grid, n, "outShockTube2D", outListScalar, outListVector)
  end

  diagnostics = function(integ, n)
    println(
      "Time=", integ.t,
      "  Step=", integ.step,
      "  max_U=", Oblique.reduceMax(grid, integ.V, L.iu),
      "  mass=", Oblique.reduceSum(grid, integ.U, L.irho),
      "  E=", Oblique.reduceSum(grid, integ.U, L.irhoEt)
    )
  end

  every = Oblique.EveryTime(finalTime / 50)
  integ = Oblique.init(problem, scheme, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces, grid.dim)),
                   control   = control,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # --- The initial condition, ghost cells included: the diaphragm tilted ---
  U = integ.U
  for j = 1 : grid.S_N[2]
    for i = 1 : grid.S_N[1]
      idx = Oblique.indexOfIJK(grid.S_N, [i,j])
      if i <= mid+j/2-ny/2
        U[idx , L.irho]   = rho_L
        U[idx , L.irhou]  = rho_L*u_L[:]
        U[idx , L.irhoEt] = rho_L*Et_L
      else
        U[idx , L.irho]   = rho_R
        U[idx , L.irhou]  = rho_R*u_R[:]
        U[idx , L.irhoEt] = rho_R*Et_R
      end
    end
  end

  # Primitive variables and ghost cells from U.
  Oblique.sync!(integ)

  time = Oblique.solve!(integ, finalTime)
  println("Final time reached: t=", time, " s.")

  return integ
end

##
@time integ = main();
