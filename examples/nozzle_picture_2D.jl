# A nozzle and bodies in the flow, read from a picture: the Euler equations on
# a blocked 'CartesianGrid'.
#
# The example for building a grid from a PNG ('pictureToGrid', which needs
# PNGFiles.jl) and for 'TotalPressure'. Each pixel of 'nozzle_obstacles.png' is
# a cell: black is fluid, and every other colour a boundary group, here green
# for a reservoir at 10 bar, red for one at 1 bar and white for the walls.
# Between the reservoirs a curved wall and a straight one make a
# converging-diverging nozzle, with a channel above it and one below; an
# ellipse and two circles stand in the upper channel, a block in the nozzle,
# and a wedge and a star in the lower channel. The flow starts at the low
# reservoir's state, and the run lasts a third of a crossing of the picture at
# the high reservoir's sound speed.
#
# The scheme is MUSCL-Hancock with Minmod's limiter, reconstructing the
# primitive variables. The 'markers' array written with the output shows which
# group each blocked cell belongs to.
#
# The default run takes about a minute and a quarter on one thread.

using Oblique, PNGFiles

function main()

  # --- The problem ---
  # 1D (cartesian) limiters:    Minmod, Superbee, MC, Osher, VanAlbada, VanLeer, Ospre, GenMinmod(theta), Unlimited
  # Multidimensional limiters:  BarthJespersen, Venkatakrishnan(K)
  reconstruction = Oblique.Minmod()
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4))
  space   = Oblique.FiniteVolume(
      flux            = Oblique.RoeFlux()  ,   # LaxFlux RoeFlux AUSMFlux AUSMPlusFlux SLAU2Flux
      reconstruction  = reconstruction        ,
      reconstructVars = Oblique.PrimitiveVars(),  # ConservedVars, PrimitiveVars (primitive more stable)
      gradient        = Oblique.LeastSquares(Oblique.WideNeighbours()),
      )
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.MUSCLHancock()         # EulerExplicit MUSCLHancock MUSCLMidpoint Richtmyer
  control = Oblique.StepControl(cfl = 1.1)
  L       = Oblique.layout(physics)
  gas     = physics.thermo
  exec    = Oblique.SerialExec()
  #exec   = Oblique.ThreadedExec()         # <-- threads, with julia -t N

  # --- The grid, one cell a pixel of 1 mm ---
  dx   = 1.0e-3
  pic = Oblique.pictureToGrid(joinpath(@__DIR__, "nozzle_obstacles.png"))
  x0, x1 = [0.0, 0.0], dx*pic.N
  grid,mrkIntegers = Oblique.CartesianGridBlocked(pic.N, x0, x1, pic.markers2D)
  nc = grid.nCells

  # --- The two reservoirs ---
  rho_L = 1.225 *10.0/2.0        # kg/m^3
  P_L   = 100_000.0* 10.0        # Pa
  u_L   = [0.0, 0.0]             # m/s

  rho_R = 1.225 /2.0             # kg/m^3
  P_R   = 100_000.0* 1.0         # Pa
  u_R   = [0.0, 0.0]

  T_L  = P_L/( (gas.R)* rho_L)
  T_R  = P_R/( (gas.R)* rho_R)
  Ht_L = gas.Cp*T_L + 0.5 * u_L' * u_L
  Ht_R = gas.Cp*T_R + 0.5 * u_R' * u_R
  Et_L = Ht_L - P_L/rho_L
  Et_R = Ht_R - P_R/rho_R

  # One condition per colour of the picture. 'Inlet' and 'Outlet' also serve,
  # holding the velocity or the pressure instead of a reservoir.
  for c in pic.colors
    if c == :red
      Oblique.setBC!(grid, c, Oblique.TotalPressure(totalPressure=P_R, totalTemperature=T_R, velocity=u_R))
    elseif c == :green
      Oblique.setBC!(grid, c, Oblique.TotalPressure(totalPressure=P_L, totalTemperature=T_L, velocity=u_L))
    elseif c == :white
      Oblique.setBC!(grid, c, Oblique.SlipWall())
    else
      error("Color $c not specified")
    end
  end

  # A third of a crossing of the picture at the high reservoir's sound speed.
  charSoundSpeed = sqrt( gas.gamma * gas.R * T_L)
  charTime       = x1[1] / charSoundSpeed
  finalTime      = charTime / 3.0

  # --- Output and diagnostics ---

  output = function(integ, n)
    nc = integ.grid.nCells
    outListScalar = [
      (var=view(integ.U, 1:nc, L.irho)   , name="Density[kg/m3]")
      (var=view(integ.V, 1:nc, L.iT)     , name="Temperature[K]")
      (var=view(integ.V, 1:nc, L.iP)     , name="Pressure[Pa]")
      (var=view(integ.V, 1:nc, L.iHt)    , name="TotalH[J/kg]")
      (var=mrkIntegers                   , name="markers",  plotinactive=true)
    ]
    outListVector = [
      (var=view(integ.V, 1:nc, L.iu)    , name="Velocity[m/s]")
    ]

    Oblique.outputVTK(integ.grid, n, "outNozzlePicture2D", outListScalar, outListVector)
  end

  diagnostics = function(integ, n)
    println(
      "Time=", round(integ.t, digits=5),
      "  Step=", integ.step,
      "  max_U=", round(Oblique.reduceMax(grid, integ.V, L.iu), sigdigits=6),
      "  mass=", round(Oblique.reduceSum(grid, integ.U, L.irho), sigdigits=6),
      "  E=", round(Oblique.reduceSum(grid, integ.U, L.irhoEt), sigdigits=6)
    )
  end

  every = Oblique.EveryTime(finalTime / 150)
  integ = Oblique.init(problem, scheme, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces, grid.dim)),
                   control   = control,
                   exec      = exec,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # --- The initial condition, ghost cells included: the low reservoir's state ---
  U = integ.U
  U[: , L.irho]     .= rho_R
  U[: , L.irhou[1]] .= rho_R*u_R[1]
  U[: , L.irhou[2]] .= rho_R*u_R[2]
  U[: , L.irhoEt]   .= rho_R*Et_R

  # Primitive variables and ghost cells from U.
  Oblique.sync!(integ)

  time = Oblique.solve!(integ, finalTime)
  println("Final time reached: t=", time, " s.")

  return integ
end

##
@time integ = main();
