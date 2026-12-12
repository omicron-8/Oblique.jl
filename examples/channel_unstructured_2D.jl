# Supersonic channels on an 'UnstructGrid': the Euler equations on a mesh of
# quadrilaterals built from a structured vertex array.
#
# The example for the unstructured grid, which needs a multidimensional limiter
# (the 1D limiters want a left/right pair along an axis), and for AUSM's flux.
# Two channels, chosen by 'case':
#
#   :dumbbell   a Mach 5 stream through a channel with a constriction, tilted
#               by 1 degree; 'Inlet' upstream, 'Zerograd' downstream
#   :nozzle     gas at 20 bar at rest, driven into a channel that widens
#               downstream to 1 bar held by 'TotalPressure'
#
# The walls are 'SlipWall'. The scheme is first order ('EulerExplicit').
#
# The default run, the dumbbell, takes about twenty seconds.

using Oblique
using LinearAlgebra

# A Mach 5 stream at 1 bar and 300 K through a constriction at x = -0.8 m,
# tilted by 1 degree.
function dumbbell(gas, L)
  lenx      = 5.0 # m
  nx        = 200
  ny        = 50
  vertCoord = zeros(nx + 1, ny + 1, 2)
  xgrid = [(-lenx / 2 + i * lenx / nx) for i in 0:nx]
  yR    = [(-0.5 + j / ny) for j in 0:ny]
  for i in 1:nx+1
    x = xgrid[i]
    ax = abs(x + 0.8)
    scale =
      if ax > 1.5
        1.0
      elseif ax >= 0.5
        0.5 + 0.5 * (ax - 0.5)
      else
        0.5
      end
    for j in 1:ny+1
      vertCoord[i, j, 1] = x
      vertCoord[i, j, 2] = scale * yR[j]
    end
  end
  theta = 1 * pi/180.0
  for j=1 : ny+1
    for i=1 : nx+1
      x = cos(theta)*vertCoord[i, j, 1] - sin(theta)*vertCoord[i, j, 2]
      y = sin(theta)*vertCoord[i, j, 1] + cos(theta)*vertCoord[i, j, 2]
      vertCoord[i, j, 1:2] = [x, y]
    end
  end
  grid = Oblique.UnstructGrid(vertCoord)
  nc   = grid.nCells

  P_L   = 100_000.0        # Pa
  T_L   = 300.0            # K
  M     = 5.0              # Mach
  rho_L = P_L/(T_L*gas.R)  # kg/m^3
  u = [sqrt(gas.gamma*T_L*gas.R)*M*cos(theta),                 # m/s
       sqrt(gas.gamma*T_L*gas.R)*M*sin(theta)  ]
  Ht = gas.Cp*T_L + 0.5 * u' * u
  Et = Ht - P_L/rho_L

  initialise! = function(U)
    for j = 1 : nc
      U[j , L.irho]   = rho_L
      U[j , L.irhou]  = rho_L*u[:]
      U[j , L.irhoEt] = rho_L*Et
    end
  end

  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure=P_L, density=rho_L, velocity=u))
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  Oblique.setBC!(grid, :bottom, Oblique.SlipWall())
  Oblique.setBC!(grid, :top, Oblique.SlipWall())

  return grid, 55, initialise!, 0.005
end

# Gas at 20 bar at rest, driven by 'Inlet' into a channel whose half-height
# grows as 0.5 + 0.3 (x + 0.5)^2, out to 1 bar held by 'TotalPressure'.
function nozzle(gas, L)
  lenx      = 5.0 # m
  nx        = 200
  ny        = 50
  vertCoord = zeros(nx + 1, ny + 1, 2)
  xgrid = range(-lenx / 2, lenx / 2; length = nx + 1)
  yR    = range(-0.5, 0.5; length = ny + 1)
  for i in 1:nx+1
    x = xgrid[i]
    h = 0.5 + 0.3 * (x + 0.5)^2
    for j in 1:ny+1
      vertCoord[i, j, 1] = x
      vertCoord[i, j, 2] = h * yR[j]
    end
  end
  grid = Oblique.UnstructGrid(vertCoord)
  nc   = grid.nCells

  rho_L = 1.225 *10.0/2.0        # kg/m^3
  P_L   = 100_000.0* 20.0        # Pa
  u_L   = [0.0, 0.0]             # m/s
  P_R   = 100_000.0* 1.0         # Pa

  T_L  = P_L/( gas.R* rho_L)
  Ht_L = gas.Cp*T_L + 0.5 * dot(u_L,u_L)
  Et_L = Ht_L - P_L/rho_L

  initialise! = function(U)
    for j = 1 : nc
      U[j , L.irho]   = rho_L
      U[j , L.irhou]  = rho_L*u_L[:]
      U[j , L.irhoEt] = rho_L*Et_L
    end
  end

  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure=P_L, density=rho_L, velocity=u_L))
  Oblique.setBC!(grid, :right, Oblique.TotalPressure(totalPressure=P_R, totalTemperature=T_L, velocity=u_L))
  Oblique.setBC!(grid, :bottom, Oblique.SlipWall())
  Oblique.setBC!(grid, :top, Oblique.SlipWall())

  return grid, 50, initialise!, 0.02
end

function main(; case = :dumbbell)

  # --- The problem ---
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4))
  space   = Oblique.FiniteVolume(
    flux           = Oblique.AUSMFlux()       ,   # LaxFlux RoeFlux AUSMFlux AUSMPlusFlux SLAU2Flux
    reconstruction = Oblique.BarthJespersen() ,   # BarthJespersen, Venkatakrishnan(K): an unstructured grid needs a multidimensional limiter
    gradient       = Oblique.LeastSquares(Oblique.WideNeighbours()),
  )
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.EulerExplicit()          # EulerExplicit MUSCLHancock MUSCLMidpoint Richtmyer
  control = Oblique.StepControl(cfl = 0.12)
  L       = Oblique.layout(physics)
  gas     = physics.thermo

  # --- The channel: its grid and conditions, its initial condition, its run time ---
  grid, wsWidth, initialise!, finalTime =
    case === :dumbbell ? dumbbell(gas, L) :
    case === :nozzle   ? nozzle(gas, L)   :
    error("unknown case $case, expected :dumbbell or :nozzle")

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

    Oblique.outputVTK(integ.grid, n, "outChannelUnstructured2D", outListScalar, outListVector)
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
                   ws        = Oblique.Workspace(wsWidth * max(grid.nCells, grid.nFaces, grid.dim)),
                   control   = control,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  initialise!(integ.U)
  Oblique.sync!(integ)          # primitive variables and ghost cells from U

  time = Oblique.solve!(integ, finalTime)
  println("Final time reached: t=", time, " s.")

  return integ
end

##
@time integ = main(case = :dumbbell);
