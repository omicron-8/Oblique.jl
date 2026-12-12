# A 1D shock tube: the Euler equations on a 'CartesianGrid', against the exact
# Riemann solution.
#
# The first example to read. It builds a problem (the physics and its
# finite-volume discretisation), a grid and its boundary conditions, a marching
# scheme, callbacks that print and write output, and runs it. A diaphragm at
# the middle of a 2 m tube parts gas at 10 bar from gas at 1 bar, both at rest,
# and both ends extrapolate ('Zerograd'). The comment beside each choice lists
# the alternatives: the fluxes, the 1D limiters and the marching schemes.
#
# The last cell plots the density against the exact solution of the Riemann
# problem ('test/unit/exactRiemann.jl'). The shock leaves through the right end
# at 1.3 ms, so at the final time, 1.7 ms, the rarefaction and the contact are
# still the exact problem's.
#
# The default run takes a few seconds.

using Oblique

function main()

  # --- The problem ---
  physics = Oblique.Euler(dim = 1, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4))
  space   = Oblique.FiniteVolume(
    flux           = Oblique.RoeFlux()  ,   # LaxFlux RoeFlux AUSMFlux AUSMPlusFlux SLAU2Flux
    reconstruction = Oblique.Ospre()    ,   # Minmod, Superbee, MC, Osher, VanAlbada, VanLeer, Ospre, GenMinmod(theta), Unlimited (the box and a duct only)
    gradient       = Oblique.LeastSquares(Oblique.FaceNeighbours()),
  )
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.MUSCLHancock()           # EulerExplicit MUSCLHancock MUSCLMidpoint Richtmyer
  control = Oblique.StepControl(cfl = 0.9)   # every step whole: the last one may pass finalTime
  L       = Oblique.layout(physics)          # the columns of U and V
  gas     = physics.thermo

  # --- The grid and its boundary conditions ---
  len  = 2.0    # m
  nx   = 200
  grid = Oblique.CartesianGrid([nx], [0.0], [len])
  nc   = grid.nCells
  mid  = Int64(nc/2)

  Oblique.setBC!(grid, :left,  Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())

  # --- The two states ---
  rho_L = 1.225 * 10.0/2.0       # kg/m^3
  P_L   = 100_000.0* 10.0        # Pa
  u_L   = 0.0                    # m/s

  rho_R = 1.225 / 2.0            # kg/m^3
  P_R   = 100_000.0* 1.0         # Pa
  u_R   = 0.                     # m/s

  finalTime = 0.0017             # s

  # --- Output and diagnostics ---

  # A callback's action is called with the run and 'n', the number of times it
  # has acted before, which numbers the output files.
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

    Oblique.outputVTK(integ.grid, n, "outShockTube1D", outListScalar, outListVector)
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

  # --- The run ---

  every = Oblique.EveryTime(finalTime / 50)
  integ = Oblique.init(problem, scheme, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control   = control,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # The initial condition in conserved variables, ghost cells included.
  T_L  = P_L/( gas.R* rho_L)
  T_R  = P_R/( gas.R* rho_R)
  Ht_L = gas.Cp*T_L + 0.5*u_L*u_L
  Ht_R = gas.Cp*T_R + 0.5*u_R*u_R
  Et_L = Ht_L - P_L/rho_L
  Et_R = Ht_R - P_R/rho_R
  U = integ.U
  U[    1:mid , L.irho  ] .= rho_L
  U[    1:mid , L.irhou ] .= rho_L*u_L
  U[    1:mid , L.irhoEt] .= rho_L*Et_L
  U[mid+1:end , L.irho  ] .= rho_R
  U[mid+1:end , L.irhou ] .= rho_R*u_R
  U[mid+1:end , L.irhoEt] .= rho_R*Et_R

  # Primitive variables and ghost cells from U.
  Oblique.sync!(integ)

  time = Oblique.solve!(integ, finalTime)
  println("Final time reached: t=", time, " s.")

  return integ
end

##
@time integ = main();

## The density beside the exact solution of the Riemann problem
using Plots
include(joinpath(@__DIR__, "..", "test", "unit", "exactRiemann.jl"))
L     = Oblique.layout(integ.physics)
cells = findall(Oblique.ownedFlags(integ.grid))
x     = [Oblique.cellCentroid(integ.grid, c)[1] for c in cells]
rhoExact, _ = exactRiemann((1.225 * 10.0/2.0, 0.0, 1.0e6), (1.225/2.0, 0.0, 1.0e5),
                           integ.physics.thermo.gamma, x, 1.0, integ.t)
plot(x, integ.U[cells, L.irho], label = "Oblique", xlabel = "x [m]", ylabel = "density [kg/m3]")
plot!(x, rhoExact, label = "exact")
