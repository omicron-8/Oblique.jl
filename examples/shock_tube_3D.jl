# A 3D shock tube, serially or under MPI.
#
# The example for a decomposed run on the box, and the 3D form of
# 'shock_tube_2D.jl': a 0.4 x 0.4 x 2 m tube, the driver state held at one end
# ('Inlet') and walls elsewhere, with a diaphragm tipped in x and y so the
# solution does not stay one-dimensional. The same file runs on one rank and on
# many. The grid always comes from a decomposition, and with one rank
# 'partitionedGrid' returns exactly the grid 'CartesianGrid(N, x0, x1)' would
# build, so the serial run is the one-rank case of the parallel one.
# To run in parallel, uncomment the two lines marked "<-- MPI" and launch with
#
#     mpiexec -n 4 julia --project=.. shock_tube_3D.jl
#
# - Ranks and threads compose: the threaded line with the two MPI lines,
#   'mpiexec -n 2 julia -t 3 ...', reproduces the serial run's max_U and end
#   time exactly. The energy moves in its last digits, the decomposition
#   reassociating a global sum; nothing threaded sums.
# - The initial condition is written against the cell centroid, not an index,
#   so every rank builds the same field, halo cells included.
# - The reductions are collectives, reached on every rank and printed on
#   rank 0. Every rank writes its own .vtr piece and rank 0 the .pvtr master,
#   the file to open.
#
# The default run takes about half a minute on one rank.

using Oblique

#using MPI                                                       # <-- MPI

function main(comm = Oblique.SerialComm())

  # --- The problem ---
  # 1D (cartesian) limiters:    Minmod, Superbee, MC, Osher, VanAlbada, VanLeer, Ospre, GenMinmod(theta), Unlimited
  # Multidimensional limiters:  BarthJespersen, Venkatakrishnan(K)
  reconstruction = Oblique.VanAlbada()

  physics = Oblique.Euler(dim = 3, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4))
  space   = Oblique.FiniteVolume(
      flux           = Oblique.RoeFlux()  ,   # LaxFlux RoeFlux AUSMFlux AUSMPlusFlux SLAU2Flux
      reconstruction = reconstruction        ,
      gradient       = Oblique.LeastSquares(Oblique.FaceNeighbours()),
      )
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.MUSCLHancock()         # EulerExplicit MUSCLHancock MUSCLMidpoint Richtmyer
  control = Oblique.StepControl(cfl = 0.64)
  exec    = Oblique.SerialExec()
  #exec   = Oblique.ThreadedExec()         # <-- threads, with julia -t N
  L       = Oblique.layout(physics)
  gas     = physics.thermo

  lenx = 0.4  # m
  leny = 0.4  # m
  lenz = 2.0  # m
  nx   = 20
  ny   = 20
  nz   = 50

  x0 = [0.0,  0.0,  0.0 ]
  x1 = [lenx, leny, lenz]

  # --- The grid, always through the decomposition ---
  #
  # The halo depth comes from the problem and the scheme: a second-order scheme
  # reads its neighbour's slope, so two layers. The rank grid is chosen to
  # minimise the halo's surface, so this box splits along z first;
  # 'procs = (1, 1, 4)' overrides it.
  rank = Oblique.myRank(comm)
  nR   = Oblique.nRanks(comm)

  dec  = Oblique.CartesianDecomposition([nx, ny, nz], x0, x1;
                                    nRanks    = nR,
                                    haloDepth = Oblique.haloDepth(problem, scheme))
  grid = Oblique.partitionedGrid(dec, rank; comm = comm)
  nc   = grid.nCells

  # --- The two states ---
  rho_L = 1.225 * 5.0            # kg/m^3
  P_L   = 1_000_000.0            # Pa
  u_L   = [0.0, 0.0, 0.0]        # m/s

  rho_R = 1.225 / 2.0            # kg/m^3
  P_R   = 100_000.0              # Pa
  u_R   = [0.0, 0.0, 0.0]        # m/s

  T_L  = P_L/( (gas.R)* rho_L)
  T_R  = P_R/( (gas.R)* rho_R)
  Ht_L = gas.Cp*T_L + 0.5 * u_L' * u_L
  Ht_R = gas.Cp*T_R + 0.5 * u_R' * u_R
  Et_L = Ht_L - P_L/rho_L
  Et_R = Ht_R - P_R/rho_R

  # On a rank whose side is a partition interface the named group is empty, so
  # the same lines serve every rank.
  Oblique.setBC!(grid, :front, Oblique.Inlet(pressure=P_L, density=rho_L, velocity=u_L))
  for side in (:back, :left, :right, :bottom, :top)
    Oblique.setBC!(grid, side, Oblique.SlipWall())
  end

  # One crossing of the tube at the driver's sound speed.
  charSoundSpeed = sqrt( gas.gamma * gas.R * T_L)
  finalTime      = lenz / charSoundSpeed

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
    Oblique.outputVTK(integ.grid, n, "outShockTube3D", outListScalar, outListVector)
  end

  diagnostics = function(integ, n)
    maxU = Oblique.reduceMax(grid, integ.V, L.iu)
    mass = Oblique.reduceSum(grid, integ.U, L.irho)
    E    = Oblique.reduceSum(grid, integ.U, L.irhoEt)
    rank == 0 && println(
      "Time=", integ.t,
      "  Step=", integ.step,
      "  max_U=", maxU,
      "  mass=", mass,
      "  E=", E
    )
  end

  every = Oblique.EveryTime(finalTime / 50)
  integ = Oblique.init(problem, scheme, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces, grid.dim)),
                   control   = control,
                   exec      = exec,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # --- The initial condition, from the centroid, ghost cells included ---
  U = integ.U
  for c = 1 : nc
    p = Oblique.cellCentroid(grid, c)
    zDiaphragm = 0.5*lenz + 0.15*(p[1] - 0.5*lenx) + 0.15*(p[2] - 0.5*leny)
    if p[3] <= zDiaphragm
      U[c, L.irho]   = rho_L
      U[c, L.irhou]  = rho_L*u_L[:]
      U[c, L.irhoEt] = rho_L*Et_L
    else
      U[c, L.irho]   = rho_R
      U[c, L.irhou]  = rho_R*u_R[:]
      U[c, L.irhoEt] = rho_R*Et_R
    end
  end

  # Primitive variables, the halo and the ghost cells from U: a collective.
  Oblique.sync!(integ)

  time = Oblique.solve!(integ, finalTime)
  rank == 0 && println("Final time reached: t=", time, " s.")

  return integ
end

##
comm = Oblique.SerialComm()
#comm = Oblique.MPIComm()                                        # <-- MPI

@time integ = main(comm);
