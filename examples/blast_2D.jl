# A circular blast wave: a disc at 10 bar released into air at 1 bar.
#
# The example for the multidimensional limiters, the only ones an unstructured
# grid or a refined octree can run: the 1D limiters want a left/right pair of
# neighbours along an axis, which those cells lack. The shock is circular, so
# at almost every cell the gradient points along no axis. A square box of
# 80 x 80 cells, walled all round, holds the blast for 0.4 ms: the shock meets
# the walls at about 0.23 ms, and its reflections meet near the corners by the
# end. MUSCL-Hancock, Roe's flux and Venkatakrishnan's limiter.
#
# - Mass and energy are conserved to round-off ('dMass', 'dEnergy').
# - The box, the mesh and the blast are symmetric under swapping x and y, so
#   the solution must be ('asym', the largest difference in density between a
#   cell and its mirror). An error in the gradient or in the limiter's
#   neighbour envelope breaks it long before the field looks wrong.
# - 'exec = Oblique.ThreadedExec()', with 'julia -t N', runs the same loops on N
#   threads and prints the same digits.
# - The three lines marked '# <-- device' run it through KernelAbstractions
#   (which must be installed): on its CPU backend as written, printing the
#   serial digits, or on a GPU with its vendor package, 'CUDABackend()' for
#   CUDA.jl, where a fused multiply-add moves the last digits. The arena is
#   then allocated through the backend, so the state lives on the device; the
#   initial condition is built on the host and copied once, and the
#   diagnostics and the output read host copies.
#
# The default run takes a few seconds.

using Oblique

#using KernelAbstractions                                        # <-- device
#const BACKEND = KernelAbstractions.CPU()                        # <-- device: or CUDABackend()

# The arena, where the run's loops are: on a device, allocated through its
# backend.
arena(n, exec::Union{Oblique.SerialExec, Oblique.ThreadedExec}) = Oblique.Workspace(n)
arena(n, exec) = Oblique.Workspace(fill!(KernelAbstractions.allocate(BACKEND, Float64, n), 0.0))

function main()

  # 1D (cartesian) limiters:    Minmod, Superbee, MC, Osher, VanAlbada, VanLeer, Ospre, GenMinmod(theta), Unlimited
  # Multidimensional limiters:  BarthJespersen, Venkatakrishnan(K)
  reconstruction = Oblique.Venkatakrishnan(0.3)

  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4))
  space   = Oblique.FiniteVolume(
      flux           = Oblique.RoeFlux()        ,
      reconstruction = reconstruction              ,
      gradient       = Oblique.LeastSquares(Oblique.WideNeighbours()),   # face + vertex neighbours, for the least-squares gradient
      )
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.MUSCLHancock()      # second order, so the reconstruction is used
  control = Oblique.StepControl(cfl = 0.5)
  exec    = Oblique.SerialExec()
  #exec   = Oblique.ThreadedExec()      # <-- threads: run with julia -t N
  #exec   = Oblique.GPUExec(BACKEND)    # <-- device
  L       = Oblique.layout(physics)

  # --- Grid ---
  # Square cells and a square domain, so the discrete problem carries the same
  # x <-> y symmetry the physical one does.
  len    = 1.0            # m
  n      = 80
  x0     = [0.0, 0.0]
  x1     = [len, len]
  grid   = Oblique.CartesianGrid([n, n], x0, x1)
  nc     = grid.nCells

  # Walls all round: mass and energy are then exactly conserved, which is what
  # the diagnostics below check.
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end

  # --- Output and diagnostics ---

  # Both read host copies of the state, 'Array(integ.U)', which on a device
  # copies it back and elsewhere copies it.
  output = function(integ, n)
    nc = integ.grid.nCells
    U, V = Array(integ.U), Array(integ.V)
    outListScalar = [
      (var=view(U, 1:nc, L.irho), name="Density[kg/m3]")
      (var=view(V, 1:nc, L.iP)  , name="Pressure[Pa]")
      (var=view(V, 1:nc, L.iT)  , name="Temperature[K]")
    ]
    outListVector = [
      (var=view(V, 1:nc, L.iu)  , name="Velocity[m/s]")
    ]
    Oblique.outputVTK(integ.grid, n, "outBlast2D", outListScalar, outListVector)
  end

  # The totals the run starts from, taken by the first diagnostic, which sees
  # the initial state.
  start = Ref((mass = NaN, energy = NaN))

  diagnostics = function(integ, n)
    U, V   = Array(integ.U), Array(integ.V)
    mass   = Oblique.reduceSum(grid, U, L.irho)
    energy = Oblique.reduceSum(grid, U, L.irhoEt)
    n == 0 && (start[] = (mass = mass, energy = energy))
    mass0, energy0 = start[]

    # The largest density difference between a cell and its mirror in x <-> y.
    asym = 0.0
    N    = Oblique.gridShape(grid)
    for j = 2:N[2]-1, i = 2:N[1]-1
      a = Oblique.indexOfIJK(N, [i, j])
      b = Oblique.indexOfIJK(N, [j, i])
      asym = max(asym, abs(U[a, L.irho] - U[b, L.irho]))
    end

    println(
      "t=", round(integ.t*1e3, digits=4), " ms",
      "  step=", integ.step,
      "  max_P=", round(Oblique.reduceMax(grid, V, L.iP), digits=1),
      "  max_U=", round(Oblique.reduceMax(grid, V, L.iu), digits=3),
      "  dMass=", round((mass-mass0)/mass0, sigdigits=3),
      "  dEnergy=", round((energy-energy0)/energy0, sigdigits=3),
      "  asym=", round(asym, sigdigits=3),
    )
  end

  finalTime = 4.0e-4    # s; the shock meets the walls at about 0.23 ms
  every     = Oblique.EveryTime(finalTime / 20)
  integ     = Oblique.init(problem, scheme, grid;
                       ws        = arena(65 * max(grid.nCells, grid.nFaces, grid.dim), exec),
                       control   = control,
                       exec      = exec,
                       callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # --- Initial condition: a high-pressure disc at the centre ---
  Cv, R = physics.thermo.Cv, physics.thermo.R

  rho_in,  P_in  = 1.0,   1.0e6      # Pa
  rho_out, P_out = 0.125, 1.0e5
  radius         = 0.15 * len
  centre         = [0.5*len, 0.5*len]

  # Built on the host and copied to the run's state once.
  U = zeros(size(integ.U))
  for c = 1:nc
    p  = Oblique.cellCentroid(grid, c)
    r  = sqrt((p[1]-centre[1])^2 + (p[2]-centre[2])^2)
    rho, P = r <= radius ? (rho_in, P_in) : (rho_out, P_out)

    U[c, L.irho]   = rho
    U[c, L.irhou] .= 0.0
    U[c, L.irhoEt] = rho * Cv * P/(rho*R)
  end
  copyto!(integ.U, U)
  Oblique.sync!(integ)

  # --- Run ---

  time = Oblique.solve!(integ, finalTime)
  println("Final time reached: t=", time, " s.")

  return integ
end

##

@time integ = main();

##

using Plots
grid = integ.grid
L    = Oblique.layout(integ.physics)
P    = reshape(Array(integ.V)[:, L.iP], Oblique.gridShape(grid)...)[2:end-1, 2:end-1]
heatmap(P', aspect_ratio=1, title="Pressure [Pa]")
