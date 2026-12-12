# The heat equation on a box: a Gaussian hot spot spreading.
#
# The first example for the 'Diffusion' physics, with an implicit scheme and
# the linear solvers. A hot spot of 100 K above a uniform 20 degC sits in a
# 1 x 0.6 m box insulated on all four sides ('Zerograd'), and the run lasts
# eight times its own diffusion time. No heat leaves the box, so the total
# heat must stay constant while the peak decays, which the diagnostics print
# as 'drift', with the linear solver's iterations where it has any.
#
# 'ImplicitEuler' steps at 20 times the Fourier limit; the comments below list
# the solvers that can take its place, and 'EulerExplicit' at a fraction of
# the limit runs it explicitly.
#
# The default run takes a few seconds.

using Oblique

function main()

  # --- Marching scheme ---
  # EulerExplicit : forward Euler, needs dt below the Fourier stability limit
  #                 (many small steps) -- Fo must be a fraction (<~0.5).
  # ImplicitEuler : backward Euler, unconditionally stable (few large steps),
  #                 solved once per step -- Fo is then just a Fourier-number
  #                 target and can be >> 1.
  #
  # --- Linear solver, for ImplicitEuler ---
  # How the system (I - dt*A)U_new = U_old is solved. All of them give the same
  # answer; they differ in cost, in how well they distribute, and in how exactly
  # they reproduce it.
  #
  #   DirectLU()     assemble the matrix, factorise it once, substitute every
  #                  step. The exact solve, and the fastest thing here on one
  #                  rank. Refuses to run decomposed: no rank holds the global
  #                  matrix, so it would silently solve its own block instead.
  #   BiCGStab(...)  matrix-free Krylov. Distributes. Its preconditioner is
  #                  itself a solver -- BlockLU() is the local block, i.e. the
  #                  DirectLU above applied per rank, and is the strongest of
  #                  them; Jacobi/GaussSeidel(nSweeps=n) are cheaper per
  #                  iteration.
  #   Jacobi(nSweeps=n), GaussSeidel(nSweeps=n, omega=w)
  #                  n sweeps, no convergence test. Jacobi is the only one that
  #                  is bit-identical however the domain is split, which makes
  #                  it slow but useful as a reference. omega > 1 is SOR.
  #   AggregationAMG(), GMRES(...), GCR(...)
  #                  the algebraic multigrid, as a preconditioner, and Krylov
  #                  methods for any operator.
  #
  # Try, for instance:
  #   linearSolver = Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-12)
  #   linearSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG())
  #   linearSolver = Oblique.GaussSeidel(nSweeps = 200, omega = 1.4)
  linearSolver = Oblique.DirectLU()
  scheme       = Oblique.ImplicitEuler(linearSolver)
  Fo           = scheme isa Oblique.ImplicitEuler ? 20.0 : 0.2

  # --- Diffusion model ---
  lambda = 60
  rhoCapacity = 6000
  diffusionModel = Oblique.ConstantDiffusion(lambda=lambda, rhoCapacity=rhoCapacity)
  alpha = Oblique.thermalDiffusivity(diffusionModel) # diffusivity [m^2/s]

  # --- The problem: the physics and its finite-volume discretisation ---
  problem = Oblique.Problem(Oblique.Diffusion(diffusionModel), Oblique.DiffusionFV())
  control = Oblique.StepControl(fo = Fo)   # every step whole: the last one may pass finalTime

  # --- Grid ---
  Lx, Ly = 1.0, 0.6
  nx, ny = 100, 60
  grid = Oblique.CartesianGrid([nx, ny], [0.0, 0.0], [Lx, Ly])
  nc   = grid.nCells

  # --- Boundary conditions: insulated (zero-gradient) on all four sides ---
  for side in (:left, :right, :bottom, :top)
    Oblique.setBC!(grid, side, Oblique.Zerograd())
  end

  # --- Run time ---
  # sigma^2/alpha is the time scale for the hot spot itself to diffuse away;
  # run for several multiples of it so the spreading/decay is clearly visible.
  sigma     = 0.05    # m, width of the hot spot
  finalTime = 8.0 * sigma^2 / alpha

  # --- Output and diagnostics ---
  output = function(integ, n)
    nc = integ.grid.nCells
    outListScalar = [
      (var=view(integ.U, 1:nc, 1), name="Temperature[degC]")
    ]
    outListVector = []

    Oblique.outputVTK(integ.grid, n, "outHeatGaussian2D", outListScalar, outListVector)
  end

  # The heat the run starts with, taken by the first diagnostic, which sees the
  # initial state.
  totalHeat0 = Ref(NaN)
  diagnostics = function(integ, n)
    U = integ.U
    totalHeat = Oblique.globalSum(grid, sum(U[c, 1] * Oblique.cellVolume(grid, c) for c in 1:grid.nCells if Oblique.isOwned(grid, c)))
    n == 0 && (totalHeat0[] = totalHeat)
    # An iterative solver reports what it cost. Worth printing rather than
    # inferring: the count grows with rank count under a block preconditioner,
    # and each iteration is two halo exchanges, so this is where an implicit
    # step's parallel behaviour becomes visible.
    iters = Oblique.solverIterations(integ)
    println(
      "t=",        round(integ.t, digits=4), " s",
      "  step=",   integ.step,
      "  max_T=",  round(Oblique.reduceMax(grid, U, 1), digits=3),
      "  min_T=",  round(Oblique.reduceMin(grid, U, 1), digits=3),
      "  total_heat=", round(totalHeat, digits=6),
      "  drift=",  round((totalHeat - totalHeat0[])/totalHeat0[], sigdigits=3),
      iters > 0 ? "  lin_iters=$iters" : "",
    )
  end

  every = Oblique.EveryTime(finalTime / 20)
  integ = Oblique.init(problem, scheme, grid;
                   ws        = Oblique.Workspace(20 * grid.nCells),
                   control   = control,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # --- Initial condition: small Gaussian hot spot on a uniform background ---
  T_background = 20.0    # deg C
  T_peak       = 120.0   # deg C
  x0, y0       = 0.5*Lx, 0.5*Ly

  centroids = Oblique.cellCentroids(grid)
  for c = 1 : nc
    r2 = (centroids[c,1] - x0)^2 + (centroids[c,2] - y0)^2
    integ.U[c,1] = T_background + (T_peak - T_background) * exp(-r2 / (2*sigma^2))
  end

  # --- Ghost cells from U ---
  Oblique.sync!(integ)

  time = Oblique.solve!(integ, finalTime)
  println("Final time reached: t = ", time, " s")

  return integ
end

##
@time integ = main();

##
using Plots

grid = integ.grid
T = reshape(integ.U[:,1], grid.S_N[1], grid.S_N[2])[2:end-1, 2:end-1]

heatmap(T', aspect_ratio=:equal, c=:thermal, title="Temperature [degC]", xlabel="i", ylabel="j")
