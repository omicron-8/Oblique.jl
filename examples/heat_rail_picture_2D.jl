# Transient heat conduction in a rail's cross-section, read from a picture.
#
# The example for explicit diffusion and the thermal conditions. Each pixel of
# 'rail2.png' is a cell 0.88 mm wide: black is steel, and each other colour a
# boundary group, red and green a convective loss to air at -10 degC
# ('HeatTranCoef', h = 30 and 10 W/m^2/K) and blue a heat flux in ('FixedFlux',
# 6 kW/m^2). The rail starts at -10 degC. 'EulerExplicit' steps at 0.9 of the
# Fourier limit; it is the only example that marches diffusion explicitly.
#
# The default run simulates fifteen minutes, while the rail is far from steady,
# in about twenty seconds; an hour ('finalTime = 3600.0') takes about 140 s,
# and 'scheme = Oblique.ImplicitEuler(Oblique.DirectLU())' runs it in seconds.

using Oblique, PNGFiles

function main()

  # --- Material properties (structural steel) ---
  lambda   = 60.5    # W/m/K
  capacity = 434.0   # J/kg/K
  rho      = 7854.0  # kg/m^3

  diffusionModel = Oblique.ConstantDiffusion(lambda=lambda, rhoCapacity=rho*capacity)
  problem        = Oblique.Problem(Oblique.Diffusion(diffusionModel), Oblique.DiffusionFV())
  scheme         = Oblique.EulerExplicit()

  # --- Grid, read from the picture ---
  dx   = 0.15 / 170   # 150 mm / 170 pixels
  pic = Oblique.pictureToGrid(joinpath(@__DIR__, "rail2.png"))
  x0, x1 = [0.0, 0.0], dx*pic.N
  grid,mrkIntegers = Oblique.CartesianGridBlocked(pic.N, x0, x1, pic.markers2D)
  nc = grid.nCells
  if scheme isa Oblique.ExplicitMarchingScheme
    Fo = 0.9
  else
    Fo = 360.0
  end
  control = Oblique.StepControl(fo = Fo)

  println("grid: ", pic.N[1], "x", pic.N[2], " cells, dx=", dx, " m, ",
    count(Oblique.notGhostFlags(grid)), " active (interior)")

  # --- Boundary conditions ---
  if :red in pic.colors
    Oblique.setBC!(grid, :red, Oblique.HeatTranCoef(h=30.0, T_ambient=-10.0))
  end
  if :green in pic.colors
    Oblique.setBC!(grid, :green, Oblique.HeatTranCoef(h=10.0, T_ambient=-10.0))
  end
  if :blue in pic.colors
    Oblique.setBC!(grid, :blue, Oblique.FixedFlux(qdot=6000.0))
  end

  # --- Run time: fifteen minutes of conduction ---
  finalTime = 900.0   # seconds

  # --- Output and diagnostics ---
  output = function(integ, n)
    nc = integ.grid.nCells
    outListScalar = [
      (var=view(integ.U, 1:nc, 1), name="Temperature[degC]")
      (var=mrkIntegers,            name="markers",  plotinactive=true)
    ]

    Oblique.outputVTK(integ.grid, n, "outHeatRailPicture2D", outListScalar)
  end

  diagnostics = function(integ, n)
    println(
      "t=",     round(integ.t/60, digits=2), " min",
      "  step=", integ.step,
      "  min_T=", round(Oblique.reduceMin(grid, integ.U, 1), digits=3),
      "  max_T=", round(Oblique.reduceMax(grid, integ.U, 1), digits=3),
    )
  end

  every = Oblique.EveryTime(finalTime / 40)
  integ = Oblique.init(problem, scheme, grid;
                   ws        = Oblique.Workspace(20 * nc),
                   control   = control,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # --- Initial condition: uniform cold rail ---
  startTemp = -10.0   # degC
  fill!(integ.U, startTemp)
  Oblique.sync!(integ)

  time = Oblique.solve!(integ, finalTime)
  println("Final time reached: t = ", time/60, " min")

  return integ
end

##
@time integ = main();

##
using Plots

grid   = integ.grid
nx, ny = grid.S_N[1] - 2, grid.S_N[2] - 2
T = reshape(integ.U[:,1], grid.S_N[1], grid.S_N[2])[2:end-1, 2:end-1]
Tmasked = [Oblique.isNotGhost(grid, Oblique.indexOfIJK(grid.S_N, [i+1,j+1])) ? T[i,j] : NaN for i in 1:nx, j in 1:ny]

heatmap(Tmasked', aspect_ratio=:equal, c=:thermal, title="Rail temperature [degC]", xlabel="i", ylabel="j")
