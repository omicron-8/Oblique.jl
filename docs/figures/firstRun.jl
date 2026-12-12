# The figure of 'getting-started/first-run.md': the shock tube's density at
# t = 1 ms beside the exact solution of the Riemann problem. Run from the
# repository's root, in an environment with Plots.jl:
#
#     julia docs/figures/firstRun.jl

using Oblique
include(joinpath(@__DIR__, "..", "..", "test", "unit", "exactRiemann.jl"))
using Plots

gas     = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
physics = Oblique.Euler(dim = 1, thermo = gas)
space   = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
grid = Oblique.CartesianGrid([200], [0.0], [2.0])
Oblique.setBC!(grid, :left,  Oblique.Zerograd())
Oblique.setBC!(grid, :right, Oblique.Zerograd())
L     = Oblique.layout(physics)
integ = Oblique.init(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid;
                 ws      = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                 control = Oblique.StepControl(cfl = 0.8, endPolicy = Oblique.LandOnEnd()))
for c = 1:grid.nCells
  x      = Oblique.cellCentroid(grid, c)[1]
  rho, P = x < 1.0 ? (6.125, 1.0e6) : (0.6125, 1.0e5)
  integ.U[c, L.irho]   = rho
  integ.U[c, L.irhou] .= 0.0
  integ.U[c, L.irhoEt] = P / (gas.gamma - 1)
end
Oblique.sync!(integ)
Oblique.solve!(integ, 1.0e-3)

cells = [c for c = 1:grid.nCells if Oblique.isOwned(grid, c)]
x     = [Oblique.cellCentroid(grid, c)[1] for c in cells]
xs    = range(0.0, 2.0; length = 2001)
rhoExact, _ = exactRiemann((6.125, 0.0, 1.0e6), (0.6125, 0.0, 1.0e5), gas.gamma, xs, 1.0, integ.t)
plot(xs, rhoExact; label = "exact", color = :black, linewidth = 1.5,
     xlabel = "x [m]", ylabel = "density [kg/m³]", size = (640, 360), legend = :topright,
     framestyle = :box, grid = false, dpi = 110)
scatter!(x, integ.U[cells, L.irho]; label = "200 cells", markersize = 2.5,
         markerstrokewidth = 0, color = :steelblue)
savefig(joinpath(@__DIR__, "..", "src", "assets", "first-run.png"))
