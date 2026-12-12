# Runs of a thermally perfect gas the exact solvers of 'exactRiemann.jl' and
# 'exactNozzle.jl' are measured against: a standing shock, shock tubes, a
# moving contact and a nozzle, each under the double flux or not.
#
# Included by common.jl.

const AIR9_PATH = joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "airNASA9.yaml")
const H2O2_MECH = joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "h2o2.yaml")

# A gas as the exact solvers take it: its gas constant, cp(T), h(T) and the
# breakpoints of its fits.
perfectGasOf(gas, Y) = (Yv = Oblique.SmallVec(Tuple(Y));
                        (R = Oblique.gasConstant(gas; Y = Yv), cp = T -> Oblique.cpEff(gas; T = T, Y = Yv),
                         h = T -> Oblique.enthalpy(gas; T = T, Y = Yv), kinks = collect(gas.table.breakpoints)))

# A Mach 4 normal shock standing in air at 1500 K and 1 bar, entering through an
# 'Inlet' and leaving through an 'Outlet' at the pressure behind it, the shock
# between two cells at the start; and the shock's place, by the mass the
# domain holds, in cells from where it started, after each of 'steps'.
function standingShock(gas, Y, flux, recon, scheme, steps; n = 64, vars = Oblique.ConservedVars(),
                       doubleFlux = Oblique.NoDoubleFlux())
  tp = perfectGasOf(gas, Y)
  physics = Oblique.Euler(dim = 1, thermo = gas)
  T1, p1 = 1500.0, 1.0e5
  rho1 = p1 / (tp.R * T1)
  W1 = (rho1, 4 * perfectSound(tp, T1), p1)
  W2 = perfectStandingShock(tp, W1)
  grid = Oblique.CartesianGrid([n], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = W1[3], density = W1[1], velocity = [W1[2]], Y = Y))
  Oblique.setBC!(grid, :right, Oblique.Outlet(pressure = W2[3]))
  space = Oblique.FiniteVolume(flux = flux, reconstruction = recon, gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                           reconstructVars = vars, doubleFlux = doubleFlux)
  integ = testRun(Oblique.Problem(physics, space), scheme, grid; cfl = 0.5)
  for c = 1:grid.nCells
    W = Oblique.cellCentroid(grid, c)[1] < 0.5 ? W1 : W2
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, W[1], [W[2]], W[3] / (W[1] * tp.R), Y)
  end
  Oblique.sync!(integ)
  cells = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  L = Oblique.layout(physics)
  place = Float64[]
  for s in steps
    while integ.step < s
      Oblique.step!(integ, Inf)
    end
    push!(place, (sum(integ.U[cells, 1]) / n - (W1[1] + W2[1]) / 2) / (W2[1] - W1[1]) * n)
  end
  Oblique.sync!(integ)
  x = [Oblique.cellCentroid(grid, c)[1] for c in cells]
  far = [i for i in eachindex(x) if abs(x[i] - 0.5) > 4 / n]
  states = maximum(max(abs(integ.U[cells[i], 1] / (x[i] < 0.5 ? W1 : W2)[1] - 1),
                       abs(integ.V[cells[i], L.iP] / (x[i] < 0.5 ? W1 : W2)[3] - 1)) for i in far)
  return states, place
end

# A shock tube of two gases at rest, each its own composition, under HLLC with
# van Leer's limiter on the primitive variables: the L1 errors of the density,
# velocity and pressure against the thermally perfect exact solution, each over
# its largest value.
function perfectTube(gas, YL, YR, WL, WR, n, tEnd; doubleFlux = Oblique.NoDoubleFlux())
  physics = Oblique.Euler(dim = 1, thermo = gas)
  grid = Oblique.CartesianGrid([n], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                           doubleFlux = doubleFlux)
  integ = testRun(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
  gL, gR = perfectGasOf(gas, YL), perfectGasOf(gas, YR)
  for c = 1:grid.nCells
    left = Oblique.cellCentroid(grid, c)[1] < 0.5
    W, Y, R = left ? (WL, YL, gL.R) : (WR, YR, gR.R)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, W[1], [W[2]], W[3] / (W[1] * R), Y)
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  cells = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  x = [Oblique.cellCentroid(grid, c)[1] for c in cells]
  L = Oblique.layout(physics)
  re, ue, pe = exactRiemannPerfect(WL, WR, gL, gR, x, 0.5, tEnd)
  l1(a, b) = sum(abs, a - b) / length(a) / maximum(abs, b)
  return l1(integ.U[cells, 1], re), l1(integ.V[cells, L.iu[1]], ue), l1(integ.V[cells, L.iP], pe), x, pe
end

# A contact moving at 100 m/s at one pressure across a periodic line, a slab
# from 0.25 to 0.5 against the rest, for the time it takes to cross the line:
# the largest pressure and velocity disturbance over the run, relative, and the
# total energy's change over the internal energy at the start. A slab given as a
# function of position gives the composition and temperature everywhere.
function movingContact(gas, slab, rest, flux, recon, vars, scheme; n = 100, doubleFlux = Oblique.NoDoubleFlux(),
                       exec = Oblique.SerialExec(), grid = Oblique.CartesianGrid([n], [0.0], [1.0]; periodic = (true,)),
                       nScalars = nothing)
  physics = Oblique.Euler(dim = 1, thermo = gas, nScalars = nScalars)
  space = Oblique.FiniteVolume(flux = flux, reconstruction = recon, gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                           reconstructVars = vars, doubleFlux = doubleFlux)
  integ = testRun(Oblique.Problem(physics, space), scheme, grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd(), exec = exec)
  L = Oblique.layout(physics)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    Y, T = slab isa Function ? slab(x) : 0.25 < x < 0.5 ? slab : rest
    rho = 1.0e5 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y))) * T)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [100.0], T, Y)
  end
  Oblique.sync!(integ)
  cells = Oblique.ownedCells(grid)
  internal(c) = integ.V[c, L.iP] / (Oblique.gammaEff(gas; T = integ.V[c, L.iT], Y = Oblique.SmallVec(Tuple(integ.V[c, L.iY]))) - 1)
  E0 = Oblique.reduceSum(grid, integ.U, L.irhoEt)
  e0 = Oblique.reduceSum(grid, reshape([Oblique.isOwned(grid, c) ? internal(c) : 0.0 for c = 1:grid.nCells], :, 1), 1)
  dp, du = 0.0, 0.0
  while integ.t < 0.01
    Oblique.step!(integ, 0.01)
    Oblique.sync!(integ)
    dp = max(dp, maximum(abs, integ.V[cells, L.iP] ./ 1.0e5 .- 1))
    du = max(du, maximum(abs, integ.V[cells, L.iu[1]] ./ 100.0 .- 1))
  end
  return dp, du, (Oblique.reduceSum(grid, integ.U, L.irhoEt) - E0) / e0, integ
end

# A nozzle of hot air from a reservoir at 10 bar and 3000 K through
# 'TotalPressure' to an 'Outlet' at 'pb', marched to rest: the pressure's L1
# error over the reservoir's against the exact flow along the isentrope, the
# exit's mass flow's against the exact, and the exit's pressure.
function hotNozzle(area, pb, n; exec = Oblique.SerialExec(), T = Float64, steps = typemax(Int),
                   doubleFlux = Oblique.NoDoubleFlux())
  mech = Oblique.readCantera(AIR9_PATH)
  gas  = Oblique.IdealGasMixture(mech)
  Y    = Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])
  tp   = perfectGasOf(gas, Y)
  P0, T0, LEN = 1.0e6, 3000.0, 3.0
  physics = Oblique.Euler(dim = 1, thermo = gas)
  grid = Oblique.UnstructGrid(range(0.0, LEN, length = n + 1); area = area)
  Oblique.setBC!(grid, :left, Oblique.TotalPressure(totalPressure = P0, totalTemperature = T0, velocity = [0.0], Y = Y))
  Oblique.setBC!(grid, :right, Oblique.Outlet(pressure = pb))
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                           doubleFlux = doubleFlux)
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid; exec = exec,
                   ws = Oblique.Workspace(400 * max(grid.nCells, grid.nFaces); T = T), control = Oblique.StepControl(cfl = 0.8))
  U0 = zeros(T, size(integ.U)...)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    p = P0 * (1 + (pb / P0 - 1) * x / LEN)
    Tc = isentropeTemperature(tp, P0, T0, p)
    Oblique.setConservedFromPrimitive!(physics, U0, c, p / (tp.R * Tc), [0.0], Tc, Y)
  end
  copyto!(integ.U, U0)
  Oblique.sync!(integ)
  change = Inf
  while change > 1e-11 && integ.step < steps
    Uold = copy(integ.U)
    Oblique.step!(integ, Inf)
    change = maximum(abs.(integ.U .- Uold)) / maximum(abs.(integ.U))
  end
  Oblique.sync!(integ)
  steps < typemax(Int) && return integ
  flow = perfectNozzleFlow(area, 1.5, LEN, P0, T0, pb, tp)
  own = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  x = [Oblique.cellCentroid(grid, c)[1] for c in own]
  L = Oblique.layout(physics)
  p = integ.V[own, L.iP]
  err = sum(abs(p[i] - perfectNozzleState(flow, x[i])[3]) for i in eachindex(own)) / (length(own) * P0)
  mdot = integ.U[own[end], L.irhou[1]] * area(x[end])
  return err, mdot / flow.mdot - 1, p[end], x[end], flow, tp
end
