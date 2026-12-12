# The face fluxes built beside Roe's: the AUSM family's AUSM+ and SLAU2, HLLC
# and HLLC-LM, and the two written once for every physics, Rusanov's and the
# central-upwind flux, each held to the properties it is built to have, beside
# Liou & Steffen's AUSM and Roe, and to the exact solution of the Riemann
# problem ('exactRiemann.jl').
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# A gas with R = 1, so Toro's states (rho, u, p) are the tubes' in his units.
const TUBE_GAS = Oblique.IdealGas(Cp = 3.5, gamma = 1.4)

# One state of 'physics' and its primitives.
function fluxState(physics, rho, vel, T, Y; Z = zeros(0))
  U = zeros(1, Oblique.nVars(physics))
  Oblique.setConservedFromPrimitive!(physics, U, 1, rho, vel, T, Y; Z = Z)
  u = Oblique.loadState(U, 1, physics)
  return u, Oblique.primitives(physics, u)
end

# A normal shock standing at x = 0.5 between Rankine-Hugoniot states at upstream
# Mach number M1, marched at first order: the largest change of any conserved
# variable relative to its largest value. With 'tangential' the run is 2D,
# periodic across the stream, both states carrying that tangential velocity.
function standingShockDrift(flux, physics, M1; tangential = nothing, nSteps = 200)
  L  = Oblique.layout(physics)
  NY = Oblique.nComposition(physics)
  Y  = fill(0.7, NY)
  g  = Oblique.gammaEff(physics.thermo; T = 300.0, Y = SV{NY,Float64}(Tuple(Y)))
  R  = Oblique.gasConstant(physics.thermo; Y = SV{NY,Float64}(Tuple(Y)))
  rho1, T1 = 1.2, 300.0
  p1   = rho1 * R * T1
  u1   = M1 * sqrt(g * p1 / rho1)
  rho2 = rho1 * (g + 1) * M1^2 / ((g - 1) * M1^2 + 2)
  p2   = p1 * (1 + 2 * g / (g + 1) * (M1^2 - 1))
  u2   = u1 * rho1 / rho2

  grid = tangential === nothing ? Oblique.CartesianGrid([40], [0.0], [1.0]) :
         Oblique.CartesianGrid([40, 4], [0.0, 0.0], [1.0, 0.1]; periodic = (false, true))
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.Minmod(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  integ = testRun(Oblique.Problem(physics, space), Oblique.EulerExplicit(), grid; cfl = 0.5)
  for c = 1:grid.nCells
    up  = Oblique.cellCentroid(grid, c)[1] < 0.5
    un  = up ? u1 : u2
    vel = tangential === nothing ? [un] : [un, tangential]
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, up ? rho1 : rho2, vel,
                                   up ? T1 : p2 / (rho2 * R), Y; Z = fill(0.25, length(L.irhoZ)))
  end
  Oblique.sync!(integ)
  own = Oblique.ownedFlags(grid)
  U0  = integ.U[own, :]
  for _ = 1:nSteps; Oblique.step!(integ); end
  return maximum(maximum(abs, integ.U[own, k] - U0[:, k]) / maximum(abs, U0[:, k])
                 for k in axes(U0, 2))
end

# A shock tube on [0, 1], the states meeting at x = 0.5, run to 'tEnd' with
# primitive-variable reconstruction and a van Leer limiter: the L1 error of the
# density against the exact solution, and the range of two passive scalars that
# start as 1 left of x = 0.5 and of x = 0.3. With 'Q' the gas is the reacting
# one with the reaction off, burnt left of x = 0.5 and fresh right of it; with
# one gas it is an ideal gas in rho*(E + Q*Y), so the exact solution is the
# ideal gas's, and the range covers the burnt fraction too.
function tubeError(flux, scheme, WL, WR, tEnd, N; Q = nothing)
  physics = Q === nothing ? Oblique.Euler(dim = 1, thermo = TUBE_GAS, passiveScalars = 2) :
            Oblique.Euler(dim = 1, nScalars = 1, passiveScalars = 2,
                      thermo = Oblique.OneStepReacIdealGas(Cp_u = TUBE_GAS.Cp, gamma_u = TUBE_GAS.gamma,
                                                       Q = Q))
  L       = Oblique.layout(physics)
  grid    = Oblique.CartesianGrid([N], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                           reconstructVars = Oblique.PrimitiveVars())
  integ = testRun(Oblique.Problem(physics, space), scheme, grid; cfl = 0.5,
                  endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    W = x < 0.5 ? WL : WR
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, W[1], [W[2]], W[3] / (W[1] * TUBE_GAS.R),
                                   Q === nothing ? Float64[] : [x < 0.5 ? 1.0 : 0.0];
                                   Z = [x < 0.5 ? 1.0 : 0.0, x < 0.3 ? 1.0 : 0.0])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)

  cells  = findall(Oblique.ownedFlags(grid))
  rho, _ = exactRiemann(WL, WR, TUBE_GAS.gamma, [Oblique.cellCentroid(grid, c)[1] for c in cells],
                        0.5, tEnd)
  Z = integ.U[cells, L.irhoS] ./ integ.U[cells, L.irho]
  return (rho = sum(abs, integ.U[cells, L.irho] - rho) / N, zmin = minimum(Z), zmax = maximum(Z),
          rhomin = minimum(integ.U[cells, L.irho]))
end

# Two streams leaving x = 0.5 at k times the sound speed each way, as in Toro's
# 123 tube, to t = 0.1 on 200 cells: the smallest density and pressure. Past
# 5c, with gamma = 1.4, the exact solution holds a vacuum.
function partingStreams(flux, scheme, k)
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  L       = Oblique.layout(physics)
  grid    = Oblique.CartesianGrid([200], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                           reconstructVars = Oblique.PrimitiveVars())
  integ = testRun(Oblique.Problem(physics, space), scheme, grid; cfl = 0.5,
                  endPolicy = Oblique.LandOnEnd())
  c0 = sqrt(TUBE_GAS.gamma * 0.4)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [x < 0.5 ? -k * c0 : k * c0],
                                   0.4 / TUBE_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.1)
  own = Oblique.ownedFlags(grid)
  return minimum(integ.U[own, L.irho]), minimum(integ.V[own, L.iP])
end

# Gresho's vortex, an incompressible solution, in a unit box with slip walls at
# Mach number M: rho = 1, the peak speed 1 at r = 0.2, the background pressure
# 1/(gamma M^2). After MUSCL-Hancock to t = 0.05 on 32^2 cells, the largest
# departure of the pressure from the exact one, in units of rho u_max^2.
greshoSpeed(r) = r < 0.2 ? 5r : r < 0.4 ? 2 - 5r : 0.0
greshoPressure(r, p0) = r < 0.2 ? p0 + 12.5r^2 :
                        r < 0.4 ? p0 + 12.5r^2 + 4 - 20r + 4log(5r) : p0 - 2 + 4log(2)

function greshoPressureError(flux, M)
  physics = Oblique.Euler(dim = 2, thermo = TUBE_GAS)
  L       = Oblique.layout(physics)
  grid    = Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0])
  for k in keys(grid.boundaryGroup); Oblique.setBC!(grid, k, Oblique.SlipWall()); end
  space = Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                           reconstructVars = Oblique.PrimitiveVars())
  integ = testRun(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid; cfl = 0.5,
                  endPolicy = Oblique.LandOnEnd())
  p0 = 1 / (TUBE_GAS.gamma * M^2)
  r(c) = sqrt(sum(abs2, Oblique.cellCentroid(grid, c) .- 0.5))
  for c = 1:grid.nCells
    x, s = Oblique.cellCentroid(grid, c) .- 0.5, greshoSpeed(r(c))
    vel  = r(c) > 0 ? [-s * x[2] / r(c), s * x[1] / r(c)] : [0.0, 0.0]
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, vel,
                                   greshoPressure(r(c), p0) / TUBE_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.05)
  own = findall(Oblique.ownedFlags(grid))
  return maximum(abs(integ.V[c, L.iP] - greshoPressure(r(c), p0)) for c in own)
end

# Quirk's odd-even test on the box: a Mach 6 shock down a duct of nx x 20 cells,
# the gas ahead of it perturbed by +-1e-6 in density in alternate cells of the
# row above the centreline, at first order. The largest transverse velocity
# near the shock in the ten central rows at the end, over the post-shock speed.
function quirkTransverse(flux; nx = 400, ny = 20, h = 0.05)
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  L       = Oblique.layout(physics)
  grid    = Oblique.CartesianGrid([nx, ny], [0.0, 0.0], [nx * h, ny * h])
  g, p1   = TEST_GAS.gamma, 1.0e5
  c1      = sqrt(g * p1)
  rho2    = (g + 1) * 36 / ((g - 1) * 36 + 2)
  p2      = p1 * (2 * g * 36 - (g - 1)) / (g + 1)
  u2      = 6 * c1 * (1 - 1 / rho2)
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = p2, density = rho2, velocity = [u2, 0.0]))
  for s in (:right, :top, :bottom); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
  space = Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.Minmod(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  integ = testRun(Oblique.Problem(physics, space), Oblique.EulerExplicit(), grid; wsCells = 120,
                  cfl = 0.5, endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    i, j = floor(Int, x[1] / h), floor(Int, x[2] / h)
    bump = j == ny ÷ 2 ? (iseven(i) ? 1.0e-6 : -1.0e-6) : 0.0
    T    = (x[1] < 10h ? p2 / rho2 : p1 / (1 + bump)) / TEST_GAS.R
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, x[1] < 10h ? rho2 : 1 + bump,
                                   [x[1] < 10h ? u2 : 0.0, 0.0], T, Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, (0.75 * nx - 10) * h / (6 * c1))
  own    = findall(Oblique.ownedFlags(grid))
  xshock = maximum(Oblique.cellCentroid(grid, c)[1] for c in own if integ.V[c, L.iP] > (p1 + p2) / 2)
  near   = [c for c in own if abs(Oblique.cellCentroid(grid, c)[1] - xshock) < 10h &&
                              abs(Oblique.cellCentroid(grid, c)[2] - ny * h / 2) < 5h]
  return maximum(abs(integ.V[c, L.iu[2]]) for c in near) / u2
end

# ---------------------------------------------------------------------------
# AUSM+'s splits take the supersonic values at |M| = 1 and meet them there with
# their slope, where Liou & Steffen's pressure split is only continuous. Within
# |M| < 1 the two Mach-number splits sum to M and the two pressure splits to 1,
# which is what makes a contact moving at u give the face exactly u.
@asfunction @testset "AUSM+ splits" begin
  for T in (Float64, Float32)
    @test Oblique.ausmPlusSplitPlus(one(T))   == (one(T), one(T))
    @test Oblique.ausmPlusSplitMinus(one(T))  == (zero(T), zero(T))
    @test Oblique.ausmPlusSplitPlus(-one(T))  == (zero(T), zero(T))
    @test Oblique.ausmPlusSplitMinus(-one(T)) == (-one(T), one(T))

    for M0 in (-one(T), one(T)), split in (Oblique.ausmPlusSplitPlus, Oblique.ausmPlusSplitMinus),
        M in (prevfloat(M0), nextfloat(M0)), k in 1:2
      @test abs(split(M)[k] - split(M0)[k]) <= 4 * eps(T)
    end

    for M in range(-T(0.99), T(0.99); length = 199)
      Mp, Pp = Oblique.ausmPlusSplitPlus(M)
      Mm, Pm = Oblique.ausmPlusSplitMinus(M)
      @test abs(Mp + Mm - M) <= 4 * eps(T)
      @test abs(Pp + Pm - 1) <= 4 * eps(T)
    end
  end

  # One-sided slopes at |M| = 1 agree to O(h) for AUSM+; Liou & Steffen's pressure
  # split jumps from a slope of 1/2 to 0.
  h = 1.0e-5
  slopes(f, M0) = ((f(M0) - f(M0 - h)) / h, (f(M0 + h) - f(M0)) / h)
  for M0 in (-1.0, 1.0), split in (Oblique.ausmPlusSplitPlus, Oblique.ausmPlusSplitMinus), k in 1:2
    below, above = slopes(M -> split(M)[k], M0)
    @test abs(below - above) < 10 * h
  end
  below, above = slopes(M -> Oblique.ausmPlus(M, 1.0)[2], 1.0)
  @test abs(below - above) > 0.4

  # SLAU2's pressure splits are AUSM+'s at alpha = 0: they too sum to 1.
  for T in (Float64, Float32)
    @test Oblique.slauPressurePlus(one(T)) == one(T) && Oblique.slauPressureMinus(one(T)) == zero(T)
    @test Oblique.slauPressurePlus(-one(T)) == zero(T) && Oblique.slauPressureMinus(-one(T)) == one(T)
    for M in range(-T(0.99), T(0.99); length = 199)
      @test abs(Oblique.slauPressurePlus(M) + Oblique.slauPressureMinus(M) - 1) <= 4 * eps(T)
    end
  end
end

# ---------------------------------------------------------------------------
# The interface sound speed, c*^2 / max(c*, u into the face), with c* from a side's
# own sound speed, gamma and normal velocity. For a calorically perfect gas c* is
# Liou's, from the total enthalpy; a side flowing into the face supersonically
# lowers the speed and one flowing out of it does not. In burnt reacting gas below
# 1500 K the total enthalpy, which carries -Q Y, is not positive, and the speed is
# still finite and below the sound speed.
@asfunction @testset "AUSM+ interface sound speed" begin
  th, rho, T = TEST_GAS, 1.2, 300.0
  p  = Oblique.pressure(th; rho = rho, T = T)
  c  = sqrt(th.gamma * p / rho)
  g  = th.gamma
  for un in (0.0, 120.0, -120.0)
    cstar = sqrt(2 * (g - 1) / (g + 1) * (Oblique.enthalpy(th; T = T) + un^2 / 2))
    @test Oblique.ausmPlusSoundSpeed(th, rho, p, T, un, nothing) ≈ cstar rtol = 1.0e-14
  end
  fast  = 2 * c
  cstar = sqrt((2 * c^2 + (g - 1) * fast^2) / (g + 1))
  @test Oblique.ausmPlusSoundSpeed(th, rho, p, T, fast, nothing) ≈ cstar^2 / fast rtol = 1.0e-14
  @test Oblique.ausmPlusSoundSpeed(th, rho, p, T, -fast, nothing) ≈ cstar rtol = 1.0e-14

  burnt = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.5e6)
  Y = SV(1.0)
  for Tb in (1500.0, 1000.0, 300.0), un in (0.0, 300.0)
    pb = Oblique.pressure(burnt; rho = rho, T = Tb, Y = Y)
    un == 0 && @test Oblique.enthalpy(burnt; T = Tb, Y = Y) <= 0
    cb = Oblique.ausmPlusSoundSpeed(burnt, rho, pb, Tb, un, Y)
    @test isfinite(cb) && 0 < cb < Oblique.soundSpeed(burnt; rho = rho, p = pb, T = Tb, Y = Y)
  end
end

# ---------------------------------------------------------------------------
# A contact: the same pressure and normal velocity on both sides, and a jump in
# density, temperature, a passive scalar and, in 2D and 3D, the tangential
# velocity. At rest AUSM+ and SLAU2 move exactly no mass, scalar or energy where
# the two pressures are equal to the bit, here twice the density at half the
# temperature; SLAU2's mass flux holds the pressure difference itself, so where
# the pressures differ by round-off it moves that. Moving, the flux is the upwind
# side's physical flux, both sides' Mach numbers being taken on one sound speed.
# Liou & Steffen's AUSM, with a sound speed per side, is 17% to 30% off it.
@asfunction @testset "AUSM+ and SLAU2 contacts" begin
  for flux in (Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux()), D in (1, 2, 3), un in (0.0, 80.0, -80.0)
    physics = Oblique.Euler(dim = D, thermo = TEST_GAS, passiveScalars = 1)
    L = Oblique.layout(physics)
    vel(t) = D == 1 ? [un] : [un; fill(t, D - 1)]
    uL, vL = fluxState(physics, 1.2, vel(10.0), 300.0, Float64[]; Z = [0.2])
    uR, vR = fluxState(physics, 0.4, vel(35.0), 900.0, Float64[]; Z = [0.9])
    F = Oblique.numericalFlux(flux, physics, uL, vL, uR, vR, 0.0)
    if un == 0
      uL0, vL0 = fluxState(physics, 1.2, vel(0.0), 300.0, Float64[]; Z = [0.2])
      uR0, vR0 = fluxState(physics, 2.4, vel(0.0), 150.0, Float64[]; Z = [0.9])
      @test vL0[L.iP] === vR0[L.iP]
      F0 = Oblique.numericalFlux(flux, physics, uL0, vL0, uR0, vR0, 0.0)
      @test F0[L.irho] === 0.0
      @test F0[L.irhoEt] === 0.0
      @test F0[L.irhoZ[1]] === 0.0
      @test abs(F[L.irho]) <= abs(vR[L.iP] - vL[L.iP]) / 300
    else
      up    = un > 0 ? Oblique.physicalFlux(physics, uL, vL) : Oblique.physicalFlux(physics, uR, vR)
      scale = maximum(abs, Oblique.physicalFlux(physics, uL, vL).data)
      @test maximum(abs, (F - up).data) <= 1.0e-14 * scale
      Fa = Oblique.numericalFlux(Oblique.AUSMFlux(), physics, uL, vL, uR, vR, 0.0)
      @test maximum(abs, (Fa - up).data) > 0.1 * scale
    end
  end
end

# ---------------------------------------------------------------------------
# A normal shock standing between exact Rankine-Hugoniot states is a fixed point
# of AUSM+ at first order: the interface speed is the downstream velocity, so
# the downstream side's Mach number on it is 1 and the face carries the upstream
# flux. It holds for the frozen reacting gas, whose critical speed comes from its
# sound speed and not its total enthalpy, and with a tangential velocity, since
# the critical speed takes the normal velocity alone. Liou & Steffen's AUSM spreads
# the shock over cells. HLLC holds it too (measured 0.0 in every case): the Roe
# average returns the shock's speed, zero, as Einfeldt's left signal speed, so
# the face takes the upstream flux.
@asfunction @testset "AUSM+ and HLLC hold a standing shock" begin
  reacting = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Cp_b = 1100.0,
                                     gamma_b = 1.3, Q = 1.5e6)
  for M1 in (1.5, 3.0, 8.0), flux in (Oblique.AUSMPlusFlux(), Oblique.HLLCFlux())
    @test standingShockDrift(flux, Oblique.Euler(dim = 1, thermo = TEST_GAS, passiveScalars = 1),
                             M1) <= 1.0e-14
    @test standingShockDrift(flux, Oblique.Euler(dim = 1, thermo = reacting, nScalars = 1), M1) <= 1.0e-14
    @test standingShockDrift(flux, Oblique.Euler(dim = 2, thermo = TEST_GAS), M1;
                             tangential = 120.0) <= 1.0e-14
  end
  @test standingShockDrift(Oblique.AUSMFlux(), Oblique.Euler(dim = 1, thermo = TEST_GAS,
                                                     passiveScalars = 1), 3.0) > 0.01

  # Roe's flux holds it too, in the reacting gas once its entropy wave carries the
  # gas's -Q Y. At Mach 8 its discrete profile is unstable: round-off grows to
  # 3e-4 in 800 steps on the ideal gas.
  for M1 in (1.5, 3.0)
    @test standingShockDrift(Oblique.RoeFlux(),
                             Oblique.Euler(dim = 1, thermo = TEST_GAS, passiveScalars = 1), M1) <= 1.0e-14
    @test standingShockDrift(Oblique.RoeFlux(),
                             Oblique.Euler(dim = 1, thermo = reacting, nScalars = 1), M1) <= 1.0e-14
  end
end

# ---------------------------------------------------------------------------
# Sod's tube and Toro's 123 (two rarefactions leaving a near vacuum), at three
# resolutions, first order and MUSCL-Hancock: the density error of AUSM+ and of
# SLAU2 falls with each refinement, and at the finest lies within a fifth of Liou
# & Steffen's and, on Sod's tube, of Roe's. Roe, a linearised solver, does not run
# the 123 tube. At first order every AUSM flux keeps the passive scalars within
# [0, 1] to round-off, since each carries a scalar with the mass flux from the
# upwind side.
@asfunction @testset "AUSM+ and SLAU2 shock tubes against the exact solution" begin
  tubes = (("Sod", (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2, (1.45, 1.6)),
           ("Toro's 123", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15, (1.35, 1.6)))
  for (name, WL, WR, tEnd, rates) in tubes,
      (order, scheme) in enumerate((Oblique.EulerExplicit(), Oblique.MUSCLHancock())),
      flux in (Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux())
    @testset "$name, order $order, $(nameof(typeof(flux)))" begin
      runs = [tubeError(flux, scheme, WL, WR, tEnd, N) for N in (100, 200, 400)]
      e = [r.rho for r in runs]
      @test e[1] / e[2] > rates[order] && e[2] / e[3] > rates[order]
      ausm = tubeError(Oblique.AUSMFlux(), scheme, WL, WR, tEnd, 400)
      @test e[3] < 1.2 * ausm.rho
      name == "Sod" && @test e[3] < 1.2 * tubeError(Oblique.RoeFlux(), scheme, WL, WR, tEnd, 400).rho
      if order == 1
        for r in (runs..., ausm)
          @test r.zmin >= -eps() && r.zmax <= 1 + 2 * eps()
        end
      end
    end
  end

  # So the reacting gas's clamp on the burnt fraction never acts, under HLLC too,
  # whose star states carry each scalar as the mass: with the reaction off,
  # burnt gas driving fresh gas runs as at Q = 0, the flow being an ideal gas's
  # in rho*(E + Q*Y). Roe's acoustic waves carry the averaged fraction, which takes
  # the burnt cell above Y = 1, and the clamp then moves its energy. The bound is
  # round-off: at Q = 10 the offset Q Y is four times the internal energy.
  for scheme in (Oblique.EulerExplicit(), Oblique.MUSCLHancock()),
      flux in (Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.HLLCFlux())
    a = frozenSod(flux, scheme, 0.0, 1.0, 0.0)
    b = frozenSod(flux, scheme, 10.0, 1.0, 0.0)
    for k = 1:3
      @test maximum(abs, a[k] - b[k]) <= 1.0e-11 * maximum(abs, a[k])
    end
  end
end

# ---------------------------------------------------------------------------
# The face loop allocates nothing per face with AUSM+, SLAU2, HLLC, HLLC-LM,
# Rusanov's or the central-upwind flux, as with the other fluxes, and each flux
# keeps the state's float type.
@asfunction @testset "The new fluxes allocate nothing and keep the float type" begin
  for flux in (Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.HLLCFlux(), Oblique.HLLCLMFlux(),
               Oblique.RusanovFlux(), Oblique.CentralUpwindFlux(), Oblique.KEEPFlux(), Oblique.RanochaFlux())
    grid = Oblique.CartesianGrid([40, 20], [0.0, 0.0], [2.0, 1.0])
    problem = eulerProblem(2; flux = flux)
    physics, exec = problem.physics, Oblique.SerialExec()
    nc, nf, nv = grid.nCells, grid.nFaces, Oblique.nVars(physics)
    U = zeros(nc, nv)
    for c = 1:nc
      x = Oblique.cellCentroid(grid, c)
      Oblique.setConservedFromPrimitive!(physics, U, c, 1.2 + 0.1 * x[1], [30.0, -20.0 * x[2]],
                                     300.0, Float64[])
    end
    U_fL, U_fR, F_f = zeros(nf, nv), zeros(nf, nv), zeros(nf, nv)
    Oblique.reconstruct1st!(U_fL, U_fR, grid, U, physics, exec)
    # Each boundary group's condition is reached by one dynamic dispatch (see
    # euler.jl); the face loop itself allocates nothing.
    @test allocOf(() -> Oblique.faceFlux!(F_f, grid, U_fL, U_fR, 0.0, problem, 1.0e-6, exec)) <=
          128 * length(grid.boundaryGroup)

    for T in (Float64, Float32)
      phys = Oblique.withFloatType(T, Oblique.Euler(dim = 3, thermo = TEST_GAS, passiveScalars = 1))
      Us = zeros(T, 2, Oblique.nVars(phys))
      Oblique.setConservedFromPrimitive!(phys, Us, 1, T(1.2), T[80, 10, -5], T(300), T[]; Z = T[0.2])
      Oblique.setConservedFromPrimitive!(phys, Us, 2, T(0.9), T[60, 15, 0], T(350), T[]; Z = T[0.7])
      uL, uR = Oblique.loadState(Us, 1, phys), Oblique.loadState(Us, 2, phys)
      vL, vR = Oblique.primitives(phys, uL), Oblique.primitives(phys, uR)
      F = Oblique.numericalFlux(flux, phys, uL, vL, uR, vR, zero(T))
      @test eltype(F.data) == T
      @test allocOf(() -> Oblique.numericalFlux(flux, phys, uL, vL, uR, vR, zero(T))) == 0
    end
  end
end

# ---------------------------------------------------------------------------
# At low Mach number an upwind flux's dissipation of the order of the sound speed
# puts a pressure error of order M p0 into a flow whose own pressure varies by
# order M^2 p0 (Guillard & Viozat). SLAU2's pressure flux dissipates on the flow
# speed and its mass flux couples to the pressure, so on Gresho's vortex its
# error, in units of rho u^2, barely moves from Mach 0.03 to 0.01, where Roe's
# grows 2.6 times and AUSM+'s 2.8.
@asfunction @testset "SLAU2 at low Mach number" begin
  slau = [greshoPressureError(Oblique.SLAU2Flux(), M) for M in (0.03, 0.01)]
  roe  = [greshoPressureError(Oblique.RoeFlux(), M) for M in (0.03, 0.01)]
  @test slau[2] / slau[1] < 1.5
  @test slau[2] < 0.1
  @test roe[2] / roe[1] > 2
end

# ---------------------------------------------------------------------------
# Quirk's odd-even decoupling: Roe's flux, whose mass flux carries a pressure
# difference at a strong shock, turns a 1e-6 perturbation into a transverse
# velocity of a third of the post-shock speed before the shock is a duct's
# length on. AUSM and AUSM+ keep it at the perturbation's order. SLAU2's mode
# grows, three to four times each tenth of the run, and on a duct four times as
# long saturates at 0.05 with the front one cell out of line. HLLC, exact at a
# contact and a shear wave as Roe's flux is, decouples as Roe's does (0.13);
# HLLC-LM, which removes the outer waves' dissipation on the slow faces along
# the shock, cures it but for a slow mode (2.7e-4, and 8e-3 on a duct twice as
# long); Rusanov's and the central-upwind flux, which resolve no contact, keep
# it at round-off.
@asfunction @testset "Quirk's odd-even test" begin
  @test quirkTransverse(Oblique.RoeFlux()) > 0.1         # the test can see a decoupling
  @test quirkTransverse(Oblique.AUSMFlux()) < 1.0e-6
  @test quirkTransverse(Oblique.AUSMPlusFlux()) < 1.0e-6
  @test quirkTransverse(Oblique.SLAU2Flux()) < 1.0e-5
  @test quirkTransverse(Oblique.HLLCFlux()) > 0.05
  @test quirkTransverse(Oblique.HLLCLMFlux()) < 1.0e-3
  @test quirkTransverse(Oblique.RusanovFlux()) < 1.0e-9
  @test quirkTransverse(Oblique.CentralUpwindFlux()) < 1.0e-9
end

# ---------------------------------------------------------------------------
# HLLC. Batten et al.'s contact speed is written about the mean normal
# velocity, so where the two sides' normal velocities and pressures are equal to
# the bit it is that velocity, and each star state is its side's state: a
# contact, with a shear wave and a jump in every scalar, gives the upwind side's
# physical flux exactly, moving or at rest, where no mass, energy or scalar
# moves. It holds in the reacting gas, whose star energy takes the side's E,
# the chemical offset included. Where the pressures differ in the last bits, the
# mass flux at rest carries that difference and a moving contact's flux is the
# upwind side's to round-off. A uniform state gives its own flux bit for bit.
@asfunction @testset "HLLC is exact at a contact" begin
  reacting = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.5e6)
  for thermo in (TEST_GAS, reacting), D in (1, 2, 3), un in (0.0, 80.0, -80.0)
    NY = thermo === reacting ? 1 : 0
    physics = Oblique.Euler(dim = D, thermo = thermo, nScalars = NY, passiveScalars = 1)
    L = Oblique.layout(physics)
    vel(t) = D == 1 ? [un] : [un; fill(t, D - 1)]
    uL, vL = fluxState(physics, 1.2, vel(10.0), 300.0, fill(0.2, NY); Z = [0.2])
    uR, vR = fluxState(physics, 2.4, vel(35.0), 150.0, fill(0.7, NY); Z = [0.9])
    @test vL[L.iP] === vR[L.iP]
    F  = Oblique.numericalFlux(Oblique.HLLCFlux(), physics, uL, vL, uR, vR, 0.0)
    up = un >= 0 ? Oblique.physicalFlux(physics, uL, vL) : Oblique.physicalFlux(physics, uR, vR)
    @test F == up
    un == 0 && @test F[L.irho] === 0.0 && F[L.irhoEt] === 0.0 && F[L.irhoS[end]] === 0.0
    @test Oblique.numericalFlux(Oblique.HLLCFlux(), physics, uR, vR, uR, vR, 0.0) ==
          Oblique.physicalFlux(physics, uR, vR)

    uR, vR = fluxState(physics, 0.4, vel(35.0), 900.0, fill(0.7, NY); Z = [0.9])
    F  = Oblique.numericalFlux(Oblique.HLLCFlux(), physics, uL, vL, uR, vR, 0.0)
    up = un >= 0 ? Oblique.physicalFlux(physics, uL, vL) : Oblique.physicalFlux(physics, uR, vR)
    if un == 0
      @test abs(F[L.irho]) <= abs(vR[L.iP] - vL[L.iP]) / 300
    else
      @test maximum(abs, (F - up).data) <= 1.0e-14 * maximum(abs, up.data)
    end
  end
end

# ---------------------------------------------------------------------------
# HLLC on Sod's tube, Toro's 123 and his tests 3 and 4 (pressure ratios of 1e5
# and 1e4 from rest), and the detonation's hot driver (a temperature ratio of
# 10, burnt gas driving fresh gas in the reacting gas with the reaction off), at
# three resolutions and both orders: the density error falls with each
# refinement, at the finest lies within a quarter of SLAU2's, the most accurate
# of the fluxes on these tubes, and on Sod's within a fifth of Roe's. Roe's
# flux fails the 123 tube and AUSM+ fails tests 3 and 4. At first order every
# scalar stays within [0, 1] to round-off, the burnt fraction included, since a
# star state carries each scalar as it carries the mass.
@asfunction @testset "HLLC shock tubes against the exact solution" begin
  tubes = (("Sod", (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2, nothing),
           ("Toro's 123", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15, nothing),
           ("Toro's 3", (1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 0.012, nothing),
           ("Toro's 4", (1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 0.035, nothing),
           ("the hot driver", (3.0, 0.0, 30.0), (1.0, 0.0, 1.0), 0.1, 15.0))
  for (name, WL, WR, tEnd, Q) in tubes,
      (order, scheme) in enumerate((Oblique.EulerExplicit(), Oblique.MUSCLHancock()))
    @testset "$name, order $order" begin
      runs = [tubeError(Oblique.HLLCFlux(), scheme, WL, WR, tEnd, N; Q = Q) for N in (100, 200, 400)]
      e = [r.rho for r in runs]
      rate = order == 1 ? 1.25 : 1.55
      @test e[1] / e[2] > rate && e[2] / e[3] > rate
      @test e[3] < 1.25 * tubeError(Oblique.SLAU2Flux(), scheme, WL, WR, tEnd, 400; Q = Q).rho
      name == "Sod" && @test e[3] < 1.2 * tubeError(Oblique.RoeFlux(), scheme, WL, WR, tEnd, 400).rho
      if order == 1
        for r in runs
          @test r.zmin >= -eps() && r.zmax <= 1 + 4 * eps()
        end
      end
    end
  end
end

# ---------------------------------------------------------------------------
# Two streams parting at up to eight times the sound speed, past the 5c where
# the exact solution opens a vacuum: HLLC keeps the density and the pressure
# positive at both orders (measured 1.1e-3 and 1.4e-3 at 8c, first order),
# Einfeldt's speeds bounding the rarefactions, where Roe's flux fails at 2c.
@asfunction @testset "HLLC keeps the density positive" begin
  for scheme in (Oblique.EulerExplicit(), Oblique.MUSCLHancock()), k in (2, 4, 6, 8)
    rho, p = partingStreams(Oblique.HLLCFlux(), scheme, k)
    @test rho > 0 && p > 0
  end
end

# ---------------------------------------------------------------------------
# HLLC-LM is HLLC written centrally, its outer waves' dissipation
# scaled by phi, which is 1 from a normal Mach number of 0.1: there it is HLLC's
# flux to round-off (measured 5.3e-16 of the flux), and on a supersonic face
# HLLC's bit for bit. Below the limit a face at rest takes the mean of its two
# fluxes, so a contact at rest moves no mass, energy or scalar, and a moving one
# gives the upwind side's flux to round-off; a uniform state gives its own.
# phi's sine is a polynomial IEEE-754 pins, within two ulps of 'sinpi'.
@asfunction @testset "HLLC-LM is HLLC above Mach 0.1" begin
  for T in (Float64, Float32)
    for Ma in range(zero(T), T(0.1); length = 1001)
      s = sinpi(min(one(T), 10 * Ma) / 2)
      @test abs(Oblique.hllcLMScale(Ma) - s) <= 2 * eps(max(s, floatmin(T)))
    end
    @test Oblique.hllcLMScale(T(0.1)) === one(T) && Oblique.hllcLMScale(T(3)) === one(T)
    @test Oblique.hllcLMScale(zero(T)) === zero(T)
    @test Oblique.hllcLMScale(T(0.3), oftype(T(0.3), 1 / 0.6)) ≈ sinpi(T(0.25)) rtol = 4 * eps(T)
  end

  # The limit is a parameter: the default the flux it was, bit for bit, and
  # named as it was; another limit named, and scaling the outer waves at a face
  # below it, the flux linear in their scale, so at a face of normal Mach
  # number 0.35 a limit of 0.6 lies between HLLC's and a limit of 1's.
  @test Oblique.HLLCLMFlux() === Oblique.HLLCLMFlux(machLimit = 0.1)
  @test Oblique.stableName(Oblique.HLLCLMFlux()) == "HLLCLMFlux"
  @test Oblique.stableName(Oblique.HLLCLMFlux(machLimit = 0.5)) == "HLLCLMFlux{0.5}"
  @test_throws "lies in (0, 1]" Oblique.HLLCLMFlux(machLimit = 0.0)
  @test_throws "lies in (0, 1]" Oblique.HLLCLMFlux(machLimit = 1.5)
  let physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    uL, vL = fluxState(physics, 1.2, [100.0, 5.0], 300.0, Float64[])
    uR, vR = fluxState(physics, 1.1, [120.0, -5.0], 310.0, Float64[])
    Fh = Oblique.numericalFlux(Oblique.HLLCFlux(), physics, uL, vL, uR, vR, 0.0)
    F1 = Oblique.numericalFlux(Oblique.HLLCLMFlux(), physics, uL, vL, uR, vR, 0.0)
    F6 = Oblique.numericalFlux(Oblique.HLLCLMFlux(machLimit = 0.6), physics, uL, vL, uR, vR, 0.0)
    F10 = Oblique.numericalFlux(Oblique.HLLCLMFlux(machLimit = 1.0), physics, uL, vL, uR, vR, 0.0)
    @test maximum(abs.(F1 .- Fh)) <= 1.0e-12 * maximum(abs, Fh)
    @test maximum(abs.(F6 .- F1)) > 1.0e-6 * maximum(abs, Fh)
    @test all((F6 .- F1) .* (F6 .- F10) .<= 1.0e-24 * maximum(abs, Fh)^2)
  end

  nSupersonic = 0
  for D in (1, 2, 3), rho_R in (0.6, 1.8), T_R in (250.0, 400.0),
      un_L in range(-700.0, 700.0; length = 15), un_R in range(-650.0, 650.0; length = 14)
    physics = Oblique.Euler(dim = D, thermo = TEST_GAS, passiveScalars = 1)
    L = Oblique.layout(physics)
    uL, vL = fluxState(physics, 1.2, D == 1 ? [un_L] : [un_L; fill(20.0, D - 1)], 300.0,
                       Float64[]; Z = [0.3])
    uR, vR = fluxState(physics, rho_R, D == 1 ? [un_R] : [un_R; fill(-40.0, D - 1)], T_R,
                       Float64[]; Z = [0.8])
    c_L = sqrt(TEST_GAS.gamma * vL[L.iP] / uL[L.irho])
    c_R = sqrt(TEST_GAS.gamma * vR[L.iP] / uR[L.irho])
    max(abs(un_L) / c_L, abs(un_R) / c_R) >= 0.1 || continue
    F  = Oblique.numericalFlux(Oblique.HLLCLMFlux(), physics, uL, vL, uR, vR, 0.0)
    Fh = Oblique.numericalFlux(Oblique.HLLCFlux(), physics, uL, vL, uR, vR, 0.0)
    S_L, _, S_R, _, _ = Oblique.hllcSpeeds(physics, uL, vL, uR, vR)
    if S_L >= 0 || S_R <= 0
      nSupersonic += 1
      @test F == Fh
    else
      scale = max(maximum(abs, Oblique.physicalFlux(physics, uL, vL).data),
                  maximum(abs, Oblique.physicalFlux(physics, uR, vR).data))
      @test maximum(abs, (F - Fh).data) <= 4.0e-15 * scale
    end
  end
  @test nSupersonic > 100

  for D in (1, 2, 3), un in (0.0, 0.8, -0.8, 8.0)
    physics = Oblique.Euler(dim = D, thermo = TEST_GAS, passiveScalars = 1)
    L = Oblique.layout(physics)
    vel(t) = D == 1 ? [un] : [un; fill(t, D - 1)]
    uL, vL = fluxState(physics, 1.2, vel(10.0), 300.0, Float64[]; Z = [0.2])
    uR, vR = fluxState(physics, 2.4, vel(35.0), 150.0, Float64[]; Z = [0.9])
    F  = Oblique.numericalFlux(Oblique.HLLCLMFlux(), physics, uL, vL, uR, vR, 0.0)
    up = un >= 0 ? Oblique.physicalFlux(physics, uL, vL) : Oblique.physicalFlux(physics, uR, vR)
    if un == 0
      @test F[L.irho] === 0.0 && F[L.irhoEt] === 0.0 && F[L.irhoZ[1]] === 0.0
    end
    @test maximum(abs, (F - up).data) <= 1.0e-15 * maximum(abs, up.data)
    @test Oblique.numericalFlux(Oblique.HLLCLMFlux(), physics, uL, vL, uL, vL, 0.0) ==
          Oblique.physicalFlux(physics, uL, vL)
  end
end

# ---------------------------------------------------------------------------
# HLLC-LM on the tubes HLLC runs: every tube at both orders, within 5% of HLLC's
# error at the finest, and every scalar within [0, 1] to round-off at first
# order. That last rests on the scalars riding the mass flux from the upwind
# side: carried by the central form, each side's share of
# the mass flux taking its own scalar, a passive scalar on the 123 tube reached
# [-0.143, 1.143], two streams parting at rest across the face where it starts.
# The energy moves with the composition's -Q, so burnt gas driving fresh gas
# with the reaction off runs as at Q = 0, to 3e-15 at first order and 1.1e-11
# with MUSCL-Hancock, where Q = 0.1 already moves it by 5e-12: round-off at the
# rarefaction's head, where the faces' Mach number crosses the limit, amplified
# by the limiter.
@asfunction @testset "HLLC-LM shock tubes and scalars" begin
  tubes = (("Sod", (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2, nothing),
           ("Toro's 123", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15, nothing),
           ("Toro's 3", (1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 0.012, nothing),
           ("Toro's 4", (1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 0.035, nothing),
           ("the hot driver", (3.0, 0.0, 30.0), (1.0, 0.0, 1.0), 0.1, 15.0))
  for (name, WL, WR, tEnd, Q) in tubes,
      (order, scheme) in enumerate((Oblique.EulerExplicit(), Oblique.MUSCLHancock()))
    @testset "$name, order $order" begin
      runs = [tubeError(Oblique.HLLCLMFlux(), scheme, WL, WR, tEnd, N; Q = Q) for N in (100, 400)]
      @test runs[2].rho < 1.05 * tubeError(Oblique.HLLCFlux(), scheme, WL, WR, tEnd, 400; Q = Q).rho
      if order == 1
        for r in runs
          @test r.zmin >= -eps() && r.zmax <= 1 + 4 * eps()
        end
      end
    end
  end
  for scheme in (Oblique.EulerExplicit(), Oblique.MUSCLHancock())
    a = frozenSod(Oblique.HLLCLMFlux(), scheme, 0.0, 1.0, 0.0)
    b = frozenSod(Oblique.HLLCLMFlux(), scheme, 10.0, 1.0, 0.0)
    for k = 1:3
      @test maximum(abs, a[k] - b[k]) <= 1.0e-10 * maximum(abs, a[k])
    end
  end
  for scheme in (Oblique.EulerExplicit(), Oblique.MUSCLHancock()), k in (2, 8)
    rho, p = partingStreams(Oblique.HLLCLMFlux(), scheme, k)
    @test rho > 0 && p > 0
  end
end

# ---------------------------------------------------------------------------
# Roe's scalars ride its mass flux from the upwind side, Larrouturou's form, as
# HLLC-LM's do: where a pressure jump meets a scalar's, Sod's tube and the hot
# driver with the reaction off keep every scalar within [0, 1] at first order,
# where its acoustic waves carrying the Roe-averaged scalar took them to 1.041
# and 1.0021. A face's scalar fluxes are its mass flux times the upwind side's
# scalars exactly, either way the mass goes.
@asfunction @testset "Roe's scalars ride its mass flux" begin
  for (WL, WR, tEnd, Q) in (((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2, nothing),
                            ((3.0, 0.0, 30.0), (1.0, 0.0, 1.0), 0.1, 15.0))
    r = tubeError(Oblique.RoeFlux(), Oblique.EulerExplicit(), WL, WR, tEnd, 100; Q = Q)
    @test r.zmin >= 0.0 && r.zmax <= 1.0
  end
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS, passiveScalars = 2)
  L = Oblique.layout(physics)
  for un in (40.0, -40.0)
    uL, vL = fluxState(physics, 1.2, [un, 10.0], 300.0, Float64[]; Z = [0.2, 0.7])
    uR, vR = fluxState(physics, 2.4, [un, 35.0], 150.0, Float64[]; Z = [0.9, 0.1])
    F  = Oblique.numericalFlux(Oblique.RoeFlux(), physics, uL, vL, uR, vR, 0.0)
    v  = F[L.irho] >= 0 ? vL : vR
    @test all(F[L.irhoZ[k]] == F[L.irho] * v[L.iZ[k]] for k = 1:2)
  end
end

# ---------------------------------------------------------------------------
# Rusanov's flux and the central-upwind flux are written once, from what a
# physics states of one state: its flux and its wave speeds. On the
# vector Burgers equation Rusanov's is the method it replaced, bit for bit, so
# burgulence_2D.jl does not move. Both are consistent on every physics that
# states its speeds, the gas, Burgers' equation along a face normal and the
# vector equation in 1D to 3D; the central-upwind flux is the upwind side's
# flux exactly where every speed has one sign, and the mean of the two fluxes
# where every speed is zero. A physics that does not state its speeds fails
# naming 'waveSpeeds'.
@asfunction @testset "The fluxes written once for every physics" begin
  oldRusanov(uL, uR, ::Val{D}) where {D} =
    (z = zero(eltype(uL)); qL = sum(ntuple(i -> uL[i]^2, Val(D))) / 2;
     qR = sum(ntuple(i -> uR[i]^2, Val(D))) / 2; a = max(abs(uL[1]), abs(uR[1]));
     SV(i -> ((i == 1 ? qL + qR : z) - a * (uR[i] - uL[i])) / 2, Val(D)))
  for T in (Float64, Float32), D in (1, 2, 3)
    physics = Oblique.VectorBurgers(dim = D)
    for a in range(-T(1.3), T(1.1); length = 9), b in range(-T(0.9), T(1.4); length = 8)
      uL = SV(ntuple(i -> a / i, D))
      uR = SV(ntuple(i -> b * i / 2, D))
      @test Oblique.numericalFlux(Oblique.RusanovFlux(), physics, uL, uL, uR, uR, nothing) ===
            oldRusanov(uL, uR, Val(D))
    end
  end

  fluxes = (Oblique.RusanovFlux(), Oblique.CentralUpwindFlux())
  close(F, G) = maximum(abs, (F - G).data) <= 4 * eps(eltype(F.data)) * maximum(abs, G.data)
  for D in (1, 2, 3), un in (-900.0, -200.0, 0.0, 200.0, 900.0)
    gas = Oblique.Euler(dim = D, thermo = TEST_GAS, passiveScalars = 1)
    vel(t) = D == 1 ? [un] : [un; fill(t, D - 1)]
    uL, vL = fluxState(gas, 1.3, vel(30.0), 300.0, Float64[]; Z = [0.4])
    uR, vR = fluxState(gas, 0.7, 1.1 .* vel(-20.0), 400.0, Float64[]; Z = [0.9])
    for flux in fluxes
      @test close(Oblique.numericalFlux(flux, gas, uL, vL, uL, vL, nothing), Oblique.physicalFlux(gas, uL, vL))
    end
    F = Oblique.numericalFlux(Oblique.CentralUpwindFlux(), gas, uL, vL, uR, vR, nothing)
    un == 900.0  && @test F == Oblique.physicalFlux(gas, uL, vL)
    un == -900.0 && @test F == Oblique.physicalFlux(gas, uR, vR)

    burgers = Oblique.Burgers(direction = [1.0, 0.5, 0.25][1:D])
    n = SV(ntuple(i -> i == 1 ? (D == 1 ? 1.0 : 0.8) : 0.6 / sqrt(D - 1), D))
    for u in (-0.7, 0.0, 0.3), flux in fluxes
      s, s2 = SV((u,)), SV((u + 0.2,))
      @test close(Oblique.numericalFlux(flux, burgers, s, s, s, s, nothing, n),
                  Oblique.physicalFlux(burgers, s, s, n))
      if flux isa Oblique.CentralUpwindFlux && u != 0
        F = Oblique.numericalFlux(flux, burgers, s, s, s2, s2, nothing, n)
        @test F == (u > 0 ? Oblique.physicalFlux(burgers, s, s, n) : Oblique.physicalFlux(burgers, s2, s2, n))
      end
    end
    z = SV((0.0,))
    @test Oblique.numericalFlux(Oblique.CentralUpwindFlux(), burgers, z, z, z, z, nothing, n) == SV((0.0,))

    vector = Oblique.VectorBurgers(dim = D)
    for flux in fluxes
      w = SV(ntuple(i -> 0.4 - 0.3i, D))
      @test close(Oblique.numericalFlux(flux, vector, w, w, w, w, nothing), Oblique.physicalFlux(vector, w, w))
    end
    wL, wR = SV(ntuple(i -> 0.5 + 0.1i, D)), SV(ntuple(i -> 0.2 - 0.1i, D))
    @test Oblique.numericalFlux(Oblique.CentralUpwindFlux(), vector, wL, wL, wR, wR, nothing) ==
          Oblique.physicalFlux(vector, wL, wL)
  end

  e = try
    Oblique.numericalFlux(Oblique.RusanovFlux(), SpeedlessPhysics(), SV((1.0,)), SV((1.0,)),
                      SV((2.0,)), SV((2.0,)), nothing)
  catch err
    err
  end
  @test e isa MethodError && e.f === Oblique.waveSpeeds
end

# ---------------------------------------------------------------------------
# On the gas, Rusanov's flux and the central-upwind flux run every tube HLLC
# runs at both orders, their error falling with each refinement: the
# central-upwind flux within a tenth of HLLC's at the finest (it is HLL with
# each state's own speeds), Rusanov's, which damps every wave at the fastest
# speed, within 60% of it (54% on Sod's tube at first order). Each keeps every
# scalar within [0, 1] to round-off at first order, the burnt fraction
# included, though neither carries it in Larrouturou's form: the intermediate
# state's weights, rho_L (u_L - a-) and rho_R (a+ - u_R) for the central-upwind
# flux, are both non-negative. Both are linear in the conserved state at given
# speeds, so burnt gas driving fresh gas with the reaction off runs as at
# Q = 0 at first order. With MUSCL-Hancock it does not: there a scalar dips
# below zero by 1e-8 (the AUSM fluxes and HLLC, carrying it on the mass flux,
# stay within [0, 1]), the gas's clamp moves the burnt fraction without its
# -Q, and the run departs from Q = 0's in proportion to Q (1e-9 at Q = 10).
# Both keep the density positive with streams parting at 8c.
@asfunction @testset "Rusanov's and the central-upwind flux on the gas" begin
  tubes = (("Sod", (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2, nothing),
           ("Toro's 123", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15, nothing),
           ("Toro's 3", (1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 0.012, nothing),
           ("Toro's 4", (1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 0.035, nothing),
           ("the hot driver", (3.0, 0.0, 30.0), (1.0, 0.0, 1.0), 0.1, 15.0))
  for (name, WL, WR, tEnd, Q) in tubes,
      (order, scheme) in enumerate((Oblique.EulerExplicit(), Oblique.MUSCLHancock())),
      (flux, margin) in ((Oblique.CentralUpwindFlux(), 1.1), (Oblique.RusanovFlux(), 1.6))
    @testset "$name, order $order, $(nameof(typeof(flux)))" begin
      runs = [tubeError(flux, scheme, WL, WR, tEnd, N; Q = Q) for N in (100, 200, 400)]
      e = [r.rho for r in runs]
      rate = order == 1 ? 1.2 : 1.55
      @test e[1] / e[2] > rate && e[2] / e[3] > rate
      @test e[3] < margin * tubeError(Oblique.HLLCFlux(), scheme, WL, WR, tEnd, 400; Q = Q).rho
      if order == 1
        for r in runs
          @test r.zmin >= -eps() && r.zmax <= 1 + 4 * eps()
        end
      end
    end
  end
  for flux in (Oblique.RusanovFlux(), Oblique.CentralUpwindFlux())
    a = frozenSod(flux, Oblique.EulerExplicit(), 0.0, 1.0, 0.0)
    b = frozenSod(flux, Oblique.EulerExplicit(), 10.0, 1.0, 0.0)
    for k = 1:3
      @test maximum(abs, a[k] - b[k]) <= 1.0e-13 * maximum(abs, a[k])
    end
    for scheme in (Oblique.EulerExplicit(), Oblique.MUSCLHancock())
      rho, p = partingStreams(flux, scheme, 8)
      @test rho > 0 && p > 0
    end
  end
end

# ---------------------------------------------------------------------------
# The split fluxes, KEEPFlux and RanochaFlux, take the two cells' states under
# 'CellStates' and add no dissipation. Their momentum flux is the mass flux
# times the mean velocity plus the mean pressure, so the convective terms move
# no kinetic energy: at a uniform pressure the residual's kinetic-energy rate on
# a periodic mesh is round-off, where Roe's flux takes energy out. Ranocha's
# also conserves an ideal gas's entropy, and both keep a pressure equilibrium
# across a density jump, KEEPFlux across a jump of composition too where the two
# gases' heat capacities are one.

# The rates of a residual F on the owned cells: kinetic energy and an ideal
# gas's entropy, -rho s/(gamma - 1), with the scales their round-off is read on.
function splitRates(g, physics, U, V, F)
  L, gm = Oblique.layout(physics), physics.thermo.gamma
  ke = keScale = ent = entScale = 0.0
  for c = 1:g.nCells
    Oblique.isOwned(g, c) || continue
    vol = Oblique.cellVolume(g, c)
    rho, p = U[c, L.irho], V[c, L.iP]
    u   = V[c, L.iu]
    k   = sum(u[i] * F[c, L.irhou[i]] for i in eachindex(u)) - V[c, L.iu2] / 2 * F[c, L.irho]
    ke += vol * k
    keScale += vol * (abs(k) + sum(abs(u[i] * F[c, L.irhou[i]]) for i in eachindex(u)))
    s  = log(p) - gm * log(rho)
    w  = ((gm - s) / (gm - 1) - rho * V[c, L.iu2] / (2p), (rho .* u ./ p)..., -rho / p)
    terms = (w[1] * F[c, L.irho], (w[1 + i] * F[c, L.irhou[i]] for i in eachindex(u))...,
             w[end] * F[c, L.irhoEt])
    ent += vol * sum(terms)
    entScale += vol * sum(abs, terms)
  end
  return ke, keScale, ent, entScale
end

periodicMeshes() = (
  ("box", Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))),
  ("refined tree", Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                  refine = (x, l) -> x[1] < 0.5 && x[2] < 0.6,
                                  periodic = (true, true))),
  ("unstructured", Oblique.UnstructGrid(Oblique.BlockMesh(
      [0.0 0.0; 1.0 0.0; 1.1 1.0; 0.1 1.0], [Oblique.MeshBlock((1, 2, 3, 4), (10, 9); grading = (1.5, 1))];
      patches = [:left => [(1, 4)], :right => [(2, 3)], :bottom => [(1, 2)], :top => [(4, 3)]],
      periodic = [(:left, :right), (:bottom, :top)]))))

@asfunction @testset "The split fluxes keep kinetic energy, entropy and pressure equilibrium" begin
  gas = TUBE_GAS
  @testset "consistent, and mirrored exactly" begin
    for flux in (Oblique.KEEPFlux(), Oblique.RanochaFlux())
      phys = Oblique.Euler(dim = 3, thermo = gas, passiveScalars = 1)
      u, v = fluxState(phys, 1.3, [0.4, -0.2, 0.1], 0.8, Float64[]; Z = [0.3])
      @test isapprox(Oblique.numericalFlux(flux, phys, u, v, u, v, 0.0), Oblique.physicalFlux(phys, u, v);
                     rtol = 1.0e-14, atol = 1.0e-14)
      uL, vL = fluxState(phys, 1.3, [0.4, -0.2, 0.1], 0.8, Float64[]; Z = [0.3])
      uR, vR = fluxState(phys, 0.7, [-0.3, 0.5, 0.2], 1.1, Float64[]; Z = [0.9])
      mirror(u) = (w = collect(u.data); w[2] = -w[2]; SV{length(w),Float64}(Tuple(w)))
      F  = Oblique.numericalFlux(flux, phys, uL, vL, uR, vR, 0.0)
      Fm = Oblique.numericalFlux(flux, phys, mirror(uR), Oblique.primitives(phys, mirror(uR)),
                             mirror(uL), Oblique.primitives(phys, mirror(uL)), 0.0)
      @test Fm == -mirror(F)
    end
    react = Oblique.Euler(dim = 2, nScalars = 1,
                      thermo = Oblique.OneStepReacIdealGas(Cp_u = 3.5, gamma_u = 1.4, Cp_b = 4.0,
                                                       gamma_b = 1.3, Q = 2.0))
    u, v = fluxState(react, 1.1, [0.3, 0.2], 1.2, [0.4])
    @test isapprox(Oblique.numericalFlux(Oblique.KEEPFlux(), react, u, v, u, v, 0.0),
                   Oblique.physicalFlux(react, u, v); rtol = 1.0e-14, atol = 1.0e-14)
  end

  @testset "the convective terms move no kinetic energy on the $name mesh" for (name, g) in periodicMeshes()
    physics = Oblique.Euler(dim = 2, thermo = gas)
    rates = Dict{String,NTuple{4,Float64}}()
    for (fname, flux) in (("KEEP", Oblique.KEEPFlux()), ("Ranocha", Oblique.RanochaFlux()), ("Roe", Oblique.RoeFlux()))
      for uniformP in (true, false)
        integ = testRun(Oblique.Problem(physics, Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.CellStates(),
                                    gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))), Oblique.SSPRK3(), g)
        for c = 1:g.nCells
          x = Oblique.cellCentroid(g, c)
          rho = 1.0 + 0.3 * sin(2pi * x[1]) * cos(2pi * x[2])
          p   = uniformP ? 1.0 : 1.0 + 0.2 * cos(2pi * (x[1] + x[2]))
          Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho,
                                         [0.5 * sin(2pi * x[2]), -0.4 * cos(2pi * x[1])],
                                         p / (rho * gas.R), Float64[])
        end
        Oblique.sync!(integ)
        F = zeros(size(integ.U))
        Oblique.rhs!(F, nothing, integ.U, integ.V, 0.0, 1.0e-3, integ.problem, g, integ.data.ws,
                 integ.exec; fresh = true)
        rates["$fname $uniformP"] = splitRates(g, physics, integ.U, integ.V, F)
      end
    end
    for f in ("KEEP", "Ranocha")
      ke, keScale = rates["$f true"]
      @test abs(ke) < 1.0e-13 * keScale
    end
    ke, keScale = rates["Roe true"]
    @test ke < -1.0e-4 * keScale
    ent, entScale = rates["Ranocha false"][3:4]
    @test abs(ent) < 1.0e-13 * entScale
    @test rates["Roe false"][3] < -1.0e-4 * rates["Roe false"][4]
  end

  # A density wave carried at one pressure and velocity across a periodic line,
  # thirty steps of SSPRK3: the largest change of the pressure and the velocity.
  # A smooth wave, since a jump rings under a flux with no dissipation.
  function equilibriumDrift(flux, physics; Y = (x -> Float64[]))
    L = Oblique.layout(physics)
    g = Oblique.CartesianGrid([40], [0.0], [1.0]; periodic = (true,))
    integ = testRun(Oblique.Problem(physics, Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.CellStates(),
                                gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))), Oblique.SSPRK3(), g)
    R(y) = Oblique.gasConstant(physics.thermo; Y = SV{length(y),Float64}(Tuple(y)))
    for c = 1:g.nCells
      x   = Oblique.cellCentroid(g, c)[1]
      rho = 2.5 + 1.5 * sin(2pi * x)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.5], 1.0 / (rho * R(Y(x))), Y(x))
    end
    Oblique.sync!(integ)
    for _ = 1:30; Oblique.step!(integ); end
    own = Oblique.ownedFlags(g)
    return maximum(abs, integ.V[own, L.iP] .- 1.0), maximum(abs, integ.V[own, L.iu[1]] .- 0.5)
  end

  @testset "a pressure equilibrium is kept" begin
    ideal = Oblique.Euler(dim = 1, thermo = gas)
    for flux in (Oblique.KEEPFlux(), Oblique.RanochaFlux())
      dp, du = equilibriumDrift(flux, ideal)
      @test dp < 1.0e-13 && du < 1.0e-13
    end
    oneGas = Oblique.Euler(dim = 1, nScalars = 1,
                       thermo = Oblique.OneStepReacIdealGas(Cp_u = 3.5, gamma_u = 1.4, Q = 2.0))
    dp, du = equilibriumDrift(Oblique.KEEPFlux(), oneGas; Y = x -> [0.5 + 0.25 * sin(2pi * x)])
    @test dp < 1.0e-13 && du < 1.0e-13
    twoGases = Oblique.Euler(dim = 1, nScalars = 1,
                         thermo = Oblique.OneStepReacIdealGas(Cp_u = 3.5, gamma_u = 1.4, Cp_b = 4.0,
                                                          gamma_b = 1.3, Q = 2.0))
    dp, du = equilibriumDrift(Oblique.KEEPFlux(), twoGases; Y = x -> [0.5 + 0.25 * sin(2pi * x)])
    @test dp > 1.0e-5       # the heat capacities vary, and no conservative split keeps it
  end

  # The residual of a uniform state is exactly zero on the box, whose faces'
  # fluxes are equal and cancel in the order a cell sums them; on a uniform tree,
  # which sums its faces in another order, it is round-off, as Roe's flux's is.
  # A run is not bit for bit, since SSPRK3's convex combinations, (3U + U)/4,
  # round alike for any flux.
  @testset "a uniform state's residual is zero" begin
    physics = Oblique.Euler(dim = 2, thermo = gas, passiveScalars = 1)
    for (g, bound) in ((Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true)), 0.0),
                       (Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, periodic = (true, true)), 4.0e-15))
      for flux in (Oblique.KEEPFlux(), Oblique.RanochaFlux(), Oblique.RoeFlux())
        integ = testRun(Oblique.Problem(physics, Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.CellStates(),
                                    gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))), Oblique.SSPRK3(), g)
        for c = 1:g.nCells
          Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.3, [0.7, -0.4], 0.9, Float64[];
                                         Z = [0.25])
        end
        Oblique.sync!(integ)
        F = zeros(size(integ.U))
        Oblique.rhs!(F, nothing, integ.U, integ.V, 0.0, 1.0e-3, integ.problem, g, integ.data.ws,
                 integ.exec; fresh = true)
        @test maximum(abs, F[Oblique.ownedFlags(g), :]) <= bound
      end
    end
  end

  @testset "RanochaFlux is the ideal gas's" begin
    react = Oblique.Euler(dim = 1, nScalars = 1,
                      thermo = Oblique.OneStepReacIdealGas(Cp_u = 3.5, gamma_u = 1.4, Q = 2.0))
    g = Oblique.CartesianGrid([8], [0.0], [1.0]; periodic = (true,))
    problem(flux) = Oblique.Problem(react, Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.CellStates(),
                                gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
    msg = refusalOf(() -> testRun(problem(Oblique.RanochaFlux()), Oblique.SSPRK3(), g))
    @test occursin("RanochaFlux", msg) && occursin("OneStepReacIdealGas", msg) && occursin("KEEPFlux", msg)
    @test refusalOf(() -> testRun(problem(Oblique.KEEPFlux()), Oblique.SSPRK3(), g)) == ""
  end

  @testset "the logarithmic mean" begin
    for (a, b) in ((1.0, 2.0), (3.0, 3.0 + 1.0e-12), (0.5, 7.0), (2.0, 2.0))
      exact = a == b ? a : (big(a) - big(b)) / (log(big(a)) - log(big(b)))
      @test abs(Oblique.logMean(a, b) - exact) <= 4 * eps(Float64(exact))
      @test Oblique.logMean(a, b) === Oblique.logMean(b, a)
    end
    @test Oblique.logMean(1.5f0, 2.5f0) isa Float32
  end
end


# The isentropic vortex convected at (1, 1) across a periodic box of side 10,
# its density's L1 error after t = 2 under SSPRK3 with a split flux and
# 'CellStates'. On a refined tree the cells across a coarse-fine face do not
# straddle its centre, and the order falls to 1.2 to 1.5 there.
function vortexError(flux, g; tEnd = 2.0)
  physics = Oblique.Euler(dim = 2, thermo = TUBE_GAS)
  L, gm, e = Oblique.layout(physics), TUBE_GAS.gamma, 5.0
  integ = testRun(Oblique.Problem(physics, Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.CellStates(),
                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))), Oblique.SSPRK3(), g;
                  cfl = 0.4, endPolicy = Oblique.LandOnEnd())
  function vortex(x, t)
    d  = mod.(x .- 5.0 .- t .+ 5.0, 10.0) .- 5.0
    r2 = sum(abs2, d)
    T  = 1 - (gm - 1) * e^2 / (8 * gm * pi^2) * exp(1 - r2)
    du = e / (2pi) * exp((1 - r2) / 2)
    return T^(1 / (gm - 1)), [1 - du * d[2], 1 + du * d[1]], T
  end
  for c = 1:g.nCells
    rho, vel, T = vortex(Oblique.cellCentroid(g, c), 0.0)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, vel, T, Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  err = vol = 0.0
  for c = 1:g.nCells
    Oblique.isOwned(g, c) || continue
    v = Oblique.cellVolume(g, c)
    err += v * abs(integ.U[c, L.irho] - vortex(Oblique.cellCentroid(g, c), tEnd)[1])
    vol += v
  end
  return err / vol
end

# Second order on the box and on a periodic unstructured grid, graded and
# sheared, under both split fluxes. And Ranocha's flux conserves the entropy
# semi-discretely, so over a run it changes by the time integration's error
# alone, falling at SSPRK3's third order as the step is halved.
@asfunction @testset "The split fluxes at second order, and the entropy to the time error" begin
  box(n) = Oblique.CartesianGrid([n, n], [0.0, 0.0], [10.0, 10.0]; periodic = (true, true))
  sheared(n) = Oblique.UnstructGrid(Oblique.BlockMesh([0.0 0.0; 10.0 0.0; 11.0 10.0; 1.0 10.0],
                                [Oblique.MeshBlock((1, 2, 3, 4), (n, n); grading = (2.0, 1))];
                                patches = [:left => [(1, 4)], :right => [(2, 3)],
                                           :bottom => [(1, 2)], :top => [(4, 3)]],
                                periodic = [(:left, :right), (:bottom, :top)]))
  for flux in (Oblique.KEEPFlux(), Oblique.RanochaFlux()), build in (box, sheared)
    @test log2(vortexError(flux, build(16)) / vortexError(flux, build(32))) >= 1.9
  end

  physics = Oblique.Euler(dim = 2, thermo = TUBE_GAS)
  L, gm = Oblique.layout(physics), TUBE_GAS.gamma
  g = box(16)
  own = findall(Oblique.ownedFlags(g))
  entropy(integ) = sum(-integ.U[c, L.irho] * (log(integ.V[c, L.iP]) - gm * log(integ.U[c, L.irho])) /
                       (gm - 1) for c in own)
  function entropyChange(cfl)
    integ = testRun(Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.RanochaFlux(), reconstruction = Oblique.CellStates(),
                                gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))), Oblique.SSPRK3(), g;
                    cfl = cfl, endPolicy = Oblique.LandOnEnd())
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c) .* (2pi / 10)
      rho = 1.0 + 0.2 * sin(x[1]) * cos(x[2])
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.3 * sin(x[2]), 0.2 * cos(x[1])],
                                     (1.0 + 0.1 * cos(x[1] + x[2])) / rho, Float64[])
    end
    Oblique.sync!(integ)
    s0 = entropy(integ)
    Oblique.solve!(integ, 1.0)
    return abs(entropy(integ) - s0)
  end
  coarse, fine = entropyChange(0.4), entropyChange(0.2)
  @test log2(coarse / fine) >= 2.7
end

# ---------------------------------------------------------------------------
# WENO on the box. A run on a periodic box is a one-rank decomposed box,
# which reaches across its periodic sides through a halo three cells deep.
wenoPeriodicBox(N::Vector, x1, problem, scheme) =
  Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, zeros(length(N)), x1; nRanks = 1,
                                                 haloDepth = Oblique.haloDepth(problem, scheme),
                                                 periodic = Tuple(fill(true, length(N)))), 0)

# A density wave carried at uniform velocity and pressure once across a periodic
# line, linear advection: the L1 error of the cell averages against the start.
function wenoWaveError(reconstruction, N)
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = reconstruction,
                                                  gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  g = wenoPeriodicBox([N], [1.0], problem, Oblique.SSPRK3())
  integ = testRun(problem, Oblique.SSPRK3(), g; cfl = 0.1, endPolicy = Oblique.LandOnEnd())
  h = 1 / N
  for c = 1:g.nCells
    x   = Oblique.cellCentroid(g, c)[1]
    rho = 1.0 + 0.2 * (cos(2pi * (x - h / 2)) - cos(2pi * (x + h / 2))) / (2pi * h)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [1.0], 1.0 / (rho * TUBE_GAS.R), Float64[])
  end
  Oblique.sync!(integ)
  own = Oblique.ownedCells(g)
  r0  = integ.U[own, 1]
  Oblique.solve!(integ, 1.0)
  return sum(abs, integ.U[own, 1] .- r0) / length(own)
end

# Burgers' equation from 0.5 + 0.25 sin(2 pi x), before its shock forms at
# t = 0.64: the cell averages at t = 0.1 on N cells.
function wenoBurgers(reconstruction, N)
  problem = Oblique.Problem(Oblique.Burgers(direction = [1.0]),
                        Oblique.FiniteVolume(flux = Oblique.GodunovFlux(), reconstruction = reconstruction,
                                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  g = wenoPeriodicBox([N], [1.0], problem, Oblique.SSPRK3())
  integ = testRun(problem, Oblique.SSPRK3(), g; cfl = 0.05, endPolicy = Oblique.LandOnEnd())
  h = 1 / N
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)[1]
    integ.U[c, 1] = 0.5 + 0.25 * (cos(2pi * (x - h / 2)) - cos(2pi * (x + h / 2))) / (2pi * h)
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.1)
  return integ.U[Oblique.ownedCells(g), 1]
end

# In 1D the face is a point and the scheme fifth order: the wave's error at 32,
# 64 and 128 cells, 2.7e-5, 8.6e-7, 2.7e-8 under WENO-JS and 3.9e-6, 1.2e-7,
# 3.8e-9 under WENO-Z, against van Leer's 6.4e-3, 1.7e-3, 4.4e-4; Burgers'
# differences between successive meshes at orders 4.89 and 4.90, and 4.91 and
# 4.97, at a step small enough that SSPRK3's own error is below them.
@asfunction @testset "WENO: fifth order in 1D" begin
  for weno in (Oblique.WENOJS(), Oblique.WENOZ())
    a, b = wenoWaveError(weno, 32), wenoWaveError(weno, 64)
    @test log2(a / b) >= 4.8
    @test b < wenoWaveError(Oblique.VanLeer(), 64) / 1000
    restrict(u) = [(u[2i - 1] + u[2i]) / 2 for i = 1:length(u) ÷ 2]
    u = [wenoBurgers(weno, N) for N in (32, 64, 128)]
    d = [sum(abs, u[i] .- restrict(u[i + 1])) / length(u[i]) for i = 1:2]
    @test log2(d[1] / d[2]) >= 4.7
  end
end

# The isentropic vortex across a periodic box of side 10 to t = 2: in 2D one
# point a face holds the scheme to second order in the end, but at
# these meshes WENO-Z's error is a third of Barth and Jespersen's under
# MUSCL-Hancock at 32^2 and a seventh at 64^2 (6.4e-4 and 7.3e-5 against 2.4e-3
# and 5.1e-4).
function wenoVortexError(reconstruction, scheme, N)
  physics = Oblique.Euler(dim = 2, thermo = TUBE_GAS)
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = wenoPeriodicBox([N, N], [10.0, 10.0], problem, scheme)
  integ = testRun(problem, scheme, g; cfl = 0.4, endPolicy = Oblique.LandOnEnd())
  gm, e = TUBE_GAS.gamma, 5.0
  function vortex(x, t)
    d  = mod.(x .- 5.0 .- t .+ 5.0, 10.0) .- 5.0
    r2 = sum(abs2, d)
    T  = 1 - (gm - 1) * e^2 / (8 * gm * pi^2) * exp(1 - r2)
    du = e / (2pi) * exp((1 - r2) / 2)
    return T^(1 / (gm - 1)), [1 - du * d[2], 1 + du * d[1]], T
  end
  for c = 1:g.nCells
    rho, vel, T = vortex(Oblique.cellCentroid(g, c), 0.0)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, vel, T / TUBE_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 2.0)
  own = Oblique.ownedCells(g)
  return sum(abs(integ.U[c, 1] - vortex(Oblique.cellCentroid(g, c), 2.0)[1]) for c in own) / length(own)
end

@asfunction @testset "WENO: the isentropic vortex in 2D" begin
  a, b = wenoVortexError(Oblique.WENOZ(), Oblique.SSPRK3(), 16), wenoVortexError(Oblique.WENOZ(), Oblique.SSPRK3(), 32)
  @test log2(a / b) >= 1.9
  @test b < wenoVortexError(Oblique.BarthJespersen(), Oblique.MUSCLHancock(), 32) / 3
end

# A tube under a reconstruction and marching scheme, HLLC's flux and the
# primitive variables: the density's L1 error against the exact solution.
function wenoTubeError(reconstruction, scheme, WL, WR, tEnd, N)
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  grid    = Oblique.CartesianGrid([N], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                           reconstructVars = Oblique.PrimitiveVars())
  integ = testRun(Oblique.Problem(physics, space), scheme, grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    W = Oblique.cellCentroid(grid, c)[1] < 0.5 ? WL : WR
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, W[1], [W[2]], W[3] / (W[1] * TUBE_GAS.R),
                                   Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  cells  = Oblique.ownedCells(grid)
  rho, _ = exactRiemann(WL, WR, TUBE_GAS.gamma, [Oblique.cellCentroid(grid, c)[1] for c in cells],
                        0.5, tEnd)
  return sum(abs, integ.U[cells, 1] - rho) / N
end

# Sod's, Lax's and Toro's 123 tubes: WENO-Z under SSPRK3 converges on each and
# at 400 cells lies below van Leer's MUSCL-Hancock, by 30%, 20% and 40%.
@asfunction @testset "WENO: shock tubes against the exact solution" begin
  tubes = (("Sod", (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2),
           ("Lax", (0.445, 0.698, 3.528), (0.5, 0.0, 0.571), 0.14),
           ("Toro's 123", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15))
  for (name, WL, WR, tEnd) in tubes
    @testset "$name" begin
      e = [wenoTubeError(Oblique.WENOZ(), Oblique.SSPRK3(), WL, WR, tEnd, N) for N in (100, 200, 400)]
      @test e[1] / e[2] > 1.5 && e[2] / e[3] > 1.5
      @test e[3] < wenoTubeError(Oblique.VanLeer(), Oblique.MUSCLHancock(), WL, WR, tEnd, 400)
    end
  end
end

# Shu and Osher's shock-entropy wave to t = 1.8 on [-5, 5] (mapped to [0, 1]),
# against WENO-Z on 1600 cells: at 400 cells WENO-Z's L1 error is under half
# van Leer's MUSCL-Hancock's (2.5e-2 against 5.7e-2), the wave behind the shock
# resolved where the limiter flattens it.
@asfunction @testset "WENO: Shu and Osher's shock-entropy wave" begin
  function shuOsher(reconstruction, scheme, N)
    physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
    grid    = Oblique.CartesianGrid([N], [0.0], [1.0])
    Oblique.setBC!(grid, :left, Oblique.Zerograd())
    Oblique.setBC!(grid, :right, Oblique.Zerograd())
    space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()),
                             reconstructVars = Oblique.PrimitiveVars())
    integ = testRun(Oblique.Problem(physics, space), scheme, grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)[1]
      rho, u, p = x < 0.1 ? (3.857143, 2.629369, 10.33333) : (1 + 0.2 * sin(5 * (10x - 5)), 0.0, 1.0)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [u], p / (rho * TUBE_GAS.R), Float64[])
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.18)
    return integ.U[Oblique.ownedCells(grid), 1]
  end
  ref = shuOsher(Oblique.WENOZ(), Oblique.SSPRK3(), 1600)
  coarse(u) = (k = 1600 ÷ length(u); [sum(ref[(i - 1) * k + 1 : i * k]) / k for i = 1:length(u)])
  err(u) = sum(abs, u .- coarse(u)) / length(u)
  @test err(shuOsher(Oblique.WENOZ(), Oblique.SSPRK3(), 400)) <
        err(shuOsher(Oblique.VanLeer(), Oblique.MUSCLHancock(), 400)) / 2
end

# A uniform state at rest on a walled box has a residual of exactly zero, every
# face state its cell's (SSPRK3's convex combinations round such a state under any
# reconstruction, so a run is not the test); a circular blast
# keeps its mirror symmetry in the diagonal to round-off (4.9e-15) and its
# pressure positive; decomposed with a halo of 3 it is serial bit for bit;
# every loop body is admissible and widens nothing in 'Float32', which agrees
# with 'Float64' to the state's precision. A WENO off the box, on the serial
# periodic box, under 'Richtmyer' or under 'MUSCLHancock' is refused by name.
function wenoBlast(g, exec = Oblique.SerialExec(); T = Float64, reconstruction = Oblique.WENOZ(),
                   vars = Oblique.PrimitiveVars())
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                                                  reconstructVars = vars,
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  integ = Oblique.init(problem, Oblique.SSPRK3(), g; ws = Oblique.Workspace(200 * g.nCells, T = T), exec = exec,
                   control = Oblique.StepControl(cfl = 0.5))
  for c = 1:g.nCells
    x = Oblique.cellCentroid(g, c)
    p = sum(abs2, x .- 0.5) < 0.15^2 ? 1.0e6 : 1.0e5
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [0.0, 0.0], p / TEST_GAS.R, Float64[])
  end
  return integ
end

@asfunction @testset "WENO: symmetry, decomposition, admissibility and refusals" begin
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  L = Oblique.layout(physics)
  box() = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
  integ = wenoBlast(box())
  Oblique.sync!(integ)
  for _ = 1:30; Oblique.step!(integ); end
  g = integ.grid
  asym = maximum(abs(integ.U[c, 1] - integ.U[Oblique.indexOfIJK(g.S_N, reverse(collect(Oblique.ijkOfIndex(g.S_N, c)))), 1])
                 for c in Oblique.ownedCells(g))
  @test asym <= 1e-13
  @test minimum(integ.V[Oblique.ownedCells(g), L.iP]) > 0
  ref = Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c in Oblique.ownedCells(g))

  uniform = wenoBlast(box())
  for c = 1:uniform.grid.nCells
    Oblique.setConservedFromPrimitive!(physics, uniform.U, c, 1.3, [0.0, 0.0], 2.0e5 / (1.3 * TEST_GAS.R),
                                   Float64[])
  end
  Oblique.sync!(uniform)
  F = zeros(size(uniform.U))
  Oblique.rhs!(F, nothing, uniform.U, uniform.V, 0.0, 1.0e-6, uniform.problem, uniform.grid,
           uniform.data.ws, Oblique.SerialExec(); fresh = true)
  @test all(F[c, k] == 0.0 for c in Oblique.ownedCells(uniform.grid) for k = 1:4)

  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.WENOZ(),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  @test Oblique.haloDepth(problem, Oblique.SSPRK3()) == 3
  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    dec = Oblique.CartesianDecomposition([24, 24], [0.0, 0.0], [1.0, 1.0]; nRanks = nR, procs = procs,
                                     haloDepth = 3)
    grids, world = Oblique.loopbackGrids(dec)
    integs = [wenoBlast(gg) for gg in grids]
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      for _ = 1:30; Oblique.step!(integs[r]); end
    end
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)]
              for r = 1:nR for c in Oblique.ownedCells(grids[r]))
  end

  results = Dict{DataType,Vector{Float64}}()
  for T in (Float64, Float32)
    checked = Oblique.CheckedExec()
    run = wenoBlast(box(), checked; T = T)
    Oblique.sync!(run)
    for _ = 1:5; Oblique.step!(run); end
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
    results[T] = Float64.(vec(run.U[Oblique.ownedCells(run.grid), 1]))
  end
  @test maximum(abs, results[Float32] .- results[Float64]) <= 1e-5 * maximum(abs, results[Float64])

  refusal(f) = try f(); "" catch e sprint(showerror, e) end
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
  for s in keys(tree.boundaryGroup); Oblique.setBC!(tree, s, Oblique.SlipWall()); end
  @test occursin("WENOZ", refusal(() -> testRun(problem, Oblique.SSPRK3(), tree)))
  serialPeriodic = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  @test occursin("one-rank decomposed", refusal(() -> testRun(problem, Oblique.SSPRK3(), serialPeriodic)))
  @test occursin("MUSCLHancock", refusal(() -> testRun(problem, Oblique.MUSCLHancock(), box())))
  line = Oblique.CartesianGrid([20], [0.0], [1.0])
  for s in keys(line.boundaryGroup); Oblique.setBC!(line, s, Oblique.SlipWall()); end
  tube = Oblique.Problem(Oblique.Euler(dim = 1, thermo = TEST_GAS),
                     Oblique.FiniteVolume(flux = Oblique.LaxFlux(), reconstruction = Oblique.WENOJS(),
                                      gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  @test occursin("Richtmyer", refusal(() -> testRun(tube, Oblique.Richtmyer(), line)))
  @test_throws ErrorException Oblique.WENOZ(order = 3)
end

# ---------------------------------------------------------------------------
# The characteristic projection. The flow's eigenvectors at a state: the
# left ones invert the right ones to round-off, each right one is an eigenvector
# of the flux Jacobian (a central difference of 'physicalFlux', to 1e-6 of its
# size), and the sound speed is the gas's, with passive scalars and the
# reacting gas's composition, whose wave carries its chemical energy.
function characteristicMatrices(physics, u)
  N = Oblique.nVars(physics)
  b = Oblique.characteristicBasis(physics, u, Oblique.primitives(physics, u))
  e(j) = Oblique.SmallVec(ntuple(k -> k == j ? 1.0 : 0.0, N))
  R  = hcat([collect(Oblique.fromCharacteristic(b, e(j))) for j = 1:N]...)
  Lm = hcat([collect(Oblique.toCharacteristic(b, e(j))) for j = 1:N]...)
  return b, R, Lm
end

function fluxJacobian(physics, u)
  N = Oblique.nVars(physics)
  flux(q) = (s = Oblique.SmallVec(Tuple(q)); collect(Oblique.physicalFlux(physics, s, Oblique.primitives(physics, s))))
  A = zeros(N, N)
  for j = 1:N
    h = 1e-6 * max(abs(u[j]), 1.0)
    qp, qm = collect(u), collect(u)
    qp[j] += h
    qm[j] -= h
    A[:, j] = (flux(qp) - flux(qm)) / (2h)
  end
  return A
end

@asfunction @testset "Characteristic projection: the flow's eigenvectors" begin
  ideal = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
  reac  = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Cp_b = 1300.0, gamma_b = 1.25, Q = 2.0e6)
  cases = ((Oblique.Euler(dim = 1, thermo = ideal), [120.0], Float64[]),
           (Oblique.Euler(dim = 2, thermo = ideal), [120.0, -40.0], Float64[]),
           (Oblique.Euler(dim = 3, thermo = ideal, passiveScalars = 2), [120.0, -40.0, 15.0], [0.3, 0.8]),
           (Oblique.Euler(dim = 1, thermo = reac, nScalars = 1), [80.0], [0.4]),
           (Oblique.Euler(dim = 3, thermo = reac, nScalars = 1, passiveScalars = 1), [80.0, 30.0, -20.0], [0.4, 0.7]))
  for (physics, vel, S) in cases
    @testset "$(Oblique.stableName(physics))" begin
      L = Oblique.layout(physics)
      U = zeros(1, Oblique.nVars(physics))
      Oblique.setConservedFromPrimitive!(physics, U, 1, 1.3, vel, 900.0, S)
      u = Oblique.SmallVec(Tuple(U[1, :]))
      v = Oblique.primitives(physics, u)
      b, R, Lm = characteristicMatrices(physics, u)
      # each entry of the products to round-off of the terms it sums
      @test all(abs.(Lm * R - I) .<= 1e-13 .* (abs.(Lm) * abs.(R)))
      @test all(abs.(R * Lm - I) .<= 1e-13 .* (abs.(R) * abs.(Lm)))
      A = fluxJacobian(physics, u)
      lam = fill(v[L.iu[1]], Oblique.nVars(physics))
      lam[L.irhou[1]], lam[L.irhoEt] = v[L.iu[1]] - b.c, v[L.iu[1]] + b.c
      @test all(maximum(abs, A * R[:, j] - lam[j] * R[:, j]) <= 1e-6 * maximum(abs, A * R[:, j])
                for j = 1:size(R, 2))
      Y = Oblique.SmallVec(ntuple(k -> v[L.iY[k]], length(L.iY)))
      @test b.c ≈ Oblique.soundSpeed(physics.thermo; rho = u[L.irho], p = v[L.iP], T = v[L.iT], Y = Y) rtol = 1e-14
    end
  end
end

# On Sod's and Lax's tubes the projection takes out the oscillations a
# component-wise WENO leaves at the contact and behind the shock: the total
# variation of the density and the velocity beyond the exact solution's at 200
# cells is under a third of the component-wise one's in the conserved variables
# and under the primitive one's (Lax's density 7.1e-3 against 6.4e-2 and 3.9e-2,
# its velocity 6.2e-2 against 0.34 and 0.12), at an L1 error within a fifth of
# either's.
function characteristicTube(reconstruction, vars, WL, WR, tEnd, N)
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  grid    = Oblique.CartesianGrid([N], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = vars)
  integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    W = Oblique.cellCentroid(grid, c)[1] < 0.5 ? WL : WR
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, W[1], [W[2]], W[3] / (W[1] * TUBE_GAS.R), Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  cells = Oblique.ownedCells(grid)
  x = [Oblique.cellCentroid(grid, c)[1] for c in cells]
  rhoE, uE, _ = exactRiemann(WL, WR, TUBE_GAS.gamma, x, 0.5, tEnd)
  rho, u = integ.U[cells, 1], integ.V[cells, Oblique.layout(physics).iu[1]]
  tv(a) = sum(abs, diff(a))
  return sum(abs, rho - rhoE) / N, tv(rho) - tv(rhoE), tv(u) - tv(uE)
end

@asfunction @testset "Characteristic projection: the oscillations on the tubes" begin
  tubes = (("Sod", (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2),
           ("Lax", (0.445, 0.698, 3.528), (0.5, 0.0, 0.571), 0.14))
  for (name, WL, WR, tEnd) in tubes
    @testset "$name" begin
      ch = characteristicTube(Oblique.WENOZ(projection = Oblique.Characteristic()), Oblique.ConservedVars(), WL, WR, tEnd, 200)
      co = characteristicTube(Oblique.WENOZ(), Oblique.ConservedVars(), WL, WR, tEnd, 200)
      pr = characteristicTube(Oblique.WENOZ(), Oblique.PrimitiveVars(), WL, WR, tEnd, 200)
      @test ch[2] < co[2] / 3 && ch[3] < co[3] / 3
      @test ch[2] < pr[2] && ch[3] < pr[3]
      @test ch[1] < 1.2 * min(co[1], pr[1])
    end
  end
end

# Gresho's vortex at Mach 0.01 under HLLC-LM, whose acoustic dissipation falls
# with the Mach number: component by component a WENO leaves the pressure's
# grid-scale modes undamped, and its error grows to 15 and 19 rho u^2 in the
# primitive and the conserved variables by t = 0.025 on 32^2; projected on the
# characteristics it stays below 1 (0.64) and falls after.
function greshoError(reconstruction, vars; M = 0.01, N = 32, tEnd = 0.025)
  physics = Oblique.Euler(dim = 2, thermo = TUBE_GAS)
  space   = Oblique.FiniteVolume(flux = Oblique.HLLCLMFlux(), reconstruction = reconstruction,
                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = vars)
  problem = Oblique.Problem(physics, space)
  grid    = wenoPeriodicBox([N, N], [1.0, 1.0], problem, Oblique.SSPRK3())
  integ   = testRun(problem, Oblique.SSPRK3(), grid; cfl = 0.6, endPolicy = Oblique.LandOnEnd())
  speed(r) = r < 0.2 ? 5r : r < 0.4 ? 2 - 5r : 0.0
  p0 = 1 / (TUBE_GAS.gamma * M^2)
  pressure(r) = r < 0.2 ? p0 + 12.5r^2 : r < 0.4 ? p0 + 12.5r^2 + 4 - 20r + 4log(5r) : p0 - 2 + 4log(2)
  radius(c) = sqrt(sum(abs2, Oblique.cellCentroid(grid, c) .- 0.5))
  for c = 1:grid.nCells
    x, r = Oblique.cellCentroid(grid, c) .- 0.5, radius(c)
    vel = r > 0 ? [-speed(r) * x[2] / r, speed(r) * x[1] / r] : [0.0, 0.0]
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, vel, pressure(r) / TUBE_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  iP = Oblique.layout(physics).iP
  return maximum(abs(integ.V[c, iP] - pressure(radius(c))) for c in Oblique.ownedCells(grid))
end

@asfunction @testset "Characteristic projection: Gresho's vortex at Mach 0.01 under HLLC-LM" begin
  @test greshoError(Oblique.WENOZ(projection = Oblique.Characteristic()), Oblique.ConservedVars()) < 1
  @test greshoError(Oblique.WENOZ(), Oblique.PrimitiveVars()) > 10
end

# Burgers' equation states no eigenvectors and runs component by component bit
# for bit. A uniform state's residual is exactly zero, its corrections being
# zero before they are taken back; the blast keeps its mirror symmetry and is
# decomposed bit for bit; every loop body is admissible and widens nothing in
# 'Float32'. The projection in the primitive variables is refused by name.
@asfunction @testset "Characteristic projection: symmetry, decomposition and admissibility" begin
  characteristic = Oblique.WENOZ(projection = Oblique.Characteristic())
  @test wenoBurgers(characteristic, 32) == wenoBurgers(Oblique.WENOZ(), 32)

  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  box() = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
  blast(g, exec = Oblique.SerialExec(); T = Float64) =
    wenoBlast(g, exec; T = T, reconstruction = characteristic, vars = Oblique.ConservedVars())
  uniform = blast(box())
  for c = 1:uniform.grid.nCells
    Oblique.setConservedFromPrimitive!(physics, uniform.U, c, 1.3, [0.0, 0.0], 2.0e5 / (1.3 * TEST_GAS.R),
                                   Float64[])
  end
  Oblique.sync!(uniform)
  F = zeros(size(uniform.U))
  Oblique.rhs!(F, nothing, uniform.U, uniform.V, 0.0, 1.0e-6, uniform.problem, uniform.grid,
           uniform.data.ws, Oblique.SerialExec(); fresh = true)
  @test all(F[c, k] == 0.0 for c in Oblique.ownedCells(uniform.grid) for k = 1:4)

  integ = blast(box())
  Oblique.sync!(integ)
  for _ = 1:30; Oblique.step!(integ); end
  g = integ.grid
  mirror(c) = Oblique.indexOfIJK(g.S_N, reverse(collect(Oblique.ijkOfIndex(g.S_N, c))))
  @test maximum(abs(integ.U[c, 1] - integ.U[mirror(c), 1]) for c in Oblique.ownedCells(g)) <= 1e-13
  @test minimum(integ.V[Oblique.ownedCells(g), Oblique.layout(physics).iP]) > 0
  ref = Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c in Oblique.ownedCells(g))
  dec = Oblique.CartesianDecomposition([24, 24], [0.0, 0.0], [1.0, 1.0]; nRanks = 2, procs = (2, 1), haloDepth = 3)
  grids, world = Oblique.loopbackGrids(dec)
  integs = [blast(gg) for gg in grids]
  Oblique.lockstep(world) do r
    Oblique.sync!(integs[r])
    for _ = 1:30; Oblique.step!(integs[r]); end
  end
  @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)] for r = 1:2 for c in Oblique.ownedCells(grids[r]))

  results = Dict{DataType,Vector{Float64}}()
  for T in (Float64, Float32)
    checked = Oblique.CheckedExec()
    run = blast(box(), checked; T = T)
    Oblique.sync!(run)
    for _ = 1:5; Oblique.step!(run); end
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
    results[T] = Float64.(vec(run.U[Oblique.ownedCells(run.grid), 1]))
  end
  @test maximum(abs, results[Float32] .- results[Float64]) <= 1e-5 * maximum(abs, results[Float64])

  primitive = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = characteristic,
                                                    reconstructVars = Oblique.PrimitiveVars(),
                                                    gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  walled = box()
  for s in keys(walled.boundaryGroup); Oblique.setBC!(walled, s, Oblique.SlipWall()); end
  refusal = try testRun(primitive, Oblique.SSPRK3(), walled); "" catch e sprint(showerror, e) end
  @test occursin("conserved variables", refusal)
end

# ---------------------------------------------------------------------------
# The positivity limiter. A tube under WENO-Z and HLLC, the limiter on or
# off: whether it ran to the end, its smallest density and pressure, its state.
function positivityTube(reconstruction, vars, positivity, WL, WR, tEnd, N)
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  grid    = Oblique.CartesianGrid([N], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction, positivity = positivity,
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = vars)
  integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    W = Oblique.cellCentroid(grid, c)[1] < 0.5 ? WL : WR
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, W[1], [W[2]], W[3] / (W[1] * TUBE_GAS.R), Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  cells = Oblique.ownedCells(grid)
  return minimum(integ.U[cells, 1]), minimum(integ.V[cells, Oblique.layout(physics).iP]), integ.U[cells, :]
end

# Toro's 123 tube and two streams parting at four and eight times the sound
# speed, the last opening a vacuum: WENO-Z in the conserved variables, on the
# characteristics and component by component, takes a cell to a negative
# pressure on each (the characteristic projection on all three, at 0.006 to
# 0.08 of the run), and with the limiter runs to the end with every density and
# pressure positive, down to 1e-20 in the vacuum.
@asfunction @testset "Positivity limiter: the tubes near a vacuum" begin
  c0 = sqrt(TUBE_GAS.gamma * 0.4)
  tubes = (("Toro's 123", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15),
           ("4c", (1.0, -4c0, 0.4), (1.0, 4c0, 0.4), 0.1),
           ("8c", (1.0, -8c0, 0.4), (1.0, 8c0, 0.4), 0.1))
  for (name, WL, WR, tEnd) in tubes
    @testset "$name" begin
      for weno in (Oblique.WENOZ(projection = Oblique.Characteristic()), Oblique.WENOZ())
        rho, p, _ = positivityTube(weno, Oblique.ConservedVars(), Oblique.PositivityLimiter(), WL, WR, tEnd, 200)
        @test rho > 0 && p > 0
      end
    end
  end
end

# Where no cell's share would lose its density or pressure the limiter leaves
# every face flux as it was: a density wave and Sod's and Lax's tubes are bit
# for bit what they are without it.
@asfunction @testset "Positivity limiter: untouched where nothing goes negative" begin
  for (WL, WR, tEnd) in (((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2), ((0.445, 0.698, 3.528), (0.5, 0.0, 0.571), 0.14))
    weno = Oblique.WENOZ(projection = Oblique.Characteristic())
    _, _, a = positivityTube(weno, Oblique.ConservedVars(), Oblique.NoPositivityLimit(), WL, WR, tEnd, 200)
    _, _, b = positivityTube(weno, Oblique.ConservedVars(), Oblique.PositivityLimiter(), WL, WR, tEnd, 200)
    @test a == b
  end
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  wave = map((Oblique.NoPositivityLimit(), Oblique.PositivityLimiter())) do positivity
    problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.WENOZ(),
                                                    positivity = positivity,
                                                    gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
    g = wenoPeriodicBox([64], [1.0], problem, Oblique.SSPRK3())
    integ = testRun(problem, Oblique.SSPRK3(), g; cfl = 0.1, endPolicy = Oblique.LandOnEnd())
    for c = 1:g.nCells
      rho = 1.0 + 0.2 * sin(2pi * Oblique.cellCentroid(g, c)[1])
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [1.0], 1.0 / (rho * TUBE_GAS.R), Float64[])
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.5)
    integ.U[Oblique.ownedCells(g), :]
  end
  @test wave[1] == wave[2]
end

# A corrector evaluated at a predictor's state updates the step's start, and
# the limiter reads that state and its first-order flux ('base'): limited
# against the predictor's cells instead, MUSCL-Hancock and the midpoint rule
# took a cell to a negative pressure in 31 of 72 combinations of streams,
# limiters, fluxes and variables, in one to 180 steps, nine of these twelve.
# Unlimited linear reconstruction in the conserved variables, under Roe's flux,
# which fails at 2c alone, HLLC and SLAU2, keeps every density and pressure
# positive.
@asfunction @testset "Positivity limiter: the MUSCL schemes' correctors" begin
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  c0 = sqrt(TUBE_GAS.gamma * 0.4)
  for scheme in (Oblique.MUSCLHancock(), Oblique.MUSCLMidpoint()), flux in (Oblique.RoeFlux(), Oblique.HLLCFlux(), Oblique.SLAU2Flux()),
      k in (4, 8)
    grid = Oblique.CartesianGrid([200], [0.0], [1.0])
    Oblique.setBC!(grid, :left, Oblique.Zerograd())
    Oblique.setBC!(grid, :right, Oblique.Zerograd())
    space = Oblique.FiniteVolume(flux = flux, reconstruction = Oblique.Unlimited(), positivity = Oblique.PositivityLimiter(),
                             gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
    integ = testRun(Oblique.Problem(physics, space), scheme, grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)[1]
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [x < 0.5 ? -k * c0 : k * c0], 0.4 / TUBE_GAS.R,
                                     Float64[])
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 0.1)
    cells = Oblique.ownedCells(grid)
    @test minimum(integ.U[cells, 1]) > 0 && minimum(integ.V[cells, Oblique.layout(physics).iP]) > 0
  end
end

# Gas streaming out of a walled box's centre at four times its sound speed,
# which opens a vacuum there: on the box under WENO-Z on the characteristics
# and on a tree under Barth and Jespersen's MUSCL in the conserved variables,
# each of which takes a cell to a negative pressure within ten steps alone,
# the limiter keeps every density and pressure positive and the mass to
# round-off; decomposed it is serial bit for bit; every loop body is
# admissible and widens nothing in 'Float32'. Its halo is two cells, and
# Burgers' equation, which states no density or pressure, and 'Richtmyer',
# which limits no face flux, refuse it by name.
function positivityRun(g, reconstruction, scheme, exec = Oblique.SerialExec(); T = Float64)
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                                                  positivity = Oblique.PositivityLimiter(),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces), T = T), exec = exec,
                   control = Oblique.StepControl(cfl = 0.4))
  radialStreams!(integ; speed = 4.0)
  return integ
end

@asfunction @testset "Positivity limiter: conservation, decomposition and admissibility" begin
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  L = Oblique.layout(physics)
  box()  = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5,
                          refine = (x, l) -> sum(abs2, x .- 0.5) < 0.2^2)
  weno = Oblique.WENOZ(projection = Oblique.Characteristic())
  for (name, gridOf, reconstruction, scheme, cut) in
      (("box, WENO-Z", box, weno, Oblique.SSPRK3(), (2, 1)),
       ("tree, Barth and Jespersen", tree, Oblique.BarthJespersen(), Oblique.MUSCLHancock(), nothing))
    @testset "$name" begin
      integ = positivityRun(gridOf(), reconstruction, scheme)
      g = integ.grid
      own = Oblique.ownedCells(g)
      mass() = sum(integ.U[c, L.irho] * Oblique.cellVolume(g, c) for c in own)
      m0 = mass()
      Oblique.sync!(integ)
      for _ = 1:30; Oblique.step!(integ); end
      Oblique.sync!(integ)
      @test minimum(integ.U[own, L.irho]) > 0 && minimum(integ.V[own, L.iP]) > 0
      @test abs(mass() - m0) <= 1e-13 * m0
      ref = Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c in own)

      grids, world = cut === nothing ?
        Oblique.loopbackOctreeGrids(gridOf(), Oblique.mortonPartition(gridOf(), 2); haloDepth = 2) :
        Oblique.loopbackGrids(Oblique.CartesianDecomposition([24, 24], [0.0, 0.0], [1.0, 1.0]; nRanks = 2, procs = cut,
                                                     haloDepth = 3))
      integs = [positivityRun(gg, reconstruction, scheme) for gg in grids]
      Oblique.lockstep(world) do r
        Oblique.sync!(integs[r])
        for _ = 1:30; Oblique.step!(integs[r]); end
      end
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)] for r = 1:2 for c in Oblique.ownedCells(grids[r]))
    end
  end

  for T in (Float64, Float32)
    checked = Oblique.CheckedExec()
    run = positivityRun(box(), weno, Oblique.SSPRK3(), checked; T = T)
    Oblique.sync!(run)
    for _ = 1:5; Oblique.step!(run); end
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
    @test minimum(run.U[Oblique.ownedCells(run.grid), L.irho]) > 0
  end

  limited(physics, flux, reconstruction) =
    Oblique.Problem(physics, Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction,
                                          positivity = Oblique.PositivityLimiter(),
                                          gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  @test Oblique.haloDepth(limited(physics, Oblique.HLLCFlux(), Oblique.Minmod()), Oblique.EulerExplicit()) == 2
  refusal(f) = try f(); "" catch e sprint(showerror, e) end
  line = Oblique.CartesianGrid([20], [0.0], [1.0])
  for s in keys(line.boundaryGroup); Oblique.setBC!(line, s, Oblique.Zerograd()); end
  @test occursin("density and pressure",
                 refusal(() -> testRun(limited(Oblique.Burgers(direction = [1.0]), Oblique.GodunovFlux(), Oblique.Minmod()),
                                       Oblique.SSPRK3(), line)))
  for s in keys(line.boundaryGroup); Oblique.setBC!(line, s, Oblique.SlipWall()); end
  @test occursin("Richtmyer", refusal(() -> testRun(limited(Oblique.Euler(dim = 1, thermo = TEST_GAS), Oblique.LaxFlux(),
                                                            Oblique.Minmod()), Oblique.Richtmyer(), line)))
end

# ---------------------------------------------------------------------------
# TENO and the sensor-switched hybrid. TENO keeps a candidate at its
# linear weight or drops it: on a smooth stencil it is the linear fifth-order
# scheme, bit for bit, and across a step it keeps only the candidate that does
# not cross it. It is fifth order in 1D on the density wave and on Burgers'
# equation before its shock.
@asfunction @testset "TENO: the linear scheme where resolved, fifth order in 1D" begin
  teno = Oblique.TENO()
  vm2, vm1, v0, v1, v2 = 1.0, 1.1, 1.25, 1.45, 1.7
  e0 = (2 * (vm2 - vm1) + 5 * (v0 - vm1)) / 6
  e1 = ((v0 - vm1) + 2 * (v1 - v0)) / 6
  e2 = (4 * (v1 - v0) - (v2 - v1)) / 6
  @test Oblique.wenoCorrection(teno, vm2, vm1, v0, v1, v2, true, true, true) ==
        ((0.1 * e0 + 0.3 * e2) + 0.6 * e1) / ((0.1 + 0.3) + 0.6)
  # a step between the cell and the one ahead: only the candidate behind is kept
  s0 = (2 * (1.0 - 1.0) + 5 * (1.0 - 1.0)) / 6
  @test Oblique.wenoCorrection(teno, 1.0, 1.0, 1.0, 2.0, 2.0, true, true, true) ≈ s0 atol = 1e-15
  @test_throws ErrorException Oblique.TENO(cutoff = 0.5)

  a, b = wenoWaveError(teno, 32), wenoWaveError(teno, 64)
  @test log2(a / b) >= 4.8
  restrict(u) = [(u[2i - 1] + u[2i]) / 2 for i = 1:length(u) ÷ 2]
  u = [wenoBurgers(teno, N) for N in (32, 64, 128)]
  d = [sum(abs, u[i] .- restrict(u[i + 1])) / length(u[i]) for i = 1:2]
  @test log2(d[1] / d[2]) >= 4.7
end

# Shu and Osher's shock-entropy wave at 400 cells against WENO-Z on 3200, both on
# the characteristics: TENO's error is a fifth below WENO-Z's (1.32e-2 against
# 1.64e-2), its candidates dropped only where the shock is.
function characteristicShuOsher(space, N)
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  grid    = Oblique.CartesianGrid([N], [0.0], [1.0])
  Oblique.setBC!(grid, :left, Oblique.Zerograd())
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    rho, u, p = x < 0.1 ? (3.857143, 2.629369, 10.33333) : (1 + 0.2 * sin(5 * (10x - 5)), 0.0, 1.0)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [u], p / (rho * TUBE_GAS.R), Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 0.18)
  return integ.U[Oblique.ownedCells(grid), 1]
end

@asfunction @testset "TENO: Shu and Osher's shock-entropy wave" begin
  space(r) = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = r,
                              gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  ref = characteristicShuOsher(space(Oblique.WENOZ(projection = Oblique.Characteristic())), 3200)
  coarse(u) = (k = 3200 ÷ length(u); [sum(ref[(i - 1) * k + 1 : i * k]) / k for i = 1:length(u)])
  err(u) = sum(abs, u .- coarse(u)) / length(u)
  @test err(characteristicShuOsher(space(Oblique.TENO(projection = Oblique.Characteristic())), 400)) <
        0.9 * err(characteristicShuOsher(space(Oblique.WENOZ(projection = Oblique.Characteristic())), 400))
end

# Ducros' sensor reads the velocity gradient: a compression gives 1 to within its
# floor, a rotation, an expansion and a uniform flow 0. TENO's passes a smooth
# line and not one with a step, and a cell whose line meets a wall within two
# cells; it reads the box's lines, and another mesh refuses it.
@asfunction @testset "Hybrid: the sensors" begin
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  L = Oblique.layout(physics)
  U = zeros(1, Oblique.nVars(physics))
  Oblique.setConservedFromPrimitive!(physics, U, 1, 1.0, [0.0, 0.0], 300.0, Float64[])
  u = Oblique.SmallVec(Tuple(U[1, :]))
  v = Oblique.primitives(physics, u)
  sensor(g) = Oblique.ducrosValue(physics, reshape(g, 1, 2, 2), 1, u, v, 0.01, Val(2))
  rate = 1.0e4
  @test sensor([-rate 0.0; 0.0 -rate]) > 0.9999
  @test sensor([0.0 -rate; rate 0.0]) == 0.0
  @test sensor([rate 0.0; 0.0 rate]) == 0.0
  @test sensor(zeros(2, 2)) == 0.0
  @test_throws ErrorException Oblique.Ducros(threshold = 1.0)

  line = Oblique.CartesianGrid([12], [0.0], [1.0])
  view1 = Oblique.gridView(line)
  tube = Oblique.Euler(dim = 1, thermo = TEST_GAS)
  W = zeros(line.nCells, 3)
  passes(f) = Oblique.sensorPasses(Oblique.TENOSensor(), nothing, view1, f, Oblique.LCell(view1, f), Oblique.RCell(view1, f), W, tube)
  for c = 1:line.nCells
    x = Oblique.cellCentroid(line, c)[1]
    Oblique.setConservedFromPrimitive!(tube, W, c, 1.0 + 0.1 * sin(2pi * x), [10.0], 300.0, Float64[])
  end
  middle = [f for f = 1:line.nFaces if 0.4 < Oblique.faceCentroid(line, f)[1] < 0.6]
   all(passes, middle)
  for c = 1:line.nCells
    x = Oblique.cellCentroid(line, c)[1]
    Oblique.setConservedFromPrimitive!(tube, W, c, x < 0.5 ? 1.0 : 0.125, [10.0], 300.0, Float64[])
  end
   !any(passes, middle)
   !passes(1) && !passes(2)
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
  for s in keys(tree.boundaryGroup); Oblique.setBC!(tree, s, Oblique.SlipWall()); end
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                                                  hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux(),
                                                                      sensor = (Oblique.Ducros(), Oblique.TENOSensor())),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  refusal = try testRun(problem, Oblique.SSPRK3(), tree); "" catch e sprint(showerror, e) end
  @test occursin("TENOSensor", refusal)
end

# A hybrid of KEEP's flux and TENO under HLLC: where the sensor passes every face,
# the inviscid Taylor-Green vortex at Mach 0.1, it is KEEP's run on the cells'
# own states bit for bit; with shocks, the blast keeps its mirror symmetry and
# its pressure positive and is decomposed bit for bit, under Ducros' sensor
# alone and with TENO's; every loop body is
# admissible and widens nothing in 'Float32'. A physics with no velocity, a
# central flux that cannot serve the physics, and 'Richtmyer' refuse it.
function hybridSpace(; reconstruction = Oblique.TENO(projection = Oblique.Characteristic()),
                       hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux()))
  return Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction, hybrid = hybrid,
                          gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
end

function taylorGreen2D(space, N; steps = 20, M = 0.1)
  physics = Oblique.Euler(dim = 2, thermo = TUBE_GAS)
  problem = Oblique.Problem(physics, space)
  g = wenoPeriodicBox([N, N], [2pi, 2pi], problem, Oblique.SSPRK3())
  integ = testRun(problem, Oblique.SSPRK3(), g; cfl = 0.4)
  p0 = 1 / (TUBE_GAS.gamma * M^2)
  for c = 1:g.nCells
    x, y = Oblique.cellCentroid(g, c)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [sin(x) * cos(y), -cos(x) * sin(y)],
                                   (p0 + (cos(2x) + cos(2y)) / 4) / TUBE_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:steps; Oblique.step!(integ); end
  return integ.U[Oblique.ownedCells(g), :]
end

@asfunction @testset "Hybrid: the central flux where resolved, symmetry and decomposition" begin
  central = Oblique.FiniteVolume(flux = Oblique.KEEPFlux(), reconstruction = Oblique.CellStates(),
                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  @test taylorGreen2D(hybridSpace(), 24) == taylorGreen2D(central, 24)

  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  L = Oblique.layout(physics)
  box() = Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0])
  blast(g, exec = Oblique.SerialExec(); T = Float64, sensor = Oblique.Ducros()) = begin
    problem = Oblique.Problem(physics, hybridSpace(hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux(), sensor = sensor)))
    for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
    integ = Oblique.init(problem, Oblique.SSPRK3(), g; ws = Oblique.Workspace(200 * g.nCells, T = T), exec = exec,
                     control = Oblique.StepControl(cfl = 0.4))
    for c = 1:g.nCells
      p = sum(abs2, Oblique.cellCentroid(g, c) .- 0.5) < 0.15^2 ? 1.0e6 : 1.0e5
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [0.0, 0.0], p / TEST_GAS.R, Float64[])
    end
    integ
  end
  for sensor in (Oblique.Ducros(), (Oblique.Ducros(), Oblique.TENOSensor()))
    integ = blast(box(); sensor = sensor)
    Oblique.sync!(integ)
    for _ = 1:30; Oblique.step!(integ); end
    g = integ.grid
    mirror(c) = Oblique.indexOfIJK(g.S_N, reverse(collect(Oblique.ijkOfIndex(g.S_N, c))))
    @test maximum(abs(integ.U[c, 1] - integ.U[mirror(c), 1]) for c in Oblique.ownedCells(g)) <= 1e-13
    @test minimum(integ.V[Oblique.ownedCells(g), L.iP]) > 0
    ref = Dict(Oblique.globalCellId(g, c) => integ.U[c, :] for c in Oblique.ownedCells(g))
    dec = Oblique.CartesianDecomposition([24, 24], [0.0, 0.0], [1.0, 1.0]; nRanks = 2, procs = (2, 1), haloDepth = 3)
    grids, world = Oblique.loopbackGrids(dec)
    integs = [blast(gg; sensor = sensor) for gg in grids]
    Oblique.lockstep(world) do r
      Oblique.sync!(integs[r])
      for _ = 1:30; Oblique.step!(integs[r]); end
    end
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)] for r = 1:2 for c in Oblique.ownedCells(grids[r]))
  end

  for T in (Float64, Float32)
    checked = Oblique.CheckedExec()
    run = blast(box(), checked; T = T, sensor = (Oblique.Ducros(), Oblique.TENOSensor()))
    Oblique.sync!(run)
    for _ = 1:5; Oblique.step!(run); end
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end

  minmod = Oblique.Problem(physics, hybridSpace(reconstruction = Oblique.Minmod()))
  @test Oblique.haloDepth(minmod, Oblique.EulerExplicit()) == 2
  refusal(f) = try f(); "" catch e sprint(showerror, e) end
  line = Oblique.CartesianGrid([20], [0.0], [1.0])
  for s in keys(line.boundaryGroup); Oblique.setBC!(line, s, Oblique.Zerograd()); end
  burgers = Oblique.Problem(Oblique.Burgers(direction = [1.0]),
                        Oblique.FiniteVolume(flux = Oblique.GodunovFlux(), reconstruction = Oblique.Minmod(),
                                         hybrid = Oblique.Hybrid(central = Oblique.RusanovFlux()),
                                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  @test occursin("velocity", refusal(() -> testRun(burgers, Oblique.SSPRK3(), line)))
  reacting = Oblique.Problem(Oblique.Euler(dim = 1, thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6),
                                   nScalars = 1),
                         Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.Minmod(),
                                          hybrid = Oblique.Hybrid(central = Oblique.RanochaFlux()),
                                          gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  for s in keys(line.boundaryGroup); Oblique.setBC!(line, s, Oblique.SlipWall()); end
  @test occursin("Ranocha", refusal(() -> testRun(reacting, Oblique.SSPRK3(), line)))
  tube = Oblique.Problem(Oblique.Euler(dim = 1, thermo = TEST_GAS),
                     Oblique.FiniteVolume(flux = Oblique.LaxFlux(), reconstruction = Oblique.Minmod(),
                                      hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux()),
                                      gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  @test occursin("Richtmyer", refusal(() -> testRun(tube, Oblique.Richtmyer(), line)))
end

# ---------------------------------------------------------------------------
# The low-storage Runge-Kutta schemes. The order in time on a smooth flow:
# a density wave once across a periodic line under WENO-Z on 64 cells, the mesh
# fixed, against Carpenter and Kennedy's scheme at a sixteenth of the step:
# Williamson's three stages third order and Carpenter and Kennedy's five fourth.
@asfunction @testset "Low-storage Runge-Kutta: the order in time on a smooth flow" begin
  physics = Oblique.Euler(dim = 1, thermo = TUBE_GAS)
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.WENOZ(),
                                                  gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  function wave(scheme, cfl)
    g = wenoPeriodicBox([64], [1.0], problem, scheme)
    integ = testRun(problem, scheme, g; cfl = cfl, endPolicy = Oblique.LandOnEnd())
    for c = 1:g.nCells
      rho = 1.0 + 0.2 * sin(2pi * Oblique.cellCentroid(g, c)[1])
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [1.0], 1.0 / (rho * TUBE_GAS.R), Float64[])
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 1.0)
    return integ.U[Oblique.ownedCells(g), 1]
  end
  reference = wave(Oblique.LSRK4(), 0.025)
  for (scheme, order) in ((Oblique.LSRK3(), 3), (Oblique.LSRK4(), 4))
    e = [maximum(abs, wave(scheme, cfl) - reference) for cfl in (0.4, 0.2)]
    @test abs(log2(e[1] / e[2]) - order) < 0.15
  end
end
