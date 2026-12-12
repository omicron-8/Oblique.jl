# The non-reflecting open boundaries: 'NonReflectingOutlet' and
# 'NonReflectingInlet', each giving the waves that enter the normal derivative
# their amplitude asks for. A uniform stream through both exactly steady; an
# acoustic pulse leaving through each, against 'Outlet' and 'Inlet', and
# through the outlet on a skewed unstructured grid and a refined tree; a tube's
# pressure drawn to its target at the rate the relaxation predicts, and the
# full relaxation 'Outlet'; an inflow's velocity drawn to its target; the
# transverse terms closing the characteristic equation on an exact vortex, and
# a vortex leaving; a flame's pressure waves leaving; decomposed bit for bit
# and its loop bodies admissible.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const NR_GAS = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)
const NR_P0, NR_T0 = 1.0e5, 300.0
const NR_RHO0 = NR_P0 / (NR_GAS.R * NR_T0)
const NR_C0 = sqrt(1.4 * NR_P0 / NR_RHO0)

# A 1D tube on [0, 1] of 'n' cells under MUSCL-Hancock and van Leer's limiter,
# at rest or in a stream 'u0', its pressure 'p0' plus an acoustic pulse of
# 'pulse' Pa at x = 0.5 running toward 'sign' (+1 right, -1 left). Returns the
# run, synced.
function nrTube(left, right; n = 200, u0 = 0.0, p0 = NR_P0, pulse = 0.0, sign = 1,
                boundary = Oblique.FaceBoundary())
  g = Oblique.CartesianGrid([n], [0.0], [1.0])
  Oblique.setBC!(g, :left, left)
  Oblique.setBC!(g, :right, right)
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), boundary = boundary)
  integ = Oblique.init(Oblique.Problem(Oblique.Euler(dim = 1, thermo = NR_GAS), space), Oblique.MUSCLHancock(), g;
                   ws = Oblique.Workspace(200 * g.nCells),
                   control = Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd()))
  for c = 1:g.nCells
    dp  = pulse * exp(-((Oblique.cellCentroid(g, c)[1] - 0.5) / 0.05)^2)
    p   = p0 + dp
    rho = NR_RHO0 * (p / NR_P0)^(1 / 1.4)
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, rho, [u0 + sign * dp / (NR_RHO0 * NR_C0)],
                                   p / (rho * NR_GAS.R), Float64[])
  end
  Oblique.sync!(integ)
  return integ
end

nrMean(integ, col) = (own = Oblique.ownedCells(integ.grid);
                      sum(integ.V[c, col] for c in own) / length(own))
nrWorst(integ, col, value) = maximum(abs(integ.V[c, col] - value) for c in Oblique.ownedCells(integ.grid))

@asfunction @testset "nonReflecting: a uniform stream stays exactly steady" begin
  # Every wave's jump is zero where the state is the targets' and has no
  # gradient, so the ghost is the cell's state: in 1D, and in 2D and 3D at an
  # angle across a box periodic across, whose transverse terms read the
  # periodic images.
  L1 = Oblique.layout(Oblique.Euler(dim = 1, thermo = NR_GAS))
  for boundary in (Oblique.FaceBoundary(), Oblique.CellBoundary())
    integ = nrTube(Oblique.NonReflectingInlet(velocity = [30.0], temperature = NR_T0, length = 1.0),
                   Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0); u0 = 30.0, boundary = boundary)
    U0 = copy(integ.U)
    Oblique.solve!(integ, 0.003)
    @test integ.step > 100
    own = Oblique.ownedCells(integ.grid)
    @test integ.U[own, :] == U0[own, :]
  end

  g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5, 1.0]; periodic = (false, true))
  Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [40.0, 15.0], temperature = NR_T0, length = 1.5))
  Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.5))
  integ = testRun(eulerProblem(2; reconstruction = Oblique.BarthJespersen()), Oblique.MUSCLHancock(), g)
  for c = 1:g.nCells
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, NR_RHO0, [40.0, 15.0], NR_T0, Float64[])
  end
  Oblique.sync!(integ)
  U0 = copy(integ.U)
  for _ = 1:40
    Oblique.step!(integ, Inf)
  end
  own = Oblique.ownedCells(g)
  @test integ.U[own, :] == U0[own, :]

  u3 = [40.0, 15.0, -10.0]
  g = Oblique.CartesianGrid([16, 6, 6], [0.0, 0.0, 0.0], [1.0, 0.375, 0.375]; periodic = (false, true, true))
  Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = u3, temperature = NR_T0, length = 1.0))
  Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0))
  integ = testRun(eulerProblem(3), Oblique.MUSCLHancock(), g)
  for c = 1:g.nCells
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, NR_RHO0, u3, NR_T0, Float64[])
  end
  Oblique.sync!(integ)
  U0 = copy(integ.U)
  for _ = 1:40
    Oblique.step!(integ, Inf)
  end
  own = Oblique.ownedCells(g)
  @test integ.U[own, :] == U0[own, :]
end

@asfunction @testset "nonReflecting: an acoustic pulse leaves" begin
  # A pulse of 100 Pa running out through each condition, under both boundary
  # reconstructions: through 'Outlet' or 'Inlet' nine tenths of it comes back;
  # through the non-reflecting ones a hundredth or two at the default
  # relaxation, and five thousandths of one with none.
  L = Oblique.layout(Oblique.Euler(dim = 1, thermo = NR_GAS))
  wall = Oblique.SlipWall()
  for boundary in (Oblique.FaceBoundary(), Oblique.CellBoundary())
    left(bc) = nrTube(wall, bc; pulse = 100.0, boundary = boundary)
    for (bc, worst) in ((Oblique.Outlet(pressure = NR_P0), (80.0, 100.0)),
                        (Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0), (0.0, 2.0)),
                        (Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0, sigma = 0.0), (0.0, 0.05)))
      integ = left(bc)
      Oblique.solve!(integ, 0.75 / NR_C0)
      @test worst[1] <= nrWorst(integ, L.iP, NR_P0) <= worst[2]
    end
  end
  out = Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0)
  for (bc, worst) in ((Oblique.Inlet(pressure = NR_P0, density = NR_RHO0, velocity = [30.0]), (80.0, 100.0)),
                      (Oblique.NonReflectingInlet(velocity = [30.0], temperature = NR_T0, length = 1.0), (0.0, 3.0)),
                      (Oblique.NonReflectingInlet(velocity = [30.0], temperature = NR_T0, length = 1.0, sigma = 0.0),
                       (0.0, 0.05)))
    integ = nrTube(bc, out; u0 = 30.0, pulse = 100.0, sign = -1)
    Oblique.solve!(integ, 0.75 / (NR_C0 - 30.0))
    @test worst[1] <= nrWorst(integ, L.iP, NR_P0) <= worst[2]
  end
end

# The unit square, or [0, 2] x [0, 1] at the same spacing, 'n' cells a unit: a
# skewed unstructured grid, whose right side's faces lean up to 24 degrees, or
# a tree refined a level along the right side's upper part.
function nrSkewed(n, len)
  nx = n * len
  vc = zeros(nx + 1, n + 1, 2)
  for i = 1:nx+1, j = 1:n+1
    vc[i, j, 1] = (i - 1) / n + (i == 1 ? 0.0 : 0.3 / n * sin(1.7 * j + 0.3 * i))
    vc[i, j, 2] = (j - 1) / n
  end
  return Oblique.UnstructGrid(vc)
end
nrRefinedTree(n, len) = Oblique.OctreeGrid([0.0, 0.0], [len, len]; level = round(Int, log2(n * len)),
                                       maxLevel = round(Int, log2(n * len)) + 1,
                                       refine = (x, l) -> 0.75 < x[1] < 1.0 && 0.4 < x[2] < 1.0)

# A plane pulse of 100 Pa, or a stream 'u0', between 'left' and 'right' on 'g',
# slip walls elsewhere: the pressure at 'tEnd' in the unit square by centroid,
# and the run.
function nrPlane(g, left, right; pulse = 100.0, u0 = 0.0, tEnd = 1.3 / NR_C0)
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.SlipWall())
  end
  Oblique.setBC!(g, :left, left)
  Oblique.setBC!(g, :right, right)
  integ = testRun(eulerProblem(2), Oblique.MUSCLHancock(), g; cfl = 0.5, endPolicy = Oblique.LandOnEnd())
  for c = 1:g.nCells
    dp  = pulse * exp(-((Oblique.cellCentroid(g, c)[1] - 0.5) / 0.1)^2)
    rho = NR_RHO0 * (1 + dp / NR_P0)^(1 / 1.4)
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, rho, [u0 + dp / (NR_RHO0 * NR_C0), 0.0],
                                   (NR_P0 + dp) / (rho * NR_GAS.R), Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  L = Oblique.layout(integ.physics)
  inside(c) = (x = Oblique.cellCentroid(g, c); x[1] < 1 && x[2] < 1)
  return Dict(Tuple(round.(Oblique.cellCentroid(g, c), digits = 12)) => integ.V[c, L.iP]
              for c in Oblique.ownedCells(g) if inside(c)), integ
end

@asfunction @testset "nonReflecting: on a skewed unstructured grid and a refined tree" begin
  # A uniform stream steady to round-off, the transverse terms' gradient over
  # each mesh's own stencil; and a plane pulse leaving, against the same pulse
  # in a domain twice as long on the same cells: a few hundredths of it left
  # where 'Outlet' leaves most of it.
  wall = Oblique.SlipWall()
  out  = Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0)
  for mesh in (nrSkewed, nrRefinedTree)
    _, integ = nrPlane(mesh(32, 1), Oblique.NonReflectingInlet(velocity = [30.0, 0.0], temperature = NR_T0,
                                                         length = 1.0), out;
                       pulse = 0.0, u0 = 30.0, tEnd = 0.5 / NR_C0)
    L = Oblique.layout(integ.physics)
    @test maximum(abs(integ.V[c, L.iu[1]] / 30.0 - 1) + abs(integ.V[c, L.iu[2]] / 30.0)
                  for c in Oblique.ownedCells(integ.grid)) < 1.0e-12
    @test maximum(abs(integ.V[c, L.iP] / NR_P0 - 1) for c in Oblique.ownedCells(integ.grid)) < 1.0e-14
    long, _ = nrPlane(mesh(32, 2), wall, Oblique.NonReflectingOutlet(pressure = NR_P0, length = 2.0))
    gap(bc) = (short = nrPlane(mesh(32, 1), wall, bc)[1];
               maximum(abs(short[k] - long[k]) for k in keys(short) if haskey(long, k)))
    @test gap(Oblique.Outlet(pressure = NR_P0)) > 60.0
    @test gap(out) < 5.0
  end
end

@asfunction @testset "nonReflecting: the pressure is drawn to its target at its rate" begin
  # A closed tube 1% above the outlet's pressure, its length the outlet's: its
  # mean pressure, near uniform when the relaxation is slow, obeys
  # '(L/c) q'' + q' + K q = 0', 'K = sigma c / L', and decays at the slow
  # root, under both boundary reconstructions. Fully relaxed it is 'Outlet''s
  # run, the wave between the wall and the outlet standing.
  L = Oblique.layout(Oblique.Euler(dim = 1, thermo = NR_GAS))
  for boundary in (Oblique.FaceBoundary(), Oblique.CellBoundary()), sigma in (0.05, 0.1)
    integ = nrTube(Oblique.SlipWall(), Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0, sigma = sigma);
                   p0 = 1.01 * NR_P0, boundary = boundary)
    Oblique.solve!(integ, 20 / NR_C0)
    q1 = nrMean(integ, L.iP) - NR_P0
    Oblique.solve!(integ, 30 / NR_C0)
    q2 = nrMean(integ, L.iP) - NR_P0
    rate = log(q1 / q2) / (10 / NR_C0)
    @test isapprox(rate, NR_C0 / 2 * (1 - sqrt(1 - 4sigma)); rtol = 0.01)
  end
  for boundary in (Oblique.FaceBoundary(), Oblique.CellBoundary())
    a = nrTube(Oblique.SlipWall(), Oblique.Outlet(pressure = NR_P0); p0 = 1.01 * NR_P0, boundary = boundary)
    b = nrTube(Oblique.SlipWall(), Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0, sigma = 1.0e6);
               p0 = 1.01 * NR_P0, boundary = boundary)
    Oblique.solve!(a, 5 / NR_C0)
    Oblique.solve!(b, 5 / NR_C0)
    @test a.step == b.step
    @test maximum(abs.(a.U .- b.U) ./ maximum(abs.(a.U); dims = 1)) <= 1.0e-12
  end
end

@asfunction @testset "nonReflecting: an inflow's velocity is drawn to its target" begin
  # A stream started 10% fast between the two conditions comes back to the
  # inlet's velocity, its pressure to the outlet's.
  L = Oblique.layout(Oblique.Euler(dim = 1, thermo = NR_GAS))
  integ = nrTube(Oblique.NonReflectingInlet(velocity = [30.0], temperature = NR_T0, length = 1.0),
                 Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0); u0 = 33.0)
  Oblique.solve!(integ, 5 / NR_C0)
  @test abs(nrMean(integ, L.iu[1]) / 30.0 - 1) > 0.01
  Oblique.solve!(integ, 40 / NR_C0)
  @test abs(nrMean(integ, L.iu[1]) / 30.0 - 1) < 1.0e-3
  @test abs(nrMean(integ, L.iP) - NR_P0) < 20.0
end

@asfunction @testset "nonReflecting: the transverse terms close the characteristic equation" begin
  # On an isentropic vortex convected across the outlet plane, the entering
  # acoustic wave's time derivative, its normal amplitude and the transverse
  # terms 'transverseAcoustic' states sum to zero; and the share Lodato,
  # Domingo & Vervisch take, 'beta' the Mach number, leaves the amplitude
  # within a tenth of the exact one where 'beta = 1' misses it whole.
  gm, U0, e = 1.4, 0.3, 1.0
  function prim(x, y, t)
    d  = (x - 5 - U0 * t, y)
    r2 = d[1]^2 + d[2]^2
    T  = 1 - (gm - 1) * e^2 / (8 * gm * pi^2) * exp(1 - r2)
    du = e / (2pi) * exp((1 - r2) / 2)
    rho = T^(1 / (gm - 1))
    return rho, U0 - du * d[2], du * d[1], rho * T
  end
  frame = Oblique.BasisFrame(Oblique.normalBasis(Oblique.SmallVec(-1.0, 0.0), Val(2)))
  h = 1.0e-5
  closure = worstM = worstLODI = 0.0
  for y in range(-3, 3, length = 13), t in (14.0, 16.7, 19.0)
    rho, u, v, p = prim(10.0, y, t)
    c  = sqrt(gm * p / rho)
    w5(x, yy, tt) = (q = prim(x, yy, tt); q[4] - rho * c * q[2])
    dwdt = (w5(10.0, y, t + h) - w5(10.0, y, t - h)) / 2h
    L5   = (c - u) * (-(w5(10.0 + h, y, t) - w5(10.0 - h, y, t)) / 2h)
    g(k) = Oblique.SmallVec((prim(10.0 + h, y, t)[k] - prim(10.0 - h, y, t)[k]) / 2h,
                        (prim(10.0, y + h, t)[k] - prim(10.0, y - h, t)[k]) / 2h)
    T5 = Oblique.transverseAcoustic(frame, Oblique.toFrame(frame, Oblique.SmallVec(u, v)), rho, c, (g(2), g(3), g(4)))
    scale = max(abs(dwdt), abs(T5), abs(L5))
    closure   = max(closure, abs(dwdt + L5 + T5) / scale)
    worstM    = max(worstM, abs(L5 + (1 - u / c) * T5) / scale)
    worstLODI = max(worstLODI, abs(L5) / scale)
  end
  @test closure < 1.0e-6
  @test worstM < 0.15 && worstLODI > 0.5
end

# The vortex above leaving a box 10 long through 'right', periodic across,
# 'n' cells a side of 10: its pressure at each of 'times', by cell position.
function nrVortex(right, len, times; n = 48, boundary = Oblique.FaceBoundary())
  gm, U0, e = 1.4, 0.3, 1.0
  gas = Oblique.IdealGas(Cp = gm / (gm - 1), gamma = gm)
  nx  = round(Int, n * len / 10)
  g   = Oblique.CartesianGrid([nx, n], [0.0, -5.0], [len, 5.0]; periodic = (false, true))
  Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [U0, 0.0], temperature = 1.0, length = 10.0))
  Oblique.setBC!(g, :right, right)
  space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), boundary = boundary)
  integ = Oblique.init(Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas), space), Oblique.MUSCLHancock(), g;
                   ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces)),
                   control = Oblique.StepControl(cfl = 0.8, endPolicy = Oblique.LandOnEnd()))
  for c = 1:g.nCells
    x  = Oblique.cellCentroid(g, c)
    r2 = (x[1] - 5)^2 + x[2]^2
    T  = 1 - (gm - 1) * e^2 / (8 * gm * pi^2) * exp(1 - r2)
    du = e / (2pi) * exp((1 - r2) / 2)
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, T^(1 / (gm - 1)),
                                   [U0 - du * x[2], du * (x[1] - 5)], T, Float64[])
  end
  Oblique.sync!(integ)
  L, h = Oblique.layout(integ.physics), 10.0 / n
  return map(times) do t
    Oblique.solve!(integ, t)
    P = zeros(nx, n)
    for c in Oblique.ownedCells(g)
      x = Oblique.cellCentroid(g, c)
      P[floor(Int, x[1] / h) + 1, floor(Int, (x[2] + 5) / h) + 1] = integ.V[c, L.iP]
    end
    P
  end
end

# The vortex's pressure depth, and the rms over the short box of its pressure's
# difference from the long box's, in that depth.
const NR_VORTEX_DEPTH = 1 - (1 - 0.4 / (8 * 1.4 * pi^2) * exp(1))^(1.4 / 0.4)
nrGap(short, long) = sqrt(sum(abs2, short .- long[1:size(short, 1), :]) / length(short)) / NR_VORTEX_DEPTH

@asfunction @testset "nonReflecting: a vortex leaves" begin
  # Against the same vortex on a box four times as long: as it approaches the
  # outlet, the transverse terms' share (beta the Mach number) leaves less
  # behind than 'Outlet' does and a third of what Poinsot and Lele's LODI
  # (beta = 1) does, and as it leaves, under half of LODI's.
  times = (14.0, 19.7)
  long  = nrVortex(Oblique.NonReflectingOutlet(pressure = 1.0, length = 40.0), 40.0, times)
  gaps(bc) = [nrGap(s, l) for (s, l) in zip(nrVortex(bc, 10.0, times), long)]
  outlet = gaps(Oblique.Outlet(pressure = 1.0))
  lodi   = gaps(Oblique.NonReflectingOutlet(pressure = 1.0, length = 10.0, beta = 1.0))
  mach   = gaps(Oblique.NonReflectingOutlet(pressure = 1.0, length = 10.0))
  @test mach[1] < outlet[1] && mach[1] < lodi[1] / 3
  @test mach[2] < lodi[2] / 2
end

# A premixed reacting gas at rest with viscosity and species diffusion, a
# region 1 cm wide at the centre of a tube 'len' long burnt and hot, the
# flame it lights pushing the gas out of both ends through 'bc', on cells of
# 0.5 mm: its pressure, left to right, at each of 'times'.
function nrFlame(bc, len, times; h = 5.0e-4)
  gas  = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.0e6)
  rho0 = NR_P0 / (Oblique.gasConstant(gas; Y = [0.0]) * NR_T0)
  mu   = 2.5e-3
  physics = Oblique.NavierStokes(dim = 1, thermo = gas, nScalars = 1,
                             source = Oblique.OneStepReaction(A = 1.0e7, Ta = 1.0e4),
                             transport = Oblique.CompositeTransport(
                               Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(mu), Pr = 0.72),
                               Oblique.FickianDiffusion(diffusivity = mu / (rho0 * 0.72))))
  g = Oblique.CartesianGrid([round(Int, len / h)], [-len / 2], [len / 2])
  Oblique.setBC!(g, :left, bc)
  Oblique.setBC!(g, :right, bc)
  space = Oblique.FiniteVolume(flux = Oblique.SLAU2Flux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), faceGradient = Oblique.Corrected())
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), g; ws = Oblique.Workspace(300 * g.nCells),
                   control = Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd()))
  for c = 1:g.nCells
    burnt = abs(Oblique.cellCentroid(g, c)[1]) < 5.0e-3
    Y, T  = burnt ? (1.0, 1300.0) : (0.0, NR_T0)
    rho   = NR_P0 / (Oblique.gasConstant(gas; Y = [Y]) * T)
    Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, rho, [0.0], T, [Y])
  end
  Oblique.sync!(integ)
  L   = Oblique.layout(integ.physics)
  own = sort(Oblique.ownedCells(g); by = c -> Oblique.cellCentroid(g, c)[1])
  return map(times) do t
    Oblique.solve!(integ, t)
    [integ.V[c, L.iP] for c in own]
  end
end

@asfunction @testset "nonReflecting: a flame's pressure waves leave" begin
  # The flame's ignition and expansion send pressure waves out of a tube 0.1 m
  # long; against the same flame in a tube eight times as long, whose ends the
  # waves have not come back from, 'Outlet' keeps them bouncing between its
  # ends and the non-reflecting outlet lets them leave.
  c0    = sqrt(1.4 * NR_P0 / NR_RHO0)
  times = Tuple((2.0:2.0:6.0) .* (0.1 / c0))
  long  = nrFlame(Oblique.NonReflectingOutlet(pressure = NR_P0, length = 0.8), 0.8, times)
  amp   = maximum(maximum(abs.(p .- NR_P0)) for p in long)
  @test amp > 50.0
  off   = (length(long[1]) - 200) ÷ 2
  gap(bc) = [maximum(abs.(s .- l[off + 1 : off + 200])) / amp
             for (s, l) in zip(nrFlame(bc, 0.1, times), long)]
  hard = gap(Oblique.Outlet(pressure = NR_P0))
  soft = gap(Oblique.NonReflectingOutlet(pressure = NR_P0, length = 0.1))
  @test all(soft .< hard ./ 2)
  @test maximum(soft) < 0.3
end

@asfunction @testset "nonReflecting: decomposed bit for bit" begin
  # A vortex leaving a strip periodic across, split along the flow, across it
  # and both: the transverse terms read the cells around a boundary cell, a
  # halo cell's or a periodic image's alike, so every owned cell is the serial
  # run's.
  gm  = 1.4
  gas = Oblique.IdealGas(Cp = gm / (gm - 1), gamma = gm)
  problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = gas),
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  scheme = Oblique.MUSCLHancock()
  N, x0, x1 = [16, 12], [0.0, -3.0], [4.0, 3.0]
  function run(g)
    Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [0.3, 0.0], temperature = 1.0, length = 4.0))
    Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = 1.0, length = 4.0))
    integ = testRun(problem, scheme, g; wsCells = 150, cfl = 0.8)
    for c = 1:g.nCells
      x  = Oblique.cellCentroid(g, c)
      r2 = (x[1] - 3)^2 + x[2]^2
      T  = 1 - 0.4 / (8 * 1.4 * pi^2) * exp(1 - r2)
      du = exp((1 - r2) / 2) / (2pi)
      Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, T^(1 / 0.4),
                                     [0.3 - du * x[2], du * (x[1] - 3)], T, Float64[])
    end
    Oblique.sync!(integ)
    return integ
  end
  serial = run(Oblique.CartesianGrid(N, x0, x1; periodic = (false, true)))
  tS = Oblique.solve!(serial, 3.0)
  @test serial.step > 10
  gs  = serial.grid
  ref = Dict(Oblique.globalCellId(gs, c) => serial.U[c, :] for c in Oblique.ownedCells(gs))
  for (nR, procs) in ((1, (1, 1)), (2, (2, 1)), (2, (1, 2)), (4, (2, 2)))
    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs, periodic = (false, true),
                                     haloDepth = Oblique.haloDepth(problem, scheme))
    grids, world = Oblique.loopbackGrids(dec)
    integs = Vector{Any}(undef, nR)
    times  = zeros(nR)
    Oblique.lockstep(world) do r
      integs[r] = run(grids[r])
      times[r]  = Oblique.solve!(integs[r], 3.0)
    end
    @test all(==(tS), times)
    @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(g, c)]
              for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end
end

@asfunction @testset "nonReflecting: its loop bodies could run on a device" begin
  # The ghost fill and the answer at the faces, the transverse terms' gradient
  # among them, admissible, allocating nothing and widening nothing in Float32,
  # under both boundary reconstructions.
  for boundary in (Oblique.FaceBoundary(), Oblique.CellBoundary())
    checked = Oblique.CheckedExec()
    g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (false, true))
    Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [40.0, 0.0], temperature = NR_T0, length = 1.0))
    Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = NR_P0, length = 1.0))
    integ = Oblique.init(eulerProblem(2; boundary = boundary), Oblique.MUSCLHancock(), g; exec = checked,
                     ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces); T = Float32),
                     control = Oblique.StepControl(cfl = 0.4))
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      p = NR_P0 * (1 + 0.01 * exp(-((x[1] - 0.5)^2 + (x[2] - 0.5)^2) / 0.01))
      Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, NR_RHO0, [40.0, 0.0], p / (NR_RHO0 * NR_GAS.R),
                                     Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:5
      Oblique.step!(integ, Inf)
    end
    @test eltype(integ.U) === Float32
    rep = checked.report
    @test isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

@asfunction @testset "nonReflecting: what it refuses" begin
  @test occursin("target pressure", refusalOf(() -> Oblique.NonReflectingOutlet(pressure = 0.0, length = 1.0)))
  @test occursin("length", refusalOf(() -> Oblique.NonReflectingOutlet(pressure = 1.0, length = -1.0)))
  @test occursin("beta", refusalOf(() -> Oblique.NonReflectingOutlet(pressure = 1.0, length = 1.0, beta = 2.0)))
  @test occursin("temperature", refusalOf(() -> Oblique.NonReflectingInlet(velocity = [1.0], temperature = 0.0,
                                                                        length = 1.0)))
  g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0])
  for s in keys(g.boundaryGroup)
    Oblique.setBC!(g, s, Oblique.NonReflectingInlet(velocity = [1.0], temperature = NR_T0, length = 1.0))
  end
  integ = testRun(eulerProblem(2), Oblique.MUSCLHancock(), g)
  @test occursin("velocity has 1 component", refusalOf(() -> Oblique.sync!(integ)))
end
