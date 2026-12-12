# Thermodynamics and the Euler equations: flux schemes, scheme combinations,
# reacting flow, and the per-cell allocation guards.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
@asfunction @testset "Thermo" begin
  @testset "IdealGas" begin
    th = Oblique.IdealGas(Cp=1010.0, gamma=1.4)
    @test th.Cv ≈ th.Cp/th.gamma
    @test th.R  ≈ th.Cp - th.Cv

    T, rho = 350.0, 1.2
    p = Oblique.pressure(th; rho=rho, T=T)
    @test p ≈ rho*th.R*T
    @test Oblique.temperatureFromE(th; e=Oblique.internalEnergy(th; T=T)) ≈ T
    @test Oblique.temperatureFromH(th; h=Oblique.enthalpy(th; T=T)) ≈ T
    @test Oblique.gammaEff(th; T=T) == th.gamma
    @test Oblique.soundSpeed(th; rho=rho, p=p, T=T, Y=nothing) ≈ sqrt(th.gamma*th.R*T)
    @test Oblique.soundSpeedFromT(th; rho=rho, T=T, Y=nothing) ≈
          Oblique.soundSpeed(th; rho=rho, p=p, T=T, Y=nothing)
    @test Oblique.temperatureFromRhoP(th; rho=rho, p=p, Y=nothing) ≈ T
  end

  @testset "OneStepReacIdealGas" begin
    th = Oblique.OneStepReacIdealGas(Cp_u=1000.0, gamma_u=1.4, Q=1.5e6)
    T, rho = 800.0, 0.9
    for Yv in (0.0, 0.35, 1.0)
      Y = SV(Yv)
      p = Oblique.pressure(th; rho=rho, T=T, Y=Y)
      @test Oblique.temperatureFromE(th; e=Oblique.internalEnergy(th; T=T, Y=Y), Y=Y) ≈ T
      @test Oblique.temperatureFromH(th; h=Oblique.enthalpy(th; T=T, Y=Y), Y=Y) ≈ T
      @test Oblique.soundSpeedFromT(th; rho=rho, T=T, Y=Y) ≈
            Oblique.soundSpeed(th; rho=rho, p=p, T=T, Y=Y)
      @test Oblique.temperatureFromRhoP(th; rho=rho, p=p, Y=Y) ≈ T
      # burnt gas holds less internal energy at the same temperature
      @test Oblique.internalEnergy(th; T=T, Y=SV(1.0)) <
            Oblique.internalEnergy(th; T=T, Y=SV(0.0))
    end
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "No per-cell allocation" begin
  # These guard the hot paths. The bounds are loose on purpose: what matters is
  # that nothing scales with the number of cells or faces.
  grid = Oblique.CartesianGrid([40,20], [0.0,0.0], [2.0,1.0])
  nc, nf = grid.nCells, grid.nFaces

  @test allocOf(() -> (s=0.0; for c=1:nc; s += Oblique.cellCentroid(grid,c)[1]; end; s)) == 0
  @test allocOf(() -> (s=0.0; for f=1:nf; s += Oblique.faceCentroid(grid,f)[1]; end; s)) == 0
  @test allocOf(() -> (s=0;   for c=1:nc; s += Oblique.LCell(grid,c > nf ? nf : c); end; s)) == 0
  act = Oblique.notGhostCells(grid)          # hoisted: findall itself allocates
  @test allocOf(() -> (s=0;   for c in act;        s += Oblique.stencil(grid,c,Oblique.FaceNeighbours())[1]; end; s)) == 0
  @test allocOf(() -> (s=0.0; for c in act, i=1:4; s += Oblique.cellVertex(grid,c,i)[1]; end; s)) == 0

  problem = eulerProblem(2; reconstruction = Oblique.VanAlbada())
  physics, exec = problem.physics, Oblique.SerialExec()
  nv, np = Oblique.nVars(physics), Oblique.nPrims(physics)
  ws = Oblique.Workspace(90*max(nc,nf))
  U     = rand(nc, nv) .+ 1.0
  V     = zeros(nc, np)
  slope = zeros(nc, nv, 2)
  U_fL  = zeros(nf, nv); U_fR = zeros(nf, nv); F_f = zeros(nf, nv)
  F     = zeros(nc, nv)

  @test allocOf(() -> Oblique.reconstructFaces!(U_fL, U_fR, grid, slope, U, physics, exec,
                                            problem.space.boundary)) == 0
  @test allocOf(() -> Oblique.buildSlopes!(problem.space.reconstruction, slope, grid, U, V, problem,
                                       ws, exec)) < 5000
  @test allocOf(() -> Oblique.fluxFaceToCell!(F, grid, F_f)) == 0
  Gbuf = zeros(nc, 2)
  Ucol = view(U, :, 1)
  LS   = Oblique.LeastSquares(Oblique.WideNeighbours())
  # 208 bytes: the one stencil buffer. It was ~5 kB until the closure form of
  # the loops exposed a union-typed output binding that had been boxing per cell.
  @test allocOf(() -> Oblique.grad!(Gbuf, LS, grid, Ucol)) < 1000
  # GreenGauss allocates nothing at all: it has no stencil, hence no buffer.
  @test allocOf(() -> Oblique.grad!(Gbuf, Oblique.GreenGauss(), grid, Ucol)) == 0
  # the face flux takes square roots, so it is measured on a physical state
  Uphys = zeros(nc, nv)
  for c = 1:nc
    Oblique.setConservedFromPrimitive!(physics, Uphys, c, 1.2, Oblique.SmallVec(30.0, -20.0), 300.0, Oblique.SmallVec())
  end
  Oblique.reconstruct1st!(U_fL, U_fR, grid, Uphys, physics, exec)
  # Each boundary group's condition is reached by one dynamic dispatch, which
  # may box its arguments (96 bytes a group) depending on what was compiled
  # before; run alone, this file measured 384 bytes for the four groups. The
  # face loop itself allocates nothing.
  @test allocOf(() -> Oblique.faceFlux!(F_f, grid, U_fL, U_fR, 0.0, problem, 1.0e-6, exec)) <=
        128 * length(grid.boundaryGroup)

  # multidimensional limiter path too
  problem2 = eulerProblem(2; reconstruction = Oblique.BarthJespersen())
  @test allocOf(() -> Oblique.buildSlopes!(problem2.space.reconstruction, slope, grid, U, V, problem2,
                                       ws, exec)) < 20000
end

# ---------------------------------------------------------------------------
@asfunction @testset "Flux scheme consistency" begin
  # A numerical flux must be *consistent*: given the same state on both sides,
  # it has to return the exact physical flux F = [rho*u, rho*u^2+P, rho*u*Ht].
  # This is the defining property, it is exact rather than approximate, and it
  # catches sign errors and dropped terms that a shock tube can hide behind
  # numerical dissipation.
  function fluxConsistency(flux, D; u = 120.0, rho = 1.3, P = 1.1e5)
    physics = Oblique.Euler(dim = D, thermo = TEST_GAS)
    L = Oblique.layout(physics)
    U = zeros(1, Oblique.nVars(physics))
    Cv, R = TEST_GAS.Cv, TEST_GAS.R
    U[1, L.irho]     = rho
    U[1, L.irhou]   .= 0.0
    U[1, L.irhou[1]] = rho*u
    U[1, L.irhoEt]   = rho*(Cv*P/(rho*R) + 0.5*u^2)
    u1 = Oblique.loadState(U, 1, physics)
    v1 = Oblique.primitives(physics, u1)

    dxdt = 1.0e6                             # only LaxFlux reads this
    F    = Oblique.numericalFlux(flux, physics, u1, v1, u1, v1, dxdt)

    Ht = v1[L.iHt]
    return (F[L.irho]     - rho*u,
            F[L.irhou[1]] - (rho*u^2 + P),
            F[L.irhoEt]   - rho*u*Ht)
  end

  for (nm, fl) in (("Roe", Oblique.RoeFlux()), ("AUSM", Oblique.AUSMFlux()),
                   ("AUSM+", Oblique.AUSMPlusFlux()), ("SLAU2", Oblique.SLAU2Flux()), ("HLLC", Oblique.HLLCFlux()),
                   ("HLLC-LM", Oblique.HLLCLMFlux()), ("Rusanov", Oblique.RusanovFlux()),
                   ("central-upwind", Oblique.CentralUpwindFlux()), ("Lax", Oblique.LaxFlux()))
    @testset "$nm" begin
      for D in (1, 2, 3)
        dmass, dmom, denergy = fluxConsistency(fl, D)
        @test abs(dmass)   <= 1e-10 * 1.3*120.0
        @test abs(dmom)    <= 1e-10 * 1.1e5
        @test abs(denergy) <= 1e-10 * 1.3*120.0*3.0e5
      end
    end
  end
end

# ---------------------------------------------------------------------------
# AUSM's splits meet the supersonic values at |M| = 1, so the face Mach number
# is continuous there. M = 1 itself once fell to the other side's branch, and a
# sonic left state against a subsonic right one reversed the face's mass flux.
@asfunction @testset "AUSM splits at the sonic point" begin
  for T in (Float64, Float32)
    P = T(1.1e5)
    @test Oblique.ausmPlus(one(T), P)   == (one(T), P)
    @test Oblique.ausmMinus(one(T), P)  == (zero(T), zero(T))
    @test Oblique.ausmPlus(-one(T), P)  == (zero(T), zero(T))
    @test Oblique.ausmMinus(-one(T), P) == (-one(T), P)

    for M0 in (-one(T), one(T)), M in (prevfloat(M0), nextfloat(M0)),
        split in (Oblique.ausmPlus, Oblique.ausmMinus)
      @test abs(split(M, P)[1] - split(M0, P)[1]) <= 4 * eps(T)
      @test abs(split(M, P)[2] - split(M0, P)[2]) <= 4 * eps(T) * P
    end

    @test Oblique.ausmPlus(one(T), P)[1] + Oblique.ausmMinus(T(0.5), P)[1] == T(0.9375)
  end
end

# ---------------------------------------------------------------------------
# Roe's flux is exact for a single wave: across a jump that is one wave of the
# linearised system, the flux is the upwind side's, whatever the wave. A shear
# jump, a contact and a scalar jump carried by a subsonic stream each check one
# eigenvector, in 2D and 3D, both ways; and a pressure jump with a uniform
# scalar must carry the scalar with the mass, since the acoustic waves carry it.
# Without the tangential velocity's energy terms a shear jump's energy flux was
# the central average, and without the scalar on the acoustic waves a sound wave
# moved mass and left the scalar behind. The reacting gas's internal energy
# carries -Q Y, so there the entropy wave carries u^2/2 - Q Y as energy and the
# composition wave -Q: written as a calorically perfect gas's, a contact's energy
# flux was 35% off at Q = 1.5e6.
@asfunction @testset "Roe's flux is exact for a single wave" begin
  function state(physics, rho, vel, T, Y)
    U = zeros(1, Oblique.nVars(physics))
    Oblique.setConservedFromPrimitive!(physics, U, 1, rho, vel, T, Y)
    u = Oblique.loadState(U, 1, physics)
    return u, Oblique.primitives(physics, u)
  end
  function upwindError(physics, left, right)
    uL, vL = state(physics, left...)
    uR, vR = state(physics, right...)
    F  = Oblique.numericalFlux(Oblique.RoeFlux(), physics, uL, vL, uR, vR, 0.0)
    up = left[2][1] > 0 ? Oblique.physicalFlux(physics, uL, vL) : Oblique.physicalFlux(physics, uR, vR)
    jump = Oblique.physicalFlux(physics, uR, vR) - Oblique.physicalFlux(physics, uL, vL)
    return maximum(abs, (F - up).data) / maximum(abs, jump.data)
  end

  for D in (2, 3), un in (50.0, -50.0)
    physics = Oblique.Euler(dim = D, thermo = TEST_GAS, nScalars = 1)
    vel(t) = [un; fill(t, D - 1)]
    # Relative to the jump, which is small beside the flux, so round-off reaches 4e-13;
    # the dropped terms were half the jump.
    @test upwindError(physics, (1.2, vel(10.0), 300.0, [0.3]), (1.2, vel(30.0), 300.0, [0.3])) < 1.0e-11
    @test upwindError(physics, (1.2, vel(10.0), 300.0, [0.3]), (0.9, vel(10.0), 400.0, [0.3])) < 1.0e-11
    @test upwindError(physics, (1.2, vel(10.0), 300.0, [0.2]), (1.2, vel(10.0), 300.0, [0.7])) < 1.0e-11
  end

  reacting = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1.5e6)
  for D in (1, 2, 3), un in (80.0, -80.0)
    physics = Oblique.Euler(dim = D, thermo = reacting, nScalars = 1, passiveScalars = 1)
    vel(t) = D == 1 ? [un] : [un; fill(t, D - 1)]
    @test upwindError(physics, (1.2, vel(10.0), 300.0, [0.7]), (0.6, vel(10.0), 600.0, [0.7])) < 1.0e-11
    @test upwindError(physics, (1.2, vel(10.0), 300.0, [0.2]), (1.2, vel(10.0), 300.0, [0.9])) < 1.0e-11
    @test upwindError(physics, (1.2, vel(10.0), 300.0, [0.2]), (0.6, vel(30.0), 600.0, [0.9])) < 1.0e-11
  end

  # With the reaction off and one burnt fraction everywhere, the reacting gas is an
  # ideal gas in rho*(E + Q*Y), and Roe's flux is invariant under that change: Sod's
  # tube runs as at Q = 0. Written as a calorically perfect gas's, it failed with a
  # negative pressure at Q = 10. The bound is round-off: at Q = 10 the offset is
  # twice the internal energy.
  for scheme in (Oblique.EulerExplicit(), Oblique.MUSCLHancock())
    a, b = frozenSod(Oblique.RoeFlux(), scheme, 0.0, 0.5, 0.5), frozenSod(Oblique.RoeFlux(), scheme, 10.0, 0.5, 0.5)
    for k = 1:3
      @test maximum(abs, a[k] - b[k]) <= 1.0e-11 * maximum(abs, a[k])
    end
  end

  physics = Oblique.Euler(dim = 1, thermo = TEST_GAS, nScalars = 1, passiveScalars = 1)
  L = Oblique.layout(physics)
  U = zeros(2, Oblique.nVars(physics))
  Oblique.setConservedFromPrimitive!(physics, U, 1, 1.2, [0.0], 300.0, [0.3]; Z = [0.6])
  Oblique.setConservedFromPrimitive!(physics, U, 2, 1.0, [0.0], 300.0, [0.3]; Z = [0.6])
  uL, uR = Oblique.loadState(U, 1, physics), Oblique.loadState(U, 2, physics)
  F = Oblique.numericalFlux(Oblique.RoeFlux(), physics, uL, Oblique.primitives(physics, uL), uR,
                        Oblique.primitives(physics, uR), 0.0)
  @test F[L.irho] != 0
  @test F[L.irhoY[1]] / F[L.irho] ≈ 0.3 rtol = 1.0e-14
  @test F[L.irhoZ[1]] / F[L.irho] ≈ 0.6 rtol = 1.0e-14
end

# ---------------------------------------------------------------------------
# Lax-Friedrichs in D dimensions is the average of a cell's 2D neighbours, which
# leaves a checkerboard where it is: each face may pull a cell 1/(2D) of the way to
# its neighbour, no more. With the one-dimensional dx/dt a face pulls it half way,
# and in 2D a checkerboard grew threefold a step, whatever the CFL number. The
# earlier tests ran data varying along one axis, or nearly, which barely seeds it.
@asfunction @testset "LaxFlux leaves a checkerboard where it is" begin
  for D in (2, 3)
    N = D == 2 ? 24 : 12
    g = Oblique.CartesianGrid(fill(N, D), zeros(D), ones(D); periodic = ntuple(_ -> true, D))
    integ = testRun(eulerProblem(D; flux = Oblique.LaxFlux()), Oblique.EulerExplicit(), g;
                    cfl = 0.9 / D)
    L    = Oblique.layout(integ.physics)
    own  = Oblique.ownedFlags(g)
    sgn  = zeros(g.nCells)
    for c = 1:g.nCells
      x      = Oblique.cellCentroid(g, c)
      sgn[c] = iseven(sum(round.(Int, x .* N .- 0.5))) ? 1.0 : -1.0
      rho    = 1.0 + 0.1*sin(2pi*x[1]) + 1.0e-8*sgn[c]
      integ.U[c, L.irho]   = rho
      integ.U[c, L.irhou] .= rho * 50.0
      integ.U[c, L.irhoEt] = rho * (TEST_GAS.Cv * 1.0e5/(rho*TEST_GAS.R) + 0.5*D*50.0^2)
    end
    Oblique.sync!(integ)
    amplitude() = abs(sum(integ.U[c, L.irho] * sgn[c] for c = 1:g.nCells if own[c]))
    a0 = amplitude()
    for _ = 1:60; Oblique.step!(integ); end
    @test all(isfinite, integ.U)
    @test amplitude() <= 1.001 * a0
  end
end

# ---------------------------------------------------------------------------
# Lax-Friedrichs reads the distance between the two cells a face separates, which
# every mesh answers: across a coarse-fine face, between skewed cells, at a cut
# cell. On 2D data between walls it stays finite and conserves.
@asfunction @testset "LaxFlux on every mesh" begin
  function skewed(n)
    vc = zeros(n+1, n+1, 2)
    for i in 1:n+1, j in 1:n+1
      vc[i,j,1] = (i-1)/n + 0.03*sin(3.0*(j-1)/n)
      vc[i,j,2] = (j-1)/n
    end
    return Oblique.UnstructGrid(vc)
  end
  function cut()
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1); names = Dict(Int8(1) => :body))
    return g
  end
  refined() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 2, maxLevel = 4,
                             refine = (x, l) -> (x[1]-0.5)^2 + (x[2]-0.5)^2 < 0.06)
  for (name, g) in (("refined octree", refined()), ("skewed UnstructGrid", skewed(16)),
                    ("cut octree", cut()))
    @testset "$name" begin
      for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
      integ = testRun(eulerProblem(2; flux = Oblique.LaxFlux()), Oblique.EulerExplicit(), g)
      L = Oblique.layout(integ.physics)
      for c = 1:g.nCells
        x   = Oblique.cellCentroid(g, c)
        rho = 1.0 + 0.2*sin(2pi*x[1])*cos(2pi*x[2])
        P   = 1.0e5*(1.0 + 0.2*cos(2pi*x[1]))
        integ.U[c, L.irho]     = rho
        integ.U[c, L.irhou[1]] = rho*40.0
        integ.U[c, L.irhou[2]] = -rho*30.0
        integ.U[c, L.irhoEt]   = rho*(TEST_GAS.Cv*P/(rho*TEST_GAS.R) + 0.5*(40.0^2 + 30.0^2))
      end
      Oblique.sync!(integ)
      own = Oblique.ownedFlags(g)
      total(k) = sum(integ.U[c, k] * Oblique.cellVolume(g, c) for c = 1:g.nCells if own[c])
      m0, e0 = total(L.irho), total(L.irhoEt)
      for _ = 1:100; Oblique.step!(integ); end
      @test all(isfinite, integ.U)
      @test minimum(integ.V[own, L.iP]) > 0
      @test abs(total(L.irho) - m0) / m0 < 1.0e-13
      @test abs(total(L.irhoEt) - e0) / e0 < 1.0e-13
    end
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Euler scheme combinations" begin
  schemes  = [("EulerExplicit", Oblique.EulerExplicit()),
              ("MUSCLHancock",  Oblique.MUSCLHancock()),
              ("MUSCLMidpoint", Oblique.MUSCLMidpoint()),
              ("SSPRK2",        Oblique.SSPRK2()),
              ("SSPRK3",        Oblique.SSPRK3()),
              ("LSRK3",         Oblique.LSRK3()),
              ("LSRK4",         Oblique.LSRK4()),
              ("Richtmyer",     Oblique.Richtmyer())]
  fluxes   = [("Roe",           Oblique.RoeFlux()), ("AUSM", Oblique.AUSMFlux()),
              ("AUSM+",         Oblique.AUSMPlusFlux()), ("SLAU2", Oblique.SLAU2Flux()),
              ("HLLC",          Oblique.HLLCFlux()), ("HLLC-LM", Oblique.HLLCLMFlux()),
              ("Rusanov",       Oblique.RusanovFlux()), ("central-upwind", Oblique.CentralUpwindFlux()),
              ("Lax",           Oblique.LaxFlux())]
  limiters = [("Minmod",        Oblique.Minmod()), ("VanAlbada", Oblique.VanAlbada())]

  for (sn, sch) in schemes, (fn, fl) in fluxes, (ln, lim) in limiters
    # Richtmyer is a 1D scheme; the rest are run in 2D.
    dim = sn == "Richtmyer" ? 1 : 2
    @testset "$sn + $fn + $ln ($(dim)D)" begin
      r = shockTube(scheme=sch, flux=fl, reconstruction=lim, dim=dim)
      @test r.finite
      @test r.positiveP
      @test r.positiveRho
      @test abs(r.massDrift)   < 1e-10    # walls: mass is conserved
      @test abs(r.energyDrift) < 1e-10    # walls: energy is conserved
      @test r.cursor == 0                 # every workspace mark was released
      @test r.peak <= length(r.integ.data.ws.data)
    end
  end

  @testset "1D limiters all run" begin
    # Unlimited is deliberately absent: it applies no limiting at all, so it is
    # expected to go oscillatory on a discontinuity. It is exercised on a smooth
    # field below instead.
    for lim in (Oblique.Minmod(), Oblique.Superbee(), Oblique.MC(), Oblique.Osher(), Oblique.VanAlbada(),
                Oblique.VanLeer(), Oblique.Ospre(), Oblique.GenMinmod(1.5))
      r = shockTube(scheme=Oblique.MUSCLHancock(), flux=Oblique.RoeFlux(), reconstruction=lim, dim=1, nSteps=5)
      @test r.finite && r.positiveP
      @test abs(r.massDrift) < 1e-10
    end
  end

  @testset "the 1D limiters' slopes" begin
    # Each limiter's slope is the usual b psi(a/b) of the differences a and b
    # beside a cell. Those with the symmetry psi(r) = r psi(1/r) reach it by a
    # rearrangement and are mirror-symmetric; Osher's, which lacks it, takes the
    # usual form itself and is not; Unlimited is the central difference.
    diffs = (-3.0, -1.5, -0.25, 0.0, 0.4, 1.0, 2.0, 7.0)
    for lim in (Oblique.Minmod(), Oblique.Superbee(), Oblique.MC(), Oblique.VanAlbada(), Oblique.VanLeer(),
                Oblique.Ospre(), Oblique.GenMinmod(1.5))
      for a in diffs, b in diffs
        usual = iszero(a) || iszero(b) ? 0.0 : b * Oblique.limiterPsi(lim, a / b)
        @test isapprox(Oblique.tvdLimiter(a, b, lim), usual; atol = 1.0e-14 * (abs(a) + abs(b)))
        @test isapprox(Oblique.tvdLimiter(-b, -a, lim), -Oblique.tvdLimiter(a, b, lim);
                       atol = 1.0e-14 * (abs(a) + abs(b)))
      end
    end
    for a in diffs, b in diffs
      usual = iszero(a) || iszero(b) ? 0.0 : b * Oblique.limiterPsi(Oblique.Osher(), a / b)
      @test Oblique.tvdLimiter(a, b, Oblique.Osher()) === usual
      @test Oblique.tvdLimiter(a, b, Oblique.Unlimited()) === (a + b) / 2
    end
    @test Oblique.tvdLimiter(1.0, 2.0, Oblique.Osher()) == 1.0
    @test Oblique.tvdLimiter(-2.0, -1.0, Oblique.Osher()) == -2.0      # not the mirror's -1.0
    @test Oblique.tvdLimiter(1.0, -2.0, Oblique.Unlimited()) == -0.5
    @test Oblique.tvdLimiter(0.0, 2.0, Oblique.Unlimited()) == 1.0
    @test Oblique.tvdLimiter(1.0f0, 3.0f0, Oblique.Unlimited()) === 2.0f0
    @test Oblique.tvdLimiter(1.0f0, 4.0f0, Oblique.Osher()) === 1.0f0
  end

  @testset "Unlimited runs on a smooth field" begin
    g  = Oblique.CartesianGrid([40], [0.0], [1.0])
    for gr in keys(g.boundaryGroup); Oblique.setBC!(g, gr, Oblique.SlipWall()); end
    integ = testRun(eulerProblem(1; reconstruction = Oblique.Unlimited(),
                                 gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())),
                    Oblique.MUSCLHancock(), g; wsCells = 90, cfl = 0.2)
    L = Oblique.layout(integ.physics)
    rho0, P0 = 1.2, 1.0e5
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)[1]
      rho = rho0 * (1.0 + 0.05*sin(2pi*x))
      integ.U[c, L.irho]   = rho
      integ.U[c, L.irhou] .= 0.0
      integ.U[c, L.irhoEt] = rho * TEST_GAS.Cv * P0/(rho*TEST_GAS.R)
    end
    Oblique.sync!(integ)
    m0 = sum(integ.U[Oblique.ownedFlags(g), L.irho])
    Oblique.solve!(integ, 8.0e-5)
    @test all(isfinite, integ.U)
    @test minimum(integ.V[Oblique.ownedFlags(g), L.iP]) > 0
    @test abs((sum(integ.U[Oblique.ownedFlags(g), L.irho]) - m0)/m0) < 1e-10
  end

  # The multidimensional limiters carry more weight than the smoke test below
  # suggests: the 1D limiters need a left/right neighbour pair along an axis, so
  # they do not exist for an unstructured grid and cannot exist for a refining
  # octree one. Those grids can only run these, which makes
  # grad + buildSlopes!(::MultiDLimiter) the path an adaptive solver depends on.
  # MUSCLHancock limits each variable of the reconstructed set independently, so the
  # SET decides whether the extrapolated face state can be unphysical.
  # Reconstructing conserved variables lets the limiter zero the density and
  # energy slopes while keeping a momentum slope, which changes the velocity at
  # fixed density and fixed total energy and can drive the internal energy
  # negative. Reconstructing primitives limits rho and P directly instead.
  @testset "reconstruction variables" begin
    for rv in (Oblique.ConservedVars(), Oblique.PrimitiveVars())
      @testset "$(typeof(rv))" begin
        for lim in (Oblique.Minmod(), Oblique.VanAlbada())
          r = shockTube(scheme=Oblique.MUSCLHancock(), flux=Oblique.RoeFlux(), reconstruction=lim,
                        dim=2, reconstructVars=rv)
          @test r.finite
          @test r.positiveP
          @test r.positiveRho
          @test abs(r.massDrift)   < 1e-10     # walls: still conservative
          @test abs(r.energyDrift) < 1e-10
          @test r.cursor == 0
        end
      end
    end

    # A uniform flow is an exact solution, so either set must reproduce it to
    # round-off: the reconstruction must not invent a gradient, and the
    # round-trip through primitives and back must be exact.
    for rv in (Oblique.ConservedVars(), Oblique.PrimitiveVars())
      g    = Oblique.CartesianGrid([16,16], [0.0,0.0], [1.0,1.0]; periodic = (true, true))
      integ = testRun(eulerProblem(2; reconstruction = Oblique.Minmod(), reconstructVars = rv),
                      Oblique.MUSCLHancock(), g; wsCells = 90, cfl = 0.2)
      L  = Oblique.layout(integ.physics)
      rho0, u0, v0, P0 = 1.2, 90.0, -40.0, 1.0e5
      th = TEST_GAS
      integ.U[:, L.irho]     .= rho0
      integ.U[:, L.irhou[1]] .= rho0*u0
      integ.U[:, L.irhou[2]] .= rho0*v0
      integ.U[:, L.irhoEt]   .= rho0*(th.Cv*P0/(rho0*th.R) + 0.5*(u0^2+v0^2))
      Oblique.sync!(integ)
      U0 = copy(integ.U)
      Oblique.solve!(integ, 6*2.0e-5)
      own = Oblique.ownedFlags(g)
      @test maximum(abs, integ.U[own,:] .- U0[own,:]) / maximum(abs, U0[own,:]) < 1e-13
    end
  end

  @testset "multidimensional limiters" begin
    for lim in (Oblique.BarthJespersen(), Oblique.Venkatakrishnan(0.3))
      r = shockTube(scheme=Oblique.MUSCLHancock(), flux=Oblique.RoeFlux(), reconstruction=lim, dim=2, nSteps=5)
      @test r.finite && r.positiveP
      @test abs(r.massDrift) < 1e-10
    end

    # Build a doubly-periodic 2D case with a uniform state. Any spurious
    # gradient out of the least-squares fit, or any limiter that clips where it
    # should not, perturbs it immediately.
    function uniformFlow(lim, nSteps; nx = 16, rho0 = 1.2, u0 = 90.0, v0 = -40.0, P0 = 1.0e5)
      g    = Oblique.CartesianGrid([nx, nx], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
      integ = testRun(eulerProblem(2; reconstruction = lim), Oblique.MUSCLHancock(), g;
                      wsCells = 90, cfl = 0.2)

      L  = Oblique.layout(integ.physics)
      th = TEST_GAS
      integ.U[:, L.irho]     .= rho0
      integ.U[:, L.irhou[1]] .= rho0*u0
      integ.U[:, L.irhou[2]] .= rho0*v0
      integ.U[:, L.irhoEt]   .= rho0*(th.Cv*P0/(rho0*th.R) + 0.5*(u0^2 + v0^2))
      Oblique.sync!(integ)

      U0 = copy(integ.U)
      Oblique.solve!(integ, nSteps*2.0e-5)
      own = Oblique.ownedFlags(g)
      return maximum(abs, integ.U[own, :] .- U0[own, :]) / maximum(abs, U0[own, :])
    end

    @testset "freestream preservation" begin
      # A uniform flow is an exact solution, so a second-order scheme must
      # reproduce it to round-off, not merely to truncation error.
      for lim in (Oblique.BarthJespersen(), Oblique.Venkatakrishnan(0.3))
        @test uniformFlow(lim, 6) < 1e-13
      end
    end

    @testset "a symmetric blast stays symmetric" begin
      # Circular initial data on a square mesh: the solution must remain
      # invariant under swapping x and y. This is the property the blast_2D
      # example reports as 'asym', and it exercises the least-squares gradient
      # and the neighbour min/max envelope in a way a 1D shock tube cannot -
      # here the gradient points along no coordinate axis almost everywhere.
      for lim in (Oblique.BarthJespersen(), Oblique.Venkatakrishnan(0.3))
        n    = 24
        g    = Oblique.CartesianGrid([n, n], [0.0, 0.0], [1.0, 1.0])
        for gr in keys(g.boundaryGroup); Oblique.setBC!(g, gr, Oblique.SlipWall()); end
        integ = testRun(eulerProblem(2; reconstruction = lim), Oblique.MUSCLHancock(), g;
                        wsCells = 90, cfl = 0.3)

        L  = Oblique.layout(integ.physics)
        th = TEST_GAS
        for c = 1:g.nCells
          p = Oblique.cellCentroid(g, c)
          r = sqrt((p[1]-0.5)^2 + (p[2]-0.5)^2)
          rho, P = r <= 0.15 ? (1.0, 1.0e6) : (0.125, 1.0e5)
          integ.U[c, L.irho]   = rho
          integ.U[c, L.irhou] .= 0.0
          integ.U[c, L.irhoEt] = rho * th.Cv * P/(rho*th.R)
        end
        Oblique.sync!(integ)

        Oblique.solve!(integ, 8.0e-5)

        N    = Oblique.gridShape(g)
        asym = 0.0
        for j = 2:N[2]-1, i = 2:N[1]-1
          a = Oblique.indexOfIJK(N, [i, j]); b = Oblique.indexOfIJK(N, [j, i])
          asym = max(asym, abs(integ.U[a, L.irho] - integ.U[b, L.irho]))
        end
        @test asym < 1e-12 * maximum(abs, integ.U[Oblique.ownedFlags(g), L.irho])
        @test all(isfinite, integ.U)
      end
    end
  end

  @testset "a residual brings a stale state up to date, and only when told to" begin
    # A stage handed a state it has not synced must sync it itself: the
    # corrector's is the predictor's, whose V, halo and ghosts are the arena's
    # leftovers. A stage told the state is fresh must not pay for it again.
    grid = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.2, 0.8])
    problem = eulerProblem(2)
    physics, exec = problem.physics, Oblique.SerialExec()
    for g in keys(grid.boundaryGroup); Oblique.setBC!(grid, g, Oblique.SlipWall()); end
    ws   = Oblique.Workspace(80 * max(grid.nCells, grid.nFaces))
    nc, nv, np = grid.nCells, Oblique.nVars(physics), Oblique.nPrims(physics)
    U    = zeros(nc, nv)
    for c = 1:grid.nCells
      x   = Oblique.cellCentroid(grid, c)
      rho = 1.2 * (1 + 0.2 * sin(3x[1]) * cos(2x[2]))
      Oblique.setConservedFromPrimitive!(physics, U, c, rho, [10.0 * x[2], -5.0 * x[1]],
                                        300.0 * (1 + 0.1 * x[1]), Oblique.SmallVec{0,Float64}(()))
    end
    dt   = 1.0e-5
    F1, S1, F2, S2 = zeros(nc, nv), zeros(nc, nv), zeros(nc, nv), zeros(nc, nv)
    slope = zeros(nc, nv, 2)

    # synced by hand, then told it is fresh
    Vsync = zeros(nc, np)
    Usync = copy(U)
    Oblique.updateState!(grid, Usync, Vsync, 0.0, physics, ws, exec)
    Oblique.rhs!(F1, S1, Usync, Vsync, 0.0, dt, problem, grid, ws, exec; fresh = true, slope = slope)

    # stale: V is garbage and the ghosts are whatever the interior left
    Vstale = fill(NaN, nc, np)
    Ustale = copy(U)
    Oblique.rhs!(F2, S2, Ustale, Vstale, 0.0, dt, problem, grid, ws, exec; fresh = false,
             slope = zeros(nc, nv, 2))
    @test F2 == F1 && S2 == S1 && Vstale == Vsync

    # told a state is fresh, it does not touch V
    Vstale = fill(NaN, nc, np)
    Oblique.rhs!(F2, S2, copy(U), Vstale, 0.0, dt, problem, grid, ws, exec; fresh = true,
             slope = zeros(nc, nv, 2))
    @test all(isnan, Vstale)

    # a second-order stage that reuses a slope must be given one
    @test_throws ErrorException Oblique.rhs!(F2, S2, Usync, Vsync, 0.0, dt, problem, grid, ws, exec;
                                         fresh = true, reuseSlope = true)
    @test ws.cursor == 0
  end

  @testset "the problem is plain data, and holds neither backend nor control" begin
    # A loop captures the problem, so it must be a kernel argument. How a run
    # steps and where it runs belong to the run, so two runs that differ only
    # in those hand their loops the same problem.
    p = eulerProblem(2)
    @test isbits(p) && isbits(Oblique.StepControl(cfl = 0.4))
    @test fieldnames(typeof(p)) == (:physics, :space)
    grid = Oblique.CartesianGrid([8, 8], [0.0, 0.0], [1.0, 1.0])
    a = testRun(p, Oblique.MUSCLHancock(), grid)
    b = testRun(p, Oblique.MUSCLHancock(), grid; cfl = 0.8, endPolicy = Oblique.LandOnEnd(),
                exec = Oblique.CheckedExec())
    @test a.problem === b.problem
    r = Oblique.Problem(Oblique.Euler(dim = 2, nScalars = 1,
                              thermo = Oblique.OneStepReacIdealGas(Cp_u = 1000.0, gamma_u = 1.4, Q = 1e6),
                              source = Oblique.OneStepReaction(A = 1e3, Ta = 1e4)),
                    Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                                     gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
    @test isbits(r)
    @test r.physics isa Oblique.NavierStokes{2,1}
    dm = Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)
    @test isbits(Oblique.Problem(Oblique.Diffusion(dm), Oblique.DiffusionFV()))
    @test isbits(Oblique.StepControl(fo = 5.0))
  end

  @testset "end policies" begin
    # LandOnEnd lands exactly on the end time, MayOvershoot takes whole steps
    # until the end time is passed, and SingleStep takes one step, not
    # exceeding the end time.
    function runPolicy(policy, endTime)
      g    = Oblique.CartesianGrid([40], [0.0], [1.0])
      for gr in keys(g.boundaryGroup); Oblique.setBC!(g, gr, Oblique.SlipWall()); end
      integ = testRun(eulerProblem(1; reconstruction = Oblique.Minmod(),
                                   gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())),
                      Oblique.EulerExplicit(), g; wsCells = 90, cfl = 0.2, endPolicy = policy)
      L = Oblique.layout(integ.physics)
      rho, P = 1.2, 1.0e5
      integ.U[:, L.irho]   .= rho
      integ.U[:, L.irhoEt] .= rho * TEST_GAS.Cv * P/(rho*TEST_GAS.R)
      integ.U[:, L.irhou]  .= 0.0
      integ.U[1:20, L.irhoEt] .*= 1.2
      Oblique.sync!(integ)
      return Oblique.solve!(integ, endTime)
    end

    # a natural step is far shorter than this, so MayOvershoot overshoots and
    # LandOnEnd must land exactly
    T = 3.0e-5
    @test runPolicy(Oblique.LandOnEnd(), T) == T             # exact landing
    @test runPolicy(Oblique.MayOvershoot(), T) >= T          # whole steps, may overshoot
    @test 0 < runPolicy(Oblique.SingleStep(), T) <= T        # a single step, no overshoot

    # with an end time shorter than one step, LandOnEnd and SingleStep both clip to it
    Tsmall = 1.0e-8
    @test runPolicy(Oblique.LandOnEnd(), Tsmall) == Tsmall
    @test runPolicy(Oblique.SingleStep(), Tsmall) == Tsmall

    # The control is plain data a loop can hold.
    c = Oblique.StepControl(cfl = 0.4, endPolicy = Oblique.LandOnEnd())
    @test c.fraction == 0.4 && c.endPolicy === Oblique.LandOnEnd() && isbits(c)
    @test Oblique.StepControl(fo = 5.0).endPolicy === Oblique.MayOvershoot()
    @test_throws ErrorException Oblique.StepControl()
    @test_throws ErrorException Oblique.StepControl(cfl = 0.4, fo = 0.4)
    @test_throws ErrorException Oblique.StepControl(cfl = -0.4)
  end

  @testset "a 1D reconstruction on an unstructured grid is a MethodError" begin
    grid = smallUnstruct()
    problem = eulerProblem(2; reconstruction = Oblique.Minmod())
    nv, np  = Oblique.nVars(problem.physics), Oblique.nPrims(problem.physics)
    ws = Oblique.Workspace(60*max(grid.nCells, grid.nFaces))
    slope = zeros(grid.nCells, nv, 2)
    U = rand(grid.nCells, nv) .+ 1.0
    V = zeros(grid.nCells, np)
    @test_throws ErrorException Oblique.buildSlopes!(problem.space.reconstruction, slope, grid, U, V,
                                                 problem, ws, Oblique.SerialExec())
  end
end

# ---------------------------------------------------------------------------
# 'CellStates' gives every stage the cells' own states at the faces, under any
# scheme of higher order in time: the stage a central flux needs. The stage's
# residual is the first-order one bit for bit on every mesh, every scheme that
# runs it conserves, its halo is one cell, and a scheme whose corrector reuses
# its predictor's slope refuses it by name.
@asfunction @testset "Cell states at every stage" begin
  tree = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                        refine = (x, l) -> x[1] < 0.5 && x[2] < 0.5)
  grids = (("box", Oblique.CartesianGrid([10, 8], [0.0, 0.0], [1.0, 1.0])), ("tree", tree),
           ("unstructured", skewedSquare(8)))

  function initial!(g, physics, U)
    L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
    for c = 1:g.nCells
      p   = Oblique.cellCentroid(g, c)
      rho = 1.0 + 0.3*sin(6.0*p[1]) + 0.2*cos(4.0*p[2])
      P   = 1.0e5*(1.0 + 0.3*sin(3.0*p[1] + 2.0*p[2]))
      u, v = 90.0*sin(2.0*p[2]), -60.0*cos(3.0*p[1])
      U[c, L.irho]     = rho
      U[c, L.irhou[1]] = rho*u
      U[c, L.irhou[2]] = rho*v
      U[c, L.irhoEt]   = rho*(Cv*P/(rho*R) + 0.5*(u^2 + v^2))
    end
  end

  @testset "each stage is the first-order one on the $name grid" for (name, g) in grids
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    for flux in (Oblique.RoeFlux(), Oblique.HLLCFlux(), Oblique.RusanovFlux()), scheme in (Oblique.SSPRK3(), Oblique.MUSCLMidpoint())
      cells = testRun(eulerProblem(2; flux = flux, reconstruction = Oblique.CellStates()), scheme, g)
      slope = testRun(eulerProblem(2; flux = flux, reconstruction = Oblique.BarthJespersen()), scheme, g)
      for integ in (cells, slope)
        initial!(g, integ.physics, integ.U)
        Oblique.sync!(integ)
      end
      Fc, Fs = zeros(size(cells.U)), zeros(size(slope.U))
      Oblique.rhs!(Fc, nothing, cells.U, cells.V, 0.0, 1.0e-6, cells.problem, g, cells.data.ws,
               cells.exec; fresh = true)
      Oblique.rhs!(Fs, nothing, slope.U, slope.V, 0.0, 1.0e-6, slope.problem, g, slope.data.ws,
               slope.exec; fresh = true, order = 1)
      @test Fc == Fs
      @test count(!iszero, Fc) > g.nCells
      @test cells.data.ws.cursor == 0
    end
  end

  @testset "$sn + $fn conserves" for (sn, sch) in (("EulerExplicit", Oblique.EulerExplicit()),
                                                   ("MUSCLMidpoint", Oblique.MUSCLMidpoint()),
                                                   ("SSPRK2", Oblique.SSPRK2()), ("SSPRK3", Oblique.SSPRK3()),
                                                   ("LSRK3", Oblique.LSRK3()), ("LSRK4", Oblique.LSRK4())),
                                     (fn, fl) in (("Roe", Oblique.RoeFlux()), ("HLLC", Oblique.HLLCFlux()))
    r = shockTube(scheme = sch, flux = fl, reconstruction = Oblique.CellStates())
    @test r.finite && r.positiveP && r.positiveRho
    @test abs(r.massDrift)   < 1e-10
    @test abs(r.energyDrift) < 1e-10
    @test r.cursor == 0
  end

  @testset "Richtmyer reads no reconstruction" begin
    a = shockTube(scheme = Oblique.Richtmyer(), flux = Oblique.LaxFlux(), reconstruction = Oblique.CellStates(), dim = 1)
    b = shockTube(scheme = Oblique.Richtmyer(), flux = Oblique.LaxFlux(), reconstruction = Oblique.Minmod(), dim = 1)
    @test a.integ.U == b.integ.U
  end

  @testset "its halo is one cell" begin
    wide = Oblique.LeastSquares(Oblique.WideNeighbours())
    for scheme in (Oblique.MUSCLMidpoint(), Oblique.SSPRK2(), Oblique.SSPRK3(), Oblique.LSRK3(), Oblique.LSRK4())
      @test Oblique.haloDepth(eulerProblem(2; reconstruction = Oblique.CellStates(), gradient = wide), scheme) == 1
      @test Oblique.gradientHaloDepth(eulerProblem(2; reconstruction = Oblique.CellStates(), gradient = wide), scheme) == 0
      @test Oblique.haloDepth(eulerProblem(2; reconstruction = Oblique.BarthJespersen(), gradient = wide), scheme) == 2
    end
    viscous = Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = TEST_GAS,
                                           transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(1.0e-3),
                                                                          Pr = 0.72)),
                          Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.CellStates(), gradient = wide,
                                           faceGradient = Oblique.Corrected()))
    @test Oblique.haloDepth(viscous, Oblique.SSPRK3()) == 2       # the transport term's gradient
  end

  @testset "MUSCLHancock refuses it by name" begin
    g = Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0])
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    msg = refusalOf(() -> testRun(eulerProblem(2; reconstruction = Oblique.CellStates()), Oblique.MUSCLHancock(), g))
    @test occursin("MUSCLHancock", msg) && occursin("CellStates", msg) && occursin("SSPRK3", msg)
    @test refusalOf(() -> testRun(eulerProblem(2; reconstruction = Oblique.CellStates()), Oblique.SSPRK3(), g)) == ""
  end

  @testset "the restart signature names it" begin
    sig(lim) = Oblique.equationSignature(eulerProblem(2; reconstruction = lim), Oblique.SSPRK3(), Float64, 2)
    @test occursin("limiter CellStates", sig(Oblique.CellStates()))
    @test occursin("limiter BarthJespersen", sig(Oblique.BarthJespersen()))
  end
end

# ---------------------------------------------------------------------------
# Where a 1D limiter's ratio comes from is the driver's statement, never the
# mesh's: along a line by default, which a mesh with no line refuses by name,
# naming the ratio from the upwind cell's gradient, and that ratio on every mesh,
# which MUSCLHancock refuses, its corrector reusing a slope the ratio keeps none
# of. A restart names the ratio only where it is not the default, so a file
# written before the ratio was a choice reads as it did.
@asfunction @testset "a 1D limiter's ratio is the driver's" begin
  limiters = (Oblique.Minmod(), Oblique.Superbee(), Oblique.MC(), Oblique.Osher(), Oblique.VanAlbada(), Oblique.VanLeer(),
              Oblique.Ospre(), Oblique.Unlimited(), Oblique.GenMinmod(1.5))
  calls    = ("Minmod", "Superbee", "MC", "Osher", "VanAlbada", "VanLeer", "Ospre", "Unlimited",
              "GenMinmod(1.5")
  upwind   = (Oblique.Minmod(ratio = Oblique.UpwindGradient()), Oblique.Superbee(ratio = Oblique.UpwindGradient()),
              Oblique.MC(ratio = Oblique.UpwindGradient()), Oblique.Osher(ratio = Oblique.UpwindGradient()),
              Oblique.VanAlbada(ratio = Oblique.UpwindGradient()), Oblique.VanLeer(ratio = Oblique.UpwindGradient()),
              Oblique.Ospre(ratio = Oblique.UpwindGradient()), Oblique.Unlimited(ratio = Oblique.UpwindGradient()),
              Oblique.GenMinmod(1.5; ratio = Oblique.UpwindGradient()))

  @testset "the default is along a line" begin
    for (lim, up) in zip(limiters, upwind)
      @test lim isa Oblique.OneDLimiter{Oblique.AlongLine}
      @test up isa Oblique.OneDLimiter{<:Oblique.UpwindGradient}
      @test isbits(lim) && isbits(up)
    end
    @test Oblique.VanLeer() === Oblique.VanLeer(ratio = Oblique.AlongLine())
    @test Oblique.GenMinmod(1.5) === Oblique.GenMinmod(1.5; ratio = Oblique.AlongLine())
    @test Oblique.GenMinmod(1.5; ratio = Oblique.UpwindGradient()).theta === 1.5
  end

  @testset "the restart signature names the ratio only where it is not the default" begin
    sig(lim) = Oblique.equationSignature(eulerProblem(2; reconstruction = lim,
                                                  gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())),
                                     Oblique.MUSCLHancock(), Float64, 2)
    # What the code wrote before the ratio was a choice.
    @test sig(Oblique.VanLeer()) ==
          "Euler; dim 2; scalars 0; float Float64; thermo IdealGas{Float64}; source NoSource; " *
          "transport Inviscid; FiniteVolume; flux RoeFlux; reconstruct ConservedVars; limiter VanLeer; " *
          "gradient LeastSquares{FaceNeighbours}; faceGradient Uncorrected; boundary FaceBoundary; " *
          "march MUSCLHancock"
    for (lim, name) in zip(limiters, ("Minmod", "Superbee", "MC", "Osher", "VanAlbada", "VanLeer",
                                      "Ospre", "Unlimited", "GenMinmod{Float64}"))
      @test occursin("; limiter $name; ", sig(lim))
    end
    @test occursin("; limiter VanLeer{UpwindGradient{LeastSquares{FaceNeighbours}}}; ", sig(Oblique.VanLeer(ratio = Oblique.UpwindGradient())))
    @test occursin("; limiter GenMinmod{Float64,UpwindGradient{LeastSquares{FaceNeighbours}}}; ",
                   sig(Oblique.GenMinmod(1.5; ratio = Oblique.UpwindGradient())))
    for (lim, up) in zip(limiters, upwind)
      @test sig(lim) != sig(up)
    end
    piso = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                       Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    @test occursin("; convection LinearUpwind{Unlimited,Advective}; ",
                   Oblique.equationSignature(piso, Oblique.PISO(), Float64, 2))
  end

  walled(g) = (for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end; g)
  refusal(lim, g; scheme = Oblique.MUSCLHancock()) =
    refusalOf(() -> testRun(eulerProblem(g.dim; reconstruction = lim), scheme, g))
  lines = (Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0]),
           Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, 1)),
           Oblique.UnstructGrid(range(0.0, 1.0, length = 9)))
  noLine = (smallUnstruct(), Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3),
            Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2))

  @testset "along a line on the box and a duct, refused elsewhere naming the upwind gradient" begin
    for g in map(walled, lines), lim in limiters
      @test refusal(lim, g) == ""
    end
    for g in map(walled, noLine), (lim, call) in zip(limiters, calls)
      msg = refusal(lim, g)
      @test occursin("requires a CartesianGrid or a 1D UnstructGrid", msg)
      @test occursin(call * (lim isa Oblique.GenMinmod ? "; " : "(") * "ratio = UpwindGradient())", msg)
    end
    # A scheme that reads no slope is refused alike: the mesh refuses the ratio.
    @test occursin("ratio = UpwindGradient()", refusal(Oblique.VanLeer(), walled(smallUnstruct());
                                                       scheme = Oblique.EulerExplicit()))
  end

  @testset "the upwind gradient on every mesh, which MUSCLHancock refuses by name" begin
    for g in map(walled, (lines..., noLine...)), up in upwind
      @test refusal(up, g; scheme = Oblique.SSPRK3()) == ""
      msg = refusal(up, g)
      @test occursin("MUSCLHancock's corrector reuses the slope", msg)
      @test occursin(Oblique.stableName(up) * " keeps none", msg)
    end
    @test refusal(Oblique.VanLeer(ratio = Oblique.UpwindGradient()), walled(lines[1]);
                  scheme = Oblique.EulerExplicit()) == ""
  end

  @testset "PISO's linear upwind takes a 1D limiter only with its ratio from the upwind gradient" begin
    msg = refusalOf(() -> Oblique.LinearUpwind(Oblique.VanLeer()))
    @test occursin("BarthJespersen()", msg) && occursin("VanLeer(ratio = UpwindGradient())", msg)
    @test Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient())).limiter ===
          Oblique.VanLeer(ratio = Oblique.UpwindGradient())
    @test occursin("takes no ratio", refusalOf(() -> Oblique.LinearUpwind(Oblique.Unlimited(ratio = Oblique.UpwindGradient()))))
    @test Oblique.LinearUpwind(Oblique.Unlimited()).limiter === Oblique.Unlimited()
  end
end

# ---------------------------------------------------------------------------
# A 1D limiter whose ratio is the upwind cell's gradient, on every mesh: each of
# a face's two states from its own cell, its gradient's increment to the face's
# centroid scaled by the face's own factor.

const UPWIND_LIMITERS = (Oblique.Minmod(ratio = Oblique.UpwindGradient()), Oblique.Superbee(ratio = Oblique.UpwindGradient()),
                         Oblique.MC(ratio = Oblique.UpwindGradient()), Oblique.Osher(ratio = Oblique.UpwindGradient()),
                         Oblique.VanAlbada(ratio = Oblique.UpwindGradient()), Oblique.VanLeer(ratio = Oblique.UpwindGradient()),
                         Oblique.Ospre(ratio = Oblique.UpwindGradient()), Oblique.Unlimited(ratio = Oblique.UpwindGradient()),
                         Oblique.GenMinmod(1.5; ratio = Oblique.UpwindGradient()))
const ALONG_LIMITERS  = (Oblique.Minmod(), Oblique.Superbee(), Oblique.MC(), Oblique.Osher(), Oblique.VanAlbada(), Oblique.VanLeer(),
                         Oblique.Ospre(), Oblique.Unlimited(), Oblique.GenMinmod(1.5))
const UPWIND_GAS = Oblique.IdealGas(Cp = 3.5, gamma = 1.4)
const UPWIND_VANLEER = Oblique.VanLeer(ratio = Oblique.UpwindGradient())

upwindLinear(x) = 0.3 + 0.7x[1] - (length(x) >= 2 ? 0.4x[2] : 0.0) + (length(x) == 3 ? 0.2x[3] : 0.0)
upwindTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5,
                              refine = (x, l) -> sum(abs2, x .- 0.5) < 0.2^2)
function upwindSkewed(n = 16)
  vc = zeros(n + 1, n + 1, 2)
  for i = 0:n, j = 0:n
    vc[i + 1, j + 1, 1] = i / n + 0.15 / n * sin(6pi * j / n) * (0 < i < n)
    vc[i + 1, j + 1, 2] = j / n + 0.15 / n * sin(4pi * i / n) * (0 < j < n)
  end
  return Oblique.UnstructGrid(vc)
end
upwindLine(n = 20) = [i / n + (0 < i < n) * 0.3 / n * sin(2.3 * i) for i = 0:n]

# One stage's face states of Burgers' equation holding a linear field under
# 'rec', every side but a periodic one a zero gradient, and the worst face state
# of an owned cell beside no condition against the field at the face.
function upwindLinearError(grid::Oblique.Grid{D}, rec) where {D}
  for s in keys(grid.boundaryGroup)
    grid.boundaryGroup[s].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(grid, s, Oblique.Zerograd())
  end
  problem = Oblique.Problem(Oblique.Burgers(direction = [1.0, 0.5, 0.3][1:D]),
                        Oblique.FiniteVolume(flux = Oblique.GodunovFlux(), reconstruction = rec,
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  integ = testRun(problem, Oblique.SSPRK3(), grid; cfl = 0.4)
  for c = 1:grid.nCells
    integ.U[c, 1] = Oblique.hasRealState(grid, c) ? upwindLinear(Oblique.valueLocation(grid, c)) : 0.0
  end
  Oblique.sync!(integ)
  nf = Oblique.nComputedFaces(grid)
  UL, UR = zeros(nf, 1), zeros(nf, 1)
  Oblique.reconstructStage!(rec, UL, UR, grid, nothing, integ.U, integ.V, 0.0, false, problem,
                        integ.data.ws, integ.exec)
  worst, n = 0.0, 0
  for f = 1:nf, (c, u) in ((Oblique.LCell(grid, f), UL[f, 1]), (Oblique.RCell(grid, f), UR[f, 1]))
    (Oblique.isOwned(grid, c) && !Oblique.cellHasBoundary(grid, c)) || continue
    worst = max(worst, abs(u - upwindLinear(Oblique.faceCentroid(grid, f))))
    n += 1
  end
  return worst, n
end

# An Euler run under 'rec' and SSPRK3 from a blast beside a stream on 'grid',
# every condition but a periodic one 'bc', the owned cells' state after 'steps'
# steps.
function upwindBlast(grid, rec, bc; steps = 20, rv = Oblique.ConservedVars(),
                     gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), exec = Oblique.SerialExec(),
                     T = Float64, centre = 0.45, callbacks = ())
  for s in keys(grid.boundaryGroup)
    grid.boundaryGroup[s].boundaryCondition isa Oblique.Periodic || Oblique.setBC!(grid, s, bc)
  end
  physics = Oblique.Euler(dim = grid.dim, thermo = TEST_GAS)
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = rec, gradient = gradient, reconstructVars = rv)
  integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid;
                   ws = Oblique.Workspace(200 * max(grid.nCells, grid.nFaces); T = T), exec = exec,
                   control = Oblique.StepControl(cfl = 0.4), callbacks = callbacks)
  for c = 1:grid.nCells
    x   = Oblique.cellCentroid(grid, c)
    hot = sum(abs2, x .- centre) < 0.15^2
    rho = hot ? 2.0 : 1.0 + 0.2 * cos(2pi * x[end])
    p   = hot ? 4.0e5 : 1.0e5 * (1 + 0.3 * sin(2pi * x[1]))
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, fill(20.0, grid.dim), p / (rho * TEST_GAS.R),
                                   Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:steps; Oblique.step!(integ, Inf); end
  return integ
end

upwindOwned(integ) = integ.U[Oblique.ownedCells(integ.grid), :]
# The largest difference of two states over each column's largest value, a
# column that is zero throughout measured against the largest of any.
upwindRelative(A, B) = maximum(abs.(A .- B) ./ max.(maximum(abs.(A), dims = 1), eps() * maximum(abs, A)))

@asfunction @testset "the upwind gradient: a linear field exact at every face of every mesh" begin
  # The factor of a linear field's ratio, r = 1, is one, and it scales the
  # gradient's increment to the face's centroid, so a least-squares gradient,
  # exact for a linear field, reconstructs it at every face to round-off, under
  # every limiter: on the box, a graded box, the 1D box and a duct of uneven
  # spacing, a uniform and a refined tree, skewed quadrilaterals, and in 3D on
  # the box, a refined tree and OpenFOAM's hexahedra, prisms and polyhedra.
  meshes = (("box", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])),
            ("graded box", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, 0.5))),
            ("1D box", () -> Oblique.CartesianGrid([20], [0.0], [1.0])),
            ("duct", () -> Oblique.UnstructGrid(upwindLine())),
            ("uniform tree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)),
            ("refined tree", upwindTree), ("skewed quadrilaterals", upwindSkewed),
            ("box 3D", () -> Oblique.CartesianGrid([8, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
            ("refined tree 3D", () -> Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2, maxLevel = 4,
                                                     refine = (x, l) -> sum(abs2, x .- 0.5) < 0.12)),
            ("skewed3D", () -> Oblique.readPolyMesh(foamFixture("skewed3D"))),
            ("prisms3D", () -> Oblique.readPolyMesh(foamFixture("prisms3D"))),
            ("polyhedra3D", () -> Oblique.readPolyMesh(foamFixture("polyhedra3D"))))
  for (name, gridOf) in meshes
    @testset "$name" begin
      for rec in (name in ("skewed quadrilaterals", "polyhedra3D") ? UPWIND_LIMITERS : (UPWIND_VANLEER,))
        worst, n = upwindLinearError(gridOf(), rec)
        @test n > 30
        @test worst < 2.0e-15
      end
    end
  end
end

@asfunction @testset "the upwind gradient: on a uniform box the ratio along the line" begin
  # With the face neighbours' gradient, the central difference, a face's ratio
  # is the along-line ratio of the cell it is taken from and the factor halves
  # the limited pair of differences, so a run is the along-line run to
  # round-off on a periodic box and between zero gradients, whose ghost gives
  # the cell beside it no slope along its normal either way, under every
  # limiter with the symmetry psi(r) = r psi(1/r). Osher's limiter, which lacks
  # it, takes each face's own difference across it as its reference, where the
  # along-line one takes the right difference at both of a cell's faces, so the
  # two differ; and so do they beside a slip wall, whose mirror ghost is the
  # cell across, and on a graded box, whose gradient is the stencil's fit.
  zeroBox() = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.0, 1.0])
  for (up, along) in zip(UPWIND_LIMITERS, ALONG_LIMITERS)
    a = upwindOwned(upwindBlast(zeroBox(), along, Oblique.Zerograd()))
    u = upwindOwned(upwindBlast(zeroBox(), up, Oblique.Zerograd()))
    if up isa Oblique.Osher
      @test upwindRelative(a, u) > 1.0e-3
    else
      @test upwindRelative(a, u) < 2.0e-14
    end
  end
  periodic() = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
  line() = Oblique.CartesianGrid([60], [0.0], [1.0])
  for (gridOf, rv) in ((periodic, Oblique.ConservedVars()), (periodic, Oblique.PrimitiveVars()), (line, Oblique.PrimitiveVars()))
    a = upwindOwned(upwindBlast(gridOf(), Oblique.VanLeer(), Oblique.Zerograd(); rv))
    u = upwindOwned(upwindBlast(gridOf(), UPWIND_VANLEER, Oblique.Zerograd(); rv))
    @test upwindRelative(a, u) < 2.0e-14
  end
  graded() = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, 0.5))
  @test upwindRelative(upwindOwned(upwindBlast(graded(), Oblique.VanLeer(), Oblique.Zerograd())),
                       upwindOwned(upwindBlast(graded(), UPWIND_VANLEER, Oblique.Zerograd()))) > 1.0e-3
  @test upwindRelative(upwindOwned(upwindBlast(zeroBox(), Oblique.VanLeer(), Oblique.SlipWall())),
                       upwindOwned(upwindBlast(zeroBox(), UPWIND_VANLEER, Oblique.SlipWall()))) > 1.0e-3
end

# Sod's or Lax's tube along x on 'grid', zero gradients at its ends and slip
# walls along it, run to 'tEnd'.
function upwindTube(grid, rec, WL, WR, tEnd; rv = Oblique.PrimitiveVars(),
                    gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  for s in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, s, s in (:left, :right) ? Oblique.Zerograd() : Oblique.SlipWall())
  end
  D = grid.dim
  physics = Oblique.Euler(dim = D, thermo = UPWIND_GAS)
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = rec, gradient = gradient, reconstructVars = rv)
  integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; cfl = 0.4, endPolicy = Oblique.LandOnEnd())
  for c = 1:grid.nCells
    W = Oblique.cellCentroid(grid, c)[1] < 0.5 ? WL : WR
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, W[1], vcat(W[2], zeros(D - 1)), W[3] / (W[1] * UPWIND_GAS.R),
                                   Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, tEnd)
  return integ
end

# The total variation a tube's density, velocity and pressure take beyond the
# exact solution's, each over its jump, both averaged into bins of width
# 'bin' along the tube, so that a mesh's scatter across it averages out: an
# oscillation adds variation, smearing none.
function upwindTubeExcess(integ, WL, WR, tEnd; bin = 1 / 64)
  grid = integ.grid
  L    = Oblique.layout(integ.physics)
  nb   = round(Int, 1 / bin)
  num, ex, vol = zeros(nb, 3), zeros(nb, 3), zeros(nb)
  for c in Oblique.ownedCells(grid)
    x = Oblique.cellCentroid(grid, c)[1]
    b = clamp(floor(Int, x * nb) + 1, 1, nb)
    v = Oblique.cellVolume(grid, c)
    e = exactRiemann(WL, WR, UPWIND_GAS.gamma, [x], 0.5, tEnd)
    for (k, u) in enumerate((integ.U[c, L.irho], integ.V[c, L.iu[1]], integ.V[c, L.iP]))
      num[b, k] += v * u
      ex[b, k]  += v * e[k][1]
    end
    vol[b] += v
  end
  keep = vol .> 0
  tv(a) = sum(abs, diff(a))
  return [(tv(num[keep, k] ./ vol[keep]) - tv(ex[keep, k] ./ vol[keep])) /
          (maximum(ex[keep, k] ./ vol[keep]) - minimum(ex[keep, k] ./ vol[keep])) for k = 1:3]
end

@asfunction @testset "the upwind gradient: a duct of unit section is the 1D box" begin
  # The same cells, faces and gradients: Sod's tube to round-off.
  sod = ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2)
  box  = upwindTube(Oblique.CartesianGrid([80], [0.0], [1.0]), UPWIND_VANLEER, sod...)
  duct = upwindTube(Oblique.UnstructGrid(range(0.0, 1.0, length = 81)), UPWIND_VANLEER, sod...)
  @test box.step == duct.step
  @test upwindRelative(upwindOwned(box), upwindOwned(duct)) < 1.0e-13
end

@asfunction @testset "the upwind gradient: the tubes monotone" begin
  # Sod's and Lax's tubes in the primitive variables with the face neighbours'
  # gradient: on the box the along-line run to round-off, and on a refined tree,
  # skewed quadrilaterals and OpenFOAM's polyhedra no more variation beyond the
  # exact solution's than Barth and Jespersen's limiter adds on the wide
  # stencil's gradient, within 0.02 of each jump.
  face = Oblique.LeastSquares(Oblique.FaceNeighbours())
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.25]; level = 6, maxLevel = 7,
                          refine = (x, l) -> 0.3 < x[1] < 0.7 && x[2] > 0.1)
  function skewed()
    vc = zeros(65, 9, 2)
    for i = 0:64, j = 0:8
      vc[i + 1, j + 1, 1] = i / 64 + 0.3 / 64 * sin(1.7 * j + 0.9 * i) * (0 < i < 64)
      vc[i + 1, j + 1, 2] = 0.125 * j / 8 + 0.025 / 8 * sin(2.1 * i) * (0 < j < 8)
    end
    return Oblique.UnstructGrid(vc)
  end
  tubes = (((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2), ((0.445, 0.698, 3.528), (0.5, 0.0, 0.571), 0.14))
  for (WL, WR, tEnd) in tubes
    box() = Oblique.CartesianGrid([64, 4], [0.0, 0.0], [1.0, 1 / 16])
    along = upwindTube(box(), Oblique.VanLeer(), WL, WR, tEnd; gradient = face)
    up    = upwindTube(box(), UPWIND_VANLEER, WL, WR, tEnd; gradient = face)
    @test along.step == up.step
    @test upwindRelative(upwindOwned(along), upwindOwned(up)) < 1.0e-12
    for (gridOf, bin) in ((tree, 1 / 64), (skewed, 1 / 64), (() -> Oblique.readPolyMesh(foamFixture("dualCube8")), 1 / 8))
      vl = upwindTubeExcess(upwindTube(gridOf(), UPWIND_VANLEER, WL, WR, tEnd; gradient = face), WL, WR, tEnd; bin)
      bj = upwindTubeExcess(upwindTube(gridOf(), Oblique.BarthJespersen(), WL, WR, tEnd), WL, WR, tEnd; bin)
      @test all(vl .<= bj .+ 0.02)
    end
  end
end

@asfunction @testset "the upwind gradient: a blast keeps its mirror symmetry" begin
  # Each face's factor is a function of its own ratio and its centroid's offset,
  # which a mirror maps to the mirrored face's, so a blast at rest in the
  # middle of a box of slip walls keeps its mirror symmetries to round-off, on
  # the box and on a tree refined symmetrically, under Osher's limiter too.
  function blastAtRest(grid, rec)
    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
    physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = rec,
                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = Oblique.PrimitiveVars())
    integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; cfl = 0.4)
    for c = 1:grid.nCells
      hot = sum(abs2, Oblique.cellCentroid(grid, c) .- 0.5) < 0.15^2
      rho = hot ? 2.0 : 1.0
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0],
                                     (hot ? 1.0e6 : 1.0e5) / (rho * TEST_GAS.R), Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:30; Oblique.step!(integ, Inf); end
    return integ
  end
  # The largest difference of the density between a cell and its image under
  # 'mirror', over the density's largest value.
  function asymmetry(integ, mirror)
    g   = integ.grid
    key(x) = round.(x; digits = 10)
    at  = Dict(key(Oblique.cellCentroid(g, c)) => c for c in Oblique.ownedCells(g))
    rho = view(integ.U, :, 1)
    return maximum(abs(rho[c] - rho[at[key(mirror(Oblique.cellCentroid(g, c)))]]) for c in Oblique.ownedCells(g)) /
           maximum(rho)
  end
  mirrors = (x -> [1 - x[1], x[2]], x -> [x[1], 1 - x[2]], x -> [x[2], x[1]])
  for gridOf in (() -> Oblique.CartesianGrid([24, 24], [0.0, 0.0], [1.0, 1.0]), upwindTree),
      rec in (UPWIND_VANLEER, Oblique.Osher(ratio = Oblique.UpwindGradient()))
    integ = blastAtRest(gridOf(), rec)
    @test all(asymmetry(integ, m) < 1.0e-14 for m in mirrors)
  end
end

@asfunction @testset "the upwind gradient: its halo, its signature and a restart continued" begin
  # It reads the gradients of both cells of every face of an owned cell, so its
  # halo is one beyond the reach of the ratio's gradient; the restart signature
  # names the ratio, a file of the ratio along the line is refused, and a run
  # stopped, written, read and continued is the uninterrupted run bit for bit.
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  for gs in (Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.LeastSquares(Oblique.WideNeighbours()))
    rec = Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = gs))
    problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = rec,
                                                    gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
    @test Oblique.haloDepth(problem, Oblique.SSPRK3()) == 1 + Oblique.gradientReach(gs) == 2
  end
  mktempdir() do dir
    box() = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    write9(integ, n) = integ.step == 9 && Oblique.writeRestart(integ, dir)
    a = upwindBlast(box(), UPWIND_VANLEER, Oblique.SlipWall(); steps = 16)
    b = upwindBlast(box(), UPWIND_VANLEER, Oblique.SlipWall(); steps = 9,
                    callbacks = (Oblique.Callback(Oblique.EveryStep(1), write9),))
    @test occursin("limiter VanLeer{UpwindGradient{LeastSquares{FaceNeighbours}}}", Oblique.equationSignature(b))
    c = upwindBlast(box(), UPWIND_VANLEER, Oblique.SlipWall(); steps = 0)
    Oblique.readRestart!(c, dir, 9)
    for _ = 1:7; Oblique.step!(c, Inf); end
    @test c.t === a.t && c.step == a.step
    @test upwindOwned(c) == upwindOwned(a)
    along = upwindBlast(box(), Oblique.VanLeer(), Oblique.SlipWall(); steps = 0)
    @test occursin("A strategy that selects the equation's behaviour differs",
                   refusalOf(() -> Oblique.readRestart!(along, dir, 9)))
  end
end

# The ratio reads a gradient of its own, the face neighbours' unless it states
# another, and not the space's: a run is the same bit for bit whatever the
# space's gradient, and another under the ratio's wide gradient. The halo is
# one beyond the ratio's gradient's reach, a gradient the mesh refuses is
# refused through the ratio, and the signature names it.
@asfunction @testset "the upwind gradient: the ratio's own gradient" begin
  face, wide = Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.LeastSquares(Oblique.WideNeighbours())
  @test Oblique.UpwindGradient() === Oblique.UpwindGradient(gradient = face)
  @test isbits(Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = wide)))
  @test Oblique.VanLeer(ratio = Oblique.UpwindGradient()).ratio.gradient === face

  run(rec, gs) = upwindOwned(upwindBlast(upwindTree(), rec, Oblique.SlipWall(); steps = 10, gradient = gs))
  base = run(UPWIND_VANLEER, face)
  @test run(UPWIND_VANLEER, wide) == base
  @test run(Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = face)), wide) == base
  @test upwindRelative(base, run(Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = wide)), face)) > 1.0e-6

  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  problemOf(rec) = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = rec,
                                                         gradient = face))
  central = Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = Oblique.CentralDifference(4)))
  @test Oblique.haloDepth(problemOf(UPWIND_VANLEER), Oblique.SSPRK3()) == 2
  @test Oblique.haloDepth(problemOf(central), Oblique.SSPRK3()) == 3
  tree = upwindTree()
  for s in keys(tree.boundaryGroup); Oblique.setBC!(tree, s, Oblique.SlipWall()); end
  msg = refusalOf(() -> testRun(problemOf(central), Oblique.SSPRK3(), tree))
  @test occursin("CentralDifference", msg)

  sig(rec) = Oblique.equationSignature(problemOf(rec), Oblique.SSPRK3(), Float64, 2)
  @test occursin("; limiter VanLeer{UpwindGradient{LeastSquares{WideNeighbours}}}; ",
                 sig(Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = wide))))
  @test sig(UPWIND_VANLEER) != sig(Oblique.VanLeer(ratio = Oblique.UpwindGradient(gradient = wide)))
end

@asfunction @testset "the upwind gradient: decomposed bit for bit" begin
  # Every rank computes the gradients of its owned cells and their face
  # neighbours from a halo of two, so two and four ranks of the box, a refined
  # tree and skewed quadrilaterals are the serial run on every owned cell.
  run(g) = upwindBlast(g, UPWIND_VANLEER, Oblique.SlipWall(); steps = 10,
                       gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  serialOf(gridOf) = (integ = run(gridOf());
                      Dict(Oblique.globalCellId(integ.grid, c) => integ.U[c, :] for c in Oblique.ownedCells(integ.grid)))
  pieces = (
    (() -> Oblique.CartesianGrid([24, 20], [0.0, 0.0], [1.0, 1.0]),
     n -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([24, 20], [0.0, 0.0], [1.0, 1.0]; nRanks = n,
                                                       procs = n == 2 ? (2, 1) : (2, 2), haloDepth = 2))),
    (upwindTree, n -> Oblique.loopbackOctreeGrids(upwindTree(), Oblique.mortonPartition(upwindTree(), n); haloDepth = 2)),
    (upwindSkewed, n -> Oblique.loopbackUnstructGrids(upwindSkewed(), Oblique.bisectionPartition(upwindSkewed(), n);
                                                  haloDepth = 2)))
  for (gridOf, cut) in pieces
    ref = serialOf(gridOf)
    for n in (2, 4)
      grids, world = cut(n)
      integs = Vector{Any}(undef, n)
      Oblique.lockstep(world) do r
        integs[r] = run(grids[r])
      end
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)] for r = 1:n for c in Oblique.ownedCells(grids[r]))
    end
  end
end

@asfunction @testset "the upwind gradient: a cut cell first order, a gas at rest at rest" begin
  # A cut cell takes no gradient, so its faces take its own state, and a gas at
  # rest around a cut cylinder stays at rest to round-off.
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = UPWIND_VANLEER,
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5], 0.17); names = :body)
  for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
  integ = testRun(problem, Oblique.SSPRK3(), grid; cfl = 0.4)
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0 + 0.1 * x[1], [0.0, 0.0], 1.0e5 / TEST_GAS.R,
                                   Float64[])
  end
  Oblique.sync!(integ)
  nf = Oblique.nComputedFaces(grid)
  UL, UR = zeros(nf, 4), zeros(nf, 4)
  Oblique.reconstructStage!(UPWIND_VANLEER, UL, UR, grid, nothing, integ.U, integ.V, 0.0, false, problem,
                        integ.data.ws, integ.exec)
  cut = [f for f = 1:nf if Oblique.isCutCell(grid, Oblique.LCell(grid, f)) && Oblique.isOwned(grid, Oblique.LCell(grid, f))]
  @test !isempty(cut)
  @test all(UL[f, 1] == integ.U[Oblique.LCell(grid, f), 1] for f in cut)
  for c = 1:grid.nCells
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [0.0, 0.0], 1.0e5 / TEST_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  for _ = 1:5; Oblique.step!(integ, Inf); end
  own = [c for c in Oblique.ownedCells(grid) if Oblique.cellVolume(grid, c) > 0]
  @test maximum(abs(integ.U[c, 1] - 1.0) for c in own) < 1.0e-13
end

@asfunction @testset "the upwind gradient: its loop bodies could run on a device" begin
  # Every loop body admissible, allocating nothing and widening nothing in
  # 'Float32', on a refined tree, skewed quadrilaterals and the box, beside
  # walls and openings.
  for (gridOf, T) in ((upwindTree, Float64), (upwindSkewed, Float32),
                      (() -> Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]), Float32)),
      bc in (Oblique.SlipWall(), Oblique.Outlet(pressure = 1.0e5))
    checked = Oblique.CheckedExec()
    upwindBlast(gridOf(), UPWIND_VANLEER, bc; steps = 3, exec = checked, T = T, rv = Oblique.PrimitiveVars())
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# ---------------------------------------------------------------------------
# Where a multidimensional limiter bounds a gradient, and a gradient limited
# direction by direction: the vertices, the default and the limiter as it was,
# or the faces' centroids, OpenFOAM's 'cellLimited'; one factor, or
# 'MultiDirectional', OpenFOAM's 'cellMDLimited'; and OpenFOAM's coefficient
# that widens the bound.

const FACE_POINTS    = Oblique.FaceCentroids()
const BOUND_LIMITERS = (Oblique.BarthJespersen(points = FACE_POINTS), Oblique.MultiDirectional(Oblique.BarthJespersen()),
                        Oblique.MultiDirectional(Oblique.BarthJespersen(points = FACE_POINTS)),
                        Oblique.BarthJespersen(points = FACE_POINTS, coefficient = 0.5))

@asfunction @testset "the multidimensional limiters: the defaults as they were, the rest named" begin
  # Barth and Jespersen's and Venkatakrishnan's limiters bound at the vertices
  # with the neighbours' range itself unless the driver states otherwise, and
  # their names in a restart's signature are the strings written before; a
  # point, a coefficient or MultiDirectional stated is named, so a file of one
  # is refused under another.
  @test Oblique.BarthJespersen() === Oblique.BarthJespersen(points = Oblique.Vertices(), coefficient = 1.0)
  @test Oblique.Venkatakrishnan(0.3) === Oblique.Venkatakrishnan(0.3; points = Oblique.Vertices(), coefficient = 1)
  @test all(isbits, (Oblique.BarthJespersen(), Oblique.Venkatakrishnan(0.3), BOUND_LIMITERS...))
  sig(rec) = Oblique.equationSignature(eulerProblem(2; reconstruction = rec), Oblique.MUSCLHancock(), Float64, 2)
  @test sig(Oblique.BarthJespersen()) ==
        "Euler; dim 2; scalars 0; float Float64; thermo IdealGas{Float64}; source NoSource; " *
        "transport Inviscid; FiniteVolume; flux RoeFlux; reconstruct ConservedVars; limiter BarthJespersen; " *
        "gradient LeastSquares{WideNeighbours}; faceGradient Uncorrected; boundary FaceBoundary; " *
        "march MUSCLHancock"
  named = ((Oblique.Venkatakrishnan(0.3), "Venkatakrishnan{Float64}"),
           (Oblique.CENO(), "CENO{BarthJespersen,WideNeighbours}"),
           (Oblique.CWENOZ(fallback = Oblique.Venkatakrishnan(0.3)), "CWENOZ{Venkatakrishnan{Float64},WideNeighbours}"),
           (Oblique.BarthJespersen(points = FACE_POINTS), "BarthJespersen{FaceCentroids,1.0}"),
           (Oblique.BarthJespersen(coefficient = 0.5), "BarthJespersen{Vertices,0.5}"),
           (Oblique.Venkatakrishnan(0.3; points = FACE_POINTS), "Venkatakrishnan{Float64,FaceCentroids,1.0}"),
           (Oblique.MultiDirectional(Oblique.BarthJespersen()), "MultiDirectional{BarthJespersen}"),
           (Oblique.MultiDirectional(Oblique.BarthJespersen(points = FACE_POINTS)),
            "MultiDirectional{BarthJespersen{FaceCentroids,1.0}}"),
           (Oblique.CENO(fallback = Oblique.MultiDirectional(Oblique.BarthJespersen())),
            "CENO{MultiDirectional{BarthJespersen},WideNeighbours}"))
  for (rec, name) in named
    @test occursin("; limiter $name; ", sig(rec))
  end
  sigs = [sig(rec) for rec in (Oblique.BarthJespersen(), BOUND_LIMITERS...)]
  @test allunique(sigs)
  piso = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                     Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                            gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  @test occursin("; convection LinearUpwind{BarthJespersen,Advective}; ",
                 Oblique.equationSignature(piso, Oblique.PISO(), Float64, 2))

  @test occursin("lies in (0, 1]", refusalOf(() -> Oblique.BarthJespersen(coefficient = 0.0)))
  @test occursin("lies in (0, 1]", refusalOf(() -> Oblique.Venkatakrishnan(0.3; coefficient = 1.5)))
  @test occursin("takes BarthJespersen(...), not MultiDirectional",
                 refusalOf(() -> Oblique.MultiDirectional(Oblique.MultiDirectional(Oblique.BarthJespersen()))))
  @test occursin("not VanLeer", refusalOf(() -> Oblique.MultiDirectional(Oblique.VanLeer())))
  @test occursin("takes BarthJespersen(...), not Venkatakrishnan",
                 refusalOf(() -> Oblique.MultiDirectional(Oblique.Venkatakrishnan(0.3))))
  # A prolongation bounds a refined cell's children at their centroids, one
  # factor a cell, and states no points, coefficient or direction.
  @test Oblique.LimitedLinear().limiter === Oblique.BarthJespersen()
  @test Oblique.LimitedLinear(limiter = Oblique.Venkatakrishnan(0.3)).limiter === Oblique.Venkatakrishnan(0.3)
  for rec in BOUND_LIMITERS
    @test occursin("takes BarthJespersen() or Venkatakrishnan(K) as they are",
                   refusalOf(() -> Oblique.LimitedLinear(limiter = rec)))
  end
end

@asfunction @testset "the multidimensional limiters: one cell's bound by hand" begin
  # A unit square cell at the origin, its value 0 within [-1, 1]: Barth and
  # Jespersen's factor at the vertices and at the faces' centroids; the
  # multidirectional limiter removing only the excess along the face it passes,
  # '(bound - d.G) d / |d|^2', OpenFOAM's; and the coefficient 1/2 widening the
  # range by its width on each side.
  vertices = (SV{2,Float64}((-0.5, -0.5)), SV{2,Float64}((0.5, -0.5)), SV{2,Float64}((-0.5, 0.5)),
              SV{2,Float64}((0.5, 0.5)))
  faces    = (SV{2,Float64}((-0.5, 0.0)), SV{2,Float64}((0.5, 0.0)), SV{2,Float64}((0.0, -0.5)),
              SV{2,Float64}((0.0, 0.5)))
  origin   = SV{2,Float64}((0.0, 0.0))
  limited(rec, G, points) = Oblique.limitedGradient(rec, SV{2,Float64}(G), 0.0, -1.0, 1.0, 4, i -> points[i], origin)
  bj, bjFaces = Oblique.BarthJespersen(), Oblique.BarthJespersen(points = FACE_POINTS)
  @test limited(bj, (2.0, 1.0), vertices) ≈ SV{2,Float64}((4 / 3, 2 / 3))
  @test limited(bjFaces, (2.0, 1.0), faces) == SV{2,Float64}((2.0, 1.0))
  @test limited(bjFaces, (3.0, 1.0), faces) ≈ SV{2,Float64}((2.0, 2 / 3))
  @test limited(Oblique.MultiDirectional(bjFaces), (3.0, 1.0), faces) == SV{2,Float64}((2.0, 1.0))
  @test limited(Oblique.MultiDirectional(bjFaces), (3.0, -5.0), faces) == SV{2,Float64}((2.0, -2.0))
  @test limited(Oblique.MultiDirectional(bj), (1.0, 1.0), vertices) == SV{2,Float64}((1.0, 1.0))
  @test limited(Oblique.MultiDirectional(bj), (3.0, 1.0), vertices) ≈ SV{2,Float64}((2.0, 0.0))
  wide = Oblique.BarthJespersen(points = FACE_POINTS, coefficient = 0.5)
  @test limited(wide, (5.0, 1.0), faces) == SV{2,Float64}((5.0, 1.0))
  @test limited(wide, (8.0, 1.0), faces) ≈ SV{2,Float64}((6.0, 0.75))
  @test limited(Oblique.MultiDirectional(wide), (8.0, 1.0), faces) ≈ SV{2,Float64}((6.0, 1.0))
end

@asfunction @testset "the multidimensional limiters: a linear field exact at every face of every mesh" begin
  # A linear field's values at the vertices and the faces' centroids lie within
  # its neighbours' range wherever the least-squares gradient is exact, so
  # Barth and Jespersen's factor is one at either, no point passes the bound
  # under MultiDirectional, and a widened bound passes it too: every face state
  # of an owned cell beside no condition is the field's at the face's centroid,
  # on the box, a graded box, the 1D box, a duct, uniform, refined and cut trees,
  # skewed quadrilaterals, and in 3D on the box, a refined tree and OpenFOAM's
  # hexahedra, prisms and polyhedra.
  meshes = (("box", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])),
            ("graded box", () -> Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0]; grading = (3.0, 0.5))),
            ("1D box", () -> Oblique.CartesianGrid([20], [0.0], [1.0])),
            ("duct", () -> Oblique.UnstructGrid(upwindLine())),
            ("uniform tree", () -> Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4)),
            ("refined tree", upwindTree), ("skewed quadrilaterals", upwindSkewed),
            ("cut tree", () -> (g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5);
                                Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.17); names = :body); g)),
            ("box 3D", () -> Oblique.CartesianGrid([8, 8, 8], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])),
            ("refined tree 3D", () -> Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 2, maxLevel = 4,
                                                     refine = (x, l) -> sum(abs2, x .- 0.5) < 0.12)),
            ("skewed3D", () -> Oblique.readPolyMesh(foamFixture("skewed3D"))),
            ("prisms3D", () -> Oblique.readPolyMesh(foamFixture("prisms3D"))),
            ("polyhedra3D", () -> Oblique.readPolyMesh(foamFixture("polyhedra3D"))))
  for (name, gridOf) in meshes
    @testset "$name" begin
      for rec in BOUND_LIMITERS
        worst, n = upwindLinearError(gridOf(), rec)
        @test n > 30
        @test worst < 1.0e-15
      end
    end
  end
end

@asfunction @testset "the multidimensional limiters: a blast keeps its mirror symmetries" begin
  # A blast at rest in the middle of a box of slip walls keeps its three
  # mirror symmetries to round-off under Barth and Jespersen's bound at the
  # faces' centroids, on the box and on a tree refined symmetrically: one factor
  # a cell, the smallest over its points whatever their order. MultiDirectional
  # corrects its points one after another, which on the box commute, each
  # face's or opposite vertex's offset parallel or orthogonal to every other's,
  # so it keeps them too; across a coarse-fine face they do not commute.
  function blastAtRest(grid, rec)
    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.SlipWall()); end
    physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
    space = Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = rec,
                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
    integ = testRun(Oblique.Problem(physics, space), Oblique.MUSCLHancock(), grid; cfl = 0.5)
    for c = 1:grid.nCells
      hot = sum(abs2, Oblique.cellCentroid(grid, c) .- 0.5) < 0.15^2
      rho = hot ? 1.0 : 0.125
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0],
                                     (hot ? 1.0e6 : 1.0e5) / (rho * TEST_GAS.R), Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:60; Oblique.step!(integ, Inf); end
    return integ
  end
  function asymmetry(integ, mirror)
    g   = integ.grid
    key(x) = round.(x; digits = 10)
    at  = Dict(key(Oblique.cellCentroid(g, c)) => c for c in Oblique.ownedCells(g))
    rho = view(integ.U, :, 1)
    return maximum(abs(rho[c] - rho[at[key(mirror(Oblique.cellCentroid(g, c)))]]) for c in Oblique.ownedCells(g)) /
           maximum(rho)
  end
  mirrors = (x -> [1 - x[1], x[2]], x -> [x[1], 1 - x[2]], x -> [x[2], x[1]])
  box() = Oblique.CartesianGrid([32, 32], [0.0, 0.0], [1.0, 1.0])
  for (gridOf, recs) in ((box, BOUND_LIMITERS), (upwindTree, (Oblique.BarthJespersen(points = FACE_POINTS),)))
    for rec in recs
      integ = blastAtRest(gridOf(), rec)
      @test all(asymmetry(integ, m) < 1.0e-14 for m in mirrors)
      @test minimum(integ.U[Oblique.ownedCells(integ.grid), 1]) > 0.0
    end
  end
end

# The isentropic vortex convected at (1, 1) across a periodic box of side 10,
# reaching across its sides through a halo, under SSPRK3 and HLLC from the
# wide stencil's gradient limited by 'rec': its density's L1 error at t = 2.
function boundVortexError(rec, N)
  physics = Oblique.Euler(dim = 2, thermo = UPWIND_GAS)
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = rec,
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  g = Oblique.partitionedGrid(Oblique.CartesianDecomposition([N, N], [0.0, 0.0], [10.0, 10.0]; nRanks = 1,
                                                     haloDepth = Oblique.haloDepth(problem, Oblique.SSPRK3()),
                                                     periodic = (true, true)), 0)
  integ = testRun(problem, Oblique.SSPRK3(), g; cfl = 0.4, endPolicy = Oblique.LandOnEnd())
  gm, e = UPWIND_GAS.gamma, 5.0
  function vortex(x, t)
    d  = mod.(x .- 5.0 .- t .+ 5.0, 10.0) .- 5.0
    r2 = sum(abs2, d)
    T  = 1 - (gm - 1) * e^2 / (8 * gm * pi^2) * exp(1 - r2)
    du = e / (2pi) * exp((1 - r2) / 2)
    return T^(1 / (gm - 1)), [1 - du * d[2], 1 + du * d[1]], T
  end
  for c = 1:g.nCells
    rho, vel, T = vortex(Oblique.cellCentroid(g, c), 0.0)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, vel, T / UPWIND_GAS.R, Float64[])
  end
  Oblique.sync!(integ)
  Oblique.solve!(integ, 2.0)
  own = Oblique.ownedCells(g)
  return sum(abs(integ.U[c, 1] - vortex(Oblique.cellCentroid(g, c), 2.0)[1]) for c in own) / length(own)
end

@asfunction @testset "the multidimensional limiters: the isentropic vortex nearer than at the vertices" begin
  # The vortex across a periodic box of side 10 to t = 2 under SSPRK3 and HLLC:
  # bounded at the faces' centroids, which a smooth field passes more often than
  # its vertices, its density's L1 error at 64 cells a side is a tenth below
  # Barth and Jespersen's at the vertices, and multidirectionally at the
  # vertices a twentieth.
  err(rec) = boundVortexError(rec, 64)
  vertices = err(Oblique.BarthJespersen())
  @test err(Oblique.BarthJespersen(points = FACE_POINTS)) < 0.92 * vertices
  @test err(Oblique.MultiDirectional(Oblique.BarthJespersen(points = FACE_POINTS))) < 0.92 * vertices
  @test err(Oblique.MultiDirectional(Oblique.BarthJespersen())) < 0.97 * vertices
end

@asfunction @testset "the multidimensional limiters: decomposed bit for bit" begin
  # A cell's points are its vertices or its faces in its own order, the same on
  # every rank, and its envelope is its wide neighbours', so two and four ranks
  # of the box, a refined tree and skewed quadrilaterals are the serial run on
  # every owned cell under the multidirectional limiter at the faces' centroids.
  rec = Oblique.MultiDirectional(Oblique.BarthJespersen(points = FACE_POINTS))
  run(g) = upwindBlast(g, rec, Oblique.SlipWall(); steps = 10, gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  serialOf(gridOf) = (integ = run(gridOf());
                      Dict(Oblique.globalCellId(integ.grid, c) => integ.U[c, :] for c in Oblique.ownedCells(integ.grid)))
  pieces = (
    (() -> Oblique.CartesianGrid([24, 20], [0.0, 0.0], [1.0, 1.0]),
     n -> Oblique.loopbackGrids(Oblique.CartesianDecomposition([24, 20], [0.0, 0.0], [1.0, 1.0]; nRanks = n,
                                                       procs = n == 2 ? (2, 1) : (2, 2), haloDepth = 2))),
    (upwindTree, n -> Oblique.loopbackOctreeGrids(upwindTree(), Oblique.mortonPartition(upwindTree(), n); haloDepth = 2)),
    (upwindSkewed, n -> Oblique.loopbackUnstructGrids(upwindSkewed(), Oblique.bisectionPartition(upwindSkewed(), n);
                                                  haloDepth = 2)))
  for (gridOf, cut) in pieces
    ref = serialOf(gridOf)
    for n in (2, 4)
      grids, world = cut(n)
      integs = Vector{Any}(undef, n)
      Oblique.lockstep(world) do r
        integs[r] = run(grids[r])
      end
      @test all(integs[r].U[c, :] == ref[Oblique.globalCellId(grids[r], c)] for r = 1:n for c in Oblique.ownedCells(grids[r]))
    end
  end
end

@asfunction @testset "the multidimensional limiters: a restart continued, its signature naming the points" begin
  # A run stopped, written, read and continued is the uninterrupted run bit for
  # bit, at the faces' centroids by one factor and direction by direction in a
  # widened range, and a file of Barth and Jespersen's limiter at the vertices
  # is refused by either.
  for (rec, name) in ((Oblique.BarthJespersen(points = FACE_POINTS), "BarthJespersen{FaceCentroids,1.0}"),
                      (Oblique.MultiDirectional(Oblique.BarthJespersen(points = FACE_POINTS, coefficient = 0.5)),
                       "MultiDirectional{BarthJespersen{FaceCentroids,0.5}}"))
    mktempdir() do dir
      box() = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
      write9(integ, n) = integ.step == 9 && Oblique.writeRestart(integ, dir)
      a = upwindBlast(box(), rec, Oblique.SlipWall(); steps = 16)
      b = upwindBlast(box(), rec, Oblique.SlipWall(); steps = 9, callbacks = (Oblique.Callback(Oblique.EveryStep(1), write9),))
      @test occursin("limiter " * name, Oblique.equationSignature(b))
      c = upwindBlast(box(), rec, Oblique.SlipWall(); steps = 0)
      Oblique.readRestart!(c, dir, 9)
      for _ = 1:7; Oblique.step!(c, Inf); end
      @test c.t === a.t && c.step == a.step
      @test upwindOwned(c) == upwindOwned(a)
      vertices = upwindBlast(box(), Oblique.BarthJespersen(), Oblique.SlipWall(); steps = 0)
      @test occursin("A strategy that selects the equation's behaviour differs",
                     refusalOf(() -> Oblique.readRestart!(vertices, dir, 9)))
    end
  end
end

@asfunction @testset "the multidimensional limiters: their loop bodies could run on a device" begin
  # Every loop body admissible, allocating nothing and widening nothing in
  # 'Float32', the coefficient's widening included, on a refined tree, skewed
  # quadrilaterals and the box, beside walls and openings.
  recs = (Oblique.MultiDirectional(Oblique.BarthJespersen(points = FACE_POINTS)),
          Oblique.BarthJespersen(points = FACE_POINTS, coefficient = 0.5))
  for (gridOf, T) in ((upwindTree, Float64), (upwindSkewed, Float32),
                      (() -> Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0]), Float32)),
      bc in (Oblique.SlipWall(), Oblique.Outlet(pressure = 1.0e5)), rec in recs
    checked = Oblique.CheckedExec()
    upwindBlast(gridOf(), rec, bc; steps = 3, exec = checked, T = T, rv = Oblique.PrimitiveVars(),
                gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
    rep = checked.report
    @test isempty(rep.captures) && isempty(rep.dispatch) && isempty(rep.widened)
    @test isempty(Oblique.allocatingKernels(rep))
    @test Oblique.admissible(rep)
  end
end

# ---------------------------------------------------------------------------
@asfunction @testset "Reacting Euler" begin
  r = shockTube(scheme=Oblique.EulerExplicit(), flux=Oblique.RoeFlux(),
                reconstruction=Oblique.Minmod(), dim=1, nSteps=10, reacting=true)
  @test r.finite && r.positiveP && r.positiveRho
  @test abs(r.massDrift) < 1e-10          # reaction does not create mass

  integ, grid = r.integ, r.integ.grid
  physics = integ.physics
  L = Oblique.layout(physics)
  Y = integ.V[Oblique.ownedFlags(grid), L.iY[1]]
  @test all(-1e-12 .<= Y .<= 1.0 + 1e-12)

  # constrainU! must pull an out-of-range progress variable back into [0,1]
  U = copy(integ.U)
  U[5, L.irhoY[1]] =  10.0 * U[5, L.irho]
  U[6, L.irhoY[1]] = -10.0 * U[6, L.irho]
  Oblique.constrainU!(physics, U, Oblique.allMask, Oblique.SerialExec())
  @test U[5, L.irhoY[1]] ≈ U[5, L.irho]
  @test U[6, L.irhoY[1]] == 0.0

  # for a non-reacting gas it is a no-op
  physI = Oblique.Euler(dim = 1, thermo = TEST_GAS)
  Ui = rand(10, Oblique.nVars(physI)) .+ 1.0
  Ui0 = copy(Ui)
  Oblique.constrainU!(physI, Ui, Oblique.allMask, Oblique.SerialExec())
  @test Ui == Ui0
end
