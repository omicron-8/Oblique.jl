# A shock that travels, on a mesh that travels with it.
#
# The example for a regrid that gives cells back. A planar Mach 2 shock crosses
# a 1 m box into a dense circular region, the bubble, held three times the
# ambient density at the same pressure. The left end holds the post-shock state
# ('Inlet'), the other sides are walls, and the mesh runs from level 4 to level
# 7 (7.8 mm), refined on Lohner's indicator of the density. A front that crosses
# the box has no static bracket: the corridor it traverses is the box.
#
# WHAT IT MEASURES:
#
#   run                              cells, end   xShock   xFine
#   control, no bubble, eps 0.06       1576        0.699    0.697
#   control, no bubble, eps 0.04       2824        0.699    0.534
#   control, no bubble, eps 0.02       3322        0.699    0.452
#
#   against the uniform level-7 run, 16384 cells:   median    worst bin   cells
#   density criterion                               0.0066    11.7%       2692
#   pressure criterion                              0.0118    10.5%       2728
#
# - 'xShock' is where the pressure jump is, from the solution, and 'xFine' the
#   mean position of the finest cells, from the mesh. Without the bubble they
#   end less than a fine cell apart, on a mesh that went from 1936 cells to
#   1576 while the front crossed six tenths of the box.
# - The bubble is a contact, a jump in density at uniform pressure, and Lohner's
#   indicator of the pressure is zero across it until the shock arrives: the
#   pressure criterion builds 1936 cells at the start against 3538, and ends
#   with more cells and a median 1.8 times worse.
# - Lohner's 'epsilon' decides what counts as a ripple. Launching a shock from
#   a step and the mesh's own coarse-fine faces make ripples that are not
#   advected, and at a small 'epsilon' fine cells stay parked at the launch
#   point while the shock moves on.
# - 'mBal' is what is in the box, less what was there at the start and what
#   the inlet admitted in closed form, over the initial mass: 1e-14 to 3e-13
#   until the inlet's column coarsens, at 0.46 ms, and about 2e-10 after. 'eBal',
#   the same for energy, reaches 5e-3, because the subsonic inlet imposes
#   density and velocity and leaves the pressure to the interior, so the energy
#   flux, with its P*u term, is not exact. The inflow is close to sonic, its
#   leaving wave slow to carry a disturbance out, and the coarser column's
#   cells stray 0.2% to 0.4% from the post-shock state; reconstructed at first
#   order beside the inlet ('CellBoundary') they stray a tenth as far, and the
#   balances read 3e-13 and 5e-5.
# - With one gas, the denser bubble is a cold one, 117 K against 350 K.
#
# The default run, with the controls and the comparison, takes about
# forty-five seconds.

using Oblique

const LEN     = 1.0             # m, square domain
const T_END   = 8.0e-4          # s

const BASELEVEL = 4             #  16 x 16 background, cells of 6.25 cm
const MAXLEVEL  = 7             # 128 x 128 at the shock, cells of 7.8 mm

const XSHOCK  = 0.10            # m, where the shock plane starts
const MACH    = 2.0             # shock Mach number, into the ambient gas
const BUBBLE  = (0.45, 0.5*LEN) # m, centre of the dense region
const RBUB    = 0.13            # m
const RHO_BUB = 3.0             # kg/m3, against 1.0 ambient

# Ambient state ahead of the shock
const P_AMB   = 1.0e5           # Pa
const RHO_AMB = 1.0             # kg/m3

# The physics and its discretisation, the marching scheme and the step control,
# shared by every run in this file. A threaded run is one keyword of 'init',
# 'exec = Oblique.ThreadedExec()', with julia -t N.
const PROBLEM = Oblique.Problem(
    Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4)),
    Oblique.FiniteVolume(flux           = Oblique.RoeFlux(),
                     reconstruction = Oblique.Venkatakrishnan(0.3),
                     gradient       = Oblique.LeastSquares(Oblique.WideNeighbours())))   # face + vertex neighbours
const SCHEME  = Oblique.MUSCLHancock()
const CONTROL = Oblique.StepControl(cfl = 0.44, endPolicy = Oblique.LandOnEnd())    # land exactly on T_END
const L       = Oblique.layout(PROBLEM.physics)                                # the columns of U and V
const GAS     = PROBLEM.physics.thermo

# The Rankine-Hugoniot state behind a normal shock, in the lab frame, so the
# initial step launches a shock alone, with no contact or expansion to refine.
function postShock(M)
  g   = GAS.gamma
  a1  = Oblique.soundSpeed(GAS; rho = RHO_AMB, p = P_AMB, T = P_AMB / (RHO_AMB * GAS.R), Y = Oblique.SmallVec())
  rho = RHO_AMB * ((g+1)*M^2) / ((g-1)*M^2 + 2)
  P   = P_AMB   * (2*g*M^2 - (g-1)) / (g+1)
  us  = M * a1                       # shock speed
  u   = us * (1 - RHO_AMB/rho)       # gas speed behind it
  return rho, u, P, us
end

# The adaptation knows no shock speed or direction and nothing of the bubble.
# The field is the density, which sees the contact. At CFL 0.44 the shock moves
# about a quarter of a fine cell a step, so two buffer layers cover the four
# steps between regrids; 'minLevel = BASELEVEL' lets the mesh give cells back;
# and 'epsilon', Lohner's noise filter, moves with the thresholds, both
# deciding how small a wiggle counts (the header's table).
function makeAdaptation(; field = :density, epsilon = 0.06,
                          refineAbove = 0.15, coarsenBelow = 0.05)
  rhoOf(state) = view(state.U, :, L.irho)
  pOf(  state) = view(state.V, :, L.iP)
  crit = field === :density  ? Oblique.LohnerCriterion(rhoOf; epsilon) :
         field === :pressure ? Oblique.LohnerCriterion(pOf;   epsilon) :
         error("unknown criterion field $field, expected :density or :pressure")
  return Oblique.Adaptation(
      criterion    = crit         ,
      minLevel     = BASELEVEL    ,
      maxLevel     = MAXLEVEL     ,
      refineAbove  = refineAbove  ,
      coarsenBelow = coarsenBelow ,
      bufferLayers = 2            ,
      interval     = 4            ,
      prolongation = Oblique.LimitedLinear(),
      )
end

# The analytic initial condition on whatever mesh the run has, re-applied after
# each pass of the initial adaptation.
function initialise!(integ; bubble = true)
  grid  = integ.grid
  Cv, R = GAS.Cv, GAS.R
  rho2, u2, P2, _ = postShock(MACH)

  U = integ.U
  for c = 1:grid.nCells
    p = Oblique.cellCentroid(grid, c)

    if p[1] < XSHOCK
      rho, u, P = rho2, u2, P2                    # driven gas, behind the shock
    else
      inBubble = bubble &&
                 (p[1]-BUBBLE[1])^2 + (p[2]-BUBBLE[2])^2 <= RBUB^2
      rho, u, P = (inBubble ? RHO_BUB : RHO_AMB), 0.0, P_AMB
    end

    U[c, L.irho]      = rho
    U[c, L.irhou[1]]  = rho * u
    U[c, L.irhou[2]]  = 0.0
    U[c, L.irhoEt]    = rho * (Cv * P/(rho*R) + 0.5*u^2)
  end
  Oblique.sync!(integ)
  return
end

# A conserved total on a mesh of several cell sizes is weighted by volume.
weightedTotal(grid, U, k) =
  sum(U[c,k] * Oblique.cellVolume(grid, c) for c = 1:grid.nCells if Oblique.isOwned(grid, c))

# What the inlet admits per second and unit depth: the mass flux and the
# total-enthalpy flux of the held post-shock state across the left face, which
# the balances subtract.
function inletFluxes()
  Cv, R = GAS.Cv, GAS.R
  rho2, u2, P2, _ = postShock(MACH)
  Et2 = Cv * P2/(rho2*R) + 0.5*u2^2
  return rho2*u2*LEN, u2*(rho2*Et2 + P2)*LEN
end

# Where the shock is, from the solution: the largest x at which the pressure is
# above half way between the two states.
function shockX(integ)
  grid  = integ.grid
  pHalf = 0.5*(P_AMB + postShock(MACH)[3])
  x     = 0.0
  for c = 1:grid.nInteriorCells
    Oblique.isOwned(grid, c) || continue
    integ.V[c, L.iP] > pHalf && (x = max(x, Oblique.cellCentroid(grid, c)[1]))
  end
  return x
end

# Where the resolution is, from the mesh: the volume-weighted mean x of the
# finest cells. With the bubble it starts between the shock and the bubble's
# interface, both refined, and is overtaken.
function fineFrontX(grid, level = MAXLEVEL)
  sx = 0.0
  sv = 0.0
  for c = 1:grid.nInteriorCells
    Oblique.isOwned(grid, c)       || continue
    grid.cellLevel[c] == level || continue
    v   = Oblique.cellVolume(grid, c)
    sx += Oblique.cellCentroid(grid, c)[1] * v
    sv += v
  end
  return sv > 0 ? sx/sv : NaN
end

# The mirror map under y -> LEN - y, rebuilt at each use since a regrid
# replaces the mesh.
function mirrorMapY(grid)
  key(p) = (round(p[1], digits = 12), round(p[2], digits = 12))
  index  = Dict{Tuple{Float64,Float64},Int}()
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) && (index[key(Oblique.cellCentroid(grid, c))] = c)
  end
  mirror   = zeros(Int, grid.nCells)
  nMissing = 0
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) || continue
    p = Oblique.cellCentroid(grid, c)
    mirror[c] = get(index, key((p[1], LEN - p[2])), 0)
    mirror[c] == 0 && (nMissing += 1)
  end
  # An incomplete map would report perfect symmetry for the worst of reasons.
  nMissing == 0 || error("the mesh is not symmetric about y = ", LEN/2, ": ",
                         nMissing, " cells have no mirror")
  return mirror
end

# Pressure along the line of travel, binned in x and weighted by cell volume,
# averaged over y so it stays meaningful once the bubble has broken the flow up.
function axialProfile(integ; nBins = 64)
  grid  = integ.grid
  sum_p = zeros(nBins)
  sum_v = zeros(nBins)
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) || continue
    x = Oblique.cellCentroid(grid, c)[1]
    b = clamp(1 + floor(Int, nBins * x / LEN), 1, nBins)
    v = Oblique.cellVolume(grid, c)
    sum_p[b] += integ.V[c, L.iP] * v
    sum_v[b] += v
  end
  x = [(b - 0.5) * LEN / nBins for b = 1:nBins]
  p = [sum_v[b] > 0 ? sum_p[b]/sum_v[b] : NaN for b = 1:nBins]
  return x, p, sum_v
end


function main(kind::Symbol = :regrid; bubble = true, writeVTK = true,
              verbose = true, adaptation = makeAdaptation())

  x0, x1 = [0.0, 0.0], [LEN, LEN]

  # The adaptive case starts uniform and coarse; maxLevel is the finest the
  # adaptation may reach.
  grid = kind === :regrid ? Oblique.OctreeGrid(x0, x1; level = BASELEVEL, maxLevel = MAXLEVEL) :
         kind === :fine   ? Oblique.OctreeGrid(x0, x1; level = MAXLEVEL) :
         error("unknown grid kind $kind, expected :regrid or :fine")

  # Walls everywhere but the left, which holds the post-shock state. A wall
  # there would launch a rarefaction that chases and weakens the shock (max_P
  # from 450 to 371 kPa over this run) and leaves a non-uniform region that the
  # criterion would rightly refine.
  rho2, u2, P2, us = postShock(MACH)
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = P2, density = rho2, velocity = [u2, 0.0]))

  # --- Output and diagnostics ---
  #
  # The output list is built from the run it is handed each time: a regrid
  # replaces the run's U and V.
  output = function(integ, n)
    writeVTK || return
    nc = integ.grid.nCells
    outListScalar = [
      (var=view(integ.U, 1:nc, L.irho), name="Density[kg/m3]")
      (var=view(integ.V, 1:nc, L.iP)  , name="Pressure[Pa]")
      (var=view(integ.V, 1:nc, L.iT)  , name="Temperature[K]")
    ]
    outListVector = [
      (var=view(integ.V, 1:nc, L.iu)  , name="Velocity[m/s]")
    ]
    Oblique.outputVTK(integ.grid, n, "outShockBubble2D", outListScalar, outListVector)
  end

  # The totals the run starts from, taken by the first diagnostic, which sees
  # the adapted initial state.
  start      = Ref((mass = NaN, energy = NaN))
  mDot, eDot = inletFluxes()

  diagnostics = function(integ, n)
    verbose || return
    mass   = weightedTotal(grid, integ.U, L.irho)
    energy = weightedTotal(grid, integ.U, L.irhoEt)
    n == 0 && (start[] = (mass = mass, energy = energy))
    mass0, energy0 = start[]
    t = integ.t

    mirror = mirrorMapY(grid)          # a different mesh from the last call
    asym   = 0.0
    for c = 1:grid.nCells
      m = mirror[c]
      m == 0 && continue
      asym = max(asym, abs(integ.U[c, L.irho] - integ.U[m, L.irho]))
    end

    hist = Oblique.levelHistogram(grid)
    fine = sum(hist[MAXLEVEL+1:end])

    println(
      "t=", lpad(round(t*1e3, digits=4), 7), " ms",
      "  step=", lpad(integ.step, 3),
      "  cells=", lpad(grid.nInteriorCells, 6),
      "  atL", MAXLEVEL, "=", lpad(fine, 6),
      "  xShock=", lpad(round(shockX(integ), digits=3), 5),
      "  xFine=",  lpad(round(fineFrontX(grid), digits=3), 5),
      "  max_P=", lpad(round(Oblique.reduceMax(grid, integ.V, L.iP), sigdigits=6), 10),
      "  mBal=", lpad(round((mass  -mass0   - mDot*t)/mass0,   sigdigits=3), 10),
      "  eBal=", lpad(round((energy-energy0 - eDot*t)/energy0, sigdigits=3), 10),
      "  asym=", round(asym, sigdigits=3),
    )
  end

  every     = Oblique.EveryTime(T_END/20)
  callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output))
  kind === :regrid && (callbacks = (callbacks..., Oblique.Regrid(adaptation)))
  integ = Oblique.init(PROBLEM, SCHEME, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control   = CONTROL,
                   callbacks = callbacks)
  initialise!(integ; bubble)

  # The mesh is adapted to the initial condition before the first step: three
  # passes, a regrid moving a cell by one level at most, with the analytic
  # condition applied again on each new mesh rather than remapped.
  if kind === :regrid
    verbose && println("initial adaptation:")
    for pass = 1:(MAXLEVEL - BASELEVEL)
      st = Oblique.regrid!(integ, adaptation)
      initialise!(integ; bubble)
      verbose && println("  pass ", pass, ": ", st.nRefined, " refined, ",
                         st.nCoarsened, " coarsened, ", st.nBalance,
                         " added by 2:1 balance -> ", grid.nInteriorCells, " cells")
      st.changed || break
    end
  end

  if verbose
    Oblique.levelReport(grid, name = "mesh at t = 0")
    println("split cell sides: ", Oblique.checkOctreeInvariants(grid))
    println("Mach ", MACH, " shock: rho=", round(rho2, digits=4),
            " u=", round(u2, digits=1), " m/s  P=", round(P2, sigdigits=4),
            " Pa   shock speed ", round(us, digits=1), " m/s")
    bubble && println("  it reaches the bubble at t = ",
                      round((BUBBLE[1]-RBUB-XSHOCK)/us * 1e3, digits=4), " ms")
  end

  time = Oblique.solve!(integ, T_END)
  verbose && println("Final time reached: t=", time, " s.")

  return integ
end

##
# The case. 'cells' starts at 3538, resolving the shock and the whole bubble
# interface, then stays between 2500 and 3300 while the front crosses six
# tenths of the box. 'max_P' holds at 450 kPa until the shock reaches the
# bubble and climbs past 800 kPa as the transmitted shock focuses inside it.
# 'asym', the mirror symmetry about y = 0.5, stays at round-off, about 1e-13,
# through every regrid.

@time integ = main(:regrid);

##
# The control, the bubble removed: behind a steady shock the gas is uniform and
# every fine cell goes back. Then the same control at two tighter noise
# filters, which keep fine cells parked at the launch point.

for (eps, ra, cb) in ((0.06, 0.15, 0.05), (0.04, 0.10, 0.03), (0.02, 0.06, 0.02))
  control = main(:regrid; bubble = false, writeVTK = false, verbose = false,
                 adaptation = makeAdaptation(epsilon = eps, refineAbove = ra,
                                             coarsenBelow = cb))
  println("control  epsilon=", eps, "  refineAbove=", ra,
          "   cells=", lpad(control.grid.nInteriorCells, 5),
          "   xShock=", round(shockX(control), digits=3),
          "   xFine=",  round(fineFrontX(control.grid), digits=3))
end

##
# The same run with a pressure criterion, nothing else changed, and the uniform
# level-7 run both are measured against.

byPressure = main(:regrid; writeVTK = false, verbose = false,
                  adaptation = makeAdaptation(field = :pressure));
fine       = main(:fine; writeVTK = false, verbose = false);

xD, pD, vD = axialProfile(integ)
xP, pP, vP = axialProfile(byPressure)
xF, pF, vF = axialProfile(fine)

usable(v)   = findall(b -> v[b] > 0 && vF[b] > 0, eachindex(xF))
relOf(p, v) = [abs(p[b]-pF[b])/pF[b] for b in usable(v)]
rD, rP      = relOf(pD, vD), relOf(pP, vP)

println("\n   x [m]    P density [Pa]   P pressure [Pa]   P uniform [Pa]    relD     relP")
# The table needs a bin all three meshes populate; the two statistics below do
# not, and are each taken over whatever bins their own mesh reaches. A coarse
# cell is four bins wide, so an adaptive mesh can leave one empty where the
# uniform mesh does not.
for b in findall(b -> vD[b] > 0 && vP[b] > 0 && vF[b] > 0, eachindex(xF))
  println(lpad(round(xF[b], digits=4), 8), "  ",
          lpad(round(pD[b], sigdigits=6), 14), "  ",
          lpad(round(pP[b], sigdigits=6), 15), "  ",
          lpad(round(pF[b], sigdigits=6), 14), "  ",
          lpad(round(abs(pD[b]-pF[b])/pF[b], sigdigits=3), 8),
          lpad(round(abs(pP[b]-pF[b])/pF[b], sigdigits=3), 9))
end
println("against the uniform level-", MAXLEVEL, " run at ",
        fine.grid.nInteriorCells, " cells:")
println("  density  criterion: worst ", round(maximum(rD), sigdigits=3),
        ", median ", round(sort(rD)[end÷2], sigdigits=3),
        "   (", integ.grid.nInteriorCells,  " cells)")
println("  pressure criterion: worst ", round(maximum(rP), sigdigits=3),
        ", median ", round(sort(rP)[end÷2], sigdigits=3),
        "   (", byPressure.grid.nInteriorCells, " cells)")
# A shocked, vortical interface at 128 x 128 is not converged on either mesh,
# so this compares two meshes, not a solution against the truth.

##

using Plots
plot(xF, pD, label="octree $BASELEVEL->$MAXLEVEL, density criterion",
     xlabel="x [m]", ylabel="P [Pa]", lw=2)
plot!(xF, pP, label="octree $BASELEVEL->$MAXLEVEL, pressure criterion", lw=2)
plot!(xF, pF, label="uniform, level $MAXLEVEL", ls=:dash, lw=2)
