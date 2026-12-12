# Supersonic flow over a compression ramp: cut cells, and a mesh that follows
# both the body and the shock, against the exact answer.
#
# The example for cut cells with an exact answer. A Mach 2.5 stream meets a
# 15 degree ramp, one 'Halfspace' cut into a unit-square octree, and the
# oblique-shock relations say what must come out: the shock angle from the
# theta-beta-M equation, and the pressure and density behind it from the
# normal-shock jump at that angle. A plane is the one body whose cut geometry is
# exact at every resolution, so no geometric error mixes into the convergence.
# The top is a slip wall the shock never reaches; the ramp is a 'SlipWall' face
# of the mesh, and state redistribution makes the uncut CFL of 1.0 legal.
#
# WHAT IT MEASURES:
#
#   level  cells   nCut   minFrac    beta[deg]  error     x0      P2/P1   rho2/rho1
#     5     1024     32   4.9e-04     37.135   +0.190   0.1963   2.47346   1.84806
#     6     4096     65   1.9e-03     36.719   -0.226   0.1886   2.46777   1.85647
#     7    16384    130   2.7e-04     36.799   -0.146   0.1947   2.46755   1.86643
#     8    65536    259   4.3e-05     36.895   -0.050   0.1975   2.46742   1.86600
#   exact                             36.945            0.2000   2.46750   1.86655
#
#   run                        cells    nCut   beta error   P2/P1     time (four threads)
#   uniform level 6             4096      65    -0.226 deg  2.46777    1.2 s
#   uniform level 8            65536     259    -0.050 deg  2.46742   83.2 s
#   adapt 6->8, body only       4831     259    +0.665 deg  2.46416    7.3 s
#   adapt 6->8, body + shock    6706     259    -0.049 deg  2.46754   13.8 s
#
#   level   minFraction    redistribute = true   redistribute = false
#     6     1.9e-03        runs                  fails on the first steps
#     7     2.7e-04        runs                  fails
#     8     4.3e-05        runs                  fails
#
# - The shock angle converges on the exact one over the last three levels; the
#   pressure ratio, an algebraic consequence of the angle and of conservation,
#   is right to 1.1e-4 from level 6. 'x0', where the line fitted through the
#   measured shock crosses y = 0, is not forced through the apex, and converges
#   on it: a displaced wall would leave an offset that does not shrink.
# - Refined at the body and the shock ('MaxCriterion' of 'GeometryCriterion'
#   and 'LohnerCriterion'), the mesh gives the uniform level 8's answer on 9.8
#   times fewer cells. Refined at the body alone it is worse than not refining,
#   a coarse-fine face lying across the shock that leaves the body.
# - Every run is at CFL 1.0 on the uncut cell size. Without state
#   redistribution a cut cell of fraction 4e-5 would need a step 4e-5 times
#   the mesh's, and the run fails. 'cutReport(grid.cut).minFraction' does not
#   fall with refinement: where the ramp crosses a cell is chance.
#
# The default run is the adaptive one: about forty seconds on one thread.

using Oblique

# THE RESOLUTION STUDIES IN THIS FILE ARE OFF BY DEFAULT, being about five
# minutes. To reproduce the tables:
#
#     OBLIQUE_STUDIES=1 julia wedge_cut_2D.jl
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

const GAM   = 1.4
const MACH  = 2.5
const THETA = deg2rad(15.0)      # the ramp's turning angle
const XA    = 0.2                # where the ramp starts, on y = 0
const P1    = 1.0e5              # Pa, freestream
const RHO1  = 1.0                # kg/m3
const T_END = 4.0e-3             # s -- about four domain crossings

# --- the exact answer -------------------------------------------------------
#
# theta-beta-M: tan(theta) = 2 cot(beta) (M^2 sin^2(beta) - 1)
#                            / (M^2 (gamma + cos 2 beta) + 2).
#
# Of its two roots for beta the weak one, the smaller, is the one taken when
# the flow behind stays supersonic. Bisection on the branch below the maximum
# finds it without a starting guess.
function betaExact(M, theta; g = GAM)
  f(b) = 2*cot(b)*(M^2*sin(b)^2 - 1) / (M^2*(g + cos(2b)) + 2) - tan(theta)
  lo   = asin(1/M) + 1e-9                     # the Mach angle: below it, no shock
  bmax = lo
  for b in range(lo, pi/2 - 1e-9, 20001)
    f(b) > f(bmax) && (bmax = b)
  end
  a, c = lo, bmax
  for _ = 1:200
    m = 0.5*(a + c)
    (f(a)*f(m) <= 0) ? (c = m) : (a = m)
  end
  return 0.5*(a + c)
end

const BETA = betaExact(MACH, THETA)
const MN1  = MACH * sin(BETA)                            # normal Mach number
const PR   = 1 + 2*GAM/(GAM+1)*(MN1^2 - 1)               # P2/P1
const RR   = (GAM+1)*MN1^2 / ((GAM-1)*MN1^2 + 2)         # rho2/rho1

# --- the body ---------------------------------------------------------------
#
# One halfspace: the solid below the line through (XA, 0) at THETA, which lies
# below y = 0 for x < XA, so the floor there is a domain boundary. Its normal
# points out of the solid, into the fluid, and its distance is exact, so
# 'GeometryCriterion' reads an exact distance too.
ramp() = Oblique.Halfspace([XA, 0.0], [-sin(THETA), cos(THETA)])

# The physics and its discretisation and the marching scheme, shared by every
# run in this file; the CFL number is a keyword of 'main'.
const PROBLEM = Oblique.Problem(
    Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=GAM)),
    Oblique.FiniteVolume(flux           = Oblique.RoeFlux(),
                     reconstruction = Oblique.BarthJespersen(),                     # a cut mesh has no 1D limiter
                     gradient       = Oblique.LeastSquares(Oblique.WideNeighbours())))  # face + vertex neighbours
const SCHEME = Oblique.MUSCLHancock()
const L      = Oblique.layout(PROBLEM.physics)                                # the columns of U and V

# ---------------------------------------------------------------------------
# Diagnostics
#
# The value at a point, from the leaf that contains it, by walking the cells: an
# octree is indexed in Morton order, not by coordinate.
function valueAt(grid, A, k, x, y)
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) || continue
    xc = Oblique.cellCentroid(grid, c)
    h  = Oblique.cellSize(grid, c)
    if abs(xc[1]-x) <= 0.5*h[1] && abs(xc[2]-y) <= 0.5*h[2]
      return A[c, k]
    end
  end
  return NaN
end

# Where the pressure crosses halfway between the two known states along a
# horizontal line: the numerical shock is roughly antisymmetric about its
# centre, so the half-rise point is where the discontinuity is.
function shockX(integ, y; n = 600)
  Ph = 0.5*(1 + PR)*P1
  xprev, pprev = NaN, NaN
  for x in range(XA, 0.995, n)
    p = valueAt(integ.grid, integ.V, L.iP, x, y)
    isnan(p) && continue
    if !isnan(pprev) && pprev < Ph <= p
      return xprev + (x - xprev)*(Ph - pprev)/(p - pprev)
    end
    xprev, pprev = x, p
  end
  return NaN
end

# beta, and where the fitted shock line meets the floor.
#
# The fit is a free straight line, not one forced through the apex, which would
# hide a displaced wall; the heights are taken well above the corner, where the
# numerical shock is thickest and most curved.
function shockFit(integ; ys = 0.20:0.05:0.55)
  pts = [(shockX(integ, y), y) for y in ys]
  pts = [p for p in pts if isfinite(p[1])]
  length(pts) < 3 && return (NaN, NaN, pts)
  n   = length(pts)
  mx  = sum(p[1] for p in pts)/n
  my  = sum(p[2] for p in pts)/n
  m   = sum((p[1]-mx)*(p[2]-my) for p in pts) / sum((p[1]-mx)^2 for p in pts)
  return (atan(m), mx - my/m, pts)
end

# ---------------------------------------------------------------------------
function main(; level = 7, maxLevel = level, adapt = nothing, cfl = 1.0,
                redistribute = true, tEnd = T_END, writeVTK = false,
                verbose = true)

  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = level, maxLevel = maxLevel)

  # The body goes into the mesh: 'cellVolume' is then the fluid volume,
  # 'faceArea' the aperture, and the ramp a face carrying a condition.
  Oblique.embedBoundary!(grid, ramp(); names = :ramp, redistribute = redistribute)

  a1 = sqrt(GAM*P1/RHO1)
  u1 = MACH * a1

  Oblique.setBC!(grid, :left,   Oblique.Inlet(pressure = P1, density = RHO1, velocity = [u1, 0.0]))
  Oblique.setBC!(grid, :right,  Oblique.Outlet(pressure = P1))   # supersonic: extrapolates
  Oblique.setBC!(grid, :top,    Oblique.SlipWall())                  # the shock leaves before reaching it
  Oblique.setBC!(grid, :bottom, Oblique.SlipWall())                  # the floor ahead of the ramp
  Oblique.setBC!(grid, :ramp,   Oblique.SlipWall())                  # ... and the ramp itself

  output = function(integ, n)
    writeVTK || return
    nc = integ.grid.nCells
    scal = [(var=view(integ.U, 1:nc, L.irho), name="Density[kg/m3]"),
            (var=view(integ.V, 1:nc, L.iP),   name="Pressure[Pa]"),
            (var=view(integ.V, 1:nc, L.iT),   name="Temperature[K]")]
    vect = [(var=view(integ.V, 1:nc, L.iu),   name="Velocity[m/s]")]
    Oblique.outputVTK(integ.grid, n, "outWedgeCut2D", scal, vect)
  end

  # The domain is open at both ends, so the log reports the peak pressure and
  # the cell count rather than a conserved total.
  diagnostics = function(integ, n)
    verbose || return
    println("t=", lpad(round(integ.t*1e3, digits=4), 8), " ms",
            "  step=", lpad(integ.step, 4),
            "  cells=", lpad(grid.nInteriorCells, 7),
            "  cut=", lpad(length(grid.cut), 5),
            "  max_P=", lpad(round(Oblique.reduceMax(grid, integ.V, L.iP), sigdigits=6), 10),
            "  min_rho=", lpad(round(Oblique.reduceMin(grid, integ.U, L.irho), sigdigits=4), 8))
  end

  every     = Oblique.EveryTime(tEnd/20)
  callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output))
  adapt === nothing || (callbacks = (callbacks..., Oblique.Regrid(adapt)))
  integ = Oblique.init(PROBLEM, SCHEME, grid;
                   ws        = Oblique.Workspace(80 * max(grid.nCells, grid.nFaces)),
                   control   = Oblique.StepControl(cfl = cfl),   # on the uncut cell size
                 # exec      = Oblique.ThreadedExec(),           # <-- threads: julia -t N
                   callbacks = callbacks)

  # Uniform freestream everywhere, the covered cells included, which nothing
  # reads but which would otherwise put a zero density into 'updatePrimitives!'.
  Cv, R = PROBLEM.physics.thermo.Cv, PROBLEM.physics.thermo.R
  U = integ.U
  for c = 1:grid.nCells
    U[c, L.irho]     = RHO1
    U[c, L.irhou[1]] = RHO1 * u1
    U[c, L.irhou[2]] = 0.0
    U[c, L.irhoEt]   = RHO1 * (Cv*P1/(RHO1*R) + 0.5*u1^2)
  end
  Oblique.sync!(integ)

  rep = Oblique.cutReport(grid.cut)
  if verbose
    println("level ", level, maxLevel > level ? " -> $maxLevel" : "",
            "   ", grid.nInteriorCells, " cells,  h = ",
            round(Oblique.cellSize(grid, 1)[1], sigdigits=4))
    println("  cut cells: ", rep.cut, "   covered: ", rep.covered,
            "   below 5%: ", rep.small, "   degenerate: ", rep.degenerate)
    println("  smallest volume fraction: ", round(rep.minFraction, sigdigits=3),
            redistribute ? "   (state redistribution ON)" :
                           "   (state redistribution OFF -- see section 3)")
    redistribute && println("  redistribution: ", Oblique.redistributionReport(grid))
    println("  M = ", MACH, ", theta = ", round(rad2deg(THETA), digits=1),
            " deg  ->  exact beta = ", round(rad2deg(BETA), digits=4),
            " deg,  P2/P1 = ", round(PR, digits=5),
            ",  rho2/rho1 = ", round(RR, digits=5))
  end

  time = Oblique.solve!(integ, tEnd)
  verbose && println("Final time reached: t=", time, " s.")
  return (integ, rep)
end

# The two criteria, and the third that is their max. 'GeometryCriterion''s
# indicator is 'min(1, layers*h_c/|phi|)' -- how close the surface is measured
# in the cell's own width -- which is exactly scale-covariant and therefore
# cannot oscillate, provided 'coarsenBelow <= refineAbove/2' (checked by
# 'Adaptation' rather than left to the caller).
bodyCriterion()  = Oblique.GeometryCriterion(ramp(); layers = 2.0)
shockCriterion() = Oblique.LohnerCriterion(state -> view(state.V, :, L.iP))

adaptation(; bodyOnly = false) = Oblique.Adaptation(
    criterion    = bodyOnly ? bodyCriterion() :
                   Oblique.MaxCriterion(bodyCriterion(), shockCriterion()),
    minLevel     = 5      ,
    maxLevel     = 8      ,
    refineAbove  = 0.45   ,
    coarsenBelow = 0.2    ,   # <= refineAbove/2, which is what makes it stable
    bufferLayers = 1      ,
    interval     = 4      )

##
# The case, refined at the body and the shock, writing 20 .vtu files to
# outWedgeCut2D/. 'cells' starts at 4096, dips while the uniform start gives
# the criteria nothing to hold, and climbs to 6700 as the shock forms; 'cut'
# jumps from 65 to 259 at the first regrid, the body embedded again on a mesh
# four times finer at the wall. 'max_P' settles at 3.03e5, the strongest
# compression being at the ramp's foot; the exact P2 is measured below at
# (0.75, 0.20), behind the shock and away from the corner.

@time integ, rep = main(level = 6, maxLevel = 8, adapt = adaptation(), writeVTK = true);

th, x0, pts = shockFit(integ)
println("\nmeasured beta = ", round(rad2deg(th), digits=4), " deg   (exact ",
        round(rad2deg(BETA), digits=4), ",  error ",
        round(rad2deg(th - BETA), digits=4), " deg)")
println("fitted shock origin x0 = ", round(x0, digits=4), "   (the ramp apex is at ", XA, ")")
println("P2/P1 at (0.75, 0.20) = ",
        round(valueAt(integ.grid, integ.V, L.iP, 0.75, 0.20)/P1, digits=5),
        "   (exact ", round(PR, digits=5), ")")
println("rho2/rho1              = ",
        round(valueAt(integ.grid, integ.U, L.irho, 0.75, 0.20)/RHO1, digits=5),
        "   (exact ", round(RR, digits=5), ")")
println("level histogram: "); Oblique.levelReport(integ.grid);

##
# The study, first state redistribution: two runs a level, one keyword apart,
# every 'false' row expected to fail. The residual (1/V) sum_f A_f F_f of a cut
# cell amplifies by V_full/V at the uncut step.

if !STUDIES
  println("\n(the redistribution table is skipped; OBLIQUE_STUDIES=1 runs it, ~1 min)")
else
  println("\n level   minFraction    redistribute=true    redistribute=false")
  for lev in (6, 7, 8)
    frac = Ref(NaN)
    res  = map((true, false)) do rd
      try
        _, rep = main(level = lev, redistribute = rd, verbose = false)
        frac[] = rep.minFraction
        "runs"
      catch err
        "FAILS (" * first(split(sprint(showerror, err), "\n"))[1:min(28,end)] * ")"
      end
    end
    println(lpad(lev, 6), lpad(round(frac[], sigdigits=3), 14), "    ",
            rpad(res[1], 21), res[2])
  end
end

##
# The study, then the resolution against the exact answer and the adaptive runs
# beside it, about four minutes.

function report(label, kw)
  t0 = time()
  run, rep = main(; verbose = false, kw...)
  el = time() - t0
  g  = run.grid
  th, x0, _ = shockFit(run)
  p2 = valueAt(g, run.V, L.iP,    0.75, 0.20)
  r2 = valueAt(g, run.U, L.irho,  0.75, 0.20)
  println(rpad(label, 26), lpad(g.nInteriorCells, 7), lpad(length(g.cut), 6),
          lpad(round(rep.minFraction, sigdigits=2), 10),
          lpad(round(rad2deg(th), digits=3), 10),
          lpad(round(rad2deg(th - BETA), digits=3), 9),
          lpad(round(x0, digits=4), 9),
          lpad(round(p2/P1, digits=5), 10),
          lpad(round(r2/RHO1, digits=5), 10),
          lpad(round(el, digits=1), 8), " s")
end

if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it, ~4 min)")
else
  println("\n", rpad("run", 26), lpad("cells", 7), lpad("nCut", 6), lpad("minFrac", 10),
          lpad("beta", 10), lpad("error", 9), lpad("x0", 9), lpad("P2/P1", 10),
          lpad("rho2/rho1", 10), lpad("time", 10))
  for lev in (5, 6, 7, 8)
    report("uniform level $lev", (level = lev,))
  end
  report("adapt 6->8, body only",  (level = 6, maxLevel = 8, adapt = adaptation(bodyOnly = true)))
  report("adapt 6->8, body+shock", (level = 6, maxLevel = 8, adapt = adaptation()))
  println(rpad("exact", 26), lpad("", 7), lpad("", 6), lpad("", 10),
          lpad(round(rad2deg(BETA), digits=3), 10), lpad(0.0, 9),
          lpad(XA, 9), lpad(round(PR, digits=5), 10), lpad(round(RR, digits=5), 10))
end

##

using Plots

# The shock, the ramp, and the fitted line. The measured crossings are plotted
# as points so that the fit can be judged rather than trusted.
th, x0, pts = shockFit(integ)
grid = integ.grid

xs = [p[1] for p in pts]; ys = [p[2] for p in pts]
pFit = scatter(xs, ys, label="measured shock position", ms=5,
               xlabel="x [m]", ylabel="y [m]", legend=:bottomright,
               xlims=(0,1), ylims=(0,1), aspect_ratio=:equal)
plot!(pFit, [x0, x0 + 1/tan(th)], [0, 1], label="fit: beta = $(round(rad2deg(th),digits=3)) deg", lw=2)
plot!(pFit, [XA, XA + 1/tan(BETA)], [0, 1], label="exact: beta = $(round(rad2deg(BETA),digits=3)) deg",
      lw=2, ls=:dash)
plot!(pFit, [0, XA, 1], [0, 0, tan(THETA)*(1-XA)], label="ramp", lw=3, c=:black)

# The pressure field, cell by cell. An octree has no array to reshape, so each
# cell is drawn as its own rectangle; covered cells are skipped rather than
# drawn as zero, their state being a boundary condition and not an answer.
pField = plot(xlims=(0,1), ylims=(0,1), aspect_ratio=:equal, legend=false,
              xlabel="x [m]", ylabel="y [m]", title="Pressure [Pa]")
pmin, pmax = P1, PR*P1
for c = 1:grid.nCells
  Oblique.isOwned(grid, c) || continue
  xc = Oblique.cellCentroid(grid, c); h = Oblique.cellSize(grid, c)
  v  = clamp((integ.V[c, L.iP] - pmin)/(pmax - pmin), 0, 1)
  plot!(pField, Shape(xc[1] .+ 0.5*h[1]*[-1,1,1,-1],
                      xc[2] .+ 0.5*h[2]*[-1,-1,1,1]),
        c = cgrad(:turbo)[v], lw = 0, lc = :match)
end

plot(pField, pFit, layout=(1,2), size=(1200,560))
