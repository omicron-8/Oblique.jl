# A Mach 2 shock over a cylinder the mesh does not fit, with three walls.
#
# This is the example for the embedded walls. The same body, shock, spacing and
# flux run three ways, and only the treatment of the cylinder differs:
#
#   staircase   'CartesianGridBlocked' + 'SlipWall': the mesh is the body
#   ghost       'CartesianGridBlocked' + 'GhostCellWall': the mesh is the body,
#               and the level set's normals are used at it
#   cut         'OctreeGrid' + 'embedBoundary!' + 'SlipWall': the body cuts the
#               cells, and the wall is a face of the mesh
#
# The tube's walls are axis-aligned 'SlipWall's on both meshes, its left end
# holds the post-shock state ('Inlet'), and its right end is closed and never
# reached. On the blocked grid one body carries the four surfaces, each with its
# own tag and condition. The two meshes have the same spacing,
# 'N = 2^level + 2*NW' with the tube's wall 'NW' cells thick, and the octree's
# box is the blocked grid's fluid.
#
# WHAT IT MEASURES, at 600 microseconds, CFL 0.58, MUSCL-Hancock, Roe and
# Venkatakrishnan's limiter, three threads:
#
#   D/h   wall        cells      mBal       eBal      Fx [N/m]   P(theta)    time
#   13.0  cut          3990   -8.0e-14    -6.0e-8     111483     0.053      0.3 s
#   13.0  staircase    3966   -6.7e-14    -6.1e-8     114835     0.153      0.3 s
#   13.0  ghost        3966     9.8e-3     2.4e-2     101139     0.047      0.3 s
#   24.5  cut         15964    2.7e-13    2.8e-13     108604     0.032      2.0 s
#   24.5  staircase   15912    2.3e-13    2.7e-13     117452     0.078      1.9 s
#   24.5  ghost                     did not survive
#   47.5  cut         63858    2.3e-13   -6.5e-13     108535       -       11.4 s
#   47.5  staircase   63762    4.4e-13   -4.4e-13     114161     0.046     13.2 s
#   47.5  ghost       63762     4.5e-4     1.1e-3     107073     0.020     14.1 s
#
# 'mBal' is what is in the tube, less what was there at the start and what the
# inlet admitted, over the initial mass, all three in closed form. 'P(theta)' is
# the median deviation of the pressure on a circle of radius R + 0.025 m from the
# finest cut-cell run's, each cell's value carried to the circle with its
# least-squares gradient.
#
# - Cut cells conserve to round-off and converge: their drag changes by 2.6%
#   and then 0.06% a halving.
# - The staircase conserves as exactly, but its drag does not settle, 5.2%
#   above the cut cells' at the finest spacing: its surface is 4/pi times the
#   circle's length at every spacing, made of facets whose normals take two
#   values. Its surface pressure approaches the cut cells' at about first
#   order.
# - The ghost-cell wall uses the circle's normals, and at equal spacing its
#   surface pressure is the nearer the cut cells'; but it leaks, and the leak
#   does not reliably fall with refinement, the method not being conservative.
#   At the middle spacing it does not survive, with a healthy stencil (every
#   image point a full linear fit, none in the body).
# - The cut cells' own surface pressure converges slowly, at about 0.8 order
#   from D/h = 13 to 24.5.
# - The three cost the same a step at equal spacing.
#
# The default run is the cut mesh at D/h = 24.5, then the three walls at that
# spacing: about a minute and a half on one thread.

using Oblique

# THE RESOLUTION STUDY IN THIS FILE IS OFF BY DEFAULT, being about five minutes
# at four threads. To reproduce the table:
#
#     OBLIQUE_STUDIES=1 julia -t 4 cylinder_shock_walls_2D.jl
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

const NW     = 4                     # tube wall thickness, in cells
const XCYL, YCYL, RCYL = 0.35, 0.5, 0.09
const XSHOCK = 0.15                  # m, where the shock plane starts
const MACH   = 2.0
const P_AMB, RHO_AMB = 1.0e5, 1.0    # Pa, kg/m3
const T_END  = 6.0e-4                # s
const R_RING = RCYL + 0.025          # the circle the surface pressure is read on

const TAG_IN, TAG_OUT, TAG_TUBE, TAG_CYL = 1, 2, 3, 4
const SURFACES = Dict(Int8(TAG_IN)  => :inlet, Int8(TAG_OUT) => :outlet,
                      Int8(TAG_TUBE)=> :tube,  Int8(TAG_CYL) => :cylinder)

# 'meshN(L)' cells over the unit box give the spacing 'meshH(L)', 'NW' of them in
# each tube wall and 2^L across the fluid, which is what the octree at
# 'level = L' puts over the fluid box.
meshN(L)    = 2^L + 2*NW
meshH(L)    = 1.0 / meshN(L)
fluidBox(L) = ([NW*meshH(L), NW*meshH(L)], [1 - NW*meshH(L), 1 - NW*meshH(L)])

cylinder() = Oblique.Sphere([XCYL, YCYL], RCYL)

function tubeBody(L)
  lo, hi = fluidBox(L)
  return Oblique.CSGUnion(
      Oblique.Halfspace([lo[1], 0.0], [ 1.0,  0.0]; tag = TAG_IN),
      Oblique.Halfspace([hi[1], 0.0], [-1.0,  0.0]; tag = TAG_OUT),
      Oblique.Halfspace([0.0, lo[2]], [ 0.0,  1.0]; tag = TAG_TUBE),
      Oblique.Halfspace([0.0, hi[2]], [ 0.0, -1.0]; tag = TAG_TUBE),
      Oblique.Sphere([XCYL, YCYL], RCYL;             tag = TAG_CYL))
end

# The three walls are compared under one boundary reconstruction, the one the
# ghost-cell wall takes: each cell beside a wall reconstructs at first order.
const PROBLEM = Oblique.Problem(
    Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4)),
    Oblique.FiniteVolume(flux           = Oblique.RoeFlux(),
                     reconstruction = Oblique.Venkatakrishnan(0.3),
                     gradient       = Oblique.LeastSquares(Oblique.WideNeighbours()),
                     boundary       = Oblique.CellBoundary()))
const SCHEME  = Oblique.MUSCLHancock()
const CONTROL = Oblique.StepControl(cfl = 0.58)         # every step whole
const L       = Oblique.layout(PROBLEM.physics)
const GAS     = PROBLEM.physics.thermo

# The Rankine-Hugoniot state behind a normal shock, in the lab frame, so the
# initial step launches a shock alone, with no contact or expansion.
function postShock(gamma)
  a1  = sqrt(gamma*P_AMB/RHO_AMB)
  rho = RHO_AMB * ((gamma+1)*MACH^2) / ((gamma-1)*MACH^2 + 2)
  P   = P_AMB   * (2*gamma*MACH^2 - (gamma-1)) / (gamma+1)
  us  = MACH * a1
  return rho, us*(1 - RHO_AMB/rho), P, us
end

# The grid, the boundary conditions and the wall: the only place the three runs
# differ.
function buildCase(lev, wall)
  rho2, u2, P2, _ = postShock(GAS.gamma)
  gcw = nothing
  if wall === :cut
    lo, hi = fluidBox(lev)
    grid = Oblique.OctreeGrid(lo, hi; level = lev)
    Oblique.embedBoundary!(grid, cylinder(); names = :cylinder)
    Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = P2, density = rho2, velocity = [u2, 0.0]))
    for side in (:right, :top, :bottom, :cylinder)
      Oblique.setBC!(grid, side, Oblique.SlipWall())
    end
  else
    geom = tubeBody(lev)
    N    = meshN(lev)
    grid, _ = Oblique.CartesianGridBlocked([N, N], [0.0, 0.0], [1.0, 1.0], geom; names = SURFACES)
    Oblique.setBC!(grid, :inlet,  Oblique.Inlet(pressure = P2, density = rho2, velocity = [u2, 0.0]))
    Oblique.setBC!(grid, :outlet, Oblique.SlipWall())
    Oblique.setBC!(grid, :tube,   Oblique.SlipWall())
    if wall === :ghost
      gcw = Oblique.GhostCellWall(grid.boundaryGroup[:cylinder], grid, geom)   # attaches itself
    else
      Oblique.setBC!(grid, :cylinder, Oblique.SlipWall())
    end
  end
  return grid, gcw
end

# What is in the box now, less what was there at t = 0 and what the inlet has
# admitted since, for mass and for energy, each over its initial total. On a cut
# mesh 'cellVolume' is the fluid volume, so the same sum serves both meshes.
function balances(integ, wall)
  grid, time = integ.grid, integ.t
  rho2, u2, P2, _ = postShock(GAS.gamma)
  Et2 = GAS.Cv*P2/(rho2*GAS.R) + 0.5*u2^2
  Et1 = GAS.Cv*P_AMB/(RHO_AMB*GAS.R)

  m0 = e0 = m = e = 0.0
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) || continue
    v = Oblique.cellVolume(grid, c)
    if Oblique.cellCentroid(grid, c)[1] < XSHOCK
      m0 += rho2    * v;  e0 += rho2    * Et2 * v
    else
      m0 += RHO_AMB * v;  e0 += RHO_AMB * Et1 * v
    end
    m += integ.U[c, L.irho]   * v
    e += integ.U[c, L.irhoEt] * v
  end

  area = wall === :cut ? (grid.x1[2] - grid.x0[2]) :
                         grid.boundaryGroup[:inlet].nf * grid.C_dx[2]
  return ((m - m0 - rho2*u2*area*time) / m0,
          (e - e0 - u2*(rho2*Et2 + P2)*area*time) / e0)
end

# The force on the cylinder, per unit depth. On a cut mesh it is the geometry's
# own wall facets, the momentum the scheme puts into the body, and a uniform
# pressure gives exactly zero. On the blocked grid it is the staircase's faces,
# the normal taken from the two cell centroids.
function cylinderForce(integ, wall)
  grid = integ.grid
  fx = fy = 0.0
  if wall === :cut
    for k = 1 : length(grid.cut)
      c = grid.cut.cutCell[k]
      Oblique.isOwned(grid, c) || continue
      P   = integ.V[c, L.iP]
      fx += P * grid.cut.wallAreaVec[k, 1]
      fy += P * grid.cut.wallAreaVec[k, 2]
    end
  else
    grp = grid.boundaryGroup[:cylinder]
    for ib = 1:grp.nf
      d  = Oblique.cellCentroid(grid, grp.gcell[ib]) - Oblique.cellCentroid(grid, grp.bcell[ib])
      n  = d / sqrt(sum(abs2, d))
      A  = Oblique.faceArea(grid, grp.bface[ib])
      P  = integ.V[grp.bcell[ib], L.iP]
      fx += P*A*n[1];  fy += P*A*n[2]
    end
  end
  return fx, fy
end

# Pressure on a circle around the cylinder, against the angle from the upstream
# stagnation point, the same circle on every mesh. Each point takes the value of
# the cell holding it, carried there with the cell's least-squares gradient, so
# the sampling is second order on either grid.
cellExtent(grid::Oblique.OctreeGrid,    c) = Oblique.cellSize(grid, c)
cellExtent(grid::Oblique.CartesianGrid, c) = grid.C_dx

function ringProfile(integ; radius = R_RING, nTheta = 180)
  grid = integ.grid
  G    = zeros(grid.nCells, 2)
  Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), grid, integ.V[:, L.iP], Oblique.SerialExec();
            cells = grid.mesh.needsGradient, neighbours = Oblique.realStateMask(grid))
  own  = [c for c = 1:grid.nCells if Oblique.isOwned(grid, c) && Oblique.cellVolume(grid, c) > 0]
  function at(x, y)
    for c in own
      xc, h = Oblique.cellCentroid(grid, c), cellExtent(grid, c)
      if abs(xc[1]-x) <= 0.5*h[1] && abs(xc[2]-y) <= 0.5*h[2]
        xv = Oblique.valueLocation(grid, c)
        return integ.V[c, L.iP] + G[c, 1]*(x - xv[1]) + G[c, 2]*(y - xv[2])
      end
    end
    return NaN
  end
  th = [(k - 0.5)*pi/nTheta for k = 1:nTheta]
  return th, [at(XCYL - radius*cos(t), YCYL + radius*sin(t)) for t in th]
end

# The median relative deviation of one profile from another.
function deviation(p, ref)
  d = sort([abs(p[k] - ref[k])/ref[k] for k in eachindex(p) if isfinite(p[k]) && isfinite(ref[k])])
  return d[max(1, length(d) ÷ 2)]
end

function main(; level = 7, wall::Symbol = :cut, writeVTK = false, verbose = true, tEnd = T_END,
                exec = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec())
  wall in (:cut, :ghost, :staircase) ||
    error("unknown wall $wall, expected :cut, :ghost or :staircase")

  grid, gcw = buildCase(level, wall)
  rho2, u2, P2, us = postShock(GAS.gamma)

  output = function(integ, n)
    writeVTK || return
    nc   = integ.grid.nCells
    scal = [(var=view(integ.U, 1:nc, L.irho), name="Density[kg/m3]"),
            (var=view(integ.V, 1:nc, L.iP),   name="Pressure[Pa]"),
            (var=view(integ.V, 1:nc, L.iT),   name="Temperature[K]")]
    vect = [(var=view(integ.V, 1:nc, L.iu),   name="Velocity[m/s]")]
    Oblique.outputVTK(integ.grid, n, "outCylinderShockWalls2D", scal, vect)
  end

  diagnostics = function(integ, n)
    verbose || return
    mBal, eBal = balances(integ, wall)
    fx, fy     = cylinderForce(integ, wall)
    println("t=", lpad(round(integ.t*1e3, digits=4), 8), " ms",
            "  step=", lpad(integ.step, 4),
            "  max_P=", lpad(round(Oblique.reduceMax(grid, integ.V, L.iP), sigdigits=6), 10),
            "  min_rho=", lpad(round(Oblique.reduceMin(grid, integ.U, L.irho), sigdigits=4), 8),
            "  Fx=", lpad(round(fx, sigdigits=6), 11),
            "  Fy=", lpad(round(fy, sigdigits=3), 11),
            "  mBal=", lpad(round(mBal, sigdigits=3), 11))
  end

  every = Oblique.EveryTime(tEnd/20)
  integ = Oblique.init(PROBLEM, SCHEME, grid;
                   ws        = Oblique.Workspace(80 * max(grid.nCells, grid.nFaces)),
                   control   = CONTROL, exec = exec,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # A plane shock and gas at rest ahead of it, written against the centroid so
  # it is the same field on either grid. Covered cells are filled too, so no
  # face flux nobody reads meets a zero density.
  U = integ.U
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)
    rho, u, P = x[1] < XSHOCK ? (rho2, u2, P2) : (RHO_AMB, 0.0, P_AMB)
    U[c, L.irho]     = rho
    U[c, L.irhou[1]] = rho * u
    U[c, L.irhou[2]] = 0.0
    U[c, L.irhoEt]   = rho * (GAS.Cv*P/(rho*GAS.R) + 0.5*u^2)
  end
  Oblique.sync!(integ)

  if verbose
    println(rpad(String(wall), 10), " level ", level, "   h = ",
            round(meshH(level), sigdigits=4), "   ",
            count(c -> Oblique.isOwned(grid, c), 1:grid.nCells), " fluid cells,  ",
            round(2*RCYL/meshH(level), digits=1), " across the cylinder")
    if wall === :cut
      println("  ", Oblique.cutReport(grid.cut))
      println("  ", Oblique.redistributionReport(grid))
    else
      println("  cylinder: ", grid.boundaryGroup[:cylinder].nf, " blocked faces")
      gcw === nothing || println("  image points: ", Oblique.wallStencilReport(gcw))
    end
    println("  Mach ", MACH, " shock: shock speed ", round(us, digits=1),
            " m/s, reaching the cylinder at t = ", round((XCYL-RCYL-XSHOCK)/us * 1e3, digits=4), " ms")
  end

  time = Oblique.solve!(integ, tEnd)
  verbose && println("Final time reached: t=", time, " s.")
  # Every step is whole, so the run ends past 'tEnd', and 'balances' reads the
  # run's own time: the inlet's influx is proportional to it.
  return integ
end

##
# The cut mesh, writing 20 .vtu files to outCylinderShockWalls2D/. 'Fx' is
# exactly zero on the uniform field before the shock arrives, 'Fy' stays at
# round-off for the whole run, and 'mBal' at round-off through the reflection.
@time integ = main(level = 7, wall = :cut, writeVTK = true);

##
# The three walls at one spacing. The ghost-cell run does not finish here.
runs = Dict{Symbol,Any}()
for w in (:cut, :staircase, :ghost)
  try
    run = main(level = 7, wall = w, verbose = false)
    fx, _  = cylinderForce(run, w)
    mB, eB = balances(run, w)
    runs[w] = (ringProfile(run)..., fx, mB, eB)
    println(rpad(String(w), 11), "  Fx = ", lpad(round(fx, digits=1), 10),
            " N/m    mBal = ", lpad(round(mB, sigdigits=3), 11),
            "    eBal = ", lpad(round(eB, sigdigits=3), 11))
  catch err
    println(rpad(String(w), 11), "  did not survive: ",
            first(split(sprint(showerror, err), "\n")))
  end
end

##
# THE TABLE: three walls at three spacings, against the finest cut-cell run.
if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  rows = Dict{Tuple{Symbol,Int},Any}()
  for lev in (8, 7, 6), w in (:cut, :staircase, :ghost)
    t0 = time()
    try
      run    = main(level = lev, wall = w, verbose = false)
      el     = time() - t0
      fx, _  = cylinderForce(run, w)
      mB, eB = balances(run, w)
      rows[(w, lev)] = (cells = count(c -> Oblique.isOwned(run.grid, c), 1:run.grid.nCells),
                        mB = mB, eB = eB, fx = fx, p = ringProfile(run)[2], time = el)
    catch err
      rows[(w, lev)] = nothing
    end
  end
  pRef = rows[(:cut, 8)].p
  println("\n D/h   wall        cells        mBal        eBal     Fx [N/m]   P(theta)     time")
  for lev in (6, 7, 8), w in (:cut, :staircase, :ghost)
    r = rows[(w, lev)]
    label = lpad(round(2*RCYL/meshH(lev), digits=1), 5) * "  " * rpad(String(w), 10)
    if r === nothing
      println(label, "   did not survive")
    else
      println(label, lpad(r.cells, 7), lpad(round(r.mB, sigdigits=2), 12), lpad(round(r.eB, sigdigits=2), 12),
              lpad(round(r.fx, digits=1), 13),
              lpad(w === :cut && lev == 8 ? "-" : string(round(deviation(r.p, pRef), sigdigits=3)), 11),
              lpad(round(r.time, digits=1), 8), " s")
    end
  end
end

##
using Plots

# The surface profiles, from the second cell.
pProfile = plot(xlabel="angle from the upstream stagnation point [deg]",
                ylabel="P on r = $(round(R_RING, digits=3)) m  [Pa]", legend=:topright)
for (w, lab) in ((:cut, "cut cells"), (:staircase, "SlipWall (staircase)"), (:ghost, "GhostCellWall"))
  haskey(runs, w) || continue
  plot!(pProfile, rad2deg.(runs[w][1]), runs[w][2], label=lab, lw=2)
end

# The field, from the first, each octree cell drawn as its own rectangle.
grid   = integ.grid
lo, hi = fluidBox(7)
pField = plot(xlims=(lo[1],hi[1]), ylims=(lo[2],hi[2]), aspect_ratio=:equal,
              legend=false, xlabel="x [m]", ylabel="y [m]", title="Pressure [Pa], t = $T_END s")
pmin, pmax = P_AMB, Oblique.reduceMax(grid, integ.V, L.iP)
for c = 1:grid.nCells
  Oblique.isOwned(grid, c) || continue
  xc = Oblique.cellCentroid(grid, c); h = Oblique.cellSize(grid, c)
  v  = clamp((integ.V[c, L.iP] - pmin)/(pmax - pmin), 0, 1)
  plot!(pField, Shape(xc[1] .+ 0.5*h[1]*[-1,1,1,-1], xc[2] .+ 0.5*h[2]*[-1,-1,1,1]),
        c = cgrad(:turbo)[v], lw = 0, lc = :match)
end

plot(pField, pProfile, layout=(2,1), size=(900,900))
