# A circular blast on a statically refined octree.
#
# The example for the 'OctreeGrid' built from a refinement criterion. The
# physics is 'blast_2D.jl''s in a 2 m box; the criterion asks for level 8
# (7.8 mm) everywhere the blast will reach, a disc of 0.42 m for a shock that
# gets to 0.36 m, and level 5 (6.25 cm) elsewhere. That is a jump of three
# levels across the disc's edge, which 2:1 balance grades with a level-7 and a
# level-6 collar, so the criterion is written against the physics alone. The
# mesh is built once and frozen, so it brackets the shock's whole path;
# 'blast_regrid_2D.jl' follows the shock instead.
#
# WHAT IT MEASURES:
#
#   mesh                     cells    profile against the uniform run
#   octree, levels 5 to 8    10084    3e-8 worst
#   uniform level 8          65536
#
# - Balance added 372 cells to the criterion's 9712, in three sweeps.
# - Everywhere the solution has left its initial state the two meshes are the
#   same mesh, so the radial pressure profiles differ only by round-off.
# - The saving is in cells alone: the global step is the finest cell's, so a
#   coarse cell takes as many steps as a fine one, as the level report says.
# - On cells of several sizes a conserved total is weighted by volume, and the
#   mirror symmetry is checked through a map from each cell to its mirror's
#   position.
#
# The default run, with the uniform comparison, takes about half a minute.

using Oblique

const LEN     = 2.0            # m, square domain
const CENTRE  = (0.5*LEN, 0.5*LEN)
const RADIUS  = 0.15           # m, the high-pressure disc
const REACH   = 0.42           # m, refine out to here -- the shock gets to 0.36
const T_END   = 1.2e-4         # s

const BASELEVEL = 5            #  32 x 32 background, cells of 6.25 cm
const MAXLEVEL  = 8            # 256 x 256 where it matters, cells of 7.8 mm

# The physics and its discretisation, the marching scheme and the step control,
# shared by every run in this file.
const PROBLEM = Oblique.Problem(
    Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4)),
    Oblique.FiniteVolume(flux           = Oblique.RoeFlux(),
                     reconstruction = Oblique.Venkatakrishnan(0.3),
                     gradient       = Oblique.LeastSquares(Oblique.WideNeighbours())))   # face + vertex neighbours
const SCHEME  = Oblique.MUSCLHancock()
const CONTROL = Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd())    # land exactly on T_END
const L       = Oblique.layout(PROBLEM.physics)                                # the columns of U and V

radiusFrom(p) = sqrt((p[1]-CENTRE[1])^2 + (p[2]-CENTRE[2])^2)

# The refinement criterion: resolve everywhere the blast reaches. It says
# nothing about grading, which balance supplies, and ignores the level it is
# handed, so every cell inside the disc is driven to maxLevel.
refineBlast(x, level) = radiusFrom(x) < REACH

function makeGrid(kind::Symbol)
  x0, x1 = [0.0, 0.0], [LEN, LEN]
  kind === :amr    && return Oblique.OctreeGrid(x0, x1; level = BASELEVEL, maxLevel = MAXLEVEL,
                                            refine = refineBlast, verbose = true)
  kind === :fine   && return Oblique.OctreeGrid(x0, x1; level = MAXLEVEL)
  kind === :coarse && return Oblique.OctreeGrid(x0, x1; level = BASELEVEL)
  error("unknown grid kind $kind, expected :amr, :fine or :coarse")
end

# A conserved total on a mesh of several cell sizes is weighted by volume.
weightedTotal(grid, U, k) =
  sum(U[c,k] * Oblique.cellVolume(grid, c) for c = 1:grid.nCells if Oblique.isOwned(grid, c))

# The blast is circular and the domain, the background mesh and the criterion
# are all symmetric under swapping x and y, so the solution must be too. Off a
# structured grid the mirrored cell has to be looked up by position; the map is
# built once here rather than searched per step.
function mirrorMap(grid)
  key(p)  = (round(p[1], digits = 12), round(p[2], digits = 12))
  index   = Dict{Tuple{Float64,Float64},Int}()
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) && (index[key(Oblique.cellCentroid(grid, c))] = c)
  end
  mirror  = zeros(Int, grid.nCells)
  missing = 0
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) || continue
    p = Oblique.cellCentroid(grid, c)
    mirror[c] = get(index, key((p[2], p[1])), 0)
    mirror[c] == 0 && (missing += 1)
  end
  # An incomplete map would make the symmetry diagnostic below report zero for
  # the best of reasons and the worst of reasons alike.
  missing == 0 || error("the mesh is not symmetric under swapping x and y: ",
                        missing, " cells have no mirror")
  return mirror
end

# Pressure against radius, averaged in bins and weighted by cell volume, so the
# same profile comes out of meshes with different cell sizes. This is what makes
# the refined run comparable to the uniform fine one. The bin volume comes back
# too: a bin narrower than a cell can catch no centroid at all, and an empty bin
# is nothing to compare rather than a difference of zero.
function radialProfile(integ; nBins = 40, rMax = REACH)
  grid  = integ.grid
  sum_p = zeros(nBins)
  sum_v = zeros(nBins)
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) || continue
    r = radiusFrom(Oblique.cellCentroid(grid, c))
    b = 1 + floor(Int, nBins * r / rMax)
    b <= nBins || continue
    v = Oblique.cellVolume(grid, c)
    sum_p[b] += integ.V[c, L.iP] * v
    sum_v[b] += v
  end
  r = [(b - 0.5) * rMax / nBins for b = 1:nBins]
  p = [sum_v[b] > 0 ? sum_p[b]/sum_v[b] : NaN for b = 1:nBins]
  return r, p, sum_v
end


function main(kind::Symbol = :amr; writeVTK::Bool = true)

  grid = makeGrid(kind)
  nc   = grid.nCells

  # The mesh in cells, domain volume and the cell-steps the global step costs:
  # dt comes from the finest cell wherever it sits, as the last line says.
  Oblique.levelReport(grid, name = "static mesh")
  println("split cell sides: ", Oblique.checkOctreeInvariants(grid))

  # Walls all round; the shock never reaches them within T_END, so they only
  # serve to make mass and energy exactly conserved.
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end

  # --- Output and diagnostics ---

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
    Oblique.outputVTK(integ.grid, n, "outBlastOctree2D", outListScalar, outListVector)
  end

  # The totals the run starts from, taken by the first diagnostic, which sees
  # the initial state.
  start  = Ref((mass = NaN, energy = NaN))
  mirror = mirrorMap(grid)

  diagnostics = function(integ, n)
    mass   = weightedTotal(grid, integ.U, L.irho)
    energy = weightedTotal(grid, integ.U, L.irhoEt)
    n == 0 && (start[] = (mass = mass, energy = energy))
    mass0, energy0 = start[]

    # A sign or area error at a coarse-fine face breaks this first.
    asym = 0.0
    for c = 1:grid.nCells
      m = mirror[c]
      m == 0 && continue
      asym = max(asym, abs(integ.U[c, L.irho] - integ.U[m, L.irho]))
    end

    println(
      "t=", round(integ.t*1e3, digits=4), " ms",
      "  step=", integ.step,
      "  max_P=", round(Oblique.reduceMax(grid, integ.V, L.iP), digits=1),
      "  max_U=", round(Oblique.reduceMax(grid, integ.V, L.iu), digits=3),
      "  dMass=", round((mass-mass0)/mass0, sigdigits=3),
      "  dEnergy=", round((energy-energy0)/energy0, sigdigits=3),
      "  asym=", round(asym, sigdigits=3),
    )
  end

  every = Oblique.EveryTime(T_END/20)
  integ = Oblique.init(PROBLEM, SCHEME, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control   = CONTROL,
                   callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output)))

  # --- Initial condition: a high-pressure disc at the centre ---
  Cv, R = PROBLEM.physics.thermo.Cv, PROBLEM.physics.thermo.R

  rho_in,  P_in  = 1.0,   1.0e6      # Pa
  rho_out, P_out = 0.125, 1.0e5

  U = integ.U
  for c = 1:nc
    p      = Oblique.cellCentroid(grid, c)
    rho, P = radiusFrom(p) <= RADIUS ? (rho_in, P_in) : (rho_out, P_out)

    U[c, L.irho]   = rho
    U[c, L.irhou] .= 0.0
    U[c, L.irhoEt] = rho * Cv * P/(rho*R)
  end
  Oblique.sync!(integ)

  # --- Run ---

  time = Oblique.solve!(integ, T_END)
  println("Final time reached: t=", time, " s.")

  return integ
end

##

@time integ = main(:amr);

##
# The comparison: the same case on a uniform mesh at the octree's finest level,
# 6.5 times the cells.

fine = main(:fine, writeVTK = false);

rA, pA, vA = radialProfile(integ)
rF, pF, vF = radialProfile(fine)
both       = findall(b -> vA[b] > 0 && vF[b] > 0, eachindex(rA))

println("\n   r [m]      P amr [Pa]     P fine [Pa]    rel.diff")
for b in both
  println(lpad(round(rA[b], digits=4), 8), "  ",
          lpad(round(pA[b], sigdigits=6), 14), " ",
          lpad(round(pF[b], sigdigits=6), 14), "  ",
          lpad(round(abs(pA[b]-pF[b])/pF[b], sigdigits=3), 10))
end
println("worst relative difference over the profile: ",
        round(maximum(abs.(pA[both] .- pF[both]) ./ pF[both]), sigdigits=3),
        "   (cells: ", integ.grid.nInteriorCells, " against ", fine.grid.nInteriorCells, ")")

##

using Plots
plot(rA[both], pA[both], label="octree, levels 5 to 8", xlabel="r [m]", ylabel="P [Pa]", lw=2)
plot!(rF[both], pF[both], label="uniform, level 8", ls=:dash, lw=2)
