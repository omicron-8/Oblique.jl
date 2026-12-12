# A circular blast on a mesh that follows the shock, serially or over MPI ranks.
#
# This is the example for 'regrid!', and for a mesh that adapts while it is
# decomposed. The physics is 'blast_octree_2D.jl''s, in the same box from the
# same initial condition, but the mesh starts uniform at level 5 and is rebuilt
# every four steps around wherever the pressure is not smooth (Lohner's
# indicator), so what is refined is an annulus moving outward rather than a disc
# covering the shock's whole path.
#
# The same file runs on one rank and on many. The grid always comes from a
# decomposition ('partitionedOctreeGrid' over 'mortonPartition'), and with one
# rank that is the tree 'OctreeGrid' builds. To run in parallel, uncomment the
# two lines marked "<-- MPI" and launch with
#
#     mpiexec -n 4 julia --project=.. blast_regrid_2D.jl
#
# WHAT IT MEASURES, the pressure against radius beside the same case on a
# uniform level-8 mesh of 65536 cells:
#
#   adaptation                        cells, start -> end   median     worst bin
#   0.04 / 0.01, LimitedLinear        2908 -> 9316          1.2e-5     0.11%
#   0.04 / 0.01, PiecewiseConstant    2908 -> 9316          2.5e-5     0.87%
#   0.2 / 0.05,  LimitedLinear             -> 7984          7.9e-4     0.96%
#
# - The thresholds were measured against the uniform run. Lohner's indicator
#   measures smoothness, so at 0.2 / 0.05 the mesh follows the shock while the
#   expansion behind it stays coarse; at 0.04 / 0.01 the interior is resolved
#   too, for 17% more cells and a median 66 times smaller.
# - Every way of sharing a parent's mean among its children conserves. The
#   limited-linear prolongation is second order where the field is smooth and
#   clipped at the shock, and here makes the median 2.1 times smaller.
# - The static mesh of 'blast_octree_2D.jl' agrees more closely (3e-8), being
#   level 8 everywhere the solution has moved, but holds 10084 cells from the
#   start; this mesh grows from 2908 as the blast does.
# - N ranks reproduce one rank bit for bit on every cell: the leaf set a regrid
#   decides and the arithmetic of the remap do not depend on the rank count.
#   Each regrid re-cuts the Morton curve into equal pieces. On four ranks the
#   cuts fall on the quadrants, which refine alike, and no cell moves
#   (727 -> 2329 cells each); on three they fall inside quadrants, 48, 92 and
#   188 cells move during the initial passes, and the counts stay level
#   (973/966/969 -> 3108/3104/3104).
# - The x/y symmetry diagnostic, 'asym', is printed on one rank only: it reads a
#   cell's mirror, which a decomposition puts on another rank. A diagnostic that
#   reduces, conservation or the per-rank counts, survives decomposition.
#
# The default run, with the uniform level-8 comparison, takes about half a
# minute on one thread.

using Oblique

#using MPI                                                       # <-- MPI

const LEN     = 2.0            # m, square domain
const CENTRE  = (0.5*LEN, 0.5*LEN)
const RADIUS  = 0.15           # m, the high-pressure disc
const T_END   = 1.2e-4         # s

const BASELEVEL = 5            #  32 x 32 background, cells of 6.25 cm
const MAXLEVEL  = 8            # 256 x 256 at the shock, cells of 7.8 mm

const PROBLEM = Oblique.Problem(
    Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp=1000.0, gamma=1.4)),
    Oblique.FiniteVolume(flux           = Oblique.RoeFlux(),
                     reconstruction = Oblique.Venkatakrishnan(0.3),
                     gradient       = Oblique.LeastSquares(Oblique.WideNeighbours())))   # face + vertex neighbours
const SCHEME  = Oblique.MUSCLHancock()
const CONTROL = Oblique.StepControl(cfl = 0.5, endPolicy = Oblique.LandOnEnd())    # land exactly on T_END
const L       = Oblique.layout(PROBLEM.physics)                                # the columns of U and V

radiusFrom(p) = sqrt((p[1]-CENTRE[1])^2 + (p[2]-CENTRE[2])^2)

# The adaptation says nothing about where the shock is or how fast it moves. The
# refineAbove / coarsenBelow band keeps a cell between them at its level, so it
# does not refine and coarsen on alternate regrids; two buffer layers cover the
# shock's motion over the four steps between regrids; and the prolongation is
# what a new fine cell inherits ('PiecewiseConstant()' is the first-order
# alternative). Nothing in it knows the rank count.
makeAdaptation() = Oblique.Adaptation(
    criterion    = Oblique.LohnerCriterion(state -> view(state.V, :, L.iP)),
    minLevel     = BASELEVEL ,
    maxLevel     = MAXLEVEL  ,
    refineAbove  = 0.04      ,
    coarsenBelow = 0.01      ,
    bufferLayers = 2         ,
    interval     = 4         ,
    prolongation = Oblique.LimitedLinear(),
    )

# The analytic initial condition, written against the centroid so it is the
# same field however the mesh is cut, and re-applied after each pass of the
# initial adaptation. 'sync!' is a collective.
function initialise!(integ)
  grid   = integ.grid
  Cv, R  = PROBLEM.physics.thermo.Cv, PROBLEM.physics.thermo.R
  rho_in,  P_in  = 1.0,   1.0e6      # Pa
  rho_out, P_out = 0.125, 1.0e5

  U = integ.U
  for c = 1:grid.nCells
    p      = Oblique.cellCentroid(grid, c)
    rho, P = radiusFrom(p) <= RADIUS ? (rho_in, P_in) : (rho_out, P_out)
    U[c, L.irho]   = rho
    U[c, L.irhou] .= 0.0
    U[c, L.irhoEt] = rho * Cv * P/(rho*R)
  end
  Oblique.sync!(integ)
  return
end

# A conserved total on a mesh of several cell sizes is weighted by volume, over
# owned cells only, and reduced across ranks.
weightedTotal(grid, U, k) =
  Oblique.globalSum(grid, sum(U[c,k] * Oblique.cellVolume(grid, c)
                          for c = 1:grid.nCells if Oblique.isOwned(grid, c); init = 0.0))

# The mirror under x <-> y, looked up by position and rebuilt at each use, since
# a regrid replaces the mesh. On one rank only.
function mirrorMap(grid)
  key(p) = (round(p[1], digits = 12), round(p[2], digits = 12))
  index  = Dict{Tuple{Float64,Float64},Int}()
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
  # An incomplete map would report perfect symmetry, and on an adapting mesh it
  # is also the first sign that the criterion is not symmetric.
  missing == 0 || error("the mesh is not symmetric under swapping x and y: ",
                        missing, " cells have no mirror")
  return mirror
end

# Pressure against radius, averaged in bins weighted by cell volume, so meshes
# of different cell sizes give comparable profiles; each bin is reduced across
# ranks. An empty bin is nothing to compare rather than a difference of zero.
function radialProfile(integ; nBins = 40, rMax = 0.42)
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
  sum_p = [Oblique.globalSum(grid, s) for s in sum_p]
  sum_v = [Oblique.globalSum(grid, s) for s in sum_v]
  r = [(b - 0.5) * rMax / nBins for b = 1:nBins]
  p = [sum_v[b] > 0 ? sum_p[b]/sum_v[b] : NaN for b = 1:nBins]
  return r, p, sum_v
end

ownedCount(grid) = count(c -> Oblique.isOwned(grid, c), 1:grid.nInteriorCells)

function main(kind::Symbol = :regrid, comm = Oblique.SerialComm(); writeVTK::Bool = true)

  rank = Oblique.myRank(comm)
  nR   = Oblique.nRanks(comm)
  say(args...) = rank == 0 && println(args...)

  # The whole tree, then this rank's piece of it. 'mortonPartition' keeps every
  # group of siblings on one rank, so the regrid may coarsen it; the halo depth
  # comes from the problem and the scheme. The adaptive case starts uniform and
  # coarse, and 'maxLevel' is the finest it may reach.
  x0, x1 = [0.0, 0.0], [LEN, LEN]
  tree = kind === :regrid ? Oblique.OctreeGrid(x0, x1; level = BASELEVEL, maxLevel = MAXLEVEL) :
         kind === :fine   ? Oblique.OctreeGrid(x0, x1; level = MAXLEVEL) :
         error("unknown grid kind $kind, expected :regrid or :fine")
  grid = Oblique.partitionedOctreeGrid(tree, Oblique.mortonPartition(tree, nR), rank;
                                   haloDepth = Oblique.haloDepth(PROBLEM, SCHEME), comm = comm,
                                   nRanks = nR)

  # Walls all round; the shock does not reach them by T_END, so they only make
  # mass and energy conserved. On a rank whose side is a seam the group is empty.
  for g in keys(grid.boundaryGroup)
    Oblique.setBC!(grid, g, Oblique.SlipWall())
  end

  adaptation = makeAdaptation()

  # The output list is built from the run each time: a regrid replaces the run's
  # U and V. Every rank writes a .vtu piece and rank 0 the .pvtu master.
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
    Oblique.outputVTK(integ.grid, n, "outBlastRegrid2D", outListScalar, outListVector)
  end

  # The totals the run starts from, taken by the first diagnostic, which sees
  # the adapted initial state.
  start = Ref((mass = NaN, energy = NaN))

  # Every reduction is a collective, reached by every rank; only the printing is
  # rank 0's.
  diagnostics = function(integ, n)
    mass   = weightedTotal(grid, integ.U, L.irho)
    energy = weightedTotal(grid, integ.U, L.irhoEt)
    n == 0 && (start[] = (mass = mass, energy = energy))
    mass0, energy0 = start[]
    maxP = Oblique.reduceMax(grid, integ.V, L.iP)
    hist = Oblique.levelHistogram(grid)
    last = if nR == 1
      mirror = mirrorMap(grid)
      asym   = 0.0
      for c = 1:grid.nCells
        m = mirror[c]
        m == 0 && continue
        asym = max(asym, abs(integ.U[c, L.irho] - integ.U[m, L.irho]))
      end
      ("  asym=", round(asym, sigdigits=3))
    else
      ("  perRank=", Oblique.allGather(grid, ownedCount(grid)))
    end
    say(
      "t=", round(integ.t*1e3, digits=4), " ms",
      "  step=", integ.step,
      "  cells=", sum(hist),
      "  atL", MAXLEVEL, "=", sum(hist[MAXLEVEL+1:end]),
      "  max_P=", round(maxP, digits=1),
      "  dMass=", round((mass-mass0)/mass0, sigdigits=3),
      "  dEnergy=", round((energy-energy0)/energy0, sigdigits=3),
      last...,
    )
  end

  # The 'Regrid' callback is the only difference from a driver whose mesh is
  # fixed. It rebuilds the mesh every adaptation.interval steps, where the
  # workspace is empty, and on a decomposed grid it also moves cells between
  # ranks. The arena is sized in units of max(nCells, nFaces), which a regrid
  # scales as the mesh grows.
  every     = Oblique.EveryTime(T_END/20)
  callbacks = (Oblique.Callback(every, diagnostics), Oblique.Callback(every, output))
  kind === :regrid && (callbacks = (callbacks..., Oblique.Regrid(adaptation)))
  integ = Oblique.init(PROBLEM, SCHEME, grid;
                   ws        = Oblique.Workspace(65 * max(grid.nCells, grid.nFaces)),
                   control   = CONTROL,
                   callbacks = callbacks)
  initialise!(integ)

  # The mesh is adapted to the initial condition before the first step. A
  # regrid moves a cell by one level at most, so reaching MAXLEVEL takes three
  # passes, and the analytic condition is applied again on each new mesh rather
  # than remapped from the coarse one, which would keep its smearing.
  if kind === :regrid
    say("initial adaptation:")
    for pass = 1:(MAXLEVEL - BASELEVEL)
      st = Oblique.regrid!(integ, adaptation)
      initialise!(integ)
      say("  pass ", pass, ": ", st.nRefined, " cells refined, ", st.nCoarsened, " coarsened, ",
          st.nBalance, " added by 2:1 balance", nR > 1 ? ", $(st.nMoved) cells moved rank" : "",
          " -> ", st.nCells, " cells")
      st.changed || break
    end
  end

  # Collectives, on every rank, with the output on rank 0: the cells against the
  # uniform mesh, the domain volume per level, and the cell-steps the global
  # time step costs, which is where the saving is read. 'checkOctreeInvariants'
  # reduces the leaf volume, so it also says the ranks' owned sets tile the box.
  Oblique.levelReport(grid, name = "mesh at t = 0", io = rank == 0 ? stdout : devnull)
  nSplit = Oblique.checkOctreeInvariants(grid)
  say("split cell sides: ", nSplit)
  nR > 1 && say("ranks: ", nR, "   cells per rank: ", Oblique.allGather(grid, ownedCount(grid)))

  time = Oblique.solve!(integ, T_END)
  say("Final time reached: t=", time, " s.")

  return integ
end

##

comm = Oblique.SerialComm()
#comm = Oblique.MPIComm()                                        # <-- MPI
isRoot = Oblique.myRank(comm) == 0

elapsed = @elapsed integ = main(:regrid, comm);
isRoot && println("run: ", round(elapsed, digits = 1), " s")

##
# The comparison: the same case on a uniform mesh at the finest level, on as
# many ranks as the run above.

fine = main(:fine, comm; writeVTK = false);

rA, pA, vA = radialProfile(integ)
rF, pF, vF = radialProfile(fine)
both       = findall(b -> vA[b] > 0 && vF[b] > 0, eachindex(rA))
rel        = abs.(pA[both] .- pF[both]) ./ pF[both]
cellsA     = sum(Oblique.allGather(integ.grid, ownedCount(integ.grid)))
cellsF     = sum(Oblique.allGather(fine.grid, ownedCount(fine.grid)))

if isRoot
  println("\n   r [m]      P regrid [Pa]   P fine [Pa]    rel.diff")
  for (k, b) in enumerate(both)
    println(lpad(round(rA[b], digits=4), 8), "  ",
            lpad(round(pA[b], sigdigits=6), 14), " ",
            lpad(round(pF[b], sigdigits=6), 14), "  ",
            lpad(round(rel[k], sigdigits=3), 10))
  end
  println("worst relative difference over the profile: ", round(maximum(rel), sigdigits=3),
          ", median ", round(sort(rel)[end÷2], sigdigits=3),
          "   (cells: ", cellsA, " against ", cellsF, ")")
end

##

using Plots
plot(rA[both], pA[both], label="octree, regrid 5->8", xlabel="r [m]", ylabel="P [Pa]", lw=2)
plot!(rF[both], pF[both], label="uniform, level 8", ls=:dash, lw=2)
