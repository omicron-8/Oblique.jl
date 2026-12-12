# Incompressible flow past a circular cylinder, on cut cells and on a mesh of
# blocks that fits it: steady at Re = 20 and 40, shedding vortices at Re = 100
# on a mesh that follows them.
#
# This is the example for incompressible flow on a cut mesh: PISO with a no-slip
# body the mesh does not fit, the drag and lift 'surfaceLoads' reads off it,
# BDF2 for a flow that changes in time, and a regrid that follows the wake. A
# uniform stream of unit speed passes a cylinder of unit diameter at the centre
# of a box 64 diameters square, on an octree graded from two cells per diameter
# in the far field to D/16 or D/32 at the wall, finer behind the body for the
# wake. The same cylinder runs on twelve blocks stated to 'BlockMesh' at the
# octree's spacing, which says what the cut cells' wall costs.
#
# The published values, computations unless marked: Fornberg (1980), Dennis &
# Chang (1970), Linnick & Fasel (2005), Taira & Colonius (2007), Tritton's (1959)
# measured drag and Coutanceau & Bouard's (1977) measured wakes; at Re = 100
# Williamson's (1996) Strouhal number, Park, Kwon & Choi (1998) and Liu, Zheng
# & Sung (1998):
#
#   Re    Cd                         L/D, the wake from the rear      St       Cl amplitude
#   20    2.00 to 2.06, Tritton 2.09  0.91 to 0.94
#   40    1.50 to 1.54, Tritton 1.59  2.13 to 2.35
#   100   1.33 to 1.35 (mean)                                         0.164    0.33 to 0.34
#
# WHAT IT MEASURES, one thread:
#
#   mesh   Re    cells  steps    time   result
#   D/16   20     2930   1116    16 s   Cd 2.004   L/D 0.831
#   D/32   20     9058   1974    88 s   Cd 2.012   L/D 0.904
#   D/16   40     2930   1161    16 s   Cd 1.514   L/D 2.083
#   D/32   40     9058   2243   100 s   Cd 1.512   L/D 2.223
#   D/16  100     4016   3926    86 s   St 0.1622   mean Cd 1.336   Cl amplitude 0.308
#   D/32  100    14854   7902   770 s   St 0.1657   mean Cd 1.329   Cl amplitude 0.314
#   D/16  100    11129   3944   324 s   St 0.1640   mean Cd 1.345   Cl amplitude 0.331   adaptive
#
# - At D/32 the drag is inside the published spreads at Re 20 and 40, and the
#   wake at 40, the wake at 20 0.7% short of its spread. The drag has converged
#   to 0.4% from D/16; the wakes have not, growing 9% and 7%, and at D/16 they
#   lie below the spreads.
# - At Re 100 the Strouhal number is 1% above Williamson's, the mean drag at
#   the spread's lower end (1.329 against 1.33) and the lift's amplitude 5%
#   below it; from D/16 the Strouhal number crosses the published value and the
#   lift rises towards it.
# - The adaptive row, D/16 at the wall and the mesh following the wake, has the
#   Strouhal number and the lift's amplitude on the published values (0.1640
#   and 0.331), nearer than the static mesh at D/32, on three quarters of its
#   cells (the mean over the averaged window) in 43% of its time: the static
#   wake is D/4 beyond four diameters, and the vortex street is what sets the
#   lift.
# - Beside 'cylinder_compressible_2D.jl' at Mach 0.2 and D/32 (Cd 1.989 and 1.543, L/D
#   0.979 and 2.378), whose reservoir is ten diameters upstream: the drags agree
#   to 2%.
#
# ON A MESH THAT FITS THE BODY ('cylinderBlocks'): a ring of four blocks whose
# edges are arcs, from the wall to a circle through the corners of a square 1.5
# diameters across, and eight from the square to the box. At D/16 it has twelve
# cells a quarter of the wall and D/16 across the first, D/8 across the first
# four diameters of the wake and within 1.5 of the centre line, and for the
# shedding D/4 on to sixteen diameters and within three, as the octree has;
# beyond, each cell at most 1.15 times the one before, and D/32 halves every
# cell:
#
#   mesh               Re    cells  steps    time   result
#   blocks       D/16  20     7060   1277    82 s   Cd 1.954   L/D 0.905
#   blocks       D/32  20    28240   2637   802 s   Cd 1.981   L/D 0.912
#   blocks       D/16  40     7060   1305    86 s   Cd 1.492   L/D 2.267
#   blocks       D/32  40    28240   2699   828 s   Cd 1.492   L/D 2.266
#   four blocks  D/16  40     1536   1210    19 s   Cd 1.577   L/D 1.572
#   blocks       D/16 100    11064   4470   527 s   St 0.1591   mean Cd 1.361   Cl amplitude 0.319
#   blocks       D/32 100    44256   9099  5773 s   St 0.1643   mean Cd 1.338   Cl amplitude 0.334
#
#   mesh quality ('meshQuality')    non-orthogonality    skewness    aspect ratio
#   blocks, D/16 and D/32           41 and 43, mean 9 to 10 degrees    0.40 to 0.45   33 to 35
#   four blocks                     43, mean 23 degrees                0.68           2.2
#   cut, D/16 and D/32              18, mean 4 to 5 degrees            2.0            16 and 32
#
#   The blocks' D/32 rows were measured while linear upwind's limiter bounded a
#   cell beside a condition by the cells' values alone, which moved the D/16
#   rows by up to 0.8% in the wake and 1% in the drag.
#
# - The fitted wall's wake has converged at D/16, L/D 0.905 and 0.912 at Re 20,
#   2.267 and 2.266 at Re 40, inside the published spreads, where the cut
#   mesh's grows 9% and 7% from D/16 to D/32: at D/16 the cut wall costs the
#   wake 8%, at D/32 1% and 2%. The drags agree to 1.6% at D/32, the
#   fitted wall's the lower; at Re 20 it still rises from D/16 (1.954, 1.981),
#   1% below the spread at D/32.
# - Corrected from the faces ('FaceReconstruction'), the drags at D/32 were 1%
#   to 1.7% higher on both meshes (2.033 and 1.527 cut, 2.014 and 1.509 on the
#   blocks) and the cut mesh's wakes 2% and 3% shorter (0.884 and 2.150); at
#   Re 100 the cut mesh's drag 0.8% lower and its Strouhal number 0.5% (1.319
#   and 0.1648).
# - At Re 100 the fitted wall at D/32 is on Williamson's Strouhal number
#   (0.1643) and inside the drag's and the lift's spreads (1.338 and 0.334), as
#   the adaptive cut mesh is; at D/16 its Strouhal number is 3% low (0.1591)
#   and its drag 1% above the spread (1.361).
# - The four blocks, from the wall straight to the box's sides, carry D/16 at
#   the wall and coarsen the wake with the distance from the body: the drag is
#   6% above the twelve blocks' at D/32 and the wake 31% short.
# - The blocks take 2.4 to 3 times the octree's cells, since every block in a
#   column carries the wake's spacing to the box's sides; a cell's step costs
#   about the same on both, 9 us at D/16.
# - THE CELL VELOCITY'S CORRECTION is PISO's default on both meshes, the
#   pressure's cell gradient weighted by inverse distance. Beside the wake the
#   blocks' cells are up to 33 times as tall as wide, and there the unweighted
#   gradient's correction grew without bound ten convective times in, under
#   either convection, at half the step and under PISO's default solvers.
#
# A BOX CUT SHORT. The twelve blocks at D/16, shedding at Re 100, their
# downstream blocks ending 16, 8 or 4 diameters past the body's centre instead
# of 32, under 'PressureOutlet' and under a 'ConvectiveOutlet' whose pressure is
# free, against the whole box (to t U/D = 150, averaged over the last 50):
#
#   past the body  outlet          cells  steps    time   St      mean Cd  Cl amplitude
#   32 D           PressureOutlet  11064   4470   522 s   0.1591  1.361    0.319
#   16 D           PressureOutlet   9636   4462   440 s   0.1587  1.356    0.319
#   16 D           convective       9636   4474   506 s   0.1595  1.363    0.323
#    8 D           PressureOutlet   6948   4436   284 s   0.1566  1.338    0.322
#    8 D           convective       6948   4455   333 s   0.1581  1.352    0.318
#    4 D           PressureOutlet   5604   4307   191 s   0.1455  1.267    0.344
#    4 D           convective       5604   4344   214 s   0.1492  1.287    0.302
#
# - At 8 diameters the convective outlet holds the Strouhal number, the mean
#   drag and the lift's amplitude within 0.7% of the whole box's on 37% fewer
#   cells, where 'PressureOutlet' is 1.6% and 1.7% low in the Strouhal number
#   and the drag; at 16 both are within 1.3%. The held pressure flattens each vortex's pressure deficit where it
#   crosses the plane, and the elliptic pressure carries that back to the body.
# - At 4 diameters neither holds: 'PressureOutlet' is 7% to 9% off in all
#   three, the convective outlet 6.2% low in the Strouhal number, 5.4% in the
#   drag and 5.3% in the lift's amplitude.
# - The blocks reach 32 diameters upstream and to either side, which is most of
#   their cells, so cutting the wake short saves at most half of them. With the
#   outlet in the near wake, 2.5 and 3.5 diameters past the body, a held
#   pressure draws fluid in and the wake stops shedding, where the free one
#   takes none in and sheds (the methods' page, 'ConvectiveOutlet').
#
# THE INFLOW IS FAR UPSTREAM. A velocity held uniform ten diameters ahead of the
# body, as 'cylinder_compressible_2D.jl' places its reservoir, raised the drag at
# Re 20 by 4% (2.099 against 2.013 at D/16): at this Reynolds number the body's
# influence reaches far upstream. The sides are slip walls 32 diameters away; a
# box twice as large moves the drag by 0.3%.
#
# THE MESH FOLLOWS THE WAKE by the undivided jump of each velocity component
# across a cell's faces, against the largest jump anywhere: refined above a
# quarter of it, coarsened below 0.08, every ten steps, with the body held at
# the wall's level by its distance. The jump halves as a cell is split, which
# is what bounds the refinement. Löhner's indicator, which measures smoothness
# rather than size, took the wake to the finest level, 30 000 cells for the same
# answer. Regridding every twenty steps instead moved the Strouhal number by
# 0.25%: a step after a regrid is backward Euler's, the previous level being the
# old mesh's, and that costs nothing visible.
#
# THE STEADY FLOW is marched to rest with backward Euler at a Courant number of
# one, and its answer does not depend on the step. A Gauss-Seidel momentum
# predictor is cheaper a step than the default for the same answer, as in
# 'lid_cavity_2D.jl'. The shedding flow takes BDF2, second order in time, and a
# small vortex behind the body at the start, which would otherwise shed only
# once round-off had grown into an asymmetry.
#
# THE RESTART. The shedding run writes a restart file every thousand steps and
# at its end, and the next cell continues it from the last one: the octree is
# the file's, the body is cut into it again and the conditions attached, and
# the file holds the state, BDF2's previous level, the time and the step count.
# Stopped at t U/D = 20 and continued to 40, the run ends on the uninterrupted
# run's last restart file byte for byte.
#
# The default run is Re 40 at D/16, steady, on the cut mesh and on the twelve
# blocks, then Re 100 at D/16 on the adaptive mesh for 120 convective times and
# 20 more from its restart file, and on the twelve blocks cut 8 diameters past
# the body through a convective outlet: about thirteen minutes on one thread.

using Oblique
using Printf

# THE RESOLUTION STUDY IN THIS FILE IS OFF BY DEFAULT. Without its D/32 rows it
# is about an hour on one thread, half of it the boxes cut short, and with them
# three and a half hours, an hour and a half of it the blocks shedding at D/32:
#
#     OBLIQUE_STUDIES=1 julia examples/cylinder_incompressible_2D.jl     # D/16
#     OBLIQUE_STUDIES=all julia examples/cylinder_incompressible_2D.jl   # the whole table
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")
FINEST  = get(ENV, "OBLIQUE_STUDIES", "0") == "all"   # and the finest rows

const DIAM = 1.0
const BOX  = 64.0
const CENTRE = [BOX / 2, BOX / 2]       # on a line of faces at every level

const BODY = Oblique.Sphere(CENTRE, DIAM / 2)

# An octree graded towards the body: a cell is split while it is within four of
# its own widths of the surface, down to 'wallLevel'; with 'nearWake' the first
# four diameters of the wake are held one level coarser, and with 'wake' sixteen
# diameters two levels coarser, for the vortex street. The far field is
# 'wallLevel - 5'.
function cylinderMesh(wallLevel; wake = false, nearWake = true)
  geom = BODY
  h(l) = BOX / 2.0^l
  c    = CENTRE
  refine = function (x, l)
    abs(Oblique.signedDistance(geom, x, 0.0)) < 4 * h(l) && return true
    nearWake && l < wallLevel - 1 && c[1] - DIAM < x[1] < c[1] + 4 * DIAM &&
      abs(x[2] - c[2]) < 1.5 * DIAM && return true
    return wake && l < wallLevel - 2 && c[1] - 2 * DIAM < x[1] < c[1] + 16 * DIAM &&
           abs(x[2] - c[2]) < 3 * DIAM
  end
  grid = Oblique.OctreeGrid([0.0, 0.0], [BOX, BOX]; level = wallLevel - 5, maxLevel = wallLevel,
                        refine = refine)
  # No state redistribution: the momentum solve is implicit.
  Oblique.embedBoundary!(grid, geom; names = :cylinder, redistribute = false)
  attachConditions!(grid)
  return grid
end

# A section of a block's side 'len' long whose cells start at 'h' and grow by
# at most 'q' each, as the grading takes it: (length, cells, last over first).
function growing(len, h; q = 1.15)
  n = ceil(Int, log(1 + len * (q - 1) / h) / log(q))
  lo, hi = 1.0, q                     # the growth that fills 'len' with n cells from h
  for _ = 1 : 100
    r = (lo + hi) / 2
    h * (r^n - 1) / (r - 1) > len ? (hi = r) : (lo = r)
  end
  return (len, n, ((lo + hi) / 2)^(n - 1))
end

# The same cylinder on a mesh that fits it, of twelve blocks: a ring of four,
# their edges arcs, from the wall to a circle through the corners of a square
# 1.5 diameters across, and eight from the square to the box. Its spacing is
# the octree's at 'wallLevel': at level 10, D/16 at the wall, twelve cells a
# quarter of it, and D/8 across the first four diameters of the wake and
# within 1.5 of the centre line; with 'wake' D/4 on to sixteen diameters and
# within three; beyond, each cell at most 1.15 times the one before. A level
# finer halves every cell. 'downstream' cuts the box short that many diameters
# past the body's centre, its last block ending where the box does.
function cylinderBlocks(wallLevel; wake = false, downstream = BOX - CENTRE[1],
                        outlet = Oblique.PressureOutlet(pressure = 0.0))
  k    = 2^(wallLevel - 10)
  c, r = CENTRE[1], DIAM / 2
  a    = 0.75                         # the square's half-width
  h    = 1 / 8                        # the near wake's spacing at level 10
  side = BOX - c - a                  # from the square to the box
  x    = [0.0, c - a, c + a, c + downstream]   # the corners' lattice
  y    = [0.0, c - a, c + a, BOX]
  p(i, j) = i + 4 * (j - 1)
  s    = r / sqrt(2)
  v    = [[x[i] for j = 1:4 for i = 1:4] [y[j] for j = 1:4 for i = 1:4];
          c+s c-s; c+s c+s; c-s c+s; c-s c-s]           # 17 to 20 on the wall
  ring  = (17, 18, 19, 20)
  outer = (p(3, 2), p(3, 3), p(2, 3), p(2, 2))          # the square's corners beyond them
  nxt(m) = m % 4 + 1
  down  = downstreamSections(downstream - a, h, a; wake = wake)
  band  = (1.5 - a, round(Int, (1.5 - a) / h), 1.0)
  cross = wake ? [band, (1.5, 9, 2.0), growing(side - 3 + a, 2h)] :
                 [band, growing(side - 1.5 + a, h)]
  up    = [growing(side, h)]
  fine(sec)     = [(l, n * k, g) for (l, n, g) in sec]
  reversed(sec) = [(l, n, 1 / g) for (l, n, g) in reverse(sec)]
  cells(sec)    = sum(t[2] for t in sec) * k
  nx = (cells(up), 12k, cells(down))
  ny = (cells(cross), 12k, cells(cross))
  gx = (reversed(fine(up)), 1.0, fine(down))
  gy = (reversed(fine(cross)), 1.0, fine(cross))
  blocks = [[Oblique.MeshBlock((ring[m], outer[m], outer[nxt(m)], ring[nxt(m)]), (6k, 12k);
                           grading = (2.22, 1.0)) for m = 1:4];
            [Oblique.MeshBlock((p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)), (nx[i], ny[j]);
                           grading = (gx[i], gy[j])) for j = 1:3 for i = 1:3 if (i, j) != (2, 2)]]
  arc(m, radius) = (c + radius * cos((m - 1) * pi / 2), c + radius * sin((m - 1) * pi / 2))
  mesh = Oblique.BlockMesh(v, blocks;
    edges   = [[Oblique.ArcEdge(ring[m], ring[nxt(m)], arc(m, r)) for m = 1:4];
               [Oblique.ArcEdge(outer[m], outer[nxt(m)], arc(m, a * sqrt(2))) for m = 1:4]],
    patches = [:left     => [(p(1, j), p(1, j + 1)) for j = 1:3],
               :right    => [(p(4, j), p(4, j + 1)) for j = 1:3],
               :bottom   => [(p(i, 1), p(i + 1, 1)) for i = 1:3],
               :top      => [(p(i, 4), p(i + 1, 4)) for i = 1:3],
               :cylinder => [(ring[m], ring[nxt(m)]) for m = 1:4]])
  return attachConditions!(Oblique.UnstructGrid(mesh); outlet = outlet)
end

# The wake's sections from the square to the box, 'len' long: D/8 to four
# diameters past the body, then with 'wake' D/4 to sixteen, and beyond each cell
# at most 1.15 times the one before; a box cut short ends the section it ends in.
function downstreamSections(len, h, a; wake)
  near = (4 - a, round(Int, (4 - a) / h), 1.0)
  len <= near[1] && return [(len, round(Int, len / h), 1.0)]
  rest = len - near[1]
  wake || return [near, growing(rest, h)]
  rest <= 12 && return [near, (rest, round(Int, rest / (2h)), 1.0)]
  return [near, (12.0, round(Int, 12 / (2h)), 1.0), growing(rest - 12, 2h)]
end

# The simplest mesh of blocks: four, from the wall straight to the box's sides,
# twelve cells a quarter of the wall and D/16 across the first, growing by 1.15
# outward, so the wake coarsens with the distance from the body.
function simpleCylinderBlocks()
  c, r = CENTRE[1], DIAM / 2
  s    = r / sqrt(2)
  v    = [0.0 0.0; BOX 0.0; BOX BOX; 0.0 BOX; c+s c-s; c+s c+s; c-s c+s; c-s c-s]
  box  = (2, 3, 4, 1)                                   # the box's corners beyond the wall's
  ring = (5, 6, 7, 8)
  nxt(m) = m % 4 + 1
  out  = growing(c - r, 1 / 16)
  blocks = [Oblique.MeshBlock((ring[m], box[m], box[nxt(m)], ring[nxt(m)]), (out[2], 12);
                          grading = (out[3], 1.0)) for m = 1:4]
  arc(m) = (c + r * cos((m - 1) * pi / 2), c + r * sin((m - 1) * pi / 2))
  mesh = Oblique.BlockMesh(v, blocks;
    edges   = [Oblique.ArcEdge(ring[m], ring[nxt(m)], arc(m)) for m = 1:4],
    patches = [:right => [(2, 3)], :top => [(3, 4)], :left => [(4, 1)], :bottom => [(1, 2)],
               :cylinder => [(ring[m], ring[nxt(m)]) for m = 1:4]])
  return attachConditions!(Oblique.UnstructGrid(mesh))
end

# A stream from the left, an outlet on the right, the ambient pressure unless
# given another, slip walls at the sides and a no-slip cylinder.
function attachConditions!(grid; outlet = Oblique.PressureOutlet(pressure = 0.0))
  Oblique.setBC!(grid, :left,  Oblique.VelocityInlet(velocity = [1.0, 0.0]))
  Oblique.setBC!(grid, :right, outlet)
  for side in (:top, :bottom)
    Oblique.setBC!(grid, side, Oblique.SlipWall())
  end
  Oblique.setBC!(grid, :cylinder, Oblique.NoSlipWall())
  return grid
end

problem(Re) =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = DIAM / Re),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                     faceGradient = Oblique.Corrected()))

# The length of the recirculation behind the body, in diameters from its rear:
# where u changes sign on the row of cells just above the centre line, those
# with their lowest vertex on it, on either mesh.
function wakeLength(integ)
  grid = integ.grid
  row  = Tuple{Float64,Float64}[]
  for k in Oblique.ownedCells(grid)
    x   = Oblique.cellCentroid(grid, k)
    low = minimum(Oblique.cellVertex(grid, k, i)[2] for i = 1 : Oblique.nCellVerts(grid, k))
    (x[1] > CENTRE[1] + DIAM / 2 && x[2] > CENTRE[2] && abs(low - CENTRE[2]) <= 1.0e-9) ||
      continue
    push!(row, (x[1], integ.U[k, 1]))
  end
  sort!(row)
  for k = 1 : length(row) - 1
    if row[k][2] < 0 && row[k + 1][2] >= 0
      (xa, ua), (xb, ub) = row[k], row[k + 1]
      return (xa - (xb - xa) * ua / (ub - ua) - (CENTRE[1] + DIAM / 2)) / DIAM
    end
  end
  return 0.0
end

# A run's mesh: the octree cut by the body, its wake refined for shedding with
# 'wake', the twelve blocks at the octree's spacing, cut short 'downstream' of
# the body with its 'outlet' there, or the four.
function cylinderGrid(mesh, wallLevel; wake = false, downstream = BOX - CENTRE[1],
                      outlet = Oblique.PressureOutlet(pressure = 0.0))
  mesh === :blocks && return cylinderBlocks(wallLevel; wake = wake, downstream = downstream,
                                            outlet = outlet)
  downstream == BOX - CENTRE[1] && outlet isa Oblique.PressureOutlet ||
    error("cylinderGrid: only the blocks are cut short or take another outlet.")
  mesh === :cut    && return cylinderMesh(wallLevel; wake = wake)
  mesh === :simple && return simpleCylinderBlocks()
  error("cylinderGrid: a mesh is :cut, :blocks or :simple, not :", mesh, ".")
end

# The drag and lift coefficients, the dynamic pressure being 1/2 rho U^2 D.
coefficients(integ) = 2 .* Oblique.surfaceLoads(integ, :cylinder).force ./ DIAM

# Steady flow, marched from a uniform stream until the drag stops changing.
function steady(; Re = 40.0, wallLevel = 10, mesh = :cut, tEnd = 60.0, verbose = true)
  grid  = cylinderGrid(mesh, wallLevel)
  history = Tuple{Float64,Float64}[]
  record = function (integ, n)
    push!(history, (integ.t, coefficients(integ)[1]))
    verbose && n % 10 == 0 && @printf("Re %3.0f  t U/D %5.1f  step %5d  Cd %.4f  L/D %.3f\n",
                                      Re, integ.t, integ.step, history[end][2], wakeLength(integ))
  end
  scheme = Oblique.PISO(momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true))
  integ  = Oblique.init(problem(Re), scheme, grid; ws = Oblique.Workspace(200 * grid.nCells),
                    control = Oblique.StepControl(cfl = 1.0),
                    callbacks = (Oblique.Callback(Oblique.EveryTime(1.0), record),))
  for c = 1 : grid.nCells
    integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.0, 0.0, 0.0
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  wall = time() - t0
  Cd, Cl = coefficients(integ)
  drift = abs(Cd - history[end - 10][2])          # over the last ten convective times
  res = (Re = Re, cells = length(Oblique.ownedCells(grid)), steps = integ.step, wall = wall,
         Cd = Cd, Cl = Cl, wake = wakeLength(integ), drift = drift)
  verbose && @printf("Re %.0f, D/%d, %s, %d cells: %d steps, %.0f s: Cd %.4f (drift %.0e), L/D %.3f, Cl %.0e\n",
                     Re, round(Int, 2.0^wallLevel / BOX), mesh, res.cells, res.steps, wall, Cd,
                     drift, res.wake, Cl)
  return integ, res
end

# The mesh that follows the wake: the body held at the wall's level by its
# distance, and elsewhere the undivided velocity jump across a cell's faces
# against the largest anywhere, which halves as a cell is split.
wakeAdaptation(wallLevel) =
  Oblique.Adaptation(criterion = Oblique.MaxCriterion(Oblique.GeometryCriterion(BODY; layers = 2.0),
                                              Oblique.JumpCriterion(s -> view(s.V, :, 1)),
                                              Oblique.JumpCriterion(s -> view(s.V, :, 2))),
                 minLevel = wallLevel - 5, maxLevel = wallLevel, refineAbove = 0.25,
                 coarsenBelow = 0.08, bufferLayers = 1, interval = 10)

# The shedding flow's scheme: BDF2, with a Gauss-Seidel momentum predictor.
sheddingScheme() = Oblique.PISO(timeDerivative = Oblique.BDF2(),
                            momentumSolver = Oblique.GaussSeidel(nSweeps = 4, symmetric = true))

# A callback's action recording, after every step, the time, Cd and Cl, and the
# cell count.
function sheddingRecorder()
  history = NTuple{3,Float64}[]
  cells   = Int[]
  record  = function (integ, n)
    push!(history, (integ.t, coefficients(integ)...))
    push!(cells, length(Oblique.ownedCells(integ.grid)))
  end
  return history, cells, record
end

# Over the records after the time 'from': the Strouhal number from the lift's
# upward zero crossings, the mean drag, the lift's amplitude and the mean cell
# count.
function sheddingStats(history, cells, from)
  late   = [h for h in history if h[1] > from]
  window = cells[length(cells) - length(late) + 1 : end]
  ups    = Float64[]
  for k = 2 : length(late)
    (ta, _, la), (tb, _, lb) = late[k - 1], late[k]
    la < 0 <= lb && push!(ups, ta - la * (tb - ta) / (lb - la))
  end
  St = (length(ups) - 1) / (ups[end] - ups[1])
  Cd = sum(h[2] for h in late) / length(late)
  Cl = (maximum(h[3] for h in late) - minimum(h[3] for h in late)) / 2
  return (cells = round(Int, sum(window) / length(window)), St = St, Cd = Cd, Cl = Cl,
          periods = length(ups) - 1)
end

# Shedding flow: BDF2 from a uniform stream with a small vortex behind the body,
# and over the last 'average' convective times the mean drag, the lift's
# amplitude, and the Strouhal number. With 'adaptive' the cut mesh starts refined
# at the body alone and follows the wake; with 'restart' a directory receives a
# restart file every thousand steps and at the end, its earlier files removed.
function shedding(; Re = 100.0, wallLevel = 10, mesh = :cut, tEnd = 120.0, average = 40.0,
                  adaptive = false, restart = nothing, verbose = true,
                  downstream = BOX - CENTRE[1], outlet = Oblique.PressureOutlet(pressure = 0.0))
  grid    = adaptive ? cylinderMesh(wallLevel; wake = false, nearWake = false) :
                       cylinderGrid(mesh, wallLevel; wake = true, downstream = downstream,
                                    outlet = outlet)
  history, cells, record = sheddingRecorder()
  regrid    = adaptive ? (Oblique.Regrid(wakeAdaptation(wallLevel)),) : ()
  callbacks = (regrid..., Oblique.Callback(Oblique.EveryStep(1), record))
  if restart !== nothing
    isdir(restart) && foreach(f -> startswith(f, "restart") && rm(joinpath(restart, f)),
                              readdir(restart))
    callbacks = (callbacks..., Oblique.Restart(restart; interval = 1000))
  end
  integ   = Oblique.init(problem(Re), sheddingScheme(), grid;
                     ws = Oblique.Workspace(200 * grid.nCells),
                     control = Oblique.StepControl(cfl = 0.8), callbacks = callbacks)
  for c = 1 : grid.nCells
    x  = Oblique.cellCentroid(grid, c)
    dx, dy = x[1] - CENTRE[1] - 1.5, x[2] - CENTRE[2] - 0.3
    r2 = dx^2 + dy^2
    integ.U[c, 1] = 1.0 - 0.3 * dy * exp(-r2)
    integ.U[c, 2] = 0.3 * dx * exp(-r2)
    integ.U[c, 3] = 0.0
  end
  Oblique.sync!(integ)
  t0 = time()
  Oblique.solve!(integ, tEnd)
  wall = time() - t0

  s   = sheddingStats(history, cells, tEnd - average)
  res = (Re = Re, cells = s.cells, steps = integ.step, wall = wall, St = s.St, Cd = s.Cd,
         Cl = s.Cl, periods = s.periods)
  short = downstream == BOX - CENTRE[1] ? "" :
          @sprintf(", %g D to %s", downstream, nameof(typeof(outlet)))
  verbose && @printf("Re %.0f, D/%d, %s%s%s, %d cells: %d steps, %.0f s: St %.4f, mean Cd %.4f, Cl amplitude %.4f over %d periods\n",
                     Re, round(Int, 2.0^wallLevel / BOX), mesh, adaptive ? ", adaptive" : "", short,
                     res.cells, res.steps, wall, res.St, res.Cd, res.Cl, res.periods)
  return integ, res, history
end

# The adaptive shedding run continued from the last restart file in 'dir' to the
# time 'tEnd'. The octree is the file's, the body is cut into it again and the
# conditions attached, and the file sets the state, BDF2's previous level, the
# time and the step count, so the regrids fall where they would have.
function continueShedding(dir; Re = 100.0, wallLevel = 10, tEnd = 140.0, verbose = true)
  n    = Oblique.latestRestartStep(dir)
  grid = Oblique.restartGrid(dir, n)
  Oblique.embedBoundary!(grid, BODY; names = :cylinder, redistribute = false)
  attachConditions!(grid)
  history, cells, record = sheddingRecorder()
  integ = Oblique.init(problem(Re), sheddingScheme(), grid; ws = Oblique.Workspace(200 * grid.nCells),
                   control = Oblique.StepControl(cfl = 0.8),
                   callbacks = (Oblique.Regrid(wakeAdaptation(wallLevel)),
                                Oblique.Callback(Oblique.EveryStep(1), record),
                                Oblique.Restart(dir; interval = 1000)))
  Oblique.readRestart!(integ, dir, n)
  from = integ.t
  t0   = time()
  Oblique.solve!(integ, tEnd)
  wall = time() - t0
  s    = sheddingStats(history, cells, from)
  verbose && @printf("continued from step %d at t U/D %.1f to %.1f, %d cells: %d steps, %.0f s: St %.4f, mean Cd %.4f, Cl amplitude %.4f over %d periods\n",
                     n, from, integ.t, s.cells, integ.step - n, wall, s.St, s.Cd, s.Cl, s.periods)
  return integ, s, history
end

##
# Re = 40 at sixteen cells across the diameter, to steady state.
integ, res = steady();

##
# The same on the twelve blocks, and their mesh's quality.
show(stdout, MIME("text/plain"), Oblique.meshQuality(cylinderBlocks(10))); println()
integB, resB = steady(mesh = :blocks);

##
# Re = 100, shedding, on a mesh that follows the wake, writing restart files.
const RESTART_DIR = "outCylinderIncompressible2D"
integ100, res100, history100 = shedding(adaptive = true, restart = RESTART_DIR);

##
# The same run continued from its last restart file for twenty more convective
# times.
continued, resC, historyC = continueShedding(RESTART_DIR; tEnd = 140.0);

##
# Re = 100 on the twelve blocks cut short eight diameters past the body, the
# vortex street leaving through a convective outlet whose pressure is free.
integS, resS, historyS = shedding(mesh = :blocks, downstream = 8.0,
                                  outlet = Oblique.ConvectiveOutlet());

##
# THE TABLES: both steady Reynolds numbers and the shedding one at two wall
# spacings, on the cut mesh and on the twelve blocks; the adaptive cut mesh; and
# the four blocks at Re 40.
steadyRow(label, lev, r) =
  @printf("%-14s D/%-3d %4.0f %7d %6d %6.0fs   Cd %.3f  L/D %.3f\n", label, 2^(lev - 6),
          r.Re, r.cells, r.steps, r.wall, r.Cd, r.wake)
sheddingRow(label, lev, r) =
  @printf("%-14s D/%-3d %4.0f %7d %6d %6.0fs   St %.4f  mean Cd %.3f  Cl amplitude %.3f\n",
          label, 2^(lev - 6), r.Re, r.cells, r.steps, r.wall, r.St, r.Cd, r.Cl)
if !STUDIES
  println("\n(the resolution study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  @printf("\n%-14s %-5s %4s %7s %6s %7s   %s\n", "mesh", "", "Re", "cells", "steps", "time",
          "result")
  levels = FINEST ? (10, 11) : (10,)
  for (label, mesh) in (("cut", :cut), ("blocks", :blocks))
    for Re in (20.0, 40.0), lev in levels
      steadyRow(label, lev, steady(Re = Re, wallLevel = lev, mesh = mesh, verbose = false)[2])
    end
    for lev in levels
      sheddingRow(label, lev, shedding(wallLevel = lev, mesh = mesh, tEnd = 150.0,
                                       average = 50.0, verbose = false)[2])
    end
  end
  sheddingRow("cut, adaptive", 10, shedding(tEnd = 150.0, average = 50.0, adaptive = true,
                                            verbose = false)[2])
  # The blocks cut short downstream, under each outlet.
  for L in (16.0, 8.0, 4.0), outlet in (Oblique.PressureOutlet(pressure = 0.0), Oblique.ConvectiveOutlet())
    r = shedding(mesh = :blocks, downstream = L, outlet = outlet, tEnd = 150.0, average = 50.0,
                 verbose = false)[2]
    @printf("blocks %2.0f D, %-16s %7d %6d %6.0fs   St %.4f  mean Cd %.3f  Cl amplitude %.3f\n",
            L, nameof(typeof(outlet)), r.cells, r.steps, r.wall, r.St, r.Cd, r.Cl)
  end
  steadyRow("four blocks", 10, steady(mesh = :simple, verbose = false)[2])
  FINEST || println("(D/32 is skipped; OBLIQUE_STUDIES=all runs it)")
end

##
using Plots

# The lift and the drag through the shedding run.
t = [h[1] for h in history100]
plot(t, [h[3] for h in history100], label = "Cl", lw = 1, xlabel = "U t / D")
plot!(t, [h[2] for h in history100], label = "Cd", lw = 2)
