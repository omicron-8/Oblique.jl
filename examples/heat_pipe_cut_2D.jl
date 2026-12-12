# Conduction through a pipe wall on a mesh that does not fit it, against the
# exact answer.
#
# This is the example for diffusion on cut cells and the corrected face
# gradient. A steel pipe, its bore held at 500 degC and its outer skin at
# 50 degC, sits in a square octree that knows nothing about circles: both
# surfaces are embedded, one body carrying the two with their own tags,
# and every side of the box is buried in the solid, so the answer is
# decided at the two cut walls alone. The steady state is exact:
#
#     T(r) = T_out + (T_in - T_out) ln(r_out/r) / ln(r_out/r_in)
#     q    = 2 pi lambda (T_in - T_out) / ln(r_out/r_in) = 145.333 kW per metre
#
# WHAT IT MEASURES, the steady state at three levels, the face gradient the only
# difference between the halves:
#
#   scheme        level   cells   err [K]  order   q [kW/m]   q err    time
#   Uncorrected       5     492    5.6918          137.272    5.547%  0.015s
#   Uncorrected       6    1848    3.3505   0.76   140.500    3.325%  0.061s
#   Uncorrected       7    7104    1.6056   1.06   143.015    1.595%  0.278s
#   Corrected         5     492    2.1245          144.831    0.345%  0.052s
#   Corrected         6    1848    0.5745   1.89   145.198    0.093%  0.214s
#   Corrected         7    7104    0.1328   2.11   145.296    0.025%  0.892s
#                                                  145.333    exact
#
# - Read the heat load. Uncorrected, 7104 cells are 1.6% light; corrected, 492
#   cells are 0.35% light, in a fifth of the time. At one level the correction
#   costs about 3.5 times.
# - The correction is exactly zero on every face where the mesh is orthogonal,
#   which is why 'Uncorrected' is the default. Its median is 0.159 of the
#   two-point part on faces touching a cut cell and 0.192 at coarse-fine faces.
# - It forgives the cell gradient it is built from. Against the analytic
#   gradient, 'GreenGauss' is a median 28% wrong on a cut cell (586% on one
#   sliver) where 'LeastSquares' is 1.4%, and both reach second order: a
#   correction of 16% of the face term, 28% wrong, is a 4% error in that flux,
#   where leaving it out is 100%. 'LeastSquares' keeps the better order
#   (1.89/2.11 against 1.69/1.97), and 'GreenGauss''s heat load stalls at
#   0.044% where the least-squares schemes reach 0.020% to 0.027%.
# - Seven solver routes reach the same discrete answer, to 9.4e-13 K of 450:
#
#     matrix-free BiCGStab/BlockLU    0.338 s     (the reference)
#     deferred x2 over DirectLU       0.213 s     5.7e-14 K
#     deferred x2 over BlockLU        0.209 s     5.7e-14 K
#     deferred x2 over GaussSeidel    0.650 s     5.7e-14 K
#     wide DirectLU, one solve        0.067 s     9.4e-13 K
#     matrix-free BiCGStab/multigrid  0.450 s     5.7e-14 K
#     matrix-free GMRES/multigrid     0.553 s     5.7e-14 K
#
#   The correction is not a two-point relation, so a solver that reads the
#   operator as a two-point matrix or a sweep would solve the uncorrected
#   system and is refused. The correction is applied (matrix-free),
#   deferred ('DeferredCorrection' around an assembled solver) or assembled
#   ('DirectLU(wide = true)', the gradient's weights in the matrix), the last
#   three times faster than the next, since it never rebuilds the cell
#   gradient. The multigrid does not pay at a few thousand cells, and GMRES
#   measures each row against its diagonal ('ScaledMaxNorm'), a sliver's row
#   being large.
# - The implicit scheme does not mind the slivers ('minFraction' 2.4e-3 at
#   level 6): its step asks the mesh for its scale, not the fluid.
# - The transient's 'closure', what enters the bore less what leaves the skin
#   and the rate the wall stores, falls from 0.46 to 8e-16 as the wall comes to
#   steady state over the hour (its diffusion time is 392 s). While the
#   transient runs it measures the difference over the 308 s print interval,
#   not the solver.
#
# The default run is the hour's transient and the table: about a minute on one
# thread. The solver routes and the gradient measurements are the study.

using Oblique
using Printf

# THE STUDY IN THIS FILE IS OFF BY DEFAULT. To reproduce the solver routes and
# the gradient measurements:
#
#     OBLIQUE_STUDIES=1 julia heat_pipe_cut_2D.jl
#
STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

# --- The pipe. Steel, and a size a real one might be. -----------------------
const LAMBDA = 45.0        # W/m/K
const RHOCP  = 3.6e6       # J/m^3/K
const R_IN   = 0.05        # m, bore radius
const R_OUT  = 0.12        # m, outer radius
const T_IN   = 500.0       # degC, held at the bore
const T_OUT  =  50.0       # degC, held at the skin
const BOX    = 0.30        # m, the square the octree covers
const CTR    = [0.5*BOX, 0.5*BOX]

# The exact steady solution and the exact heat load, per metre of pipe.
Texact(r)    = T_OUT + (T_IN - T_OUT) * log(R_OUT/r) / log(R_OUT/R_IN)
const QEXACT = 2pi * LAMBDA * (T_IN - T_OUT) / log(R_OUT/R_IN)

diffusionModel() = Oblique.ConstantDiffusion(lambda = LAMBDA, rhoCapacity = RHOCP)

# ONE body carrying TWO named surfaces: the union of the bore's disc
# and the complement of the skin's, tagged separately, so the fluid is the shell
# between them and each surface arrives as its own 'BoundaryGroup' with its own
# condition. Two bodies could not express that.
pipeGeometry() = Oblique.CSGUnion(Oblique.Tagged(Oblique.Sphere(CTR, R_IN), 1),
                              Oblique.Tagged(Oblique.CSGComplement(Oblique.Sphere(CTR, R_OUT)), 2))

const SURFACES = Dict(Int8(1) => :bore, Int8(2) => :skin)

# 'refine' is 'nothing' for a uniform mesh, or a distance in cell widths for one
# graded towards the body: a cell is split while it is within that many of its
# own widths of the surface, down to 'maxLevel'. The study's graded mesh has
# coarse-fine faces as well as cut cells.
function pipeMesh(level; refine = nothing, maxLevel = level)
  geom = pipeGeometry()
  grid = refine === nothing ?
    Oblique.OctreeGrid([0.0, 0.0], [BOX, BOX]; level = level) :
    Oblique.OctreeGrid([0.0, 0.0], [BOX, BOX]; level = level, maxLevel = maxLevel,
                   refine = (x, l) -> abs(Oblique.signedDistance(geom, x, 0.0)) <
                                      refine * BOX / 2.0^l)

  # 'redistribute = false': nothing in diffusionEq.jl calls the operator, the
  # implicit scheme being the answer to a parabolic sliver, so the
  # neighbourhoods would be setup cost for nothing.
  Oblique.embedBoundary!(grid, geom; names = SURFACES, redistribute = false)

  # The domain's own sides are buried inside the solid and never see fluid.
  # They still need a condition -- every group does -- and it cannot matter
  # which; that is what makes this case a statement about the two cut walls
  # alone.
  for s in (:left, :right, :top, :bottom)
    Oblique.setBC!(grid, s, Oblique.Zerograd())
  end
  Oblique.setBC!(grid, :bore, Oblique.FixedValue(T_IN))
  Oblique.setBC!(grid, :skin, Oblique.FixedValue(T_OUT))
  return grid
end

# Heat crossing a named surface, W per metre of pipe. Read off the ghost values
# the condition put there, through the face's own conductance -- the same
# 'faceArea' (an aperture) and 'faceDistance' (to the fluid centroid, doubled
# for a ghost) the operator integrated.
function wallHeat(integ, name)
  grid = integ.grid
  g    = grid.boundaryGroup[name]
  sum(Oblique.faceConductance(diffusionModel(), grid, g.bface[ib]) *
      (integ.U[g.gcell[ib],1] - integ.U[g.bcell[ib],1]) * RHOCP for ib = 1:g.nf)
end

storedHeat(integ) = RHOCP * sum(integ.U[c,1] * Oblique.cellVolume(integ.grid, c)
                                for c = 1:integ.grid.nCells if Oblique.isOwned(integ.grid, c))

# Volume-weighted mean |T - T_exact| over the fluid, in kelvin.
function profileError(integ)
  grid   = integ.grid
  err, V = 0.0, 0.0
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) || continue
    x = Oblique.cellCentroid(grid, c)
    v = Oblique.cellVolume(grid, c)
    err += abs(integ.U[c,1] - Texact(hypot(x[1]-CTR[1], x[2]-CTR[2]))) * v
    V   += v
  end
  return err / V
end

# The exact steady field sampled where each cell's value lives, with the ghosts
# filled by the pipe's two conditions: what the study measures a gradient and a
# face correction against.
function exactField(grid)
  U = zeros(grid.nCells, 1)
  for c = 1:grid.nCells
    x = Oblique.valueLocation(grid, c)          # a volume average is a point value here
    U[c,1] = Texact(max(hypot(x[1]-CTR[1], x[2]-CTR[2]), 1.0e-9))
  end
  Oblique.updateBoundary!(grid, U, zeros(grid.nCells, 0), 0.0, Oblique.Diffusion(diffusionModel()),
                     Oblique.SerialExec())
  return U
end

function main(; level          = 6,
                faceGradient   = Oblique.Corrected(),
                solver         = Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 2),
                refine         = nothing,
                maxLevel       = level,
                finalTime      = 3600.0,
                steps          = nothing,   # ...or a step count, resolved below
                Fo             = 100.0,
                verbose        = true,
                vtk            = false)

  # 'Corrected' is not the default: on an orthogonal face the correction is
  # zero, so a body-free mesh would pay a cell-gradient pass for nothing. It
  # reads the two cells' gradients, so neither the assembled matrix nor a sweep
  # can express it: a bare 'DirectLU' is refused, and 'DeferredCorrection'
  # measures the defect with the operator's own apply and leaves the inner
  # solve a correction equation it can express.
  problem = Oblique.Problem(Oblique.Diffusion(diffusionModel()),
                        Oblique.DiffusionFV(faceGradient = faceGradient))
  scheme  = Oblique.ImplicitEuler(solver)
  control = Oblique.StepControl(fo = Fo)

  grid = pipeMesh(level; refine = refine, maxLevel = maxLevel)

  # A step count rather than an end time is what the tables below want: 'Fo' is
  # an accuracy target for an unconditionally stable scheme, so 'dt' is whatever
  # the mesh gives and the useful control is "run far enough past steady". The
  # step depends on the mesh alone, so it is known before the run exists.
  dt = Oblique.diffusionStableStep(problem, scheme, control, grid)
  if steps !== nothing
    finalTime = steps * dt
  end

  if verbose
    rep = Oblique.cutReport(grid.cut)
    println("cells ", count(c -> Oblique.isOwned(grid, c), 1:grid.nCells),
            "   cut ", length(grid.cut),
            "   minFraction ", round(rep.minFraction, sigdigits = 3),
            "   small ", rep.small,
            "   dt ", round(dt, digits = 2), " s")
    println("wall diffusion time L^2/alpha = ",
            round((R_OUT-R_IN)^2 / Oblique.thermalDiffusivity(diffusionModel()),
                  digits = 1), " s")
  end

  # The transient balance. What enters the bore, minus what leaves the skin,
  # minus the rate the wall stores energy, must be zero -- and it is a
  # statement about cut faces, every cell against either surface having been
  # clipped. Kept as a closure over the previous diagnostic's stored heat.
  prevE = Ref(NaN)
  prevT = Ref(0.0)
  diagnostics = function(integ, n)
    time = integ.t
    E    = storedHeat(integ)
    # 'wallHeat' is signed by the ghost-minus-interior difference, so it is
    # positive where heat flows into the fluid. At the bore that is the sign it
    # comes out with; at the skin the flow is the other way.
    qIn  =  wallHeat(integ, :bore)
    qOut = -wallHeat(integ, :skin)
    # 'dE/dt' is differenced over the print interval, so the closure is only
    # as good as that difference while the transient is fast -- see the header.
    first = time <= prevT[]
    dEdt  = first ? 0.0 : (E - prevE[]) / (time - prevT[])
    bal   = (qIn - qOut - dEdt) / max(abs(qIn), 1.0)
    prevE[] = E; prevT[] = time
    println("t=", lpad(round(time, digits = 1), 7), " s",
            "  qIn=",  lpad(round(qIn/1000,  digits = 2), 9), " kW/m",
            "  qOut=", lpad(round(qOut/1000, digits = 2), 8), " kW/m",
            "  dE/dt=", lpad(round(dEdt/1000, digits = 2), 9), " kW/m",
            "  closure=", lpad(first ? "-" : string(round(bal, sigdigits = 3)), 11),
            "  maxT=", lpad(round(Oblique.reduceMax(grid, integ.U, 1), digits = 2), 7))
  end

  output = function(integ, n)
    Oblique.outputVTK(integ.grid, n, "outHeatPipeCut2D",
                   [(var = view(integ.U, 1:integ.grid.nCells, 1), name = "T[degC]")], [])
  end

  every     = Oblique.EveryTime(finalTime/12)
  callbacks = ()
  verbose && (callbacks = (callbacks..., Oblique.Callback(every, diagnostics)))
  vtk     && (callbacks = (callbacks..., Oblique.Callback(every, output)))
  integ = Oblique.init(problem, scheme, grid; ws = Oblique.Workspace(60 * grid.nCells),
                   control = control, callbacks = callbacks)

  # Cold start: the whole wall at the outside temperature, the bore switched on
  # at t = 0.
  fill!(integ.U, T_OUT)
  Oblique.sync!(integ)

  t = Oblique.solve!(integ, finalTime)

  qIn  = abs(wallHeat(integ, :bore))
  err  = profileError(integ)
  if verbose
    println("\nafter ", round(t, digits = 1), " s:")
    println("  mean |T - T_exact| = ", round(err, digits = 4), " K",
            "   (out of a ", round(T_IN - T_OUT, digits = 0), " K range)")
    println("  heat load          = ", round(qIn/1000, digits = 3), " kW/m",
            "   exact ", round(QEXACT/1000, digits = 3),
            "   error ", round(100*abs(qIn - QEXACT)/QEXACT, digits = 3), "%")
  end

  return (integ,
          (err = err, q = qIn, qerr = abs(qIn - QEXACT)/QEXACT,
           cells = count(c -> Oblique.isOwned(grid, c), 1:grid.nCells)))
end

# A steady solve, which is what the tables below measure. 'Fo' is an accuracy
# target for an unconditionally stable scheme, not a stability limit, so three
# hundred steps at Fo = 500 is a very long way past steady -- and the answer
# does not depend on how it got there, which is the whole point of asking for
# the steady state rather than for a trajectory.
steady(; kw...) = main(; steps = 300, Fo = 500.0, verbose = false, kw...)

##
# The transient: an hour of conduction after the bore is switched on.
@time integ, res = main(vtk = false);

##
# The table: the two face gradients at three levels, against the exact answer.
uncorrected() = Oblique.DirectLU()
corrected()   = Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 2)

# Warmed, and the best of three: the first solve of a session is mostly
# compilation, and a per-row time carrying it says nothing about either scheme.
function warmTime(level, fg, sv)
  steady(level = 4, faceGradient = fg, solver = sv())
  minimum(begin
            t0 = time()
            steady(level = level, faceGradient = fg, solver = sv())
            time() - t0
          end for _ = 1:3)
end

@printf("\n%-13s %5s %7s %9s %6s %10s %8s %8s\n",
        "scheme", "level", "cells", "err [K]", "order", "q [kW/m]", "q err", "time")
for (name, fg, sv) in (("Uncorrected", Oblique.Uncorrected(), uncorrected),
                       ("Corrected",   Oblique.Corrected(),   corrected))
  prev = nothing
  for lev = 5:7
    _, r = steady(level = lev, faceGradient = fg, solver = sv())
    @printf("%-13s %5d %7d %9.4f %6s %10.3f %7.3f%% %7.3fs\n",
            name, lev, r.cells, r.err,
            prev === nothing ? "" : @sprintf("%.2f", log2(prev/r.err)),
            r.q/1000, 100*r.qerr, warmTime(lev, fg, sv))
    prev = r.err
  end
end
@printf("%-13s %5s %7s %9s %6s %10.3f\n", "exact", "", "", "", "", QEXACT/1000)

##
# The study, first the solver routes: the correction applied,
# deferred or assembled must give one answer, and a solver that would solve
# the uncorrected system instead is refused.
if !STUDIES
  println("\n(the solver routes are skipped; OBLIQUE_STUDIES=1 runs them)")
else
  println("\nthe same discrete answer, seven ways (level 6):")
  ref = nothing
  for (name, sv) in
      (("matrix-free BiCGStab/BlockLU", () -> Oblique.BiCGStab(preconditioner = Oblique.BlockLU(),
                                                           tol = 1.0e-14, maxIter = 2000)),
       ("deferred x2 over DirectLU",    () -> Oblique.DeferredCorrection(Oblique.DirectLU();
                                                                     passes = 2)),
       ("deferred x2 over BlockLU",     () -> Oblique.DeferredCorrection(Oblique.BlockLU();
                                                                     passes = 2)),
       ("deferred x2 over GaussSeidel", () -> Oblique.DeferredCorrection(
                                                Oblique.GaussSeidel(nSweeps = 10); passes = 2)),
       ("wide DirectLU, one solve",     () -> Oblique.DirectLU(wide = true)),
       ("matrix-free BiCGStab/multigrid", () -> Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                             tol = 1.0e-14, maxIter = 2000)),
       ("matrix-free GMRES/multigrid",  () -> Oblique.GMRES(preconditioner = Oblique.AggregationAMG(),
                                                        tol = 1.0e-14, maxIter = 2000,
                                                        norm = Oblique.ScaledMaxNorm())))
    run, r = steady(level = 6, solver = sv())
    t = warmTime(6, Oblique.Corrected(), sv)
    if ref === nothing
      global ref = run
      println("  ", rpad(name, 30), "q = ", round(r.q/1000, digits = 4), " kW/m",
              "   ", @sprintf("%6.3fs", t), "   (the reference)")
    else
      dif = maximum(abs(run.U[c,1] - ref.U[c,1])
                    for c = 1:ref.grid.nCells if Oblique.isOwned(ref.grid, c))
      println("  ", rpad(name, 30), "q = ", round(r.q/1000, digits = 4), " kW/m",
              "   ", @sprintf("%6.3fs", t),
              "   max|. - reference| = ", round(dif, sigdigits = 3), " K")
    end
  end

  # ... and the two that are refused. 'appliesGivenOperator' is the predicate and
  # it defaults to 'false', so a solver that has not declared is refused loudly
  # rather than assumed -- and a wide solver inside a deferred correction is
  # refused from the other direction, its 'N' being the 'M' the outer iteration
  # exists to correct.
  print("\n  bare DirectLU on the corrected system:     ")
  try
    steady(level = 4, solver = Oblique.DirectLU())
    println("NOT refused -- that is a bug")
  catch err
    println(first(split(sprint(showerror, err), ":")), " -> refused")
  end
  print("  DeferredCorrection over a wide DirectLU:  ")
  try
    Oblique.DeferredCorrection(Oblique.DirectLU(wide = true))
    println("NOT refused -- that is a bug")
  catch err
    println(first(split(sprint(showerror, err), ":")), " -> refused")
  end
end

##
# The study, then where the correction lives and how much the cell gradient
# under it matters. The mesh is refined towards the body, so it has
# coarse-fine faces as well as cut cells, the only places a Cartesian mesh is
# not orthogonal.
if !STUDIES
  println("\n(the correction and gradient measurements are skipped; OBLIQUE_STUDIES=1 runs them)")
else
  println("\ncorrection size, |corr| / |two-point part|, by face kind:")
  for (name, refine) in (("uniform level 6", nothing), ("refined 4 -> 6", 2.5))
    # 'local', because this cell is meant to be run after the first one and a
    # global 'grid' may be defined by then.
    local grid = refine === nothing ? pipeMesh(6) :
                                      pipeMesh(4; refine = refine, maxLevel = 6)
    U = exactField(grid)

    G = zeros(grid.nCells, 2)
    Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), grid, view(U, :, 1), Oblique.SerialExec();
              cells = Oblique.notGhostMask(grid))

    bucket = Dict(:cut => Float64[], :coarsefine => Float64[], :orthogonal => Float64[])
    for f = 1:grid.nFaces
      Oblique.isWallFace(grid, f) && continue
      cL = Oblique.LCell(grid, f); cR = Oblique.RCell(grid, f)
      Oblique.cellNeedsGradient(grid, cL) && Oblique.cellNeedsGradient(grid, cR) || continue
      fg  = Oblique.faceGradient(grid, f, G)
      two = fg.w * (U[cR,1] - U[cL,1])
      two == 0.0 && continue
      k = (Oblique.isCutCell(grid.cut, cL) || Oblique.isCutCell(grid.cut, cR)) ? :cut :
          (Oblique.cellSize(grid, cL)[1] != Oblique.cellSize(grid, cR)[1]) ? :coarsefine :
          :orthogonal
      push!(bucket[k], abs(fg.corr) / abs(two))
    end
    @printf("  %-16s", name)
    for k in (:cut, :coarsefine, :orthogonal)
      v = sort(bucket[k])
      @printf("%-11s n=%-4d med %6.4f  max %7.4f   ", k, length(v),
              isempty(v) ? 0.0 : v[max(1, length(v)>>1)], isempty(v) ? 0.0 : v[end])
    end
    println()
  end
  println("  -- exactly 0.0 on every orthogonal face, which is most of the mesh,",
          "\n     and why 'Uncorrected' is still the default.")

  # The cell gradient the correction is built from, measured against the analytic
  # one -- exactly where the correction reads it. This is the evidence for the
  # header's second point, and it is the surprising number in the file.
  println("\nrelative error of the CELL GRADIENT, on the refined 4 -> 6 mesh:")
  let grid = pipeMesh(4; refine = 2.5, maxLevel = 6)
    U = exactField(grid)

    # dT/dr = -(T_in - T_out) / (r * ln(r_out/r_in)), radially outward
    function gradExact(x)
      dx = x[1]-CTR[1]; dy = x[2]-CTR[2]; r = hypot(dx, dy)
      k  = -(T_IN - T_OUT) / log(R_OUT/R_IN) / r
      return (k*dx/r, k*dy/r, abs(k))
    end

    for (name, gs) in (("LeastSquares(Wide)", Oblique.LeastSquares(Oblique.WideNeighbours())),
                       ("GreenGauss",         Oblique.GreenGauss()))
      G = zeros(grid.nCells, 2)
      Oblique.grad!(G, gs, grid, view(U, :, 1), Oblique.SerialExec();
                cells = Oblique.notGhostMask(grid))
      bucket = Dict(:cut => Float64[], :coarsefine => Float64[], :orthogonal => Float64[])
      for c = 1:grid.nCells
        Oblique.isOwned(grid, c) && Oblique.cellVolume(grid, c) > 0 || continue
        gx, gy, mag = gradExact(Oblique.valueLocation(grid, c))
        e = hypot(G[c,1]-gx, G[c,2]-gy) / mag
        k = Oblique.isCutCell(grid.cut, c) ? :cut :
            (Oblique.nCellFaces(grid, c) > 4 ? :coarsefine : :orthogonal)
        push!(bucket[k], e)
      end
      @printf("  %-20s", name)
      for k in (:cut, :coarsefine, :orthogonal)
        v = sort(bucket[k])
        @printf("%-11s n=%-4d med %6.4f  max %7.4f   ", k, length(v),
                v[max(1, length(v)>>1)], v[end])
      end
      println()
    end
  end

  # And what that does to the answer. Four schemes; much less than one would
  # guess from the table above.
  println("\nthe cell gradient under the correction (levels 5/6/7):")
  for (name, gs) in (("LeastSquares(Wide)",   Oblique.LeastSquares(Oblique.WideNeighbours())),
                     ("LeastSquares(Face)",   Oblique.LeastSquares(Oblique.FaceNeighbours())),
                     ("LeastSquares(Corner)", Oblique.LeastSquares(Oblique.CornerNeighbours())),
                     ("GreenGauss",           Oblique.GreenGauss()))
    errs = Float64[]; qs = Float64[]
    for lev = 5:7
      _, r = steady(level = lev, faceGradient = Oblique.Corrected(gs),
                    solver = Oblique.DeferredCorrection(Oblique.DirectLU(); passes = 2))
      push!(errs, r.err); push!(qs, 100*r.qerr)
    end
    @printf("  %-22s err %s   order %s   q err %s\n", name,
            join([@sprintf("%7.4f", e) for e in errs], " "),
            join([@sprintf("%.2f", log2(errs[i-1]/errs[i])) for i = 2:3], " "),
            join([@sprintf("%6.3f%%", q) for q in qs], " "))
  end
  println("  -- 'GreenGauss' is a median 28% wrong on a cut cell here ('LeastSquares'",
          "\n     1.4%) and still gets an answer, because a correction that is 16% of",
          "\n     the face term can afford to be wrong where leaving it out cannot.")
end

##
# The radial profile against the logarithm it should be. Every cell is a
# separate point, so the scatter's thickness is the error.
using Plots

function radial(integ)
  grid = integ.grid
  r = Float64[]; T = Float64[]
  for c = 1:grid.nCells
    Oblique.isOwned(grid, c) && Oblique.cellVolume(grid, c) > 0 || continue
    x = Oblique.cellCentroid(grid, c)
    push!(r, hypot(x[1]-CTR[1], x[2]-CTR[2])); push!(T, integ.U[c,1])
  end
  return r, T
end

runU, _ = steady(level = 6, faceGradient = Oblique.Uncorrected(), solver = Oblique.DirectLU())
runC, _ = steady(level = 6)

rr = range(R_IN, R_OUT, length = 200)
plt = plot(rr, Texact.(rr), lw = 3, c = :black, label = "exact",
           xlabel = "r [m]", ylabel = "T [degC]",
           title = "pipe wall, level 6 (1848 cells)")
scatter!(plt, radial(runU)..., ms = 2, mc = :red,   msw = 0,
         label = "Uncorrected")
scatter!(plt, radial(runC)..., ms = 2, mc = :blue,  msw = 0,
         label = "Corrected")
