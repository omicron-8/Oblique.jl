#
# One rank of the MPI bit-identity test. Launched by test/mpitests.jl through
# mpiexec; not meant to be run directly.
#
# What it checks is the decomposition's gate again, over the real transport: an N-rank
# run must reproduce the serial run bit for bit on every owned cell. Every rank
# computes the serial reference itself -- the grids here are small, and it is
# cheaper than gathering the answer -- so the comparison is local and only the
# verdict is reduced.
#
# The loopback suite in test/runtests.jl already covers the decomposition logic
# on the same cases. What is new here, and only here, is the wire.
#

using Oblique, MPI

comm = Oblique.MPIComm()
rank = Oblique.myRank(comm)
nR   = Oblique.nRanks(comm)

say(args...) = rank == 0 && println(args...)

# --------------------------------------------------------------------------
# Shared setup, identical to the loopback suite's
# --------------------------------------------------------------------------

N, x0, x1 = [12, 12], [0.0, 0.0], [1.0, 0.6]
tEnd = 6.0e-4

eulerProblem(; flux = Oblique.RoeFlux(), reconstruction, gradient, reconstructVars = Oblique.ConservedVars()) =
  Oblique.Problem(Oblique.Euler(dim = 2, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
              Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction, gradient = gradient,
                               reconstructVars = reconstructVars))

function initialU!(g, physics, U)
  L, Cv, R = Oblique.layout(physics), physics.thermo.Cv, physics.thermo.R
  for c = 1:g.nCells
    p   = Oblique.cellCentroid(g, c)
    rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*p[2])
    P   = 1.0e5*(1.0 + 0.30*sin(3.0*p[1] + 2.0*p[2]))
    u   =  90.0*sin(2.0*p[2])
    v   = -60.0*cos(3.0*p[1])
    U[c, L.irho]     = rho
    U[c, L.irhou[1]] = rho*u
    U[c, L.irhou[2]] = rho*v
    U[c, L.irhoEt]   = rho*(Cv*P/(rho*R) + 0.5*(u^2 + v^2))
  end
end

applyWalls!(g) = for (k, gr) in g.boundaryGroup
  gr.boundaryCondition isa Union{Oblique.Zerograd,Oblique.Periodic} || Oblique.setBC!(g, k, Oblique.SlipWall())
end

# A run on 'g', whose conditions are attached first.
newRun(problem, scheme, g; control = Oblique.StepControl(cfl = 0.4), callbacks = ()) =
  Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * max(g.nCells, g.nFaces)),
           control = control, callbacks = callbacks)

regridding(adapt) = adapt === nothing ? () : (Oblique.Regrid(adapt),)

function serialReference(problem, scheme, buildGrid; adapt = nothing)
  g = buildGrid()
  applyWalls!(g)
  integ = newRun(problem, scheme, g; callbacks = regridding(adapt))
  initialU!(g, problem.physics, integ.U)
  t = Oblique.solve!(integ, tEnd)

  ref = Dict{Int64,Vector{Float64}}()
  for c = 1:g.nCells
    Oblique.isOwned(g, c) && (ref[Oblique.domainCellId(g, c)] = integ.U[c, :])
  end
  return ref, t
end

# max |partitioned - serial| over this rank's owned cells, then over all ranks.
# globalMax is exact, so the verdict is the same number on every rank.
function compare(g, integ, ref)
  worst = 0.0
  for c = 1:g.nCells
    Oblique.isOwned(g, c) || continue
    # An id the serial run never had means the two meshes differ, which after a
    # regrid is a failure of its own and not a missing key.
    r = get(ref, Oblique.domainCellId(g, c), nothing)
    worst = max(worst, r === nothing ? Inf : maximum(abs, integ.U[c, :] .- r))
  end
  return Oblique.globalMax(g, worst)
end

# Removing a directory right after several processes wrote into it fails
# intermittently on Windows with ENOTEMPTY: the files are unlinked but the
# directory is not yet empty to the next call. Retry briefly rather than fail a
# suite over its own cleanup.
function rmTree(dir)
  for _ = 1:40
    try
      rm(dir; recursive = true, force = true)
      return
    catch
      sleep(0.05)
    end
  end
  rm(dir; recursive = true, force = true)
  return
end

failures = 0
# 'tol' is 0.0 for everything that is required to be bit-identical, which is
# nearly everything here; a solver with a convergence test in it reduces several
# times per iteration and reproduces the serial answer only to its tolerance.
function report(name, worst, nOwned, nExpected, timeOK; tol = 0.0)
  ok = worst <= tol && nOwned == nExpected && timeOK
  ok || (global failures += 1)
  say("  ", rpad(name, 34), ok ? "PASS" : "FAIL",
      "   worst=", worst, "  owned=", nOwned, "/", nExpected,
      tol == 0.0 ? " (bit-identical required)" : " (tol $tol)",
      timeOK ? "" : "  END TIME DIFFERS")
end

say("=" ^ 72)
say("MPI bit-identity, ", nR, " rank", nR == 1 ? "" : "s",
    "  (", MPI.MPI_LIBRARY, " ", MPI.MPI_LIBRARY_VERSION, ")")
say("=" ^ 72)

# --------------------------------------------------------------------------
# Cartesian
# --------------------------------------------------------------------------

say("Cartesian ", N[1], "x", N[2], ":")

for (name, scheme, reconstruction, gradient, flux, rv) in (
      ("EulerExplicit + Roe",                  Oblique.EulerExplicit(), Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  Oblique.ConservedVars()),
      ("MUSCLHancock + Minmod + Roe",          Oblique.MUSCLHancock(),  Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  Oblique.ConservedVars()),
      ("MUSCLHancock + Venkatakrishnan + Roe", Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(),  Oblique.ConservedVars()),
      ("MUSCLMidpoint + VanAlbada + AUSM",     Oblique.MUSCLMidpoint(), Oblique.VanAlbada(),          Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.AUSMFlux(), Oblique.ConservedVars()),
      ("MUSCLHancock + Minmod, primitive",     Oblique.MUSCLHancock(),  Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  Oblique.PrimitiveVars()))

  problem = eulerProblem(; flux = flux, reconstruction = reconstruction, gradient = gradient,
                         reconstructVars = rv)

  ref, tSerial = serialReference(problem, scheme, () -> Oblique.CartesianGrid(N, x0, x1))

  dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                   haloDepth = Oblique.haloDepth(problem, scheme))
  g = Oblique.partitionedGrid(dec, rank; comm = comm)
  applyWalls!(g)
  integ = newRun(problem, scheme, g)
  initialU!(g, problem.physics, integ.U)

  t = Oblique.solve!(integ, tEnd)

  nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  report(name, compare(g, integ, ref), nOwned, prod(N), t == tSerial)
end

# --------------------------------------------------------------------------
# Periodic: the case a real transport is most likely to break
#
# A periodic direction is a wrapped NEIGHBOUR rather than a boundary condition.
# With one rank in that direction a rank becomes its own neighbour, so
# MPI is asked to send to and receive from itself in the same exchange -- which
# LoopbackComm cannot model, because it never puts anything on a wire.
# --------------------------------------------------------------------------

say("Periodic in x:")

for (name, scheme, reconstruction, gradient) in (
      ("EulerExplicit", Oblique.EulerExplicit(), Oblique.Minmod(), Oblique.LeastSquares(Oblique.FaceNeighbours())),
      ("MUSCLHancock + Minmod", Oblique.MUSCLHancock(), Oblique.Minmod(), Oblique.LeastSquares(Oblique.FaceNeighbours())))

  problem = eulerProblem(; reconstruction = reconstruction, gradient = gradient)

  # serial reference: periodic left/right as a boundary condition
  gs   = Oblique.CartesianGrid(N, x0, x1; periodic = (true, false))
  Oblique.setBC!(gs, :bottom, Oblique.SlipWall()); Oblique.setBC!(gs, :top, Oblique.SlipWall())
  iS = newRun(problem, scheme, gs)
  initialU!(gs, problem.physics, iS.U)
  tSerial = Oblique.solve!(iS, tEnd)
  ref = Dict{Int64,Vector{Float64}}()
  for c = 1:gs.nCells
    Oblique.isOwned(gs, c) && (ref[Oblique.domainCellId(gs, c)] = iS.U[c, :])
  end

  # partitioned: periodic in x as a wrapped neighbour
  dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                   haloDepth = Oblique.haloDepth(problem, scheme),
                                   periodic = (true, false))
  g = Oblique.partitionedGrid(dec, rank; comm = comm)
  applyWalls!(g)
  integ = newRun(problem, scheme, g)
  initialU!(g, problem.physics, integ.U)
  t = Oblique.solve!(integ, tEnd)

  nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  report(name, compare(g, integ, ref), nOwned, prod(N), t == tSerial)
end

# --------------------------------------------------------------------------
# Unstructured
# --------------------------------------------------------------------------

function smallUnstruct(nx, ny)
  vc = zeros(nx+1, ny+1, 2)
  for i in 1:nx+1, j in 1:ny+1
    vc[i,j,1] = (i-1)/nx
    vc[i,j,2] = (j-1)/ny * 0.5
  end
  return Oblique.UnstructGrid(vc)
end

say("Unstructured 8x6:")

for (name, scheme, reconstruction, gradient) in (
      ("EulerExplicit + Venkatakrishnan", Oblique.EulerExplicit(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours())),
      ("MUSCLHancock + Venkatakrishnan",  Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours())),
      ("MUSCLHancock + BarthJespersen",   Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours())),
      ("SSPRK3 + VanLeer upwind gradient", Oblique.SSPRK3(),      Oblique.VanLeer(ratio = Oblique.UpwindGradient()), Oblique.LeastSquares(Oblique.WideNeighbours())),
      ("MUSCLHancock + MD BJ at the faces", Oblique.MUSCLHancock(), Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())),
       Oblique.LeastSquares(Oblique.WideNeighbours())),
      ("SSPRK3 + Venkat at the faces, widened", Oblique.SSPRK3(), Oblique.Venkatakrishnan(0.3; points = Oblique.FaceCentroids(), coefficient = 0.5),
       Oblique.LeastSquares(Oblique.WideNeighbours())))

  problem = eulerProblem(; reconstruction = reconstruction, gradient = gradient)

  ref, tSerial = serialReference(problem, scheme, () -> smallUnstruct(8, 6))

  gg    = smallUnstruct(8, 6)
  owner = Oblique.bisectionPartition(gg, nR)
  g     = Oblique.partitionedUnstructGrid(gg, owner, rank;
                                      haloDepth = Oblique.haloDepth(problem, scheme),
                                      comm = comm, nRanks = nR)
  applyWalls!(g)
  integ = newRun(problem, scheme, g)
  initialU!(g, problem.physics, integ.U)

  t = Oblique.solve!(integ, tEnd)

  nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  report(name, compare(g, integ, ref), nOwned, gg.nInteriorCells, t == tSerial)
end

# --------------------------------------------------------------------------
# Meshes OpenFOAM made: polyhedra, and polyhedra cyclic on every side, whose
# one rank exchanges with itself over the wire. Cut by bisection, and at the
# rank counts its decomposePar chose for them by OpenFOAM's owner of each cell.
# --------------------------------------------------------------------------

say("Meshes OpenFOAM made:")

foamDir(name) = joinpath(@__DIR__, "data", "openfoam", name)
const FOAM_PROBLEM = Oblique.Problem(Oblique.Euler(dim = 3, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
                                 Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
const FOAM_TEND = 2.0e-4

function foamRun(g; callbacks = ())
  applyWalls!(g)
  integ   = newRun(FOAM_PROBLEM, Oblique.MUSCLHancock(), g; callbacks = callbacks)
  physics = FOAM_PROBLEM.physics
  for c = 1:g.nCells
    x   = Oblique.cellCentroid(g, c)
    b   = exp(-sum((x[d] - 0.5)^2 for d = 1:3) / 0.05)
    rho = 1.2 * (1 + 0.5b)
    Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [40.0, -25.0, 15.0],
                                   1.0e5 * (1 + b) / (rho * physics.thermo.R), Float64[])
  end
  return integ
end

# The serial run on the whole mesh, every rank computing it.
function foamReference(name)
  gs = Oblique.readPolyMesh(foamDir(name))
  iS = foamRun(gs)
  t  = Oblique.solve!(iS, FOAM_TEND)
  return Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c in Oblique.ownedCells(gs)), t, gs
end

# This rank's piece: OpenFOAM's owner at the rank count it chose, bisection otherwise.
function foamPiece(gs, name, foamRanks)
  owner = nR == foamRanks ? Oblique.readCellDecomposition(foamDir(name)) : Oblique.bisectionPartition(gs, nR)
  return Oblique.partitionedUnstructGrid(gs, owner, rank; comm = comm, nRanks = nR,
                                     haloDepth = Oblique.haloDepth(FOAM_PROBLEM, Oblique.MUSCLHancock()))
end

for (name, foamRanks) in (("dualCube8", 3), ("cyclicCube8", 4))
  ref, tSerial, gs = foamReference(name)
  g     = foamPiece(gs, name, foamRanks)
  integ = foamRun(g)
  t     = Oblique.solve!(integ, FOAM_TEND)
  nOwned = round(Int, Oblique.globalSum(g, Float64(length(Oblique.ownedCells(g)))))
  report(string(name, nR == foamRanks ? ", OpenFOAM's owner" : ", bisection"),
         compare(g, integ, ref), nOwned, length(ref), t == tSerial)
end

# A decomposed case read rank by rank, at the rank count it was cut for: each
# rank reads its own piece, and the ranks send one another their halos' cells.
if nR == 4
  ref, tSerial, gs = foamReference("decomposed3D")
  g     = Oblique.readDecomposedPolyMesh(foamDir("decomposed3D"); comm = comm,
                                     haloDepth = Oblique.haloDepth(FOAM_PROBLEM, Oblique.MUSCLHancock()))
  integ = foamRun(g)
  t     = Oblique.solve!(integ, FOAM_TEND)
  nOwned = round(Int, Oblique.globalSum(g, Float64(length(Oblique.ownedCells(g)))))
  report("decomposed3D, read rank by rank", compare(g, integ, ref), nOwned, length(ref),
         t == tSerial)
end

# --------------------------------------------------------------------------
# Octree
#
# The static tree on N ranks. A refined mesh, so every rank count
# puts at least one seam somewhere near a coarse-fine interface -- which is the
# case that has no counterpart on either static grid, a cell there having more
# than 2*D faces and its neighbours being at two levels.
#
# The reference is the same tree built whole, which is why this comparison is
# bit-exact where one against the box could only be to round-off: there is no second mesh
# and no second builder to differ from.
# --------------------------------------------------------------------------

buildTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 3, maxLevel = 4,
                             refine = (x, l) -> (x[1]-0.45)^2 + (x[2]-0.28)^2 < 0.05)

say("Octree (refined, level 3:4):")

for (name, scheme, reconstruction, gradient, flux) in (
      ("EulerExplicit + BarthJespersen",       Oblique.EulerExplicit(), Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux()),
      ("MUSCLHancock + Venkatakrishnan",       Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux()),
      ("MUSCLHancock + BarthJespersen + AUSM", Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.AUSMFlux()),
      ("SSPRK3 + Minmod upwind gradient",      Oblique.SSPRK3(),        Oblique.Minmod(ratio = Oblique.UpwindGradient()), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux()),
      ("MUSCLHancock + MD BJ at the faces",    Oblique.MUSCLHancock(),  Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())),
       Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux()))

  problem = eulerProblem(; flux = flux, reconstruction = reconstruction, gradient = gradient)

  ref, tSerial = serialReference(problem, scheme, buildTree)

  gg = buildTree()
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.haloDepth(problem, scheme), comm = comm,
                                 nRanks = nR)
  applyWalls!(g)
  integ = newRun(problem, scheme, g)
  initialU!(g, problem.physics, integ.U)

  # collective, and it reduces before it decides -- so a violation on one rank
  # stops all of them instead of hanging them
  Oblique.checkOctreeInvariants(g)

  t = Oblique.solve!(integ, tEnd)

  nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  report(name, compare(g, integ, ref), nOwned, gg.nInteriorCells, t == tSerial)
end

# --------------------------------------------------------------------------
# The mesh DECISION on N ranks
#
# A different gate from everything above it: not a solution to a tolerance or
# even to the last bit, but the LEAF SET itself. Every rank decides for the
# cells it owns; gathered, that has to be exactly the list a serial decision
# produces, and in the same order, the Morton split being an interval of the
# curve so that rank order IS leaf order.
#
# Compared here through a checksum rather than by moving the lists, because a
# leaf is a (level, ijk) tuple and the point of the exercise is the decision and
# not the marshalling. A leaf's identity is an Int64 and a sum of Int64s reduces
# exactly, so "the sums agree" is as sharp as "the lists agree" up to a
# collision -- and the leaf count and the four reported statistics are compared
# beside it, the statistics being reduced inside the decision itself.
# --------------------------------------------------------------------------

say("Octree mesh decision:")

let
  problem = eulerProblem(; reconstruction = Oblique.Venkatakrishnan(0.3),
                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  scheme  = Oblique.MUSCLHancock()
  L       = Oblique.layout(problem.physics)

  leafSum(leaves) =
    sum(Oblique.octreeKey(ijk, Int(l), Val(2)) for (l, ijk) in leaves; init = Int64(0))

  function decideOnce(g, ad)
    applyWalls!(g)
    integ = newRun(problem, scheme, g)
    initialU!(g, problem.physics, integ.U)
    Oblique.sync!(integ)
    return Oblique._regridLeaves(integ.data, g, integ, ad)
  end

  for (name, ad) in (
        ("Lohner P, buffer 2",
         Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
                        maxLevel = 4, minLevel = 1, refineAbove = 0.35,
                        coarsenBelow = 0.15, bufferLayers = 2)),
        ("Jump rho, buffer 1",
         Oblique.Adaptation(criterion = Oblique.JumpCriterion(s -> view(s.U, :, L.irho)),
                        maxLevel = 4, minLevel = 1, refineAbove = 0.35,
                        coarsenBelow = 0.15, bufferLayers = 1)),
        ("Function, coarsening",
         Oblique.Adaptation(criterion = Oblique.FunctionCriterion((x,l) -> x[1] < 0.5 ? 1.0 : 0.0),
                        maxLevel = 4, minLevel = 0, refineAbove = 0.5,
                        coarsenBelow = 0.5, bufferLayers = 0)))

    # The reference, computed whole on every rank as everything else here is.
    want, _, stS = decideOnce(buildTree(), ad)

    gg = buildTree()
    g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                   haloDepth = Oblique.haloDepth(problem, scheme), comm = comm,
                                   nRanks = nR)
    leaves, owned, st = decideOnce(g, ad)
    mine = leaves[owned]

    nGot   = round(Int, Oblique.globalSum(g, Float64(length(mine))))
    sumGot = Oblique.globalSum(g, leafSum(mine))

    ok = nGot == length(want) && sumGot == leafSum(want) && st == stS
    ok || (global failures += 1)
    say("  ", rpad(name, 34), ok ? "PASS" : "FAIL",
        "   leaves=", nGot, "/", length(want),
        "  refined=", st.nRefined, " coarsened=", st.nCoarsened,
        " balance=", st.nBalance, " sweeps=", st.nSweeps,
        st == stS ? "" : "  STATS DIFFER")
  end
end



# --------------------------------------------------------------------------
# The adaptive run on N ranks
#
# The decision above, carried through: the mesh is rebuilt, the solution
# remapped onto it and the cells handed to their new owners, several times
# during one run. Over the wire that is one thing the loopback suite cannot
# check -- the migration uses the same pack and unpack the halo does, but over
# lists that are not the partition's and between two different arrays, so it is
# the first traffic here that is not a halo exchange.
#
# The gate is unchanged and is the sharp one: bit for bit against the serial
# adaptive run, on every owned cell, with the owned sets still tiling the mesh
# the serial run ended on -- which after a repartition is a different set of
# cells on every rank.
# --------------------------------------------------------------------------

say("Octree adaptive run:")

let
  # The same tree with one more level to grow into: the adaptation may not ask
  # for a level the grid was not built to hold, 'maxLevel' being fixed at
  # construction.
  buildAMR() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 3, maxLevel = 5,
                              refine = (x, l) -> (x[1]-0.45)^2 + (x[2]-0.28)^2 < 0.05)

  for (name, scheme, reconstruction, gradient, pro) in (
        ("MUSCLHancock + Venkatakrishnan, linear", Oblique.MUSCLHancock(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()),
         Oblique.LimitedLinear()),
        ("EulerExplicit + BJ, constant",    Oblique.EulerExplicit(), Oblique.BarthJespersen(), Oblique.LeastSquares(Oblique.FaceNeighbours()),
         Oblique.PiecewiseConstant()))

    problem = eulerProblem(; reconstruction = reconstruction, gradient = gradient)
    L  = Oblique.layout(problem.physics)
    ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, L.iP)),
                        maxLevel = 5, minLevel = 2, refineAbove = 0.25,
                        coarsenBelow = 0.10, bufferLayers = 1, interval = 2,
                        prolongation = pro)

    ref, tSerial = serialReference(problem, scheme, buildAMR; adapt = ad)

    gg = buildAMR()
    g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                   haloDepth = Oblique.haloDepth(problem, scheme), comm = comm,
                                   nRanks = nR)
    applyWalls!(g)
    integ = newRun(problem, scheme, g; callbacks = regridding(ad))
    initialU!(g, problem.physics, integ.U)

    t = Oblique.solve!(integ, tEnd)

    # The mesh this rank now holds is one a regrid built, not one the setup path
    # did -- so the invariants are worth asking again, and they are a collective.
    Oblique.checkOctreeInvariants(g)

    nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
    # length(ref) is the serial run's final cell count: the mesh both runs must
    # have ended on, which the static sections can read off the tree instead.
    report(name, compare(g, integ, ref), nOwned, length(ref), t == tSerial)
  end
end

# --------------------------------------------------------------------------
# Cut cells on N ranks
#
# Three kinds of traffic here are new and exist nowhere else in this file. The
# cut geometry's fix-up exchanges a 2D+2 column block once at setup, because a
# halo cell's face list stops at the seam and the volume and wall vector derived
# from it are therefore not the owner's. 'kappa' goes over as a per-cell INTEGER
# field, the one message state redistribution sends. And the operator itself
# exchanges 'U' once per STAGE rather than once per step, since 'advance!'
# updates owned cells and leaves a neighbourhood that crosses a seam averaging
# over stale values.
#
# The gate is the one everything else here is held to, and on a cut mesh it is
# worth more: the answer depends on volume fractions of 1e-5 and on merging
# neighbourhoods that straddle seams, so "bit for bit" is a strong statement
# about all of it at once.
# --------------------------------------------------------------------------

say("Cut cells:")

let
  # A body that lands a cut cell on the degenerate-volume floor at this
  # resolution, deliberately: the floor and the redistribution that rescues it
  # are then part of what the bit-identity gate is asserting.
  body   = Oblique.Sphere([0.45, 0.28], 0.15)
  embed!(g) = (Oblique.embedBoundary!(g, body; names = :body); g)

  buildCut() = embed!(Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4))

  for (name, scheme, reconstruction, gradient) in (
        ("static, MUSCLHancock + BJ",  Oblique.MUSCLHancock(),  Oblique.BarthJespersen(), Oblique.LeastSquares(Oblique.WideNeighbours())),
        ("static, EulerExplicit + BJ", Oblique.EulerExplicit(), Oblique.BarthJespersen(), Oblique.LeastSquares(Oblique.FaceNeighbours())))

    problem = eulerProblem(; reconstruction = reconstruction, gradient = gradient)

    ref, tSerial = serialReference(problem, scheme, buildCut)

    gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4)
    g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                   haloDepth = Oblique.embeddedHaloDepth(problem, scheme),
                                   comm = comm, nRanks = nR)
    # A COLLECTIVE on a decomposed grid: it reduces the growth depth and
    # exchanges kappa, so every rank has to reach it.
    embed!(g)
    applyWalls!(g)
    integ = newRun(problem, scheme, g)
    initialU!(g, problem.physics, integ.U)

    # Both are collectives, and the leaf-volume sum in the first is what says a
    # covered leaf is counted by exactly one rank.
    Oblique.checkOctreeInvariants(g)
    Oblique.checkCutInvariants(g.cut, g)

    t = Oblique.solve!(integ, tEnd)

    nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
    report(name, compare(g, integ, ref), nOwned, length(ref), t == tSerial)
  end

  # ... and the whole stage at once: a cut mesh that rebuilds itself around both
  # the body and the flow, and repartitions while it does.
  let
    problem = eulerProblem(; reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
    scheme  = Oblique.MUSCLHancock()
    L  = Oblique.layout(problem.physics)
    ad = Oblique.Adaptation(criterion = Oblique.MaxCriterion(
                          Oblique.GeometryCriterion(body; layers = 1.0),
                          Oblique.LohnerCriterion(s -> view(s.V, :, L.iP))),
                        maxLevel = 5, minLevel = 3, refineAbove = 0.6,
                        coarsenBelow = 0.25, bufferLayers = 1, interval = 2)

    buildAdapt() = embed!(Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6];
                                         level = 4, maxLevel = 5))
    ref, tSerial = serialReference(problem, scheme, buildAdapt; adapt = ad)

    gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4, maxLevel = 5)
    g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                   haloDepth = Oblique.embeddedHaloDepth(problem, scheme),
                                   comm = comm, nRanks = nR)
    embed!(g)
    applyWalls!(g)
    integ = newRun(problem, scheme, g; callbacks = regridding(ad))
    initialU!(g, problem.physics, integ.U)

    t = Oblique.solve!(integ, tEnd)

    # The mesh is one a regrid built and the body one a regrid re-embedded.
    Oblique.checkOctreeInvariants(g)
    Oblique.checkCutInvariants(g.cut, g)

    nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
    report("adaptive, MUSCLHancock + BJ", compare(g, integ, ref), nOwned, length(ref),
           t == tSerial)
  end
end

# --------------------------------------------------------------------------
# Burgers: a physics that wrote none of the decomposition, on a cut tree that
# regrids and repartitions.
# --------------------------------------------------------------------------

say("Burgers:")

let
  problem = Oblique.Problem(Oblique.Burgers(direction = [1.0, 0.5]),
                        Oblique.FiniteVolume(flux = Oblique.GodunovFlux(),
                                         reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  scheme = Oblique.MUSCLHancock()
  body   = Oblique.Sphere([0.55, 0.35], 0.1)
  ad     = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, 1); epsilon = 0.02),
                          minLevel = 3, maxLevel = 5, refineAbove = 0.1, coarsenBelow = 0.03,
                          bufferLayers = 1, interval = 2)
  tBurgers = 0.15

  # 'embedBoundary!' is a collective on a decomposed grid.
  function burgersRun(g)
    Oblique.embedBoundary!(g, body; names = :body)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
    integ = newRun(problem, scheme, g; callbacks = regridding(ad))
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = exp(-30.0 * ((x[1] - 0.3)^2 + (x[2] - 0.3)^2))
    end
    return integ
  end

  gs = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4, maxLevel = 5)
  iS = burgersRun(gs)
  tSerial = Oblique.solve!(iS, tBurgers)
  ref = Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c = 1:gs.nCells if Oblique.isOwned(gs, c))

  gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4, maxLevel = 5)
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.embeddedHaloDepth(problem, scheme),
                                 comm = comm, nRanks = nR)
  integ = burgersRun(g)
  t = Oblique.solve!(integ, tBurgers)

  nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  report("cut, adaptive, MUSCLHancock + BJ", compare(g, integ, ref), nOwned, length(ref),
         t == tSerial)
end

# --------------------------------------------------------------------------
# Navier-Stokes: the transport term's cell gradient reads two layers of halo,
# one more than an inviscid scheme of the same order, and its no-slip walls are
# ghost states on the box and on a cut body.
# --------------------------------------------------------------------------

say("Navier-Stokes:")

let
  fluid   = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(2.0e-2), Pr = 0.7)
  problem = Oblique.Problem(Oblique.NavierStokes(dim = 2, transport = fluid,
                                         thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
                        Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                         faceGradient = Oblique.Corrected()))
  noSlip!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Oblique.Zerograd ||
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0, 0.0]) : Oblique.NoSlipWall())
  end
  for scheme in (Oblique.MUSCLHancock(), Oblique.EulerExplicit())
    gs = Oblique.CartesianGrid(N, x0, x1)
    noSlip!(gs)
    iS = newRun(problem, scheme, gs)
    initialU!(gs, problem.physics, iS.U)
    tSerial = Oblique.solve!(iS, tEnd)
    ref = Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c = 1:gs.nCells if Oblique.isOwned(gs, c))

    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                     haloDepth = Oblique.haloDepth(problem, scheme))
    g = Oblique.partitionedGrid(dec, rank; comm = comm)
    noSlip!(g)
    integ = newRun(problem, scheme, g)
    initialU!(g, problem.physics, integ.U)
    t = Oblique.solve!(integ, tEnd)
    nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
    report(string("Cartesian, ", nameof(typeof(scheme))), compare(g, integ, ref), nOwned,
           prod(N), t == tSerial)
  end

  # A cut body: 'embedBoundary!' is a collective on a decomposed grid.
  body = Oblique.Sphere([0.55, 0.3], 0.12)
  function cutRun(g)
    Oblique.embedBoundary!(g, body; names = :body)
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k == :body ? Oblique.NoSlipWall() : Oblique.SlipWall())
    end
    integ = newRun(problem, Oblique.MUSCLHancock(), g)
    initialU!(g, problem.physics, integ.U)
    return integ
  end
  gs = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4)
  iS = cutRun(gs)
  tSerial = Oblique.solve!(iS, tEnd)
  ref = Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c = 1:gs.nCells if Oblique.isOwned(gs, c))
  gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4)
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.embeddedHaloDepth(problem, Oblique.MUSCLHancock()),
                                 comm = comm, nRanks = nR)
  integ = cutRun(g)
  t = Oblique.solve!(integ, tEnd)
  nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  report("cut body, no-slip, MUSCLHancock", compare(g, integ, ref), nOwned, length(ref),
         t == tSerial)
end

# --------------------------------------------------------------------------
# Incompressible flow: PISO exchanges HbyA and rAU once a correction and the
# pressure once a solve, and each linear solve applies its operator with an
# exchange. With Jacobi at a fixed sweep count for both solves it reduces
# nothing and must be bit-identical, and so must Chebyshev iteration at a
# fixed degree, whose one reduction is a maximum; BiCGStab agrees to its
# tolerance, and so does the multigrid, with either smoother, whose aggregates
# are each rank's and whose levels have halos of their own, and so do
# conjugate gradients on its first level, flexible CG and flexible GMRES
# around its K-cycle, GCR and GMRES, and the multigrid for the momentum. The
# cavity from rest with linear upwind and the corrected face gradient, whose
# face reads the cell gradients on both sides: a halo of two layers.
# --------------------------------------------------------------------------

say("Incompressible flow, PISO:")

let
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               faceGradient = Oblique.Corrected(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  lid!(g) = for (k, gr) in g.boundaryGroup
    gr.boundaryCondition isa Oblique.Zerograd ||
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [1.0, 0.0]) : Oblique.NoSlipWall())
  end
  function cavityRun(g, scheme; callbacks = ())
    lid!(g)
    integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(200 * g.nCells),
                     control = Oblique.StepControl(cfl = 1.0), callbacks = callbacks)
    fill!(integ.U, 0.0)
    return integ
  end
  function march!(integ, n)
    Oblique.sync!(integ)
    for _ = 1:n
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
    return integ
  end
  cavity(g, scheme; callbacks = ()) = march!(cavityRun(g, scheme; callbacks = callbacks), 8)
  serialOf(g, scheme; callbacks = ()) = (iS = cavity(g, scheme; callbacks = callbacks);
                         (Dict(Oblique.domainCellId(g, c) => iS.U[c, :] for c = 1:g.nCells
                               if Oblique.isOwned(g, c)), iS.t))
  ownedCount(g) = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))

  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  bicg   = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-12),
                    pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(), tol = 1e-12,
                                                  maxIter = 2000))
  bdf2   = Oblique.PISO(timeDerivative = Oblique.BDF2(), momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  amg    = Oblique.PISO(pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                  tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
  chebAMG = Oblique.PISO(pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(smoother = Oblique.Chebyshev()),
                                                   tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
  cheb   = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Chebyshev(degree = 40, ratio = 400))
  cg     = Oblique.PISO(pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                           tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
  flex   = Oblique.PISO(momentumSolver = Oblique.GCR(preconditioner = Oblique.Jacobi(), tol = 1e-12,
                                             norm = Oblique.ScaledMaxNorm()),
                    pressureSolver = Oblique.FlexibleCG(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                    tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
  gmres  = Oblique.PISO(momentumSolver = Oblique.GMRES(preconditioner = Oblique.Jacobi(), tol = 1e-12,
                                               norm = Oblique.ScaledMaxNorm(),
                                               orthogonalisation = Oblique.ClassicalGramSchmidt2()),
                    pressureSolver = Oblique.FlexibleGMRES(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                       tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
  amgMom = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1e-12,
                                                   norm = Oblique.ScaledMaxNorm()),
                    pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                           tol = 1e-12, norm = Oblique.ScaledMaxNorm()))
  Nc = [12, 12]
  for (name, scheme, tol) in (("cavity, box, Jacobi", jacobi, 0.0),
                              ("cavity, box, BDF2, Jacobi", bdf2, 0.0),
                              ("cavity, box, BiCGStab", bicg, 1.0e-10),
                              ("cavity, box, multigrid", amg, 1.0e-9),
                              ("cavity, box, multigrid, Chebyshev", chebAMG, 1.0e-9),
                              ("cavity, box, Chebyshev", cheb, 0.0),
                              ("cavity, box, conjugate gradients", cg, 1.0e-9),
                              ("cavity, box, GCR, K-cycle", flex, 1.0e-9),
                              ("cavity, box, GMRES both ways", gmres, 1.0e-9),
                              ("cavity, box, multigrid momentum", amgMom, 1.0e-9))
    ref, tSerial = serialOf(Oblique.CartesianGrid(Nc, [0.0, 0.0], [1.0, 1.0]), scheme)
    dec = Oblique.CartesianDecomposition(Nc, [0.0, 0.0], [1.0, 1.0]; nRanks = nR,
                                     haloDepth = Oblique.haloDepth(problem, scheme))
    g = Oblique.partitionedGrid(dec, rank; comm = comm)
    integ = cavity(g, scheme)
    # A converged solve's end time is a sum of steps taken from a state equal
    # only to the tolerance.
    report(name, compare(g, integ, ref), ownedCount(g), prod(Nc),
           tol > 0.0 || integ.t == tSerial; tol = tol)
  end

  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                          refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
  ref, tSerial = serialOf(tree(), jacobi)
  gg = tree()
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.haloDepth(problem, jacobi), comm = comm,
                                 nRanks = nR)
  integ = cavity(g, jacobi)
  report("cavity, refined tree, Jacobi", compare(g, integ, ref), ownedCount(g), length(ref),
         integ.t == tSerial)

  ref, _ = serialOf(tree(), amg)
  gg = tree()
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.haloDepth(problem, amg), comm = comm,
                                 nRanks = nR)
  integ = cavity(g, amg)
  report("cavity, refined tree, multigrid", compare(g, integ, ref), ownedCount(g), length(ref),
         true; tol = 1.0e-9)

  ref, tSerial = serialOf(tree(), cheb)
  gg = tree()
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.haloDepth(problem, cheb), comm = comm,
                                 nRanks = nR)
  integ = cavity(g, cheb)
  report("cavity, refined tree, Chebyshev", compare(g, integ, ref), ownedCount(g), length(ref),
         integ.t == tSerial)

  ref, _ = serialOf(tree(), cg)
  gg = tree()
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.haloDepth(problem, cg), comm = comm,
                                 nRanks = nR)
  integ = cavity(g, cg)
  report("cavity, refined tree, conjugate gradients", compare(g, integ, ref), ownedCount(g),
         length(ref), true; tol = 1.0e-9)

  # A tree that regrids on the flow every second step and repartitions, the
  # flux rebuilt on each new mesh by a projection, a collective.
  regrid() = (Oblique.Regrid(Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, 1);
                                                                         epsilon = 0.01),
                                        minLevel = 3, maxLevel = 5, refineAbove = 0.2,
                                        coarsenBelow = 0.05, interval = 2)),)
  flat() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
  ref, tSerial = serialOf(flat(), bdf2; callbacks = regrid())
  gg = flat()
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.haloDepth(problem, bdf2), comm = comm,
                                 nRanks = nR)
  integ = cavity(g, bdf2; callbacks = regrid())
  report("cavity, regridding tree, BDF2", compare(g, integ, ref), ownedCount(g), length(ref),
         integ.t == tSerial)

  # A dye under BDF2: the scalars' solve after the corrections, their deferred
  # correction read on both sides of a face, and their previous level.
  dyeProblem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0,
                                                          viscosity = 0.01, passiveScalars = 1,
                                                          diffusivity = 0.01), problem.space)
  function dyeRun(g)
    lid!(g)
    integ = Oblique.init(dyeProblem, bdf2, g; ws = Oblique.Workspace(200 * g.nCells),
                     control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
    end
    return march!(integ, 8)
  end
  gs = Oblique.CartesianGrid(Nc, [0.0, 0.0], [1.0, 1.0])
  iS = dyeRun(gs)
  ref = Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c in Oblique.ownedCells(gs))
  dec = Oblique.CartesianDecomposition(Nc, [0.0, 0.0], [1.0, 1.0]; nRanks = nR,
                                   haloDepth = Oblique.haloDepth(dyeProblem, bdf2))
  g = Oblique.partitionedGrid(dec, rank; comm = comm)
  integ = dyeRun(g)
  report("cavity with a dye, BDF2", compare(g, integ, ref), ownedCount(g), prod(Nc),
         integ.t == iS.t)

  # The momentum and a dye under linear upwind's other limiters: a 1D
  # limiter's face values from the upwind cell's gradient, the cells beside
  # the walls fitted again with their ghosts, and a gradient bounded direction
  # by direction at the faces' centroids, on the box and a refined tree.
  for (lname, convection) in (("VanLeer upwind gradient", Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient()))),
                              ("MD BJ at the faces",
                               Oblique.LinearUpwind(Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())))))
    limited = Oblique.Problem(dyeProblem.physics,
                          Oblique.PressureVelocityFV(convection = convection, scalarConvection = convection,
                                                 faceGradient = Oblique.Corrected(),
                                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function limitedRun(g)
      lid!(g)
      integ = Oblique.init(limited, bdf2, g; ws = Oblique.Workspace(200 * g.nCells),
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
      end
      return march!(integ, 8)
    end
    gs = Oblique.CartesianGrid(Nc, [0.0, 0.0], [1.0, 1.0])
    iS = limitedRun(gs)
    ref = Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c in Oblique.ownedCells(gs))
    dec = Oblique.CartesianDecomposition(Nc, [0.0, 0.0], [1.0, 1.0]; nRanks = nR,
                                     haloDepth = Oblique.haloDepth(limited, bdf2))
    g = Oblique.partitionedGrid(dec, rank; comm = comm)
    integ = limitedRun(g)
    report("dye, box, " * lname, compare(g, integ, ref), ownedCount(g), prod(Nc), integ.t == iS.t)
    gs = tree()
    iS = limitedRun(gs)
    ref = Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c in Oblique.ownedCells(gs))
    gg = tree()
    g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                   haloDepth = Oblique.haloDepth(limited, bdf2), comm = comm,
                                   nRanks = nR)
    integ = limitedRun(g)
    report("dye, refined tree, " * lname, compare(g, integ, ref), ownedCount(g), length(ref),
           integ.t == iS.t)
  end

  # A heated cavity under BDF2: the body force's face flux, read on both sides of
  # each face, and the velocity reconstructed from the faces.
  heated = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.71,
                                                       passiveScalars = 1, diffusivity = 1.0,
                                                       buoyancy = Oblique.Boussinesq(beta = 1.0, Tref = 0.5,
                                                                                 gravity = [0.0, -7100.0])),
                        Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                               faceGradient = Oblique.Corrected(),
                                               velocityCorrection = Oblique.FaceReconstruction(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  function heatedRun(g)
    for (name, bc) in (:left => Oblique.NoSlipWall(temperature = 1.0),
                       :right => Oblique.NoSlipWall(temperature = 0.0),
                       :top => Oblique.NoSlipWall(), :bottom => Oblique.NoSlipWall())
      haskey(g.boundaryGroup, name) && Oblique.setBC!(g, name, bc)
    end
    integ = Oblique.init(heated, bdf2, g; ws = Oblique.Workspace(300 * g.nCells),
                     control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-3))
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      integ.U[c, 4] = 1.0 - Oblique.cellCentroid(g, c)[1]
    end
    return march!(integ, 8)
  end
  gs = Oblique.CartesianGrid(Nc, [0.0, 0.0], [1.0, 1.0])
  iS = heatedRun(gs)
  ref = Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c in Oblique.ownedCells(gs))
  dec = Oblique.CartesianDecomposition(Nc, [0.0, 0.0], [1.0, 1.0]; nRanks = nR,
                                   haloDepth = Oblique.haloDepth(heated, bdf2))
  g = Oblique.partitionedGrid(dec, rank; comm = comm)
  integ = heatedRun(g)
  report("heated cavity, BDF2", compare(g, integ, ref), ownedCount(g), prod(Nc),
         integ.t == iS.t)

  # A cut cylinder in a channel with a slip body: 'embedBoundary!' is a
  # collective, and the slip wall's coupling is a ghost row's constant on the
  # rank owning its cell.
  body = Oblique.Sphere([0.7, 1.0], 0.2)
  cylTree() = Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = 4, maxLevel = 5,
                             refine = (x, l) -> abs(Oblique.signedDistance(body, x, 0.0)) < 0.25)
  function cylinder(g)
    Oblique.embedBoundary!(g, body; names = :body, redistribute = false)
    conditions = Dict(:left => Oblique.VelocityInlet(velocity = [1.0, 0.0]),
                      :right => Oblique.PressureOutlet(pressure = 0.0), :top => Oblique.SlipWall(),
                      :bottom => Oblique.SlipWall(), :body => Oblique.SlipWall())
    for (name, bc) in conditions
      haskey(g.boundaryGroup, name) && Oblique.setBC!(g, name, bc)
    end
    integ = Oblique.init(problem, jacobi, g; ws = Oblique.Workspace(200 * g.nCells),
                     control = Oblique.StepControl(cfl = 1.0))
    for c = 1:g.nCells
      integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.0, 0.0, 0.0
    end
    return march!(integ, 8)
  end
  gs = cylTree()
  iS = cylinder(gs)
  ref = Dict(Oblique.domainCellId(gs, c) => iS.U[c, :] for c in Oblique.ownedCells(gs))
  gg = cylTree()
  g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                 haloDepth = Oblique.haloDepth(problem, jacobi), comm = comm,
                                 nRanks = nR)
  integ = cylinder(g)
  report("cut cylinder, slip body, Jacobi", compare(g, integ, ref), ownedCount(g), length(ref),
         integ.t == iS.t)

  # The face flux and BDF2's previous level through the filesystem: N processes
  # write their pieces at step 4, the same N read them back and continue, and at
  # step 8 they write one shared file, which must be the serial run's file byte
  # for byte.
  dir = joinpath(@__DIR__, "mpirestartpiso")
  rank == 0 && rmTree(dir)
  Oblique.barrier(comm)
  ref, tSerial = serialOf(Oblique.CartesianGrid(Nc, [0.0, 0.0], [1.0, 1.0]), bdf2)
  rank == 0 && Oblique.writeRestart(cavity(Oblique.CartesianGrid(Nc, [0.0, 0.0], [1.0, 1.0]), bdf2),
                                joinpath(dir, "serial"))
  dec = Oblique.CartesianDecomposition(Nc, [0.0, 0.0], [1.0, 1.0]; nRanks = nR,
                                   haloDepth = Oblique.haloDepth(problem, bdf2))
  g = Oblique.partitionedGrid(dec, rank; comm = comm)
  Oblique.writeRestart(march!(cavityRun(g, bdf2), 4), joinpath(dir, "pieces"))
  Oblique.barrier(comm)                      # every piece on disk before any is read

  g = Oblique.partitionedGrid(dec, rank; comm = comm)
  integ = cavityRun(g, bdf2)
  Oblique.readRestart!(integ, joinpath(dir, "pieces"), 4)
  march!(integ, 4)
  report("cavity, BDF2, read and continue", compare(g, integ, ref), ownedCount(g), prod(Nc),
         integ.t == tSerial)
  Oblique.writeRestart(integ, joinpath(dir, "shared"); shared = true)
  Oblique.barrier(comm)
  if rank == 0
    ok = read(joinpath(dir, "shared", "restart8.obq")) ==
         read(joinpath(dir, "serial", "restart8.obq"))
    ok || (global failures += 1)
    println("  ", rpad("cavity, shared == serial file", 34), ok ? "PASS" : "FAIL",
            "   ", filesize(joinpath(dir, "shared", "restart8.obq")), " bytes written by ",
            nR, " rank", nR == 1 ? "" : "s")
  end
  Oblique.barrier(comm)
  rank == 0 && rmTree(dir)
end

# --------------------------------------------------------------------------
# Implicit diffusion: the matrix-free operator over the real transport
#
# The implicit path exchanges once per operator APPLY rather than once per
# stage, so it puts far more traffic on the wire than anything above -- a
# hundred-odd exchanges per time step against one. Jacobi with a fixed sweep
# count has no convergence test, hence no reduction, hence nothing that can
# depend on the decomposition: it must reproduce serial bit for bit. BiCGStab
# reduces several times per iteration and reproduces it to the tolerance, with
# a block or a multigrid preconditioner alike.
# --------------------------------------------------------------------------

say("Diffusion (implicit) ", N[1], "x", N[2], ":")

let
  model = Oblique.ConstantDiffusion(lambda = 50.0, rhoCapacity = 4.0e6)
  tEndD = 500.0

  function applyDiffusionBCs!(g)
    haskey(g.boundaryGroup, :left)   && Oblique.setBC!(g, :left, Oblique.FixedValue(100.0))
    haskey(g.boundaryGroup, :right)  && Oblique.setBC!(g, :right, Oblique.FixedFlux(qdot = 500.0))
    haskey(g.boundaryGroup, :top)    && Oblique.setBC!(g, :top, Oblique.HeatTranCoef(h = 25.0, T_ambient = 5.0))
    haskey(g.boundaryGroup, :bottom) && Oblique.setBC!(g, :bottom, Oblique.Zerograd())
  end
  problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV())

  function initT!(g, U)
    for c = 1:g.nCells
      p = Oblique.cellCentroid(g, c)
      U[c,1] = 20.0 + 60.0*exp(-((p[1]-0.3)^2 + (p[2]-0.25)^2)/0.01)
    end
  end

  for (name, solver, tol) in (
        ("Jacobi, 120 sweeps",  Oblique.Jacobi(nSweeps = 120),                                   0.0),
        ("BiCGStab + BlockLU",  Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-12), 1.0e-7),
        ("BiCGStab + multigrid", Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(), tol = 1.0e-12), 1.0e-7))

    scheme = Oblique.ImplicitEuler(solver)
    fo8    = Oblique.StepControl(fo = 8.0)

    gs = Oblique.CartesianGrid(N, x0, x1)
    applyDiffusionBCs!(gs)
    iS = newRun(problem, scheme, gs; control = fo8)
    initT!(gs, iS.U)
    Oblique.sync!(iS)
    tSerial = Oblique.solve!(iS, tEndD)
    ref = Dict{Int64,Vector{Float64}}()
    for c = 1:gs.nCells
      Oblique.isOwned(gs, c) && (ref[Oblique.domainCellId(gs, c)] = iS.U[c, :])
    end

    dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                     haloDepth = Oblique.haloDepth(problem, scheme))
    g   = Oblique.partitionedGrid(dec, rank; comm = comm)
    applyDiffusionBCs!(g)
    integ = newRun(problem, scheme, g; control = fo8)
    initT!(g, integ.U)
    Oblique.sync!(integ)
    t = Oblique.solve!(integ, tEndD)

    worst  = compare(g, integ, ref)
    nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
    iters  = round(Int, Oblique.globalMax(g, Float64(Oblique.solverIterations(integ.data.cache.operator))))

    ok = worst <= tol && nOwned == prod(N) && t == tSerial
    ok || (global failures += 1)
    say("  ", rpad(name, 34), ok ? "PASS" : "FAIL",
        "   worst=", worst, "  owned=", nOwned, "/", prod(N),
        "  iters=", iters, tol == 0.0 ? " (bit-identical required)" : " (tol $tol)")
  end
end

# --------------------------------------------------------------------------
# Diffusion on cut cells
#
# The one combination not otherwise on this wire, and it stacks the two heaviest
# users of it: the implicit operator exchanges once per APPLY, and the mesh it
# exchanges over is one an embedded body has had ghosts and wall faces appended
# to after the halo index lists were built. It is also the case with the most
# ways to be quietly wrong -- a halo cut cell whose volume or wall distance is
# this rank's arithmetic rather than the owner's changes a conductance, and a
# conductance is not something a conservation check would notice.
#
# 'redistribute = false', because nothing in diffusionEq.jl calls the operator:
# the implicit scheme is what makes a sliver harmless here, so the
# neighbourhoods would be setup cost for nothing and would force a halo of 2 on
# a scheme that reads one layer.
# --------------------------------------------------------------------------

say("Diffusion on cut cells:")

let
  model = Oblique.ConstantDiffusion(lambda = 50.0, rhoCapacity = 4.0e6)
  # The cut cells' body, deliberately: it lands a cell on the degenerate floor, so the
  # rows this system has to solve span twenty orders of magnitude. That turns out
  # to cost nothing -- BiCGStab takes 13 iterations on it against 14 on the same
  # mesh with no body at all -- and the case is here because the first version of
  # this section did NOT converge at 3 and 4 ranks, for a reason that had nothing
  # to do with conditioning: a covered cell held as HALO was a row of this rank's
  # operator, and its value arrives by exchange, so the residual on that row
  # could never reach zero. See 'collectGhostRows!'.
  body  = Oblique.Sphere([0.45, 0.28], 0.15)
  tEndD = 400.0

  function embedAndName!(g)
    Oblique.embedBoundary!(g, body; names = :body, redistribute = false)
    haskey(g.boundaryGroup, :left)   && Oblique.setBC!(g, :left, Oblique.FixedValue(100.0))
    haskey(g.boundaryGroup, :right)  && Oblique.setBC!(g, :right, Oblique.FixedFlux(qdot = 500.0))
    haskey(g.boundaryGroup, :top)    && Oblique.setBC!(g, :top, Oblique.HeatTranCoef(h = 25.0, T_ambient = 5.0))
    haskey(g.boundaryGroup, :bottom) && Oblique.setBC!(g, :bottom, Oblique.Zerograd())
    Oblique.setBC!(g, :body, Oblique.FixedValue(300.0))
    return g
  end

  function initT!(g, U)
    for c = 1:g.nCells
      p = Oblique.cellCentroid(g, c)
      U[c,1] = 20.0 + 60.0*exp(-((p[1]-0.8)^2 + (p[2]-0.45)^2)/0.01)
    end
  end

  # The third row is the corrected face gradient and its deferred correction
  # on the real transport, and it is the only place in this file where a
  # linear solve reads something the halo exchange does not carry. 'Corrected'
  # puts a CELL GRADIENT in the operator, which is never exchanged, and
  # 'haloDepth' therefore asks for 2 instead of 1 -- so this row is also the
  # check that the deeper halo of a CUT mesh comes over
  # correctly, geometry and all. 'DeferredCorrection' around a fixed-sweep
  # 'Jacobi' keeps the tolerance at exactly 0.0: a fixed pass count around a
  # fixed sweep count has no convergence test anywhere in it, and the outer
  # loop's own diagnostic is a 'MaxNorm' nothing branches on.
  for (name, solver, fg, tol) in (
        ("Jacobi, 120 sweeps",  Oblique.Jacobi(nSweeps = 120),
         Oblique.Uncorrected(), 0.0),
        ("BiCGStab + BlockLU",  Oblique.BiCGStab(preconditioner = Oblique.BlockLU(), tol = 1.0e-12),
         Oblique.Uncorrected(), 1.0e-7),
        ("corrected + deferred Jacobi",
         Oblique.DeferredCorrection(Oblique.Jacobi(nSweeps = 120); passes = 2),
         Oblique.Corrected(), 0.0))

    problem = Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV(faceGradient = fg))
    scheme  = Oblique.ImplicitEuler(solver)
    fo8     = Oblique.StepControl(fo = 8.0)

    gs  = embedAndName!(Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4))
    iS  = newRun(problem, scheme, gs; control = fo8)
    initT!(gs, iS.U)
    Oblique.sync!(iS)
    tSerial = Oblique.solve!(iS, tEndD)
    ref = Dict{Int64,Vector{Float64}}()
    for c = 1:gs.nCells
      Oblique.isOwned(gs, c) && (ref[Oblique.domainCellId(gs, c)] = iS.U[c, :])
    end

    gg = Oblique.OctreeGrid([0.0, 0.0], [1.0, 0.6]; level = 4)
    g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                   haloDepth = Oblique.haloDepth(problem, scheme), comm = comm,
                                   nRanks = nR)
    # a COLLECTIVE, even with the redistribution off: it still reduces and
    # exchanges the halo cells' derived cut geometry
    embedAndName!(g)
    Oblique.checkCutInvariants(g.cut, g)
    integ = newRun(problem, scheme, g; control = fo8)
    initT!(g, integ.U)
    Oblique.sync!(integ)
    t = Oblique.solve!(integ, tEndD)

    worst  = compare(g, integ, ref)
    nOwned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
    report(name, worst, nOwned, length(ref), t == tSerial; tol = tol)
  end
end


# --------------------------------------------------------------------------
# Restart: the rows where the ranks meet through the FILESYSTEM
#
# The reader's own transport is a globalSum and an exchangeHalo!, both already
# on the wire above. What is new here is what a single process cannot model
# however many ranks it has: N PROCESSES writing N files into one directory and
# all of them reading all of them back, and N processes writing DISJOINT
# RANGES OF ONE FILE at the same time.
# --------------------------------------------------------------------------

say("Restart:")

let
  problem = eulerProblem(; reconstruction = Oblique.Minmod(),
                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  scheme  = Oblique.MUSCLHancock()

  ref, tSerial = serialReference(problem, scheme, () -> Oblique.CartesianGrid(N, x0, x1))

  # A directory left over from a previous rank count would be read as pieces of
  # this one, so it is cleared before anything writes into it.
  dir = joinpath(@__DIR__, "mpirestart")
  rank == 0 && rmTree(dir)
  Oblique.barrier(comm)

  dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                   haloDepth = Oblique.haloDepth(problem, scheme))
  g = Oblique.partitionedGrid(dec, rank; comm = comm)
  applyWalls!(g)
  integ = newRun(problem, scheme, g; callbacks = (Oblique.Restart(dir),))
  initialU!(g, problem.physics, integ.U)
  Oblique.solve!(integ, 0.5 * tEnd)
  Oblique.barrier(comm)                      # every piece on disk before any is read

  n  = Oblique.latestRestartStep(dir)
  g2 = Oblique.partitionedGrid(dec, rank; comm = comm)
  applyWalls!(g2)
  i2 = newRun(problem, scheme, g2)
  Oblique.readRestart!(i2, dir, n)
  t  = Oblique.solve!(i2, tEnd)

  nOwned = round(Int, Oblique.globalSum(g2, Float64(count(c -> Oblique.isOwned(g2, c), 1:g2.nCells))))
  report(string("write, read, continue (", nR, " piece", nR == 1 ? "" : "s", ")"),
         compare(g2, i2, ref), nOwned, prod(N), t == tSerial)

  # One file, written by every rank into its own byte ranges. The gate is
  # that it IS the serial file, so rank 0 writes that one too and compares the
  # bytes -- nothing about the rank count may survive into a shared file.
  shared = joinpath(dir, "shared.obq")
  gS = Oblique.partitionedGrid(dec, rank; comm = comm)
  applyWalls!(gS)
  iS = newRun(problem, scheme, gS)
  initialU!(gS, problem.physics, iS.U)
  Oblique.writeRestartFileShared(shared, gS, iS.U, 0.0, 0; equation = iS)
  Oblique.barrier(comm)

  if rank == 0
    gOne = Oblique.CartesianGrid(N, x0, x1)
    iOne = newRun(problem, scheme, gOne)
    initialU!(gOne, problem.physics, iOne.U)
    one = joinpath(dir, "one.obq")
    Oblique.writeRestartFile(one, gOne, iOne.U, 0.0, 0; equation = iOne)
    ok = read(shared) == read(one)
    ok || (global failures += 1)
    println("  ", rpad("shared file == serial file", 34), ok ? "PASS" : "FAIL",
            "   ", filesize(shared), " bytes written by ", nR,
            " rank", nR == 1 ? "" : "s")
  end
  Oblique.barrier(comm)

  g3 = Oblique.partitionedGrid(dec, rank; comm = comm)
  applyWalls!(g3)
  i3 = newRun(problem, scheme, g3)
  Oblique.readRestart!(i3, shared)
  t3 = Oblique.solve!(i3, tEnd)
  report("continue from the shared file", compare(g3, i3, ref), nOwned,
         prod(N), t3 == tSerial)

  Oblique.barrier(comm)
  rank == 0 && rmTree(dir)
end

# Periodic polyhedra OpenFOAM made, written in this rank count's pieces and
# continued on it, then on one rank alone, which reads every piece by key.
let
  dir = joinpath(@__DIR__, "mpirestartfoam")
  rank == 0 && rmTree(dir)
  Oblique.barrier(comm)

  ref, tSerial, gs = foamReference("cyclicCube8")
  g = foamPiece(gs, "cyclicCube8", 4)
  integ = foamRun(g; callbacks = (Oblique.Restart(dir),))
  Oblique.solve!(integ, 0.5 * FOAM_TEND)
  Oblique.barrier(comm)

  n  = Oblique.latestRestartStep(dir)
  g2 = foamPiece(gs, "cyclicCube8", 4)
  i2 = foamRun(g2)
  Oblique.readRestart!(i2, dir, n)
  t  = Oblique.solve!(i2, FOAM_TEND)
  nOwned = round(Int, Oblique.globalSum(g2, Float64(length(Oblique.ownedCells(g2)))))
  report("cyclicCube8: written, continued", compare(g2, i2, ref), nOwned, length(ref),
         t == tSerial)

  if rank == 0
    g1 = Oblique.readPolyMesh(foamDir("cyclicCube8"))
    i1 = foamRun(g1)
    Oblique.readRestart!(i1, dir, n)
    t1 = Oblique.solve!(i1, FOAM_TEND)
    worst = maximum(maximum(abs, i1.U[c, :] .- ref[Oblique.domainCellId(g1, c)]) for c in Oblique.ownedCells(g1))
    ok = worst == 0.0 && t1 == tSerial
    ok || (global failures += 1)
    println("  ", rpad("cyclicCube8: continued on 1 rank", 34), ok ? "PASS" : "FAIL",
            "   worst=", worst, " (bit-identical required)", t1 == tSerial ? "" : "  END TIME DIFFERS")
  end
  Oblique.barrier(comm)
  rank == 0 && rmTree(dir)
end

# --------------------------------------------------------------------------
# Output: the one thing that needs allGather rather than a fold
# --------------------------------------------------------------------------

say("Output:")

let
  problem = eulerProblem(; reconstruction = Oblique.Minmod(),
                         gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                   haloDepth = Oblique.haloDepth(problem, Oblique.MUSCLHancock()))
  g   = Oblique.partitionedGrid(dec, rank; comm = comm)

  dir = joinpath(@__DIR__, "mpiout")
  ids = Float64[Oblique.isGhost(g, c) ? -1.0 : Float64(Oblique.domainCellId(g, c)) for c = 1:g.nCells]
  Oblique.outputVTK(g, 0.0, dir, [(name = "id", var = ids)])
  Oblique.barrier(g)

  if rank == 0
    files = sort(readdir(dir))
    want  = nR == 1 ? ["out0.0.vtr"] :
                      sort(vcat("out0.0.pvtr", ["out0.0_$r.vtr" for r = 0:nR-1]))
    ok = files == want
    ok || (global failures += 1)
    println("  ", rpad("pvtr master and pieces", 34), ok ? "PASS" : "FAIL",
            "   ", join(files, " "))
    rmTree(dir)
  end
end

# --------------------------------------------------------------------------
# Decimated output
#
# A level cap is a collective of its own: a capped cell can cover leaves on
# two ranks, and the rank holding its lowest corner gathers the others' rather
# than adding partial sums, so that the leaves are summed in the serial ORDER
# and the value is the serial VALUE. Here the transport is real, and the row
# reports how many cells actually needed it -- a zero there would mean the
# gather was never exercised at this rank count.
#
# A slice is the other half: only the ranks whose box meets the plane write a
# piece at all, so the master names fewer pieces than there are ranks, which
# nothing else in this suite produces.
# --------------------------------------------------------------------------

say("Decimated output:")

let
  fieldOf(h) = [(name = "T", var = Float64[10 * Oblique.cellCentroid(h, c)[1] +
                                           Oblique.cellCentroid(h, c)[2] for c = 1:h.nCells])]
  keyOf(cap, i) = Oblique.octreeKey(ntuple(d -> cap.ijk[i,d], Val(2)), cap.level[i], Val(2))

  for L in (3, 2)
    gg = buildTree()
    g  = Oblique.partitionedOctreeGrid(gg, Oblique.mortonPartition(gg, nR), rank;
                                   haloDepth = 1, comm = comm, nRanks = nR)

    cap    = Oblique._cappedLeaves(g, Oblique.LevelCap(L), fieldOf(g), [])
    sl, _  = Oblique._restrictedLists(g, cap, fieldOf(g), [])

    # The same cap on the whole tree, which every rank holds anyway.
    gs     = buildTree()
    cs     = Oblique._cappedLeaves(gs, Oblique.LevelCap(L), fieldOf(gs), [])
    ss, _  = Oblique._restrictedLists(gs, cs, fieldOf(gs), [])
    want   = Dict(keyOf(cs, i) => ss[2].var[i] for i in eachindex(cs.level))

    worst = 0.0
    for i in eachindex(cap.level)
      v     = get(want, keyOf(cap, i), nothing)
      worst = max(worst, v === nothing ? Inf : abs(sl[2].var[i] - v))
    end
    n      = round(Int, Oblique.globalSum(g, Float64(length(cap.level))))
    merged = round(Int, Oblique.globalSum(g, Float64(count(
               i -> any(<(0), view(cap.member, cap.range[i])), eachindex(cap.range)))))

    ok = Oblique.globalMax(g, worst) == 0.0 && n == length(cs.level)
    ok || (global failures += 1)
    say("  ", rpad("a capped dump (level $L) is serial", 34), ok ? "PASS" : "FAIL",
        "   worst=", Oblique.globalMax(g, worst), "  cells=", n, "/", length(cs.level),
        "  merged across a seam=", merged)

    # One directory per cap, so rank 0's cleanup cannot race the next write.
    dir = joinpath(@__DIR__, "mpicap$L")
    Oblique.outputVTK(g, 0.0, dir, fieldOf(g); decimate = Oblique.LevelCap(L), single = false)
    Oblique.barrier(g)
    rank == 0 && rmTree(dir)
  end
end

let
  dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, haloDepth = 1)
  g   = Oblique.partitionedGrid(dec, rank; comm = comm)
  dir = joinpath(@__DIR__, "mpislice")
  ids = Float64[Oblique.isGhost(g, c) ? -1.0 : Float64(Oblique.domainCellId(g, c)) for c = 1:g.nCells]
  Oblique.outputVTK(g, 0.0, dir, [(name = "id", var = ids)]; single = false,
                 decimate = Oblique.Slice(2, 0.5 * (x0[2] + x1[2])))
  Oblique.barrier(g)

  if rank == 0
    files  = sort(readdir(dir))
    pieces = filter(f -> endswith(f, ".vtr"), files)
    listed = nR == 1 ? pieces :
             sort([m.captures[1] for m in eachmatch(r"Source=\"([^\"]+)\"",
                                                    read(joinpath(dir, "out0.0.pvtr"), String))])
    ok = listed == pieces && length(pieces) <= nR
    ok || (global failures += 1)
    println("  ", rpad("a sliced master names its pieces", 34), ok ? "PASS" : "FAIL",
            "   ", length(pieces), "/", nR, " piece(s): ", join(files, " "))
    rmTree(dir)
  end
end

# --------------------------------------------------------------------------
# One visualisation file
#
# The gate is a byte comparison against the file a serial run writes, so rank 0
# writes that file too -- from the whole tree it holds anyway -- and compares.
# Under MPI the gather is real messages rather than one process's memory, which
# is the one thing the loopback suite cannot say.
# --------------------------------------------------------------------------

say("Low-Mach flow, PIMPLE:")

let
  p0  = 101325.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  phys = Oblique.LowMachNavierStokes(
           dim = 2, thermo = gas, referencePressure = p0,
           transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.71))
  sp = Oblique.PressureVelocityFV(
         convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
         scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
         gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
         faceGradient = Oblique.Corrected())
  problem = Oblique.Problem(phys, sp)
  L = Oblique.layout(phys)

  function ductRun(g, scheme)
    Oblique.setBC!(g, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
    Oblique.setBC!(g, :right,  Oblique.PressureOutlet(pressure = 0.0))
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 600.0))
    Oblique.setBC!(g, :top,    Oblique.NoSlipWall(temperature = 600.0))
    integ = Oblique.init(problem, scheme, g; ws = Oblique.Workspace(400_000),
                         control = Oblique.StepControl(cfl = 0.4, maxStep = 0.02))
    for c = 1 : g.nCells
      integ.U[c, 1] = 1.0; integ.U[c, 2] = 0.0; integ.U[c, L.iP] = 0.0
      integ.U[c, L.ih] = Oblique.enthalpy(gas; T = 300.0)
    end
    Oblique.sync!(integ)
    for _ = 1 : 4
      Oblique.step!(integ)
    end
    Oblique.sync!(integ)
    return integ
  end

  ownedCount(g) = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  Nc = [12, 8]
  jacMass = Oblique.PIMPLE(momentumSolver = Oblique.Jacobi(nSweeps = 20),
                           pressureSolver = Oblique.Jacobi(nSweeps = 80),
                           timeDerivative = Oblique.BDF2(),
                           continuity = Oblique.MassFluxContinuity(),
                           outerCorrectors = 2, correctors = 2)
  jacDil  = Oblique.PIMPLE(momentumSolver = Oblique.Jacobi(nSweeps = 20),
                           pressureSolver = Oblique.Jacobi(nSweeps = 80),
                           timeDerivative = Oblique.BDF2(),
                           continuity = Oblique.DilatationContinuity(),
                           outerCorrectors = 2, correctors = 2)
  amgMass = Oblique.PIMPLE(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(),
                                                             tol = 1e-11, norm = Oblique.ScaledMaxNorm()),
                           pressureSolver = Oblique.ConjugateGradient(preconditioner = Oblique.AggregationAMG(),
                                                                      tol = 1e-11, norm = Oblique.ScaledMaxNorm()),
                           outerCorrectors = 2, correctors = 2)
  for (name, scheme, tol) in (("heated duct, MassFlux, Jacobi", jacMass, 0.0),
                              ("heated duct, Dilatation, Jacobi", jacDil, 0.0),
                              ("heated duct, MassFlux, AMG", amgMass, 1.0e-8))
    iS = ductRun(Oblique.CartesianGrid(Nc, [0.0, 0.0], [1.0, 0.5]), scheme)
    ref = Dict(Oblique.domainCellId(iS.grid, c) => iS.U[c, :] for c = 1 : iS.grid.nCells
               if Oblique.isOwned(iS.grid, c))
    dec = Oblique.CartesianDecomposition(Nc, [0.0, 0.0], [1.0, 0.5]; nRanks = nR,
                                         haloDepth = Oblique.haloDepth(problem, scheme))
    g = Oblique.partitionedGrid(dec, rank; comm = comm)
    integ = ductRun(g, scheme)
    report(name, compare(g, integ, ref), ownedCount(g), prod(Nc),
           tol > 0.0 || integ.t == iS.t; tol = tol)
  end
end

# --------------------------------------------------------------------------
# The reaction shared across ranks
#
# A hot kernel in the first rank's part: under 'ShareCells' the ranks share
# each half's cells through real messages, and every owned cell is serial's.
# --------------------------------------------------------------------------

say("The reaction shared across ranks:")

let
  mech    = Oblique.readCantera(joinpath(@__DIR__, "data", "mechanisms", "li2003", "li2003.yaml"))
  gas     = Oblique.IdealGasMixture(mech)
  physics = Oblique.Euler(dim = 2, thermo = gas, source = Oblique.Kinetics(mech))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(),
                                                          reconstruction = Oblique.BarthJespersen(),
                                                          gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                          reconstructVars = Oblique.PrimitiveVars()))
  air = Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  Nk  = [12, 12]
  splitOf(sharing) = Oblique.Strang(Oblique.SSPRK3(); sharing = sharing)
  function kernelRun(g, sharing)
    for name in keys(g.boundaryGroup)
      Oblique.setBC!(g, name, Oblique.SlipWall())
    end
    integ = Oblique.init(problem, splitOf(sharing), g; ws = Oblique.Workspace(2000 * max(g.nCells, g.nFaces)),
                         control = Oblique.StepControl(cfl = 0.4))
    for c = 1:g.nCells
      x   = Oblique.cellCentroid(g, c)
      T   = 1000.0 + 1200.0 * exp(-sum(abs2, x .- [0.02, 0.05]) / 0.02^2)
      rho = 101325.0 / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(air))) * T)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], T, air)
    end
    Oblique.sync!(integ)
    for _ = 1:8
      Oblique.step!(integ)
    end
    return integ
  end
  serial = kernelRun(Oblique.CartesianGrid(Nk, [0.0, 0.0], [0.1, 0.1]), Oblique.KeepCells())
  ref = Dict(Oblique.domainCellId(serial.grid, c) => serial.U[c, :] for c = 1:serial.grid.nCells
             if Oblique.isOwned(serial.grid, c))
  dec = Oblique.CartesianDecomposition(Nk, [0.0, 0.0], [0.1, 0.1]; nRanks = nR, procs = (nR, 1),
                                       haloDepth = Oblique.haloDepth(problem, splitOf(Oblique.KeepCells())))
  g = Oblique.partitionedGrid(dec, rank; comm = comm)
  sharing = Oblique.ShareCells(tolerance = 0.0)
  integ = kernelRun(g, sharing)
  share = Oblique.shareCells(sharing, g, integ.data.cache.firstCost)
  moved = Oblique.globalMax(g, share === nothing ? 0 : Oblique.nSent(share))
  owned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  report("hot kernel, Strang, ShareCells", compare(g, integ, ref), owned, prod(Nk),
         integ.t == serial.t && (nR == 1 || moved > 0))
end

# The values a share moves go between the arena's buffers through MPI itself:
# every rank sends cells to the next, which sends them back, every value comes
# home, and moving a hundred times the cells costs a few words a cell more on
# the heap, the lists of the cells, not copies of their values. A rank that
# stops to collect garbage inside the exchange holds every other.
let
  dec   = Oblique.CartesianDecomposition([64, 64], [0.0, 0.0], [1.0, 1.0]; nRanks = nR, haloDepth = 1)
  g     = Oblique.partitionedGrid(dec, rank; comm = comm)
  ws    = Oblique.Workspace(200_000)
  own   = [c for c = 1:g.nCells if Oblique.isOwned(g, c)]
  ncols = 15
  next  = mod(rank + 1, nR)
  A = [1000.0 * rank + c + k / 100 for c = 1:g.nCells, k = 1:ncols]
  B = zeros(g.nCells, ncols)
  function roundTrip(k)
    sent = [Int[] for _ = 1:nR]
    sent[next + 1] = own[end - k + 1 : end]
    share = Oblique.CellShare(own[end - k], length(own) - k, sent)
    m = Oblique.mark!(ws)
    away = Oblique.sendCells(share, g, ws, Oblique.SerialExec(), ncols) do rows, i, c
      for j = 1:ncols
        rows[j, i] = A[c, j]
      end
    end
    results = Oblique.alloc!(ws, ncols, size(away.rows, 2))
    copyto!(results, away.rows)
    Oblique.returnCells(away, g, ws, Oblique.SerialExec(), results) do rows, i, c
      for j = 1:ncols
        B[c, j] = rows[j, i]
      end
    end
    Oblique.release!(ws, m)
    return nothing
  end
  roundTrip(10)
  roundTrip(1000)
  fill!(B, 0.0)
  few  = @allocated roundTrip(10)
  many = @allocated roundTrip(1000)
  home = all(B[c, j] == A[c, j] for c in own[end - 999 : end], j = 1:ncols)
  perCell = Oblique.globalMax(g, (many - few) / 990)
  ok = Oblique.globalAnd(g, home) && perCell < 64
  ok || (global failures += 1)
  say("  ", rpad("ShareCells' rows through MPI", 34), ok ? "PASS" : "FAIL",
      "   every value home: ", home, ", heap bytes a moved cell: ", round(perCell; digits = 1))
end

# A lean hydrogen flame across a strip, wrinkled, under the low-Mach scheme:
# the ranks share each isobaric reaction's cells, their forcing with them,
# and every owned cell is the one-rank run's.
let
  data = joinpath(@__DIR__, "data")
  mech = Oblique.readCantera(joinpath(data, "mechanisms", "burke2012", "burke2012.yaml"))
  # Cantera's flame: its speed, its Lewis numbers and its profile.
  speed, lewis = 0.0, Float64[]
  fx, fT, fY = Float64[], Float64[], Vector{Float64}[]
  for line in eachline(joinpath(data, "cantera", "flames", "burke2012_phi0.5_298K_1bar.txt"))
    t = split(line)
    (isempty(t) || startswith(t[1], "#")) && continue
    if t[1] == "speed"
      speed = parse(Float64, t[2])
    elseif t[1] == "lewis"
      lewis = parse.(Float64, t[2:end])
    elseif t[1] == "point"
      v = parse.(Float64, t[2:end])
      push!(fx, v[1]); push!(fT, v[3]); push!(fY, v[4:end])
    end
  end
  function profile(vs, x)
    x <= fx[1] && return vs[1]
    x >= fx[end] && return vs[end]
    i = searchsortedlast(fx, x)
    w = (x - fx[i]) / (fx[i + 1] - fx[i])
    return (1 - w) * vs[i] + w * vs[i + 1]
  end
  gas   = Oblique.IdealGasMixture(mech)
  fits  = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
  p0, NS = 1.0e5, length(mech.species)
  rhoU = Oblique.density(gas; p = p0, T = fT[1], Y = Oblique.SmallVec(ntuple(k -> fY[1][k], Val(NS))))
  xMid = fx[findfirst(>=(0.5 * (fT[1] + fT[end])), fT)]
  Lx, Ly, Nf = 3.0e-3, 1.5e-3, [30, 12]
  physics = Oblique.LowMachNavierStokes(dim = 2, thermo = gas, referencePressure = p0, source = Oblique.Kinetics(mech),
                                        transport = Oblique.CompositeTransport(fluid, Oblique.ConstantLewis(fluid, lewis)))
  problem = Oblique.Problem(physics, Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.Unlimited()),
                                                                scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                                                gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
  L = Oblique.layout(physics)
  schemeOf(sharing) = Oblique.PIMPLE(momentumSolver = Oblique.Jacobi(nSweeps = 20),
                                     pressureSolver = Oblique.Jacobi(nSweeps = 80),
                                     timeDerivative = Oblique.BDF2(), outerCorrectors = 2, correctors = 2,
                                     stiffIntegrator = Oblique.Rodas5P(rtol = 1e-6, atol = 1e-11), sharing = sharing)
  decOf(n) = Oblique.CartesianDecomposition(Nf, [0.0, 0.0], [Lx, Ly]; nRanks = n, procs = (n, 1), periodic = (false, true),
                                            haloDepth = Oblique.haloDepth(problem, schemeOf(Oblique.KeepCells())))
  function flameRun(g, sharing, nSteps)
    Oblique.setBC!(g, :left,  Oblique.VelocityInlet(velocity = [speed, 0.0], temperature = fT[1],
                                                    Y = fY[1], scalars = Oblique.StatedFlux()))
    Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
    integ = Oblique.init(problem, schemeOf(sharing), g; ws = Oblique.Workspace(2_000_000),
                         control = Oblique.StepControl(cfl = 0.4, maxStep = 1.0e-5))
    for c = 1:g.nCells
      pt = Oblique.cellCentroid(g, c)
      xc = pt[1] - 1.2e-3 - 8.0e-5 * cos(2pi * pt[2] / Ly) + xMid
      Tc, Yc = profile(fT, xc), profile(fY, xc)
      Ys = Oblique.SmallVec(ntuple(k -> Yc[k], Val(NS)))
      integ.U[c, 1]    = rhoU * speed / Oblique.density(gas; p = p0, T = Tc, Y = Ys)
      integ.U[c, 2]    = 0.0
      integ.U[c, L.iP] = 0.0
      integ.U[c, L.ih] = Oblique.enthalpy(gas; T = Tc, Y = Ys)
      for k = 1:NS
        integ.U[c, L.iY[k]] = Yc[k]
      end
    end
    Oblique.sync!(integ)
    for _ = 1:nSteps
      Oblique.step!(integ)
    end
    return integ
  end
  serial = flameRun(Oblique.partitionedGrid(decOf(1), 0), Oblique.KeepCells(), 3)
  ref = Dict(Oblique.domainCellId(serial.grid, c) => serial.U[c, :] for c = 1:serial.grid.nCells
             if Oblique.isOwned(serial.grid, c))
  g = Oblique.partitionedGrid(decOf(nR), rank; comm = comm)
  sharing = Oblique.ShareCells(tolerance = 0.0)
  integ = flameRun(g, sharing, 2)
  share = Oblique.shareCells(sharing, g, integ.data.cache.reactionCost)
  moved = Oblique.globalMax(g, share === nothing ? 0 : Oblique.nSent(share))
  Oblique.step!(integ)
  Oblique.sync!(integ)
  owned = round(Int, Oblique.globalSum(g, Float64(count(c -> Oblique.isOwned(g, c), 1:g.nCells))))
  report("lean flame, PIMPLE, ShareCells", compare(g, integ, ref), owned, prod(Nf),
         integ.t == serial.t && (nR == 1 || moved > 0))
end

say("One visualisation file:")

let
  fieldOf(h) = [(name = "T", var = Float64[10 * Oblique.cellCentroid(h, c)[1] +
                                           Oblique.cellCentroid(h, c)[2] for c = 1:h.nCells])]
  function oneFile(name, ext, build, serial; kw...)
    dir = joinpath(@__DIR__, "mpisingle_$ext$(length(kw))")
    g   = build()
    Oblique.outputVTK(g, 0.0, dir, fieldOf(g); single = true, kw...)
    Oblique.barrier(g)

    ok = true
    if rank == 0
      gs = serial()
      Oblique.outputVTK(gs, 1.0, dir, fieldOf(gs); kw...)
      ok = read(joinpath(dir, "out0.0.$ext")) == read(joinpath(dir, "out1.0.$ext"))
      ok &= sort(readdir(dir)) == ["out0.0.$ext", "out1.0.$ext"]
      ok || (global failures += 1)
      println("  ", rpad(name, 34), ok ? "PASS" : "FAIL", "   ",
              filesize(joinpath(dir, "out0.0.$ext")), " bytes gathered from ", nR,
              " rank(s): ", join(sort(readdir(dir)), " "))
      rmTree(dir)
    end
    Oblique.barrier(g)
    return
  end

  oneFile("a gathered .vtr is serial", "vtr",
          () -> Oblique.partitionedGrid(Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR,
                                                               haloDepth = 1), rank;
                                    comm = comm),
          () -> Oblique.CartesianGrid(N, x0, x1))

  oneFile("a gathered .vtu is serial", "vtu",
          () -> Oblique.partitionedOctreeGrid(buildTree(), Oblique.mortonPartition(buildTree(), nR),
                                          rank; haloDepth = 1, comm = comm, nRanks = nR),
          buildTree)

  oneFile("...and a capped one too", "vtu",
          () -> Oblique.partitionedOctreeGrid(buildTree(), Oblique.mortonPartition(buildTree(), nR),
                                          rank; haloDepth = 1, comm = comm, nRanks = nR),
          buildTree; decimate = Oblique.LevelCap(2))
end

# --------------------------------------------------------------------------

# The new methods must not have introduced an ambiguity, which is only checkable
# with ObliqueMPIExt actually loaded -- runtests.jl never loads it.
if rank == 0
  using Test: detect_ambiguities
  amb = detect_ambiguities(Oblique; recursive = true)
  isempty(amb) || (global failures += 1)
  println("  ", rpad("no method ambiguities", 34), isempty(amb) ? "PASS" : "FAIL", "   ", amb)
end

anyFail = Oblique.globalMax(comm, failures) > 0
say("=" ^ 72)
say(anyFail ? "FAILED" : "ALL PASS", "  (", nR, " rank", nR == 1 ? "" : "s", ")")
say("=" ^ 72)

MPI.Barrier(comm.comm)
anyFail && exit(1)
