# The execution backends. This file holds every threaded run in the suite, and
# test/threadtests.jl runs it alone at several thread counts, in shares of its
# top-level testsets.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# The gate is the same one the decomposition is held to, and it is the
# sharp one: a threaded run must reproduce a serial run BIT FOR BIT, not to a
# tolerance. Every converted loop is write-disjoint per cell or per face, and
# every reduction in the solver's own state path is a min, a max or a failure
# merge -- all exact under any grouping -- so nothing is left that a thread
# count could change. If a testset here ever has to be relaxed to a tolerance,
# something has been threaded that should not have been.
#
# These tests are only as strong as the process they run in: with one thread
# they check that the loop forms are correct, and under 'julia -t 4
# test/runtests.jl' they check that they are correct in parallel. Both are
# worth running, and test/threadtests.jl does the second automatically.

const serial   = Oblique.SerialExec()
const threaded = Oblique.ThreadedExec()

@asfunction @testset "every threaded run in the suite is here" begin
  # test/threadtests.jl runs only this file at more than one thread, so a
  # threaded run written in any other test file would never be checked in
  # parallel.
  others = [f for f in readdir(@__DIR__; join = true)
            if endswith(f, ".jl") && basename(f) != basename(@__FILE__)]
  @test length(others) > 10             # an empty sweep must not pass
  @test isempty([basename(f) for f in others
                 if occursin("ThreadedExec(", read(f, String))])
end

@asfunction @testset "the chunking rule" begin
  # A chunk is the unit of both scratch space and reduction partials, so
  # where the cuts fall must depend on the range length ALONE. If it moved
  # with Threads.nthreads(), so would every chunked reduction's association.
  for n in (0, 1, 2, 7, 63, 127, 128, 129, 400, 5_000, 1_000_000)
    @test Oblique.nChunks(serial, n) == 1
    nch = Oblique.nChunks(threaded, n)
    @test 1 <= nch <= Oblique.CHUNK_MAX
    @test n > Oblique.CHUNK_MIN_CELLS || nch == 1

    for k in (1, nch)
      # contiguous, in order, covering 1:n exactly once
      prev = 0
      for i = 1:k
        lo, hi = Oblique.chunkBounds(n, k, i)
        @test lo == prev + 1
        @test hi >= lo - 1              # a chunk may be empty, never negative
        prev = hi
      end
      @test prev == n
    end
  end
  # and the cap is a cap: a huge range does not make a chunk per cell
  @test Oblique.nChunks(threaded, 10^9) == Oblique.CHUNK_MAX

  # A host's chunks are its threads' share, whatever room a loop's scratch has.
  for n in (1, 400, 1_000_000), exec in (serial, threaded)
    @test Oblique.scratchChunks(exec, n, 600, typemax(Int)) == Oblique.nChunks(exec, n)
    @test Oblique.scratchChunks(exec, n, 600, 0) == Oblique.nChunks(exec, n)
  end

  # what a driver can ask about its own configuration
  @test Oblique.nThreads(serial) == 1
  @test Oblique.nThreads(threaded) == Threads.nthreads()
end

@asfunction @testset "the three loop forms visit everything once" begin
  for n in (0, 1, 5, 200, 1000), exec in (serial, threaded)
    seen = zeros(Int, n)
    Oblique.forEachCell(exec, 1:n) do c
      seen[c] += 1
    end
    @test all(==(1), seen)

    seen .= 0
    # The chunk index is what a caller slices its scratch by, so it has to be
    # 1..nch with nothing repeated. Record it by INDEX rather than by pushing
    # onto a shared vector: a chunk body must write to disjoint locations,
    # and a test that does not is a race rather than a check.
    chunks = zeros(Int, n == 0 ? 0 : Oblique.nChunks(exec, n))
    Oblique.forEachChunk(exec, n) do lo, hi, ic
      for c = lo:hi; seen[c] += 1; end
      chunks[ic] += 1
    end
    @test all(==(1), seen)
    @test all(==(1), chunks)

    # A loop whose scratch is sized for a count of its own runs that many
    # chunks, each at most once and every one that is not empty.
    for nch in (1, 3, max(n, 1))
      seen .= 0
      chunks = zeros(Int, nch)
      Oblique.forEachChunk(exec, n, nch) do lo, hi, ic
        for c = lo:hi; seen[c] += 1; end
        chunks[ic] += 1
      end
      @test all(==(1), seen)
      @test all(<=(1), chunks)
      @test n < nch || all(==(1), chunks)
    end

    # a reduction the chunk count cannot change
    v = [sin(3.0*i) for i = 1:n]
    m = Oblique.reduceChunks(min, Inf, exec, n) do lo, hi, _
      r = Inf
      for c = lo:hi; r = min(r, v[c]); end
      return r
    end
    @test m == (n == 0 ? Inf : minimum(v))
  end
end

# A boundary loop writes its GHOST, so it may be run in parallel exactly when
# no two faces of the group share one -- which is what 'boundaryExec' consults
# and what had to be established before the boundary conditions could become
# loop forms at all. Two meshes here say no, and both were a surprise until
# they were looked at.
@asfunction @testset "a boundary group knows whether its faces are independent" begin
  # A box: one ghost per boundary face, on every grid type.
  for g in (Oblique.CartesianGrid([8, 6], [0.0, 0.0], [1.0, 1.0]),
            smallUnstruct(),
            Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3))
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, Oblique.SlipWall())
      @test g.boundaryGroup[k].uniqueGhosts
    end
  end

  # A BLOCKED cell at a corner of the blocked region borders two active
  # cells, so two faces of ':blk' write the same ghost.
  let N = [10, 10], m = fill(:none, N...)
    for i = 1:N[1]; m[i,1] = :wall; m[i,N[2]] = :wall; end
    for j = 1:N[2]; m[1,j] = :wall; m[N[1],j] = :wall; end
    for i = 4:6, j = 4:6; m[i,j] = :blk; end
    g, _ = Oblique.CartesianGridBlocked(N, [0.0, 0.0], [1.0, 1.0], m)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    @test  g.boundaryGroup[:wall].uniqueGhosts
    @test !g.boundaryGroup[:blk].uniqueGhosts
  end

  # And a CUT mesh, for the same reason one level down: the faces buried in
  # the solid join the body's group, and one covered cell carries
  # several of them.
  let g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                       names = Dict(Int8(1) => :body))
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    @test !g.boundaryGroup[:body].uniqueGhosts
    @test  g.boundaryGroup[:left].uniqueGhosts
    # That is not a reason to go serial: a ghost-filling loop
    # visits one face per GHOST, so it is write-disjoint either way. The
    # shared-ghost group therefore has FEWER representative faces than faces,
    # and the rest are the writes the serial loop used to throw away.
    @test length(g.boundaryGroup[:body].ghostRep) < g.boundaryGroup[:body].nf
    @test length(g.boundaryGroup[:left].ghostRep) == g.boundaryGroup[:left].nf
    @test Oblique.boundaryExec(Oblique.ThreadedExec(), g.boundaryGroup[:body]) === Oblique.ThreadedExec()
  end
end

@asfunction @testset "a failure record survives being split" begin
  # The one reduction in the solver that is not a number. Merging has to give
  # the same answer as the undivided loop -- lowest cell reported, every
  # failure counted -- or a threaded run would name a different cell than a
  # serial one for the same broken state.
  cells = [37, 4, 91, 4, 12, 250]
  whole = Oblique.SolverFailure()
  for c in cells
    whole = Oblique.recordFailure(whole, Oblique.NEGATIVE_PRESSURE, c, -1.0*c)
  end

  for split in 1:length(cells)
    a = Oblique.SolverFailure(); b = Oblique.SolverFailure()
    for c in cells[1:split];     a = Oblique.recordFailure(a, Oblique.NEGATIVE_PRESSURE, c, -1.0*c); end
    for c in cells[split+1:end]; b = Oblique.recordFailure(b, Oblique.NEGATIVE_PRESSURE, c, -1.0*c); end
    for m in (Oblique.mergeFailure(a, b), Oblique.mergeFailure(b, a))   # commutative
      @test m.cell  == whole.cell
      @test m.value == whole.value
      @test m.count == whole.count
      @test m.code  == whole.code
    end
  end

  # the empty record is the identity of the merge, on either side
  f = Oblique.recordFailure(Oblique.SolverFailure(), Oblique.NEGATIVE_DENSITY, 9, -2.0)
  @test Oblique.mergeFailure(f, Oblique.SolverFailure()) == f
  @test Oblique.mergeFailure(Oblique.SolverFailure(), f) == f
  @test Oblique.succeeded(Oblique.mergeFailure(Oblique.SolverFailure(), Oblique.SolverFailure()))
end

# ------------------------------------------------------------------- Euler

# One Euler run on a given grid and backend. Written against cellCentroid, so
# the same initial field is set however the mesh is built and the three grid
# types are directly comparable.
function eulerRun(gridOf, exec; scheme, flux, reconstruction, gradient, D = 2,
                  tEnd = 4.0e-4, rv = Oblique.ConservedVars(), faceQuadrature = Oblique.FaceCentroid())
  grid = gridOf()
  for (k, gr) in grid.boundaryGroup
    gr.boundaryCondition isa Union{Oblique.Zerograd,Oblique.Periodic} || Oblique.setBC!(grid, k, Oblique.SlipWall())
  end
  problem = eulerProblem(D; flux, reconstruction, gradient, reconstructVars = rv, faceQuadrature)
  integ   = testRun(problem, scheme, grid; wsCells = 140, cfl = 0.3, exec = exec)
  L, Cv, R = Oblique.layout(problem.physics), TEST_GAS.Cv, TEST_GAS.R
  for c = 1:grid.nCells
    p   = Oblique.cellCentroid(grid, c)
    q   = D == 1 ? p[1] : p[2]
    rho = 1.0 + 0.30*sin(6.0*p[1]) + 0.20*cos(4.0*q)
    P   = 1.0e5*(1.0 + 0.30*sin(3.0*p[1] + 2.0*q))
    u   = 90.0*sin(2.0*q)
    integ.U[c, L.irho]     = rho
    integ.U[c, L.irhou[1]] = rho*u
    for d = 2:D
      integ.U[c, L.irhou[d]] = -60.0*rho*cos(3.0*p[1])
    end
    integ.U[c, L.irhoEt] = rho*(Cv*P/(rho*R) + 0.5*u^2)
  end
  t = Oblique.solve!(integ, tEnd)
  return integ.U, t, grid
end

cartesian2D()   = Oblique.CartesianGrid([14, 11], [0.0, 0.0], [1.0, 0.6])
cartesian3D()   = Oblique.CartesianGrid([7, 6, 5], [0.0, 0.0, 0.0], [1.0, 0.6, 0.4])
unstructured()  = smallUnstruct(9, 7)
octreeUniform() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3)
octreeRefined() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 5,
                                 refine = (x, l) -> x[1] < 0.4 && x[2] < 0.5)
# Meshes OpenFOAM made: polyhedra, concave ones among them, and polyhedra
# cyclic on every side, whose serial grid exchanges with itself.
foamPolyhedra() = Oblique.readPolyMesh(foamFixture("polyhedra3D"))
foamPeriodic()  = Oblique.readPolyMesh(foamFixture("cyclicCube4"))
# A duct, Anderson's nozzle, whose gather adds its wall's pressure.
nozzle() = Oblique.UnstructGrid(range(0.0, 3.0, length = 41); area = x -> 1 + 2.2 * (x - 1.5)^2)
# The oblique wall of 'State redistribution': it cuts slivers, so the
# redistribution gather runs after every stage.
function octreeCut()
  g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(g, Oblique.Halfspace([0.5, 0.42], [sin(0.4), -cos(0.4)]); names = :wall)
  return g
end

# Each case: its name, mesh, scheme, reconstruction, gradient, flux, dimension
# and reconstructed variables, by the kind of mesh it runs on.
const eulerBoxCases = (
  ("Cartesian, EulerExplicit + Roe",          cartesian2D,   Oblique.EulerExplicit(), Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  2, Oblique.ConservedVars()),
  ("Cartesian, MUSCLHancock + Minmod + Roe",  cartesian2D,   Oblique.MUSCLHancock(),  Oblique.Minmod(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  2, Oblique.ConservedVars()),
  ("Cartesian, MUSCLHancock + BJ + AUSM",     cartesian2D,   Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.AUSMFlux(), 2, Oblique.ConservedVars()),
  ("Cartesian, MUSCLMidpoint + Venkat, prim", cartesian2D,   Oblique.MUSCLMidpoint(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(),  2, Oblique.PrimitiveVars()),
  ("Cartesian 3D, MUSCLHancock + VanAlbada",  cartesian3D,   Oblique.MUSCLHancock(),  Oblique.VanAlbada(),          Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  3, Oblique.ConservedVars()),
  ("Cartesian 3D, MUSCLHancock + AUSM+",      cartesian3D,   Oblique.MUSCLHancock(),  Oblique.VanAlbada(),          Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.AUSMPlusFlux(), 3, Oblique.ConservedVars()),
  ("Cartesian 3D, MUSCLHancock + HLLC",       cartesian3D,   Oblique.MUSCLHancock(),  Oblique.VanAlbada(),          Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.HLLCFlux(), 3, Oblique.ConservedVars()),
  ("Cartesian, SSPRK3 + HLLC-LM, prim",       cartesian2D,   Oblique.SSPRK3(),        Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCLMFlux(), 2, Oblique.PrimitiveVars()),
  ("Cartesian, LSRK4 + BJ + HLLC",            cartesian2D,   Oblique.LSRK4(),         Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.ConservedVars()),
  ("Cartesian, SSPRK3 + WENO-Z + HLLC, prim", cartesian2D,  Oblique.SSPRK3(),        Oblique.WENOZ(),              Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.PrimitiveVars()),
  ("Cartesian 3D, SSPRK2 + WENO-JS + Roe",   cartesian3D,   Oblique.SSPRK2(),        Oblique.WENOJS(),             Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(), 3, Oblique.ConservedVars()),
  ("Cartesian 3D, SSPRK3 + WENO-Z char + HLLC", cartesian3D, Oblique.SSPRK3(), Oblique.WENOZ(projection = Oblique.Characteristic()), Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.HLLCFlux(), 3, Oblique.ConservedVars()),
  ("Cartesian, SSPRK3 + VanLeer upwind gradient + HLLC, prim", cartesian2D, Oblique.SSPRK3(), Oblique.VanLeer(ratio = Oblique.UpwindGradient()), Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.HLLCFlux(), 2, Oblique.PrimitiveVars()),
  ("Cartesian, MUSCLHancock + BJ at the faces, widened + Roe", cartesian2D, Oblique.MUSCLHancock(), Oblique.BarthJespersen(points = Oblique.FaceCentroids(), coefficient = 0.5), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(), 2, Oblique.ConservedVars()),
)
const eulerTreeCases = (
  ("Octree uniform, MUSCLHancock + BJ",       octreeUniform, Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(),  2, Oblique.ConservedVars()),
  ("Octree refined, MUSCLHancock + BJ",       octreeRefined, Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(),  2, Oblique.ConservedVars()),
  ("Octree cut, MUSCLHancock + BJ, prim",     octreeCut,     Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(),  2, Oblique.PrimitiveVars()),
  ("Octree cut, MUSCLHancock + SLAU2, prim",  octreeCut,     Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.SLAU2Flux(), 2, Oblique.PrimitiveVars()),
  ("Octree cut, MUSCLHancock + central-upwind", octreeCut,   Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.CentralUpwindFlux(), 2, Oblique.PrimitiveVars()),
  ("Octree refined, EulerExplicit + Rusanov", octreeRefined, Oblique.EulerExplicit(), Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RusanovFlux(), 2, Oblique.ConservedVars()),
  ("Octree cut, SSPRK2 + HLLC",               octreeCut,     Oblique.SSPRK2(),        Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.ConservedVars()),
  ("Octree refined, SSPRK3 + CellStates + KEEP", octreeRefined, Oblique.SSPRK3(),   Oblique.CellStates(),         Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.KEEPFlux(), 2, Oblique.ConservedVars()),
  ("Octree refined, SSPRK3 + CENO + HLLC",    octreeRefined, Oblique.SSPRK3(),        Oblique.CENO(cutoff = 10.0),  Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.ConservedVars()),
  ("Octree refined, SSPRK3 + CWENOZ + HLLC",  octreeRefined, Oblique.SSPRK3(),        Oblique.CWENOZ(),             Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.ConservedVars()),
  ("Octree refined, SSPRK3 + Minmod upwind gradient + Roe", octreeRefined, Oblique.SSPRK3(), Oblique.Minmod(ratio = Oblique.UpwindGradient()), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(), 2, Oblique.ConservedVars()),
  ("Octree cut, SSPRK2 + VanLeer upwind gradient + HLLC, prim", octreeCut, Oblique.SSPRK2(), Oblique.VanLeer(ratio = Oblique.UpwindGradient()), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.PrimitiveVars()),
  ("Octree refined, MUSCLHancock + multidirectional at the faces + HLLC", octreeRefined, Oblique.MUSCLHancock(), Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.ConservedVars()),
  ("Octree cut, SSPRK2 + multidirectional at the vertices, prim", octreeCut, Oblique.SSPRK2(), Oblique.MultiDirectional(Oblique.BarthJespersen()), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.PrimitiveVars()),
)
const eulerUnstructuredCases = (
  ("Unstructured, MUSCLHancock + Venkat",     unstructured,  Oblique.MUSCLHancock(),  Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(),  2, Oblique.ConservedVars()),
  ("Unstructured, MUSCLMidpoint + SLAU2",     unstructured,  Oblique.MUSCLMidpoint(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.SLAU2Flux(), 2, Oblique.PrimitiveVars()),
  ("Unstructured, MUSCLMidpoint + HLLC-LM",   unstructured,  Oblique.MUSCLMidpoint(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCLMFlux(), 2, Oblique.PrimitiveVars()),
  ("Imported polyhedra, MUSCLHancock + BJ",   foamPolyhedra, Oblique.MUSCLHancock(),  Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(),  3, Oblique.ConservedVars()),
  ("Imported periodic, MUSCLMidpoint + Venkat", foamPeriodic, Oblique.MUSCLMidpoint(), Oblique.Venkatakrishnan(0.3), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.SLAU2Flux(), 3, Oblique.PrimitiveVars()),
  ("Duct, MUSCLHancock + VanLeer + Roe",      nozzle,        Oblique.MUSCLHancock(),  Oblique.VanLeer(),            Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(),  1, Oblique.ConservedVars()),
  ("Duct, SSPRK2 + BJ + HLLC, prim",          nozzle,        Oblique.SSPRK2(),        Oblique.BarthJespersen(),     Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.HLLCFlux(), 1, Oblique.PrimitiveVars()),
  ("Unstructured, SSPRK3 + CellStates + Ranocha", unstructured, Oblique.SSPRK3(),   Oblique.CellStates(),         Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RanochaFlux(), 2, Oblique.ConservedVars()),
  ("Unstructured, LSRK3 + CellStates + KEEP", unstructured,  Oblique.LSRK3(),         Oblique.CellStates(),         Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.KEEPFlux(), 2, Oblique.ConservedVars()),
  ("Unstructured, SSPRK2 + CENO + Roe, prim", unstructured,  Oblique.SSPRK2(),        Oblique.CENO(fallback = Oblique.Venkatakrishnan(0.3), cutoff = 10.0), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(), 2, Oblique.PrimitiveVars()),
  ("Imported polyhedra, SSPRK3 + CENO + HLLC", foamPolyhedra, Oblique.SSPRK3(),       Oblique.CENO(cutoff = 10.0),  Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 3, Oblique.ConservedVars()),
  ("Unstructured, SSPRK2 + CWENOZ + Roe, prim", unstructured, Oblique.SSPRK2(),       Oblique.CWENOZ(fallback = Oblique.Venkatakrishnan(0.3)), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(), 2, Oblique.PrimitiveVars()),
  ("Imported polyhedra, SSPRK3 + CWENOZ + HLLC", foamPolyhedra, Oblique.SSPRK3(),     Oblique.CWENOZ(),             Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 3, Oblique.ConservedVars()),
  ("Unstructured, SSPRK3 + Superbee upwind gradient + HLLC, prim", unstructured, Oblique.SSPRK3(), Oblique.Superbee(ratio = Oblique.UpwindGradient(gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 2, Oblique.PrimitiveVars()),
  ("Imported polyhedra, SSPRK3 + VanLeer upwind gradient + HLLC", foamPolyhedra, Oblique.SSPRK3(), Oblique.VanLeer(ratio = Oblique.UpwindGradient()), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.HLLCFlux(), 3, Oblique.ConservedVars()),
  ("Duct, SSPRK3 + VanLeer upwind gradient + Roe", nozzle,      Oblique.SSPRK3(),        Oblique.VanLeer(ratio = Oblique.UpwindGradient()), Oblique.LeastSquares(Oblique.FaceNeighbours()), Oblique.RoeFlux(), 1, Oblique.ConservedVars()),
  ("Imported polyhedra, MUSCLHancock + multidirectional at the faces", foamPolyhedra, Oblique.MUSCLHancock(), Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.RoeFlux(), 3, Oblique.ConservedVars()),
  ("Unstructured, SSPRK3 + Venkat at the faces + SLAU2, prim", unstructured, Oblique.SSPRK3(), Oblique.Venkatakrishnan(0.3; points = Oblique.FaceCentroids()), Oblique.LeastSquares(Oblique.WideNeighbours()), Oblique.SLAU2Flux(), 2, Oblique.PrimitiveVars()),
)

function threadedEulerRuns(cases)
  for (name, gridOf, scheme, reconstruction, gradient, flux, D, rv) in cases
    @testset "$name" begin
      Us, ts, gs = eulerRun(gridOf, serial;   scheme, flux, reconstruction, gradient, D, rv)
      Ut, tt, gt = eulerRun(gridOf, threaded; scheme, flux, reconstruction, gradient, D, rv)

      @test all(isfinite, Us)
      @test size(Us) == size(Ut)
      @test ts == tt                       # the CFL min is a reduction too
      @test maximum(abs, Us .- Ut) == 0.0  # bit for bit, not to a tolerance
      @test Us == Ut
    end
  end
end

@asfunction @testset "a threaded Euler run reproduces serial on the box" begin
  threadedEulerRuns(eulerBoxCases)
end

@asfunction @testset "a threaded Euler run reproduces serial on unstructured meshes and ducts" begin
  threadedEulerRuns(eulerUnstructuredCases)
end

@asfunction @testset "a threaded Euler run reproduces serial on a tree" begin
  threadedEulerRuns(eulerTreeCases)
end

@asfunction @testset "a threaded run with Gauss points reproduces serial" begin
  # The quadrature's face loop writes each face once, from both cells'
  # polynomials, which the stage kept.
  for (name, gridOf, reconstruction, D, rv) in
      (("Octree refined, CWENOZ", octreeRefined, Oblique.CWENOZ(), 2, Oblique.ConservedVars()),
       ("Unstructured, CENO, prim", unstructured, Oblique.CENO(cutoff = 10.0), 2, Oblique.PrimitiveVars()),
       ("Imported polyhedra, CWENOZ", foamPolyhedra, Oblique.CWENOZ(), 3, Oblique.ConservedVars()))
    @testset "$name" begin
      kw = (scheme = Oblique.SSPRK3(), flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
            gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), D = D, rv = rv,
            faceQuadrature = Oblique.GaussPoints())
      Us, ts, _ = eulerRun(gridOf, serial; kw...)
      Ut, tt, _ = eulerRun(gridOf, threaded; kw...)
      @test all(isfinite, Us)
      @test ts == tt
      @test Us == Ut
    end
  end
end

@asfunction @testset "a threaded run whose conditions answer at their faces reproduces serial" begin
  # 'FaceBoundary': the cells beside the open faces reconstruct from their own
  # side, and the conditions answer at the faces, in loops of their own.
  graded() = Oblique.CartesianGrid([20, 16], [0.0, 0.0], [1.0, 1.0];
                               grading = (Oblique.Grading([(0.5, 0.5, 3.0), (0.5, 0.5, 1 / 3)]), 4.0))
  for (name, gridOf, reconstruction) in (("box, Minmod", () -> Oblique.CartesianGrid([20, 16], [0.0, 0.0], [1.0, 1.0]),
                                   Oblique.Minmod()),
                                  ("graded box, Minmod", graded, Oblique.Minmod()),
                                  ("graded box, BJ", graded, Oblique.BarthJespersen()),
                                  ("skewed unstructured, BJ", () -> skewedSquare(16), Oblique.BarthJespersen()))
    @testset "$name" begin
      s = openBlast(gridOf(), Oblique.FaceBoundary(); reconstruction = reconstruction, inlet = true, tEnd = 5.0e-4)
      t = openBlast(gridOf(), Oblique.FaceBoundary(); reconstruction = reconstruction, inlet = true, tEnd = 5.0e-4,
                    exec = threaded)
      @test s.t == t.t
      @test s.U == t.U
    end
  end

  # The non-reflecting conditions, whose ghosts read the cells around their
  # own: a pressure pulse leaving a strip periodic across.
  function nonReflecting(exec)
    g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5, 1.0]; periodic = (false, true))
    Oblique.setBC!(g, :left, Oblique.NonReflectingInlet(velocity = [40.0, 0.0], temperature = 300.0, length = 1.5))
    Oblique.setBC!(g, :right, Oblique.NonReflectingOutlet(pressure = 1.0e5, length = 1.5))
    integ = testRun(eulerProblem(2), Oblique.MUSCLHancock(), g; exec = exec)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      p = 1.0e5 * (1 + 0.05 * exp(-((x[1] - 1.1)^2 + (x[2] - 0.4)^2) / 0.02))
      Oblique.setConservedFromPrimitive!(integ.physics, integ.U, c, 1.2, [40.0, 0.0], p / (1.2 * TEST_GAS.R),
                                     Float64[])
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 1.0e-3)
    return integ
  end
  @testset "non-reflecting inlet and outlet" begin
    s, t = nonReflecting(serial), nonReflecting(threaded)
    @test s.t == t.t
    @test s.U == t.U
  end
end

@asfunction @testset "a threaded run the positivity limiter acts on reproduces serial" begin
  # Gas streaming out of the box's centre at four times its sound speed opens a
  # vacuum, where the limiter pulls faces toward the first-order flux; each
  # cell's share and each face are written apart.
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5,
                          refine = (x, l) -> sum(abs2, x .- 0.5) < 0.2^2)
  for (name, gridOf, reconstruction, scheme) in
      (("box, WENO-Z", () -> Oblique.CartesianGrid([20, 20], [0.0, 0.0], [1.0, 1.0]),
        Oblique.WENOZ(projection = Oblique.Characteristic()), Oblique.SSPRK3()),
       ("tree, BJ", tree, Oblique.BarthJespersen(), Oblique.MUSCLHancock()))
    @testset "$name" begin
      runs = map((serial, threaded)) do exec
        g = gridOf()
        for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
        problem = Oblique.Problem(Oblique.Euler(dim = 2, thermo = TEST_GAS),
                              Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                                               positivity = Oblique.PositivityLimiter(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
        integ = testRun(problem, scheme, g; cfl = 0.4, exec = exec)
        radialStreams!(integ; speed = 4.0)
        Oblique.sync!(integ)
        for _ = 1:20; Oblique.step!(integ); end
        integ.U
      end
      @test runs[1] == runs[2]
    end
  end
end

@asfunction @testset "a threaded hybrid reproduces serial" begin
  # A blast: the sensor's gradient, each cell's value and the faces it passes to
  # the central flux, each written apart.
  tree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5,
                          refine = (x, l) -> sum(abs2, x .- 0.5) < 0.2^2)
  for (name, gridOf, reconstruction, scheme, sensor) in
      (("box, TENO, both sensors", () -> Oblique.CartesianGrid([20, 20], [0.0, 0.0], [1.0, 1.0]),
        Oblique.TENO(projection = Oblique.Characteristic()), Oblique.SSPRK3(), (Oblique.Ducros(), Oblique.TENOSensor())),
       ("tree, BJ", tree, Oblique.BarthJespersen(), Oblique.MUSCLHancock(), Oblique.Ducros()))
    @testset "$name" begin
      runs = map((serial, threaded)) do exec
        g = gridOf()
        for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
        physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
        problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = reconstruction,
                                                        hybrid = Oblique.Hybrid(central = Oblique.KEEPFlux(), sensor = sensor),
                                                        gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
        integ = testRun(problem, scheme, g; cfl = 0.4, exec = exec)
        for c = 1:g.nCells
          p = sum(abs2, Oblique.cellCentroid(g, c) .- 0.5) < 0.15^2 ? 1.0e6 : 1.0e5
          Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.0, [0.0, 0.0], p / TEST_GAS.R, Float64[])
        end
        Oblique.sync!(integ)
        for _ = 1:20; Oblique.step!(integ); end
        integ.U
      end
      @test runs[1] == runs[2]
    end
  end
end

@asfunction @testset "a threaded finite-difference run reproduces serial" begin
  # PointValueFD's residual: at order 2 a face flux of two cells' states, on a
  # box open at its ends and periodic across, and at order 6 the split form's
  # sum along each line, narrowing beside the conditions of a box with walls.
  physics = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  for (space, periodic) in ((Oblique.PointValueFD(order = 2, flux = Oblique.HLLCFlux()), (false, true)),
                            (Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux()), (false, false)))
    runs = map((serial, threaded)) do exec
      g = Oblique.CartesianGrid([24, 16], [0.0, 0.0], [1.5, 1.0]; periodic = periodic)
      Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.2, velocity = [40.0, 0.0]))
      Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
      periodic[2] || (Oblique.setBC!(g, :top, Oblique.SlipWall()); Oblique.setBC!(g, :bottom, Oblique.SlipWall()))
      integ = testRun(Oblique.Problem(physics, space), Oblique.SSPRK3(), g; cfl = 0.5, exec = exec)
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        p = 1.0e5 * (1 + 0.05 * exp(-((x[1] - 0.7)^2 + (x[2] - 0.4)^2) / 0.02))
        Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [40.0, 0.0], p / (1.2 * TEST_GAS.R),
                                       Float64[])
      end
      Oblique.sync!(integ)
      for _ = 1:20; Oblique.step!(integ); end
      integ.U
    end
    @test runs[1] == runs[2]
  end
  # With shock capturing and the positivity limiter at order 6: a blast, its
  # faces chosen by Ducros' and TENO's sensors, the interpolated states, the
  # Riemann flux and the correction where the stencil is smooth.
  euler2 = Oblique.Euler(dim = 2, thermo = TEST_GAS)
  shocks = Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux(), positivity = Oblique.PositivityLimiter(),
                            shocks = Oblique.ShockCapturing(weno = Oblique.TENO(projection = Oblique.Characteristic()),
                                                        flux = Oblique.HLLCFlux(),
                                                        sensor = (Oblique.Ducros(), Oblique.TENOSensor())))
  runs = map((serial, threaded)) do exec
    g = Oblique.CartesianGrid([24, 20], [0.0, 0.0], [1.2, 1.0])
    for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.SlipWall()); end
    integ = testRun(Oblique.Problem(euler2, shocks), Oblique.SSPRK3(), g; cfl = 0.4, exec = exec)
    for c = 1:g.nCells
      p = sum(abs2, Oblique.cellCentroid(g, c) .- 0.5) < 0.15^2 ? 1.0e6 : 1.0e5
      Oblique.setConservedFromPrimitive!(euler2, integ.U, c, 1.0, [0.0, 0.0], p / TEST_GAS.R, Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:10; Oblique.step!(integ); end
    integ.U
  end
  @test runs[1] == runs[2]
  # With a transport term at order 6: the cells' gradients and fluxes, the
  # wide sum and the narrow correction, between no-slip walls.
  viscous = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS,
                             transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72))
  runs = map((serial, threaded)) do exec
    g = Oblique.CartesianGrid([20, 16], [0.0, 0.0], [1.5e-3, 1.0e-3])
    for s in (:left, :right, :bottom); Oblique.setBC!(g, s, Oblique.NoSlipWall(temperature = 300.0)); end
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [30.0, 0.0], temperature = 350.0))
    integ = testRun(Oblique.Problem(viscous, Oblique.PointValueFD(order = 6, flux = Oblique.KEEPFlux())), Oblique.SSPRK3(), g;
                    cfl = 0.4, exec = exec)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      Oblique.setConservedFromPrimitive!(viscous, integ.U, c, 1.16, [3.0e4 * x[2], 0.0], 300.0 + 5.0e4 * x[2],
                                     Float64[])
    end
    Oblique.sync!(integ)
    for _ = 1:10; Oblique.step!(integ); end
    integ.U
  end
  @test runs[1] == runs[2]
end

@asfunction @testset "a threaded reacting run reproduces serial" begin
  # The reacting path adds a source term and constrainU!, the latter being a
  # per-cell CLAMP with a failure reduction over it -- the only converted loop
  # that both writes and reduces.
  a = shockTube(scheme = Oblique.MUSCLHancock(), flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                dim = 2, nSteps = 6, reacting = true, execution = serial)
  b = shockTube(scheme = Oblique.MUSCLHancock(), flux = Oblique.RoeFlux(), reconstruction = Oblique.Minmod(),
                dim = 2, nSteps = 6, reacting = true, execution = threaded)
  @test a.finite && b.finite
  @test a.integ.U == b.integ.U
  @test a.integ.V == b.integ.V
  @test a.massDrift == b.massDrift
end

@asfunction @testset "a threaded frozen mixture reproduces serial" begin
  # A thermally perfect mixture of ten species: its tables read in each loop
  # body, every face's composition normalised and every cell's clamped, a
  # WENO's faces among them.
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "h2o2.yaml"))
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.WENOZ(projection = Oblique.Characteristic()),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  fuel = Oblique.composition(mech; X = ["H2" => 1.0, "N2" => 1.0])
  air  = Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])
  runs = map((serial, threaded)) do exec
    grid = Oblique.CartesianGrid([20, 16], [0.0, 0.0], [1.0, 1.0])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.SlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; exec = exec,
                     ws = Oblique.Workspace(300 * grid.nFaces), control = Oblique.StepControl(cfl = 0.4))
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      s = x[2] > 0.5 + 0.1 * sin(2pi * x[1]) ? 1.0 : 0.0
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 0.3 + 0.9 * (1 - s), [200.0 * (2s - 1), 0.0],
                                     1200.0 * s + 300.0 * (1 - s), s .* fuel .+ (1 - s) .* air)
    end
    Oblique.sync!(integ)
    for _ = 1:6
      Oblique.step!(integ)
    end
    integ
  end
  @test all(isfinite, runs[1].U)
  @test runs[1].U == runs[2].U
  @test runs[1].V == runs[2].V
end

@asfunction @testset "a threaded mixture transport reproduces serial" begin
  # A mixture's viscosity, conductivity and diffusivities in each cell's
  # field of the stage, each face's species' fluxes with their correction
  # velocity, between no-slip walls.
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "h2o2.yaml"))
  fits = Oblique.TransportFits(mech)
  fluid = Oblique.NewtonianFluid(law = Oblique.MixtureViscosity(fits), conduction = Oblique.MixtureConductivity(fits))
  physics = Oblique.NavierStokes(dim = 2, thermo = Oblique.IdealGasMixture(mech),
                             transport = Oblique.CompositeTransport(fluid, Oblique.MixtureAveraged(fits)))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), faceGradient = Oblique.Corrected(),
                           reconstructVars = Oblique.PrimitiveVars())
  fuel = Oblique.composition(mech; X = ["H2" => 1.0, "N2" => 1.0])
  air  = Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])
  runs = map((serial, threaded)) do exec
    grid = Oblique.CartesianGrid([20, 16], [0.0, 0.0], [1.0e-3, 1.0e-3])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.NoSlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; exec = exec,
                     ws = Oblique.Workspace(300 * grid.nFaces), control = Oblique.StepControl(cfl = 0.3))
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c) ./ 1.0e-3
      s = (1 + sin(2pi * x[1]) * sin(pi * x[2])) / 2
      Tc = 400.0 + 800.0 * s
      Y = s .* fuel .+ (1 - s) .* air
      rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * Tc)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], Tc, Y)
    end
    Oblique.sync!(integ)
    for _ = 1:6
      Oblique.step!(integ)
    end
    integ
  end
  @test all(isfinite, runs[1].U)
  @test runs[1].U == runs[2].U
  @test runs[1].V == runs[2].V
end

@asfunction @testset "a threaded double flux reproduces serial" begin
  # Each cell's frozen gas, each face's two fluxes and the cells beside a
  # shock found and conservative, a jump of a hundredth marking some, every
  # stage's state with the gas's own energies and the step's restored.
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "cantera", "files-3.1.0", "h2o2.yaml"))
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                           doubleFlux = Oblique.DoubleFlux(jump = 0.01))
  fuel = Oblique.composition(mech; X = ["H2" => 1.0, "N2" => 1.0])
  air  = Oblique.composition(mech; X = ["O2" => 0.21, "N2" => 0.79])
  runs = map((serial, threaded)) do exec
    grid = Oblique.CartesianGrid([20, 16], [0.0, 0.0], [1.0, 1.0])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.SlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK2(), grid; exec = exec,
                     ws = Oblique.Workspace(300 * grid.nFaces), control = Oblique.StepControl(cfl = 0.4))
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      s = x[2] > 0.5 + 0.1 * sin(2pi * x[1]) ? 1.0 : 0.0
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 0.3 + 0.9 * (1 - s), [200.0 * (2s - 1), 0.0],
                                     1200.0 * s + 300.0 * (1 - s), s .* fuel .+ (1 - s) .* air)
    end
    Oblique.sync!(integ)
    for _ = 1:6
      Oblique.step!(integ)
    end
    integ
  end
  @test all(isfinite, runs[1].U)
  @test count(!iszero, runs[1].data.cache.shocked) > 0
  @test runs[1].U == runs[2].U
  @test runs[1].V == runs[2].V
end

@asfunction @testset "a threaded reacting mixture reproduces serial" begin
  # Li et al.'s hydrogen mechanism in a closed box, a hot kernel reacting:
  # every cell's rates in the source's loop body and its chemical limit's
  # chunked reduction.
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "li2003", "li2003.yaml"))
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech), source = Oblique.Kinetics(mech))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()))
  Y = Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  runs = map((serial, threaded)) do exec
    grid = Oblique.CartesianGrid([10, 8], [0.0, 0.0], [0.01, 0.01])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.SlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; exec = exec,
                     ws = Oblique.Workspace(400 * grid.nFaces), control = Oblique.StepControl(cfl = 0.4, maxStep = 2e-7))
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      T = 1000.0 + 1000.0 * exp(-sum(abs2, x .- 0.005) / 0.002^2)
      rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], T, Y)
    end
    Oblique.sync!(integ)
    for _ = 1:10
      Oblique.step!(integ)
    end
    integ
  end
  @test all(isfinite, runs[1].U)
  @test runs[1].U == runs[2].U
  @test runs[1].t == runs[2].t
end

@asfunction @testset "threaded cells' chemistry reproduces serial" begin
  # Each owned cell integrated as its own reactor by Rodas5P, in a chunk's
  # scratch, its substeps kept: the chunks a reduction makes, each its own
  # work arrays.
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "li2003", "li2003.yaml"))
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech), source = Oblique.Kinetics(mech))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.CellStates(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()))
  Y = Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  runs = map((serial, threaded)) do exec
    grid = Oblique.CartesianGrid([24, 20], [0.0, 0.0], [0.01, 0.01])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.SlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), Oblique.SSPRK3(), grid; exec = exec,
                     ws = Oblique.Workspace(2000 * grid.nFaces), control = Oblique.StepControl(cfl = 0.4))
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      T = 1100.0 + 400.0 * exp(-sum(abs2, x .- 0.005) / 0.003^2)
      rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], T, Y)
    end
    Oblique.sync!(integ)
    substep = zeros(grid.nCells)
    for _ = 1:3
      Oblique.reactCells!(Oblique.Rodas5P(), integ.problem.physics, integ.U, integ.V, 1e-5, substep, grid,
                      integ.data.ws, integ.exec)
      Oblique.sync!(integ)
    end
    (integ = integ, substep = substep)
  end
  @test all(isfinite, runs[1].integ.U)
  @test runs[1].integ.U == runs[2].integ.U
  @test runs[1].substep == runs[2].substep
end

@asfunction @testset "a threaded split step reproduces serial" begin
  # Strang's split step: each cell's reaction in a chunk's scratch around
  # the inner scheme's threaded step, its substeps kept.
  mech = Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "li2003", "li2003.yaml"))
  physics = Oblique.Euler(dim = 2, thermo = Oblique.IdealGasMixture(mech), source = Oblique.Kinetics(mech))
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.BarthJespersen(),
                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()), reconstructVars = Oblique.PrimitiveVars())
  Y = Oblique.composition(mech; X = ["H2" => 2.0, "O2" => 1.0, "N2" => 3.76])
  runs = map((serial, threaded)) do exec
    grid = Oblique.CartesianGrid([20, 16], [0.0, 0.0], [0.01, 0.01])
    for g in keys(grid.boundaryGroup)
      Oblique.setBC!(grid, g, Oblique.SlipWall())
    end
    integ = Oblique.init(Oblique.Problem(physics, space), Oblique.Strang(Oblique.SSPRK3()), grid; exec = exec,
                     ws = Oblique.Workspace(2000 * grid.nFaces), control = Oblique.StepControl(cfl = 0.4))
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c)
      T = 1000.0 + 1000.0 * exp(-sum(abs2, x .- 0.005) / 0.002^2)
      rho = 101325.0 / (Oblique.gasConstant(physics.thermo; Y = Oblique.SmallVec(Tuple(Y))) * T)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [0.0, 0.0], T, Y)
    end
    Oblique.sync!(integ)
    for _ = 1:4
      Oblique.step!(integ)
    end
    integ
  end
  @test all(isfinite, runs[1].U)
  @test runs[1].U == runs[2].U
  @test runs[1].data.cache.substep == runs[2].data.cache.substep
end

# A shear layer between no-slip walls, the top one moving, on a box and a cut
# body: its state and end time serially and threaded, under each subgrid model.
threadedViscousProblem(subgrid) =
  Oblique.Problem(Oblique.NavierStokes(dim = 2, thermo = TEST_GAS,
                               transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(5.0e-2), Pr = 0.7,
                                                              subgrid = subgrid)),
              Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                               faceGradient = Oblique.Corrected()))
function threadedViscousRun(problem, gridOf, exec; wall = Oblique.ResolvedWall())
  g = gridOf()
  for k in keys(g.boundaryGroup)
    Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0, 0.0], model = wall) :
                                 Oblique.NoSlipWall(model = wall))
  end
  integ = testRun(problem, Oblique.MUSCLHancock(), g; wsCells = 150, exec = exec)
  L = Oblique.layout(problem.physics)
  for c = 1 : g.nCells
    x   = Oblique.cellCentroid(g, c)
    rho = 1.2 * (1 + 0.2 * sin(6.0 * x[1]) * cos(4.0 * x[2]))
    integ.U[c, L.irho]     = rho
    integ.U[c, L.irhou[1]] = rho * 30.0 * sin(3.0 * x[2])
    integ.U[c, L.irhou[2]] = 0.0
    integ.U[c, L.irhoEt]   = rho * TEST_GAS.Cv * 300.0 + 0.5 * rho * (30.0 * sin(3.0 * x[2]))^2
    for k in L.irhoK
      integ.U[c, k] = 0.0
    end
  end
  Oblique.sync!(integ)
  t = Oblique.solve!(integ, 2.0e-4)
  return integ, t
end
function threadedViscousRuns(subgrids)
  for subgrid in subgrids, gridOf in (cartesian2D, octreeCut)
    problem = threadedViscousProblem(subgrid)
    s, ts = threadedViscousRun(problem, gridOf, serial)
    t, tt = threadedViscousRun(problem, gridOf, threaded)
    @test all(isfinite, s.U)
    @test ts == tt
    @test s.U == t.U
  end
end

@asfunction @testset "a threaded viscous run reproduces serial" begin
  # The transport term: its fused cell gradient, its face loop, and the
  # viscous step's reduction, on a box with no-slip walls and a cut body; and
  # with a subgrid model, its eddy viscosity in the cells, at the faces and in
  # the step's limit.
  threadedViscousRuns((Oblique.NoSubgrid(), Oblique.Smagorinsky(filter = Oblique.MaxSpacing())))
end

@asfunction @testset "a threaded modelled wall reproduces serial" begin
  # The law of the wall at a wall's faces, its transport flux, on a box and a
  # cut body, with no subgrid model and with one; and an equilibrium layer's.
  for (subgrid, wall) in ((Oblique.NoSubgrid(), Oblique.WallFunction()), (Oblique.Smagorinsky(), Oblique.WallFunction()),
                          (Oblique.NoSubgrid(), Oblique.EquilibriumWall())), gridOf in (cartesian2D, octreeCut)
    problem = threadedViscousProblem(subgrid)
    s, ts = threadedViscousRun(problem, gridOf, serial; wall = wall)
    t, tt = threadedViscousRun(problem, gridOf, threaded; wall = wall)
    @test all(isfinite, s.U)
    @test ts == tt
    @test s.U == t.U
  end
end

@asfunction @testset "a threaded dynamic subgrid model reproduces serial" begin
  # The dynamic model's coefficient, filtered, averaged over the test filter
  # and along the pathlines.
  threadedViscousRuns((Oblique.DynamicSmagorinsky(), Oblique.DynamicSmagorinsky(average = Oblique.LagrangianAverage())))
end

@asfunction @testset "a threaded k-equation run reproduces serial: $(nameof(typeof(sgs)))" for sgs in
    (Oblique.KEquation(), Oblique.DynamicKEquation())
  # The subgrid energy's eddy viscosity, its source from the stage's
  # gradients, its transport and its floor, on the box and a cut tree; and
  # the dynamic model's coefficients, from the test filter.
  physics = Oblique.NavierStokes(dim = 2, thermo = TEST_GAS,
                             transport = Oblique.NewtonianFluid(law = Oblique.ConstantViscosity(5.0e-2), Pr = 0.7,
                                                            subgrid = sgs))
  problem = Oblique.Problem(physics, Oblique.FiniteVolume(flux = Oblique.RoeFlux(), reconstruction = Oblique.BarthJespersen(),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                                                  faceGradient = Oblique.Corrected()))
  function kRun(gridOf, exec)
    g = gridOf()
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, k == :top ? Oblique.NoSlipWall(velocity = [40.0, 0.0]) : Oblique.NoSlipWall())
    end
    integ = testRun(problem, Oblique.MUSCLHancock(), g; wsCells = 150, exec = exec)
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2, [30.0 * sin(3.0 * x[2]), 0.0], 300.0,
                                     Float64[]; K = [5.0 + 4.0 * sin(5.0 * x[1])])
    end
    Oblique.sync!(integ)
    t = Oblique.solve!(integ, 2.0e-4)
    return integ, t
  end
  for gridOf in (cartesian2D, octreeCut)
    s, ts = kRun(gridOf, serial)
    t, tt = kRun(gridOf, threaded)
    @test all(isfinite, s.U)
    @test ts == tt
    @test s.U == t.U
  end
end

@asfunction @testset "a threaded Burgers run reproduces serial" begin
  # A physics that wrote none of the loops, on a cut tree that regrids.
  function burgers(exec)
    g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 6)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.62, 0.52], 0.1); names = :body)
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.Zerograd()); end
    problem = Oblique.Problem(Oblique.Burgers(direction = [1.0, 0.5]),
                          Oblique.FiniteVolume(flux = Oblique.GodunovFlux(),
                                           reconstruction = Oblique.BarthJespersen(),
                                           gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(s -> view(s.V, :, 1); epsilon = 0.02),
                        minLevel = 4, maxLevel = 6, refineAbove = 0.1, coarsenBelow = 0.03,
                        interval = 3)
    integ = testRun(problem, Oblique.MUSCLHancock(), g; wsCells = 120, exec = exec,
                    callbacks = (Oblique.Regrid(ad),))
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = exp(-30.0 * ((x[1] - 0.35)^2 + (x[2] - 0.4)^2))
    end
    Oblique.solve!(integ, 0.2)
    return integ
  end
  s, t = burgers(serial), burgers(threaded)
  @test all(isfinite, s.U)
  @test s.step == t.step
  @test s.grid.nCells == t.grid.nCells
  @test s.U == t.U
end

# --------------------------------------------------------------- diffusion

@asfunction @testset "a threaded diffusion run reproduces serial" begin
  # Covers both routes through diffusionTerm!: the explicit gather, and the
  # matrix-free operator a Krylov solve applies per iteration. DirectLU is in
  # the list because its assembly is NOT threaded -- it must still come out
  # identical, which is what says the backend has not leaked into the setup.
  model = Oblique.ConstantDiffusion(lambda = 50.0, rhoCapacity = 4.0e6)
  N, x0, x1 = [13, 11], [0.0, 0.0], [0.6, 0.5]

  function diffRun(scheme, exec, Fo, tEnd)
    g = Oblique.CartesianGrid(N, x0, x1)
    Oblique.setBC!(g, :left, Oblique.FixedValue(100.0))
    Oblique.setBC!(g, :right, Oblique.FixedFlux(qdot = 500.0))
    Oblique.setBC!(g, :top, Oblique.HeatTranCoef(h = 25.0, T_ambient = 5.0))
    Oblique.setBC!(g, :bottom, Oblique.Zerograd())
    integ = testRun(Oblique.Problem(Oblique.Diffusion(model), Oblique.DiffusionFV()), scheme, g;
                    wsCells = 80, fo = Fo, exec = exec)
    for c = 1:g.nCells
      p = Oblique.cellCentroid(g, c)
      integ.U[c,1] = 20.0 + 60.0*exp(-((p[1]-0.3)^2 + (p[2]-0.25)^2)/0.01)
    end
    Oblique.solve!(integ, tEnd)
    return integ.U
  end

  schemes = (("explicit",          Oblique.EulerExplicit(),                      0.4,  60.0),
             ("implicit DirectLU", Oblique.ImplicitEuler(Oblique.DirectLU()),        8.0, 500.0),
             ("implicit Jacobi",   Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps=60)), 8.0, 500.0),
             ("implicit BiCGStab", Oblique.ImplicitEuler(Oblique.BiCGStab(preconditioner = Oblique.BlockLU())),
                                                                             8.0, 500.0))
  for (name, scheme, Fo, tEnd) in schemes
    @testset "$name" begin
      Us = diffRun(scheme, serial,   Fo, tEnd)
      Ut = diffRun(scheme, threaded, Fo, tEnd)
      @test all(isfinite, Us)
      @test Us == Ut
    end
  end
end

@asfunction @testset "a threaded corrected diffusion reproduces serial" begin
  # The corrected loop is a cell-gather like the plain one, and only a
  # cut mesh gives it anything to correct.
  grid = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 5)
  Oblique.embedBoundary!(grid, Oblique.Sphere([0.5, 0.5], 0.29); names = :body,
                     redistribute = false)
  for s in (:left, :right, :top, :bottom); Oblique.setBC!(grid, s, Oblique.Zerograd()); end
  Oblique.setBC!(grid, :body, Oblique.FixedValue(500.0))
  problem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 2.5, rhoCapacity = 3.0)),
                        Oblique.DiffusionFV(faceGradient = Oblique.Corrected()))

  function corrRun(exec)
    integ = Oblique.init(problem, Oblique.EulerExplicit(), grid; ws = Oblique.Workspace(60 * grid.nCells),
                     control = Oblique.StepControl(fo = 0.4), exec = exec)
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c); integ.U[c,1] = 20 + 60*x[1] + 25*x[2]
    end
    Oblique.solve!(integ, 30*Oblique.stableTimeStep(integ))
    return integ.U
  end

  Us = corrRun(serial)
  Ut = corrRun(threaded)
  @test all(isfinite, Us)
  @test all(Ut[c,1] === Us[c,1] for c = 1:grid.nCells if Oblique.isOwned(grid, c))
end

@asfunction @testset "a threaded central face gradient reproduces serial" begin
  problem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 2.5, rhoCapacity = 3.0)),
                        Oblique.DiffusionFV(faceGradient = Oblique.CentralFace(6)))
  function centralRun(exec)
    grid = Oblique.CartesianGrid([24, 20], [0.0, 0.0], [1.0, 1.0])
    for s in keys(grid.boundaryGroup); Oblique.setBC!(grid, s, Oblique.FixedValue(20.0)); end
    integ = Oblique.init(problem, Oblique.EulerExplicit(), grid; ws = Oblique.Workspace(60 * grid.nCells),
                     control = Oblique.StepControl(fo = 0.4), exec = exec)
    for c = 1:grid.nCells
      x = Oblique.cellCentroid(grid, c); integ.U[c,1] = 20 + 80 * exp(-20 * sum((x .- 0.4) .^ 2))
    end
    Oblique.solve!(integ, 30*Oblique.stableTimeStep(integ))
    return integ.U
  end
  Us, Ut = centralRun(serial), centralRun(threaded)
  @test all(isfinite, Us)
  @test Us == Ut
end

# ---------------------------------------------------------- incompressible

# Every PISO loop writes a cell or a face, a Krylov solve's sums run where
# sumExec says (serially on the host) and a factorisation is the host's, so
# the thread count cannot reach the answer. The cavity from rest on the box
# with the direct pressure solve and on a refined tree, with the deferred
# correction, the corrected face gradient and its non-orthogonal passes,
# the default solvers, the multigrid for both, BDF2, a multigrid pressure
# solve under BiCGStab with either smoother, Chebyshev iteration alone,
# flexible CG with the K-cycle beside GCR for the momentum, and GMRES both
# ways, also on a tree that regrids on the flow.
const pisoCavityProblem =
  Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
              Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                     faceGradient = Oblique.Corrected(),
                                     gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
function pisoCavity(g, exec; scheme = Oblique.PISO(), callbacks = ())
  haskey(g.boundaryGroup, :top) && Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
  for s in (:left, :right, :bottom)
    haskey(g.boundaryGroup, s) && Oblique.setBC!(g, s, Oblique.NoSlipWall())
  end
  integ = Oblique.init(pisoCavityProblem, scheme, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                   control = Oblique.StepControl(cfl = 1.0), callbacks = callbacks)
  fill!(integ.U, 0.0)
  return integ
end
# The syncs exchange the halo, so a decomposed run calls this in lockstep.
pisoSteps!(integ, n) = (Oblique.sync!(integ); for _ = 1:n; Oblique.step!(integ); end;
                        Oblique.sync!(integ); integ)

pisoBox()  = Oblique.CartesianGrid([16, 16], [0.0, 0.0], [1.0, 1.0])
pisoTree() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5,
                            refine = (x, l) -> min(x[1], 1 - x[1], x[2], 1 - x[2]) < 0.2)
const pisoBDF2 = Oblique.PISO(timeDerivative = Oblique.BDF2())
const pisoDirect = Oblique.PISO(momentumSolver = Oblique.BiCGStab(preconditioner = Oblique.Jacobi(),
                                                          norm = Oblique.ScaledMaxNorm()),
                            pressureSolver = Oblique.DirectLU())

@asfunction @testset "a threaded PISO run reproduces serial under each solver" begin
  amg  = Oblique.PISO(pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(),
                                                tol = 1e-10, norm = Oblique.ScaledMaxNorm()))
  chebAMG = Oblique.PISO(pressureSolver = Oblique.BiCGStab(preconditioner = Oblique.AggregationAMG(smoother = Oblique.Chebyshev()),
                                                   tol = 1e-10, norm = Oblique.ScaledMaxNorm()))
  cheb = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                  pressureSolver = Oblique.Chebyshev(degree = 40, ratio = 400))
  gmres = Oblique.PISO(momentumSolver = Oblique.GMRES(preconditioner = Oblique.Jacobi(), tol = 1e-10,
                                              norm = Oblique.ScaledMaxNorm(),
                                              orthogonalisation = Oblique.ClassicalGramSchmidt2()),
                   pressureSolver = Oblique.FlexibleGMRES(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                      tol = 1e-10, norm = Oblique.ScaledMaxNorm()))
  flex = Oblique.PISO(momentumSolver = Oblique.GCR(preconditioner = Oblique.Jacobi(), tol = 1e-10,
                                           norm = Oblique.ScaledMaxNorm()),
                  pressureSolver = Oblique.FlexibleCG(preconditioner = Oblique.AggregationAMG(cycle = Oblique.KCycle()),
                                                  tol = 1e-10, norm = Oblique.ScaledMaxNorm()))
  for (name, gridOf, scheme) in (("box, the direct pressure solve", pisoBox, pisoDirect),
                                 ("refined tree, the default solvers", pisoTree, Oblique.PISO()),
                                 ("refined tree, BDF2", pisoTree, pisoBDF2),
                                 ("refined tree, multigrid pressure", pisoTree, amg),
                                 ("refined tree, multigrid, Chebyshev smoother", pisoTree, chebAMG),
                                 ("refined tree, Chebyshev pressure", pisoTree, cheb),
                                 ("refined tree, GCR, flexible CG and the K-cycle", pisoTree, flex),
                                 ("refined tree, GMRES both ways", pisoTree, gmres))
    @testset "$name" begin
      s = pisoSteps!(pisoCavity(gridOf(), serial; scheme = scheme), 10)
      t = pisoSteps!(pisoCavity(gridOf(), threaded; scheme = scheme), 10)
      @test all(isfinite, s.U)
      @test s.t == t.t
      @test s.U == t.U
      @test s.data.cache.flux == t.data.cache.flux
    end
  end
end

@asfunction @testset "a threaded recycled inflow and running average reproduce serial" begin
  # The plane gathered and rescaled between steps and the inflow's faces read
  # in the loops, under PISO on a box graded to its wall; beside it a running
  # average, its sums advanced by a loop over the owned cells.
  problem = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 1.0e-3),
                        Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  function recycledRun(exec)
    g = Oblique.CartesianGrid([12, 10, 6], [0.0, 0.0, 0.0], [6.0, 2.0, 1.0]; grading = (1.0, 4.0, 1.0),
                          periodic = (false, false, true))
    Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0, 0.0]))
    Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
    Oblique.setBC!(g, :bottom, Oblique.NoSlipWall())
    Oblique.setBC!(g, :top, Oblique.SlipWall())
    rec = Oblique.Recycling(station = 4.0, thickness = 0.7, average = 1.0)
    avg = Oblique.RunningAverage(1:3; products = [(1, 1), (1, 2), (2, 3)])
    integ = Oblique.init(problem, pisoDirect, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                     control = Oblique.StepControl(cfl = 0.5), callbacks = (rec, avg))
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      x = Oblique.cellCentroid(g, c)
      integ.U[c, 1] = tanh(2.6467 * x[2]) + 0.05 * sin(2pi * x[3]) * x[2] * exp(-x[2])
    end
    return pisoSteps!(integ, 6), avg
  end
  (s, sAvg), (t, tAvg) = recycledRun(serial), recycledRun(threaded)
  @test all(isfinite, s.U)
  @test s.U == t.U
  @test Oblique.average(sAvg) == Oblique.average(tAvg)
end

@asfunction @testset "a threaded PISO run reproduces serial with modelled walls" begin
  # Each modelled wall face's viscosity in the momentum operators, the law's.
  piso = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 1.0e-3),
                     Oblique.PressureVelocityFV(gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
  function wallRun(exec)
    g = pisoTree()
    Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0], model = Oblique.WallFunction()))
    for side in (:left, :right, :bottom)
      Oblique.setBC!(g, side, Oblique.NoSlipWall(model = Oblique.WallFunction()))
    end
    integ = Oblique.init(piso, pisoDirect, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                     control = Oblique.StepControl(cfl = 1.0))
    fill!(integ.U, 0.0)
    return pisoSteps!(integ, 10)
  end
  s, t = wallRun(serial), wallRun(threaded)
  @test all(isfinite, s.U)
  @test s.U == t.U
end

@asfunction @testset "a threaded PISO run reproduces serial under each convection, coupling and subgrid model" begin
  @testset "refined tree, CWENOZ convection" begin
    cweno = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                        Oblique.PressureVelocityFV(convection = Oblique.WENOUpwind(Oblique.CWENOZ()),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function cwenoRun(exec)
      g = pisoTree()
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      for side in (:left, :right, :bottom)
        Oblique.setBC!(g, side, Oblique.NoSlipWall())
      end
      integ = Oblique.init(cweno, pisoDirect, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      return pisoSteps!(integ, 10)
    end
    s, t = cwenoRun(serial), cwenoRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
  end
  @testset "refined tree, central, symmetry-preserving, BDF2" begin
    symmetric = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                            Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                                   faceGradient = Oblique.Corrected(),
                                                   velocityCorrection = Oblique.SymmetryPreserving(),
                                                   gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function symmetricRun(exec)
      g = pisoTree()
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      for side in (:left, :right, :bottom)
        Oblique.setBC!(g, side, Oblique.NoSlipWall())
      end
      integ = Oblique.init(symmetric, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      return pisoSteps!(integ, 10)
    end
    s, t = symmetricRun(serial), symmetricRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
    @test s.data.cache.flux == t.data.cache.flux
  end
  # The step by the faces' sum of the normal speed: a reduction by minimum.
  @testset "refined tree, the faces' Courant measure" begin
    faced = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01),
                        Oblique.PressureVelocityFV(convection = Oblique.Central(),
                                               velocityCorrection = Oblique.SymmetryPreserving(),
                                               courant = Oblique.FaceCourant(),
                                               gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function facedRun(exec)
      g = pisoTree()
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      for side in (:left, :right, :bottom)
        Oblique.setBC!(g, side, Oblique.NoSlipWall())
      end
      integ = Oblique.init(faced, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0, maxStep = 0.05))
      fill!(integ.U, 0.0)
      return pisoSteps!(integ, 10)
    end
    s, t = facedRun(serial), facedRun(threaded)
    @test all(isfinite, s.U)
    @test s.t == t.t
    @test s.U == t.U
  end
  # A subgrid model's eddy viscosity, its faces' coefficients and the stress's
  # transposed part, with a dye it diffuses, under BDF2 and the default solvers;
  # and the dynamic model's filtered coefficient.
  @testset "refined tree, a subgrid model and a dye, BDF2: $(nameof(typeof(sgs)))" for sgs in
      (Oblique.WALE(), Oblique.DynamicSmagorinsky(), Oblique.DynamicSmagorinsky(average = Oblique.LagrangianAverage()))
    les = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                     subgrid = sgs, passiveScalars = 1,
                                                     diffusivity = 1e-3),
                      Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                             faceGradient = Oblique.Corrected(),
                                             gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function lesRun(exec)
      g = pisoTree()
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      for side in (:left, :right, :bottom)
        Oblique.setBC!(g, side, Oblique.NoSlipWall())
      end
      integ = Oblique.init(les, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      integ.U[:, 4] .= [Oblique.cellCentroid(g, c)[1] < 0.5 for c = 1:g.nCells]
      return pisoSteps!(integ, 10)
    end
    s, t = lesRun(serial), lesRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
    @test s.data.cache.flux == t.data.cache.flux
    @test s.data.cache.viscosity == t.data.cache.viscosity
  end
  # The k-equation's subgrid energy: its production in the scalar's explicit
  # part, its dissipation on the operator's diagonal, its floor.
  @testset "refined tree, the k-equation and a dye, BDF2: $(nameof(typeof(sgs)))" for sgs in
      (Oblique.KEquation(), Oblique.DynamicKEquation())
    kp = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                    subgrid = sgs, passiveScalars = 1,
                                                    diffusivity = 1e-3),
                     Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                            faceGradient = Oblique.Corrected(),
                                            gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function kRun(exec)
      g = pisoTree()
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      for side in (:left, :right, :bottom)
        Oblique.setBC!(g, side, Oblique.NoSlipWall())
      end
      integ = Oblique.init(kp, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      integ.U[:, 4] .= [Oblique.cellCentroid(g, c)[1] < 0.5 for c = 1:g.nCells]
      integ.U[:, 5] .= 1.0e-2
      return pisoSteps!(integ, 10)
    end
    s, t = kRun(serial), kRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
  end
  # A 1D limiter's face values from the upwind cell's gradient, the momentum's
  # and a dye's, the cells beside the walls fitted again with their ghosts.
  @testset "$name, a 1D limiter from the upwind gradient and a dye, BDF2" for (name, gridOf) in
      (("refined tree", pisoTree), ("skewed unstructured", () -> skewedSquare(16)))
    upwindVanLeer = Oblique.LinearUpwind(Oblique.VanLeer(ratio = Oblique.UpwindGradient()))
    limited = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                         passiveScalars = 1, diffusivity = 1e-3),
                          Oblique.PressureVelocityFV(convection = upwindVanLeer, scalarConvection = upwindVanLeer,
                                                 faceGradient = Oblique.Corrected(),
                                                 gradient = Oblique.LeastSquares(Oblique.FaceNeighbours())))
    function limitedRun(exec)
      g = gridOf()
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      for side in (:left, :right, :bottom)
        Oblique.setBC!(g, side, Oblique.NoSlipWall())
      end
      integ = Oblique.init(limited, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      integ.U[:, 4] .= [Oblique.cellCentroid(g, c)[1] < 0.5 for c = 1:g.nCells]
      return pisoSteps!(integ, 10)
    end
    s, t = limitedRun(serial), limitedRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
    @test s.data.cache.flux == t.data.cache.flux
  end
  # Linear upwind's gradient bounded direction by direction at the faces'
  # centroids, the momentum's and a dye's.
  @testset "$name, a gradient bounded by direction at the faces and a dye, BDF2" for (name, gridOf) in
      (("refined tree", pisoTree), ("skewed unstructured", () -> skewedSquare(16)))
    bounded = Oblique.LinearUpwind(Oblique.MultiDirectional(Oblique.BarthJespersen(points = Oblique.FaceCentroids())))
    limited = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                         passiveScalars = 1, diffusivity = 1e-3),
                          Oblique.PressureVelocityFV(convection = bounded, scalarConvection = bounded,
                                                 faceGradient = Oblique.Corrected(),
                                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function boundedRun(exec)
      g = gridOf()
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      for side in (:left, :right, :bottom)
        Oblique.setBC!(g, side, Oblique.NoSlipWall())
      end
      integ = Oblique.init(limited, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      integ.U[:, 4] .= [Oblique.cellCentroid(g, c)[1] < 0.5 for c = 1:g.nCells]
      return pisoSteps!(integ, 10)
    end
    s, t = boundedRun(serial), boundedRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
    @test s.data.cache.flux == t.data.cache.flux
  end
  # A dye entering a channel through a profiled inflow, the momentum's and the
  # dye's gradients bounded by Venkatakrishnan's limiter at the faces'
  # centroids within a widened range.
  @testset "$name, Venkatakrishnan's bound at the faces, widened, and a dye entering" for (name, gridOf) in
      (("refined tree", pisoTree), ("skewed unstructured", () -> skewedSquare(16)))
    bounded = Oblique.LinearUpwind(Oblique.Venkatakrishnan(0.3; points = Oblique.FaceCentroids(), coefficient = 0.5))
    limited = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                         passiveScalars = 1, diffusivity = 1e-3),
                          Oblique.PressureVelocityFV(convection = bounded, scalarConvection = bounded,
                                                 faceGradient = Oblique.Corrected(),
                                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function enteringRun(exec)
      g = gridOf()
      Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = x -> (4 * x[2] * (1 - x[2]), 0.0), Z = [1.0]))
      Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
      for side in (:top, :bottom)
        Oblique.setBC!(g, side, Oblique.NoSlipWall())
      end
      integ = Oblique.init(limited, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      return pisoSteps!(integ, 10)
    end
    s, t = enteringRun(serial), enteringRun(threaded)
    @test all(isfinite, s.U)
    @test maximum(s.U[:, 4]) > 0.5
    @test s.U == t.U
    @test s.data.cache.flux == t.data.cache.flux
  end
end

@asfunction @testset "a threaded PISO run reproduces serial with scalars, a regrid, a body, imported meshes and ranks" begin
  @testset "a regridding tree, BDF2" begin
    ad = Oblique.Adaptation(criterion = Oblique.LohnerCriterion(st -> view(st.V, :, 1); epsilon = 0.01),
                        minLevel = 3, maxLevel = 5, refineAbove = 0.2, coarsenBelow = 0.05,
                        interval = 2)
    flat() = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 5)
    s = pisoSteps!(pisoCavity(flat(), serial; scheme = pisoBDF2, callbacks = (Oblique.Regrid(ad),)), 10)
    t = pisoSteps!(pisoCavity(flat(), threaded; scheme = pisoBDF2, callbacks = (Oblique.Regrid(ad),)), 10)
    @test s.grid.nInteriorCells != 4^4
    @test s.U == t.U
    @test s.data.cache.flux == t.data.cache.flux
  end

  # A dye under BDF2, the scalars' operators, explicit part and previous level.
  @testset "a dye, BDF2" begin
    dye = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                     passiveScalars = 1, diffusivity = 0.01),
                      pisoCavityProblem.space)
    function dyeRun(exec)
      g = pisoTree()
      Oblique.setBC!(g, :top, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      for s in (:left, :right, :bottom)
        Oblique.setBC!(g, s, Oblique.NoSlipWall())
      end
      integ = Oblique.init(dye, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 4] = (x[1] - 0.5)^2 + (x[2] - 0.7)^2 < 0.04 ? 1.0 : 0.0
      end
      return pisoSteps!(integ, 10)
    end
    s, t = dyeRun(serial), dyeRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
  end

  # A dye leaving a channel through a convective outlet under BDF2: its
  # weights, its share of the rows and the faces' values at the new level,
  # with the pressure held and free, whose balance is summed on the host.
  @testset "a convective outlet, BDF2: $(Oblique.holdsPressure(outlet) ? "held" : "free")" for outlet in
      (Oblique.ConvectiveOutlet(pressure = 0.0), Oblique.ConvectiveOutlet())
    dye = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.01,
                                                     passiveScalars = 1, diffusivity = 0.01),
                      pisoCavityProblem.space)
    function outletRun(exec)
      g = pisoTree()
      Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0], Z = [0.0]))
      Oblique.setBC!(g, :right, outlet)
      for s in (:top, :bottom)
        Oblique.setBC!(g, s, Oblique.NoSlipWall())
      end
      integ = Oblique.init(dye, pisoBDF2, g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        integ.U[c, 1] = 1.0
        integ.U[c, 4] = (x[1] - 0.8)^2 + (x[2] - 0.5)^2 < 0.04 ? 1.0 : 0.0
      end
      return pisoSteps!(integ, 10)
    end
    s, t = outletRun(serial), outletRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
    @test s.data.cache.outletValues == t.data.cache.outletValues
  end

  # A heated cavity under BDF2: the body force's face flux and the velocity
  # reconstructed from the faces.
  @testset "a heated cavity, BDF2" begin
    heated = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 2, density = 1.0, viscosity = 0.71,
                                                         passiveScalars = 1, diffusivity = 1.0,
                                                         buoyancy = Oblique.Boussinesq(beta = 1.0, Tref = 0.5,
                                                                                   gravity = [0.0, -7100.0])),
                          Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                                 faceGradient = Oblique.Corrected(),
                                                 velocityCorrection = Oblique.FaceReconstruction(),
                                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function heatedRun(exec)
      g = pisoTree()
      Oblique.setBC!(g, :left, Oblique.NoSlipWall(temperature = 1.0))
      Oblique.setBC!(g, :right, Oblique.NoSlipWall(temperature = 0.0))
      for s in (:top, :bottom)
        Oblique.setBC!(g, s, Oblique.NoSlipWall())
      end
      integ = Oblique.init(heated, pisoBDF2, g; ws = Oblique.Workspace(300 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0, maxStep = 1e-3))
      fill!(integ.U, 0.0)
      for c = 1:g.nCells
        integ.U[c, 4] = 1.0 - Oblique.cellCentroid(g, c)[1]
      end
      return pisoSteps!(integ, 10)
    end
    s, t = heatedRun(serial), heatedRun(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
  end

  # A cut cylinder in a channel with a slip body, whose coupling constants and
  # mirror fill are loops of their own.
  @testset "cut cylinder, slip body" begin
    body = Oblique.Sphere([0.7, 1.0], 0.2)
    function cylinder(exec)
      g = Oblique.OctreeGrid([0.0, 0.0], [2.0, 2.0]; level = 5, maxLevel = 6,
                         refine = (x, l) -> abs(Oblique.signedDistance(body, x, 0.0)) < 0.25)
      Oblique.embedBoundary!(g, body; names = :body, redistribute = false)
      Oblique.setBC!(g, :left, Oblique.VelocityInlet(velocity = [1.0, 0.0]))
      Oblique.setBC!(g, :right, Oblique.PressureOutlet(pressure = 0.0))
      for s in (:top, :bottom, :body)
        Oblique.setBC!(g, s, Oblique.SlipWall())
      end
      integ = Oblique.init(pisoCavityProblem, Oblique.PISO(), g; ws = Oblique.Workspace(200 * g.nCells),
                       exec = exec, control = Oblique.StepControl(cfl = 1.0))
      for c = 1:g.nCells
        integ.U[c, 1], integ.U[c, 2], integ.U[c, 3] = 1.0, 0.0, 0.0
      end
      return pisoSteps!(integ, 10)
    end
    s, t = cylinder(serial), cylinder(threaded)
    @test all(isfinite, s.U)
    @test s.U == t.U
    @test s.data.cache.flux == t.data.cache.flux
  end

  # Meshes OpenFOAM made: its cavity, and a vortex on polyhedra cyclic on
  # every side, with the corrected face gradient's non-orthogonal passes.
  @testset "meshes OpenFOAM made" begin
    function foamCavity(exec)
      g = Oblique.readPolyMesh(foamFixture("cavity2D"))
      Oblique.setBC!(g, :movingWall, Oblique.NoSlipWall(velocity = [1.0, 0.0]))
      Oblique.setBC!(g, :fixedWalls, Oblique.NoSlipWall())
      integ = Oblique.init(pisoCavityProblem, Oblique.PISO(), g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      return pisoSteps!(integ, 10)
    end
    problem3 = Oblique.Problem(Oblique.IncompressibleNavierStokes(dim = 3, density = 1.0, viscosity = 0.01),
                           Oblique.PressureVelocityFV(convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
                                                  faceGradient = Oblique.Corrected(),
                                                  gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))
    function foamVortex(exec)
      g = Oblique.readPolyMesh(foamFixture("cyclicCube4"))
      integ = Oblique.init(problem3, Oblique.PISO(), g; ws = Oblique.Workspace(200 * g.nCells), exec = exec,
                       control = Oblique.StepControl(cfl = 1.0))
      fill!(integ.U, 0.0)
      for c = 1:g.nCells
        x = 2pi .* Oblique.cellCentroid(g, c)
        integ.U[c, 1] =  sin(x[1]) * cos(x[2])
        integ.U[c, 2] = -cos(x[1]) * sin(x[2])
        integ.U[c, 3] =  0.3 * sin(x[1] + x[2])
      end
      return pisoSteps!(integ, 6)
    end
    for (name, f) in (("cavity", foamCavity), ("periodic polyhedra", foamVortex))
      s, t = f(serial), f(threaded)
      @test all(isfinite, s.U)
      @test s.t == t.t
      @test s.U == t.U
      @test s.data.cache.flux == t.data.cache.flux
    end
  end

  # Decomposed and threaded, each rank's loops split across threads, against
  # the undecomposed serial run, with Jacobi at fixed sweeps for both solves.
  jacobi = Oblique.PISO(momentumSolver = Oblique.Jacobi(nSweeps = 30),
                    pressureSolver = Oblique.Jacobi(nSweeps = 200))
  gs  = pisoBox()
  ref = pisoSteps!(pisoCavity(gs, serial; scheme = jacobi), 10)
  for (nR, procs) in ((2, (2, 1)), (4, (2, 2)))
    @testset "$nR ranks, threaded" begin
      dec = Oblique.CartesianDecomposition([16, 16], [0.0, 0.0], [1.0, 1.0]; nRanks = nR,
                                       procs = procs, haloDepth = Oblique.haloDepth(pisoCavityProblem, jacobi))
      grids, world = Oblique.loopbackGrids(dec)
      integs = [pisoCavity(g, threaded; scheme = jacobi) for g in grids]
      Oblique.lockstep(world) do r
        pisoSteps!(integs[r], 10)
      end
      same = true
      for (r, g) in enumerate(grids), c = 1:g.nCells
        Oblique.isOwned(g, c) || continue
        gc = findfirst(k -> Oblique.isOwned(gs, k) && Oblique.globalCellId(gs, k) == Oblique.globalCellId(g, c),
                       1:gs.nCells)
        same &= integs[r].U[c, :] == ref.U[gc, :]
      end
      @test same
      @test all(integ.t == ref.t for integ in integs)
    end
  end
end

# ------------------------------------------------- execution x distribution

@asfunction @testset "threads and ranks are orthogonal" begin
  # The two axes must not know about each other: a rank does not know whether
  # its neighbour is threaded, and a kernel does not know whether the grid is
  # partitioned. So a decomposed THREADED run has to reproduce the undecomposed
  # SERIAL one, which is a stronger statement than either axis alone.
  N, x0, x1 = [12, 12], [0.0, 0.0], [1.0, 0.6]
  tEnd = 6.0e-4

  problem = eulerProblem(2)
  scheme  = Oblique.MUSCLHancock()

  function initU!(g, physics, U)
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
  function walls!(g)
    for (k, gr) in g.boundaryGroup
      gr.boundaryCondition isa Oblique.Zerograd || Oblique.setBC!(g, k, Oblique.SlipWall())
    end
  end
  runOn(g, exec) = testRun(problem, scheme, g; wsCells = 140, exec = exec)

  gs = Oblique.CartesianGrid(N, x0, x1); walls!(gs)
  iS = runOn(gs, serial); initU!(gs, problem.physics, iS.U)
  tS = Oblique.solve!(iS, tEnd)
  ref = Dict{Int64,Vector{Float64}}()
  for c = 1:gs.nCells
    Oblique.isOwned(gs, c) && (ref[Oblique.globalCellId(gs, c)] = iS.U[c, :])
  end

  for (nR, procs) in ((2, (2,1)), (3, (1,3)), (4, (2,2)))
    @testset "$nR ranks, threaded" begin
      dec = Oblique.CartesianDecomposition(N, x0, x1; nRanks = nR, procs = procs,
                                       haloDepth = Oblique.haloDepth(problem, scheme))
      grids, world = Oblique.loopbackGrids(dec)
      foreach(walls!, grids)
      integs = [runOn(g, threaded) for g in grids]
      for (r, g) in enumerate(grids)
        initU!(g, problem.physics, integs[r].U)
      end
      times = zeros(nR)
      Oblique.lockstep(world) do r
        times[r] = Oblique.solve!(integs[r], tEnd)
      end

      worst  = 0.0
      nOwned = 0
      for (r, g) in enumerate(grids), c = 1:g.nCells
        Oblique.isOwned(g, c) || continue
        nOwned += 1
        worst = max(worst, maximum(abs, integs[r].U[c, :] .- ref[Oblique.globalCellId(g, c)]))
      end
      @test nOwned == prod(N)
      @test worst == 0.0
      @test all(t -> t == tS, times)
    end
  end

  # The same on periodic polyhedra OpenFOAM made, cut by its owner of each cell.
  @testset "periodic polyhedra, OpenFOAM's 4 ranks, threaded" begin
    problem3 = eulerProblem(3; reconstruction = Oblique.Venkatakrishnan(0.3))
    function pulse!(g, integ)
      physics = integ.problem.physics
      for c = 1:g.nCells
        x = Oblique.cellCentroid(g, c)
        b = exp(-sum((x[d] - 0.6)^2 for d = 1:3) / 0.04)
        Oblique.setConservedFromPrimitive!(physics, integ.U, c, 1.2 * (1 + 0.5b), [50.0, 20.0, -35.0],
                                       1.0e5 * (1 + b) / (1.2 * (1 + 0.5b) * TEST_GAS.R),
                                       Float64[])
      end
    end
    gg = Oblique.readPolyMesh(foamFixture("cyclicCube8"))
    iS = testRun(problem3, scheme, gg; wsCells = 140)
    pulse!(gg, iS)
    tS  = Oblique.solve!(iS, 2.0e-4)
    ref = Dict(Oblique.domainCellId(gg, c) => iS.U[c, :] for c in Oblique.ownedCells(gg))
    grids, world = Oblique.loopbackUnstructGrids(gg, Oblique.readCellDecomposition(foamFixture("cyclicCube8"));
                                             haloDepth = Oblique.haloDepth(problem3, scheme))
    integs = [testRun(problem3, scheme, g; wsCells = 140, exec = threaded) for g in grids]
    times  = zeros(length(grids))
    Oblique.lockstep(world) do r
      pulse!(grids[r], integs[r])
      times[r] = Oblique.solve!(integs[r], 2.0e-4)
    end
    @test all(==(tS), times)
    @test sum(length(Oblique.ownedCells(g)) for g in grids) == length(ref)
    @test all(integs[r].U[c, :] == ref[Oblique.domainCellId(g, c)]
              for (r, g) in enumerate(grids) for c in Oblique.ownedCells(g))
  end
end

# -------------------------------------------------------------- allocation

@asfunction @testset "no per-cell allocation on either backend" begin
  # The trap: a multi-statement do-block
  # closure need not stack-allocate, and every converted loop is exactly that
  # shape. Serially the closure must cost NOTHING -- these are the same loops
  # in the same order -- and threaded it may cost per CHUNK, which is a
  # per-call cost bounded by CHUNK_MAX and not a per-cell one.
  grid = Oblique.CartesianGrid([96, 96], [0.0, 0.0], [1.0, 1.0])
  nc, nf = grid.nCells, grid.nFaces
  for nm in (:left, :right, :top, :bottom); Oblique.setBC!(grid, nm, Oblique.SlipWall()); end
  problem = eulerProblem(2)
  physics = problem.physics
  nv, np  = Oblique.nVars(physics), Oblique.nPrims(physics)

  for exec in (serial, threaded)
    ws    = Oblique.Workspace(90 * max(nc, nf))
    # A physical state, not noise: the Roe flux below takes a square root of
    # the sound speed and the probe has to reach the arithmetic, not an
    # exception. (That it surfaces as a TaskFailedException under threads
    # rather than as a DomainError is exactly why per-cell failures are
    # recorded and not raised -- see SolverFailure.)
    U     = zeros(nc, nv)
    V     = zeros(nc, np)
    for c = 1:nc
      p = Oblique.cellCentroid(grid, c)
      Oblique.setConservedFromPrimitive!(physics, U, c, 1.0 + 0.3*sin(6.0*p[1]),
                                        Oblique.SmallVec(70.0*sin(3.0*p[2]), -40.0*cos(2.0*p[1])),
                                        300.0 + 40.0*cos(4.0*p[2]), Oblique.SmallVec())
    end
    slope = zeros(nc, nv, 2)
    UfL   = zeros(nf, nv); UfR = zeros(nf, nv); Ff = zeros(nf, nv)
    F     = zeros(nc, nv)
    Gbuf  = zeros(nc, 2)
    Ucol  = view(U, :, 1)
    Oblique.updatePrimitives!(physics, U, V, Oblique.allMask, exec)
    Oblique.reconstruct1st!(UfL, UfR, grid, U, physics, exec)
    VfL = zeros(nf, np); Oblique.updatePrimitives!(physics, UfL, VfL, Oblique.allMask, exec)

    # Serially these are the loops they replace, so the pure ones must cost
    # exactly nothing and the three that need scratch must cost their ONE
    # buffer per call -- 208 bytes for the gradient's stencil list, 512 for
    # four of them, 192 for the Roe flux's pair.
    #
    # Threaded the cost is per CHUNK and per THREAD, a task plus that same
    # small buffer, and neither scales with the mesh. The bound below is that
    # model with room to spare: on this grid one boxed word per cell would be
    # 16 x 9604 = 154 kB, and per cell per variable 614 kB, so a reintroduced
    # per-cell allocation blows it rather than creeping under it.
    scratch(n) = exec === serial ? n : 200_000
    cap        = exec === serial ? 1 : 200_000

    @test allocOf(() -> Oblique.reconstruct1st!(UfL, UfR, grid, U, physics, exec))          < cap
    @test allocOf(() -> Oblique.reconstructFaces!(UfL, UfR, grid, slope, U, physics, exec,
                                              problem.space.boundary)) < cap
    @test allocOf(() -> Oblique.fluxFaceToCell!(F, grid, Ff, exec))                          < cap
    @test allocOf(() -> Oblique.getTimeStep(physics, U, V, Oblique.gridView(grid, exec), Oblique.ownedMask(grid), 0.2,
                                        exec))                                          < cap
    LS = Oblique.LeastSquares(Oblique.WideNeighbours())
    @test allocOf(() -> Oblique.grad!(Gbuf, LS, grid, Ucol, exec))               < scratch(1_000)
    @test allocOf(() -> Oblique.grad!(Gbuf, Oblique.GreenGauss(), grid, Ucol, exec)) < scratch(1)
    @test allocOf(() -> Oblique.buildSlopes!(problem.space.reconstruction, slope, grid, U, V, problem,
                                         ws, exec))                              < scratch(2_000)
    @test allocOf(() -> Oblique.faceFlux!(Ff, grid, UfL, UfR, 0.0, problem, 1.0e-6, exec)) < scratch(1_000)
  end
end

@asfunction @testset "a threaded run's restart continues serially" begin
  # A restart file names its equation by what it computes and not by the
  # backend that ran it, so a threaded run's file is read by a serial run, and
  # the continuation is the uninterrupted serial run bit for bit.
  function blastCase(exec; callbacks = ())
    g = Oblique.CartesianGrid([16, 12], [0.0, 0.0], [1.0, 1.0])
    for k in keys(g.boundaryGroup); Oblique.setBC!(g, k, Oblique.SlipWall()); end
    integ = testRun(eulerProblem(2), Oblique.MUSCLHancock(), g; exec = exec,
                    callbacks = callbacks)
    L, th = Oblique.layout(integ.physics), TEST_GAS
    fill!(integ.U, 0.0)
    for c = 1:g.nCells
      x   = Oblique.cellCentroid(g, c)
      hot = (x[1] - 0.5)^2 + (x[2] - 0.5)^2 < 0.04
      rho = hot ? 1.0 : 0.125
      integ.U[c, L.irho]   = rho
      integ.U[c, L.irhoEt] = rho * th.Cv * (hot ? 1.0e6 : 1.0e5) / (rho * th.R)
    end
    Oblique.sync!(integ)
    return g, integ
  end
  tEnd = 4.0e-4

  gS, iS = blastCase(serial)
  tS = Oblique.solve!(iS, tEnd)

  mktempdir() do dir
    gT, iT = blastCase(threaded; callbacks = (Oblique.Restart(dir),))
    Oblique.solve!(iT, tEnd / 2)
    n = Oblique.latestRestartStep(dir)
    @test n > 0

    gC, iC = blastCase(serial)
    Oblique.readRestart!(iC, dir, n)
    tC = Oblique.solve!(iC, tEnd)
    @test tC === tS
    @test all(iC.U[c, v] === iS.U[c, v] for c = 1:gS.nCells if Oblique.isOwned(gS, c)
              for v in axes(iS.U, 2))
  end
end

@asfunction @testset "a threaded low-Mach PIMPLE run reproduces serial" begin
  p0  = 101325.0
  gas = Oblique.IdealGas(Cp = 1004.5, gamma = 1.4)
  phys = Oblique.LowMachNavierStokes(
           dim = 2, thermo = gas, referencePressure = p0,
           transport = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.71))
  sp   = Oblique.PressureVelocityFV(
           convection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
           scalarConvection = Oblique.LinearUpwind(Oblique.BarthJespersen()),
           gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
           faceGradient = Oblique.Corrected())
  for cont in (Oblique.MassFluxContinuity(), Oblique.DilatationContinuity())
    sc = Oblique.PIMPLE(
           momentumSolver = Oblique.Jacobi(nSweeps = 20),
           pressureSolver = Oblique.Jacobi(nSweeps = 80),
           timeDerivative = Oblique.BDF2(),
           continuity = cont, outerCorrectors = 2, correctors = 2)
    runs = map((serial, threaded)) do exec
      g = Oblique.CartesianGrid([12, 8], [0.0, 0.0], [1.0, 0.5])
      Oblique.setBC!(g, :left,   Oblique.VelocityInlet(velocity = [1.0, 0.0], temperature = 300.0))
      Oblique.setBC!(g, :right,  Oblique.PressureOutlet(pressure = 0.0))
      Oblique.setBC!(g, :bottom, Oblique.NoSlipWall(temperature = 600.0))
      Oblique.setBC!(g, :top,    Oblique.NoSlipWall(temperature = 600.0))
      integ = Oblique.init(Oblique.Problem(phys, sp), sc, g; exec = exec,
                           ws = Oblique.Workspace(400_000),
                           control = Oblique.StepControl(cfl = 0.4, maxStep = 0.02))
      L = Oblique.layout(phys)
      for c = 1 : g.nCells
        integ.U[c, 1] = 1.0; integ.U[c, 2] = 0.0; integ.U[c, L.iP] = 0.0
        integ.U[c, L.ih] = Oblique.enthalpy(gas; T = 300.0)
      end
      Oblique.sync!(integ)
      for _ = 1 : 4
        Oblique.step!(integ)
      end
      Oblique.sync!(integ)
      integ
    end
    @test all(isfinite, runs[1].U)
    @test runs[1].U == runs[2].U
    @test runs[1].V == runs[2].V
    @test Oblique.thermodynamicPressure(runs[1]) === Oblique.thermodynamicPressure(runs[2])
  end
end

@asfunction @testset "threaded field evaluation reproduces serial" begin
  mech = Oblique.readCantera(LI_MECHANISM)
  gas  = Oblique.IdealGasMixture(mech)
  tr   = Oblique.NewtonianFluid(law = Oblique.Sutherland(), Pr = 0.72,
                                subgrid = Oblique.Smagorinsky())
  phys = Oblique.NavierStokes(dim = 2, thermo = gas, transport = tr)
  sp   = Oblique.FiniteVolume(flux = Oblique.RoeFlux(),
                              reconstruction = Oblique.BarthJespersen(),
                              gradient = Oblique.LeastSquares(Oblique.WideNeighbours()),
                              faceGradient = Oblique.Corrected())
  L = Oblique.layout(phys)
  Ybase = Oblique.composition(mech; Y = ["H2" => 0.02, "O2" => 0.20, "OH" => 0.01, "H2O" => 0.05,
                                         "N2" => 0.72])
  kOH = Oblique.speciesIndex(mech, "OH")
  kN2 = Oblique.speciesIndex(mech, "N2")
  fs = Oblique.Field[
    Oblique.DensityField(),
    Oblique.VelocityField(),
    Oblique.PressureField(),
    Oblique.TemperatureField(),
    Oblique.MassFractionField(mech, "OH"),
    Oblique.MachField(),
    Oblique.ConservedField(2),
    Oblique.PrimitiveField(L.iP),
    Oblique.EddyViscosityField(),
    Oblique.CellField("KE", (u, v) -> v[L.iu2] / 2),
    Oblique.CellField("Momentum", (u, v) -> SV(u[2], u[3]); width = 2),
    Oblique.GradientField(Oblique.VelocityField()),
    Oblique.VorticityField(),
    Oblique.QCriterionField(),
    Oblique.DilatationField(),
  ]
  runs = map((serial, threaded)) do exec
    g = Oblique.CartesianGrid([24, 20], [0.0, 0.0], [1.0, 0.8])
    for s in (:left, :right, :bottom, :top)
      Oblique.setBC!(g, s, Oblique.SlipWall())
    end
    avg = Oblique.RunningAverage(
            [Oblique.DensityField(), Oblique.VelocityField(), Oblique.GradientField(Oblique.TemperatureField())];
            products = [(Oblique.VelocityField(), Oblique.VelocityField()),
                        (Oblique.DensityField(), Oblique.VelocityField())])
    integ = Oblique.init(Oblique.Problem(phys, sp), Oblique.EulerExplicit(), g;
                         ws = Oblique.Workspace(400 * max(g.nCells, g.nFaces)), exec = exec,
                         control = Oblique.StepControl(cfl = 0.2), callbacks = (avg,))
    for c = 1 : g.nCells
      x = Oblique.cellCentroid(g, c)
      rho = 1.1 + 0.15 * sin(2pi * x[1]) * cos(pi * x[2])
      Y = copy(Ybase)
      dY = 0.005 * (x[1] + 0.5 * x[2])
      Y[kOH] += dY; Y[kN2] -= dY
      Oblique.setConservedFromPrimitive!(phys, integ.U, c, rho, [120.0 + 30.0 * x[1], -40.0 + 25.0 * x[2]],
                                         900.0 + 150.0 * cos(pi * x[1]), Y)
    end
    Oblique.sync!(integ)
    for _ = 1 : 3; Oblique.step!(integ); end
    Oblique.sync!(integ)
    vals = Any[Oblique.evaluateField(integ, f) for f in fs]
    push!(vals, Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.VelocityField())))
    push!(vals, Oblique.evaluateField(integ, Oblique.RMSField(avg, Oblique.VelocityField())))
    push!(vals, Oblique.evaluateField(integ, Oblique.CovarianceField(avg, Oblique.VelocityField(), Oblique.VelocityField())))
    push!(vals, Oblique.evaluateField(integ, Oblique.ProductMeanField(avg, Oblique.VelocityField(), Oblique.VelocityField())))
    push!(vals, Oblique.evaluateField(integ, Oblique.FavreMeanField(avg, Oblique.VelocityField())))
    push!(vals, Oblique.evaluateField(integ, Oblique.GradientField(Oblique.MeanField(avg, Oblique.VelocityField()))))
    push!(vals, Oblique.evaluateField(integ, Oblique.MeanField(avg, Oblique.GradientField(Oblique.TemperatureField()))))
    vals
  end
  for (sv, tv) in zip(runs[1], runs[2])
    @test tv == sv
  end
end
