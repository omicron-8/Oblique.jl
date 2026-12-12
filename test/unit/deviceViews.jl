# The device/host split: the mesh, the solution array type, the device set's
# storage, and kernel admissibility under CheckedExec.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
# The mesh.
#
# A grid is a domain around an immutable mesh. Every device accessor is written
# once, for the mesh, and the domain's method is a generated forward; a device
# copy is the same mesh type over other containers. So what is held here is
# that the mesh over isbits containers is isbits and gives every accessor the
# same bits, that the copy a backend makes gives the same bits on every kind of
# mesh, and that neither the domain nor the mesh allocates to answer. That a
# regrid replaces the mesh and keeps the domain is in octree.jl, beside the
# regrid.
#
# The isbits stand-ins keep their shape in a field and only a capacity in the
# type. Several fields share one container parameter at different lengths --
# the three stencil tables, a 'CSRList''s two halves, the boundary patches --
# and a length in the type would make them different types. Padded flat and
# column-major, so 'a[k]' fills them in the order 'getindex' reads them back.
struct TinyMat{N} <: AbstractMatrix{Int64}
  n :: Int64
  m :: Int64
  d :: NTuple{N, Int64}
end
Base.size(a::TinyMat) = (a.n, a.m)
Base.getindex(a::TinyMat, i::Int, j::Int) = a.d[i + (j - 1) * a.n]
TinyMat{N}(a::AbstractMatrix) where {N} =
  TinyMat{N}(size(a,1), size(a,2), tinyTuple(Int64, a, Val(N)))

struct TinyMatF{N} <: AbstractMatrix{Float64}
  n :: Int64
  m :: Int64
  d :: NTuple{N, Float64}
end
Base.size(a::TinyMatF) = (a.n, a.m)
Base.getindex(a::TinyMatF, i::Int, j::Int) = a.d[i + (j - 1) * a.n]
TinyMatF{N}(a::AbstractMatrix) where {N} =
  TinyMatF{N}(size(a,1), size(a,2), tinyTuple(Float64, a, Val(N)))

struct TinyVec{N} <: AbstractVector{Int64}
  n :: Int64
  d :: NTuple{N, Int64}
end
Base.size(a::TinyVec) = (a.n,)
Base.getindex(a::TinyVec, i::Int) = a.d[i]
TinyVec{N}(a::AbstractVector) where {N} = TinyVec{N}(length(a), tinyTuple(Int64, a, Val(N)))

struct TinyVecF{N} <: AbstractVector{Float64}
  n :: Int64
  d :: NTuple{N, Float64}
end
Base.size(a::TinyVecF) = (a.n,)
Base.getindex(a::TinyVecF, i::Int) = a.d[i]
TinyVecF{N}(a::AbstractVector) where {N} = TinyVecF{N}(length(a), tinyTuple(Float64, a, Val(N)))

function tinyTuple(T, a, ::Val{N}) where {N}
  length(a) <= N || error("a stand-in of capacity ", N, " cannot hold ", length(a))
  return ntuple(k -> k <= length(a) ? T(a[k]) : zero(T), Val(N))
end

# The same mesh over isbits containers, through the generic rebuild a device's
# adaptor uses. 'N' is the capacity of a vector and twice it that of a matrix
# or a connectivity list. The meshes it is used on are tiny, since a large
# capacity costs compile time and says nothing more.
function tinyAdapt(x, n::Val{N}) where {N}
  isbits(x) && return x
  x isa Vector{<:Union{Oblique.CellType,Bool,Int8}} && return Oblique.SmallVec(x)
  x isa AbstractVector{<:Integer}  && return TinyVec{N}(x)
  x isa AbstractVector{Float64}    && return TinyVecF{N}(x)
  x isa AbstractMatrix{Int64}      && return TinyMat{2N}(x)
  x isa AbstractMatrix{Float64}    && return TinyMatF{2N}(x)
  x isa Oblique.CSRList && return Oblique.CSRList(TinyVec{2N}(x.offset), TinyVec{2N}(x.value))
  x isa Tuple && return map(y -> tinyAdapt(y, n), x)
  return Oblique.rebuildAdapted(y -> tinyAdapt(y, n), x)
end

# Every device accessor, over every cell and every face, asked of both and
# required to answer with the SAME BITS -- '===' on the scalars and on the
# tuples cellFace/cellFaceGeom return, elementwise on the SmallVecs.
#
# One gate function for all three grid types. The accessors that are not
# universal are guarded by 'hasmethod' rather than by a flag the caller passes:
# 'faceExtent' and 'faceDirection' describe an axis-aligned box face and so
# exist for the Cartesian and octree meshes but not for an unstructured one,
# and 'cellSize' is the octree's alone. Asking the method table means a new
# grid type is covered by writing nothing here. The table is asked about the
# MESH: a domain forwards every accessor to its mesh whether the mesh answers
# or not.
function sameAnswers(g, v)
  vecEq(a, b) = length(a) == length(b) && all(i -> a[i] === b[i], eachindex(a))
  M = typeof(Oblique.gridView(g))
  hasExtent = hasmethod(Oblique.faceExtent,    (M, Int))
  hasDir    = hasmethod(Oblique.faceDirection, (M, Int))
  hasSize   = hasmethod(Oblique.cellSize,      (M, Int))
  # 'stencil!' is the buffer-filling form 'grad' calls per cell; it is checked
  # beside 'stencil', against a buffer wide enough for the largest
  # neighbourhood on this mesh.
  nBuf = maximum(Oblique.maxStencilSize(g, k) for k in Oblique.STENCIL_KINDS)
  bufG = zeros(Int, nBuf)
  bufV = zeros(Int, nBuf)
  for c = 1:g.nCells
    Oblique.cellVolume(g,c)        === Oblique.cellVolume(v,c)        || return "cellVolume $c"
    vecEq(Oblique.cellCentroid(g,c),   Oblique.cellCentroid(v,c))     || return "cellCentroid $c"
    vecEq(Oblique.valueLocation(g,c),  Oblique.valueLocation(v,c))    || return "valueLocation $c"
    Oblique.cellVolumeUncut(g,c)   === Oblique.cellVolumeUncut(v,c)   || return "cellVolumeUncut $c"
    Oblique.isOwned(g,c)           === Oblique.isOwned(v,c)           || return "isOwned $c"
    Oblique.isGhost(g,c)           === Oblique.isGhost(v,c)           || return "isGhost $c"
    Oblique.isNotGhost(g,c)        === Oblique.isNotGhost(v,c)        || return "isNotGhost $c"
    Oblique.cellHasBoundary(g,c)   === Oblique.cellHasBoundary(v,c)   || return "cellHasBoundary $c"
    Oblique.cellNeedsGradient(g,c) === Oblique.cellNeedsGradient(v,c) || return "cellNeedsGradient $c"
    Oblique.periodicImage(g,c)     === Oblique.periodicImage(v,c)     || return "periodicImage $c"
    Oblique.hasRealState(g,c)      === Oblique.hasRealState(v,c)      || return "hasRealState $c"
    Oblique.isCutCell(g,c)         === Oblique.isCutCell(v,c)         || return "isCutCell $c"
    Oblique.nCellVerts(g,c)        === Oblique.nCellVerts(v,c)        || return "nCellVerts $c"
    for i = 1:Oblique.nCellVerts(g,c)
      vecEq(Oblique.cellVertex(g,c,i), Oblique.cellVertex(v,c,i))     || return "cellVertex $c $i"
    end
    Oblique.nCellFaces(g,c)        === Oblique.nCellFaces(v,c)        || return "nCellFaces $c"
    for i = 1:Oblique.nCellFaces(g,c)
      Oblique.cellFace(g,c,i)      === Oblique.cellFace(v,c,i)        || return "cellFace $c $i"
      Oblique.cellFaceGeom(g,c,i)  === Oblique.cellFaceGeom(v,c,i)    || return "cellFaceGeom $c $i"
    end
    hasSize && (vecEq(Oblique.cellSize(g,c), Oblique.cellSize(v,c))  || return "cellSize $c")
    # A stencil is only asked for where one exists: a ghost cell's would reach
    # outside the grid, which the accessor rightly refuses on both.
    if Oblique.isOwned(g, c)
      for k in Oblique.STENCIL_KINDS
        vecEq(Oblique.stencil(g,c,k), Oblique.stencil(v,c,k))         || return "stencil $c"
        nG = Oblique.stencil!(bufG, g, c, k)
        nV = Oblique.stencil!(bufV, v, c, k)
        nG === nV && bufG == bufV                             || return "stencil! $c"
      end
    end
  end
  for f = 1:g.nFaces
    Oblique.faceArea(g,f)      === Oblique.faceArea(v,f)      || return "faceArea $f"
    Oblique.faceAreaUncut(g,f) === Oblique.faceAreaUncut(v,f) || return "faceAreaUncut $f"
    Oblique.faceDistance(g,f)  === Oblique.faceDistance(v,f)  || return "faceDistance $f"
    Oblique.LCell(g,f)         === Oblique.LCell(v,f)         || return "LCell $f"
    Oblique.RCell(g,f)         === Oblique.RCell(v,f)         || return "RCell $f"
    Oblique.isWallFace(g,f)    === Oblique.isWallFace(v,f)    || return "isWallFace $f"
    vecEq(Oblique.faceCentroid(g,f), Oblique.faceCentroid(v,f)) || return "faceCentroid $f"
    vecEq(Oblique.faceNormal(g,f),   Oblique.faceNormal(v,f))   || return "faceNormal $f"
    hasDir && (Oblique.faceDirection(g,f) === Oblique.faceDirection(v,f) ||
               return "faceDirection $f")
    hasExtent && (vecEq(Oblique.faceExtent(g,f), Oblique.faceExtent(v,f)) ||
                  return "faceExtent $f")
  end
  dxg = zeros(g.nCells); dxv = zeros(g.nCells)
  Oblique.deltaX!(g, dxg); Oblique.deltaX!(v, dxv)
  dxg == dxv || return "deltaX!"
  return ""
end

# Every accessor a loop calls, over every cell and face, folded into one number
# so that nothing is optimised away. The stencil kinds are spelled out, since a
# loop over the tuple of kinds would dispatch at run time.
function accessorSum(x, nc, nf, buf)
  s = 0.0
  for c = 1:nc
    s += Oblique.cellVolume(x, c) + Oblique.cellVolumeUncut(x, c) +
         Oblique.cellCentroid(x, c)[1] + Oblique.valueLocation(x, c)[1] +
         Oblique.periodicImage(x, c) + Oblique.isOwned(x, c) + Oblique.isGhost(x, c) +
         Oblique.hasRealState(x, c) + Oblique.isCutCell(x, c) + Oblique.cellHasBoundary(x, c) +
         Oblique.cellNeedsGradient(x, c)
    for i = 1:Oblique.nCellVerts(x, c)
      s += Oblique.cellVertex(x, c, i)[1]
    end
    for i = 1:Oblique.nCellFaces(x, c)
      nb, a, d = Oblique.cellFaceGeom(x, c, i)
      f, sgn   = Oblique.cellFace(x, c, i)
      s += f * sgn + nb + a + d
    end
    if Oblique.isOwned(x, c)
      s += sum(Oblique.stencil(x, c, Oblique.FaceNeighbours()))   +
           sum(Oblique.stencil(x, c, Oblique.CornerNeighbours())) +
           sum(Oblique.stencil(x, c, Oblique.WideNeighbours()))   +
           Oblique.stencil!(buf, x, c, Oblique.WideNeighbours())
    end
  end
  for f = 1:nf
    s += Oblique.faceArea(x, f) + Oblique.faceAreaUncut(x, f) + Oblique.faceDistance(x, f) +
         Oblique.LCell(x, f) - Oblique.RCell(x, f) + Oblique.isWallFace(x, f) +
         Oblique.faceCentroid(x, f)[1] + Oblique.faceNormal(x, f)[1]
  end
  return s
end

# What the sum costs through the domain and through its mesh, and whether the
# two agree to the bit. A function of its own, so that what is measured is the
# loop and not a call dispatched at run time.
function accessorAllocations(g)
  m   = Oblique.gridView(g)
  buf = zeros(Int, maximum(Oblique.maxStencilSize(g, k) for k in Oblique.STENCIL_KINDS))
  nc, nf = g.nCells, g.nFaces
  sg = accessorSum(g, nc, nf, buf)
  sm = accessorSum(m, nc, nf, buf)
  ag = @allocated accessorSum(g, nc, nf, buf)
  am = @allocated accessorSum(m, nc, nf, buf)
  return (domain = ag, mesh = am, same = sg === sm)
end

function viewAllocations(g, exec)
  Oblique.gridView(g, exec)
  return @allocated Oblique.gridView(g, exec)
end

# The closures an accessor builds that capture a whole mesh or grid, from its
# typed but unoptimised IR. A host compiler inlines every one of them, so the
# optimised IR shows nothing; a device compiler need not, and a closure it does
# not inline is built in memory, per thread, with everything it captured.
function closuresCapturingMesh(f, argtypes)
  found = String[]
  for (ci, _) in Base.code_typed(f, argtypes; optimize = false)
    for t in ci.ssavaluetypes
      T = Core.Compiler.widenconst(t)
      T isa DataType && T <: Function && fieldcount(T) > 0 || continue
      any(F -> F <: Oblique.Mesh || F <: Oblique.Grid, fieldtypes(T)) &&
        push!(found, string(nameof(f), " builds ", nameof(T)))
    end
  end
  return found
end

# The addresses into the mesh argument an accessor computes at run time, from
# the host's optimised LLVM IR: a getelementptr on the argument, or on a pointer
# derived from it by constant offsets, with a variable index. By then the
# compiler has unrolled every loop of constant length, so what is left is an
# index that depends on the data -- which a device compiler serves by copying
# the whole kernel argument to local memory, per thread.
import InteractiveUtils
function dynamicMeshAddresses(f, argtypes)
  io = IOBuffer()
  InteractiveUtils.code_llvm(io, f, argtypes; optimize = true, debuginfo = :none)
  ir = String(take!(io))
  arg = match(r"%\"grid::[^\"]*\"", ir)
  arg === nothing && return ["no mesh argument named grid"]
  derived = Set{String}([arg.match])
  found = String[]
  for line in split(ir, '
')
    m = match(r"^\s*(%\"[^\"]+\"|%[\w.]+) = getelementptr[^,]*, ptr (%\"[^\"]+\"|%[\w.]+)((?:, [^,]+)*)", line)
    m === nothing && continue
    m.captures[2] in derived || continue
    if any(s -> occursin('%', s), split(m.captures[3], ", ", keepempty = false))
      push!(found, string(nameof(f), ": ", strip(line)))
    else
      push!(derived, m.captures[1])
    end
  end
  return found
end

# The Cartesian face area as it was written before 'pick': the check must see it.
searchedFaceArea(grid, face) = grid.C_faceArea[searchsortedfirst(grid.S_faceSplit, face)]

# A launch rebuilds every struct it captures over the device's containers, so
# the rebuild must cost nothing itself. Measured with an adaptor that changes
# nothing, which leaves only the rebuilding.
keepContainer(x) = x
function rebuildAllocations(m)
  Oblique.rebuildAdapted(keepContainer, m)
  return @allocated Oblique.rebuildAdapted(keepContainer, m)
end

function _meshTests()
@testset "the mesh" begin

  refinedOctree(D; level = 3, maxLevel = 5) =
    Oblique.OctreeGrid(fill(-1.0, D), fill(1.0, D); level, maxLevel,
                   refine = (x, l) -> sum(abs2, x) < 0.36)
  cutOctree(D; level) =
    (g = Oblique.OctreeGrid(fill(-1.0, D), fill(1.0, D); level);
     Oblique.embedBoundary!(g, Oblique.Sphere(fill(0.05, D), 0.4; tag = Int8(1));
                        names = Dict(Int8(1) => :body)); g)

  @testset "what a mesh is, and is not" begin
    for g in (Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0]), smallUnstruct(),
              Oblique.OctreeGrid(zeros(2), ones(2); level = 2))
      m = Oblique.gridView(g)
      @test m === g.mesh
      @test m isa Oblique.Mesh{2}
      @test !ismutable(m)
      # NOT a Grid, deliberately: a mesh that passed for one would be accepted by
      # updateBoundary! and every other host routine and fail one field read later.
      @test !(m isa Oblique.Grid)
      @test g isa Oblique.Domain{2,typeof(m)}
    end
    @test Oblique.UnstructGridView{2} <: Oblique.FaceBasedGridView{2}
    @test Oblique.OctreeGridView{2}   <: Oblique.FaceBasedGridView{2}
    # The CSR accessors are one implementation across the two face-based
    # meshes: exactly one method of each takes the supertype.
    for f in (Oblique.nCellFaces, Oblique.cellFace, Oblique.nCellVerts, Oblique.cellFaceGeom)
      @test any(m -> Base.unwrap_unionall(m.sig).parameters[2] ===
                     Oblique.FaceBasedGridView, methods(f))
    end
    # The host's administration is the domain's and in no mesh.
    for h in (:groupNames, :faceRanges, :bcs, :boundaryGroup, :partition, :recipe,
              :device)
      @test hasfield(Oblique.Domain, h)
      for M in (Oblique.CartesianMesh, Oblique.UnstructMesh, Oblique.OctreeMesh)
        @test !hasfield(M, h)
      end
    end
  end

  @testset "the mesh over device containers is isbits" begin
    # Substitute isbits storage for every container -- a device array, or here a
    # stand-in for one -- and the mesh is isbits, with no method rewritten and no
    # answer moved by a bit. The octree has a body in it, because the cut
    # geometry is the largest part of that mesh and an empty one proves nothing.
    go = Oblique.OctreeGrid([-1.0,-1.0], [1.0,1.0]; level = 2)
    Oblique.embedBoundary!(go, Oblique.Sphere([0.05, 0.02], 0.5; tag = Int8(1));
                       names = Dict(Int8(1) => :body), redistribute = false)
    @test go.nWallFaces > 0
    cases = ((Oblique.CartesianGrid([4], [0.0], [1.3]), Val(64)),
             (Oblique.CartesianGrid([4,4], zeros(2), fill(1.3, 2)), Val(64)),
             (Oblique.CartesianGrid([2,2,2], zeros(3), fill(1.3, 3)), Val(64)),
             (smallUnstruct(2, 2), Val(64)),
             (go, Val(128)))
    for (g, n) in cases
      m = Oblique.gridView(g)
      t = tinyAdapt(m, n)
      @test !isbits(m)                        # Vectors: a host object
      @test isbits(t)                         # the same mesh, device-ready
      @test isbitstype(typeof(t))
      @test Oblique.deviceTransferable(typeof(t))
      @test sameAnswers(g, t) == ""
    end
    @test !isbits(go.mesh.cut)
    @test isbits(tinyAdapt(go.mesh, Val(128)).cut)
  end

  @testset "the device copy answers identically" begin
    # The copy a backend reads, made the way a backend makes it, on the meshes
    # where the arithmetic is least trivial. Its containers are not 'Array's,
    # so an accessor that assumed one would fail here.
    mirror(g) = Oblique.gridView(g, Oblique.bindDevice(Oblique.MirrorExec(), g))

    # A non-cubic box with an offset origin, so that no spacing is shared
    # between axes.
    for g in (Oblique.CartesianGrid([9], [0.0], [1.0]),
              Oblique.CartesianGrid([7,5], [-0.3,0.2], [1.1,2.7]),
              Oblique.CartesianGrid([4,3,5], [-1.0,0.0,0.5], [1.0,2.0,3.5]))
      @test sameAnswers(g, mirror(g)) == ""
    end

    # Periodic, the only source of a non-zero periodicImage.
    gp = Oblique.CartesianGrid([6,6], [0.0,0.0], [1.0,1.0]; periodic = (true, false))
    @test any(c -> Oblique.periodicImage(gp, c) != 0, 1:gp.nCells)   # not vacuous
    @test sameAnswers(gp, mirror(gp)) == ""

    # Blocked, with an island, so that hasBoundary is not just the outer ring.
    markers = fill(:none, 12, 10)
    markers[1,:] .= :wall; markers[end,:] .= :wall
    markers[:,1] .= :wall; markers[:,end] .= :wall
    markers[5:7, 4:6] .= :blob
    gb, _ = Oblique.CartesianGridBlocked([12,10], [0.0,0.0], [1.2,1.0], markers)
    @test any(c -> Oblique.cellHasBoundary(gb, c), 1:gb.nCells)       # nor this
    @test sameAnswers(gb, mirror(gb)) == ""

    # A rank of a decomposition: geometry at a non-zero global offset.
    dec = Oblique.CartesianDecomposition([12,8], [0.0,0.0], [1.0,1.0];
                                     nRanks = 4, haloDepth = 2)
    for r = 0:3
      gd = Oblique.partitionedGrid(dec, r)
      @test sameAnswers(gd, mirror(gd)) == ""
    end

    @test sameAnswers(smallUnstruct(), mirror(smallUnstruct())) == ""
    gu = smallUnstruct()
    grids, _ = Oblique.loopbackUnstructGrids(gu, Oblique.blockPartition(gu, 3); haloDepth = 2)
    for gr in grids
      @test sameAnswers(gr, mirror(gr)) == ""
    end

    # Meshes OpenFOAM made, polyhedra and a periodic one whose copies stand a
    # domain away, and a periodic tree, refined against its paired side.
    for g in (Oblique.readPolyMesh(foamFixture("polyhedra3D")), Oblique.readPolyMesh(foamFixture("cyclicCube4")),
              Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4, periodic = (true, false),
                             refine = (x, l) -> x[1] > 0.7))
      @test sameAnswers(g, mirror(g)) == ""
    end

    # Octrees: uniform, refined (so that nCellFaces > 2D and the split faces
    # are reached), cut (the branch every geometric accessor takes only with a
    # body, and the wall faces, whose normal is not an axis) and decomposed.
    for D = 1:3
      g = Oblique.OctreeGrid(fill(-0.3, D), [0.7 + 0.4d for d = 1:D]; level = D == 3 ? 2 : 3)
      @test sameAnswers(g, mirror(g)) == ""
    end
    for D = 2:3
      gr = refinedOctree(D; level = D == 3 ? 2 : 3, maxLevel = D == 3 ? 4 : 5)
      @test maximum(Oblique.nCellFaces(gr, c) for c = 1:gr.nCells) > 2D   # not vacuous
      @test sameAnswers(gr, mirror(gr)) == ""
      gc = cutOctree(D; level = D == 3 ? 3 : 4)
      @test gc.nWallFaces > 0                                        # nor this
      @test sameAnswers(gc, mirror(gc)) == ""
    end
    gg = Oblique.OctreeGrid([-1.0,-1.0], [1.0,1.0]; level = 4)
    owner = Oblique.siblingAligned(gg, Oblique.mortonPartition(gg, 3))
    for r = 0:2
      gd = Oblique.partitionedOctreeGrid(gg, owner, r; haloDepth = 2)
      @test sameAnswers(gd, mirror(gd)) == ""
    end
  end

  @testset "rebuilding a mesh for a launch allocates nothing" begin
    # 'Adapt.adapt_structure' rebuilds the captured mesh at every launch. The
    # Cartesian mesh has 33 fields, one more than 'map' over a tuple infers,
    # and that rebuild once cost 21 kB and 5.8 us a launch.
    for g in (Oblique.CartesianGrid([6], [0.0], [1.0]),
              Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0]),
              Oblique.CartesianGrid([3,3,3], zeros(3), ones(3)),
              smallUnstruct(), refinedOctree(2), cutOctree(2; level = 4))
      m = Oblique.gridView(g)
      @test Base.return_types(Oblique.rebuildAdapted,
                              (typeof(keepContainer), typeof(m))) == [typeof(m)]
      @test rebuildAllocations(m) == 0
    end
    @test fieldcount(Oblique.CartesianMeshH{2}) > 32          # not vacuous
  end

  @testset "no accessor builds a closure around the mesh" begin
    # A lambda in an accessor captures what it reads, as a loop body does: a
    # device compiler left the Cartesian stencil's lambda uninlined, and while
    # it captured the mesh every cell built a copy of the mesh in local memory.
    accessors = [(Oblique.cellVolume, (Int,)), (Oblique.cellCentroid, (Int,)),
                 (Oblique.valueLocation, (Int,)), (Oblique.cellVertex, (Int, Int)),
                 (Oblique.faceArea, (Int,)), (Oblique.faceCentroid, (Int,)),
                 (Oblique.faceNormal, (Int,)), (Oblique.faceDistance, (Int,)),
                 (Oblique.cellFaceGeom, (Int, Int)), (Oblique.faceFrame, (Int,)),
                 (Oblique.cellVolumeUncut, (Int,)), (Oblique.faceAreaUncut, (Int,)),
                 (Oblique.isCutCell, (Int,)), (Oblique.cellSecondMoment, (Int,)), (Oblique.faceSecondMoment, (Int,))]
    extra = Dict(:cart => [(Oblique.faceExtent, (Int,)), (Oblique.faceDirection, (Int,))],
                 :oct  => [(Oblique.faceExtent, (Int,)), (Oblique.faceDirection, (Int,)),
                           (Oblique.cellSize, (Int,)), (Oblique.cellLowCorner, (Int,))],
                 :un   => [])
    stens = vcat([(Oblique.stencil, (Int, typeof(k))) for k in Oblique.STENCIL_KINDS],
                 [(Oblique.stencil!, (Vector{Int}, Int, typeof(k))) for k in Oblique.STENCIL_KINDS])
    for (tag, g) in ((:cart, Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0])),
                     (:cart, Oblique.CartesianGrid([3,3,3], zeros(3), ones(3))),
                     (:un, smallUnstruct()), (:oct, cutOctree(2; level = 4)))
      M = typeof(Oblique.gridView(g))
      for (f, args) in vcat(accessors, extra[tag], stens)
        sig = f === Oblique.stencil! ? (args[1], M, args[2:end]...) : (M, args...)
        @test isempty(closuresCapturingMesh(f, sig))
      end
    end
    # ...and the check sees one where there is one: this host routine builds a
    # closure around the grid it is given.
    g = Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0])
    @test !isempty(closuresCapturingMesh(Oblique.domainCellId, (typeof(g), Int)))
  end

  @testset "no accessor addresses the mesh at a run-time index" begin
    # A Cartesian face accessor found its direction by a binary search over the
    # split points and then read the areas, spacings and normals at it, and a
    # device compiler copied every face kernel's argument, a kilobyte, to local
    # memory for it. 'pick' reads each element at a constant index instead.
    accessors = [(Oblique.cellVolume, (Int,)), (Oblique.cellCentroid, (Int,)),
                 (Oblique.valueLocation, (Int,)), (Oblique.cellVertex, (Int, Int)),
                 (Oblique.faceArea, (Int,)), (Oblique.faceCentroid, (Int,)),
                 (Oblique.faceNormal, (Int,)), (Oblique.faceDistance, (Int,)),
                 (Oblique.cellFaceGeom, (Int, Int)), (Oblique.faceFrame, (Int,)),
                 (Oblique.cellVolumeUncut, (Int,)), (Oblique.faceAreaUncut, (Int,)),
                 (Oblique.LCell, (Int,)), (Oblique.RCell, (Int,)), (Oblique.cellFace, (Int, Int)),
                 (Oblique.isWallFace, (Int,)), (Oblique.periodicImage, (Int,)),
                 (Oblique.hasRealState, (Int,)), (Oblique.isCutCell, (Int,)), (Oblique.cellSecondMoment, (Int,)), (Oblique.faceSecondMoment, (Int,))]
    boxy  = [(Oblique.faceExtent, (Int,)), (Oblique.faceDirection, (Int,))]
    stens = [(Oblique.stencil, (Int, typeof(k))) for k in Oblique.STENCIL_KINDS]
    for (g, extra) in ((Oblique.CartesianGrid([6], [0.0], [1.0]), boxy),
                       (Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0]), boxy),
                       (Oblique.CartesianGrid([3,3,3], zeros(3), ones(3)), boxy),
                       (smallUnstruct(), []),
                       (cutOctree(2; level = 4), vcat(boxy, [(Oblique.cellSize, (Int,))])))
      M = typeof(Oblique.gridView(g))
      for (f, args) in vcat(accessors, extra, stens)
        @test isempty(dynamicMeshAddresses(f, (M, args...)))
      end
    end

    # The Cartesian direction is counted rather than searched; it is the same
    # answer on every face.
    for g in (Oblique.CartesianGrid([6], [0.0], [1.0]),
              Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0]),
              Oblique.CartesianGrid([3,4,2], zeros(3), ones(3)))
      @test all(f -> Oblique.faceDirection(g, f) == searchsortedfirst(g.S_faceSplit, f),
                1:g.nFaces)
    end
    v = Oblique.SmallVec(10, 20, 30)
    @test [Oblique.pick(v, i) for i = 1:3] == [10, 20, 30]

    # ...and the check sees one where there is one.
    M = typeof(Oblique.gridView(Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0])))
    @test !isempty(dynamicMeshAddresses(searchedFaceArea, (M, Int)))
  end

  @testset "the device copy is converted for a launch once" begin
    # A launch converts every container its kernel captures, and a device array
    # costs host time to convert, so the copy of the mesh is converted when it is
    # made, and a loop captures the converted form. Remade only with the mesh.
    g    = Oblique.CartesianGrid([5,4], [0.0,0.0], [1.0,1.0])
    seen = Any[]
    conv = m -> (push!(seen, m); Oblique.withField(m, :nVerts, -1))
    dev  = Oblique.DeviceMesh(Oblique.MirrorOwner(), Oblique.mirrorAdapt, conv, g)
    @test length(seen) == 1 && seen[1] === dev.stored     # the copy, not the host's
    @test dev.stored !== g.mesh && dev.mesh.nVerts == -1
    @test Oblique.deviceMesh(g, dev) === dev.mesh               # what a loop captures
    Oblique.deviceMesh(g, dev)
    @test length(seen) == 1                                 # ...converted once
    g.mesh = Oblique.withField(g.mesh, :cellType, copy(g.cellType))
    @test Oblique.deviceMesh(g, dev).nVerts == -1
    @test length(seen) == 2 && dev.source === g.mesh        # ...and again for a new mesh
  end

  @testset "the accessors allocate nothing" begin
    # Every accessor a loop calls, through the domain and through the mesh, and
    # the same bits from both. Finding the mesh is free as well, on the host and
    # through a backend's copy, which every hot routine does above its loop.
    for g in (Oblique.CartesianGrid([9,7], [-0.2,0.1], [1.3,0.9]),
              Oblique.CartesianGrid([4,3,5], [-1.0,0.0,0.5], [1.0,2.0,3.5]),
              smallUnstruct(10, 8), refinedOctree(2), cutOctree(2; level = 4))
      a = accessorAllocations(g)
      @test a.domain == 0
      @test a.mesh == 0
      @test a.same
      @test viewAllocations(g, Oblique.SerialExec()) == 0
      @test viewAllocations(g, Oblique.bindDevice(Oblique.MirrorExec(), g)) == 0
    end
  end
end
end

# ---------------------------------------------------------------------------
# The hot path runs against the mesh.
#
# A routine that loops binds 'grid = gridView(hostGrid, exec)' once, above the
# loop, and its body calls the mesh's accessors. The whole suite holds that to
# bit-identity; what is left for a testset of its own is what the binding
# needs. The per-face helpers the loops call ('faceGradient', 'faceConductance'
# and 'faceFrame') take a domain or a mesh and must answer the same bits either
# way. And a loop body that captures the mesh must stay on the stack, which is
# a property of that mesh type and that body, so it is checked per grid type;
# the Cartesian cases are in "No per-cell allocation".
function _hotPathMeshTests()
@testset "the hot path runs against the mesh" begin

  @testset "the per-face helpers take either" begin
    for g in (Oblique.CartesianGrid([9,7], [-0.2,0.1], [1.3,0.9]),
              Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 3, maxLevel = 4,
                             refine = (x,l) -> x[1] + x[2] < 0.7),
              smallUnstruct(5, 4))
      v     = Oblique.gridView(g)
      model = Oblique.ConstantDiffusion(lambda = 2.5, rhoCapacity = 3.0)
      # a gradient field that is not zero, so 'corr' is exercised rather than
      # cancelling; 'grad' itself is one of the routines that hoisted
      G = zeros(g.nCells, 2)
      U = [Oblique.cellCentroid(g, c)[1] * 3.0 - Oblique.cellCentroid(g, c)[2] for c = 1:g.nCells]
      Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), g, U;
               cells = g.needsGradient)
      @test maximum(abs, G) > 0.0                          # not vacuous

      for f = 1:g.nFaces
        @test Oblique.faceConductance(model, g, f) === Oblique.faceConductance(model, v, f)
        fg, fv = Oblique.faceGradient(g, f, G), Oblique.faceGradient(v, f, G)
        @test fg.w === fv.w && fg.corr === fv.corr
        @test Oblique.faceFrame(g, f) === Oblique.faceFrame(v, f)
      end
    end

    # the Cartesian frame is the axis swap: the normal component goes to slot
    # one, and the swap is its own inverse, which the flux's rotation back
    # relies on
    g = Oblique.CartesianGrid([6,5,4], [0.0,0.0,0.0], [1.0,2.0,1.5])
    x = Oblique.SmallVec(10.0, 20.0, 30.0)
    for f = 1:g.nFaces
      fr = Oblique.faceFrame(g, f)
      d  = Oblique.faceDirection(g, f)
      @test fr === Oblique.AxisFrame(d)
      @test Oblique.toFrame(fr, x)[1] === x[d]
      @test Oblique.fromFrame(fr, Oblique.toFrame(fr, x)) === x
    end
  end

  @testset "the hoisted loops still allocate nothing" begin
    # A captured mesh that escapes to the heap would show up here and nowhere
    # else, and it is a different mesh type on each of these. Arguments are built OUTSIDE the measured closure,
    # so that what is measured is the loop and not the call (see the note in
    # "Diffusion on cut cells").
    model = Oblique.ConstantDiffusion(lambda = 2.5, rhoCapacity = 3.0)
    ex    = Oblique.SerialExec()
    for g in (Oblique.OctreeGrid([0.0,0.0], [1.0,1.0]; level = 4, maxLevel = 5,
                             refine = (x,l) -> x[1] + x[2] < 0.7),
              smallUnstruct(10, 8))
      for s in keys(g.boundaryGroup); Oblique.setBC!(g, s, Oblique.Zerograd()); end
      nc, nf = g.nCells, g.nFaces
      U    = rand(nc) .+ 300.0
      L    = zeros(nc)
      G    = zeros(nc, 2)
      msk  = Oblique.notGhostMask(g)
      Ff   = rand(nf, 4)
      Fc   = zeros(nc, 4)
      Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), g, U; cells = g.needsGradient)

      @test allocOf(() -> Oblique.fluxFaceToCell!(Fc, g, Ff)) == 0
      @test allocOf(() -> Oblique.diffusionTerm!(Oblique.Uncorrected(), model, g, L, U,
                                             msk, ex, G)) == 0
      @test allocOf(() -> Oblique.diffusionTerm!(Oblique.Corrected(), model, g, L, U,
                                             msk, ex, G)) == 0
      @test allocOf(() -> Oblique.grad!(G, Oblique.GreenGauss(), g, U;
                                   cells = g.needsGradient)) == 0
      # 'LeastSquares' joined that list when its chunk stopped copying
      # the stencil into a buffer and read it where it is instead -- which is
      # what makes the body admissible in a kernel, and was also 12% of 'grad'.
      @test allocOf(() -> Oblique.grad!(G, Oblique.LeastSquares(Oblique.WideNeighbours()), g, U;
                                    cells = g.needsGradient)) == 0
      # and the answers do not depend on any of that
      @test all(isfinite, L)
    end
  end
end
end

# ---------------------------------------------------------------------------
# What a code review found, and what each fix is now held to.
#
# Every one of these failed before the change it guards. They are grouped here
# rather than scattered because what they have in common is the failure MODE:
# each was a wrong answer that reported success -- a NaN that passed a
# comparison, a cache that could not see what had changed, a state assembled
# from two different times, an arena left corrupt by an exception. None of them
# would have shown up as a crash.
#
# ---------------------------------------------------------------------------
# Boundary conditions that switch on the local characteristics, and the one
# marching scheme no example covers.
#
# What these have in common is that they are all silent when wrong. A boundary
# that reads the entering characteristic where it should read the leaving one
# still produces a smooth, converged, physically plausible field -- at the
# wrong pressure. A scheme that drops half of its source term still runs, still
# conserves, and is merely first order. A wall that is never imposed looks
# exactly like an open boundary that was meant to be there.
#
# KernelAbstractions' CPU backend compiles ordinary Julia, so it
# proves that the loop forms COMPOSE and cannot prove that a body is admissible
# on a device. 'CheckedExec' checks the three properties a device compiler
# requires -- a body captures only what a device can hold, dispatches
# statically, and allocates nothing -- on the solver's OWN closures, by running
# a solve through them. The scalar audit asks where a solution ARRAY is touched
# from the host; this asks whether the bodies that touch it could be compiled.
#
# A struct of containers no file registers with 'launchConverted!'.
struct UnconvertedBox{V}
  v :: V
end

# A top-level function, for the reason given at '@asfunction' in common.jl.
function _kernelAdmissibilityTests()

  admProblem(; dim = 2, reconstruction = Oblique.BarthJespersen(), flux = Oblique.RoeFlux()) =
    Oblique.Problem(Oblique.Euler(dim = dim, thermo = Oblique.IdealGas(Cp = 1000.0, gamma = 1.4)),
                Oblique.FiniteVolume(flux = flux, reconstruction = reconstruction,
                                 gradient = Oblique.LeastSquares(Oblique.WideNeighbours())))

  # The state's float type, which the last testset sets to Float32.
  admFloat = Ref{DataType}(Float64)

  admRun(problem, scheme, g, exec; control = Oblique.StepControl(cfl = 0.3), callbacks = ()) =
    Oblique.init(problem, scheme, g; exec = exec, control = control, callbacks = callbacks,
             ws = Oblique.Workspace(zeros(admFloat[], 200 * max(g.nCells, g.nFaces, 8))))

  function admBlast!(integ, centre, radius)
    L, th = Oblique.layout(integ.physics), integ.physics.thermo
    for c = 1 : integ.grid.nCells
      x   = Oblique.cellCentroid(integ.grid, c)
      hot = sum((x[k]-centre[k])^2 for k in eachindex(centre)) < radius^2
      integ.U[c, L.irho]   = hot ? 1.0 : 0.125
      for k in L.irhou; integ.U[c, k] = 0.0; end
      integ.U[c, L.irhoEt] = th.Cv * (hot ? 1.0e6 : 1.0e5) / th.R
    end
    Oblique.sync!(integ)
    return integ
  end

  function admEuler!(exec, g; scheme = Oblique.MUSCLHancock(), adapt = nothing,
                     centre = (0.5, 0.5), radius = 0.2, dim = 2, flux = Oblique.RoeFlux(),
                     reconstruction = Oblique.BarthJespersen())
    for (k, gr) in g.boundaryGroup
      gr.boundaryCondition isa Oblique.Periodic || Oblique.setBC!(g, k, Oblique.SlipWall())
    end
    integ = admRun(admProblem(dim = dim, flux = flux, reconstruction = reconstruction), scheme, g, exec;
                   callbacks = adapt === nothing ? () : (Oblique.Regrid(adapt),))
    Oblique.solve!(admBlast!(integ, centre, radius), 1.0e-5)
    return exec.report
  end

  # The four open boundaries, which a wall-only case never reaches: each builds
  # a face frame, and three of them carry a velocity and a composition whose
  # length is the physics'.
  function admOpen!(exec, N; dim = 2)
    g = Oblique.CartesianGrid(N, zeros(dim), ones(dim))
    inVel  = [k == 1 ? 100.0 : 0.0 for k = 1:dim]
    outVel = [k == 2 ? 1.0   : 0.0 for k = 1:dim]
    Oblique.setBC!(g, :left, Oblique.Inlet(pressure = 1.0e5, density = 1.0, velocity = inVel))
    Oblique.setBC!(g, :right, Oblique.Outlet(pressure = 1.0e5))
    Oblique.setBC!(g, :top, Oblique.Pressure(pressure = 1.0e5, density = 1.0, velocity = zeros(dim)))
    Oblique.setBC!(g, :bottom, Oblique.TotalPressure(totalPressure = 1.1e5, totalTemperature = 300.0,
                                             velocity = outVel))
    if dim == 3
      Oblique.setBC!(g, :front, Oblique.SlipWall()); Oblique.setBC!(g, :back, Oblique.SlipWall())
    end
    integ = admRun(admProblem(dim = dim), Oblique.MUSCLHancock(), g, exec)
    Oblique.solve!(admBlast!(integ, ntuple(_ -> 0.5, dim), 0.2), 1.0e-6)
    return exec.report
  end

  # Periodic, whose ghost reads another cell's STATE and whose ghost slope
  # reads another cell's SLOPE -- the two loops that used to reach through the
  # paired boundary group. A 1D limiter, so this is also the only admissibility
  # case that builds slopes the 'OneDLimiter' way.
  function admPeriodic!(exec)
    g = Oblique.CartesianGrid([12, 12], [0.0, 0.0], [1.0, 1.0]; periodic = (true, true))
    integ = admRun(admProblem(reconstruction = Oblique.Minmod()), Oblique.MUSCLHancock(), g, exec)
    L, th = Oblique.layout(integ.physics), integ.physics.thermo
    for c = 1 : g.nCells
      x   = Oblique.cellCentroid(g, c)
      rho = 1.2 * (1 + 0.2 * sin(2pi * x[1]) * sin(2pi * x[2]))
      integ.U[c, L.irho]     = rho
      integ.U[c, L.irhou[1]] = rho *  90.0
      integ.U[c, L.irhou[2]] = rho * -40.0
      integ.U[c, L.irhoEt]   = rho * (th.Cv * 1.0e5 / (rho * th.R) +
                                      0.5 * (90.0^2 + 40.0^2))
    end
    Oblique.sync!(integ)
    Oblique.solve!(integ, 1.0e-4)
    return exec.report
  end

  # Diffusion, whose loops below 'advance!' belong to the LINEAR SOLVER: the
  # operator's apply, its boundary rows, and whatever the solver does per row.
  # 'attach!' is a keyword so the same case runs with a MULTI-POINT boundary
  # relation too: 'GhostRelation' carries its arity as a type parameter
  # so that the general form stays isbits and the ghost fill stays a kernel, and
  # this is the only thing that would notice if it stopped.
  function admConstantT!(g)
    for k in keys(g.boundaryGroup)
      Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
    end
    return
  end

  function admQuadraticT!(g)
    Oblique.setBC!(g, :left, QuadraticTemperature(300.0))
    for k in keys(g.boundaryGroup)
      k === :left && continue
      Oblique.setBC!(g, k, Oblique.FixedValue(300.0))
    end
    return
  end

  function admDiffusion!(exec, scheme; attach! = admConstantT!)
    problem = Oblique.Problem(Oblique.Diffusion(Oblique.ConstantDiffusion(lambda = 1.0, rhoCapacity = 1.0)),
                          Oblique.DiffusionFV())
    g = Oblique.CartesianGrid([10, 8], [0.0, 0.0], [1.0, 1.0])
    attach!(g)
    integ = admRun(problem, scheme, g, exec; control = Oblique.StepControl(fo = 5.0))
    integ.U .= 300.0
    Oblique.sync!(integ)
    Oblique.solve!(integ, 1.0e-4)
    return exec.report
  end

  admFile(entry) = String(first(split(entry, ':')))

@testset "every Euler loop body is admissible on a device" begin

  exec = Oblique.CheckedExec()
  admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]))
  admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]);
            scheme = Oblique.EulerExplicit())
  admEuler!(exec, smallUnstruct())

  # Every flux the face loop can call is inside its body, inlined.
  for flux in (Oblique.AUSMFlux(), Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.HLLCFlux(),
               Oblique.HLLCLMFlux(), Oblique.RusanovFlux(), Oblique.CentralUpwindFlux(), Oblique.LaxFlux())
    admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]); flux = flux)
  end
  for flux in (Oblique.KEEPFlux(), Oblique.RanochaFlux())
    admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]); flux = flux,
              reconstruction = Oblique.CellStates(), scheme = Oblique.SSPRK3())
  end
  admEuler!(exec, smallUnstruct(); flux = Oblique.SLAU2Flux())
  admEuler!(exec, smallUnstruct(); flux = Oblique.HLLCLMFlux())
  for scheme in (Oblique.SSPRK2(), Oblique.SSPRK3())
    admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]); scheme = scheme)
  end
  admEuler!(exec, Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 3, maxLevel = 4,
                                 refine = (p, l) -> p[1] < 0.5);
            adapt = Oblique.Adaptation(
              criterion = Oblique.LohnerCriterion(st -> view(st.V, :, Oblique.flowLayout(2, 0, 0).iP)),
              interval = 1, refineAbove = 0.2, coarsenBelow = 0.05, maxLevel = 4))
  let g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                       names = Dict(Int8(1) => :body))
    admEuler!(exec, g; centre = (0.15, 0.15), radius = 0.1)
  end

  # 3D, which is not a bigger version of 2D here: a wall face is the one face
  # whose normal is not an axis, so it is the only thing that reaches
  # 'normalBasis(v, Val(3))'.
  admEuler!(exec, Oblique.CartesianGrid([8, 6, 6], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
            dim = 3, centre = (0.3, 0.3, 0.3), radius = 0.2)
  let g = Oblique.OctreeGrid([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]; level = 3)
    Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5, 0.5], 0.2; tag = 1);
                       names = Dict(Int8(1) => :body))
    admEuler!(exec, g; dim = 3, centre = (0.2, 0.2, 0.2), radius = 0.12)
  end

  # The open boundaries, whose velocity and composition were once a 'Vector'.
  # 3D again for 'normalBasis(v, Val(3))': a wall face is one caller of it
  # and the frame each of these builds per ghost is the other.
  admOpen!(exec, [12, 10])
  admOpen!(exec, [8, 6, 6]; dim = 3)

  # Meshes OpenFOAM made: polyhedra, and polyhedra cyclic on every side, whose
  # serial grid fills its halo by exchanging with itself.
  admEuler!(exec, Oblique.readPolyMesh(foamFixture("polyhedra3D")); dim = 3,
            centre = (0.5, 0.5, 0.5), radius = 0.25)
  admEuler!(exec, Oblique.readPolyMesh(foamFixture("cyclicCube4")); dim = 3,
            centre = (0.5, 0.5, 0.5), radius = 0.25)

  # Periodic, the last condition that reached a cell through another group.
  admPeriodic!(exec)

  # Diffusion, and every scheme with no mutable strategy left in it: the
  # implicit ones needed the operator off the scheme and the solver's own loops
  # and reductions turned into loop forms.
  admDiffusion!(exec, Oblique.EulerExplicit())
  admDiffusion!(exec, Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 5)))
  admDiffusion!(exec, Oblique.ImplicitEuler(Oblique.BiCGStab()))

  # A boundary relation over several cells, which is a kernel for the same
  # reason a two-point one is and would stop being one the moment the relation
  # stopped being isbits.
  admDiffusion!(exec, Oblique.EulerExplicit();              attach! = admQuadraticT!)
  admDiffusion!(exec, Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 5));
                attach! = admQuadraticT!)

  rep = exec.report
  # A run that launched nothing would satisfy every assertion below.
  @test Oblique.nKernels(rep) > 60
  @test isempty(rep.captures)
  @test isempty(rep.dispatch)
  # A 'Symbol' or a 'String' the body COMPUTES is neither a capture nor a
  # dynamic call, and a device holds neither.
  @test isempty(rep.values)
  @test isempty(rep.widened)
  @test isempty(Oblique.allocatingKernels(rep))
  @test Oblique.admissible(rep)
end

# The ASSEMBLED solvers are host-side by design rather than by omission:
# 'DirectLU' caches a factorisation of a global sparse matrix (and is refused on
# a decomposed grid at all), 'GaussSeidel' sweeps in order, and
# 'DeferredCorrection' records the defect it entered each pass with. Every one of
# them is mutable. A loop body once reached them through the equation it
# captured; it captures the physics now, so a run with one of them launches only
# admissible bodies, and the solver stays on the host where it belongs.
@testset "a run with an assembled solver launches only admissible bodies" begin

  exec = Oblique.CheckedExec()
  admDiffusion!(exec, Oblique.ImplicitEuler(Oblique.DirectLU()))
  admDiffusion!(exec, Oblique.ImplicitEuler(Oblique.DeferredCorrection(Oblique.BlockLU())))

  rep = exec.report
  # A run that launched nothing would satisfy every assertion below.
  @test Oblique.nKernels(rep) > 5
  @test isempty(rep.captures)
  @test isempty(Oblique.allocatingKernels(rep))
  # Nothing anywhere dispatches dynamically or builds a value a device cannot
  # hold, which are the properties that used to be unknowable without one.
  @test isempty(rep.dispatch)
  @test isempty(rep.values)
end

# A struct holding containers reaches a device only if the launch rebuilds it
# around device storage, which it does for the structs registered with
# 'launchConverted!'; one that is not is refused, by the path to it. PISO's old
# levels were not registered, and the first device run failed every PISO row.
@testset "a struct of containers the launch does not convert" begin
  probe = Oblique.CheckedExec()
  box = UnconvertedBox(zeros(8))
  Oblique.forEachCell(probe, 1:8) do c
    box.v[c] = 1.0
  end
  @test length(probe.report.captures) == 1
  @test occursin("the launch does not convert", only(probe.report.captures))
  @test Oblique.isLaunchConverted(Oblique.OldLevel{Float64,Matrix{Float64},Vector{Float64},
                                           Vector{Float64}})
  @test Oblique.isLaunchConverted(typeof(Oblique.realStateMask(Oblique.CartesianGrid([4, 4], [0.0, 0.0],
                                                                         [1.0, 1.0]))))
end

# A Float32 state computed in Float64 runs, and runs correctly, at a fraction
# of a device's Float32 rate, so nothing but the checker would notice. The mesh,
# the conditions and the step are Float64 and are taken in the state's type
# where they meet it; the problem is converted by 'init'.
@testset "a Float32 run computes in Float32" begin

  probe = Oblique.CheckedExec()
  U = ones(Float32, 8)
  Oblique.forEachCell(probe, 1:8) do c
    U[c] = U[c] * 0.5                      # a Float64 literal widens the state
  end
  @test length(probe.report.widened) == 1

  admFloat[] = Float32
  exec = Oblique.CheckedExec()
  try
    admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]))
    admEuler!(exec, smallUnstruct())
    let g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
      Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                         names = Dict(Int8(1) => :body))
      admEuler!(exec, g; centre = (0.15, 0.15), radius = 0.1)
    end
    for flux in (Oblique.AUSMFlux(), Oblique.AUSMPlusFlux(), Oblique.SLAU2Flux(), Oblique.HLLCFlux(),
                 Oblique.HLLCLMFlux(), Oblique.RusanovFlux(), Oblique.CentralUpwindFlux(), Oblique.LaxFlux())
      admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]); flux = flux)
    end
    for flux in (Oblique.KEEPFlux(), Oblique.RanochaFlux())
      admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]); flux = flux,
                reconstruction = Oblique.CellStates(), scheme = Oblique.SSPRK3())
    end
    admEuler!(exec, smallUnstruct(); flux = Oblique.SLAU2Flux())
    admEuler!(exec, smallUnstruct(); flux = Oblique.HLLCLMFlux())
    admEuler!(exec, Oblique.CartesianGrid([12, 10], [0.0, 0.0], [1.0, 1.0]); scheme = Oblique.SSPRK3())
    for flux in (Oblique.AUSMPlusFlux(), Oblique.CentralUpwindFlux())
      g = Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 4, maxLevel = 4)
      Oblique.embedBoundary!(g, Oblique.Sphere([0.5, 0.5], 0.2; tag = 1);
                         names = Dict(Int8(1) => :body))
      admEuler!(exec, g; centre = (0.15, 0.15), radius = 0.1, flux = flux)
    end
    admOpen!(exec, [12, 10])
    admPeriodic!(exec)
    admDiffusion!(exec, Oblique.EulerExplicit())
    admDiffusion!(exec, Oblique.ImplicitEuler(Oblique.Jacobi(nSweeps = 5)))
    admDiffusion!(exec, Oblique.ImplicitEuler(Oblique.BiCGStab(tol = 1.0e-5)))
  finally
    admFloat[] = Float64
  end

  rep = exec.report
  @test Oblique.nKernels(rep) > 40
  @test isempty(rep.widened)
  @test Oblique.admissible(rep)
end
end

# ---------------------------------------------------------------------------
# A stand-in for a device array, so that the claim that the solution arrays'
# type is a parameter can be checked with no GPU stack present. It is not a
# device and pretends to be nothing: it is an 'AbstractArray' that is NOT an
# 'Array', which is the only property the claim turns on.
struct NotAnArray{T,N} <: AbstractArray{T,N}
  data :: Array{T,N}
end
Base.size(a::NotAnArray) = size(a.data)
Base.getindex(a::NotAnArray{T,N}, I::Vararg{Int,N}) where {T,N} = a.data[I...]
Base.setindex!(a::NotAnArray{T,N}, v, I::Vararg{Int,N}) where {T,N} = (a.data[I...] = v)
Base.similar(::NotAnArray, ::Type{S}, dims::Dims{N}) where {S,N} =
  NotAnArray{S,N}(Array{S,N}(undef, dims))

@asfunction @testset "the solution array type is carried" begin
  # THE PARAMETER'S OWN GATE. Everything else about it is checked by the rest
  # of the suite; this is the part that would still pass if the parameter
  # had been added and then ignored.
  ws = Oblique.Workspace(NotAnArray{Float64,1}(zeros(64)))
  @test ws.data isa NotAnArray{Float64,1}

  d = Oblique.BasicDataStruct(3, 2, 6, Oblique.NoCache(); ws = ws)

  # construction: every solution array
  @test d.U   isa NotAnArray{Float64,2}
  @test d.V   isa NotAnArray{Float64,2}
  @test size(d.U) == (6, 3) && size(d.V) == (6, 2)
  # ...and the type is in the struct's own parameters, so a method can dispatch
  # on it rather than discovering it per field
  @test typeof(d).parameters[3] == NotAnArray{Float64,2}

  # the arena hands out views of ITS array, which is a different question and
  # was already settled (Workspace{T,AT}); checked here because the two types
  # have to agree for a device run to be one allocation rather than two
  @test parent(Oblique.alloc!(ws, 4)) === ws.data

  # 'zerosLike' is what the regrid's producers use in place of 'zeros', and it
  # is the reason the type survives a regrid rather than reverting to a host
  # Matrix at the first adaptation.
  z = Oblique.zerosLike(d.U, 5, 3)
  @test z isa NotAnArray{Float64,2}
  @test size(z) == (5, 3)
  @test all(z[i,j] === 0.0 for i = 1:5, j = 1:3)
  # ...and on a host array it IS 'zeros', which is the bit half of the claim
  @test Oblique.zerosLike(zeros(2, 2), 3, 4) == zeros(3, 4)
  @test Oblique.zerosLike(zeros(2, 2), 3, 4) isa Matrix{Float64}

  # and the regrid's replacement, called directly: it is the one routine that
  # rebuilds every solution array at once, and it once named 'Matrix{T}'
  # three times.
  tree = Oblique.OctreeGrid(zeros(2), ones(2); level = 2)
  dg = Oblique.BasicDataStruct(3, 2, tree.nCells, Oblique.NoCache();
                           ws = Oblique.Workspace(NotAnArray{Float64,1}(zeros(4000))))
  Oblique._replaceSolutionArrays!(dg, tree, Oblique.zerosLike(dg.U, tree.nCells, 3))
  @test dg.U      isa NotAnArray{Float64,2}
  @test dg.V      isa NotAnArray{Float64,2}
  @test size(dg.V) == (tree.nCells, 2)
end

# ---------------------------------------------------------------------------
# The device/host split of the grid interface.
#
# The split is stated in src/utility.jl; this is where it is CHECKED, and the
# check does not read the prose. It asks Julia for the optimised IR of every
# device-set accessor, collects the fields that IR loads -- transitively, the
# optimiser having already inlined the calls -- and asserts that each field's
# type is something a device can hold. An accessor that starts reading a 'Dict'
# fails here, at the commit that adds it, rather than the first time somebody
# writes a kernel.
@asfunction @testset "the device set is device-transferable" begin

  @testset "the predicate" begin
    # What a device can hold: 'isbits', an array of 'isbits', or a struct built
    # recursively from those.
    @test Oblique.deviceTransferable(Float64)
    @test Oblique.deviceTransferable(Int32)
    @test Oblique.deviceTransferable(Oblique.SmallVec{3,Float64})
    @test Oblique.deviceTransferable(Vector{Int64})
    @test Oblique.deviceTransferable(Matrix{Float64})
    @test Oblique.deviceTransferable(Vector{Oblique.CellType})     # an isbits enum-ish
    @test Oblique.deviceTransferable(Oblique.CSRListH)             # two Int64 vectors
    @test Oblique.deviceTransferable(Oblique.CutGeometryH{2})
    @test Oblique.deviceTransferable(Oblique.CutGeometryH{3})

    # ...and what it cannot, one entry per reason.
    @test !Oblique.deviceTransferable(Symbol)                  # interned in the host
    @test !Oblique.deviceTransferable(String)
    @test !Oblique.deviceTransferable(Dict{Symbol,Int64})      # keys are Symbols
    @test !Oblique.deviceTransferable(Oblique.Partition)           # an abstract Communicator
    @test !Oblique.deviceTransferable(Vector{Vector{Int64}})   # the classic
    @test !Oblique.deviceTransferable(Any)                     # not concrete
    @test !Oblique.deviceTransferable(Union{Nothing,Int64})    # nor is a Union

    # THE DISTINCTION THE SPLIT TURNS ON, and it is the whole reason the three stencil
    # tables changed shape. Adapting the OUTER array of a vector of containers
    # does not adapt the inner ones, so every element keeps a host pointer; a
    # TUPLE of the same containers is adapted elementwise and is fine.
    @test !Oblique.deviceTransferable(Vector{Oblique.CSRListH})
    @test  Oblique.deviceTransferable(NTuple{3,Oblique.CSRListH})
    # ...and the UnionAll is not concrete, so it is not transferable either:
    # 'CSRList' has a storage parameter, and a field left at the
    # unparametrised spelling would be a dynamic dispatch per read.
    @test !Oblique.deviceTransferable(Oblique.CSRList)
    @test !Oblique.deviceTransferable(Vector{Matrix{Int64}})
    @test  Oblique.deviceTransferable(NTuple{3,Matrix{Int64}})
  end

  @testset "the stencil tables are tuples on every grid type" begin
    # The one storage change the split forced. The arity was already fixed --
    # 'stencilIndex' answers 1, 2 or 3 and STENCIL_KINDS has three entries -- so
    # nothing but the container type moved.
    @test length(Oblique.STENCIL_KINDS) == 3
    for D = 1:3
      g = Oblique.CartesianGrid(fill(6, D), zeros(D), ones(D))
      @test g.S_stencils isa NTuple{3,Matrix{Int64}}
      # ...and each table still holds the neighbour count the kind promises,
      # which is what would break if the three had been reordered
      for k in Oblique.STENCIL_KINDS
        # 'stencilSize' answers with a 'Val' by dispatch, the kind being a
        # singleton and so already a compile-time constant.
        n = Oblique.stencilSize(Val(D), k)
        @test size(g.S_stencils[Oblique.stencilIndex(k)], 1) ==
              typeof(n).parameters[1]
        @test size(g.S_stencils[Oblique.stencilIndex(k)], 2) == D
      end
    end
    ot = Oblique.OctreeGrid(zeros(2), ones(2); level = 3)
    @test ot.stencil isa NTuple{3,Oblique.CSRListH}
    # and it survives an embed, which rebuilds the lists
    Oblique.embedBoundary!(ot, Oblique.Sphere([0.5, 0.5], 0.3);
                       names = :body, redistribute = false)
    @test ot.stencil isa NTuple{3,Oblique.CSRListH}
  end

  @testset "every accessor in the device set" begin
    # The device set, as (accessor, the argument types beyond the grid).
    common = [(Oblique.cellVolume, (Int,)), (Oblique.cellCentroid, (Int,)),
              (Oblique.valueLocation, (Int,)), (Oblique.cellVertex, (Int, Int)),
              (Oblique.nCellVerts, (Int,)), (Oblique.faceArea, (Int,)),
              (Oblique.faceCentroid, (Int,)), (Oblique.faceNormal, (Int,)),
              (Oblique.faceDistance, (Int,)), (Oblique.LCell, (Int,)),
              (Oblique.RCell, (Int,)), (Oblique.nCellFaces, (Int,)),
              (Oblique.cellFace, (Int, Int)), (Oblique.cellFaceGeom, (Int, Int)),
              (Oblique.cellVolumeUncut, (Int,)), (Oblique.faceAreaUncut, (Int,)),
              (Oblique.isWallFace, (Int,)), (Oblique.isOwned, (Int,)),
              (Oblique.isNotGhost, (Int,)), (Oblique.isGhost, (Int,)),
              (Oblique.cellHasBoundary, (Int,)), (Oblique.cellNeedsGradient, (Int,)),
              (Oblique.deltaX!, (Vector{Float64},)), (Oblique.cellSecondMoment, (Int,)), (Oblique.faceSecondMoment, (Int,))]
    boxy   = [(Oblique.faceExtent, (Int,)), (Oblique.faceDirection, (Int,))]
    stens  = [(Oblique.stencil, (Int, typeof(k))) for k in Oblique.STENCIL_KINDS]

    # Concrete grid types: the meshes are parametric, and the walk reads only
    # concrete owners.
    cart(D) = typeof(Oblique.CartesianGrid(fill(3, D), zeros(D), ones(D)))
    oct(D)  = typeof(Oblique.OctreeGrid(zeros(D), ones(D); level = 1))
    sets = ((cart(2), vcat(common, boxy, stens)),
            (cart(3), vcat(common, boxy, stens)),
            (oct(2),  vcat(common, boxy, stens, [(Oblique.cellSize, (Int,))])),
            (oct(3),  vcat(common, boxy, stens, [(Oblique.cellSize, (Int,))])),
            (typeof(smallUnstruct()), vcat(common, stens)))

    nRead = 0
    for (G, accs) in sets, (f, extra) in accs
      sig = (G, extra...)
      # every declared signature must EXIST; a typo here would otherwise make
      # the testset pass by checking nothing
      @test !isempty(methods(f, sig))
      for (T, fld) in Oblique.deviceFieldReads(f, sig)
        nRead += 1
        ft = fieldtype(T, fld)
        # named in the message, because "false" alone would not say which field
        @test Oblique.deviceTransferable(ft) ||
              error("device accessor reads $(nameof(T)).$(fld)::$(ft), ",
                    "which cannot go to a device")
      end
    end
    # ...and the walk actually walked: 275 reads measured over the five grids
    @test nRead > 200
  end

  @testset "the host set really is excluded" begin
    # A partition, not a wish: the three fields the split calls host-only are
    # exactly the ones the predicate rejects, so they could not have been left
    # in the device set by accident.
    for G in (Oblique.CartesianGrid{2}, Oblique.OctreeGrid{2}, Oblique.UnstructGrid{2})
      @test !Oblique.deviceTransferable(fieldtype(G, :boundaryGroup))
      @test !Oblique.deviceTransferable(fieldtype(G, :partition))
    end
    @test !Oblique.deviceTransferable(fieldtype(Oblique.OctreeGrid{2}, :recipe))

    # And the converse: the cut geometry is in the mesh (cellVolume reads it,
    # so a mesh without it could not answer the question every residual asks)
    # and it is transferable; the partition is not in the mesh and is not.
    @test Oblique.deviceTransferable(fieldtype(Oblique.OctreeMeshH{2}, :cut))
    # 'StateRedistribution' is parametrised on its containers, so the
    # question is asked of the HOST spelling, as it is of 'CSRList'.
    @test Oblique.deviceTransferable(Oblique.StateRedistributionH)
    G = typeof(Oblique.OctreeGrid([0.0, 0.0], [1.0, 1.0]; level = 1))
    reads = Oblique.deviceFieldReads(Oblique.cellVolume, (G, Int))
    @test any(t -> t[2] === :cut, reads)                 # it does read it
    @test !any(t -> t[2] === :partition, reads)          # and not the partition
  end
end

# What a loop reuses from one call to the next, as a reduction's partials and
# the chemistry's cell order are, is kept with the grid's device copy under its
# key and made again only where it no longer fits; a backend with no copy makes
# it at every call.
@asfunction @testset "a backend bound to a device copy keeps a loop's buffers" begin
  g  = Oblique.CartesianGrid([4, 3], [0.0, 0.0], [1.0, 1.0])
  ex = Oblique.bindDevice(Oblique.MirrorExec(), g)
  made = Ref(0)
  maker(n) = () -> (made[] += 1; zeros(n))
  a = Oblique.keptFor(maker(5), k -> length(k) == 5, ex, :a)
  @test Oblique.keptFor(maker(5), k -> length(k) == 5, ex, :a) === a
  @test Oblique.keptFor(maker(5), k -> length(k) == 5, Oblique.CheckedExec(ex), :a) === a
  @test Oblique.keptFor(maker(5), k -> length(k) == 5, ex, :b) !== a
  b = Oblique.keptFor(maker(7), k -> length(k) == 7, ex, :a)
  @test length(b) == 7 && Oblique.keptFor(maker(7), k -> length(k) == 7, ex, :a) === b
  @test made[] == 3
  serial = Oblique.SerialExec()
  @test Oblique.keptFor(maker(5), k -> true, serial, :a) !== Oblique.keptFor(maker(5), k -> true, serial, :a)
  @test made[] == 5
end

# ---------------------------------------------------------------------------
@asfunction _meshTests()
@asfunction _hotPathMeshTests()
@asfunction _kernelAdmissibilityTests()
