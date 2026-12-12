# SmallVec, the workspace arena and the data struct.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# ---------------------------------------------------------------------------
@asfunction @testset "SmallVec" begin
  a = SV(1.0, 2.0, 3.0)
  b = SV(4.0, 5.0, 6.0)
  @test length(a) == 3
  @test eltype(a) == Float64
  @test collect(a) == [1.0, 2.0, 3.0]
  @test a + b == SV(5.0, 7.0, 9.0)
  @test b - a == SV(3.0, 3.0, 3.0)
  @test 2.0 * a == SV(2.0, 4.0, 6.0)
  @test dot(a, b) == 32.0
  @test sum(a) == 6.0
  @test Oblique.replaceindex(a, 2, 9.0) == SV(1.0, 9.0, 3.0)

  # construction from a function must be type stable and off the heap
  f4(x) = SV(i -> 2.0*x[i], Val(4))
  x = rand(4)
  @test typeof(f4(x)) == Oblique.SmallVec{4,Float64}
  @test allocOf(() -> f4(x)) == 0

  # arithmetic must not allocate either
  g(p, q) = dot(p + q, p - q)
  @test allocOf(() -> g(a, b)) == 0
end

# ---------------------------------------------------------------------------
@asfunction @testset "Workspace" begin
  ws = Oblique.Workspace(1000)
  @test length(ws.data) == 1000
  @test ws.cursor == 0

  m0 = Oblique.mark!(ws)
  A  = Oblique.alloc!(ws, 10, 4)
  @test size(A) == (10, 4)
  @test ws.cursor == 40
  B  = Oblique.alloc!(ws, 25)
  @test length(B) == 25
  @test ws.cursor == 65
  C  = Oblique.alloc!(ws, 2, 3, 4)
  @test size(C) == (2, 3, 4)
  @test ws.cursor == 89
  @test ws.peak == 89

  # writes land in the arena, and the blocks do not overlap
  A .= 1.0; B .= 2.0; C .= 3.0
  @test count(==(1.0), ws.data) == 40
  @test count(==(2.0), ws.data) == 25
  @test count(==(3.0), ws.data) == 24

  # release rewinds, and the next request reuses the same bytes
  Oblique.release!(ws, m0)
  @test ws.cursor == 0
  @test ws.peak == 89          # peak is a high-water mark, it does not rewind
  D = Oblique.alloc!(ws, 10, 4)
  D .= 9.0
  @test ws.data[1] == 9.0          # the same bytes were handed out again
  @test ws.cursor == 40

  # this is the reuse property: peak is the max live at once, not the sum
  Oblique.releaseAll!(ws)
  for _ = 1:20
    m = Oblique.mark!(ws)
    Oblique.alloc!(ws, 50)
    Oblique.release!(ws, m)
  end
  @test ws.cursor == 0
  @test ws.peak == 89          # 20 x 50 elements requested, none of it added up

  # exhaustion is an error, not silent corruption
  @test_throws ErrorException Oblique.alloc!(ws, 10_000)

  # a workspace can be built on caller-provided storage (e.g. a device array)
  ws2 = Oblique.Workspace(zeros(Float32, 64))
  @test eltype(ws2.data) == Float32
  @test size(Oblique.alloc!(ws2, 4, 4)) == (4, 4)

  # LIFO is enforced, not merely documented. The cursor alone cannot express
  # this: an early release leaves the mark below the cursor, so a cursor-only
  # test accepts it and the arena then re-hands out live bytes.
  wsL = Oblique.Workspace(1000)
  mA  = Oblique.mark!(wsL); A2 = Oblique.alloc!(wsL, 100)
  @test wsL.depth == 1
  mB  = Oblique.mark!(wsL); B2 = Oblique.alloc!(wsL, 50)
  @test wsL.depth == 2

  @test_throws ErrorException Oblique.release!(wsL, mA)   # B is still outstanding
  @test wsL.cursor == 150                             # and the failed release changed nothing
  @test wsL.depth == 2

  Oblique.release!(wsL, mB)                               # innermost first: fine
  @test wsL.depth == 1
  @test wsL.cursor == 100
  Oblique.release!(wsL, mA)
  @test wsL.depth == 0
  @test wsL.cursor == 0

  # releasing the same mark twice is the same error, and used to pass silently
  @test_throws ErrorException Oblique.release!(wsL, mA)

  # deep nesting unwinds correctly
  ms = [Oblique.mark!(wsL) for _ = 1:5]
  for _ = 1:5; Oblique.alloc!(wsL, 10); end
  @test wsL.depth == 5
  for k = 5:-1:1; Oblique.release!(wsL, ms[k]); end
  @test wsL.depth == 0 && wsL.cursor == 0

  # releaseAll! clears the depth too, or the next release would misreport
  Oblique.mark!(wsL); Oblique.mark!(wsL)
  Oblique.releaseAll!(wsL)
  @test wsL.depth == 0
  m2 = Oblique.mark!(wsL); Oblique.alloc!(wsL, 10); Oblique.release!(wsL, m2)
  @test wsL.depth == 0

  # growWorkspace!: an adapting grid changes nCells, so the arena must resize.
  ws3 = Oblique.Workspace(100)
  A = Oblique.alloc!(ws3, 10); A .= 7.0
  @test_throws ErrorException Oblique.growWorkspace!(ws3, 400)   # not with buffers live
  Oblique.releaseAll!(ws3)
  Oblique.growWorkspace!(ws3, 400)
  @test length(ws3.data) == 400
  @test ws3.cursor == 0
  @test ws3.peak == 0
  @test all(ws3.data .== 0.0)                                # zero-filled, as built
  B = Oblique.alloc!(ws3, 300)                                   # and usable at the new size
  @test length(B) == 300
  @test eltype(ws3.data) == Float64                          # element type preserved
end

# ---------------------------------------------------------------------------
@asfunction @testset "DataStruct" begin
  ws   = Oblique.Workspace(1000)
  data = Oblique.BasicDataStruct(3, 5, 20, Oblique.NoCache(); ws = ws)

  @test size(data.U) == (20, 3)
  @test size(data.V) == (20, 5)
  @test data.ws === ws

  # U and V are replaceable: a regrid changes nCells and reallocates them.
  # This is why BasicDataStruct is mutable.
  data.U = zeros(Float64, 40, 3)
  data.V = zeros(Float64, 40, 5)
  @test size(data.U) == (40, 3)
  @test size(data.V) == (40, 5)

  # the arena is const, so it cannot be swapped by accident
  @test_throws ErrorException data.ws = Oblique.Workspace(10)

  # The solution arrays' type is a PARAMETER, derived
  # from the workspace so that one place decides both the float type and where
  # the memory lives. On the host nothing moves -- 'similar(Vector{T}, T, n, m)'
  # IS 'Matrix{T}(undef, n, m)' -- which is why the whole rest of this suite is
  # the bit gate for it and there is nothing to re-measure here.
  @test data isa Oblique.BasicDataStruct{Float64, Vector{Float64}, Matrix{Float64}}
  @test data.U isa Matrix{Float64}

  ws32 = Oblique.Workspace(zeros(Float32, 64))
  d32  = Oblique.BasicDataStruct(2, 1, 8, Oblique.NoCache(); ws = ws32)
  @test d32.U isa Matrix{Float32}           # the float type still comes from the arena
end
