# The source tree as a whole: every file parses, no method is ambiguous, every
# dependency points down a layer, the public names exist, and the default build
# loads no package outside the standard library.
#
# A folder of 'src' is a layer, and 'Oblique.jl' includes the folders in their
# order. The first file in that order to define a name (a function, a type, a
# constant or an enum value) owns it, and a file may read only the names owned
# by its own layer or an earlier one. A function a lower layer calls and a
# higher one implements is declared in the lower one, as the contracts are in
# 'space/equationInterface.jl'. Optional packages live in package extensions
# under 'ext/'.

const LAYER_SRC = normpath(joinpath(@__DIR__, "..", "..", "src"))

# The files 'Oblique.jl' includes, in order, the deferred ones, and the layers.
function layeredFiles(src = LAYER_SRC)
  topLevel = read(joinpath(src, "Oblique.jl"), String)
  order = [String(m.captures[1]) for m in eachmatch(r"^include\(\"([^\"]+)\"\)"m, topLevel)]
  deferred = String[]
  for (dir, _, files) in walkdir(src), f in sort(files)
    endswith(f, ".jl") || continue
    rel = replace(relpath(joinpath(dir, f), src), '\\' => '/')
    rel in ("Oblique.jl", "public.jl") || rel in order || push!(deferred, rel)
  end
  return order, deferred, unique(layerName.(order))
end

layerName(file) = occursin('/', file) ? String(first(split(file, '/'))) : ""

# The name a definition introduces, or nothing for a method of another
# module's function ('Base.length'), a callable object, or an expression that
# defines nothing.
function callName(sig)
  while sig isa Expr && sig.head in (:where, :(::))
    sig = sig.args[1]
  end
  (sig isa Expr && sig.head === :call) || return nothing
  f = sig.args[1]
  f isa Expr && f.head === :curly && (f = f.args[1])
  return f isa Symbol ? f : nothing
end

typeName(x) = x isa Symbol ? x :
              x isa Expr && x.head in (:curly, :<:, :(::)) ? typeName(x.args[1]) : nothing

# The names a top-level statement defines.
function definedNames!(out, ex)
  ex isa Expr || return out
  h = ex.head
  if h === :macrocall
    if ex.args[1] === Symbol("@enum")
      args = filter(a -> !(a isa LineNumberNode), ex.args[2:end])
      push!(out, typeName(args[1]))
      for a in args[2:end]
        push!(out, a isa Expr ? a.args[1] : a)
      end
    else
      definedNames!(out, ex.args[end])      # @inline, @kwdef, a docstring, ...
    end
  elseif h === :function || (h === :(=) && callName(ex.args[1]) !== nothing)
    n = ex.args[1] isa Symbol ? ex.args[1] : callName(ex.args[1])
    n === nothing || push!(out, n)
  elseif h === :struct
    push!(out, typeName(ex.args[2]))
  elseif h === :abstract || h === :primitive
    push!(out, typeName(ex.args[1]))
  elseif h === :const
    a = ex.args[1]
    a isa Expr && a.head === :(=) && push!(out, typeName(a.args[1]))
  elseif h in (:toplevel, :block, :module)
    foreach(a -> definedNames!(out, a), ex.args)
  end
  filter!(!isnothing, out)
  return out
end

# Names a function binds itself: its arguments, its type parameters, and
# whatever it assigns or iterates over. A local is not a reference.
function localNames!(out, ex)
  ex isa Expr || return out
  if ex.head === :(=) || ex.head === :for || ex.head === :let
    lhs = ex.args[1]
    for s in boundSymbols(lhs)
      push!(out, s)
    end
  elseif ex.head === :kw && ex.args[1] isa Symbol
    push!(out, ex.args[1])
  elseif ex.head === :(::) && length(ex.args) == 2 && ex.args[1] isa Symbol
    push!(out, ex.args[1])
  elseif ex.head === :where
    foreach(p -> foreach(s -> push!(out, s), boundSymbols(p)), ex.args[2:end])
  elseif ex.head === :local || ex.head === :global
    foreach(a -> foreach(s -> push!(out, s), boundSymbols(a)), ex.args)
  end
  foreach(a -> localNames!(out, a), ex.args)
  return out
end

function boundSymbols(x)
  x isa Symbol && return [x]
  x isa Expr || return Symbol[]
  x.head in (:tuple, :block, :parameters) && return reduce(vcat, boundSymbols.(x.args); init = Symbol[])
  x.head === :(::) && return length(x.args) == 2 ? boundSymbols(x.args[1]) : Symbol[]
  x.head in (:<:, :(=), :kw, :curly, :...) && return boundSymbols(x.args[1])
  return Symbol[]
end

# The names a signature binds: its arguments and its type parameters. An
# argument given only a type ('::SerialExec') binds nothing.
function signatureNames!(out, sig)
  while sig isa Expr && sig.head in (:where, :(::)) && length(sig.args) >= 2
    sig.head === :where && foreach(p -> union!(out, boundSymbols(p)), sig.args[2:end])
    sig = sig.args[1]
  end
  if sig isa Expr && sig.head === :call
    foreach(a -> union!(out, boundSymbols(a)), sig.args[2:end])
  else
    union!(out, boundSymbols(sig))            # the arguments of 'x -> ...' or '(a, b) -> ...'
  end
  return out
end

# The global names an expression reads, a function's own locals excepted.
function referencedNames!(out, ex, locals = Set{Symbol}())
  if ex isa Symbol
    ex in locals || push!(out, ex)
  elseif ex isa Expr
    h = ex.head
    if h === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
      referencedNames!(out, ex.args[1], locals)          # a field or a module's name
    elseif h === :kw || (h === :(=) && ex.args[1] isa Symbol && !(ex.args[1] in locals))
      referencedNames!(out, ex.args[2], locals)          # a keyword's or a binding's name
    elseif h === :function || h === :-> || (h === :(=) && callName(ex.args[1]) !== nothing)
      sig   = ex.args[1]
      inner = signatureNames!(Set{Symbol}(locals), sig)
      length(ex.args) > 1 && localNames!(inner, ex.args[end])
      referencedNames!(out, signatureTypes(sig), inner)    # argument types and defaults
      length(ex.args) > 1 && referencedNames!(out, ex.args[end], inner)
    elseif h === :struct
      body = ex.args[3]
      referencedNames!(out, ex.args[2], locals)
      for a in body.args
        a isa Expr && a.head === :const && (a = a.args[1])
        if a isa Expr && a.head === :(::)
          referencedNames!(out, a.args[2], locals)       # a field's type, not its name
        elseif a isa Expr && a.head === :(=) && a.args[1] isa Expr && a.args[1].head === :(::)
          referencedNames!(out, a.args[1].args[2], locals)
          referencedNames!(out, a.args[2], locals)
        elseif !(a isa Symbol)
          referencedNames!(out, a, locals)
        end
      end
    elseif h === :macrocall
      foreach(a -> referencedNames!(out, a, locals), ex.args[2:end])
    elseif !(h in (:quote, :using, :import, :export, :public, :line))
      foreach(a -> referencedNames!(out, a, locals), ex.args)
    end
  end
  return out
end

# What a signature reads: its argument types and defaults, not its names.
function signatureTypes(sig)
  out = Any[]
  while sig isa Expr && sig.head in (:where, :(::)) && length(sig.args) >= 2
    sig.head === :(::) && push!(out, sig.args[2])        # a return type
    sig.head === :where && append!(out, sig.args[2:end])
    sig = sig.args[1]
  end
  args = sig isa Expr && sig.head === :call ? sig.args[2:end] :
         sig isa Expr && sig.head === :tuple ? sig.args : Any[]
  for a in args
    a isa Expr && a.head === :parameters ? foreach(p -> push!(out, argType(p)), a.args) :
                                           push!(out, argType(a))
  end
  return Expr(:block, out...)
end

# The part of one argument that reads names: its type and its default.
function argType(a)
  a isa Expr || return nothing
  a.head === :kw  && return Expr(:block, argType(a.args[1]), a.args[2])
  a.head === :... && return argType(a.args[1])
  a.head === :(::) && return a.args[end]
  return nothing
end

parseFile(path) = Meta.parseall(read(path, String); filename = path)

# Every reference from a layer to a name owned by a later one, as readable
# lines. 'sources' pairs each file's name, in include order, with its parsed
# contents; 'deferred' are files whose names are owned only after all others.
function layerViolations(sources, deferred, layers; rootDefs = Set{Symbol}())
  rank  = Dict(l => i for (i, l) in enumerate(layers))
  owner = Dict{Symbol,String}()
  for s in rootDefs
    owner[s] = ""
  end
  for (file, ex) in vcat(sources, deferred), s in definedNames!(Symbol[], ex)
    haskey(owner, s) || (owner[s] = file)
  end
  out = String[]
  for (file, ex) in vcat(sources, deferred)
    mine = get(rank, layerName(file), 0)
    for s in sort!(collect(referencedNames!(Set{Symbol}(), ex)))
      o = get(owner, s, nothing)
      (o === nothing || o == "") && continue
      get(rank, layerName(o), 0) > mine &&
        push!(out, string(file, " reads '", s, "', first defined in ", o))
    end
  end
  return out, owner
end

function srcViolations()
  order, deferred, layers = layeredFiles()
  rootDefs = Set(definedNames!(Symbol[], parseFile(joinpath(LAYER_SRC, "Oblique.jl"))))
  parsed(fs) = [(f, parseFile(joinpath(LAYER_SRC, f))) for f in fs]
  return layerViolations(parsed(order), parsed(deferred), layers; rootDefs = rootDefs)..., order,
         deferred, layers
end

# The names 'public.jl' marks.
function publicNames(src = LAYER_SRC)
  out = Symbol[]
  for ex in parseFile(joinpath(src, "public.jl")).args
    ex isa Expr && ex.head === :public && append!(out, ex.args)
  end
  return out
end

@asfunction @testset "Every dependency points down a layer" begin

  order, deferred, layers = layeredFiles()

  @testset "the folders are the layers" begin
    # Each folder is included as one block, so the include order is the layer order.
    rank = Dict(l => i for (i, l) in enumerate(layers))
    @test issorted([rank[layerName(f)] for f in order])
    @test all(f -> occursin('/', f), order)
    @test isempty(deferred)
    @test sort(readdir(normpath(joinpath(LAYER_SRC, "..", "ext")))) ==
          ["ObliqueKAExt.jl", "ObliqueMPIExt.jl", "ObliquePNGExt.jl"]
    @test layers == ["utility", "geometry", "backends", "parallel", "solvers", "meshes",
                     "space", "physics", "adaptation", "io", "time"]
  end

  @testset "the check sees a reference that points up" begin
    # Two made-up layers: the lower one reads what the upper one defines.
    low  = Meta.parseall("lowFunction(x) = highFunction(x) + 1\n")
    high = Meta.parseall("highFunction(x) = 2x\nstruct HighType end\n")
    bad, _ = layerViolations([("a/low.jl", low), ("b/high.jl", high)], [], ["a", "b"])
    @test bad == ["a/low.jl reads 'highFunction', first defined in b/high.jl"]
    ok, _ = layerViolations([("a/high.jl", high), ("b/low.jl", low)], [], ["a", "b"])
    @test isempty(ok)
    # A local of the same name is not a reference.
    shadow = Meta.parseall("f(highFunction) = highFunction + 1\ng(x) = (HighType = 1; HighType)\n")
    ok, _ = layerViolations([("a/s.jl", shadow), ("b/high.jl", high)], [], ["a", "b"])
    @test isempty(ok)
  end

  @testset "no layer reads a later one" begin
    violations, owner = srcViolations()
    foreach(v -> println("    ", v), violations)
    @test isempty(violations)
    # A check that found no names would pass anything.
    @test length(owner) > 800
    @test owner[:numericalFlux] == "space/equationInterface.jl"
    @test owner[:Problem] == "space/equationInterface.jl"
  end

  # Every public name exists in the core module, including the extension types
  # 'GPUExec' and 'MPIComm'. The keyword is Julia 1.11's, and so is the file.
  VERSION >= v"1.11" && @testset "the public names exist" begin
    names = publicNames()
    @test length(names) > 150 && allunique(names)
    @test all(s -> isdefined(Oblique, s), names)
    @test all(s -> Base.ispublic(Oblique, s), names)
  end

  # The documentation's API pages gather the public names' docstrings, so every
  # public name has one. The two a deferred file defines are documented beside
  # the function that loads it, so the default build holds their docstrings.
  VERSION >= v"1.11" && @testset "the public names have docstrings" begin
    meta = Base.Docs.meta(Oblique)
    undocumented = [s for s in publicNames() if !haskey(meta, Base.Docs.Binding(Oblique, s))]
    @test isempty(undocumented)
  end
end

@asfunction @testset "The source tree" begin
  # --- every file in the tree parses -------------------------------------
  #
  # Not only the ones an 'include' reaches. This file cannot say anything
  # about 'mpitests.jl' or 'threadtests.jl' by running them -- it is the thing
  # THEY launch -- so the one statement it can make about them is that they are
  # still Julia. That is not a theoretical worry: a sweeping textual edit over
  # the tree (the prose convention for quoting a name) rewrote the 'Cmd'
  # literal in each of those two drivers into a multi-character character
  # literal, and nothing that runs here could have noticed.
  @testset "every source file parses" begin
    root = normpath(joinpath(@__DIR__, "..", ".."))
    bad, n = String[], 0
    for d in ("src", "ext", "test", "examples"), (dir, _, files) in walkdir(joinpath(root, d))
      for f in files
        endswith(f, ".jl") || continue
        f == "public.jl" && VERSION < v"1.11" && continue     # its keyword is 1.11's
        path = joinpath(dir, f)
        n += 1
        # 'parseall' returns a parse error as an ':error' expression, not as
        # an exception: the multi-character literal above passed a 'try'.
        ex = Meta.parseall(read(path, String); filename = path)
        any(a -> a isa Expr && a.head in (:error, :incomplete), ex.args) &&
          push!(bad, relpath(path, root))
      end
    end
    @test bad == String[]
    @test n > 40                  # an empty sweep must not pass
  end

  # Optional packages (PNGFiles, MPI, KernelAbstractions) live in package
  # extensions and must not be loaded by 'using Oblique' alone; reaching for an
  # extension entry point without loading its package throws a clear error.
  @testset "the default build loads no optional package extensions" begin
    @test Base.get_extension(Oblique, :ObliquePNGExt) === nothing
    @test Base.get_extension(Oblique, :ObliqueMPIExt) === nothing
    @test Base.get_extension(Oblique, :ObliqueKAExt) === nothing
    @test_throws ErrorException Oblique.pictureToGrid("nothing.png")
    @test_throws ErrorException Oblique.MPIComm()
    @test_throws ErrorException Oblique.GPUExec(nothing)
  end

  @testset "no method is ambiguous" begin
    @test isempty(detect_ambiguities(Oblique; recursive=true))
  end

  # A process may run a share of a file's top-level testsets, 'execution:1/2'
  # (test/testfiles.jl), which '@asfunction' counts: a top-level testset, or a
  # top-level call of a function of tests, written without it would run in
  # every share.
  @testset "every top-level test of a unit file goes through @asfunction" begin
    bare, n = String[], 0
    for f in readdir(@__DIR__)
      endswith(f, ".jl") || continue
      for ex in Meta.parseall(read(joinpath(@__DIR__, f), String)).args
        ex isa Expr || continue
        if ex.head === :macrocall && ex.args[1] === Symbol("@asfunction")
          n += 1
        elseif (ex.head === :macrocall && ex.args[1] === Symbol("@testset")) ||
               (ex.head === :call && ex.args[1] isa Symbol && endswith(string(ex.args[1]), "Tests"))
          push!(bare, f)
        end
      end
    end
    @test isempty(bare)
    @test n > 400                 # an empty sweep must not pass
  end
end
