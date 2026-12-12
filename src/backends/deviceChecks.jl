#
# The device/host split of the grid interface
#
# The property a device-transferable field must have, and how it is checked.
# The concrete views live beside the grids they view, since the arithmetic is
# the grid's; what is generic is only the predicate and the IR walk that
# derives the field list.

# Is a value of this type something a device can hold? 'seen' breaks recursion
# on a self-referential struct.
function deviceTransferable(@nospecialize(T), seen = Base.IdSet{Any}())
  T in seen && return true                      # already being proved, do not loop
  isconcretetype(T) || return false             # abstract or a Union: unknowable
  T === Symbol && return false                  # interned in the host runtime
  T === String && return false
  T <: Function && return false
  T <: Module && return false
  isbitstype(T) && return true
  if T <: AbstractArray
    # Transferable when its elements are: a device array of structs is fine,
    # of pointers is not.
    return isbitstype(eltype(T))
  end
  isstructtype(T) || return false
  push!(seen, T)
  # A tuple lands here too: NTuple{3,CSRList} is a struct of transferable
  # fields, where Vector{CSRList} is an array whose element type is not isbits.
  return all(f -> deviceTransferable(f, seen), fieldtypes(T))
end

# Every (owner type, field name) the optimised IR of 'f(argtypes...)' loads,
# transitively (optimize=true means an inlined call's reads appear as the
# caller's own). Julia's own array/memory internals are skipped, not the
# struct's fields.
function deviceFieldReads(@nospecialize(f), @nospecialize(argtypes))
  out = Set{Tuple{Any,Symbol}}()
  for (ci, _) in Base.code_typed(f, argtypes; optimize = true)
    for st in ci.code
      st isa Expr && st.head === :call && length(st.args) >= 3 || continue
      g = st.args[1]
      g isa GlobalRef && (g.name === :getfield || g.name === :getproperty) || continue
      obj, fld = st.args[2], st.args[3]
      objT = obj isa Core.Argument ? argtypes[obj.n - 1] :
             obj isa Core.SSAValue ? ci.ssavaluetypes[obj.id] : nothing
      name = fld isa QuoteNode ? fld.value : (fld isa Symbol ? fld : nothing)
      (objT isa Type && name isa Symbol) || continue
      isconcretetype(objT) || continue
      # Julia's own array/memory internals, not the fields
      (objT <: Array || objT <: Memory || objT <: MemoryRef ||
       objT <: SubArray || objT <: Base.RefValue) && continue
      hasfield(objT, name) || continue
      push!(out, (objT, name))
    end
  end
  return out
end
