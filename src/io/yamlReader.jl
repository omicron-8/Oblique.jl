# A reader of the YAML Cantera writes, the subset its 'ck2yaml', 'cti2yaml' and
# 'ctml2yaml' emit: block mappings and sequences, flow sequences and mappings
# over several lines, plain and quoted scalars, literal and folded blocks and
# comments. Anchors, aliases, tags, complex keys and a second document are
# refused by name. A plain scalar is typed by YAML 1.2's core schema, an
# integer, a float, a Boolean or null, and is a string otherwise.

# A mapping in the order of its keys.
struct YAMLMapping
  keys   :: Vector{String}
  values :: Vector{Any}
end

YAMLMapping() = YAMLMapping(String[], Any[])

Base.haskey(m::YAMLMapping, k::AbstractString) = k in m.keys
Base.keys(m::YAMLMapping) = m.keys
Base.length(m::YAMLMapping) = length(m.keys)

function Base.getindex(m::YAMLMapping, k::AbstractString)
  i = findfirst(==(k), m.keys)
  i === nothing && throw(KeyError(k))
  return m.values[i]
end

Base.get(m::YAMLMapping, k::AbstractString, default) =
  (i = findfirst(==(k), m.keys); i === nothing ? default : m.values[i])

Base.iterate(m::YAMLMapping, i = 1) =
  i > length(m.keys) ? nothing : (m.keys[i] => m.values[i], i + 1)

# One line of the file without its comment: its number, its indentation and
# its text, trailing blanks removed.
struct YAMLLine
  number :: Int
  indent :: Int
  text   :: String
end

# The file as lines without comments or blank lines, and its raw lines, which a
# literal block reads.
struct YAMLSource
  name  :: String
  lines :: Vector{YAMLLine}
  raw   :: Vector{String}
end

"""
    readYAML(path)

The YAML file at `path` as nested values: a mapping keeps its keys' order, a
sequence is a `Vector{Any}`, and a scalar is an `Int`, a `Float64`, a `Bool`,
`nothing` or a `String`. It reads the YAML Cantera writes, not the whole
language, and refuses an anchor, an alias, a tag or a second document by name.
"""
readYAML(path::AbstractString) = parseYAML(read(path, String); source = path)

function parseYAML(text::AbstractString; source = "YAML")
  src = yamlSource(text, source)
  isempty(src.lines) && return nothing
  value, next = yamlNode(src, 1, src.lines[1].indent)
  next <= length(src.lines) &&
    yamlError(src, src.lines[next], "this line is outside the document's structure")
  return value
end

yamlError(src::YAMLSource, line::YAMLLine, msg...) =
  error("YAML ", src.name, ", line ", line.number, ": ", msg..., ": ", line.text)

function yamlSource(text, name)
  raw = String.(split(replace(text, "\r\n" => "\n"), '\n'))
  out = YAMLLine[]
  for (n, l) in enumerate(raw)
    lead = something(findfirst(!isspace, l), lastindex(l) + 1) - 1
    occursin('\t', l[1:lead]) &&
      error("YAML ", name, ", line ", n, ": a tab indents this line, which YAML forbids")
    body = rstrip(stripYAMLComment(l))
    isempty(strip(body)) && continue
    indent  = findfirst(!isspace, body) - 1
    content = String(body[indent + 1:end])
    if content == "---"
      isempty(out) && continue
      error("YAML ", name, ", line ", n, ": a second document is not read")
    end
    content == "..." && error("YAML ", name, ", line ", n, ": a document end marker is not read")
    push!(out, YAMLLine(n, indent, content))
  end
  return YAMLSource(String(name), out, raw)
end

# Whether the quote at index i of 'text' opens a quoted scalar: only where a
# scalar starts, at the start of the text or after a '[', '{', ',', ': ' or '- '.
# Inside a plain scalar a quote is a character, as in a species named O''(ox).
function opensQuote(text, i)
  j = prevind(text, i)
  while j >= 1 && text[j] == ' '
    j = prevind(text, j)
  end
  j < 1 && return true
  c = text[j]
  c in ('[', '{', ',') && return true
  return c in (':', '-') && j < prevind(text, i)
end

# Where the quoted scalar opening at index i of 'text' closes, or nothing.
function closingQuote(text, i)
  q = text[i]
  j = nextind(text, i)
  while j <= lastindex(text)
    if text[j] == '\\' && q == '"'
      j = nextind(text, nextind(text, j))
      continue
    end
    if text[j] == q
      q == '\'' && j < lastindex(text) && text[nextind(text, j)] == '\'' &&
        (j = nextind(text, nextind(text, j)); continue)
      return j
    end
    j = nextind(text, j)
  end
  return nothing
end

# The indices of 'text' outside quoted scalars, in order: a quoted scalar is
# skipped whole where it opens, and an unclosed one runs to the end.
function outsideQuotes(text)
  out = Int[]
  i = firstindex(text)
  while i <= lastindex(text)
    if text[i] in ('\'', '"') && opensQuote(text, i)
      j = closingQuote(text, i)
      j === nothing && return out, false
      i = nextind(text, j)
      continue
    end
    push!(out, i)
    i = nextind(text, i)
  end
  return out, true
end

# A line without its comment: '#' at the start or after a blank, outside quotes.
function stripYAMLComment(l)
  idx, _ = outsideQuotes(l)
  for i in idx
    l[i] == '#' && (i == firstindex(l) || isspace(l[prevind(l, i)])) && return l[1:prevind(l, i)]
  end
  return l
end

isSequenceItem(text) = !isempty(text) && first(text) == '-' && (length(text) == 1 || text[2] == ' ')

# The node beginning at line i, whose lines are indented by 'indent'.
function yamlNode(src, i, indent)
  line = src.lines[i]
  line.indent == indent || yamlError(src, line, "the indentation is not the block's")
  isSequenceItem(line.text) && return yamlSequence(src, i, indent)
  yamlKeyOf(src, line) !== nothing && return yamlMapping(src, i, indent)
  return yamlInline(src, i + 1, indent, line.text, line)
end

# A block sequence: items at 'indent', each '- ' and its node. An item's
# content starting on its dash's line is a node at its own column, its line
# shifted there in place, never to be read again as it was.
function yamlSequence(src, i, indent)
  items = Any[]
  lines = src.lines
  while i <= length(lines) && lines[i].indent == indent && isSequenceItem(lines[i].text)
    line = lines[i]
    rest = lstrip(line.text[2:end])
    if isempty(rest)
      i += 1
      i <= length(lines) && lines[i].indent > indent ||
        yamlError(src, line, "an empty sequence item is not read")
      item, i = yamlNode(src, i, lines[i].indent)
    else
      column   = line.indent + (length(line.text) - length(rest))
      lines[i] = YAMLLine(line.number, column, String(rest))
      item, i  = yamlNode(src, i, column)
    end
    push!(items, item)
  end
  return items, i
end

# A block mapping: keys at 'indent'.
function yamlMapping(src, i, indent)
  m = YAMLMapping()
  lines = src.lines
  while i <= length(lines) && lines[i].indent == indent
    line = lines[i]
    kv = yamlKeyOf(src, line)
    kv === nothing && yamlError(src, line, "a mapping's line has no key")
    key, rest = kv
    i += 1
    if isempty(rest)
      # The value is on the lines below: indented further, or a sequence at
      # the key's own indentation.
      value = nothing
      if i <= length(lines) &&
         (lines[i].indent > indent || (lines[i].indent == indent && isSequenceItem(lines[i].text)))
        value, i = yamlNode(src, i, lines[i].indent)
      end
    else
      value, i = yamlInline(src, i, indent, rest, line)
    end
    key in m.keys && yamlError(src, line, "the key '", key, "' appears twice in one mapping")
    push!(m.keys, key)
    push!(m.values, value)
  end
  return m, i
end

# A value that begins on 'line' as 'rest': a block scalar, a flow collection
# or a plain or quoted scalar, the last continuing on more deeply indented
# lines from line i on.
function yamlInline(src, i, indent, rest, line)
  rest = String(rest)
  checkYAMLNode(src, line, rest)
  first(rest) in ('|', '>') && return yamlBlockScalar(src, i, indent, rest, line)
  first(rest) in ('[', '{') && return yamlFlowLines(src, i, rest, line)
  while i <= length(src.lines) && src.lines[i].indent > indent
    rest *= " " * src.lines[i].text
    i += 1
  end
  return yamlScalar(src, line, rest), i
end

# An anchor, an alias or a tag where a node begins.
function checkYAMLNode(src, line, text)
  isempty(text) && return
  first(text) == '&' && yamlError(src, line, "an anchor is not read")
  first(text) == '*' && yamlError(src, line, "an alias is not read")
  first(text) == '!' && yamlError(src, line, "a tag is not read")
end

# 'key: rest' split at the first ': ' (or a final ':') outside quotes and
# brackets, or nothing where the line is no key.
function yamlKeyOf(src, line)
  text = line.text
  length(text) > 1 && text[1] == '?' && text[2] == ' ' &&
    yamlError(src, line, "a complex key ('? ') is not read")
  depth = 0
  idx, _ = outsideQuotes(text)
  for i in idx
    ch = text[i]
    if ch in ('[', '{')
      depth += 1
    elseif ch in (']', '}')
      depth -= 1
    elseif ch == ':' && depth == 0 && (i == lastindex(text) || text[nextind(text, i)] == ' ')
      key = String(strip(text[1:prevind(text, i)]))
      isempty(key) && return nothing
      rest = i == lastindex(text) ? "" : String(strip(text[nextind(text, i):end]))
      return yamlKeyText(src, line, key), rest
    end
  end
  return nothing
end

function yamlKeyText(src, line, key)
  checkYAMLNode(src, line, key)
  first(key) in ('\'', '"') && return yamlQuoted(src, line, key)
  return key
end

# A flow collection, joined over the lines its brackets are open on.
function yamlFlowLines(src, i, rest, line)
  text = rest
  while !flowBalanced(text)
    i <= length(src.lines) || yamlError(src, line, "a flow collection is not closed")
    text *= " " * src.lines[i].text
    i += 1
  end
  value, k = yamlFlow(src, line, text, 1)
  skipBlanks(text, k) <= lastindex(text) && yamlError(src, line, "text follows a flow collection")
  return value, i
end

function flowBalanced(text)
  idx, closed = outsideQuotes(text)
  closed || return false
  depth = 0
  for i in idx
    text[i] in ('[', '{') && (depth += 1)
    text[i] in (']', '}') && (depth -= 1)
  end
  return depth == 0
end

function skipBlanks(text, k)
  while k <= lastindex(text) && isspace(text[k])
    k = nextind(text, k)
  end
  return k
end

# The flow node of 'text' at index k, and the index after it.
function yamlFlow(src, line, text, k)
  k = skipBlanks(text, k)
  k <= lastindex(text) || yamlError(src, line, "a flow collection ends early")
  if text[k] == '['
    items = Any[]
    k = skipBlanks(text, nextind(text, k))
    text[k] == ']' && return items, nextind(text, k)
    while true
      item, k = yamlFlow(src, line, text, k)
      push!(items, item)
      k = skipBlanks(text, k)
      text[k] == ']' && return items, nextind(text, k)
      text[k] == ',' || yamlError(src, line, "a flow sequence's items are not separated by commas")
      k = skipBlanks(text, nextind(text, k))
      text[k] == ']' && return items, nextind(text, k)
    end
  elseif text[k] == '{'
    m = YAMLMapping()
    k = skipBlanks(text, nextind(text, k))
    text[k] == '}' && return m, nextind(text, k)
    while true
      j   = flowScalarEnd(text, k, true)
      key = yamlKeyText(src, line, String(strip(text[k:prevind(text, j)])))
      j <= lastindex(text) && text[j] == ':' ||
        yamlError(src, line, "a flow mapping's entry has no ':'")
      key in m.keys && yamlError(src, line, "the key '", key, "' appears twice in one mapping")
      value, k = yamlFlow(src, line, text, nextind(text, j))
      push!(m.keys, key)
      push!(m.values, value)
      k = skipBlanks(text, k)
      text[k] == '}' && return m, nextind(text, k)
      text[k] == ',' || yamlError(src, line, "a flow mapping's entries are not separated by commas")
      k = skipBlanks(text, nextind(text, k))
      text[k] == '}' && return m, nextind(text, k)
    end
  else
    j = flowScalarEnd(text, k, false)
    return yamlScalar(src, line, String(strip(text[k:prevind(text, j)]))), j
  end
end

# Where a flow scalar starting at k ends: at ',', ']' or '}', and for a key at a
# ':' that a blank or the collection follows; a quoted one at its closing quote.
function flowScalarEnd(text, k, isKey)
  if text[k] in ('\'', '"')
    j = closingQuote(text, k)
    return j === nothing ? lastindex(text) + 1 : skipBlanks(text, nextind(text, j))
  end
  j = k
  while j <= lastindex(text)
    ch = text[j]
    ch in (',', ']', '}') && return j
    isKey && ch == ':' && (j == lastindex(text) || text[nextind(text, j)] in (' ', ',', ']', '}')) &&
      return j
    j = nextind(text, j)
  end
  return j
end

# A literal ('|') or folded ('>') block scalar: the raw lines after the key's,
# blank or indented past the key, its indentation the first of them.
function yamlBlockScalar(src, i, indent, rest, line)
  style = rest[1]
  # The indicators after the style, in either order: a chomping sign, and a
  # digit giving the content's indentation past the parent's.
  chomp, digit = ' ', 0
  for c in rest[2:end]
    if c in ('-', '+') && chomp == ' '
      chomp = c
    elseif isdigit(c) && c != '0' && digit == 0
      digit = c - '0'
    else
      yamlError(src, line, "a block scalar's indicator is not read")
    end
  end
  body = String[]
  n = line.number + 1
  blockIndent = digit == 0 ? -1 : indent + digit
  while n <= length(src.raw)
    l = src.raw[n]
    if isempty(strip(l))
      push!(body, "")
    else
      lead = findfirst(!isspace, l) - 1
      lead > indent || break
      blockIndent < 0 && (blockIndent = lead)
      push!(body, l[blockIndent + 1:end])
    end
    n += 1
  end
  # Trailing blank lines are the chomping indicator's.
  trailing = 0
  while !isempty(body) && isempty(body[end])
    pop!(body)
    trailing += 1
  end
  text = style == '|' ? join(body, "\n") : foldLines(body)
  chomp == ' ' && !isempty(body) && (text *= "\n")
  chomp == '+' && (text *= "\n" ^ (trailing + 1))
  # Past every line the block took.
  while i <= length(src.lines) && src.lines[i].number < n
    i += 1
  end
  return text, i
end

# A folded block's lines: a break between two lines at the block's indentation
# folds to a blank, a blank line is a newline, and the breaks around a line
# indented further are kept.
function foldLines(body)
  out = IOBuffer()
  for (k, l) in enumerate(body)
    if k == 1
      print(out, l)
    elseif isempty(l)
      print(out, "\n")
    elseif isempty(body[k - 1])
      startswith(l, ' ') && print(out, "\n")
      print(out, l)
    elseif startswith(l, ' ') || startswith(body[k - 1], ' ')
      print(out, "\n", l)
    else
      print(out, " ", l)
    end
  end
  return String(take!(out))
end

# A scalar's value by YAML 1.2's core schema; a quoted one is a string.
function yamlScalar(src, line, text::String)
  checkYAMLNode(src, line, text)
  !isempty(text) && first(text) in ('\'', '"') && return yamlQuoted(src, line, text)
  text in ("null", "Null", "NULL", "~", "") && return nothing
  text in ("true", "True", "TRUE") && return true
  text in ("false", "False", "FALSE") && return false
  occursin(r"^[-+]?[0-9]+$", text) && return parse(Int, text)
  occursin(r"^[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?$", text) &&
    return parse(Float64, text)
  text in (".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF") && return Inf
  text in ("-.inf", "-.Inf", "-.INF") && return -Inf
  text in (".nan", ".NaN", ".NAN") && return NaN
  return text
end

function yamlQuoted(src, line, text::String)
  q = first(text)
  length(text) >= 2 && last(text) == q || yamlError(src, line, "a quoted scalar is not closed")
  body = text[nextind(text, 1):prevind(text, lastindex(text))]
  return q == '\'' ? replace(body, "''" => "'") : unescape_string(body)
end
