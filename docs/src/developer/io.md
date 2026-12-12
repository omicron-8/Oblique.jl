# File formats

```@meta
CurrentModule = Oblique
```

Two formats with one job each: VTK writes what a picture needs, owned
cells, possibly decimated or in single precision; the restart file writes what a
continuation needs, every bit of `U`, the clock and a durable name per cell.
Two writers rather than one with a mode is what leaves the picture free to be
lossy.

## VTK

**Arrays are raw binary in an appended section**, 40 to 83 times faster to write
than ASCII. An array is described once, as a `VTKArray` of items and a value per
item, and declared through a `VTKWriter`, which records where each declaration's
offset attribute sits and back-patches it once the payload has landed, so the
offset and the bytes come from one list and cannot disagree. **`:ascii` is the
gate**, not a compatibility option: a wrong offset leaves the XML well formed
and the picture garbage, so the suite writes each file every way and requires
exact agreement, `%.17g` round-tripping a `Float64`. The header type is always
`UInt64`, since VTK's `UInt32` default silently truncates past 4 GB, and every
value goes through `htol`. `:compressed` is VTK's zlib in 32 768-byte blocks at
level 6, its per-block length header reserved and back-patched.
`precision = :single` is refused, collectively and before anything is written,
when a coordinate's `Float32` spacing exceeds 1% of the finest cell: `eps` is
relative, so far from the origin a coordinate can be spaced wider than a cell.

**Every writer emits owned cells only**, so pieces tile the domain, and a master
file must declare exactly the arrays its pieces do: the octree's master once
lacked the `level` array its pieces carried. The box writes `.vtr`, its piece the
owned box at its global extent; the unstructured grid `.vtu` with every vertex,
halo and ghost ones included, cheaper than renumbering; the octree `.vtu` with
points per cell, avoiding a shared vertex list that hanging nodes would need
deduplicated, at the cost of ``2^D`` copies of the geometry, which is where
compression pays.

**Decimation is the mesh's property.** Dropping an octree's fine leaves leaves
holes, so what stands in for them is constructed, and the only value it can carry
is the volume-weighted mean: `LevelCap` is the regrid's own restriction, a
correction about the first leaf, so a uniform field caps to itself exactly.
Striding a box leaves a coarser box, so a sample suffices: `Stride` takes the
middle cell of each block cut from the global index, so pieces tile one lattice
and the picture is not displaced; `Slice` keeps a degenerate direction at the
cell's centre rather than dropping it, which would rotate the picture. A capped
cell can straddle ranks: the rank holding its lowest corner gathers the others'
leaves and sums in Morton order, the serial order, since partial sums would
differ in the last bit. Whether a rank holds a whole capped cell is decided by
integer counting, no tolerance.

**One file** from a decomposed run is the serial file byte for byte: the gate is
`cmp`. Its order is the serial writer's, extent order for a `.vtr`, `mortonId`
order for a `.vtu`. The transport is `exchangeCells!` to rank 0: a `.vtr` sends
values alone, the extents placing them; a `.vtu` sends `(level, ijk)` as exact
`Float64`s beside the values, since the arena is `Float64`. One file is the
default when decimated and pieces otherwise, and is refused above 1 GiB on rank
0. There is none for an unstructured grid, whose vertex list a gather would have
to renumber.

## The restart file

**The container**: an 8-byte magic, `OBLQRS\r\n`, whose CR LF a text-mode
transfer corrupts, caught as a named refusal; a version; a byte-order mark; typed
sections; and a directory at the end, written from the offsets measured on the
way past. Sections are addressed by name, so adding one needs no version bump;
the version is for a change in what a name means. Each section carries a CRC32,
which catches a corrupted file of the right length; its input is chunked, since
zlib's length argument wraps past 4 GB. Records are contiguous per cell, the
transpose of `U`'s layout, so a rank's cells are runs. **Scalars are text**, an
`info` section of `key = value` lines in `%.17g`, holding nothing that varies
between two runs that should give the same file: no timestamp, host or rank
count.

**The mesh is the key array.** An octree's key is its packed `(code, level)`,
from which `octreeUnkey` recovers the leaf, 8 bytes against the `.vtu`'s 192 a 3D
cell. A box needs `N`, `x0`, `x1` and a graded axis's faces; an unstructured grid
nothing. The file stores a mesh only where the solution determines it, and
elsewhere checks the driver rebuilt the same one. Cells are written in ascending
`domainCellId`, with the keys beside the state, so pieces reassemble into the
serial file and a reader checks the order rather than trusting it. On a cut mesh
the file names owned leaves, covered ones included, since a key array omitting
them is not a tiling.

**What is not in it**: `V`, gradients, halos, ghosts, the cut geometry, and the
body and equation, which are recorded only to verify: the equation as its
`equationSignature`, by name without a module and without the backend; the
body as its distance and tag at 64 probe points from a hand-rolled generator,
stored with their answers, since Julia's random stream is not stable across
versions. A scheme's kept state, PISO's face flux and BDF2's previous level, is a
`SchemeState` of named face arrays, cell arrays and numbers; a face between two
cells is keyed by their identities, a face on the domain's edge by its inside
cell and its place in that cell's list of faces, which every rank count shares.

**Reading** matches cells by key, a merge walk of two ascending lists, so one
file and sixteen pieces read alike, on any rank count. Two counts say the file
and the mesh are the same domain, reduced before any rank refuses. `restartGrid`
rebuilds an octree from the union of the pieces' keys, re-sorted on
`octreeSortKey`, since the file ascends in identity and the builder wants Morton
order. The gate: stop, write, rebuild, read, continue, and get the uninterrupted
run bit for bit, across rank counts both ways.

**One shared file** is the one-rank run's bytes, so the reader needs nothing. A
restart cannot be decimated, so it is not gathered: every rank writes its own
cells into disjoint byte ranges of one file, its cells falling in one to four
stretches, since the file ascends in identity while the partition cuts the
Morton curve. `restartGlobalOrder` gathers the keys, 8 bytes a cell, and every
rank derives the same order by merge walks. Three phases, each ended by a reduced
failure flag rather than a barrier, so a rank that raised does not hang the
others; ranks close their handles before the checksum, for close-to-open
consistency on a network file system. The checksum is rank 0 reading the payload
back, since zlib's `crc32_combine` takes a 32-bit length on Windows; it is also
the proof that every rank's bytes arrived. `scatterSection!` streams a section in
blocks, so a rank reading a shared file holds one block, not the global state.
