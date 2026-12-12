#!/bin/bash
# Regenerates the OpenFOAM meshes the tests read, from the dictionaries beside
# them, with OpenFOAM 10 (in WSL here):
#
#     bash test/data/openfoam/make.sh
#
# Each fixture keeps its mesh in 'constant/polyMesh', OpenFOAM's own cell
# volumes and centres in '0/V' and '0/C', and what checkMesh reports in
# 'checkMesh.log'. The work is done in a temporary directory, and only those
# files are copied back.

source /opt/openfoam10/etc/bashrc > /dev/null 2>&1
command -v blockMesh > /dev/null || { echo "OpenFOAM 10 is not on the path"; exit 1; }
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
TUTORIAL=$FOAM_TUTORIALS/incompressible/icoFoam/cavity/cavity

# Copy a fixture's dictionaries into the work directory and enter it. The
# schemes and solution dictionaries are the tutorial's, and the time directory
# empty: postProcess needs both.
prepare() {
  mkdir -p "$WORK/$1/constant" "$WORK/$1/0"
  cp -r "$HERE/$1/system" "$WORK/$1/"
  cp "$TUTORIAL/system/fvSchemes" "$TUTORIAL/system/fvSolution" "$WORK/$1/system/"
  cd "$WORK/$1"
}

# Copy a mesh's files back: the five a polyMesh is, compressed or not, and the
# addressing a processor's piece adds.
copyMesh() {
  rm -rf "$2"
  mkdir -p "$2"
  for f in points faces owner neighbour boundary cellProcAddressing faceProcAddressing \
           pointProcAddressing; do
    for g in "$1/$f" "$1/$f.gz"; do
      if [ -f "$g" ]; then cp "$g" "$2/"; fi
    done
  done
}

# OpenFOAM's own geometry and checkMesh's report, then the mesh, back beside
# the dictionaries. The log loses its banner and timings, which change from one
# run to the next.
finish() {
  postProcess -func writeCellVolumes > log.V 2>&1
  postProcess -func writeCellCentres > log.C 2>&1
  checkMesh -allGeometry -allTopology > log.checkMesh 2>&1 || true
  copyMesh constant/polyMesh "$HERE/$1/constant/polyMesh"
  rm -rf "$HERE/$1/0"
  mkdir -p "$HERE/$1/0"
  cp 0/V 0/C "$HERE/$1/0/"
  sed -n '/^Create time/,$p' log.checkMesh | grep -v "ExecutionTime" > "$HERE/$1/checkMesh.log"
  echo "$1: $(grep -m1 '^    cells:' log.checkMesh | tr -s ' ')"
}

# A blockMesh, in ASCII.
prepare cavity2D
blockMesh > log.blockMesh 2>&1
finish cavity2D

# The same mesh rewritten in binary, and compressed.
for variant in cavity2DBinary cavity2DCompressed; do
  prepare $variant
  cp -r "$WORK/cavity2D/constant/polyMesh" constant/
  foamFormatConvert -constant > log.convert 2>&1
  copyMesh constant/polyMesh "$HERE/$variant/constant/polyMesh"
  echo "$variant: $(ls constant/polyMesh | tr '\n' ' ')"
done

# Curved and graded.
prepare curved2D
blockMesh > log.blockMesh 2>&1
finish curved2D

prepare box3D
blockMesh > log.blockMesh 2>&1
finish box3D

# Polyhedra: a corner of a cube split by refineHexMesh, then the dual.
prepare polyhedra3D
blockMesh > log.blockMesh 2>&1
topoSet > log.topoSet 2>&1
refineHexMesh corner -overwrite > log.refineHexMesh 2>&1
polyDualMesh 60 -overwrite > log.polyDualMesh 2>&1
finish polyhedra3D

# Polygons: the dual's side z = 0, extruded one cell thick.
prepare polygons2D
extrudeMesh > log.extrudeMesh 2>&1
foamDictionary -entry entry0/zmin/type -set empty constant/polyMesh/boundary > /dev/null
foamDictionary -entry entry0/zmax/type -set empty constant/polyMesh/boundary > /dev/null
finish polygons2D

prepare cyclic2D
blockMesh > log.blockMesh 2>&1
finish cyclic2D

prepare uniformBox3D
blockMesh > log.blockMesh 2>&1
finish uniformBox3D

# Prisms: the dual's side z = 0, extruded three layers deep.
prepare prisms3D
extrudeMesh > log.extrudeMesh 2>&1
finish prisms3D

# Curved and graded blocks as blockMesh makes them: an arc under a straight
# side, a polyline beside an arc stated against its block's axis, and skewed
# blocks with an arc on an outer edge and one on an edge four blocks share.
for fixture in bump2D polyLine2D skewed3D; do
  prepare $fixture
  blockMesh > log.blockMesh 2>&1
  finish $fixture
done

# Skewed polyhedra: a blockMesh, the cell set its topoSetDict names split by
# refineHexMesh, then the dual, written compressed; the mesh and checkMesh's
# report only, and the owner of each cell OpenFOAM chose where the fixture has
# a decomposeParDict.
dualOfRefined() {
  prepare $1
  blockMesh > log.blockMesh 2>&1
  topoSet > log.topoSet 2>&1
  refineHexMesh $2 -overwrite > log.refineHexMesh 2>&1
  polyDualMesh 60 -overwrite > log.polyDualMesh 2>&1
  checkMesh > log.checkMesh 2>&1 || true
  copyMesh constant/polyMesh "$HERE/$1/constant/polyMesh"
  if [ -f system/decomposeParDict ]; then
    rm -rf constant/polyMesh/refinementHistory* constant/polyMesh/sets
    decomposePar -cellDist > log.decomposePar 2>&1
    cp constant/cellDecomposition* "$HERE/$1/constant/"
  fi
  sed -n '/^Create time/,$p' log.checkMesh | grep -v "ExecutionTime" > "$HERE/$1/checkMesh.log"
  echo "$1: $(grep -m1 '^    cells:' log.checkMesh | tr -s ' ')"
}

# Three refinements of the polyhedra, a corner refined; and three of periodic
# polyhedra, each side cyclic with its opposite and the middle refined.
for n in 4 8 16; do
  dualOfRefined dualCube$n corner
done
for n in 4 8 16; do
  dualOfRefined cyclicCube$n middle
done

# A decomposed case: the whole mesh, the owner of each cell OpenFOAM chose,
# and each processor's piece.
copyPieces() {
  decomposePar -cellDist > log.decomposePar 2>&1
  copyMesh constant/polyMesh "$HERE/$1/constant/polyMesh"
  cp constant/cellDecomposition* "$HERE/$1/constant/"
  for p in processor*; do
    rm -rf "$HERE/$1/$p"
    copyMesh $p/constant/polyMesh "$HERE/$1/$p/constant/polyMesh"
  done
  echo "$1: $(ls -d processor* | tr '\n' ' ')"
}

# The cavity in four pieces by scotch.
prepare decomposed2D
blockMesh > log.blockMesh 2>&1
copyPieces decomposed2D

# dualCube8's polyhedra in four quarters.
prepare decomposed3D
blockMesh > log.blockMesh 2>&1
topoSet > log.topoSet 2>&1
refineHexMesh corner -overwrite > log.refineHexMesh 2>&1
polyDualMesh 60 -overwrite > log.polyDualMesh 2>&1
rm -rf constant/polyMesh/refinementHistory* constant/polyMesh/sets
copyPieces decomposed3D

rm -rf "$WORK"
