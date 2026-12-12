#!/bin/bash
# Regenerates the OpenFOAM meshes the examples read, from the dictionaries
# beside them, with OpenFOAM 10 (in WSL here):
#
#     bash examples/meshes/make.sh
#
# Each case keeps its mesh, compressed, in 'constant/polyMesh'. The work is
# done in a temporary directory, and only the mesh is copied back.

source /opt/openfoam10/etc/bashrc > /dev/null 2>&1
command -v blockMesh > /dev/null || { echo "OpenFOAM 10 is not on the path"; exit 1; }
set -e

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
TUTORIAL=$FOAM_TUTORIALS/incompressible/icoFoam/cavity/cavity

# Copy a case's dictionaries into the work directory and enter it. The schemes
# and solution dictionaries, which snappyHexMesh reads, are the tutorial's.
prepare() {
  mkdir -p "$WORK/$1/constant"
  cp -r "$HERE/$1/system" "$WORK/$1/"
  cp "$TUTORIAL/system/fvSchemes" "$TUTORIAL/system/fvSolution" "$WORK/$1/system/"
  cd "$WORK/$1"
}

# The five files of the mesh, back beside the dictionaries.
finish() {
  rm -rf "$HERE/$1/constant/polyMesh"
  mkdir -p "$HERE/$1/constant/polyMesh"
  for f in points faces owner neighbour boundary; do
    for g in constant/polyMesh/$f constant/polyMesh/$f.gz; do
      if [ -f "$g" ]; then cp "$g" "$HERE/$1/constant/polyMesh/"; fi
    done
  done
  checkMesh > log.checkMesh 2>&1 || true
  echo "$1: $(grep -m1 '^    cells:' log.checkMesh | tr -s ' ')"
}

# Woodward and Colella's forward-facing step, at the cells of OpenFOAM's
# rhoCentralFoam tutorial; the dictionary is Oblique's and makes the tutorial's
# mesh, line for line.
prepare forwardStep
blockMesh > log.blockMesh 2>&1
finish forwardStep

# A sphere in a cube: blockMesh's cube of unit cells, then snappyHexMesh, an
# eighth and a sixteenth of a diameter at the wall.
for sphere in sphereD8 sphereD16; do
  prepare $sphere
  blockMesh > log.blockMesh 2>&1
  snappyHexMesh -overwrite > log.snappyHexMesh 2>&1
  finish $sphere
done

rm -rf "$WORK"
