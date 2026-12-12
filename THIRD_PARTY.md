# Third-party material

Oblique's code, documentation and examples, and the data written or generated
for them, are under the MIT license in `LICENSE`. The files below come from
elsewhere. They are here so the tests and examples can hold the code to
published results, and they keep their own authors' terms, which the MIT
license does not replace. Each folder's README says where its files came from
and how they were made.

## Cantera's data files: `test/data/cantera/files-3.1.0/`

Fourteen data files of Cantera 3.1.0, those holding an ideal-gas phase,
unchanged from the released package. They are distributed under Cantera's
license, the BSD 3-clause license, whose text is `License.txt` beside them.
Some hold mechanisms by other authors, named in each file's description, as
Cantera distributes them.

Everything else in `test/data/cantera/` is Oblique's own: the results
`make.py` computed with Cantera, kept as text.

## Reaction mechanisms: `test/data/mechanisms/`

Published mechanisms, as their authors distribute them or transcribed from
their publications. Their authors ask that they be cited; the references are
in each folder's README. The `*.yaml` files are what Cantera's `ck2yaml` makes
of the Chemkin files beside them.

- `gri30/`: GRI-Mech 3.0, Smith, Golden, Frenklach et al. (1999). The three
  Chemkin files are unchanged from
  http://combustion.berkeley.edu/gri-mech/version30/files30/; the mechanism's
  home page, http://combustion.berkeley.edu/gri-mech/, gives its disclaimer
  and asks that it be cited.
- `li2003/`: Li, Zhao, Kazakov and Dryer (2004), Int. J. Chem. Kinet. 36,
  566-575. The mechanism file carries its authors' copyright notice
  (Princeton University, 2003); its thermodynamic and transport data are
  those of the Pencil Code's sample `0d-tests/chemistry_H2_ignition_rkf`.
- `burke2012/`: Burke, Chaos, Ju, Dryer and Klippenstein (2012), Int. J. Chem.
  Kinet. 44, 444-474, version 6-10-2011 as distributed at
  https://burke.me.columbia.edu/content/mechanisms-and-downloads, cut to the
  nine species of hydrogen in air.
- `smooke/`: Smooke and Giovangigli (1991), in Lecture Notes in Physics 384,
  Springer: the mechanism transcribed from the book, with a thermodynamic
  database and transport data in Chemkin's format.
- `burksoran1981/`: Burks and Oran (1981), NRL Memorandum Report 4446,
  transcribed from the report, with thermodynamic data from Chemkin's 1986
  database.

`kinds/` is Oblique's own, written for the tests.

## Channel-flow DNS profiles: `test/data/channel/`

Mean velocity profiles, two columns of each file, from the database of the
University of Texas at Austin (https://turbulence.oden.utexas.edu): Lee and
Moser (2015), J. Fluid Mech. 774, 395-415, and Moser, Kim and Mansour (1999),
Phys. Fluids 11, 943-945, each cited in its file's header.

## Meshes made with OpenFOAM: `test/data/openfoam/`, `examples/meshes/`

The dictionaries are Oblique's own. The meshes, cell volumes, cell centres and
checkMesh reports beside them are what OpenFOAM 10's utilities wrote from
those dictionaries, run by each folder's `make.sh`, with OpenFOAM's file
header. The forward step's mesh has the cells of OpenFOAM's rhoCentralFoam
tutorial, Woodward and Colella's (1984) geometry.

This offering is not approved or endorsed by OpenCFD Limited, producer and
distributor of the OpenFOAM software via www.openfoam.com, and owner of the
OPENFOAM® and OpenCFD® trade marks. Ansys Fluent is a trademark of ANSYS, Inc.
Both are named here only to identify the file formats Oblique reads.

## Published reference values

The examples compare against measurements and simulations from the literature,
quoted in their headers and code with their sources, as
`docs/src/references.bib` lists them.
