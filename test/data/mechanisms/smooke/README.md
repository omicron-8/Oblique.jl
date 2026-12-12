# Smooke's skeletal methane mechanism

The skeletal methane-air mechanism of Smooke and Giovangigli (1991),
"Formulation of the premixed and nonpremixed test problems", in M. D. Smooke
(ed.), Reduced Kinetic Mechanisms and Asymptotic Approximations for
Methane-Air Flames, Lecture Notes in Physics 384, Springer, pp. 1-28: 16
species and 35 irreversible reactions, in Chemkin's format.

- `smooke.inp`, `thermo.dat`, `tran.dat`: the user's copy of the mechanism,
  thermodynamic database and transport data, with two changes made on
  2026-11-21 so Cantera 3.1's `ck2yaml` reads them: the input file's
  `SPECIE` keyword spelled `SPECIES`, and the database cut to the
  mechanism's 16 species, its condensed and malformed entries left out. Oblique
  reads the original files as they are.
- `smooke.yaml`: what `ck2yaml` makes of the three, written by
  `test/data/cantera/make.py`.

The flames of `test/data/cantera/flames` are made on it.
