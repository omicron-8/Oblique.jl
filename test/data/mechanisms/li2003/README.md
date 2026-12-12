# Li, Zhao, Kazakov & Dryer's hydrogen mechanism

The hydrogen-oxygen mechanism of Li, Zhao, Kazakov and Dryer (2004), "An
updated comprehensive kinetic model of hydrogen combustion", Int. J. Chem.
Kinet. 36:566-575, first presented at the Fall Technical Meeting of the
Eastern States Section of the Combustion Institute, 2003: 13 species, 9 of
them reacting, and 25 reactions, in Chemkin's format with its thermodynamics
inline. As its authors ask, the falloff of H + O2 (+M) is set for nitrogen as
the main bath gas.

- `Li_2003.inp`, `tran.dat`: as the user keeps them, copied unchanged on
  2026-11-20; the thermodynamic and transport data are those of the
  pencil-code's sample `0d-tests/chemistry_H2_ignition_rkf`.
- `li2003.yaml`: what Cantera 3.1's `ck2yaml` makes of the two, written by
  `test/data/cantera/make.py`.

The suite reads both forms and requires them to give the same mechanism bit
for bit (`test/unit/mechanisms.jl`).
