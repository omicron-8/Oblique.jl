# Every kind of reaction

A mechanism written for the suite, not for any flame: every kind of reaction
the readers take, on 16 species of GRI-Mech 3.0 with its thermodynamics. Its
rates are invented around GRI-Mech 3.0's and balanced in the elements.

- `kinds.inp`: elementary, irreversible and stated-reverse reactions, three
  bodies with efficiencies and an explicit one, falloff by Lindemann, Troe of
  three and four parameters and SRI of three and five, with M and with an
  explicit collider, a chemically activated reaction, PLOG with a pressure
  stated twice, a Chebyshev rate and a pair of duplicates, in Chemkin's
  default units.
- `kindsUnits.inp`: the same in kelvins and molecules; `kindsKJ.inp` in
  kilojoules per mole, its activation energies converted.
- `*.yaml`: what Cantera 3.1's `ck2yaml` makes of each, written by
  `test/data/cantera/make.py`.
