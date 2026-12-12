# GRI-Mech 3.0

The natural-gas mechanism of Smith, Golden, Frenklach, Moriarty, Eiteneer,
Goldenberg, Bowman, Hanson, Song, Gardiner, Lissianski and Qin (1999): 53
species and 325 reactions, in Chemkin's format as its authors publish it.

- `grimech30.dat`, `thermo30.dat`, `transport.dat`: downloaded unchanged on
  2026-11-19 from
  http://combustion.berkeley.edu/gri-mech/version30/files30/, the
  mechanism's home page http://combustion.berkeley.edu/gri-mech/, which asks
  that it be cited by that page. Cantera ships the same mechanism as its
  `gri30.yaml`.
- `gri30.yaml`: what Cantera 3.1's `ck2yaml` makes of the three, written by
  `test/data/cantera/make.py`.

The suite reads both forms and requires them to give the same mechanism bit
for bit (`test/unit/mechanisms.jl`).
