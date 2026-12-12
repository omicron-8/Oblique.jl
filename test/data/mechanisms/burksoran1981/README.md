# Burks and Oran's hydrogen mechanism, as Oran et al. took it

The H2-O2 mechanism of Burks and Oran (1981), "A computational study of the
chemical kinetics of hydrogen combustion", NRL Memorandum Report 4446, Table 1,
without its five ozone pairs: the mechanism of Oran, Weber, Stefaniw, Lefebvre
and Anderson's (1998) two-dimensional H2-O2-Ar detonation, 8 species and 48
reactions, whose reference it is. Read from the DTIC scan (ADA094348), pages
29-30, at 400 dpi.

- `burksoran1981.inp`: the table's 24 pairs without ozone (its pairs 7, 13, 16,
  21 and 29 dropped), each forward and reverse rate as the table states it, an
  irreversible reaction of its own, in its own units (`REACTIONS MOLECULES
  KELVINS`: `k = A T^B exp(-C/T)`, A in cm^3/(molecule s), or cm^6/(molecule^2
  s) for three molecules). Every third body at efficiency one: the report
  presumes "a heavy inert species such as argon". The thermodynamics are
  Chemkin's 1986 database's, built on the JANAF tables the report took its
  equilibrium constants from.
- `burksoran1981.yaml`: what `ck2yaml` makes of it, written by
  `test/data/cantera/make.py`.

Read otherwise than printed: equation 4 as H + HO2 = O + H2O (printed H + H2,
which does not balance; the third channel of H + HO2), equation 12 as
HO + H2O2 = HO2 + H2O (printed HO2 + H2), the forward C of 3 as 9.50(+02)
(printed 9.50(+-2)) and the reverse C of -22 as 4.83(+04) (printed 4.83(-04)).

Each pair against the equilibrium constant of these thermodynamics, ln(kf/kr)
- ln Kc from 500 to 3000 K: within 0.2 for most; a + delta/T, delta 1100 to
1300 K and a about 0.25, wherever HO2 appears, positive with it among the
reactants and negative among the products, the report's HO2 the JANAF tables'
of before its heat of formation fell by about 2.5 kcal/mol; and pair 26,
O + H + M = OH + M, a factor of about 50 at every temperature, as printed.
The reactions run as printed, so the mechanism's equilibrium is its own.
