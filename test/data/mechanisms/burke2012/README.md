# Burke et al.'s hydrogen mechanism

The H2/O2 mechanism of Burke, Chaos, Ju, Dryer and Klippenstein (2012),
"Comprehensive H2/O2 kinetic model for high-pressure combustion", Int. J.
Chem. Kinet. 44, 444-474, version 6-10-2011 as its authors distribute it
(https://burke.me.columbia.edu/content/mechanisms-and-downloads), with N2 the
bath gas of its falloff reaction H + O2 (+M) = HO2 (+M), as distributed. It is
the mechanism of Berger, Attili and Pitsch's (2022) lean hydrogen flames.

- `burke2012.inp`: the mechanism cut to the nine species of hydrogen in air,
  as Berger et al. take it: the elements AR, HE and C, the species AR, HE, CO
  and CO2 with their thermodynamics, the reactions H2+AR, H2+HE, O+O+AR and
  O+O+HE, and those species' collision efficiencies removed. For a mixture of
  H, O and N it is the published mechanism. 23 reactions.
- `tran.dat`: the distributed transport data's lines for the nine species;
  the pair fits it appends after its END, which Chemkin's format does not
  define, are left out.
- `burke2012.yaml`: what `ck2yaml` makes of the two, written by
  `test/data/cantera/make.py`.

Oblique's two readers give one mechanism from them.
