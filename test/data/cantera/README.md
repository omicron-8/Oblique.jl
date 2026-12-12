# Cantera's fixtures

Every number from outside that the chemistry is held to comes from Cantera,
made once by `make.py` here and kept as text; the suite never loads Cantera.
Run it by hand with a released Cantera 3 (3.1.0 made these):

    python test/data/cantera/make.py

- `files-3.1.0/`: the data files of Cantera 3.1.0 that hold an ideal-gas
  phase, unchanged from the installed package. Cantera's license,
  BSD-3-Clause, covers them; its text, from the same package, is
  `files-3.1.0/License.txt`.
- `yaml.txt`: each YAML file's parse by ruamel.yaml, Cantera's own YAML
  library, as a leaf count and the SHA-256 of a canonical dump, which the
  suite's reader must reproduce exactly.
- `phases.txt`: every ideal-gas phase of those files, its species in
  Cantera's order.
- `thermo/`: species' molar masses and cp, h and s from 200 K to 5000 K, from
  Cantera's species objects.
- `mixtures/`: mixtures' cp, cv, h, e and molar mass per kilogram.
- `reactions.txt`: every reaction of every ideal-gas phase with kinetics in
  those files and in the YAML `ck2yaml` makes of `test/data/mechanisms`, as
  Cantera reads it, in its units: type, reversibility, duplicate flag,
  reactants and products, third body and efficiencies, and the rate's
  parameters.

- `rates/`: at states of random temperature, pressure and composition, and
  at equilibrium states, Cantera's concentrations, each reaction's forward
  and reverse constants, equilibrium constant and rates of progress, and each
  species' production rate, for GRI-Mech 3.0, Li et al.'s mechanism,
  Cantera's h2o2 and the mechanism of every kind.

- `reactors/`: constant-volume adiabatic reactors of hydrogen and of methane
  in air, integrated at rtol 1e-13: their ignition delays, their states at
  fractions of them, and the equilibrium at their density and energy.

`make.py` also writes the YAML of each Chemkin mechanism in
`test/data/mechanisms` through `ck2yaml`, without the date it stamps, so a
file made again is the same file.

A fixture that moves when a later Cantera remakes it is a finding to explain,
not a file to update.
