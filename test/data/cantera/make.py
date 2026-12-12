"""
The fixtures for Oblique's mixture thermodynamics and its YAML reader, made by
Cantera. Run by hand with a released Cantera 3, never by the suite:

    python test/data/cantera/make.py            # the fixtures
    python test/data/cantera/make.py --dump DIR # ...and every canonical YAML dump into DIR

It writes, beside itself:

  yaml.txt        for every YAML file under files-*/ and test/data/mechanisms,
                  its canonical dump's leaf count and SHA-256: the file as
                  ruamel.yaml, Cantera's own YAML library, loads it, flattened
                  to a line a node, a path, a type and a value, floats as their
                  64-bit patterns and strings as their UTF-8 bytes in hex, so
                  the suite's reader is held to the same parse exactly;
  phases.txt      every ideal-gas phase of the files under files-*/, its species
                  in Cantera's order;
  thermo/*.txt    each ideal-gas phase's species: molar mass, the range of its
                  fit, and cp, h and s at temperatures from 200 K to 5000 K,
                  from Cantera's species objects, molar and in SI units;
  transport/*.txt each species' and pair's transport fits under Cantera's
                  fits and its Chemkin mode, and the species' and mixture's
                  properties at random states;
  thermal/*.txt   each light species' pairs' fits of A*, B* and C* under
                  Cantera's fits and its Chemkin mode, and at random states
                  Chemkin's mixture-averaged thermal diffusion ratios from them
                  and Cantera's multicomponent thermal diffusion coefficients;
  flames/*.txt    freely propagating premixed flames of hydrogen and methane
                  in air, their speed at three refinements and their profiles;
  detonations/*.txt  a mixture's Chapman-Jouguet detonation from Cantera's
                  equilibrium, its von Neumann state and its ZND structure.

    python test/data/cantera/make.py detonations   # the detonations alone
    python test/data/cantera/make.py cvodes        # test/stiffbench.jl's twin, printed

The last times Cantera's CVODES on the reactors' ignitions as a split step
restarts a cell's reactor, the twin of 'test/stiffbench.jl'; it writes
nothing, a time being the machine's.

It also makes test/data/mechanisms/gri30/gri30.yaml from the Chemkin files
beside it with ck2yaml. Each output names the Cantera that made it. A fixture
that moves when a later Cantera remakes it is a finding to explain.
"""

import glob
import hashlib
import os
import struct
import sys
import time

import cantera as ct
import numpy as np
from ruamel.yaml import YAML
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.dirname(HERE)
MECHANISMS = os.path.join(DATA, "mechanisms")

TEMPERATURES = [200.0, 250.0, 298.15, 300.0, 400.0, 500.0, 700.0, 999.0, 1000.0, 1001.0,
                1200.0, 1500.0, 2000.0, 2500.0, 3000.0, 3499.0, 3500.0, 4000.0, 5000.0]


def canonical(node, path, out):
    """The node and everything under it, a line each, in document order."""
    if isinstance(node, dict):
        out.append(f"{path}\tmap\t{len(node)}")
        for k, v in node.items():
            canonical(v, f"{path}/k{str(k).encode('utf-8').hex()}", out)
    elif isinstance(node, list):
        out.append(f"{path}\tseq\t{len(node)}")
        for i, v in enumerate(node):
            canonical(v, f"{path}/i{i}", out)
    elif isinstance(node, bool):
        out.append(f"{path}\tbool\t{'true' if node else 'false'}")
    elif isinstance(node, int):
        out.append(f"{path}\tint\t{node}")
    elif isinstance(node, float):
        out.append(f"{path}\tfloat\t{struct.pack('>d', node).hex()}")
    elif node is None:
        out.append(f"{path}\tnull\t")
    else:
        out.append(f"{path}\tstr\t{str(node).encode('utf-8').hex()}")


def yamlFixtures(dump):
    loader = YAML(typ="safe")
    files = sorted(glob.glob(os.path.join(HERE, "files-*", "*.yaml")) +
                   glob.glob(os.path.join(MECHANISMS, "*", "*.yaml")))
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as h:
            doc = loader.load(h)
        out = []
        canonical(doc, "", out)
        text = "\n".join(out) + "\n"
        rel = os.path.relpath(f, DATA).replace(os.sep, "/")
        rows.append(f"{rel}\t{len(out)}\t{hashlib.sha256(text.encode('utf-8')).hexdigest()}")
        if dump:
            target = os.path.join(dump, rel.replace("/", "__") + ".txt")
            with open(target, "w", encoding="utf-8", newline="\n") as h:
                h.write(text)
    with open(os.path.join(HERE, "yaml.txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write(f"# made by make.py with Cantera {ct.__version__} and ruamel.yaml\n")
        h.write("# file\tleaves\tsha256 of the canonical dump\n")
        h.write("\n".join(rows) + "\n")


def thermoFixture(name, path, phase):
    gas = ct.Solution(path, phase)
    rows = [f"# {os.path.relpath(path, DATA).replace(os.sep, '/')} phase {phase}, "
            f"made by make.py with Cantera {ct.__version__}",
            "# species, molar mass in kg/mol, the fit's range in K, then a line a "
            "temperature: T, cp in J/(mol K), h in J/mol, s in J/(mol K) at the reference pressure",
            "temperatures " + " ".join(f"{T:.17g}" for T in TEMPERATURES)]
    for sp in gas.species():
        th = sp.thermo
        rows.append(f"species {sp.name} {sp.molecular_weight / 1000:.17g} "
                    f"{th.min_temp:.17g} {th.max_temp:.17g} {th.reference_pressure:.17g}")
        for T in TEMPERATURES:
            rows.append(f"{T:.17g} {th.cp(T) / 1000:.17g} {th.h(T) / 1000:.17g} {th.s(T) / 1000:.17g}")
    os.makedirs(os.path.join(HERE, "thermo"), exist_ok=True)
    with open(os.path.join(HERE, "thermo", name + ".txt"), "w", encoding="utf-8",
              newline="\n") as h:
        h.write("\n".join(rows) + "\n")


def phaseFixtures():
    """Every ideal-gas phase of the copied files, its species in Cantera's order."""
    loader = YAML(typ="safe")
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, "files-*", "*.yaml"))):
        with open(f, encoding="utf-8") as h:
            doc = loader.load(h)
        for ph in doc.get("phases", []):
            if ph.get("thermo") != "ideal-gas":
                continue
            gas = ct.Solution(f, ph["name"])
            rel = os.path.relpath(f, DATA).replace(os.sep, "/")
            rows.append(f"{rel}\t{ph['name']}\t{' '.join(gas.species_names)}")
    with open(os.path.join(HERE, "phases.txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write(f"# made by make.py with Cantera {ct.__version__}\n")
        h.write("# file\tphase\tits species in order\n")
        h.write("\n".join(rows) + "\n")


# The mechanisms of every kind of reaction, in three sets of units, and every
# YAML ck2yaml makes here.
KINDS = ["kinds", "kindsUnits", "kindsKJ"]
CONVERTED = [os.path.join(MECHANISMS, "gri30", "gri30.yaml"), os.path.join(MECHANISMS, "li2003", "li2003.yaml"),
             os.path.join(MECHANISMS, "smooke", "smooke.yaml"), os.path.join(MECHANISMS, "burke2012", "burke2012.yaml"),
             os.path.join(MECHANISMS, "burksoran1981", "burksoran1981.yaml")] + \
    [os.path.join(MECHANISMS, "kinds", name + ".yaml") for name in KINDS]


def arrheniusRow(role, k):
    return f"{role}\t{k.pre_exponential_factor:.17g} {k.temperature_exponent:.17g} {k.activation_energy:.17g}"


def reactionRows(rows, gas):
    """Each reaction as Cantera reads it, in its own units (kmol, m, s, J/kmol):
    its type, reversibility and duplicate flag, its reactants and products, its
    third body and efficiencies, and its rate's parameters."""
    for r in gas.reactions():
        rows.append(f"reaction\t{r.equation}\t{r.reaction_type}\t{int(r.reversible)}\t{int(r.duplicate)}")
        rows.append("reactants\t" + " ".join(f"{k} {v:.17g}" for k, v in r.reactants.items()))
        rows.append("products\t" + " ".join(f"{k} {v:.17g}" for k, v in r.products.items()))
        tb = r.third_body
        if tb is not None:
            eff = " ".join(f"{k} {v:.17g}" for k, v in tb.efficiencies.items())
            rows.append(f"third\t{tb.name}\t{tb.default_efficiency:.17g}\t{eff}")
        rate = r.rate
        if isinstance(rate, ct.ArrheniusRate):
            rows.append(arrheniusRow("rate", rate))
        elif isinstance(rate, ct.FalloffRate):
            rows.append(arrheniusRow("high", rate.high_rate))
            rows.append(arrheniusRow("low", rate.low_rate))
            rows.append(f"falloff\t{type(rate).__name__}\t{int(rate.chemically_activated)}\t" +
                        " ".join(f"{c:.17g}" for c in rate.falloff_coeffs))
        elif isinstance(rate, ct.PlogRate):
            for P, k in rate.rates:
                rows.append(arrheniusRow(f"plog {P:.17g}", k))
        elif isinstance(rate, ct.ChebyshevRate):
            T, P, data = rate.temperature_range, rate.pressure_range, rate.data
            rows.append(f"chebyshev\t{T[0]:.17g} {T[1]:.17g} {P[0]:.17g} {P[1]:.17g} "
                        f"{data.shape[0]} {data.shape[1]}\t" + " ".join(f"{c:.17g}" for c in data.flatten()))
        else:
            rows.append(f"unread\t{type(rate).__name__}")
        rows.append("end")


def reactionFixtures():
    """Every ideal-gas phase with kinetics of the copied files and of the mechanisms
    the suite reads, its reactions as Cantera reads them; a phase Cantera refuses is
    named with its reason."""
    loader = YAML(typ="safe")
    files = sorted(glob.glob(os.path.join(HERE, "files-*", "*.yaml"))) + CONVERTED
    rows = [f"# made by make.py with Cantera {ct.__version__}"]
    for f in files:
        with open(f, encoding="utf-8") as h:
            doc = loader.load(h)
        rel = os.path.relpath(f, DATA).replace(os.sep, "/")
        for ph in doc.get("phases", []):
            if ph.get("thermo") != "ideal-gas" or ph.get("kinetics") is None:
                continue
            try:
                gas = ct.Solution(f, ph["name"])
            except Exception as e:
                reason = str(e).strip().splitlines()
                rows.append(f"refused\t{rel}\t{ph['name']}\t{reason[0] if reason else type(e).__name__}")
                continue
            rows.append(f"phase\t{rel}\t{ph['name']}\t{gas.n_reactions}")
            reactionRows(rows, gas)
    with open(os.path.join(HERE, "reactions.txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write("\n".join(rows) + "\n")


def rateFixture(name, path, phase, nStates, seed):
    """At states of random temperature, pressure and composition, and at
    equilibrium states, Cantera's concentrations, each reaction's forward and
    reverse rate constants, equilibrium constant and net rate of progress, and
    each species' net production rate, in its units (kmol, m, s). A forward
    constant leaves out a three-body reaction's [M], as Cantera 3 gives it."""
    import numpy as np
    gas = ct.Solution(path, phase)
    rng = np.random.default_rng(seed)
    rows = [f"# {os.path.relpath(path, DATA).replace(os.sep, '/')} phase {phase}, "
            f"made by make.py with Cantera {ct.__version__}",
            "# a state: kind, T in K, p in Pa, then its concentrations in kmol/m^3; then kf, kr, Kc and q by "
            "reaction and wdot by species",
            "species " + " ".join(gas.species_names)]

    def write(kind):
        rows.append(f"state {kind} {gas.T:.17g} {gas.P:.17g} " + " ".join(f"{c:.17g}" for c in gas.concentrations))
        for label, v in (("kf", gas.forward_rate_constants), ("kr", gas.reverse_rate_constants),
                         ("Kc", gas.equilibrium_constants), ("q", gas.net_rates_of_progress),
                         ("qf", gas.forward_rates_of_progress), ("wdot", gas.net_production_rates)):
            rows.append(label + " " + " ".join(f"{x:.17g}" for x in v))

    for _ in range(nStates):
        T = rng.uniform(300.0, 2800.0)
        P = ct.one_atm * 10 ** rng.uniform(-2.0, 2.0)
        Y = rng.dirichlet(np.ones(gas.n_species) * 0.5)
        gas.TPY = T, P, Y
        write("random")
    for T, P in [(1000.0, ct.one_atm), (1500.0, 10 * ct.one_atm), (2000.0, ct.one_atm),
                 (2500.0, 0.1 * ct.one_atm), (3000.0, ct.one_atm)]:
        gas.TPY = T, P, rng.dirichlet(np.ones(gas.n_species))
        gas.equilibrate("TP")
        write("equilibrium")
    os.makedirs(os.path.join(HERE, "rates"), exist_ok=True)
    with open(os.path.join(HERE, "rates", name + ".txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write("\n".join(rows) + "\n")


def reactorFixture(name, path, phase, X, T0, P0, fractions):
    """A constant-volume adiabatic reactor from (T0, P0, X), integrated tightly:
    its ignition delay, the time its temperature passes T0 + 400 K, linear
    between Cantera's steps; its state (T, p and the mass fractions) at the
    given fractions of that delay; and the equilibrium at its density and
    energy."""
    gas = ct.Solution(path, phase)
    gas.TPX = T0, P0, X
    Y0 = gas.Y
    r = ct.IdealGasReactor(gas)
    net = ct.ReactorNet([r])
    net.rtol, net.atol = 1e-13, 1e-25
    tPrev, TPrev, delay = 0.0, T0, None
    while delay is None:
        net.step()
        if r.T > T0 + 400:
            delay = tPrev + (T0 + 400 - TPrev) / (r.T - TPrev) * (net.time - tPrev)
        tPrev, TPrev = net.time, r.T
    rows = [f"# {os.path.relpath(path, DATA).replace(os.sep, '/')} phase {phase}, made by make.py with "
            f"Cantera {ct.__version__}, a constant-volume adiabatic reactor at rtol 1e-13",
            "species " + " ".join(gas.species_names),
            f"initial {T0:.17g} {P0:.17g} " + " ".join(f"{y:.17g}" for y in Y0),
            f"delay {delay:.17g}"]
    for f in fractions:
        gas.TPY = T0, P0, Y0
        r = ct.IdealGasReactor(gas)
        net = ct.ReactorNet([r])
        net.rtol, net.atol = 1e-13, 1e-25
        net.advance(f * delay)
        rows.append(f"state {f:.17g} {r.T:.17g} {r.thermo.P:.17g} " + " ".join(f"{y:.17g}" for y in r.thermo.Y))
    gas.TPY = T0, P0, Y0
    gas.equilibrate("UV")
    rows.append(f"equilibrium {gas.T:.17g} {gas.P:.17g} " + " ".join(f"{y:.17g}" for y in gas.Y))
    os.makedirs(os.path.join(HERE, "reactors"), exist_ok=True)
    with open(os.path.join(HERE, "reactors", name + ".txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write("\n".join(rows) + "\n")


MIXTURE_TEMPERATURES = [250.0, 300.0, 650.0, 999.0, 1001.0, 1500.0, 2200.0, 3000.0, 3499.0]


def mixtureFixture(name, path, phase, compositions, temperatures):
    """Mixtures' properties per kilogram: cp, cv, h, e and the mean molar mass,
    at each composition, by its mass fractions, and temperature."""
    gas = ct.Solution(path, phase)
    rows = [f"# {os.path.relpath(path, DATA).replace(os.sep, '/')} phase {phase}, "
            f"made by make.py with Cantera {ct.__version__}",
            "# composition: its mass fractions in the phase's order; then a line a temperature: "
            "T, cp and cv in J/(kg K), h and e in J/kg, the mean molar mass in kg/mol",
            "species " + " ".join(gas.species_names)]
    for label, X in compositions:
        if X == "equilibrium":
            gas.TPX = 2000.0, ct.one_atm, "CH4:1, O2:2, N2:7.52"
            gas.equilibrate("TP")
            Y = gas.Y
        elif X == "uniform":
            Y = [1.0 / gas.n_species] * gas.n_species
        else:
            gas.TPX = 300.0, ct.one_atm, X
            Y = gas.Y
        rows.append(f"composition {label} " + " ".join(f"{y:.17g}" for y in Y))
        for T in temperatures:
            gas.TPY = T, ct.one_atm, Y
            rows.append(f"{T:.17g} {gas.cp_mass:.17g} {gas.cv_mass:.17g} {gas.enthalpy_mass:.17g} "
                        f"{gas.int_energy_mass:.17g} {gas.mean_molecular_weight / 1000:.17g}")
    os.makedirs(os.path.join(HERE, "mixtures"), exist_ok=True)
    with open(os.path.join(HERE, "mixtures", name + ".txt"), "w", encoding="utf-8",
              newline="\n") as h:
        h.write("\n".join(rows) + "\n")


def transportFixture(name, path, phase, nStates, seed):
    """Under Cantera's fits and under its Chemkin mode, each species' fit of its
    viscosity and conductivity and each pair's of its binary diffusion, the
    coefficients Cantera 3 gives; then at states of random temperature,
    pressure and composition, among them pure species and a binary mixture,
    each species' viscosity, the mixture's viscosity and conductivity, each
    species' mixture-averaged diffusivity and, at the first eight states, each
    pair's binary one, in SI."""
    import numpy as np
    gas = ct.Solution(path, phase)
    rng = np.random.default_rng(seed)
    n = gas.n_species
    rows = [f"# {os.path.relpath(path, DATA).replace(os.sep, '/')} phase {phase}, "
            f"made by make.py with Cantera {ct.__version__}",
            "# a mode, its fits (visc k, cond k, diff k j from 1, k <= j) and its states: T in K, p in Pa "
            "and the mole fractions; then mu_k, mu, lambda, D_k and the binary D_kj, k <= j",
            "species " + " ".join(gas.species_names),
            f"range {gas.min_temp:.17g} {gas.max_temp:.17g}"]
    states = []
    for _ in range(nStates):
        states.append((rng.uniform(250.0, 3500.0), ct.one_atm * 10 ** rng.uniform(-1.0, 1.0),
                       rng.dirichlet(np.ones(n) * 0.5)))
    for k in (0, n - 1):
        X = np.zeros(n)
        X[k] = 1.0
        states.append((1200.0, ct.one_atm, X))
    X = np.zeros(n)
    X[0], X[n - 1] = 0.3, 0.7
    states.append((800.0, 2 * ct.one_atm, X))
    for model, label in (("mixture-averaged", "cantera"), ("mixture-averaged-CK", "chemkin")):
        gas.transport_model = model
        rows.append("mode " + label)
        for k in range(n):
            rows.append(f"visc {k + 1} " + " ".join(f"{c:.17g}" for c in gas.get_viscosity_polynomial(k)))
            rows.append(f"cond {k + 1} " + " ".join(f"{c:.17g}" for c in gas.get_thermal_conductivity_polynomial(k)))
        for k in range(n):
            for j in range(k, n):
                rows.append(f"diff {k + 1} {j + 1} " +
                            " ".join(f"{c:.17g}" for c in gas.get_binary_diff_coeffs_polynomial(k, j)))
        for i, (T, P, X) in enumerate(states):
            gas.TPX = T, P, X
            rows.append(f"state {gas.T:.17g} {gas.P:.17g} " + " ".join(f"{x:.17g}" for x in gas.X))
            rows.append("muk " + " ".join(f"{x:.17g}" for x in gas.species_viscosities))
            rows.append(f"mix {gas.viscosity:.17g} {gas.thermal_conductivity:.17g}")
            rows.append("D " + " ".join(f"{x:.17g}" for x in gas.mix_diff_coeffs))
            if i >= 8:
                continue
            B = gas.binary_diff_coeffs
            rows.append("B " + " ".join(f"{B[k, j]:.17g}" for k in range(n) for j in range(k, n)))
    os.makedirs(os.path.join(HERE, "transport"), exist_ok=True)
    with open(os.path.join(HERE, "transport", name + ".txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write("\n".join(rows) + "\n")


def pairDepth(ta, tb, Wa, Wb):
    """A pair's well depth in J and its reduced dipole moment, as Cantera's
    'setupCollisionParameters' forms them, a polar species and a nonpolar one
    corrected by the induced dipole."""
    eps0 = 8.8541878128e-12
    depth = np.sqrt(ta.well_depth * tb.well_depth)
    diameter = 0.5 * (ta.diameter + tb.diameter)
    dipole = np.sqrt(ta.dipole * tb.dipole)
    delta = 0.5 * dipole * dipole / (4 * np.pi * eps0 * depth * diameter**3)
    if (ta.dipole > 0) != (tb.dipole > 0):
        p, q = (ta, tb) if ta.dipole > 0 else (tb, ta)
        alphaStar = q.polarizability / q.diameter**3
        muStar = p.dipole / np.sqrt(4 * np.pi * eps0 * p.diameter**3 * p.well_depth)
        xi = 1.0 + 0.25 * alphaStar * muStar * muStar * np.sqrt(p.well_depth / q.well_depth)
        depth = depth * xi * xi
    return depth, delta


def thermalFixture(name, path, phase, nStates, seed, flame=None):
    """Under Cantera's fits and under its Chemkin mode, the fits of A*, B* and
    C* in ln T* of every pair of a light species, below 5 kg/kmol, with every
    other, the coefficients Cantera 3 gives; then at states of random
    temperature, pressure and composition each light species' Chemkin
    mixture-averaged thermal diffusion ratio over its mole fraction, the sum
    over the others of theta_kj X_j, theta_kj = 15/2 (2A* + 5)(6C* - 5) /
    (A* (16A* - 12B* + 55)) (W_k - W_j)/(W_k + W_j) at T*_kj = k T / eps_kj,
    from those coefficients [Kee et al.]; and, under Cantera's fits, every
    species' multicomponent thermal diffusion coefficient, in kg/(m s). With
    'flame', a fuel and an equivalence ratio, the states are instead forty
    points across that freely propagating flame in air, mixture-averaged."""
    gas = ct.Solution(path, phase)
    rng = np.random.default_rng(seed)
    n = gas.n_species
    W = gas.molecular_weights
    light = [k for k in range(n) if W[k] < 5.0]
    tr = [gas.species(k).transport for k in range(n)]
    rows = [f"# {os.path.relpath(path, DATA).replace(os.sep, '/')} phase {phase}, "
            f"made by make.py with Cantera {ct.__version__}",
            "# a mode, its fits (star k j from 1: A*, B* then C*, each a line) and its states: T in K, "
            "p in Pa and the mole fractions; then each light species' ratio over its mole fraction, "
            "and under Cantera's fits each species' multicomponent thermal diffusion coefficient",
            "species " + " ".join(gas.species_names),
            "light " + " ".join(str(k + 1) for k in light)]
    states = []
    if flame is None:
        for _ in range(nStates):
            states.append((rng.uniform(300.0, 3000.0), ct.one_atm * 10 ** rng.uniform(-1.0, 1.0),
                           rng.dirichlet(np.ones(n) * 0.5)))
    else:
        fuel, phi = flame
        gas.set_equivalence_ratio(phi, fuel, "O2:1, N2:3.76")
        gas.TP = 300.0, ct.one_atm
        f = ct.FreeFlame(gas, width=0.03)
        f.transport_model = "mixture-averaged"
        f.set_refine_criteria(ratio=3, slope=0.06, curve=0.12)
        f.solve(loglevel=0, auto=True)
        T = f.T
        for Tq in np.linspace(T[0] + 1.0, T[-1] - 1.0, 40):
            i = int(np.searchsorted(T, Tq))
            states.append((f.T[i], ct.one_atm, f.X[:, i].copy()))
    for model, label in (("mixture-averaged", "cantera"), ("mixture-averaged-CK", "chemkin")):
        gas.transport_model = model
        rows.append("mode " + label)
        polys = {}
        for k in light:
            for j in range(n):
                if j == k:
                    continue
                a, b, c = gas.get_collision_integral_polynomials(k, j)
                polys[k, j] = (a, b, c)
                for what, p in (("A", a), ("B", b), ("C", c)):
                    rows.append(f"star {what} {k + 1} {j + 1} " + " ".join(f"{x:.17g}" for x in p))
        for T, P, X in states:
            gas.TPX = T, P, X
            X = gas.X
            ratios = []
            for k in light:
                s = 0.0
                for j in range(n):
                    if j == k:
                        continue
                    depth, _ = pairDepth(tr[k], tr[j], W[k], W[j])
                    lt = np.log(ct.boltzmann * T / depth)
                    a, b, c = (np.polynomial.polynomial.polyval(lt, p) for p in polys[k, j])
                    theta = 7.5 * (2 * a + 5) * (6 * c - 5) / (a * (16 * a - 12 * b + 55)) * \
                        (W[k] - W[j]) / (W[k] + W[j])
                    s += theta * X[j]
                ratios.append(s)
            rows.append(f"state {T:.17g} {P:.17g} " + " ".join(f"{x:.17g}" for x in X))
            rows.append("ratio " + " ".join(f"{x:.17g}" for x in ratios))
            if label == "cantera":
                gas.transport_model = "multicomponent"
                rows.append("DT " + " ".join(f"{x:.17g}" for x in gas.thermal_diff_coeffs))
                gas.transport_model = model
    os.makedirs(os.path.join(HERE, "thermal"), exist_ok=True)
    with open(os.path.join(HERE, "thermal", name + ".txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write("\n".join(rows) + "\n")


# The flames: each mechanism's fuel, its air, the equivalence ratios and the
# domain's width.
FLAMES = [("li2003", "H2", [0.5, 1.0, 2.0], 0.03),
          ("gri30", "CH4", [1.0], 0.03),
          ("smooke", "CH4", [0.7, 1.0, 1.3], 0.03)]
FLAME_CRITERIA = [(3.0, 0.06, 0.12), (2.0, 0.02, 0.04), (2.0, 0.01, 0.02), (2.0, 0.005, 0.01),
                  (2.0, 0.0025, 0.005), (2.0, 0.00125, 0.0025), (2.0, 0.000625, 0.00125)]
FLAME_PROFILE = 2          # the refinement whose profile is written


def adaptiveFlame(path, fuel, phi, width, transport, soret, criteria, T=300.0, P=ct.one_atm):
    """Cantera's FreeFlame of the fuel in air (O2:1, N2:3.76) at T and P, 300 K
    and one atmosphere unless stated, under the given transport, with the
    Soret effect where 'soret', refined at each of the criteria in turn, each a
    refinement of the one before, called back at each with the flame. A
    multicomponent flame starts from the mixture-averaged one at the first
    criteria, which Cantera needs."""
    gas = ct.Solution(path)
    gas.set_equivalence_ratio(phi, fuel, "O2:1, N2:3.76")
    gas.TP = T, P
    flame = ct.FreeFlame(gas, width=width)
    flame.set_max_grid_points(flame.flame, 40000)
    if transport == "multicomponent":
        flame.transport_model = "mixture-averaged"
        ratio, slope, curve = criteria[0]
        flame.set_refine_criteria(ratio=ratio, slope=slope, curve=curve)
        flame.solve(loglevel=0, auto=True)
    flame.transport_model = transport
    flame.soret_enabled = soret
    for n, (ratio, slope, curve) in enumerate(criteria):
        flame.set_refine_criteria(ratio=ratio, slope=slope, curve=curve)
        flame.solve(loglevel=0, auto=(n == 0 and transport != "multicomponent"))
        yield flame


def flameLabel(name, phi, transport, soret):
    return f"{name}_phi{phi:g}" + ("" if transport == "mixture-averaged" else "_" + transport) + \
        ("_soret" if soret else "")


def writeFlame(label, comments, gas, speeds, speed, profile, extra=()):
    rows = comments + ["species " + " ".join(gas.species_names),
                       "speeds " + " ".join(f"{n} {v:.17g}" for n, v in speeds)]
    if speed is not None:
        rows.append(f"speed {speed:.17g}")
    rows += list(extra)
    x, u, T, Y = profile
    for i in range(len(x)):
        rows.append(f"point {x[i]:.9g} {u[i]:.9g} {T[i]:.9g} " + " ".join(f"{y:.9g}" for y in Y[:, i]))
    os.makedirs(os.path.join(HERE, "flames"), exist_ok=True)
    with open(os.path.join(HERE, "flames", label + ".txt"), "w", encoding="utf-8", newline="\n") as h:
        h.write("\n".join(rows) + "\n")


def flameFixture(name, path, fuel, phi, width, transport="mixture-averaged", soret=False):
    """A freely propagating premixed flame on Cantera's adaptive grid, refined
    at seven sets of criteria to some 10,000 points: its speed at each, and at
    the third the profile, each point's position, velocity, temperature and
    mass fractions to nine digits, a flame's start and its profiles'
    reference. The grid lets two neighbouring spacings differ by up to twice,
    on which Cantera's balances lose a little of each element between the
    inlet and the burnt end, 4e-5 to 2.3e-3 of the hydrogen in these flames;
    the lean hydrogen flames, whose speed that moves, are 'uniformFlameFixture''s."""
    speeds = []
    profile = None
    for flame in adaptiveFlame(path, fuel, phi, width, transport, soret, FLAME_CRITERIA):
        speeds.append((len(flame.grid), flame.velocity[0]))
        if len(speeds) == FLAME_PROFILE + 1:
            profile = (flame.grid.copy(), flame.velocity.copy(), flame.T.copy(), flame.Y.copy())
    rel = os.path.relpath(path, DATA).replace(os.sep, "/")
    comments = [f"# {rel}, {fuel} in air at equivalence ratio {phi}, 300 K and 1 atm, {transport} transport"
                f"{' with the Soret effect' if soret else ''}, made by make.py with Cantera {ct.__version__}",
                f"# speeds: points and speed at each refinement; then a line a point of refinement "
                f"{FLAME_PROFILE + 1}: x in m, u in m/s, T in K and the mass fractions"]
    writeFlame(flameLabel(name, phi, transport, soret), comments, ct.Solution(path), speeds, None, profile)
    return speeds


# The spacings of a uniform grid, and its window about the mid isotherm.
UNIFORM_SPACINGS = (4.0e-6, 2.0e-6, 1.0e-6)
UNIFORM_WINDOW = (4.0e-3, 12.0e-3)


def uniformFlameFixture(name, path, fuel, phi, transport="mixture-averaged", soret=False, Tu=300.0,
                        Pu=ct.one_atm, label=None, lewis=False):
    """A freely propagating premixed flame on uniform grids, where Cantera's
    balances telescope and every element is conserved, to 1e-7 of the
    hydrogen. On its adaptive grid a lean hydrogen flame loses 0.2% of its
    hydrogen and burns 1.5% slow at an equivalence ratio of 0.4. The flame is
    first solved on the adaptive grid at the third criteria, then on a window
    4 mm before and 12 mm after its mid isotherm at spacings of 4, 2 and 1 um,
    each started from the one before, Newton's tolerances 1e-9 relative and
    1e-14 absolute: Cantera's own, 1e-4 and 1e-9, let the burnt gas drift
    above the adiabatic temperature on a fine grid, the speed unmoved. Written:
    the speed at each spacing, its extrapolation to none by Richardson's rule
    at the order the three spacings show, and the finest flame's profile at
    the adaptive third refinement's points in the window. With 'lewis' each
    species' Lewis number at the burnt end too, 'lambda / (rho cp D_k)' at its
    mixture-averaged diffusivity, as Berger et al. take theirs."""
    gas = ct.Solution(path)
    *_, start = adaptiveFlame(path, fuel, phi, 0.03, transport, soret, FLAME_CRITERIA[:FLAME_PROFILE + 1],
                              T=Tu, P=Pu)
    xs = start.grid.copy()
    mid = xs[np.argmax(start.T > (start.T[0] + start.T[-1]) / 2)]
    z0, z1 = mid - UNIFORM_WINDOW[0], mid + UNIFORM_WINDOW[1]
    fixedT = start.fixed_temperature
    prev = (xs - z0, start.velocity.copy(), start.T.copy(), start.Y.copy())
    speeds, elements = [], []
    for h in UNIFORM_SPACINGS:
        gas.set_equivalence_ratio(phi, fuel, "O2:1, N2:3.76")
        gas.TP = Tu, Pu
        n = int(round((z1 - z0) / h)) + 1
        flame = ct.FreeFlame(gas, grid=np.linspace(0.0, z1 - z0, n))
        flame.set_max_grid_points(flame.flame, n + 10)
        flame.transport_model = transport
        flame.soret_enabled = soret
        x, u, T, Y = prev
        rel = x / (z1 - z0)
        keep = (rel > 0) & (rel < 1)
        pos = np.concatenate([[0.0], rel[keep], [1.0]])
        span = lambda v: np.concatenate([[v[keep][0]], v[keep], [v[keep][-1]]])
        flame.set_profile("velocity", pos, span(u))
        flame.set_profile("T", pos, span(T))
        for k, species in enumerate(gas.species_names):
            flame.set_profile(species, pos, span(Y[k]))
        flame.fixed_temperature = fixedT
        flame.flame.set_steady_tolerances(default=[1.0e-9, 1.0e-14])
        flame.flame.set_transient_tolerances(default=[1.0e-9, 1.0e-14])
        flame.solve(loglevel=0, refine_grid=False)
        speeds.append((n, flame.velocity[0]))
        probe = ct.Solution(path)
        z = []
        for i in (0, n - 1):
            probe.TPY = flame.T[i], flame.P, flame.Y[:, i]
            z.append(probe.elemental_mass_fraction("H"))
        elements.append(z[1] / z[0] - 1)
        prev = (flame.grid.copy(), flame.velocity.copy(), flame.T.copy(), flame.Y.copy())
        print(f"  {h * 1e6:.0f} um: {n} points, S {flame.velocity[0]:.6f} m/s, "
              f"hydrogen {elements[-1]:+.1e}", flush=True)
    (_, s4), (_, s2), (_, s1) = speeds
    order = np.log2((s4 - s2) / (s2 - s1))
    speed = s1 + (s1 - s2) / (2 ** order - 1)
    x = xs - z0
    inside = (x >= 0) & (x <= z1 - z0)
    fx, fu, fT, fY = prev
    profile = (x[inside], np.interp(x[inside], fx, fu), np.interp(x[inside], fx, fT),
               np.array([np.interp(x[inside], fx, y) for y in fY]))
    rel = os.path.relpath(path, DATA).replace(os.sep, "/")
    state = "300 K and 1 atm" if (Tu, Pu) == (300.0, ct.one_atm) else f"{Tu:g} K and {Pu / 1e5:g} bar"
    comments = [f"# {rel}, {fuel} in air at equivalence ratio {phi}, {state}, {transport} transport"
                f"{' with the Soret effect' if soret else ''}, made by make.py with Cantera {ct.__version__}",
                f"# on uniform grids of {', '.join(f'{h * 1e6:g}' for h in UNIFORM_SPACINGS)} um over "
                f"{UNIFORM_WINDOW[0] * 1e3:g} mm before and {UNIFORM_WINDOW[1] * 1e3:g} mm after the mid "
                f"isotherm, the hydrogen conserved to {max(abs(e) for e in elements):.1e}",
                f"# speeds: points and speed at each spacing; speed: their extrapolation to no spacing, "
                f"at the order {order:.2f} they show; then a line a point, the finest flame at the adaptive "
                f"refinement {FLAME_PROFILE + 1}'s points: x in m, u in m/s, T in K and the mass fractions"]
    extra = []
    if lewis:
        probe = ct.Solution(path)
        probe.transport_model = "mixture-averaged"
        probe.TPY = fT[-1], Pu, fY[:, -1]
        le = probe.thermal_conductivity / (probe.density * probe.cp_mass * probe.mix_diff_coeffs)
        comments.append("# lewis: each species' Lewis number at the burnt end, lambda / (rho cp D_k), D_k its "
                        "mixture-averaged diffusivity")
        extra.append("lewis " + " ".join(f"{x:.9g}" for x in le))
    writeFlame(label or flameLabel(name, phi, transport, soret), comments, gas, speeds, speed, profile, extra)
    return speeds, speed, order


def flameFixtures():
    for name, fuel, phis, width in FLAMES:
        path = os.path.join(MECHANISMS, name, name + ".yaml")
        for phi in phis:
            if (name, phi) in UNIFORM_FLAMES:
                continue
            print(name, phi, flameFixture(name, path, fuel, phi, width))
    li = os.path.join(MECHANISMS, "li2003", "li2003.yaml")
    print("unity Lewis", flameFixture("li2003", li, "H2", 1.0, 0.03, transport="unity-Lewis-number"))
    leanFlames()
    bergerFlames()


# The lean hydrogen flames, on uniform grids: the premixed flame example's at
# 0.5, and at 0.4 the thermodiffusive instability's, mixture-averaged and
# multicomponent with the Soret effect, which Cantera takes only there.
UNIFORM_FLAMES = [("li2003", 0.5)]


# Berger, Attili and Pitsch's (2022) lean hydrogen flames on Burke et al.'s
# mechanism at 298 K and 1 bar, their 'Ref' at 0.5 and 'Eq040' at 0.4,
# mixture-averaged, with the burnt gas's Lewis numbers their constant ones.
def bergerFlames(only=None):
    burke = os.path.join(MECHANISMS, "burke2012", "burke2012.yaml")
    for phi in (0.5, 0.4):
        label = f"burke2012_phi{phi:g}_298K_1bar"
        if only is not None and label != only:
            continue
        print(label, uniformFlameFixture("burke2012", burke, "H2", phi, Tu=298.0, Pu=1.0e5, label=label,
                                         lewis=True), flush=True)


def leanFlames(only=None):
    li = os.path.join(MECHANISMS, "li2003", "li2003.yaml")
    cases = [(0.5, "mixture-averaged", False), (0.4, "mixture-averaged", False),
             (0.4, "multicomponent", True)]
    for phi, transport, soret in cases:
        label = flameLabel("li2003", phi, transport, soret)
        if only is not None and label != only:
            continue
        print(label, uniformFlameFixture("li2003", li, "H2", phi, transport=transport, soret=soret), flush=True)


# The detonations: each mechanism, its mixture's mole fractions, and the fresh
# gas's temperature and pressure. Oran, Weber, Stefaniw, Lefebvre & Anderson's
# (1998) mixture, at 50 torr.
DETONATIONS = [("li2003", "H2-O2-7Ar_6670Pa", "H2:2, O2:1, AR:7", 298.0, 6670.0),
               ("burksoran1981", "H2-O2-7Ar_6670Pa", "H2:2, O2:1, AR:7", 298.0, 6670.0)]


def equilibriumHugoniot(gas, X1, T1, p1, v2):
    """The equilibrium state of specific volume v2 on the Hugoniot of the fresh
    state (T1, p1, X1), h2 - h1 = (p2 - p1)(v1 + v2)/2: its temperature and
    pressure, the gas left in it."""
    gas.TPX = T1, p1, X1
    h1, v1 = gas.enthalpy_mass, 1.0 / gas.density

    def residual(T):
        gas.TDX = T, 1.0 / v2, X1
        gas.equilibrate("TV")
        return gas.enthalpy_mass - h1 - 0.5 * (gas.P - p1) * (v1 + v2)
    T2 = brentq(residual, 1000.0, 6000.0, xtol=1e-13, rtol=1e-15, maxiter=500)
    residual(T2)
    return T2, gas.P


def chapmanJouguet(gas, X1, T1, p1):
    """The Chapman-Jouguet detonation: the least wave speed, over the burnt
    gas's specific volume, of the Rayleigh line to the equilibrium Hugoniot,
    the burnt state there, and its equilibrium sound speed by a difference
    along the isentrope, which the burnt gas's speed relative to the wave
    equals at the tangency."""
    gas.TPX = T1, p1, X1
    v1 = 1.0 / gas.density

    def speed(v2):
        T2, p2 = equilibriumHugoniot(gas, X1, T1, p1, v2)
        return v1 * np.sqrt((p2 - p1) / (v1 - v2))
    v2 = minimize_scalar(speed, bounds=(v1 / 2.6, v1 / 1.3), method="bounded",
                         options={"xatol": 1e-13 * v1, "maxiter": 500}).x
    D = speed(v2)
    T2, p2 = equilibriumHugoniot(gas, X1, T1, p1, v2)
    gas.TDX = T2, 1.0 / v2, X1
    gas.equilibrate("TV")
    s2, rho2, Y2 = gas.entropy_mass, gas.density, gas.Y.copy()
    eps = 1e-6
    ps = []
    for e in (-eps, eps):
        gas.SV = s2, 1.0 / (rho2 * (1 + e))
        gas.equilibrate("SV")
        ps.append(gas.P)
    aeq = np.sqrt((ps[1] - ps[0]) / (2 * eps * rho2))
    return dict(D=D, rho=rho2, p=p2, T=T2, w=D * v2 / v1, aeq=aeq, Y=Y2)


def vonNeumann(gas, X1, T1, p1, D):
    """The fresh gas behind a shock of speed D, its composition frozen: the
    shock-attached frame's Rankine-Hugoniot jump, the strong root."""
    gas.TPX = T1, p1, X1
    rho1, h1 = gas.density, gas.enthalpy_mass

    def residual(rho2):
        p2 = p1 + rho1 * D**2 * (1 - rho1 / rho2)
        gas.DPX = rho2, p2, X1
        return gas.enthalpy_mass - h1 - 0.5 * D**2 * (1 - (rho1 / rho2)**2)
    rho2 = brentq(residual, 1.5 * rho1, 8 * rho1, xtol=1e-15 * rho1, rtol=1e-15, maxiter=500)
    residual(rho2)
    return dict(rho=rho2, p=gas.P, T=gas.T, w=D * rho1 / rho2)


def zndStructure(gas, X1, vn, tEnd):
    """The ZND structure behind the von Neumann state, the steady reacting
    flow in the shock's frame integrated along a particle's path (Shepherd's
    form): dp/dt = -rho w^2 sigma/eta, drho/dt = -rho sigma/eta,
    dw/dt = w sigma/eta, dx/dt = w and dY_k/dt = W_k omega_k / rho, sigma the
    thermicity and eta = 1 - M^2 at the frozen sound speed. Each point's
    t, x, T, p, rho, w and thermicity, and its mass fractions."""
    gas.DPX = vn["rho"], vn["p"], X1
    W = gas.molecular_weights

    def thermicity(y):
        p, rho = y[0], y[1]
        gas.DPY = rho, p, y[4:]
        dY = gas.net_production_rates * W / rho
        hs = gas.standard_enthalpies_RT * ct.gas_constant * gas.T / W
        return np.sum((gas.mean_molecular_weight / W - hs / (gas.cp_mass * gas.T)) * dY), dY

    # The temperature's rate in a constant-volume reactor of the point's state,
    # the heat release a cell of the flow integrates when its reaction is split.
    def heating(y):
        gas.DPY = y[1], y[0], y[4:]
        return -np.dot(gas.partial_molar_int_energies, gas.net_production_rates) / (gas.density * gas.cv_mass)

    def rhs(t, y):
        p, rho, w = y[0], y[1], y[2]
        sigma, dY = thermicity(y)
        eta = 1 - w * w / (gas.cp_mass / gas.cv_mass * p / rho)
        return np.concatenate(([-rho * w * w * sigma / eta, -rho * sigma / eta, w * sigma / eta, w], dY))
    y0 = np.concatenate(([vn["p"], vn["rho"], vn["w"], 0.0], gas.Y))
    sol = solve_ivp(rhs, (0.0, tEnd), y0, method="Radau", rtol=1e-11, atol=1e-16)
    points = []
    for i in range(len(sol.t)):
        y = sol.y[:, i]
        sigma, _ = thermicity(y)
        T = gas.T
        points.append((sol.t[i], y[3], T, y[0], y[1], y[2], sigma, y[4:].copy(), heating(y)))
    return points


def detonationFixture(name, label, X1, T1, p1):
    """A mixture's detonation: the fresh state, the Chapman-Jouguet state from
    Cantera's equilibrium, the von Neumann state, the induction length to the
    peak thermicity, to the steepest temperature and to the peak heating of a
    constant-volume reactor, and the ZND structure until
    the burnt gas moves at 0.95 of its Chapman-Jouguet speed relative to the
    wave, which the recombination at a low pressure puts a hundred induction
    lengths behind the shock."""
    path = os.path.join(MECHANISMS, name, name + ".yaml")
    gas = ct.Solution(path)
    gas.TPX = T1, p1, X1
    rho1, Y1 = gas.density, gas.Y.copy()
    cj = chapmanJouguet(gas, X1, T1, p1)
    vn = vonNeumann(gas, X1, T1, p1, cj["D"])
    points = zndStructure(gas, X1, vn, 2e-3)
    peak = max(range(len(points)), key=lambda i: points[i][6])
    steep = max(range(1, len(points)),
                key=lambda i: (points[i][2] - points[i - 1][2]) / (points[i][1] - points[i - 1][1]))
    heat = max(range(len(points)), key=lambda i: points[i][8])
    xi = points[peak][1]
    rel = os.path.relpath(path, DATA).replace(os.sep, "/")
    rows = [f"# {rel}, {X1} by mole at {T1} K and {p1} Pa, made by make.py with Cantera {ct.__version__}",
            "# initial: T, p, rho and the mass fractions; cj: D, rho, p, T, the burnt gas's speed "
            "relative to the wave and its equilibrium sound speed, and its mass fractions; vn: rho, p, T, w "
            "in the shock's frame; induction: x and t at the peak thermicity, then x at the steepest "
            "temperature and at the peak heating of a constant-volume reactor; then a line a point of the "
            "ZND structure: t, x, T, p, rho, w, the thermicity and the mass fractions",
            "species " + " ".join(gas.species_names),
            f"initial {T1:.17g} {p1:.17g} {rho1:.17g} " + " ".join(f"{y:.17g}" for y in Y1),
            "cj " + " ".join(f"{cj[k]:.17g}" for k in ("D", "rho", "p", "T", "w", "aeq")) + " " +
            " ".join(f"{y:.17g}" for y in cj["Y"]),
            "vn " + " ".join(f"{vn[k]:.17g}" for k in ("rho", "p", "T", "w")),
            f"induction {xi:.17g} {points[peak][0]:.17g} {points[steep][1]:.17g} {points[heat][1]:.17g}"]
    for t, x, T, p, rho, w, sigma, Y, _ in points:
        if w >= 0.95 * cj["w"]:
            break
        rows.append(f"point {t:.9g} {x:.9g} {T:.9g} {p:.9g} {rho:.9g} {w:.9g} {sigma:.9g} " +
                    " ".join(f"{y:.9g}" for y in Y))
    os.makedirs(os.path.join(HERE, "detonations"), exist_ok=True)
    with open(os.path.join(HERE, "detonations", f"{name}_{label}.txt"), "w", encoding="utf-8",
              newline="\n") as h:
        h.write("\n".join(rows) + "\n")
    return cj["D"], cj["w"] / cj["aeq"] - 1, xi


def thermalFixtures():
    thermalFixture("li2003", os.path.join(MECHANISMS, "li2003", "li2003.yaml"), "gas", 100, 8)
    thermalFixture("gri30", os.path.join(MECHANISMS, "gri30", "gri30.yaml"), "gas", 30, 9)
    thermalFixture("li2003_flame", os.path.join(MECHANISMS, "li2003", "li2003.yaml"), "gas", 0, 10,
                   flame=("H2", 0.4))


def detonationFixtures():
    for name, label, X1, T1, p1 in DETONATIONS:
        print(name, label, detonationFixture(name, label, X1, T1, p1))


def readReactor(name):
    """A reactor fixture's initial state, ignition delay and states."""
    fx = {"states": []}
    with open(os.path.join(HERE, "reactors", name + ".txt"), encoding="utf-8") as h:
        for line in h:
            w = line.split()
            if not w or w[0] == "#":
                continue
            if w[0] == "species":
                fx["species"] = w[1:]
            elif w[0] == "initial":
                fx["T0"], fx["P0"], fx["Y0"] = float(w[1]), float(w[2]), [float(v) for v in w[3:]]
            elif w[0] == "delay":
                fx["delay"] = float(w[1])
            elif w[0] == "state":
                v = [float(x) for x in w[1:]]
                fx["states"].append((v[0], v[1], v[3:]))
    return fx


def cvodesRun(path, fx, rtol, mode, pieces, span):
    """One run of the reactor over 'span' delays in 'pieces' pieces: its
    seconds, CVODES's statistics summed, the worst error at the fixture's
    states that fall on a piece's end, and its ignition delay's."""
    gas = ct.Solution(path, "gas")
    gas.TPY = fx["T0"], fx["P0"], fx["Y0"]
    if mode == "preconditioned":
        r = ct.IdealGasMoleReactor(gas)
        net = ct.ReactorNet([r])
        net.preconditioner = ct.AdaptivePreconditioner()
    else:
        r = ct.IdealGasReactor(gas)
        net = ct.ReactorNet([r])
    net.rtol, net.atol = rtol, 1e-15
    dt = span * fx["delay"] / pieces
    marks = {round(f * pieces / span): (f, T, Y) for f, T, Y in fx["states"]
             if abs(f * pieces / span - round(f * pieces / span)) < 1e-9}
    stats = {"steps": 0, "rhs_evals": 0, "jac_evals": 0, "err_test_fails": 0}
    worst, delay, Tprev = 0.0, None, fx["T0"]
    t0 = time.perf_counter()
    for i in range(1, pieces + 1):
        if i > 1 and mode != "kept":
            net.reinitialize()
        net.advance(i * dt)
        if mode != "kept":
            for k in stats:
                stats[k] += net.solver_stats[k]
        T = r.T
        if delay is None and T > fx["T0"] + 400:
            delay = (i - 1) * dt + (fx["T0"] + 400 - Tprev) / (T - Tprev) * dt
        Tprev = T
        if i in marks:
            f, Tref, Yref = marks[i]
            worst = max(worst, abs(T / Tref - 1), max(abs(a - b) for a, b in zip(r.thermo.Y, Yref)))
    seconds = time.perf_counter() - t0
    if mode == "kept":
        stats = {k: net.solver_stats[k] for k in stats}
    return seconds, stats, worst, abs(delay / fx["delay"] - 1)


def cvodesTiming():
    """The twin of 'test/stiffbench.jl': Cantera's CVODES on the reactor
    fixtures' ignitions, over 1.5 delays in 1000 pieces, restarted at each
    piece as a split step restarts a cell's reactor, the integrator
    reinitialised and its history lost; beside it the history kept across the
    pieces, and Cantera's preconditioned Krylov route on the mole reactor,
    restarted. Warm, the least of three runs, on one core; the errors against
    the fixtures' states at rtol 1e-13 that fall on a piece's end, and their
    delays'."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(k) != "1":
            print(f"set {k}=1 for one core")
    li = os.path.join(MECHANISMS, "li2003", "li2003.yaml")
    gri = os.path.join(MECHANISMS, "gri30", "gri30.yaml")
    n2 = ct.Solution(thermo="ideal-gas", species=[ct.Solution(gri, "gas").species("N2")])
    n2.TP = 1600.0, 10 * ct.one_atm
    r = ct.IdealGasReactor(n2)
    net = ct.ReactorNet([r])
    t0 = time.perf_counter()
    for i in range(1, 1001):
        net.reinitialize()
        net.advance(i * 1e-7)
    print(f"Cantera {ct.__version__}: a call of 'advance' after 'reinitialize' on pure nitrogen, "
          f"{1e6 * (time.perf_counter() - t0) / 1000:.1f} us")
    print("mechanism  rtol   mode             ms     steps   rhs    jac  rejected  worst at the states  delay")
    for name, path in (("hydrogen", li), ("methane", gri)):
        fx = readReactor(name)
        for rtol in (1e-6, 1e-9):
            for mode in ("restarted", "kept", "preconditioned"):
                cvodesRun(path, fx, rtol, mode, 1000, 1.5)
                best = None
                for _ in range(3):
                    run = cvodesRun(path, fx, rtol, mode, 1000, 1.5)
                    if best is None or run[0] < best[0]:
                        best = run
                seconds, st, worst, dd = best
                print(f"{name:9}  {rtol:.0e}  {mode:14}  {1e3 * seconds:7.1f}  {st['steps']:6}  {st['rhs_evals']:6}  "
                      f"{st['jac_evals']:4}  {st['err_test_fails']:6}    {worst:9.2e}          {dd:8.2e}")


def main():
    if "cvodes" in sys.argv:
        cvodesTiming()
        return
    if "detonations" in sys.argv:
        detonationFixtures()
        return
    if "thermal" in sys.argv:
        thermalFixtures()
        return
    if "berger" in sys.argv:
        i = sys.argv.index("berger")
        bergerFlames(sys.argv[i + 1] if len(sys.argv) > i + 1 else None)
        return
    if "lean" in sys.argv:
        i = sys.argv.index("lean")
        leanFlames(sys.argv[i + 1] if len(sys.argv) > i + 1 else None)
        return
    dump = None
    if "--dump" in sys.argv:
        dump = sys.argv[sys.argv.index("--dump") + 1]
        os.makedirs(dump, exist_ok=True)

    gri = os.path.join(MECHANISMS, "gri30")
    li = os.path.join(MECHANISMS, "li2003")
    from cantera import ck2yaml
    ck2yaml.convert(os.path.join(gri, "grimech30.dat"), thermo_file=os.path.join(gri, "thermo30.dat"),
                    transport_file=os.path.join(gri, "transport.dat"),
                    out_name=os.path.join(gri, "gri30.yaml"), quiet=True)
    ck2yaml.convert(os.path.join(li, "Li_2003.inp"), transport_file=os.path.join(li, "tran.dat"),
                    out_name=os.path.join(li, "li2003.yaml"), quiet=True)
    smooke = os.path.join(MECHANISMS, "smooke")
    ck2yaml.convert(os.path.join(smooke, "smooke.inp"), thermo_file=os.path.join(smooke, "thermo.dat"),
                    transport_file=os.path.join(smooke, "tran.dat"),
                    out_name=os.path.join(smooke, "smooke.yaml"), quiet=True)
    burke = os.path.join(MECHANISMS, "burke2012")
    ck2yaml.convert(os.path.join(burke, "burke2012.inp"), transport_file=os.path.join(burke, "tran.dat"),
                    out_name=os.path.join(burke, "burke2012.yaml"), quiet=True)
    burks = os.path.join(MECHANISMS, "burksoran1981")
    ck2yaml.convert(os.path.join(burks, "burksoran1981.inp"), out_name=os.path.join(burks, "burksoran1981.yaml"),
                    quiet=True)
    for name in KINDS:
        ck2yaml.convert(os.path.join(MECHANISMS, "kinds", name + ".inp"),
                        out_name=os.path.join(MECHANISMS, "kinds", name + ".yaml"), quiet=True)
    for out in CONVERTED:
        # The repository's line endings, whatever the platform wrote, and no
        # date, so a file made again is the same file.
        with open(out, encoding="utf-8") as h:
            text = "".join(l for l in h.readlines() if not l.startswith("date: "))
        with open(out, "w", encoding="utf-8", newline="\n") as h:
            h.write(text)

    yamlFixtures(dump)
    phaseFixtures()
    reactionFixtures()
    rateFixture("gri30", os.path.join(gri, "gri30.yaml"), "gas", 48, 1)
    rateFixture("li2003", os.path.join(li, "li2003.yaml"), "gas", 200, 2)
    rateFixture("kinds", os.path.join(MECHANISMS, "kinds", "kinds.yaml"), "gas", 200, 3)
    rateFixture("h2o2", os.path.join(HERE, "files-3.1.0", "h2o2.yaml"), "ohmech", 100, 4)
    transportFixture("li2003", os.path.join(li, "li2003.yaml"), "gas", 150, 5)
    transportFixture("gri30", os.path.join(gri, "gri30.yaml"), "gas", 40, 6)
    transportFixture("h2o2", os.path.join(HERE, "files-3.1.0", "h2o2.yaml"), "ohmech", 100, 7)
    thermalFixtures()
    flameFixtures()
    reactorFixture("hydrogen", os.path.join(li, "li2003.yaml"), "gas", "H2:2, O2:1, N2:3.76", 1200.0,
                   ct.one_atm, [0.5, 0.9, 1.2])
    reactorFixture("methane", os.path.join(gri, "gri30.yaml"), "gas", "CH4:1, O2:2, N2:7.52", 1600.0,
                   10 * ct.one_atm, [0.5, 0.9])

    thermoFixture("gri30_chemkin", os.path.join(gri, "gri30.yaml"), "gas")
    shipped = os.path.join(HERE, "files-3.1.0")
    for f, phase in [("air.yaml", "air"), ("airNASA9.yaml", "airNASA9"), ("h2o2.yaml", "ohmech"),
                     ("gri30_highT.yaml", "gri30")]:
        thermoFixture(os.path.splitext(f)[0], os.path.join(shipped, f), phase)

    mixtureFixture("gri30", os.path.join(gri, "gri30.yaml"), "gas",
                   [("air", "O2:0.21, N2:0.78, AR:0.01"), ("methane-air", "CH4:1, O2:2, N2:7.52"),
                    ("hydrogen-air", "H2:2, O2:1, N2:3.76"), ("burnt", "equilibrium"),
                    ("uniform", "uniform")], MIXTURE_TEMPERATURES)
    detonationFixtures()
    mixtureFixture("airNASA9", os.path.join(shipped, "airNASA9.yaml"), "airNASA9",
                   [("air", "O2:0.21, N2:0.79"), ("ionised", "N2:0.6, O2:0.1, NO:0.05, N:0.1, O:0.1, NO+:0.025, e-:0.025")],
                   [300.0, 2000.0, 5000.0, 10000.0, 15000.0, 19999.0])


if __name__ == "__main__":
    main()
