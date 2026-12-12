# A mechanism as its files state it: the elements, the species and each
# species' NASA polynomials and molecular parameters, and the reactions with
# their rates, in SI units.
# What reads it is in 'io', and the gas and the kinetics built from it follow.

# The molar gas constant in J/(mol K), the exact SI value Cantera takes.
const MOLAR_GAS_CONSTANT = 8.31446261815324

# The standard pressure the thermodynamic data of Chemkin and Cantera refer
# to, unless a file states another.
const ONE_ATMOSPHERE = 101325.0

# The exact SI constants Cantera takes, and the vacuum permittivity as Cantera
# derives it from them.
const BOLTZMANN       = 1.380649e-23        # J/K
const AVOGADRO        = 6.02214076e23       # 1/mol
const LIGHT_SPEED     = 299792458.0         # m/s
const PLANCK          = 6.62607015e-34      # J s
const ELECTRON_CHARGE = 1.602176634e-19     # C
const FINE_STRUCTURE  = 7.2973525693e-3
const VACUUM_PERMITTIVITY =
  1.0 / (LIGHT_SPEED * LIGHT_SPEED *
         (2 * FINE_STRUCTURE * PLANCK / (ELECTRON_CHARGE * ELECTRON_CHARGE * LIGHT_SPEED)))

"""
    NASAPolynomials

One species' heat capacity, enthalpy and entropy as NASA polynomials: the
fit's temperatures `ranges`, ascending, and on each interval between two of
them nine coefficients, `cp/R = a1/T^2 + a2/T + a3 + a4 T + a5 T^2 + a6 T^3 +
a7 T^4`, `h/(RT)` its integral with the constant `a8/T` and `s/R` with `a9`
[McBride2002](@cite). A fit of seven coefficients [McBride1993](@cite) is held
as nine whose first two are zero, and `nine` says which the source stated.
`referencePressure` is the pressure the entropy refers to, in Pa.
"""
struct NASAPolynomials
  ranges            :: Vector{Float64}
  coefficients      :: Matrix{Float64}     # nine by interval
  nine              :: Bool
  referencePressure :: Float64
end

# A rate constant of Arrhenius's form, 'k = A T^b exp(-Ea / (R T))': A in
# (m^3/mol)^(n - 1)/s for a rate of order n, Ea in J/mol.
struct Arrhenius
  A  :: Float64
  b  :: Float64
  Ea :: Float64
end

# How a falloff reaction's rate passes between its two limits: Lindemann's
# blend, or Troe's and SRI's broadening of it, as Cantera writes them. Troe's
# 'T2' is Inf where a mechanism states three parameters, and SRI's 'd' and 'e'
# are 1 and 0 where it states three.
abstract type FalloffForm end
struct Lindemann <: FalloffForm end
struct Troe <: FalloffForm
  A  :: Float64
  T3 :: Float64
  T1 :: Float64
  T2 :: Float64
end
struct SRI <: FalloffForm
  a :: Float64
  b :: Float64
  c :: Float64
  d :: Float64
  e :: Float64
end

"""
    SpeciesTransport

One species' molecular parameters for the kinetic theory of gases, as a
mechanism's transport data states them [Kee1986](@cite): its `geometry`, 0
for an atom, 1 for a linear molecule and 2 for a nonlinear one; the depth of
its Lennard-Jones potential's well, `wellDepth`, in J, and the potential's
collision `diameter` in m; its `dipole` moment in C m and its
`polarizability` in m^3; and `rotationalRelaxation`, the number of collisions
that relax its rotation at 298 K.
"""
struct SpeciesTransport
  geometry             :: Int
  wellDepth            :: Float64
  diameter             :: Float64
  dipole               :: Float64
  polarizability       :: Float64
  rotationalRelaxation :: Float64
end

# A reaction's forward rate constant: one Arrhenius expression, an elementary
# reaction's or a three-body reaction's; a falloff reaction's two limits and its
# form, the rate the high-pressure limit's broadened, or for a chemically
# activated one the low-pressure limit's; a pressure's interpolation of
# Arrhenius expressions in log k and log p, a pressure stated twice holding the
# sum of its expressions (PLOG); or Chebyshev's polynomials of log10 k in the
# reduced inverse temperature and log pressure, their first coefficient in SI.
abstract type ReactionRate end
struct ArrheniusRate <: ReactionRate
  k :: Arrhenius
end
struct FalloffRate{F<:FalloffForm} <: ReactionRate
  high      :: Arrhenius
  low       :: Arrhenius
  form      :: F
  activated :: Bool
end
struct PlogRate <: ReactionRate
  pressures :: Vector{Float64}       # Pa, ascending
  rates     :: Vector{Arrhenius}
end
struct ChebyshevRate <: ReactionRate
  Tmin         :: Float64
  Tmax         :: Float64
  Pmin         :: Float64          # Pa
  Pmax         :: Float64
  coefficients :: Matrix{Float64}  # temperature by pressure
end

# A reaction as its mechanism states it: its species and coefficients by the
# species' index, merged and in the order written; whether it runs backward
# too; its rate; and its third body, as Cantera reads it: 'collider' 0 for
# none, -1 for every species weighted by its efficiency, the stated ones and
# 'defaultEfficiency' for the rest, or a species' index for that species
# alone, written in the equation as a reactant and a product.
struct Reaction
  equation          :: String
  reactants         :: Vector{Pair{Int,Float64}}
  products          :: Vector{Pair{Int,Float64}}
  reversible        :: Bool
  duplicate         :: Bool
  rate              :: ReactionRate
  collider          :: Int
  efficiencies      :: Vector{Pair{Int,Float64}}
  defaultEfficiency :: Float64
end

"""
    Mechanism

A gas's elements and species, each species' thermodynamics and molecular
parameters and the reactions between them, as a mechanism states them, read by `readChemkin` or
`readCantera` and in SI units. `species` names the species in the mechanism's
order, the order of a composition; `atoms[k, e]` counts element `e` in species
`k`; the masses are in kg/mol; `reactions` lists the reactions in the
mechanism's order, a reverse rate stated with one as a reaction of its own
after it, as Cantera reads it, and `transport` each species' molecular
parameters ([`SpeciesTransport`](@ref)), `nothing` for a species whose file
states none. A mechanism without reactions is a frozen gas.
"""
struct Mechanism
  name       :: String
  elements   :: Vector{String}
  atomicMass :: Vector{Float64}
  species    :: Vector{String}
  atoms      :: Matrix{Float64}
  molarMass  :: Vector{Float64}
  thermo     :: Vector{NASAPolynomials}
  reactions  :: Vector{Reaction}
  transport  :: Vector{Union{Nothing,SpeciesTransport}}
end

Mechanism(name, elements, atomicMass, species, atoms, molarMass, thermo) =
  Mechanism(name, elements, atomicMass, species, atoms, molarMass, thermo, Reaction[])
Mechanism(name, elements, atomicMass, species, atoms, molarMass, thermo, reactions) =
  Mechanism(name, elements, atomicMass, species, atoms, molarMass, thermo, reactions,
            Union{Nothing,SpeciesTransport}[nothing for _ in species])

Base.show(io::IO, m::Mechanism) =
  print(io, "Mechanism(\"", m.name, "\": ", length(m.elements), " elements, ",
        length(m.species), " species, ", length(m.reactions), " reactions)")

# A species' molar mass from its atoms, element by element in the
# mechanism's order.
function molarMassOf(atoms::AbstractVector, atomicMass::AbstractVector)
  w = 0.0
  for e in eachindex(atoms)
    atoms[e] == 0 || (w += atoms[e] * atomicMass[e])
  end
  return w
end

# The standard atomic weights in g/mol, Cantera's own table, so a species'
# molar mass is Cantera's to round-off: the elements of stable isotopes, and
# deuterium, tritium and the electron.
const ATOMIC_WEIGHTS = Dict{String,Float64}(
  "H" => 1.008, "He" => 4.002602, "Li" => 6.94, "Be" => 9.0121831, "B" => 10.81,
  "C" => 12.011, "N" => 14.007, "O" => 15.999, "F" => 18.998403163, "Ne" => 20.1797,
  "Na" => 22.98976928, "Mg" => 24.305, "Al" => 26.9815384, "Si" => 28.085,
  "P" => 30.973761998, "S" => 32.06, "Cl" => 35.45, "Ar" => 39.95, "K" => 39.0983,
  "Ca" => 40.078, "Sc" => 44.955908, "Ti" => 47.867, "V" => 50.9415, "Cr" => 51.9961,
  "Mn" => 54.938043, "Fe" => 55.845, "Co" => 58.933194, "Ni" => 58.6934, "Cu" => 63.546,
  "Zn" => 65.38, "Ga" => 69.723, "Ge" => 72.63, "As" => 74.921595, "Se" => 78.971,
  "Br" => 79.904, "Kr" => 83.798, "Rb" => 85.4678, "Sr" => 87.62, "Y" => 88.90584,
  "Zr" => 91.224, "Nb" => 92.90637, "Mo" => 95.95, "Ru" => 101.07, "Rh" => 102.90549,
  "Pd" => 106.42, "Ag" => 107.8682, "Cd" => 112.414, "In" => 114.818, "Sn" => 118.71,
  "Sb" => 121.76, "Te" => 127.6, "I" => 126.90447, "Xe" => 131.293, "Cs" => 132.90545196,
  "Ba" => 137.327, "La" => 138.90547, "Ce" => 140.116, "Pr" => 140.90766, "Nd" => 144.242,
  "Sm" => 150.36, "Eu" => 151.964, "Gd" => 157.25, "Tb" => 158.925354, "Dy" => 162.5,
  "Ho" => 164.930328, "Er" => 167.259, "Tm" => 168.934218, "Yb" => 173.045,
  "Lu" => 174.9668, "Hf" => 178.486, "Ta" => 180.94788, "W" => 183.84, "Re" => 186.207,
  "Os" => 190.23, "Ir" => 192.217, "Pt" => 195.084, "Au" => 196.96657, "Hg" => 200.592,
  "Tl" => 204.38, "Pb" => 207.2, "Bi" => 208.9804, "Th" => 232.0377, "Pa" => 231.03588,
  "U" => 238.02891, "D" => 2.0141017781, "Tr" => 3.016049282, "E" => 0.000548579908872828318)

# An element's atomic weight in kg/mol, matched without regard to case as the
# mechanisms write symbols both ways ('AR', 'Ar').
function standardAtomicMass(symbol::AbstractString)
  for (s, w) in ATOMIC_WEIGHTS
    lowercase(s) == lowercase(symbol) && return w / 1000
  end
  error("the element '", symbol, "' has no standard atomic weight here; state its mass in ",
        "the mechanism.")
end

# A seven-coefficient fit as nine, its first two zero.
nineOfSeven(a) = [0.0, 0.0, a[1], a[2], a[3], a[4], a[5], a[6], a[7]]

# The polynomial of a constant heat capacity cp0 in J/(mol K), holding the
# enthalpy h0 in J/mol and the entropy s0 in J/(mol K) at T0.
function constantCpCoefficients(T0, h0, s0, cp0)
  R  = MOLAR_GAS_CONSTANT
  a3 = cp0 / R
  return [0.0, 0.0, a3, 0.0, 0.0, 0.0, 0.0, (h0 - cp0 * T0) / R, (s0 - cp0 * log(T0)) / R]
end
