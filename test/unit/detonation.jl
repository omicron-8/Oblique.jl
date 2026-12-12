# A detonation in hydrogen, oxygen and argon: the states of Cantera's fixture
# under Oblique's gas, and a detonation started from its ZND structure moving at
# Chapman and Jouguet's speed with that structure behind its shock.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

const DETONATION_MECH = Oblique.readCantera(LI_MECHANISM)

# A detonation of 'test/data/cantera/detonations': the states and the ZND
# structure, a point each t, x, T, p, rho, w, the thermicity and the mass
# fractions.
function readDetonationFixture(name)
  d = Dict{String,Any}("points" => Vector{Vector{Float64}}())
  for line in eachline(joinpath(CHEMISTRY_DATA, "cantera", "detonations", name * ".txt"))
    startswith(line, "#") && continue
    t = split(line)
    if t[1] == "species"
      d["species"] = String.(t[2:end])
    elseif t[1] == "point"
      push!(d["points"], parse.(Float64, t[2:end]))
    else
      d[t[1]] = parse.(Float64, t[2:end])
    end
  end
  return d
end

const DETONATION = readDetonationFixture("li2003_H2-O2-7Ar_6670Pa")

# ---------------------------------------------------------------------------
# Cantera's states under Oblique's gas, whose polynomials are Cantera's: the fresh
# gas's density, the temperature of the von Neumann state, of the
# Chapman-Jouguet state and of every point of the ZND structure from its
# density, pressure and composition, and the jumps conserving the total
# enthalpy with Oblique's enthalpy: the von Neumann and Chapman-Jouguet states'
# alike to 1e-11, and the fresh gas's to 1e-7, its 298 K two below the fits'
# 300 K, where Oblique holds each species' heat capacity at the end's value and
# Cantera extrapolates the polynomial. On Li et al.'s mechanism and on Burks
# and Oran's, whose fixture meets the Chapman-Jouguet tangency to 5.2e-6.
@asfunction @testset "A detonation's states under the mixture's gas" begin
  for (mech, d, tangency) in ((DETONATION_MECH, DETONATION, 1e-6),
                              (Oblique.readCantera(joinpath(CHEMISTRY_DATA, "mechanisms", "burksoran1981",
                                                        "burksoran1981.yaml")),
                               readDetonationFixture("burksoran1981_H2-O2-7Ar_6670Pa"), 1e-5))
    gas = Oblique.IdealGasMixture(mech)
    @test d["species"] == mech.species
    sv(v) = Oblique.SmallVec(Tuple(v))
    T1, p1, rho1 = d["initial"][1:3]
    Y1 = d["initial"][4:end]
    @test abs(p1 / (Oblique.gasConstant(gas; Y = sv(Y1)) * T1) / rho1 - 1) <= 1e-13
    temperature(rho, p, Y) = p / (rho * Oblique.gasConstant(gas; Y = sv(Y)))
    h(T, Y) = Oblique.enthalpy(gas; T = T, Y = sv(Y))
    D = d["cj"][1]
    rhoN, pN, TN, wN = d["vn"]
    @test abs(temperature(rhoN, pN, Y1) / TN - 1) <= 1e-12
    @test abs((h(TN, Y1) + wN^2 / 2) / (h(T1, Y1) + D^2 / 2) - 1) <= 1e-7
    rhoC, pC, TC, wC, aC = d["cj"][2:6]
    YC = d["cj"][7:end]
    @test abs(temperature(rhoC, pC, YC) / TC - 1) <= 1e-12
    @test abs((h(TC, YC) + wC^2 / 2) / (h(TN, Y1) + wN^2 / 2) - 1) <= 1e-11
    @test abs(wC / aC - 1) <= tangency
    worst = maximum(abs(temperature(p[5], p[4], p[8:end]) / p[3] - 1) for p in d["points"])
    @test worst <= 1e-8
  end
end

# ---------------------------------------------------------------------------
# Started from the ZND structure, on 10 cells an induction length under HLLC
# with van Leer's limiter, the positivity limiter and the split step, a
# detonation runs within 0.5% of Chapman and Jouguet's speed from 5 to 10 us,
# the temperature from two to twenty induction lengths behind it within 4% of
# the structure's and the peak heating of its cells' reactors within 15% of the
# structure's induction length (measured: 0.15%, 1.8% and 5.9%), and every
# species sums to the density.
@asfunction @testset "A detonation moves at Chapman and Jouguet's speed" begin
  mech = DETONATION_MECH
  N    = length(mech.species)
  gas  = Oblique.IdealGasMixture(mech)
  kin  = Oblique.Kinetics(mech)
  physics = Oblique.Euler(dim = 1, thermo = gas, source = kin)
  L    = Oblique.layout(physics)
  xi   = DETONATION["induction"][4]
  h    = xi / 10
  xs, len = 40xi, 55xi
  grid = Oblique.CartesianGrid([round(Int, len / h)], [0.0], [len])
  D    = DETONATION["cj"][1]
  pts  = DETONATION["points"]
  px   = [p[2] for p in pts]
  at(j, s) = (i = clamp(searchsortedlast(px, s), 1, length(px) - 1);
              f = clamp((s - px[i]) / (px[i + 1] - px[i]), 0.0, 1.0);
              pts[i][j] + f * (pts[i + 1][j] - pts[i][j]))
  back = 40xi
  Oblique.setBC!(grid, :left, Oblique.Inlet(pressure = at(4, back), density = at(5, back), velocity = [D - at(6, back)],
                                    Y = [at(7 + k, back) for k = 1:N]))
  Oblique.setBC!(grid, :right, Oblique.Zerograd())
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                           positivity = Oblique.PositivityLimiter())
  integ = testRun(Oblique.Problem(physics, space), Oblique.Strang(Oblique.SSPRK3()), grid; wsCells = 200 + 40N, cfl = 0.5,
                  endPolicy = Oblique.LandOnEnd())
  fresh = DETONATION["initial"]
  for c = 1:grid.nCells
    x = Oblique.cellCentroid(grid, c)[1]
    s = xs - x
    if s < 0
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, fresh[3], [0.0], fresh[1], fresh[4:end])
    else
      Y = [at(7 + k, s) for k = 1:N]
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, at(5, s), [D - at(6, s)], at(3, s), Y ./ sum(Y))
    end
  end
  Oblique.sync!(integ)
  own  = sort(Oblique.ownedCells(grid); by = c -> Oblique.cellCentroid(grid, c)[1])
  x    = [Oblique.cellCentroid(grid, c)[1] for c in own]
  pmid = (fresh[2] + DETONATION["vn"][2]) / 2
  front() = (i = findlast(c -> integ.V[c, L.iP] > pmid, own);
             p1 = integ.V[own[i], L.iP]; p2 = integ.V[own[i + 1], L.iP];
             x[i] + (pmid - p1) / (p2 - p1) * (x[i + 1] - x[i]))
  Oblique.solve!(integ, 5.0e-6)
  t1, x1 = integ.t, front()
  Oblique.solve!(integ, 1.0e-5)
  speed = (front() - x1) / (integ.t - t1)
  xf = front()
  T  = [integ.V[c, L.iT] for c in own]
  structure = maximum(abs(T[searchsortedlast(x, xf - d * xi)] / at(3, d * xi) - 1) for d in (2.0, 5.0, 10.0, 20.0))
  reactor = Oblique.Reactor(kin.table, gas, zeros(N), zeros(N))
  rates = zeros(N + 1)
  heat = map(own) do c
    Oblique.stiffRHS!(rates, reactor, [[integ.U[c, L.irhoY[k]] / mech.molarMass[k] for k = 1:N]; integ.V[c, L.iT]])
    rates[N + 1]
  end
  behind = findall(i -> xf - 6xi < x[i] < xf, eachindex(x))
  j = behind[argmax(heat[behind])]
  @test abs(speed / D - 1) <= 0.005
  @test structure <= 0.04
  @test abs((xf - x[j]) / xi - 1) <= 0.15
  @test maximum(abs(sum(integ.U[c, L.irhoY]) / integ.U[c, L.irho] - 1) for c in own) <= 1e-13
end
