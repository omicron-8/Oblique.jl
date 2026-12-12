#
# What Oblique's stiff methods cost on a reactor restarted as a split step
# restarts it. A measurement, not a gate; its twin for Cantera's
# CVODES is 'python test/data/cantera/make.py cvodes'.
#
#     julia test/stiffbench.jl
#
# The reactor fixtures' ignitions, hydrogen and air at 1200 K and 1 atm on Li
# et al.'s mechanism and methane and air at 1600 K and 10 atm on GRI-Mech 3.0,
# over 1.5 delays at rtol 1e-6 and 1e-9, by Rodas4, Rodas5P, ROS34PW2 and
# SEULEX, on one core, warm, the least of three runs:
#
#   * RESTARTED, in 1000 pieces, each from the last substep;
#   * WHOLE, in legs ending at the fixture's states;
#   * the substeps and rejections, the largest error at the fixture's states
#     (at rtol 1e-13) that fall on a piece's end, the temperature relative and
#     the mass fractions absolute, and the ignition delay's error, its
#     crossing of T0 + 400 K interpolated between pieces.
#
using Oblique, Printf

const DATA = joinpath(@__DIR__, "data")

function readReactor(name)
  fx = Dict{String,Any}("states" => Any[])
  for line in eachline(joinpath(DATA, "cantera", "reactors", name * ".txt"))
    w = split(line)
    (isempty(w) || w[1] == "#") && continue
    if w[1] == "initial"
      fx["T0"], fx["P0"], fx["Y0"] = parse(Float64, w[2]), parse(Float64, w[3]), parse.(Float64, w[4:end])
    elseif w[1] == "delay"
      fx["delay"] = parse(Float64, w[2])
    elseif w[1] == "state"
      v = parse.(Float64, w[2:end])
      push!(fx["states"], (f = v[1], T = v[2], Y = v[4:end]))
    end
  end
  return fx
end

function reactorSetup(path, fx)
  mech = Oblique.readCantera(path)
  source = Oblique.Kinetics(mech)
  gas = Oblique.IdealGasMixture(mech)
  W = source.molarMass
  N = length(W)
  rc = Oblique.Reactor(source.table, gas, zeros(N), zeros(N))
  Y0 = fx["Y0"]
  rho = fx["P0"] / (Oblique.gasConstant(gas; Y = Oblique.SmallVec(Tuple(Y0))) * fx["T0"])
  return rc, W, rho, [rho .* Y0 ./ W; fx["T0"]]
end

stateError(y, W, rho, s) = max(abs(y[end] / s.T - 1), maximum(abs.(y[1:end-1] .* W ./ rho .- s.Y)))

function restarted(method, rc, W, rho, y0, fx, pieces, span)
  y = copy(y0)
  M = length(y)
  w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, M)), M)
  dt = span * fx["delay"] / pieces
  marks = Dict(round(Int, s.f * pieces / span) => s for s in fx["states"]
               if abs(s.f * pieces / span - round(s.f * pieces / span)) < 1e-9)
  h, steps, rejected, worst, delay, Tprev = dt, 0, 0, 0.0, NaN, y[M]
  for i = 1:pieces
    out = Oblique.stiffIntegrate!(y, method, rc, dt, h, w)
    out.status == 0 || error(nameof(typeof(method)), " failed with status ", out.status)
    h = out.step
    steps += out.steps
    rejected += out.rejected
    if isnan(delay) && y[M] > fx["T0"] + 400
      delay = (i - 1) * dt + (fx["T0"] + 400 - Tprev) / (y[M] - Tprev) * dt
    end
    Tprev = y[M]
    haskey(marks, i) && (worst = max(worst, stateError(y, W, rho, marks[i])))
  end
  return steps, rejected, worst, abs(delay / fx["delay"] - 1)
end

function whole(method, rc, W, rho, y0, fx, span)
  y = copy(y0)
  M = length(y)
  w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, M)), M)
  legs = [[s.f for s in fx["states"]]; span]
  t, h, steps, worst = 0.0, 1e-3 * fx["delay"], 0, 0.0
  for (k, f) in enumerate(legs)
    out = Oblique.stiffIntegrate!(y, method, rc, f * fx["delay"] - t, h, w)
    out.status == 0 || error(nameof(typeof(method)), " failed with status ", out.status)
    h, t = out.step, f * fx["delay"]
    steps += out.steps + out.rejected
    k <= length(fx["states"]) && (worst = max(worst, stateError(y, W, rho, fx["states"][k])))
  end
  return steps, worst
end

function leastOfThree(f)
  f()
  return minimum(@elapsed(f()) for _ = 1:3)
end

function main()
  println("mechanism  rtol   method     restarted ms  substeps rejected  worst at the states  delay      ",
          "whole ms  substeps  worst")
  for (name, mech) in (("hydrogen", "li2003"), ("methane", "gri30"))
    fx = readReactor(name)
    rc, W, rho, y0 = reactorSetup(joinpath(DATA, "mechanisms", mech, mech * ".yaml"), fx)
    for rtol in (1e-6, 1e-9)
      for method in (Oblique.Rodas4(rtol = rtol, maxSteps = 100_000), Oblique.Rodas5P(rtol = rtol, maxSteps = 100_000),
                     Oblique.ROS34PW2(rtol = rtol, maxSteps = 100_000), Oblique.SEULEX(rtol = rtol, maxSteps = 100_000))
        tr = leastOfThree(() -> restarted(method, rc, W, rho, y0, fx, 1000, 1.5))
        s, r, worst, dd = restarted(method, rc, W, rho, y0, fx, 1000, 1.5)
        tw = leastOfThree(() -> whole(method, rc, W, rho, y0, fx, 1.5))
        sw, ww = whole(method, rc, W, rho, y0, fx, 1.5)
        @printf("%-9s  %.0e  %-9s  %9.1f    %7d  %6d    %9.2e          %8.2e  %7.1f  %7d  %9.2e\n",
                name, rtol, nameof(typeof(method)), 1e3 * tr, s, r, worst, dd, 1e3 * tw, sw, ww)
      end
    end
  end
end

main()
