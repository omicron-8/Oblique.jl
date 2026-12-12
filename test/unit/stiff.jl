# The stiff integrator for one small system: Rosenbrock's methods and the
# linearly implicit Euler, alone and extrapolated, on the Bari test set's
# problems against its references, each method's order, a linear invariant
# kept, nothing allocated, and a failure as a status; and alpha-QSS on
# problems stating their creation and destruction rates.
#
# Part of the suite in test/runtests.jl, which includes common.jl first.

# Robertson's chemical kinetics, HIRES and van der Pol's oscillator at
# epsilon 1e-6, as the Bari test set states them (Mazzia & Magherini), each
# with its Jacobian.
struct RobertsonProblem end
function Oblique.stiffRHS!(du, ::RobertsonProblem, y)
  du[1] = -0.04 * y[1] + 1e4 * y[2] * y[3]
  du[2] = 0.04 * y[1] - 1e4 * y[2] * y[3] - 3e7 * y[2]^2
  du[3] = 3e7 * y[2]^2
  return du
end
function Oblique.stiffJacobian!(J, du, p::RobertsonProblem, y)
  Oblique.stiffRHS!(du, p, y)
  J[1, 1] = -0.04; J[1, 2] = 1e4 * y[3];             J[1, 3] = 1e4 * y[2]
  J[2, 1] = 0.04;  J[2, 2] = -1e4 * y[3] - 6e7 * y[2]; J[2, 3] = -1e4 * y[2]
  J[3, 1] = 0.0;   J[3, 2] = 6e7 * y[2];             J[3, 3] = 0.0
  return J
end

struct HiresProblem end
function Oblique.stiffRHS!(du, ::HiresProblem, y)
  du[1] = -1.71 * y[1] + 0.43 * y[2] + 8.32 * y[3] + 0.0007
  du[2] = 1.71 * y[1] - 8.75 * y[2]
  du[3] = -10.03 * y[3] + 0.43 * y[4] + 0.035 * y[5]
  du[4] = 8.32 * y[2] + 1.71 * y[3] - 1.12 * y[4]
  du[5] = -1.745 * y[5] + 0.43 * y[6] + 0.43 * y[7]
  du[6] = -280.0 * y[6] * y[8] + 0.69 * y[4] + 1.71 * y[5] - 0.43 * y[6] + 0.69 * y[7]
  du[7] = 280.0 * y[6] * y[8] - 1.81 * y[7]
  du[8] = -du[7]
  return du
end
function Oblique.stiffJacobian!(J, du, p::HiresProblem, y)
  Oblique.stiffRHS!(du, p, y)
  J .= 0
  J[1, 1] = -1.71; J[1, 2] = 0.43; J[1, 3] = 8.32
  J[2, 1] = 1.71;  J[2, 2] = -8.75
  J[3, 3] = -10.03; J[3, 4] = 0.43; J[3, 5] = 0.035
  J[4, 2] = 8.32; J[4, 3] = 1.71; J[4, 4] = -1.12
  J[5, 5] = -1.745; J[5, 6] = 0.43; J[5, 7] = 0.43
  J[6, 4] = 0.69; J[6, 5] = 1.71; J[6, 6] = -280.0 * y[8] - 0.43; J[6, 7] = 0.69; J[6, 8] = -280.0 * y[6]
  J[7, 6] = 280.0 * y[8]; J[7, 7] = -1.81; J[7, 8] = 280.0 * y[6]
  for j = 1:8
    J[8, j] = -J[7, j]
  end
  return J
end

struct VanDerPolProblem end
function Oblique.stiffRHS!(du, ::VanDerPolProblem, y)
  du[1] = y[2]
  du[2] = ((1 - y[1]^2) * y[2] - y[1]) / 1e-6
  return du
end
function Oblique.stiffJacobian!(J, du, p::VanDerPolProblem, y)
  Oblique.stiffRHS!(du, p, y)
  J[1, 1] = 0.0; J[1, 2] = 1.0
  J[2, 1] = (-2 * y[1] * y[2] - 1) / 1e-6; J[2, 2] = (1 - y[1]^2) / 1e-6
  return J
end

# Robertson's kinetics by its creation and destruction rates, for the
# quasi-steady-state method.
Oblique.quasiSteadyCount(::RobertsonProblem) = 3
function Oblique.stiffCreationDestruction!(q, d, ::RobertsonProblem, y)
  q[1] = 1e4 * y[2] * y[3];  d[1] = 0.04 * y[1]
  q[2] = 0.04 * y[1];        d[2] = 1e4 * y[2] * y[3] + 3e7 * y[2]^2
  q[3] = 3e7 * y[2]^2;       d[3] = 0.0
  return q, d
end

# A decay chain and a quadratic decay, y = (e^-t, e^-t - e^-2t, 1 / (1 + t)),
# by their creation and destruction rates.
struct ChainProblem end
Oblique.quasiSteadyCount(::ChainProblem) = 3
function Oblique.stiffCreationDestruction!(q, d, ::ChainProblem, y)
  q[1] = 0.0;  d[1] = y[1]
  q[2] = y[1]; d[2] = 2 * y[2]
  q[3] = 0.0;  d[3] = y[3]^2
  return q, d
end

# A smooth system with a known solution: a rotation and a decay,
# y = (cos t, -sin t, 1 / (1 + t)).
struct SmoothProblem end
function Oblique.stiffRHS!(du, ::SmoothProblem, y)
  du[1] = y[2]
  du[2] = -y[1]
  du[3] = -y[3]^2
  return du
end
function Oblique.stiffJacobian!(J, du, p::SmoothProblem, y)
  Oblique.stiffRHS!(du, p, y)
  J .= 0
  J[1, 2] = 1.0; J[2, 1] = -1.0; J[3, 3] = -2 * y[3]
  return J
end

const TEST_SET = (("Robertson", RobertsonProblem(), [1.0, 0.0, 0.0], 1e11,
                   [0.2083340149701255e-07, 0.8333360770334713e-13, 0.9999999791665050e+00]),
                  ("HIRES", HiresProblem(), [1.0, 0, 0, 0, 0, 0, 0, 0.0057], 321.8122,
                   [0.7371312573325668e-3, 0.1442485726316185e-3, 0.5888729740967575e-4, 0.1175651343283149e-2,
                    0.2386356198831331e-2, 0.6238968252742796e-2, 0.2849998395185769e-2, 0.2850001604814231e-2]),
                  ("van der Pol", VanDerPolProblem(), [2.0, 0.0], 2.0,
                   [0.1706167732170483e+01, -0.8928097010247975e+00]))

function stiffRun(method, problem, y0, interval; h = 1e-6)
  M = length(y0)
  w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, M)), M)
  y = copy(y0)
  return y, Oblique.stiffIntegrate!(y, method, problem, interval, h, w), w
end

# ---------------------------------------------------------------------------
# Each problem of the test set against its reference, the largest error
# relative to each component, at rtol 1e-6 and 1e-8 (atol a millionth of it):
# the Rosenbrock methods and SEULEX within 5e-5 at 1e-6 and nearer at 1e-8,
# measured 3e-8 to 4.5e-5; the Euler alone within its first order, 2e-2.
@asfunction @testset "The test set's problems against their references" begin
  fourMethods(tol) = (Oblique.Rodas4(rtol = tol, atol = tol * 1e-6, maxSteps = 100_000),
                  Oblique.Rodas5P(rtol = tol, atol = tol * 1e-6, maxSteps = 100_000),
                  Oblique.ROS34PW2(rtol = tol, atol = tol * 1e-6, maxSteps = 100_000),
                  Oblique.SEULEX(rtol = tol, atol = tol * 1e-6, maxSteps = 100_000))
  for (name, problem, y0, tEnd, ref) in TEST_SET
    for (m6, m8) in zip(fourMethods(1e-6), fourMethods(1e-8))
      label = (name, nameof(typeof(m6)))
      y6, out6, _ = stiffRun(m6, problem, y0, tEnd)
      y8, out8, _ = stiffRun(m8, problem, y0, tEnd)
      e6 = maximum(abs.(y6 .- ref) ./ abs.(ref))
      e8 = maximum(abs.(y8 .- ref) ./ abs.(ref))
      @test (label, out6.status, out8.status) == (label, 0, 0)
      @test (label, e6 < 5e-5, e8 < e6) == (label, true, true)
    end
    y, out, _ = stiffRun(Oblique.LinearlyImplicitEuler(rtol = 1e-6, atol = 1e-12, maxSteps = 1_000_000), problem, y0, tEnd)
    @test out.status == 0 && maximum(abs.(y .- ref) ./ abs.(ref)) < 2e-2
  end
end

# ---------------------------------------------------------------------------
# Each method's order: the smooth problem over [0, 1] in equal substeps, each
# its own interval as a split step restarts them, its error control off;
# halving the substep divides the error by 2^p, p 4 for Rodas4, 5 for Rodas5P
# (4.6 measured at these steps, its estimate's order 4 beside it), 3 for
# ROS34PW2 and 1 for the Euler.
@asfunction @testset "Each method's order" begin
  exact = [cos(1.0), -sin(1.0), 0.5]
  function equalSteps(method, n)
    M = 3
    w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, M)), M)
    y = [1.0, 0.0, 1.0]
    for _ = 1:n
      Oblique.stiffIntegrate!(y, method, SmoothProblem(), 1.0 / n, 1.0 / n, w)
    end
    return maximum(abs.(y .- exact))
  end
  loose(T) = T(rtol = 1e10, atol = 1e10)
  for (T, p) in ((Oblique.Rodas4, 4), (Oblique.Rodas5P, 4.5), (Oblique.ROS34PW2, 3), (Oblique.LinearlyImplicitEuler, 1))
    e1, e2 = equalSteps(loose(T), 8), equalSteps(loose(T), 16)
    @test (nameof(T), log2(e1 / e2) > p - 0.25) == (nameof(T), true)
  end
end

# What an integration from Robertson's start allocates, behind a function
# barrier so its arguments' types are known.
function integrationAllocation(method, problem, y, w)
  y .= (1.0, 0.0, 0.0)
  Oblique.stiffIntegrate!(y, method, problem, 40.0, 1e-6, w)
  y .= (1.0, 0.0, 0.0)
  return @allocated Oblique.stiffIntegrate!(y, method, problem, 40.0, 1e-6, w)
end

# ---------------------------------------------------------------------------
# Robertson's three concentrations sum to one, a linear invariant every
# method keeps to round-off; an integration allocates nothing; and a method
# out of substeps reports it as its outcome, a loop body's to reduce.
@asfunction @testset "An invariant, no allocation, a failure as a status" begin
  for method in (Oblique.Rodas4(), Oblique.Rodas5P(), Oblique.ROS34PW2(), Oblique.SEULEX(), Oblique.LinearlyImplicitEuler())
    y, out, w = stiffRun(method, RobertsonProblem(), [1.0, 0.0, 0.0], 40.0)
    @test (nameof(typeof(method)), abs(sum(y) - 1) <= 1e-14) == (nameof(typeof(method)), true)
    a = integrationAllocation(method, RobertsonProblem(), y, w)
    @test (nameof(typeof(method)), a) == (nameof(typeof(method)), 0)
  end
  y, out, _ = stiffRun(Oblique.Rodas4(maxSteps = 5), VanDerPolProblem(), [2.0, 0.0], 2.0)
  @test out.status == Oblique.STIFF_TOO_MANY && out.steps + out.rejected == 5
  @test occursin("columns", sprint(showerror, try Oblique.SEULEX(columns = 1) catch e; e end))
end

# ---------------------------------------------------------------------------
# Mott, Oran and van Leer's alpha-QSS, on a problem stating its creation and
# destruction rates: second order on the decay chain in equal substeps, its
# error control off (the error falling by 4.0 a halving); every concentration
# positive through Robertson's kinetics to 1e11, where the method, conserving
# no linear invariant, lets their sum drift (0.12 at rtol 1e-5, measured), so
# a reactor closes its density and energy itself; nothing allocated; and a
# method out of substeps reports it as its outcome.
@asfunction @testset "The quasi-steady-state method" begin
  exact = [exp(-1.0), exp(-1.0) - exp(-2.0), 0.5]
  function equalSteps(n)
    method = Oblique.AlphaQSS(rtol = 1e10, atol = 1e10)
    w = Oblique.stiffWork(method, zeros(Oblique.stiffScratch(method, 3)), 3)
    y = [1.0, 0.0, 1.0]
    for _ = 1:n
      Oblique.stiffIntegrate!(y, method, ChainProblem(), 1.0 / n, 1.0 / n, w)
    end
    return maximum(abs.(y .- exact))
  end
  @test log2(equalSteps(16) / equalSteps(32)) > 1.95
  y, out, w = stiffRun(Oblique.AlphaQSS(rtol = 1e-3, atol = 1e-20, maxSteps = 10_000_000), RobertsonProblem(),
                       [1.0, 0.0, 0.0], 1e11)
  @test out.status == 0 && all(>(0), y)
  @test integrationAllocation(Oblique.AlphaQSS(), RobertsonProblem(), y, w) == 0
  y, out, _ = stiffRun(Oblique.AlphaQSS(maxSteps = 5), RobertsonProblem(), [1.0, 0.0, 0.0], 40.0)
  @test out.status == Oblique.STIFF_TOO_MANY && out.steps + out.rejected == 5
end
