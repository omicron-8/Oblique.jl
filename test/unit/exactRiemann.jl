# The exact solution of the Riemann problem for an ideal gas (Toro, *Riemann
# Solvers and Numerical Methods for Fluid Dynamics*, chapter 4): the star
# pressure by Newton's method on the pressure function, then the solution sampled
# along x/t. A state is (rho, u, p), u normal to the initial discontinuity. It
# needs nothing but Base, so a driver's plotting cell can include it too.

# The star region's pressure and velocity.
function riemannStar(WL, WR, gamma)
  rhoL, uL, pL = WL
  rhoR, uR, pR = WR
  cL, cR = sqrt(gamma * pL / rhoL), sqrt(gamma * pR / rhoR)
  2 * (cL + cR) / (gamma - 1) > uR - uL ||
    error("the initial states generate a vacuum, which this solver does not sample")

  # The pressure function f_K(p) of one side and its derivative: a shock where
  # p exceeds the side's pressure, a rarefaction otherwise.
  function side(p, rho, pK, c)
    if p > pK
      A, B = 2 / ((gamma + 1) * rho), (gamma - 1) / (gamma + 1) * pK
      s = sqrt(A / (B + p))
      return (p - pK) * s, s * (1 - (p - pK) / (2 * (B + p)))
    end
    r = p / pK
    return 2 * c / (gamma - 1) * (r^((gamma - 1) / (2 * gamma)) - 1),
           r^(-(gamma + 1) / (2 * gamma)) / (rho * c)
  end

  # Start from the two-rarefaction approximation, exact when both waves are
  # rarefactions, and iterate to round-off.
  z = (gamma - 1) / (2 * gamma)
  p = ((cL + cR - (gamma - 1) / 2 * (uR - uL)) / (cL / pL^z + cR / pR^z))^(1 / z)
  for _ = 1:100
    fL, dL = side(p, rhoL, pL, cL)
    fR, dR = side(p, rhoR, pR, cR)
    pNew = max(p - (fL + fR + uR - uL) / (dL + dR), 1.0e-6 * p)
    converged = abs(pNew - p) <= 1.0e-15 * (pNew + p)
    p = pNew
    converged && break
  end
  fL, _ = side(p, rhoL, pL, cL)
  fR, _ = side(p, rhoR, pR, cR)
  return p, (uL + uR) / 2 + (fR - fL) / 2
end

# The state at x/t = xi, from the star pressure and velocity.
function riemannSample(WL, WR, gamma, pStar, uStar, xi)
  rhoL, uL, pL = WL
  rhoR, uR, pR = WR
  g1, g2 = (gamma - 1) / (gamma + 1), (gamma - 1) / (2 * gamma)

  if xi <= uStar                                   # left of the contact
    cL = sqrt(gamma * pL / rhoL)
    if pStar > pL                                  # a left shock
      xi <= uL - cL * sqrt((gamma + 1) / (2 * gamma) * pStar / pL + g2) && return (rhoL, uL, pL)
      return (rhoL * (pStar / pL + g1) / (g1 * pStar / pL + 1), uStar, pStar)
    end
    xi <= uL - cL && return (rhoL, uL, pL)         # ahead of the fan
    cStar = cL * (pStar / pL)^g2
    xi >= uStar - cStar && return (rhoL * (pStar / pL)^(1 / gamma), uStar, pStar)
    c = 2 / (gamma + 1) * (cL + (gamma - 1) / 2 * (uL - xi))
    return (rhoL * (c / cL)^(2 / (gamma - 1)), 2 / (gamma + 1) * (cL + (gamma - 1) / 2 * uL + xi),
            pL * (c / cL)^(2 * gamma / (gamma - 1)))
  end

  cR = sqrt(gamma * pR / rhoR)                     # right of the contact
  if pStar > pR                                    # a right shock
    xi >= uR + cR * sqrt((gamma + 1) / (2 * gamma) * pStar / pR + g2) && return (rhoR, uR, pR)
    return (rhoR * (pStar / pR + g1) / (g1 * pStar / pR + 1), uStar, pStar)
  end
  xi >= uR + cR && return (rhoR, uR, pR)
  cStar = cR * (pStar / pR)^g2
  xi <= uStar + cStar && return (rhoR * (pStar / pR)^(1 / gamma), uStar, pStar)
  c = 2 / (gamma + 1) * (cR - (gamma - 1) / 2 * (uR - xi))
  return (rhoR * (c / cR)^(2 / (gamma - 1)), 2 / (gamma + 1) * (-cR + (gamma - 1) / 2 * uR + xi),
          pR * (c / cR)^(2 * gamma / (gamma - 1)))
end

# The solution at time t > 0 at the points x, the discontinuity starting at x0:
# three vectors, density, velocity and pressure.
function exactRiemann(WL, WR, gamma, x, x0, t)
  pStar, uStar = riemannStar(WL, WR, gamma)
  W = [riemannSample(WL, WR, gamma, pStar, uStar, (xi - x0) / t) for xi in x]
  return first.(W), getindex.(W, 2), last.(W)
end

# ---------------------------------------------------------------------------
# The same for a thermally perfect gas on each side, its heat capacity a
# function of the temperature: a gas is '(R, cp, h, kinks)', its gas constant,
# 'cp(T)' and 'h(T)' per kilogram and the temperatures where cp's derivative
# jumps, a fit's breakpoints. An isentrope holds 'phi(T) - R ln p', 'dphi = cp
# dT / T', and the Riemann invariant 'u -+ G(T)', 'dG = cp dT / c' with
# 'c^2 = cp R T / (cp - R)'; a shock's state is found on the Hugoniot
# 'h2 - h1 = (p2 - p1)(1/rho1 + 1/rho2)/2' by Newton's method. The integrals are
# Gauss and Legendre's of five points on panels split at the kinks, and the
# star pressure is bisected. A state is (rho, u, p).

const GL5_NODES   = (0.0, sqrt(5 - 2 * sqrt(10 / 7)) / 3, -sqrt(5 - 2 * sqrt(10 / 7)) / 3,
                     sqrt(5 + 2 * sqrt(10 / 7)) / 3, -sqrt(5 + 2 * sqrt(10 / 7)) / 3)
const GL5_WEIGHTS = (128 / 225, (322 + 13 * sqrt(70)) / 900, (322 + 13 * sqrt(70)) / 900,
                     (322 - 13 * sqrt(70)) / 900, (322 - 13 * sqrt(70)) / 900)

# The integral of f from a to b over 'panels' panels, split at the kinks.
function kinkedIntegral(f, a, b, kinks; panels = 64)
  lo, hi = minmax(a, b)
  points = vcat(lo, sort!(filter(k -> lo < k < hi, collect(Float64, kinks))), hi)
  total = 0.0
  for i = 1:length(points) - 1
    p, q = points[i], points[i + 1]
    for k = 0:panels - 1
      x1, x2 = p + (q - p) * k / panels, p + (q - p) * (k + 1) / panels
      for (x, w) in zip(GL5_NODES, GL5_WEIGHTS)
        total += w * (x2 - x1) / 2 * f((x1 + x2) / 2 + (x2 - x1) / 2 * x)
      end
    end
  end
  return b >= a ? total : -total
end

perfectSound(gas, T) = (cp = gas.cp(T); sqrt(cp * gas.R * T / (cp - gas.R)))
perfectPhi(gas, Ta, Tb) = kinkedIntegral(T -> gas.cp(T) / T, Ta, Tb, gas.kinks)
perfectG(gas, Ta, Tb)   = kinkedIntegral(T -> gas.cp(T) / perfectSound(gas, T), Ta, Tb, gas.kinks)

# The temperature on the isentrope through (pK, TK) at the pressure p.
function isentropeTemperature(gas, pK, TK, p)
  T = TK * (p / pK)^0.25
  for _ = 1:100
    F = perfectPhi(gas, TK, T) - gas.R * log(p / pK)
    dT = F / (gas.cp(T) / T)
    T -= dT
    abs(dT) <= 1.0e-14 * T && break
  end
  return T
end

# The temperature behind a shock into (rhoK, pK, TK) of pressure p.
function hugoniotTemperature(gas, rhoK, pK, TK, p)
  T = TK * p / pK
  for _ = 1:100
    F  = gas.h(T) - gas.h(TK) - (p - pK) * (1 / rhoK + gas.R * T / p) / 2
    dF = gas.cp(T) - (p - pK) * gas.R / (2p)
    dT = F / dF
    T -= dT
    abs(dT) <= 1.0e-14 * T && break
  end
  return T
end

# The side's pressure function f_K(p), the star velocity being 'uL - fL' and
# 'uR + fR', and the star state's temperature.
function perfectSide(gas, W, p)
  rho, _, pK = W
  TK = pK / (rho * gas.R)
  if p > pK
    T = hugoniotTemperature(gas, rho, pK, TK, p)
    return sqrt((p - pK) * (1 / rho - gas.R * T / p)), T
  end
  T = isentropeTemperature(gas, pK, TK, p)
  return -perfectG(gas, T, TK), T
end

function perfectStar(WL, WR, gasL, gasR)
  f(p) = perfectSide(gasL, WL, p)[1] + perfectSide(gasR, WR, p)[1] + WR[2] - WL[2]
  lo, hi = 1.0e-6 * min(WL[3], WR[3]), 1.0e3 * max(WL[3], WR[3])
  f(lo) < 0 || error("the initial states generate a vacuum, which this solver does not sample")
  for _ = 1:200
    m = sqrt(lo * hi)
    f(m) > 0 ? (hi = m) : (lo = m)
  end
  p = sqrt(lo * hi)
  fL, TL = perfectSide(gasL, WL, p)
  fR, TR = perfectSide(gasR, WR, p)
  return p, (WL[2] + WR[2]) / 2 + (fR - fL) / 2, TL, TR
end

# The state at x/t = xi: (rho, u, p). The left side's waves run at u - c, the
# right side's at u + c, so the right side is the left one mirrored.
function perfectSample(WL, WR, gasL, gasR, star, xi)
  pStar, uStar, TLs, TRs = star
  xi <= uStar && return perfectSideSample(gasL, WL, pStar, uStar, TLs, xi, -1)
  return perfectSideSample(gasR, WR, pStar, uStar, TRs, xi, 1)
end

function perfectSideSample(gas, W, pStar, uStar, TStar, xi, s)
  rho, u, p = W
  TK = p / (rho * gas.R)
  if pStar > p
    m = sqrt((pStar - p) / (1 / rho - gas.R * TStar / pStar))
    shock = u + s * m / rho
    return s * (xi - shock) >= 0 ? W : (pStar / (gas.R * TStar), uStar, pStar)
  end
  s * (xi - (u + s * perfectSound(gas, TK))) >= 0 && return W
  s * (xi - (uStar + s * perfectSound(gas, TStar))) <= 0 && return (pStar / (gas.R * TStar), uStar, pStar)
  velocity(T) = u - s * perfectG(gas, T, TK)
  lo, hi = TStar, TK                         # the fan's temperature falls toward the star
  for _ = 1:100
    T = (lo + hi) / 2
    ((velocity(T) + s * perfectSound(gas, T) - xi) * s > 0) == true ? (hi = T) : (lo = T)
  end
  T  = (lo + hi) / 2
  pT = p * exp(perfectPhi(gas, TK, T) / gas.R)
  return (pT / (gas.R * T), velocity(T), pT)
end

function exactRiemannPerfect(WL, WR, gasL, gasR, x, x0, t)
  star = perfectStar(WL, WR, gasL, gasR)
  W = [perfectSample(WL, WR, gasL, gasR, star, (xi - x0) / t) for xi in x]
  return first.(W), getindex.(W, 2), last.(W)
end

# The state behind a normal shock standing in the supersonic stream W1: on the
# Rayleigh line 'p2 = p1 + m^2 (v1 - v2)', 'm = rho1 u1', the Hugoniot's root
# bisected in the specific volume between the strongest compression and the
# stream's own, which is the other root.
function perfectStandingShock(gas, W1)
  rho1, u1, p1 = W1
  m, v1 = rho1 * u1, 1 / rho1
  h1 = gas.h(p1 * v1 / gas.R)
  hugoniot(v) = (p = p1 + m^2 * (v1 - v); gas.h(p * v / gas.R) - h1 - (p - p1) * (v1 + v) / 2)
  lo, hi = v1 / 40, v1 * (1 - 1.0e-6)
  hugoniot(lo) * hugoniot(hi) < 0 || error("perfectStandingShock: the stream is not supersonic")
  for _ = 1:200
    mid = (lo + hi) / 2
    (hugoniot(mid) > 0) == (hugoniot(lo) > 0) ? (lo = mid) : (hi = mid)
  end
  v2 = (lo + hi) / 2
  return (1 / v2, m * v2, p1 + m^2 * (v1 - v2))
end
