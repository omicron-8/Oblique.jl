# The exact steady flow of a perfect gas through a nozzle, quasi-one-
# dimensional: isentropic from a reservoir at (p0, T0) through the throat, and,
# where the back pressure asks for it, a normal shock standing in the diverging
# part. A state is (rho, u, p). The area-Mach relation is solved on its branch
# by bisection, as is the shock's position. It needs nothing but Base, so a
# driver's plotting cell can include it too; its thermally perfect part, at the
# end, reads the integrals of 'exactRiemann.jl'.

# A/A* at Mach number M, and its inverse on the subsonic or the supersonic branch.
nozzleAreaRatio(M, gamma) =
  (1 / M) * ((2 / (gamma + 1)) * (1 + (gamma - 1) / 2 * M^2))^((gamma + 1) / (2 * (gamma - 1)))

function nozzleMach(ratio, gamma; supersonic::Bool)
  ratio >= 1 || error("nozzleMach: A/A* = ", ratio, " is below one; the section is narrower than the sonic one.")
  lo, hi = supersonic ? (1.0, 100.0) : (1.0e-12, 1.0)
  for _ = 1:200
    m = (lo + hi) / 2
    if (nozzleAreaRatio(m, gamma) > ratio) == supersonic
      hi = m
    else
      lo = m
    end
  end
  return (lo + hi) / 2
end

# p/p0 at Mach number M, isentropically.
nozzlePressureRatio(M, gamma) = (1 + (gamma - 1) / 2 * M^2)^(-gamma / (gamma - 1))

# The total pressure's ratio across a normal shock met at Mach number M1.
function shockTotalPressureRatio(M1, gamma)
  a = ((gamma + 1) / 2 * M1^2) / (1 + (gamma - 1) / 2 * M1^2)
  b = 2 * gamma / (gamma + 1) * M1^2 - (gamma - 1) / (gamma + 1)
  return a^(gamma / (gamma - 1)) * b^(-1 / (gamma - 1))
end

# The flow through the nozzle 'area(x)', narrowest at 'xThroat' and ending at
# 'xExit', from a reservoir at (p0, T0) to the back pressure 'pBack': subsonic
# throughout, choked and isentropic, or choked with a shock at 'xShock', the
# sonic section behind it 'AstarAfter' and the total pressure there 'p0After'.
function nozzleFlow(area, xThroat, xExit, p0, T0, pBack; gamma, R)
  At, Ae = area(xThroat), area(xExit)
  Msub, Msup = nozzleMach(Ae / At, gamma; supersonic = false), nozzleMach(Ae / At, gamma; supersonic = true)
  pSubsonic  = p0 * nozzlePressureRatio(Msub, gamma)
  pShockExit = p0 * nozzlePressureRatio(Msup, gamma) * (1 + 2 * gamma / (gamma + 1) * (Msup^2 - 1))
  flow(kind, Astar, xShock, AstarAfter, p0After) =
    (kind = kind, area = area, xThroat = xThroat, p0 = p0, T0 = T0, gamma = gamma, R = R,
     Astar = Astar, xShock = xShock, AstarAfter = AstarAfter, p0After = p0After)
  if pBack >= pSubsonic
    Me = sqrt(2 / (gamma - 1) * ((p0 / pBack)^((gamma - 1) / gamma) - 1))
    return flow(:subsonic, Ae / nozzleAreaRatio(Me, gamma), Inf, NaN, NaN)
  end
  pBack <= pShockExit && return flow(:supersonic, At, Inf, NaN, NaN)

  # The exit pressure behind a shock at x falls as the shock moves downstream.
  function exitPressure(x)
    ratio = shockTotalPressureRatio(nozzleMach(area(x) / At, gamma; supersonic = true), gamma)
    Me    = nozzleMach(Ae / (At / ratio), gamma; supersonic = false)
    return p0 * ratio * nozzlePressureRatio(Me, gamma)
  end
  lo, hi = xThroat, xExit
  for _ = 1:200
    m = (lo + hi) / 2
    exitPressure(m) > pBack ? (lo = m) : (hi = m)
  end
  xs    = (lo + hi) / 2
  ratio = shockTotalPressureRatio(nozzleMach(area(xs) / At, gamma; supersonic = true), gamma)
  return flow(:shock, At, xs, At / ratio, p0 * ratio)
end

# The state at x: (rho, u, p).
function nozzleState(flow, x)
  gamma, R = flow.gamma, flow.R
  behind = x > flow.xShock
  Astar  = behind ? flow.AstarAfter : flow.Astar
  p0     = behind ? flow.p0After : flow.p0
  supersonic = flow.kind !== :subsonic && !behind && x > flow.xThroat
  M = nozzleMach(flow.area(x) / Astar, gamma; supersonic = supersonic)
  T = flow.T0 / (1 + (gamma - 1) / 2 * M^2)
  p = p0 * nozzlePressureRatio(M, gamma)
  return (p / (R * T), M * sqrt(gamma * R * T), p)
end

# ---------------------------------------------------------------------------
# The same for a thermally perfect gas '(R, cp, h, kinks)', on the integrals of
# 'exactRiemann.jl': along the reservoir's isentrope a temperature T has the
# speed 'sqrt(2 (h(T0) - h(T)))' and the pressure 'p0 exp((phi(T) - phi(T0))/R)',
# and the mass flux 'rho u' is largest where the speed is the sound speed. Each
# section takes the temperature whose mass flux is the nozzle's over its area,
# by bisection on its branch. Subsonic throughout or choked and supersonic to
# the exit; a shock in the nozzle is not built.
function perfectNozzleFlow(area, xThroat, xExit, p0, T0, pBack, gas)
  h0 = gas.h(T0)
  speed(T)    = sqrt(2 * max(h0 - gas.h(T), 0.0))
  pressure(T) = p0 * exp(perfectPhi(gas, T0, T) / gas.R)
  flux(T)     = pressure(T) / (gas.R * T) * speed(T)
  lo, hi = 1.0e-3 * T0, T0
  for _ = 1:100
    m = (lo + hi) / 2
    speed(m) > perfectSound(gas, m) ? (lo = m) : (hi = m)
  end
  Tstar = (lo + hi) / 2
  function onBranch(target, supersonic)
    a, b = supersonic ? (1.0e-3 * T0, Tstar) : (Tstar, T0)
    for _ = 1:100
      m = (a + b) / 2
      (flux(m) > target) != supersonic ? (a = m) : (b = m)
    end
    return (a + b) / 2
  end
  At, Ae = area(xThroat), area(xExit)
  mChoked = flux(Tstar) * At
  pSub, pSup = pressure(onBranch(mChoked / Ae, false)), pressure(onBranch(mChoked / Ae, true))
  if pBack >= pSub
    Te = isentropeTemperature(gas, p0, T0, pBack)
    kind, mdot = :subsonic, flux(Te) * Ae
  elseif pBack <= pSup
    kind, mdot = :supersonic, mChoked
  else
    error("perfectNozzleFlow: the back pressure ", pBack, " stands a shock in the nozzle, which is not built")
  end
  return (kind = kind, mdot = mdot, area = area, xThroat = xThroat, gas = gas, T0 = T0,
          onBranch = onBranch, pressure = pressure, speed = speed)
end

# The state at x: (rho, u, p).
function perfectNozzleState(flow, x)
  T = flow.onBranch(flow.mdot / flow.area(x), flow.kind === :supersonic && x > flow.xThroat)
  p = flow.pressure(T)
  return (p / (flow.gas.R * T), flow.speed(T), p)
end
