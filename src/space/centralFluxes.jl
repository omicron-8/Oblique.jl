# Two face fluxes written once for every physics, from what it states of one
# state alone: its flux, 'physicalFlux', and the smallest and largest speed of
# its waves, 'waveSpeeds', along the face frame's first axis, or along the face
# normal for a flux with a fixed direction. Neither solves a Riemann problem, and
# each takes each state's own speeds, since not every physics has an average.

"""
    RusanovFlux()

Rusanov's local Lax-Friedrichs flux, `(F_L + F_R - a (U_R - U_L))/2`, `a` the
largest wave speed of the two states [Rusanov1961](@cite); on reconstructed
states, Kurganov and Tadmor's semi-discrete central scheme. It damps every
component at that speed, the contact and shear waves included, so it spreads
them most. Written once from a physics's flux and wave speeds, it runs on every
physics that states them.
"""
struct RusanovFlux <: FluxScheme end

@inline numericalFlux(::RusanovFlux, physics, uL, vL, uR, vR, aux) =
  rusanovFlux(physicalFlux(physics, uL, vL), physicalFlux(physics, uR, vR), uL, uR,
              waveSpeeds(physics, uL, vL), waveSpeeds(physics, uR, vR))

@inline numericalFlux(::RusanovFlux, physics, uL, vL, uR, vR, aux, n) =
  rusanovFlux(physicalFlux(physics, uL, vL, n), physicalFlux(physics, uR, vR, n), uL, uR,
              waveSpeeds(physics, uL, vL, n), waveSpeeds(physics, uR, vR, n))

@inline function rusanovFlux(F_L, F_R, uL, uR, speedsL, speedsR)
  a = max(abs(speedsL[1]), abs(speedsL[2]), abs(speedsR[1]), abs(speedsR[2]))
  return (F_L + F_R - a * (uR - uL)) / 2
end

"""
    CentralUpwindFlux()

Kurganov, Noelle and Petrova's central-upwind flux [KurganovNoellePetrova2001](@cite):
the HLL flux with one-sided speeds `a+ = max(largest, 0)` and
`a- = min(smallest, 0)` over both states, the upwind side's flux exactly where
every speed has one sign. It holds a strong bow shock steady and symmetric, and
is the flux of OpenFOAM's `rhoCentralFoam`, but spreads a contact and a
boundary layer. It runs on every physics that states its flux and wave speeds.
"""
struct CentralUpwindFlux <: FluxScheme end

@inline numericalFlux(::CentralUpwindFlux, physics, uL, vL, uR, vR, aux) =
  centralUpwindFlux(physicalFlux(physics, uL, vL), physicalFlux(physics, uR, vR), uL, uR,
                    waveSpeeds(physics, uL, vL), waveSpeeds(physics, uR, vR))

@inline numericalFlux(::CentralUpwindFlux, physics, uL, vL, uR, vR, aux, n) =
  centralUpwindFlux(physicalFlux(physics, uL, vL, n), physicalFlux(physics, uR, vR, n), uL, uR,
                    waveSpeeds(physics, uL, vL, n), waveSpeeds(physics, uR, vR, n))

@inline function centralUpwindFlux(F_L, F_R, uL, uR, speedsL, speedsR)
  z  = zero(speedsL[1])
  ap = max(speedsL[2], speedsR[2], z)
  am = min(speedsL[1], speedsR[1], z)
  am == 0 && ap == 0 && return (F_L + F_R) / 2
  am == 0 && return F_L
  ap == 0 && return F_R
  return (ap * F_L - am * F_R + ap * am * (uR - uL)) / (ap - am)
end
