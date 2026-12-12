# Burgers turbulence, "burgulence", in two dimensions.
#
# The vector Burgers equation, u_t + (u.grad)u = 0, started from a random
# velocity that is the gradient of a potential, in a doubly periodic 2 x 1
# rectangle. Where the flow converges the characteristics cross and the
# velocity jumps across a shock. The shocks join into a network of cells; in
# each, the fluid streams away from a low point of the potential at nearly
# u = (x - y)/t, and the cells merge as the larger swallow the smaller. Frisch
# and Bec called it burgulence (Les Houches, 2000), and Bec and Khanin review it
# ("Burgers turbulence", Phys. Rep. 447, 2007); in cosmology it is the adhesion
# model of the large-scale structure. It is turbulence without vortices, and its
# energy is dissipated in the shocks alone.
#
# THE EQUATION. For a velocity that is a gradient, (u.grad)u = grad(|u|^2/2),
# so each component obeys a conservation law whose flux is |u|^2/2 along its
# own axis. 'VectorBurgers' (src/physics/vectorBurgersEq.jl) states it. The
# curl is then constant in time, so the velocity stays a gradient. The flux is
# Rusanov's, which damps a tangential jump wherever the flow crosses it: an
# upwind flux (HLL) left the curl that shocks deposit where it was, and its
# error at t = 0.25 stopped converging (order 0.52, then 0.15).
#
# THE START. phi0 = sum_k a_k cos(k.x + theta_k) over the 47 periodic
# wavevectors with 1 to 4 waves per unit length, each mode's velocity amplitude
# Gaussian and its phase uniform, from a fixed generator, scaled to an rms
# speed of 1. The first shock forms at t = 0.0247.
#
# IT HAS AN EXACT SOLUTION, SHOCKS INCLUDED: Hopf and Lax's,
#     phi(x, t) = min_y phi0(y) + |x - y|^2/(2t),     u = (x - y*)/t,
# the two-dimensional form of the Lax-Oleinik formula 'burgers_2D.jl' uses.
# The minimiser y* is the foot of the characteristic that reaches x, and where
# two feet tie, x is on a shock.
#
# WHAT IT MEASURES. The L1 error of the velocity against it:
#
#   box        L1, t = 0.01   order    L1, t = 0.25   order    mean u
#   64x32       1.770e-02              1.136e-01               2e-16
#   128x64      5.161e-03     1.78     6.192e-02     0.87      3e-16
#   256x128     1.355e-03     1.93     3.375e-02     0.88      9e-17
#   512x256     3.502e-04     1.95     1.823e-02     0.89      4e-16
#
# The scheme is second order before the first shock and first order once the
# shocks form a network, the order a captured shock allows. The mean velocity
# stays zero to round-off, since each component is conserved.
#
# WHAT IT SHOWS. The run, 256 x 128 cells to t = 2, takes 586 steps and 11 s on
# one thread. Its mean energy E falls from 0.5 to 0.01768, against the exact
# 0.01770. Once the network has formed, E falls about as 1/t: E*t peaks at 0.046
# at t = 0.35 and is 0.042 at t = 1. That is the coarsening regime, Kida's law
# E ~ 1/t (up to a logarithm) for a Gaussian potential of short correlation.
# The decay then steepens (local exponents 0.90, 1.10 and 1.24 over [0.2, 0.4],
# [0.4, 1] and [1, 2]) as the cells approach the size of the box. Once a single
# cell is left, u = (x - y)/t about the potential's lowest point, and E falls as
# 1/t^2.
#
# THE LIMITER is van Leer's, along each axis of the box. A multidimensional
# limiter would read the box's diagonal corner ghosts, which a doubly periodic
# box leaves unfilled. Barth and Jespersen's limiter came within 6% of this
# error at t = 0.25 anyway.
#
# OUTPUT. Every T_END/40, outBurgulence2D/ receives a .vtr holding the
# velocity, the speed and the divergence, and burgulence.pvd names each file
# with its time for ParaView. The divergence draws the network: 2/t inside a
# cell, and large and negative on a shock. outputVTK writes relative to the
# working directory, so run from examples/ to collect the output there.
# N_RUN, K_MIN, K_MAX and T_END are the knobs.
#
# The whole file takes about 50 s on one thread, a quarter of it the 512 x 256 row.

using Oblique
using LinearAlgebra, Printf

# --- The box and the random potential. --------------------------------------
const LX, LY   = 2.0, 1.0       # a doubly periodic rectangle
const K_MIN    = 1.0            # the band of the potential's wavenumbers, in
const K_MAX    = 4.0            # cycles per unit length
const U_RMS    = 1.0            # the initial rms speed
const SEED     = 0x9e3779b97f4a7c15

# Julia's random stream may change between versions, so the modes come from a
# fixed linear congruential generator and every number below reproduces.
lcgNext(s::UInt64) = 0x5851f42d4c957f2d * s + 0x14057b7ef767814f
lcgUnit(s::UInt64) = Float64(s >> 11) * (1.0 / 9007199254740992.0)

# The potential is a sum of cosines, phi0 = sum_k a_k cos(k.x + theta_k), over
# every periodic wavevector k = 2 pi (m/LX, n/LY) in the band, one of each pair
# +-k. Each mode's velocity amplitude a_k |k| is Gaussian and its phase uniform,
# and the amplitudes are scaled to the rms speed.
function potentialModes()
  s = SEED
  draw() = (s = lcgNext(s); lcgUnit(s))
  k, a, theta = NTuple{2,Float64}[], Float64[], Float64[]
  mMax, nMax = ceil(Int, K_MAX * LX), ceil(Int, K_MAX * LY)
  for n = 0:nMax, m = -mMax:mMax
    (n > 0 || m > 0) || continue
    K_MIN <= hypot(m / LX, n / LY) <= K_MAX || continue
    gauss = sqrt(-2 * log(1 - draw())) * cos(2pi * draw())
    kv    = (2pi * m / LX, 2pi * n / LY)
    push!(k, kv)
    push!(a, gauss / hypot(kv...))
    push!(theta, 2pi * draw())
  end
  meanSquare = sum(a[i]^2 * (k[i][1]^2 + k[i][2]^2) / 2 for i in eachindex(a))
  return (k = k, a = a .* (U_RMS / sqrt(meanSquare)), theta = theta)
end

const MODES = potentialModes()

phi0(x) = sum(MODES.a[i] * cos(MODES.k[i][1] * x[1] + MODES.k[i][2] * x[2] + MODES.theta[i])
              for i in eachindex(MODES.a))

# Its gradient, the initial velocity, and its Hessian, the initial velocity
# gradient, which is symmetric because the velocity has no curl.
function velocity0(x)
  u, v = 0.0, 0.0
  for i in eachindex(MODES.a)
    k = MODES.k[i]
    s = -MODES.a[i] * sin(k[1] * x[1] + k[2] * x[2] + MODES.theta[i])
    u += s * k[1]
    v += s * k[2]
  end
  return (u, v)
end

function hessian0(x)
  hxx, hxy, hyy = 0.0, 0.0, 0.0
  for i in eachindex(MODES.a)
    k = MODES.k[i]
    c = -MODES.a[i] * cos(k[1] * x[1] + k[2] * x[2] + MODES.theta[i])
    hxx += c * k[1]^2
    hxy += c * k[1] * k[2]
    hyy += c * k[2]^2
  end
  return (hxx, hxy, hyy)
end

# The first shock forms where the flow converges fastest: at 1/max(-lambda),
# lambda the smaller eigenvalue of the velocity gradient, sampled on a lattice.
function breakingTime(; h = 1 / 512)
  rate = 0.0
  for j = 0:round(Int, LY / h) - 1, i = 0:round(Int, LX / h) - 1
    hxx, hxy, hyy = hessian0((i * h, j * h))
    rate = max(rate, -((hxx + hyy) / 2 - hypot((hxx - hyy) / 2, hxy)))
  end
  return 1 / rate
end

# --- The exact solution. ----------------------------------------------------
# Hopf and Lax: phi(x, t) = min_y phi0(y) + |x - y|^2/(2t), and u = (x - y*)/t
# with y* the minimiser, the foot of the characteristic that reaches x. Where
# two feet tie, x is on a shock. A characteristic carries its initial velocity,
# so y* lies within t*max|u0| of x.
#
# The minimum over a lattice of spacing H separates into two one-dimensional
# minima, one along x for every row of the lattice and then one along y, and
# Newton's method on grad(G) = 0 refines the minimiser from there.
# The lattice decides which basin holds the minimum, so a shock is placed to
# within a lattice spacing.
const H = 1 / 256

function exactSolution(xs, ys, t)
  t == 0 && return [velocity0((x, y)) for x in xs, y in ys]
  nx, ny = round(Int, LX / H), round(Int, LY / H)
  P      = [phi0(((i - 1) * H, (j - 1) * H)) for i = 1:nx, j = 1:ny]
  uMax   = maximum(hypot(velocity0(((i - 1) * H, (j - 1) * H))...) for i = 1:nx, j = 1:ny)
  reach  = 1.05 * t * uMax + 2H

  # Along x, for every row of the lattice: the lowest value and where.
  rowMin = zeros(length(xs), ny)
  rowArg = zeros(Int, length(xs), ny)
  for j = 1:ny, (a, x) in enumerate(xs)
    best, arg = Inf, 0
    for i = floor(Int, (x - reach) / H):ceil(Int, (x + reach) / H)
      g = P[mod(i, nx) + 1, j] + (x - i * H)^2 / (2t)
      g < best && ((best, arg) = (g, i))
    end
    rowMin[a, j], rowArg[a, j] = best, arg
  end

  u = Array{NTuple{2,Float64}}(undef, length(xs), length(ys))
  for (b, y) in enumerate(ys), (a, x) in enumerate(xs)
    # Along y, over the rows' minima.
    best, arg = Inf, 0
    for j = floor(Int, (y - reach) / H):ceil(Int, (y + reach) / H)
      g = rowMin[a, mod(j, ny) + 1] + (y - j * H)^2 / (2t)
      g < best && ((best, arg) = (g, j))
    end
    foot = (rowArg[a, mod(arg, ny) + 1] * H, arg * H)

    # Newton's method, each step kept only if it lowers G.
    G(z) = phi0(z) + ((x - z[1])^2 + (y - z[2])^2) / (2t)
    g = G(foot)
    for _ = 1:30
      ux, uy = velocity0(foot)
      hxx, hxy, hyy = hessian0(foot)
      rx, ry = ux + (foot[1] - x) / t, uy + (foot[2] - y) / t
      axx, ayy = hxx + 1 / t, hyy + 1 / t
      det = axx * ayy - hxy^2
      det > 0 || break
      step = ((ayy * rx - hxy * ry) / det, (axx * ry - hxy * rx) / det)
      next = (foot[1] - step[1], foot[2] - step[2])
      gNext = G(next)
      gNext <= g || break
      foot, g = next, gNext
      hypot(step...) < 1e-14 && break
    end
    u[a, b] = ((x - foot[1]) / t, (y - foot[2]) / t)
  end
  return u
end

# --- The run. ---------------------------------------------------------------
const PROBLEM = Oblique.Problem(
    Oblique.VectorBurgers(dim = 2),
    Oblique.FiniteVolume(flux           = Oblique.RusanovFlux(),
                     reconstruction = Oblique.VanLeer(),                  # along each axis of the box
                     gradient       = Oblique.LeastSquares(Oblique.FaceNeighbours())))

const EXEC = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

# Square cells: nx across and as many up as the height holds.
cellCounts(nx) = [nx, round(Int, nx * LY / LX)]

box(nx) = Oblique.CartesianGrid(cellCounts(nx), [0.0, 0.0], [LX, LY]; periodic = (true, true))

ownedCells(grid) = [c for c = 1:grid.nCells if Oblique.isOwned(grid, c)]

# The mean kinetic energy and the mean velocity, which stays zero: the
# potential is periodic, and each component is conserved.
function means(integ)
  g, U = integ.grid, integ.U
  area = LX * LY
  E, u, v = 0.0, 0.0, 0.0
  for c in ownedCells(g)
    vol = Oblique.cellVolume(g, c)
    E  += (U[c, 1]^2 + U[c, 2]^2) / 2 * vol
    u  += U[c, 1] * vol
    v  += U[c, 2] * vol
  end
  return (energy = E / area, velocity = (u / area, v / area))
end

# The L1 error against the exact solution, and the exact mean energy, at the
# cell centres.
function againstExact(integ)
  g   = integ.grid
  own = ownedCells(g)
  x   = [Oblique.cellCentroid(g, c) for c in own]
  xs, ys = sort(unique(p[1] for p in x)), sort(unique(p[2] for p in x))
  ix, iy = Dict(v => i for (i, v) in enumerate(xs)), Dict(v => j for (j, v) in enumerate(ys))
  ue  = exactSolution(xs, ys, integ.t)
  err, E = 0.0, 0.0
  for (c, p) in zip(own, x)
    e    = ue[ix[p[1]], iy[p[2]]]
    vol  = Oblique.cellVolume(g, c)
    err += (abs(integ.U[c, 1] - e[1]) + abs(integ.U[c, 2] - e[2])) * vol
    E   += (e[1]^2 + e[2]^2) / 2 * vol
  end
  return (error = err / (LX * LY), energy = E / (LX * LY))
end

# The divergence shows the shocks, lines along which it is large and negative.
# A face-neighbour gradient, because the box's corner ghosts hold no state.
divergence(integ) = (G = Oblique.grad(Oblique.LeastSquares(Oblique.FaceNeighbours()), integ.grid,
                                  integ.U, EXEC)[1];
                     G[:, 1, 1] .+ G[:, 2, 2])

function simulate(nx; tEnd, callbacks = ())
  grid  = box(nx)
  integ = Oblique.init(PROBLEM, Oblique.MUSCLHancock(), grid;
                   ws = Oblique.Workspace(20 * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.46, endPolicy = Oblique.LandOnEnd()),
                   exec = EXEC, callbacks = callbacks)
  for c = 1:grid.nCells
    integ.U[c, 1], integ.U[c, 2] = velocity0(Oblique.cellCentroid(grid, c))
  end
  Oblique.sync!(integ)
  t0 = time_ns()
  Oblique.solve!(integ, tEnd)
  return integ, (time_ns() - t0) / 1e9
end

const T_BREAK = breakingTime()
@printf("%d modes, rms speed %.2f, first shock at t = %.4f\n", length(MODES.a), U_RMS, T_BREAK)

##
# THE RUN: N_RUN cells across to T_END, writing the velocity, the speed and the
# divergence N_OUT times to outBurgulence2D, with a ParaView series, and
# keeping the mean energy for the plot below.
const N_RUN   = 256
const T_END   = 2.0
const N_OUT   = 40
const SERIES  = Oblique.PVDCollection("outBurgulence2D", "burgulence")
const HISTORY = Tuple{Float64,Float64}[]

function output(integ, n)
  nc    = integ.grid.nCells
  speed = [hypot(integ.U[c, 1], integ.U[c, 2]) for c = 1:nc]
  Oblique.outputVTK(integ.grid, n, "outBurgulence2D",
                [(var = speed, name = "Speed"), (var = divergence(integ), name = "Divergence")],
                [(var = view(integ.U, 1:nc, 1:2), name = "Velocity")];
                collection = SERIES, timestep = integ.t)
  m = means(integ)
  push!(HISTORY, (integ.t, m.energy))
  @printf("t = %6.3f  step %5d   E = %.5f   E*t = %.5f   mean u = (%.1e, %.1e)\n",
          integ.t, integ.step, m.energy, m.energy * integ.t, m.velocity...)
end

integ, wall = simulate(N_RUN; tEnd = T_END,
                       callbacks = (Oblique.Callback(Oblique.EveryTime(T_END / N_OUT), output),))
final = againstExact(integ)
@printf("%d steps in %.1f s; at t = %.1f, E = %.5f against the exact %.5f, L1 error %.3e\n",
        integ.step, wall, integ.t, means(integ).energy, final.energy, final.error)

##
# THE STUDY: the L1 error against the exact solution before the first shock
# and once the shocks have formed a network.
@printf("\n%-10s %12s %6s   %12s %6s %10s %8s\n", "box", "L1, t = 0.01", "order",
        "L1, t = 0.25", "order", "mean u", "time")
let previous = nothing
  for nx in (64, 128, 256, 512)
    smooth, _    = simulate(nx; tEnd = 0.01)
    shocked, sec = simulate(nx; tEnd = 0.25)
    e = (againstExact(smooth).error, againstExact(shocked).error)
    order(k) = previous === nothing ? "" : @sprintf("%.2f", log2(previous[k] / e[k]))
    drift = maximum(abs, (means(smooth).velocity..., means(shocked).velocity...))
    @printf("%4dx%-5d %12.3e %6s   %12.3e %6s %10.1e %7.1fs\n", nx, cellCounts(nx)[2], e[1],
            order(1), e[2], order(2), drift, sec)
    previous = e
  end
end

##
using Plots

# The run's last state: the speed, which is zero at each cell's low point and
# jumps across the shocks, and the divergence, which draws the shocks; and the
# mean energy against 1/t.
function cellImage(integ, f)
  g = integ.grid
  n = cellCounts(N_RUN)
  h = LX / n[1]
  img = fill(NaN, n...)
  for c in ownedCells(g)
    p = Oblique.cellCentroid(g, c)
    img[round(Int, p[1] / h + 0.5), round(Int, p[2] / h + 0.5)] = f[c]
  end
  return range(h / 2, LX - h / 2, length = n[1]), range(h / 2, LY - h / 2, length = n[2]), img'
end

speed = [hypot(integ.U[c, 1], integ.U[c, 2]) for c = 1:integ.grid.nCells]
p1 = heatmap(cellImage(integ, speed)...; aspect_ratio = :equal, color = :viridis,
             title = @sprintf("speed at t = %.1f", integ.t))
p2 = heatmap(cellImage(integ, divergence(integ))...; aspect_ratio = :equal, color = :grays,
             clims = (-20, 5), title = "divergence")
ts = [t for (t, _) in HISTORY if t > 0]
p3 = plot(ts, [E for (t, E) in HISTORY if t > 0]; xscale = :log10, yscale = :log10,
          label = "E", xlabel = "t", ylabel = "mean energy", marker = :circle, ms = 2)
plot!(p3, ts, 0.044 ./ ts; label = "0.044/t", ls = :dash, color = :gray)
plot(p1, p2, p3; layout = @layout([a; b; c]), size = (700, 1000))
