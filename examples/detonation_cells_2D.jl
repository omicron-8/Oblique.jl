# The cells of a detonation in hydrogen, oxygen and argon, 2:1:7 by mole at
# 298 K and 6.67 kPa, on Li et al.'s mechanism, in the configuration of Oran,
# Weber, Stefaniw, Lefebvre & Anderson (1998): a channel 6 cm wide between
# slip walls, no losses to them, the ZND structure broken by a pocket of
# unreacted gas on the centreline behind the shock. Their cells, at a spacing
# of 0.15 by 0.235 mm and on finer grids, are 3.1 cm wide and 5.4 cm long, four
# triple points across the channel, the mode the same on every grid but the
# coarsest; in open space about 3 by 5.5 cm.
#
# The run is in the shock's frame: the fresh gas enters at the right at
# Chapman and Jouguet's speed, 1616.65 m/s, the ZND structure of
# 'test/data/cantera/detonations' stands behind a shock 1 cm from the inlet,
# and the burnt gas leaves at the left, 19 cm behind it, through a
# 'NonReflectingOutlet' holding the structure's pressure there. The pocket, at
# the von Neumann state, lies two to four induction lengths behind the shock
# over the middle fifth of the channel. The soot foil is the largest pressure
# each point of the laboratory's frame has seen, a cell at x seen at x + D t;
# the cell width is the dominant wavelength across the channel of the foil the
# settled front leaves, from its cosine transform, the walls being planes of
# symmetry, and the cell length its dominant wavelength along the channel.
#
# MEASURED, the first runs, in a channel 3 cm wide with the pocket over the
# lowest fifth, over 300 us, the foil read over the front's path from 180 us
# on, the shock's speed fitted over the second half:
#
#   cells an induction length   cells        steps   cell width       cell length   the shock's speed
#        5                      202 x 87      4784   6.0 cm, a mode        -         +0.30% of D_CJ
#       10                      405 x 174     9730   1.5 cm             3.3 cm       +0.46% of D_CJ
#
# On 10 cells, a spacing like Oran et al.'s benchmark, the cells are regular,
# two across the channel, the transform's mode the same over the front's path
# from 100 to 180 us and from 180 to 300 us: half Oran et al.'s width and 60%
# of their length, in a channel half theirs. On 5 cells one transverse wave
# crosses the channel and no regular cell forms. The study's configuration,
# Oran et al.'s, is 401 000 cells on 10 cells an induction length: on 64 ranks
# of a cluster's node 400 us take 51 minutes, the shock's speed +0.14% of
# D_CJ. Its cells are 1.5 cm wide too, eight half-waves across the channel
# from 100 us to about 365 us of the front's path, but still growing: a mode
# of 2 cm gains on them throughout and takes over in the last 6 cm, the cells
# there about 3.0 cm long. On 20 cells an induction length, 1.6 million cells,
# 400 us take 3.6 hours on the node's 64 ranks, the shock's speed +0.12%: the
# cells are 1.5 cm wide again from about 0.3 m of the front's path to its end,
# so that width is the mesh's converged one at 400 us, but the 2 cm mode grows
# more slowly, its share of the power across 17% in the last 4 cm against 28%
# on 10 cells, where it takes over. Run to 1 ms on 10 cells an induction length
# (OBLIQUE_TEND=1e-3, 2.4 hours on 64 ranks, the shock's speed +0.09% of D_CJ), the
# 2 cm mode takes over at about 0.8 m of the front's path, some 380 us, and
# holds from 1.1 m to the end at 1.81 m, 41% to 53% of the power across, its
# harmonic 9% to 21%: the cells settle 2.0 cm wide and 3.9 cm long, three
# across the channel, two thirds of Oran et al.'s width and 72% of their
# length, the ratio 1.95 against their 1.74. In the last 20 cm the modes of 3
# and 1.5 cm come back to 7% to 10% and the wavelengths along spread.
# On Oran et al.'s own mechanism (OBLIQUE_MECH=burksoran1981, 10 of its induction
# lengths, 0.146 mm, to 1 ms in 2.2 hours on 64 ranks, the shock's speed
# 1624.5 m/s, +0.42% of its D_CJ, where theirs was 1625 m/s), the cells are
# 2.0 cm wide to about 0.69 m of the front's path, some 310 us, and then
# Oran et al.'s to about 1.37 m, 730 us: four triple points across, 30% to 48%
# of the power, 3.0 cm wide and 5.2 cm long against their 3.1 by 5.4 cm, the
# ratio 1.74 as theirs. Past 730 us the 3 cm mode falls to a fifth of the
# power beside those of 2.4 and 2.0 cm and the lengths along spread, so the
# run's own reading of its second half, 3.00 by 5.39 cm, is of cells less
# regular. Run to 2 ms (4.6 hours on 64 ranks) they do not become regular
# again: from about 760 us to the end the front holds five half-waves across,
# cells 2.4 cm wide and 4.0 cm long, the 4 cm mode second at a tenth to a fifth
# of the power; the shock reached the inflow 1 cm ahead of it from about 1.2 ms
# (OBLIQUE_AHEAD), which the cells do not show. On 20 of its induction lengths to
# 1 ms (13.8 hours on 64 ranks) the 3 cm cells come later and weaker, from
# about 510 us, and go at the same place, about 755 us, the front then holding
# six half-waves, 2.0 cm: the change is not the mesh's, the width after it is,
# narrower on the finer mesh and not converged.
# Li et al.'s narrower cells were the mechanism's, 11.6 of its induction
# lengths wide against Burks and Oran's 20.5.
#
# The same file runs serially and on MPI ranks, the grid always a
# decomposition's, and its study is a long run: on a cluster,
#
#     OBLIQUE_MPI=1 OBLIQUE_STUDIES=1 OBLIQUE_CELLS=10 mpiexec -n 16 julia -t 4 detonation_cells_2D.jl
#
# runs 400 us on 10 cells an induction length (OBLIQUE_CELLS), writing a restart
# and the foil's pieces every 2000 steps (OBLIQUE_RESTART_EVERY) to
# 'outDetonationCells2D/cells_10', and with OBLIQUE_HOURS=h writes them and stops
# after h hours; OBLIQUE_CONTINUE=1 continues from the last on the same number of
# ranks. OBLIQUE_WIDTH, OBLIQUE_LENGTH and OBLIQUE_TEND change the channel and the run,
# OBLIQUE_AHEAD the fresh gas ahead of the shock at its start, 0.01 m: the front
# runs 0.3% to 0.4% faster than the inflow at D_CJ and reaches it after about
# 1.2 ms, so a longer run takes more,
# OBLIQUE_EVERY how often the shock's place is reported, and OBLIQUE_MECH=burksoran1981
# the mechanism, Oran et al.'s, Burks and Oran's (1981) without ozone, whose
# induction length is 1.46 mm against Li et al.'s 1.73, its cells an induction
# length its own and its output in 'cells_10_burksoran1981'. Every 1000 steps
# (OBLIQUE_PLOT_EVERY) and at the start and end it writes to 'plots' beside them
# the flow, its pressure, temperature, density, velocity, OH and the cells'
# heat release, as a series 'flow.pvd', and the foil so far as 'foil/foil.pvd',
# for ParaView; a continued run's series names its own files. The default run, 5 us
# on 5 cells an induction length in a domain 5 cm long, the front still
# leaving its start, takes 3 minutes on two threads.

using Oblique
using Printf, DelimitedFiles

# Load MPI when requested, which triggers the ObliqueMPIExt extension.
const USE_MPI = get(ENV, "OBLIQUE_MPI", "0") == "1"
if USE_MPI
  using MPI
end
const COMM = USE_MPI ? Oblique.MPIComm() : Oblique.SerialComm()
const ROOT = Oblique.myRank(COMM) == 0

STUDIES = get(ENV, "OBLIQUE_STUDIES", "0") in ("1", "all")

const DATA = joinpath(@__DIR__, "..", "test", "data")

# A detonation of 'test/data/cantera/detonations': its species, the fresh
# state, the Chapman-Jouguet and von Neumann states, the induction lengths and
# the ZND structure, a point each t, x, T, p, rho, w, the thermicity and the
# mass fractions.
function readDetonation(name)
  d = Dict{String,Any}("points" => Vector{Vector{Float64}}())
  for line in eachline(joinpath(DATA, "cantera", "detonations", name * ".txt"))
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

# Linear interpolation of a profile at x, held beyond its ends.
function interpolate(xs, vs, x)
  x <= xs[1] && return vs[1]
  x >= xs[end] && return vs[end]
  i = searchsortedlast(xs, x)
  s = (x - xs[i]) / (xs[i + 1] - xs[i])
  return vs[i] + s * (vs[i + 1] - vs[i])
end

# The mechanism, 'OBLIQUE_MECH': Li et al.'s ('li2003', the default) or Burks and
# Oran's without ozone, Oran et al.'s own ('burksoran1981'), each with Cantera's
# detonation of it.
const MECHANISM = get(ENV, "OBLIQUE_MECH", "li2003")
MECHANISM in ("li2003", "burksoran1981") || error("OBLIQUE_MECH is li2003 or burksoran1981, not ", MECHANISM)
const MECH = Oblique.readCantera(joinpath(DATA, "mechanisms", MECHANISM, MECHANISM * ".yaml"))
const ZND  = readDetonation(MECHANISM * "_H2-O2-7Ar_6670Pa")

execution() = Threads.nthreads() > 1 ? Oblique.ThreadedExec() : Oblique.SerialExec()

# A rank's piece of the foil, every lab-frame column and its owned rows from
# j0, in binary: the rank count, the step, j0 and the piece's size, then the
# values. The restart's pieces are 'foil', the plots' 'foilplot'.
foilPiece(out, rank; prefix = "foil") = joinpath(out, @sprintf("%s_%d.bin", prefix, rank))

function writeFoilPiece(path, nRanks, step, j0, foil)
  open(path, "w") do io
    write(io, Int64[nRanks, step, j0, size(foil, 1), size(foil, 2)])
    write(io, foil)
  end
end

function readFoilPiece(path)
  open(path) do io
    nRanks, step, j0, n1, n2 = read!(io, zeros(Int64, 5))
    return nRanks, step, j0, read!(io, zeros(n1, n2))
  end
end

# The whole foil from the pieces in 'out', each point the largest any rank saw.
function gatherFoil(out, nRanks, nLab, ny; prefix = "foil")
  foil = zeros(nLab, ny)
  for r = 0 : nRanks - 1
    _, _, j0, piece = readFoilPiece(foilPiece(out, r; prefix = prefix))
    rows = j0 : j0 + size(piece, 2) - 1
    foil[:, rows] .= max.(foil[:, rows], piece)
  end
  return foil
end

# The channel of width W and length Lx on 'perInduction' cells an induction
# length, run to tEnd on the ranks of 'comm': the shock's place along the
# channel's middle at each report, the steps and seconds, and, with 'out',
# the foil's pieces and a restart every 'restartEvery' steps; 'continueFrom'
# starts from the last of them. Past 'maxHours' of wall clock, which the ranks
# agree on at each report, it writes them and stops. With 'plotDir' it writes
# the flow and the foil there every 'plotEvery' steps and at its start and end.
function cellRun(perInduction; tEnd, W = 0.06, Lx = 0.2, ahead = 0.01, every = 20, comm = COMM, out = nothing,
                 restartEvery = 0, continueFrom = false, maxHours = Inf, plotDir = nothing, plotEvery = 0)
  N   = length(MECH.species)
  gas = Oblique.IdealGasMixture(MECH)
  kin = Oblique.Kinetics(MECH)
  physics = Oblique.Euler(dim = 2, thermo = gas, source = kin)
  space = Oblique.FiniteVolume(flux = Oblique.HLLCFlux(), reconstruction = Oblique.VanLeer(),
                           gradient = Oblique.LeastSquares(Oblique.FaceNeighbours()), reconstructVars = Oblique.PrimitiveVars(),
                           positivity = Oblique.PositivityLimiter())
  problem = Oblique.Problem(physics, space)
  scheme  = Oblique.Strang(Oblique.SSPRK3())
  L   = Oblique.layout(physics)
  xi  = ZND["induction"][4]
  h   = xi / perInduction
  nx, ny = round(Int, Lx / h), round(Int, W / h)
  rank, nR = Oblique.myRank(comm), Oblique.nRanks(comm)
  dec  = Oblique.CartesianDecomposition([nx, ny], [0.0, 0.0], [nx * h, ny * h]; nRanks = nR,
                                    haloDepth = Oblique.haloDepth(problem, scheme))
  grid = Oblique.partitionedGrid(dec, rank; comm = comm)
  D   = ZND["cj"][1]
  pts = ZND["points"]
  px  = [p[2] for p in pts]
  fresh = ZND["initial"]
  xs  = nx * h - ahead

  # On a rank whose side is a partition interface the named group is empty,
  # so the same lines serve every rank.
  Oblique.setBC!(grid, :right, Oblique.Inlet(pressure = fresh[2], density = fresh[3], velocity = [-D, 0.0],
                                     Y = fresh[4:end]))
  Oblique.setBC!(grid, :left, Oblique.NonReflectingOutlet(pressure = interpolate(px, [p[4] for p in pts], xs),
                                                  length = Lx))
  Oblique.setBC!(grid, :bottom, Oblique.SlipWall())
  Oblique.setBC!(grid, :top, Oblique.SlipWall())
  integ = Oblique.init(problem, scheme, grid; exec = execution(),
                   ws = Oblique.Workspace((200 + 40 * N) * max(grid.nCells, grid.nFaces)),
                   control = Oblique.StepControl(cfl = 0.5))
  for c = 1:grid.nCells
    x, y = Oblique.cellCentroid(grid, c)
    s = xs - x
    if s < 0
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, fresh[3], [-D, 0.0], fresh[1], fresh[4:end])
    else
      Y   = [interpolate(px, [p[7 + j] for p in pts], s) for j = 1:N]
      T   = interpolate(px, [p[3] for p in pts], s)
      rho = interpolate(px, [p[5] for p in pts], s)
      if 2xi < s < 4xi && abs(y - W / 2) < W / 10
        Y, T, rho = fresh[4:end], ZND["vn"][3], ZND["vn"][1]
      end
      Oblique.setConservedFromPrimitive!(physics, integ.U, c, rho, [-interpolate(px, [p[6] for p in pts], s), 0.0],
                                     T, Y ./ sum(Y))
    end
  end
  Oblique.sync!(integ)

  own   = Oblique.ownedCells(grid)
  ij    = [(floor(Int, Oblique.cellCentroid(grid, c)[1] / h) + 1, floor(Int, Oblique.cellCentroid(grid, c)[2] / h) + 1)
           for c in own]
  j0, j1 = minimum(last, ij), maximum(last, ij)
  nLab  = nx + ceil(Int, D * tEnd / h) + 2
  foil  = zeros(nLab, j1 - j0 + 1)
  previous = nothing                               # the last restart this run wrote or read
  if continueFrom
    step = Oblique.latestRestartStep(out)
    previous = step
    Oblique.readRestart!(integ, out, step)
    nPieces, foilStep, j0f, piece = readFoilPiece(foilPiece(out, rank))
    (nPieces, foilStep, j0f) == (nR, step, j0) && size(piece) == size(foil) ||
      error("the foil's pieces in $out are not this run's at step $step on $nR ranks")
    foil .= piece
  end
  # The channel's middle row on this rank, its halo cells included, along x.
  middle = sort([c for c = 1:grid.nCells if Oblique.isNotGhost(grid, c) &&
                 floor(Int, Oblique.cellCentroid(grid, c)[2] / h) + 1 == ny ÷ 2]; by = c -> Oblique.cellCentroid(grid, c)[1])
  pmid  = (fresh[2] + ZND["vn"][2]) / 2

  # The plots: the flow on the ranks' pieces, and the foil gathered by rank 0
  # onto a box of the lab-frame lattice, numbered by the step.
  plotting = plotDir !== nothing && plotEvery > 0
  if plotting
    flowSeries = Oblique.PVDCollection(plotDir, "flow")
    foilSeries = Oblique.PVDCollection(joinpath(plotDir, "foil"), "foil")
    reactor, rates = Oblique.Reactor(kin.table, gas, zeros(N), zeros(N)), zeros(N + 1)
    kOH = findfirst(==("OH"), MECH.species)
    if ROOT
      foilGrid = Oblique.CartesianGrid([nLab, ny], [0.0, 0.0], [nLab * h, ny * h])
      foilCells = Oblique.ownedCells(foilGrid)
      foilIJ = [(floor(Int, Oblique.cellCentroid(foilGrid, c)[1] / h) + 1, floor(Int, Oblique.cellCentroid(foilGrid, c)[2] / h) + 1)
                for c in foilCells]
    end
  end
  writePlots() = begin
    nc   = grid.nCells
    heat = zeros(nc)
    for c = 1:nc
      Oblique.isNotGhost(grid, c) || continue
      Oblique.stiffRHS!(rates, reactor, [[integ.U[c, L.irhoY[k]] / MECH.molarMass[k] for k = 1:N]; integ.V[c, L.iT]])
      heat[c] = rates[N + 1]
    end
    Oblique.outputVTK(grid, integ.step, plotDir,
                  [(var = view(integ.V, 1:nc, L.iP), name = "Pressure[Pa]"),
                   (var = view(integ.V, 1:nc, L.iT), name = "Temperature[K]"),
                   (var = view(integ.U, 1:nc, L.irho), name = "Density[kg/m3]"),
                   (var = view(integ.V, 1:nc, L.iY[kOH]), name = "Y_OH"),
                   (var = heat, name = "HeatRelease[K/s]")],
                  [(var = view(integ.V, 1:nc, L.iu), name = "Velocity[m/s]")];
                  precision = :single, collection = flowSeries, timestep = integ.t)
    writeFoilPiece(foilPiece(plotDir, rank; prefix = "foilplot"), nR, integ.step, j0, foil)
    Oblique.globalMax(grid, 0.0)                     # every piece written before rank 0 reads them
    if ROOT
      whole = gatherFoil(plotDir, nR, nLab, ny; prefix = "foilplot")
      values = zeros(foilGrid.nCells)
      for (k, c) in enumerate(foilCells)
        values[c] = whole[foilIJ[k]...]
      end
      Oblique.outputVTK(foilGrid, integ.step, joinpath(plotDir, "foil"), [(var = values, name = "PeakPressure[Pa]")];
                    precision = :single, collection = foilSeries, timestep = integ.t)
    end
  end
  plotting && writePlots()

  times, fronts = Float64[], Float64[]
  t0 = time()
  stopping = false
  while integ.t < tEnd && !stopping
    Oblique.step!(integ, tEnd)
    Oblique.sync!(integ)
    shift = round(Int, D * integ.t / h)
    for (k, c) in enumerate(own)
      i, j = ij[k]
      p = integ.V[c, L.iP]
      p > foil[i + shift, j - j0 + 1] && (foil[i + shift, j - j0 + 1] = p)
    end
    if integ.step % every == 0 || integ.t >= tEnd
      # The shock along the middle, where the pressure crosses pmid, from the
      # rank that owns the cell behind it, the cell ahead perhaps its halo's.
      x = -Inf
      i = findlast(c -> integ.V[c, L.iP] > pmid, middle)
      if i !== nothing && i < length(middle) && Oblique.isOwned(grid, middle[i])
        p1, p2 = integ.V[middle[i], L.iP], integ.V[middle[i + 1], L.iP]
        x1, x2 = Oblique.cellCentroid(grid, middle[i])[1], Oblique.cellCentroid(grid, middle[i + 1])[1]
        x = x1 + (pmid - p1) / (p2 - p1) * (x2 - x1)
      end
      push!(times, integ.t)
      push!(fronts, Oblique.globalMax(grid, x))
      # No crossing on the middle row: the shock at the inflow's last cell.
      ROOT && (isfinite(fronts[end]) ?
               @printf("t %6.1f us  step %5d  the shock at %.4f m  %.0f s\n", 1e6 * integ.t, integ.step,
                       fronts[end], time() - t0) :
               @printf("t %6.1f us  step %5d  the shock at the inflow  %.0f s\n", 1e6 * integ.t, integ.step,
                       time() - t0))
      ROOT && flush(stdout)
      stopping = Oblique.globalMax(grid, time() - t0) > 3600 * maxHours
    end
    plotting && (integ.step % plotEvery == 0 || integ.t >= tEnd || stopping) && writePlots()
    if out !== nothing && restartEvery > 0 && (integ.step % restartEvery == 0 || integ.t >= tEnd || stopping)
      Oblique.writeRestart(integ, out)
      writeFoilPiece(foilPiece(out, rank), nR, integ.step, j0, foil)
      if previous !== nothing && previous != integ.step
        old = joinpath(out, nR == 1 ? @sprintf("restart%d.obq", previous) : @sprintf("restart%d_%d.obq", previous, rank))
        isfile(old) && rm(old)
      end
      previous = integ.step
    end
  end
  stopping && ROOT && @printf("stopped at t %.1f us, step %d; OBLIQUE_CONTINUE=1 continues from %s\n",
                               1e6 * integ.t, integ.step, out)
  return (foil = foil, j0 = j0, stopped = stopping, nLab = nLab, ny = ny, h = h, W = ny * h, xs = xs, times = times, fronts = fronts,
          steps = integ.step, seconds = time() - t0, perInduction = perInduction, D = D, grid = grid)
end

# The cell's width and length from the whole foil over the lab-frame stretch
# [x0, x1]: the dominant mode of its cosine transform across the channel, the
# walls planes of symmetry, as a wavelength, and the dominant wavelength of its
# Fourier transform along the channel.
function cellSize(foil, h, x0, x1)
  ny   = size(foil, 2)
  cols = [i for i = 1:size(foil, 1) if x0 <= (i - 0.5) * h <= x1]
  n    = length(cols)
  across = zeros(ny - 1)
  for i in cols, k = 1:ny - 1
    p = foil[i, :] .- sum(foil[i, :]) / ny
    across[k] += sum(p[j] * cos(pi * k * (j - 0.5) / ny) for j = 1:ny)^2
  end
  along = zeros(n ÷ 2)
  for j = 1:ny, k = 1:n ÷ 2 - 1
    p = foil[cols, j] .- sum(foil[cols, j]) / n
    along[k] += sum(p[m] * cos(2pi * k * (m - 1) / n) for m = 1:n)^2 +
                sum(p[m] * sin(2pi * k * (m - 1) / n) for m = 1:n)^2
  end
  k = argmax(across)
  return (width = 2 * ny * h / k, mode = k, length = n * h / argmax(along[1:end - 1]))
end

function report(r)
  n = length(r.times)
  half = filter(k -> isfinite(r.fronts[k]), n ÷ 2 + 1 : n)
  tm, xm = sum(r.times[half]) / length(half), sum(r.fronts[half]) / length(half)
  drift = sum((r.times[half] .- tm) .* (r.fronts[half] .- xm)) / sum((r.times[half] .- tm) .^ 2)
  ROOT && @printf("%g cells an induction length (h %.2e m), %d ranks: %d steps, %.0f s; the shock's mean speed %.1f m/s (%+.2f%% of D_CJ)\n",
                  r.perInduction, r.h, Oblique.nRanks(COMM), r.steps, r.seconds, r.D + drift, 100 * drift / r.D)
end

## The default run: the front breaking up, 5 us on 5 cells an induction length.

ROOT && @printf("the mechanism %s, its induction length %.3f mm, D_CJ %.2f m/s
", MECHANISM,
                1e3 * ZND["induction"][4], ZND["cj"][1])
r = cellRun(5.0; tEnd = 5.0e-6, Lx = 0.05)
report(r)

## The study: the cells, 400 us on OBLIQUE_CELLS cells an induction length, the
## foil read over the front's path from 200 us on.

if !STUDIES
  ROOT && println("\n(the study is skipped; OBLIQUE_STUDIES=1 runs it)")
else
  n     = parse(Float64, get(ENV, "OBLIQUE_CELLS", "10"))
  W     = parse(Float64, get(ENV, "OBLIQUE_WIDTH", "0.06"))
  Lx    = parse(Float64, get(ENV, "OBLIQUE_LENGTH", "0.2"))
  ahead = parse(Float64, get(ENV, "OBLIQUE_AHEAD", "0.01"))
  tEnd  = parse(Float64, get(ENV, "OBLIQUE_TEND", "4.0e-4"))
  out   = joinpath("outDetonationCells2D", @sprintf("cells_%g", n) * (MECHANISM == "li2003" ? "" : "_" * MECHANISM))
  ROOT && mkpath(out)
  Oblique.globalMax(r.grid, 0.0)                     # every rank waits for the directory
  cells = cellRun(n; tEnd = tEnd, W = W, Lx = Lx, ahead = ahead, out = out,
                  every = parse(Int, get(ENV, "OBLIQUE_EVERY", "400")),
                  restartEvery = parse(Int, get(ENV, "OBLIQUE_RESTART_EVERY", "2000")),
                  maxHours = parse(Float64, get(ENV, "OBLIQUE_HOURS", "Inf")),
                  plotDir = joinpath(out, "plots"), plotEvery = parse(Int, get(ENV, "OBLIQUE_PLOT_EVERY", "1000")),
                  continueFrom = get(ENV, "OBLIQUE_CONTINUE", "0") == "1")
  report(cells)
  Oblique.globalMax(cells.grid, 0.0)                 # every piece written before rank 0 reads them
  if ROOT && !cells.stopped
    foil = gatherFoil(out, Oblique.nRanks(COMM), cells.nLab, cells.ny)
    writedlm(joinpath(out, "foil.txt"), foil)
    c = cellSize(foil, cells.h, cells.xs + cells.D * tEnd / 2, cells.xs + cells.D * tEnd)
    @printf("  the cell: %.2f cm wide, the transform's mode %d, and %.2f cm long\n", 100 * c.width, c.mode,
            100 * c.length)
  end
end

## The default run's foil; under MPI each rank holds its rows alone.

if !USE_MPI
  using Plots
  heatmap((0:size(r.foil, 1) - 1) .* r.h, (0:size(r.foil, 2) - 1) .* r.h, r.foil' ./ 1e3, aspect_ratio = :equal,
          xlabel = "x [m]", ylabel = "y [m]", colorbar_title = "peak p [kPa]")
end
